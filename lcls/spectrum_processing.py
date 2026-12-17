"""Per-event X-ray spectra: all data access and manipulation (no matplotlib here).

    spf = open_locator("original_example.loc")    # -> SpectraFormat
    for rec in spf.iterate_spectra(last=100):
        ...

The spectra come from dxtbx's FormatXTC machinery, configured by an XTC
locator file (.loc), e.g. original_example.loc:
    experiment, run, detector_address    -> which data
    spectrum_source = hutch               -> FormatXTC._spectrum_hutch
    spectrum_address(_hutch), spectrum_roi_limits,
    spectrum_eV_per_pixel, spectrum_eV_offset, ...
"""
from __future__ import annotations

import json
import os

from scipy import constants

# eV * Angstrom: energy (eV) = EV_ANGSTROM / wavelength (Angstrom); same constant as FormatXTC.EV_CONV
EV_ANGSTROM = 1e10 * constants.h * constants.c / constants.eV


class SpreadParams:
    """Contents of <experiment>_runs.json (by default the one next to this file).

    Attributes:
      path        : the JSON file read
      experiment  : experiment name in the file
      runs        : {run number: spread_runs entry}, e.g. {140: {"run": 140,
                    "epix100_0": "runs_140-153", "epix100_0_scan": "scan_119_127", ...}}
      roi_groups  : {detector: {group name: {"runs", "zoom", "signal_rows", "baseline_rows"}}}
      calibration : {detector: {"description", "scans": {scan name: {..., "linear_fit",
                    "quadratic_fit"}}}}  (from "dccm_calibration")
      fit_model   : text of the calibration model, E[eV] = c2*col**2 + c1*col + c0
    """

    def __init__(self, experiment, path=None):
        if path is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "%s_runs.json" % experiment)
        with open(path) as handle:
            content = json.load(handle)
        if content["experiment"] != experiment:
            raise ValueError("%s is for experiment %s, not %s"
                             % (path, content["experiment"], experiment))
        self.path = path
        self.experiment = experiment
        self.runs = {int(entry["run"]): entry for entry in content["spread_runs"]}
        dccm = content.get("dccm_calibration", {})
        self.fit_model = dccm.get("fit_model")
        self.calibration = dccm.get("detectors", {})
        self.roi_groups = {det: groups for det, groups in content.items()
                           if det not in ("experiment", "spread_runs", "dccm_calibration")}

    def roi_group(self, det, run):
        """ROI group of `run` for detector `det` (signal_rows, baseline_rows, ...), or None."""
        name = self.runs.get(run, {}).get(det)
        return None if name is None else self.roi_groups[det][name]

    def scan_calibration(self, det, run):
        """Energy-calibration scan entry of `run` for detector `det`, or None."""
        name = self.runs.get(run, {}).get(det + "_scan")
        return None if name is None else self.calibration[det]["scans"][name]


EPIX_NAMES = ("epix100_0", "epix100_1")


def wavelength_to_energy(wavelength):
    """Photon energy (eV) of a wavelength in Angstrom."""
    return EV_ANGSTROM / wavelength


def open_locator(loc_path):
    """Factory: the SpectraFormat for an XTC locator (.loc) file."""
    from dxtbx.format.Registry import get_format_class_for_file

    fmt_class = get_format_class_for_file(loc_path)
    if fmt_class is None:
        raise SystemExit("dxtbx found no format class that understands %s" % loc_path)
    return SpectraFormat(fmt_class(loc_path))


class SpectraFormat:
    """Per-event spectra and detector data from a dxtbx FormatXTC instance.

    Attributes:
      fmt        : the dxtbx format instance (e.g. FormatXTCJungfrau)
      params     : its locator parameters (fmt.params)
      dsource    : the psana DataSource it opened (fmt._ds).  Its runs() generator
                   was used up by FormatXTC; reach runs via fmt.get_run_from_index.
      jparams    : SpreadParams for the experiment (<experiment>_runs.json)
      runs       : run numbers covered
      num_events : number of events
      label      : "experiment run N detector", for titles
    """

    def __init__(self, fmt):
        self.fmt = fmt
        self.params = fmt.params
        self.dsource = fmt._ds
        self.jparams = SpreadParams(self.params.experiment)
        self.runs = sorted(fmt.run_mapping)
        self.num_events = fmt.get_num_images()
        self.label = "%s run %s %s" % (self.params.experiment, ",".join(map(str, self.runs)),
                                       self.params.spectrum_address_hutch)
        self._detectors = {}  # {(run number, name): psana Detector or None}

    def spectrum(self, index):
        """(energies_eV, weights) numpy arrays for event `index`, or (None, None).

        (None, None) when FormatXTC returns no spectrum, or raises RuntimeError
        for a missing one (spectrum_required = True in the locator).
        """
        try:
            spec = self.fmt.get_spectrum(index)
        except RuntimeError:
            spec = None
        if not spec:
            return None, None
        return spec.get_energies_eV().as_numpy_array(), spec.get_weights().as_numpy_array()

    def timestamp(self, index):
        """cctbx.xfel style timestamp string of event `index`, or None."""
        try:
            return self.fmt.get_psana_timestamp(index)
        except Exception:
            return None

    def beam_and_fit(self, index):
        """(beam energy in eV, Gaussian fit parameters) for event `index`.

        Runs FormatXTC._beam (via get_beam), which fits the spectrum as set in the
        locator file and leaves the fit (amplitude, center, sigma, offset) in
        fmt.gaussian_fit_params.  Either value is None when not made.
        """
        try:
            beam = self.fmt.get_beam(index)
        except RuntimeError:  # spectrum_required and no spectrum
            beam = None
        beam_ev = (wavelength_to_energy(beam.get_wavelength())
                   if beam is not None and beam.get_wavelength() > 0 else None)
        return beam_ev, getattr(self.fmt, "gaussian_fit_params", None)

    def _detector(self, run, name):
        """psana Detector `name` of `run` (cached), or None if the run lacks it."""
        key = (run.runnum, name)
        if key not in self._detectors:
            try:
                self._detectors[key] = run.Detector(name)
            except KeyError:  # psana: "No available detector class matched with ..."
                self._detectors[key] = None
        return self._detectors[key]

    def epix_calib(self, index):
        """{name: calib array (704x768, unassembled) or None} for each of EPIX_NAMES.

        None if the detector is not in the run, or has no data in this event.
        Returns None (nothing read) when the event's run is not one of the
        "spread_runs" in the JSON file (self.jparams.runs).
        """
        # step 0: Start with raw datasource from the psana experiment and run
        run = self.fmt.get_run_from_index(index)
        read_epix = run.runnum in self.jparams.runs  # a "run" in "spread_runs"
        if not read_epix:
            return None
        evt = self.fmt._get_event(index)  # FormatXTC caches the last event: not re-read

        # step 1: Per event, extract the raw 2D pixels from epix*
        arrays = {}
        for name in EPIX_NAMES:
            if self.jparams.runs[run.runnum][name] is None:  # no ROI group for this detector
                arrays[name] = None
            else:
                det = self._detector(run, name)
                arrays[name] = None if det is None or evt is None else det.raw.calib(evt)

        # step 2: squash the signal and baseline ROIs to 1D
        # step 3: apply weighted baseline subtraction
        # step 4: Remove untrusted pixels (spikes)
        # step 5: compute begin and end limits in units of half integer eV
        # step 6: compute pxl fractional values for the intended eV spectrum, using cubic spline and max(0,signal)
        # step 7: apply the jacobian to convert f(pxl) to f(Energy)
        # step 8: fit 2-gaussian model, with Compton peak centered around 7020.
        # step 9: test different restraints like diff(compton, elastic)
        # step 10: expect correlation between them as linear.
        # step 11: subtract the Compton model to give best estimated spectrum

        return arrays

    def iterate_spectra(self, first=0, last=None):
        """Yield dict(index, total, timestamp, energies, weights, beam_eV, fit_params,
        fit_curve, epix) for each event from `first` to `last` (inclusive).

        energies and weights are None for events without a spectrum; beam_eV is
        None for events without a beam.  fit_params is FormatXTC's Gaussian fit
        (amplitude, center, sigma, offset) for this event, and fit_curve that
        Gaussian (FormatXTC.gaussian_offset) at the spectrum energies; both None
        when no fit was made.  epix is {name: calib array or None} for both epix
        detectors, or None if the run is not in "spread_runs" (see epix_calib).
        """
        stop = self.num_events if last is None else min(last + 1, self.num_events)
        for index in range(first, stop):
            energies, weights = self.spectrum(index)
            beam_ev, fit_params = self.beam_and_fit(index)
            fit_curve = (None if fit_params is None or energies is None
                         else self.fmt.gaussian_offset(energies, *fit_params))
            yield dict(index=index, total=self.num_events, timestamp=self.timestamp(index),
                       energies=energies, weights=weights, beam_eV=beam_ev,
                       fit_params=fit_params, fit_curve=fit_curve,
                       epix=self.epix_calib(index))
