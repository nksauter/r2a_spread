"""Per-event X-ray spectra for SPREAD experiment mfz101404225:
    all data access and manipulation (no matplotlib here).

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

import numpy as np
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
      untrusted_columns : {detector: sorted list of untrusted columns, assembled
                    (raw.image()) frame}, from the detector's "untrusted_columns"
                    entry; empty list if it has none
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
        detectors = {det: dict(groups) for det, groups in content.items()
                     if det not in ("experiment", "spread_runs", "dccm_calibration")}
        self.untrusted_columns = {det: sorted(groups.pop("untrusted_columns", {}).get("columns", []))
                                  for det, groups in detectors.items()}
        self.roi_groups = detectors  # what is left under each detector: the ROI groups

    def roi_group(self, det, run):
        """ROI group of `run` for detector `det` (signal_rows, baseline_rows, ...), or None."""
        name = self.runs.get(run, {}).get(det)
        return None if name is None else self.roi_groups[det][name]

    def scan_calibration(self, det, run):
        """Energy-calibration scan entry of `run` for detector `det`, or None."""
        name = self.runs.get(run, {}).get(det + "_scan")
        return None if name is None else self.calibration[det]["scans"][name]

    def quadratic_calibration(self, det, run):
        """QuadraticCalibration of `run` for detector `det` (its DCCM scan's
        "quadratic_fit"), or None if the run has no scan for the detector."""
        name = self.runs.get(run, {}).get(det + "_scan")
        if name is None:
            return None
        return QuadraticCalibration(name, self.calibration[det]["scans"][name]["quadratic_fit"])


class QuadraticCalibration:
    """DCCM energy calibration E[eV] = c2*col**2 + c1*col + c0, with col an
    assembled-frame (raw.image(), 773-column) pixel column.

    Attributes:
      scan       : name of the DCCM scan fitted, e.g. "scan_119_127"
      c2, c1, c0 : the quadratic fit coefficients
    """

    def __init__(self, scan, fit):
        self.scan = scan
        self.c2, self.c1, self.c0 = fit["c2"], fit["c1"], fit["c0"]

    def energy(self, columns):
        """Energies (eV, float64 array) of the assembled-frame `columns`."""
        col = np.asarray(columns, dtype=np.float64)
        return (self.c2 * col + self.c1) * col + self.c0

    def column(self, energies):
        """Fractional assembled-frame columns (float64 array) of `energies` (eV):
        the root of c2*col**2 + c1*col + (c0 - E) = 0 nearest the linear answer
        (E - c0)/c1, written 2*(E - c0) / (c1 + sign(c1)*sqrt(c1**2 + 4*c2*(E - c0))).
        This is the quadratic formula with numerator and denominator multiplied by
        the conjugate: exact, defined for c2 = 0, and correct for either sign of c1
        (c1 > 0 for epix100_0; c1 < 0 for epix100_1, whose eV falls with column)."""
        # see quadratic_inverse_derivation.txt for explanation
        delta = np.asarray(energies, dtype=np.float64) - self.c0
        root = np.copysign(np.sqrt(self.c1 ** 2 + 4.0 * self.c2 * delta), self.c1)
        return 2.0 * delta / (self.c1 + root)


EPIX_NAMES = ("epix100_0", "epix100_1")
# epix100 calib arrays (704x768) are assembled by psana raw.image() into 709x773 by inserting
# 5 empty rows at 352-356 and 5 empty columns at 384-388 (checked on run 141, epix100_0)
GAP_COLUMN = 384  # first assembled-frame gap column
GAP_WIDTH = 5     # number of gap columns


def assemble_columns(values):
    """1D calib-frame array (768 columns) -> assembled frame (773 columns).

    The GAP_WIDTH gap columns starting at GAP_COLUMN are NaN; assembled
    column numbers are those of raw.image() and the DCCM energy calibration.
    """
    return np.insert(np.asarray(values, dtype=np.float64), GAP_COLUMN,
                     np.full(GAP_WIDTH, np.nan))


LOCAL_FIT_POINTS = 7  # step 7: real columns in each local polynomial fit
LOCAL_FIT_ORDER = 2  # step 7: degree of that polynomial


def local_polyfit(values, at_columns, npoints=LOCAL_FIT_POINTS, order=LOCAL_FIT_ORDER):
    """Values of the 1D array `values` (indexed by column, NaN = missing) at the
    fractional columns `at_columns`, each by a least-squares polynomial of degree
    `order` (np.polyfit) through the `npoints` real (not NaN) columns nearest to it.

    Each fit is made in col - at, so its value at `at` is the constant term.
    NaN columns are left out of the fits, so every result is a number.
    """
    real_columns = np.flatnonzero(~np.isnan(values))
    result = np.empty(len(at_columns))
    for idx, at_col in enumerate(at_columns):
        nearest = real_columns[np.argsort(np.abs(real_columns - at_col), kind="stable")[:npoints]]
        result[idx] = np.polyfit(nearest - at_col, values[nearest], order)[-1]
    return result


class RowSum:
    """Sum over an inclusive range of rows of a 2D detector array.

    Attributes:
      rows   : (first, last) row numbers summed, inclusive
      nrows  : number of rows summed (last - first + 1)
      values : 1D float64 array, one sum per column
    """

    def __init__(self, array, rows):
        first, last = rows
        self.rows = (first, last)
        self.nrows = last - first + 1
        self.values = np.sum(array[first:last + 1], axis=0, dtype=np.float64)


def column_energy_table(det):
    """Text lines: the quadratic fit used, then one row per assembled column of an epix_calib detector entry `det`:
      column
      whether det["assembled"] is NaN or a real number there
      the column's energy in eV.
    """
    calibration = det["calibration"]
    if calibration is None:
        return ["no DCCM quadratic calibration for this detector and run"]
    lines = ["quadratic fit of %s: c2 = %g  c1 = %g  c0 = %g"
             % (calibration.scan, calibration.c2, calibration.c1, calibration.c0),
             "%6s  %-5s  %10s" % ("column", "value", "eV")]
    for col, (value, energy) in enumerate(zip(det["assembled"], det["energies"])):
        lines.append("%6d  %-5s  %10.3f" % (col, "NaN" if np.isnan(value) else "real", energy))
    return lines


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
        """{name: dict or None} for each of EPIX_NAMES.

        Each dict holds
          calib    : calib array (704x768, unassembled)
          signal   : RowSum over the signal_rows of the run's ROI group
                     (e.g. "runs_140-153" in the JSON, via SpreadParams.roi_group)
          baseline : RowSum over the baseline_rows of that ROI group
          spectrum : 1D (768) baseline-subtracted signal,
                     signal.values - baseline.values * signal.nrows / baseline.nrows
                     (the baseline per row, scaled to the number of signal rows)
          assembled: spectrum in the assembled frame (773 columns, NaN at the gap
                     columns 384-388 and at the untrusted columns); see
                     assemble_columns
          untrusted: the detector's untrusted columns, assembled frame
                     (SpreadParams.untrusted_columns; [] if none)
          calibration: QuadraticCalibration of the run's DCCM scan, or None
          energies : eV of each assembled column (773) by that calibration
          xenergy  : every half-integer eV from the lowest real (not NaN) column's
                     eV rounded up to the highest's rounded down
                     (energies and xenergy are None without a calibration)
          xpxls    : fractional assembled column of each xenergy value
          downsampled: spectrum at each xpxls (same shape as xenergy), each by a
                     least-squares quadratic through the 7 nearest real (not NaN)
                     columns of assembled (local_polyfit)
                     (xpxls and downsampled are None without a calibration)
        The value for a detector is None if it has no ROI group for the run,
        is not in the run, or has no data in this event.
        Returns None (nothing read) when the event's run is not one of the
        "spread_runs" in the JSON file (self.jparams.runs).
        JSON row numbers are in the assembled image frame; the ROIs (all rows
        < 352, above the gap rows 352-356) are the same rows in the calib frame.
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
        result = {}
        for name in EPIX_NAMES:
            if arrays[name] is None:
                result[name] = None
                continue
            roi = self.jparams.roi_group(name, run.runnum)  # not None: step 1 read the array
            result[name] = dict(calib=arrays[name],
                                signal=RowSum(arrays[name], roi["signal_rows"]),
                                baseline=RowSum(arrays[name], roi["baseline_rows"]))

        # step 3: apply weighted baseline subtraction
        for det in result.values():
            if det is None:
                continue
            signal, baseline = det["signal"], det["baseline"]
            # the two ROIs may hold different numbers of rows: scale the baseline sum to the signal's
            det["spectrum"] = signal.values - baseline.values * (signal.nrows / baseline.nrows)

        # step 4: assemble the 1D spectrum so that it models the 5-pixel gap
        for det in result.values():
            if det is not None:
                det["assembled"] = assemble_columns(det["spectrum"])
        for name, det in result.items():
            if det is not None:
                det["untrusted"] = self.jparams.untrusted_columns.get(name, [])

        # step 5: Remove untrusted pixels (spikes): set them to NaN, as the gap columns are
        for det in result.values():
            if det is not None:
                det["assembled"][det["untrusted"]] = np.nan

        # step 6: compute begin and end limits in units of half integer eV.  Energy (eV) of each
        # assembled column by the run's quadratic DCCM fit; limits of the real (not NaN) columns' eV,
        # rounded inward to half-integer eV; "xenergy", every half-integer eV between those limits
        for name, det in result.items():
            if det is None:
                continue
            calibration = self.jparams.quadratic_calibration(name, run.runnum)
            det["calibration"] = calibration
            if calibration is None:
                det["energies"] = det["xenergy"] = None
                continue
            det["energies"] = calibration.energy(np.arange(len(det["assembled"])))
            real_energies = det["energies"][~np.isnan(det["assembled"])]
            low_ev, high_ev = real_energies.min(), real_energies.max()
            half_low = int(np.ceil(2 * low_ev))  # limits in units of 0.5 eV
            half_high = int(np.floor(2 * high_ev))
            # print("%s real eV limits: %.3f to %.3f" % (name, low_ev, high_ev))
            # print("%s half-integer eV limits: %.1f to %.1f" % (name, half_low / 2, half_high / 2))
            det["xenergy"] = np.arange(half_low, half_high + 1) / 2.0
            # print(det["xenergy"])

        # step 7: compute pxl fractional values for the intended eV spectrum, using a local
        # polynomial fit.  "xpxls": the columns of xenergy, from the quadratic fit solved for col;
        # "downsampled": at each xpxls, a least-squares quadratic through the 7 nearest real
        # columns of assembled (local_polyfit), so NaN (gap or untrusted) columns are skipped
        for det in result.values():
            if det is None:
                continue
            if det["calibration"] is None:
                det["xpxls"] = det["downsampled"] = None
                continue
            det["xpxls"] = det["calibration"].column(det["xenergy"])
            assembled = det["assembled"]
            downsampled = local_polyfit(assembled, det["xpxls"])
            det["downsampled"] = downsampled

        # step 8: apply the jacobian to convert f(pxl) to f(Energy)
        # step 9: fit 2-gaussian model, with Compton peak centered around 7020.
        # step 10: test different restraints like diff(compton, elastic)
        # step 11: expect correlation between them as linear.
        # step 12: subtract the Compton model to give best estimated spectrum
        # step 13: enforce positivity as max(0,signal)

        return result

    def iterate_spectra(self, first=0, last=None):
        """Yield dict(index, total, timestamp, energies, weights, beam_eV, fit_params,
        fit_curve, epix) for each event from `first` to `last` (inclusive).

        energies and weights are None for events without a spectrum; beam_eV is
        None for events without a beam.  fit_params is FormatXTC's Gaussian fit
        (amplitude, center, sigma, offset) for this event, and fit_curve that
        Gaussian (FormatXTC.gaussian_offset) at the spectrum energies; both None
        when no fit was made.  epix is {name: dict(calib, signal, baseline,
        spectrum, assembled, untrusted, calibration, energies, xenergy, xpxls,
        downsampled) or None} for both epix detectors, or None if the run is not
        in "spread_runs" (see epix_calib).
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
