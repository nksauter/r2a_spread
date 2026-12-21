"""Display of per-event X-ray spectra.  All matplotlib use lives here."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Button
import numpy as np

Y_LIMITS = (-0.5, 10.0)  # fixed y-axis interval for every event
TICK_ENERGIES = np.arange(7080.0, 7190.0 + 1.0, 10.0)  # eV, orange reference marks
TICK_SPAN = (4.5, 5.5)  # y extent of each orange mark
EPIX_TICK_SPAN = (70.0, 90.0)  # y extent of the orange marks in the two right panels
EPIX_Y_LIMITS = (-5.0, 160.0)  # fixed y-axis interval of the epix panel
PER_EV_SCALE = 6.0  # about |dcol/dE| (5-7 columns per eV): per-eV panel y = per-column y * this
ENERGY_Y_LIMITS = tuple(PER_EV_SCALE * lim for lim in EPIX_Y_LIMITS)  # lower right panel
ENERGY_TICK_SPAN = tuple(PER_EV_SCALE * lim for lim in EPIX_TICK_SPAN)  # its orange marks
EPIX_COLORS = {"epix100_0": "darkgreen", "epix100_1": "purple"}
# detectors drawn in the upper right (assembled column) panel; epix100_1 (SEER) is left out
# because its energy runs backwards with column
ASSEMBLED_PANEL_DETECTORS = ("epix100_0",)
UNTRUSTED_Y = -4.0  # y of the red dots marking untrusted columns in the epix panel


def play_spectra(records, pause=0.1, label=""):
    """Show each spectrum in one window, replacing it every `pause` seconds.

    records: iterable of dicts as made by SpectraFormat.iterate_spectra
             (index, total, timestamp, energies, weights, beam_eV, fit_params,
             fit_curve, epix).
    Left panel: the FormatXTC spectrum, described below.
    Right panel: for each detector in ASSEMBLED_PANEL_DETECTORS (epix100_0
    only; the backwards SEER epix100_1 is left out), the baseline-subtracted 1D spectrum
    from SpectraFormat.epix_calib in the assembled frame
    (rec["epix"][name]["assembled"], step 4) against assembled column, with
    fixed y limits EPIX_Y_LIMITS.  The NaN gap columns are left blank.
    A small red dot at y = UNTRUSTED_Y marks each untrusted column
    (rec["epix"][name]["untrusted"]) of the detectors shown.
    Lower right panel: for each epix detector, the spectrum per eV with the
    step 10 straight line subtracted (rec["epix"][name]["line_subtracted"]; the
    step 8 energy_spectrum when there is no line) against its half-integer
    energies (xenergy), with fixed y limits ENERGY_Y_LIMITS (EPIX_Y_LIMITS
    times PER_EV_SCALE).  The cyan curve is the one-Gaussian fit
    (rec["epix"][name]["gauss1_curve"], step 9a); a legend in the upper left
    gives its center and sigma, the line's slope and y-offset, and the
    epix100_0 - epix100_1 center difference (delta-E) when both are fitted.
    The two upper panels sit above it; the lower left is left empty.
    The red beam-energy line is drawn in all three panels: at beam_eV in the
    lower right, and in the upper right at the column of beam_eV for each
    detector, by its DCCM calibration (rec["epix"][name]["calibration"].column).
    In the right panels it is hidden when off scale or without a calibration.
    The orange TICK_ENERGIES marks are also drawn in both right panels: in the
    upper right from y = EPIX_TICK_SPAN[0] to EPIX_TICK_SPAN[1] at their columns
    for each detector, by its DCCM calibration (none without one); in the lower
    right over ENERGY_TICK_SPAN (EPIX_TICK_SPAN times PER_EV_SCALE) at their
    energies.
    A red vertical line marks the energy of the event's dxtbx Beam (beam_eV);
    the blue curve is FormatXTC's Gaussian fit to the spectrum (fit_curve).
    The x limits come from the spectrum alone; the y limits are always Y_LIMITS.
    The fit is clipped to them.  The x-axis label gives the number of pixels
    (spectrum points) in the event's spectrum.
    Orange vertical bars (y from TICK_SPAN[0] to TICK_SPAN[1]) mark every
    10 eV from 7080 to 7190 eV (TICK_ENERGIES), as a fixed energy reference.
    The x range is always the spectrum's energy range; a beam energy outside
    it is not drawn, and the title says "off scale".
    Title: line 1 = run label, event, timestamp; line 2 = fit and beam.
    The Pause/Resume button stops and restarts the playback (no new events
    are read while paused).
    Stops early if the window is closed.  Returns the number of events shown.
    """
    plt.ion()
    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2)
    axis = fig.add_subplot(grid[0, 0])
    epix_axis = fig.add_subplot(grid[0, 1])
    down_axis = fig.add_subplot(grid[1, 1])
    (line,) = axis.plot([], [], color="black", linewidth=0.8)
    (fit_line,) = axis.plot([], [], color="blue", linewidth=1.2)
    beam_line = axis.axvline(0.0, color="red", linewidth=1.5, visible=False)
    axis.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    axis.set_xlabel("energy (eV)")
    axis.set_ylabel("spectrum weight")
    axis.set_ylim(*Y_LIMITS)
    axis.vlines(TICK_ENERGIES, *TICK_SPAN, color="orange", linewidth=1.5)
    axis.set_title("placeholder\nplaceholder")  # reserve room for the two-line title
    epix_lines = {name: epix_axis.plot([], [], color=EPIX_COLORS[name], linewidth=0.8)[0]
                  for name in ASSEMBLED_PANEL_DETECTORS}
    epix_dots = {name: epix_axis.plot([], [], color="red", marker="o", markersize=2.5,
                                      linestyle="none")[0]
                 for name in ASSEMBLED_PANEL_DETECTORS}
    epix_beams = {name: epix_axis.axvline(0.0, color="red", linewidth=1.5, visible=False)
                  for name in ASSEMBLED_PANEL_DETECTORS}
    epix_ticks = {name: epix_axis.vlines([], *EPIX_TICK_SPAN, color="orange", linewidth=1.5)
                  for name in ASSEMBLED_PANEL_DETECTORS}
    epix_axis.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    epix_axis.set_xlabel("assembled column (pixel)")
    epix_axis.set_ylabel("signal - scaled baseline")
    epix_axis.set_ylim(*EPIX_Y_LIMITS)
    epix_axis.set_title("placeholder\nplaceholder")
    down_lines = {name: down_axis.plot([], [], color=color, linewidth=0.8)[0]
                  for name, color in EPIX_COLORS.items()}
    gauss1_lines = {name: down_axis.plot([], [], color="cyan", linewidth=1.2)[0]
                    for name in EPIX_COLORS}
    down_beam = down_axis.axvline(0.0, color="red", linewidth=1.5, visible=False)
    down_axis.vlines(TICK_ENERGIES, *ENERGY_TICK_SPAN, color="orange", linewidth=1.5)
    down_axis.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    down_axis.set_xlabel("energy (eV)")
    down_axis.set_ylabel("signal - scaled baseline, per eV")
    down_axis.set_ylim(*ENERGY_Y_LIMITS)
    down_axis.set_title("placeholder\nplaceholder")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))  # leave a strip at the bottom for the button

    state = {"paused": False}
    button_axis = fig.add_axes((0.86, 0.01, 0.12, 0.06))
    pause_button = Button(button_axis, "Pause")

    def toggle_pause(_event):
        state["paused"] = not state["paused"]
        pause_button.label.set_text("Resume" if state["paused"] else "Pause")
        fig.canvas.draw_idle()

    pause_button.on_clicked(toggle_pause)

    shown = 0
    for rec in records:
        if not plt.fignum_exists(fig.number):
            break
        head = "%s  event %d / %d" % (label, rec["index"], rec["total"])
        if rec["timestamp"]:
            head += "  %s" % rec["timestamp"]
        detail = []
        energies, weights, beam_ev = rec["energies"], rec["weights"], rec["beam_eV"]
        if weights is None:
            line.set_data([], [])
            head += "  (no spectrum)"
            axis.set_xlabel("energy (eV)")
        else:
            line.set_data(energies, weights)
            # x limits from the spectrum only, so an odd beam energy cannot rescale the plot
            axis.set_xlim(float(np.min(energies)), float(np.max(energies)))
            axis.set_xlabel("energy (eV)    [%d pixels in x]" % len(energies))
        if rec["fit_curve"] is None:
            fit_line.set_data([], [])
            detail.append("(no fit)")
        else:
            fit_line.set_data(energies, rec["fit_curve"])
            detail.append("fit (blue) center %.2f eV, sigma %.2f eV"
                          % (rec["fit_params"][1], rec["fit_params"][2]))
        if beam_ev is None:
            beam_line.set_visible(False)
            detail.append("(no beam)")
        else:
            ene_lo, ene_hi = axis.get_xlim()
            on_scale = weights is not None and ene_lo <= beam_ev <= ene_hi
            beam_line.set_xdata([beam_ev, beam_ev])
            beam_line.set_visible(on_scale)
            detail.append("beam (red) %.2f eV%s" % (beam_ev, "" if on_scale else " (off scale)"))
        axis.set_title(head.strip() + "\n" + "    ".join(detail), fontsize=11)
        epix_axis.set_title(_draw_epix(epix_axis, epix_lines, epix_dots, rec["epix"]), fontsize=11)
        down_axis.set_title(_draw_energy_spectrum(down_axis, down_lines, gauss1_lines,
                                                  rec["epix"]), fontsize=11)
        for name, epix_beam in epix_beams.items():
            det = None if rec["epix"] is None else rec["epix"].get(name)
            calibration = None if det is None else det.get("calibration")
            beam_col = (None if beam_ev is None or calibration is None
                        else float(calibration.column(beam_ev)))
            _place_vertical(epix_beam, epix_axis, beam_col)
            tick_cols = [] if calibration is None else calibration.column(TICK_ENERGIES)
            epix_ticks[name].set_segments([[(col, EPIX_TICK_SPAN[0]), (col, EPIX_TICK_SPAN[1])]
                                           for col in tick_cols])
        _place_vertical(down_beam, down_axis, beam_ev)
        fig.canvas.draw_idle()
        plt.pause(pause)
        while state["paused"] and plt.fignum_exists(fig.number):
            plt.pause(0.05)  # keep the window (and the button) responsive
        shown += 1
    plt.ioff()
    return shown


def _place_vertical(vline, axis, xpos):
    """Move the vertical line `vline` to x = xpos; show it only if xpos is not
    None and lies within the x limits of `axis`."""
    if xpos is None:
        vline.set_visible(False)
        return
    x_lo, x_hi = axis.get_xlim()
    vline.set_xdata([xpos, xpos])
    vline.set_visible(x_lo <= xpos <= x_hi)


def _draw_epix(epix_axis, epix_lines, epix_dots, epix):
    """Set the epix panel's curves and untrusted-column dots from epix_calib
    output; return its title."""
    notes = []
    for name, curve in epix_lines.items():
        det = None if epix is None else epix.get(name)
        if det is None:
            curve.set_data([], [])
            epix_dots[name].set_data([], [])
            continue
        epix_dots[name].set_data(det["untrusted"], np.full(len(det["untrusted"]), UNTRUSTED_Y))
        assembled = det["assembled"]
        curve.set_data(np.arange(len(assembled)), assembled)
        epix_axis.set_xlim(0, len(assembled) - 1)
        notes.append("%s (%s): signal rows %d-%d, baseline rows %d-%d"
                     % ((name, EPIX_COLORS[name]) + det["signal"].rows + det["baseline"].rows))
    if epix is None:
        return "epix: not a spread run\n"
    if not notes:
        return "epix: no data in this event\n"
    return "epix spectra (step 4, assembled)\n" + "\n".join(notes)


def _draw_energy_spectrum(down_axis, down_lines, gauss1_lines, epix):
    """Set the lower right panel's curves (line_subtracted, or energy_spectrum
    without a line, and the one-Gaussian fit vs xenergy) from epix_calib
    output; return its two-line title.  The x limits span the energies of all
    the spectra drawn.  The Gaussian fit results go in a legend anchored in
    the upper left corner: one entry per detector drawn (its spectrum's colour,
    center, sigma, line slope and y-offset), then, when both epix100_0 and
    epix100_1 have a fit, delta-E = center(epix100_0) - center(epix100_1)."""
    shown, ene_ranges, handles, labels, centers = [], [], [], [], {}
    for name, curve in down_lines.items():
        det = None if epix is None else epix.get(name)
        if det is None or det["energy_spectrum"] is None:
            curve.set_data([], [])
            gauss1_lines[name].set_data([], [])
            continue
        line_subtracted = det["line_subtracted"]
        curve.set_data(det["xenergy"],
                       det["energy_spectrum"] if line_subtracted is None else line_subtracted)
        ene_ranges.append((np.min(det["xenergy"]), np.max(det["xenergy"])))
        shown.append("%s (%s)%s" % (name, EPIX_COLORS[name],
                                    " no line" if line_subtracted is None else ""))
        handles.append(curve)
        if det["gauss1_curve"] is None:
            gauss1_lines[name].set_data([], [])
            labels.append("%s: (no fit)" % name)
        else:
            gauss1_lines[name].set_data(det["xenergy"], det["gauss1_curve"])
            centers[name] = det["gauss1_params"][1]
            labels.append("%s: %.2f eV, sigma %.2f; line %.3f/eV %+.1f"
                          % ((name, det["gauss1_params"][1], det["gauss1_params"][2])
                             + tuple(det["line_params"])))
    old_legend = down_axis.get_legend()
    if old_legend is not None:
        old_legend.remove()
    if not shown:
        return "spectrum per eV: none in this event\n"
    down_axis.set_xlim(min(lo for lo, _ in ene_ranges), max(hi for _, hi in ene_ranges))
    if "epix100_0" in centers and "epix100_1" in centers:
        handles.append(Line2D([], [], linestyle="none"))
        labels.append("delta-E (epix100_0 - epix100_1): %+.2f eV"
                      % (centers["epix100_0"] - centers["epix100_1"]))
    down_axis.legend(handles, labels, loc="upper left", fontsize=9)
    return ("spectrum per eV minus fitted line (step 10)\n" + ", ".join(shown)
            + "; Gaussian fits in cyan")
