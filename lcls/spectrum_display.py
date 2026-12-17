"""Display of per-event X-ray spectra.  All matplotlib use lives here."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np


def play_spectra(records, pause=0.1, label=""):
    """Show each spectrum in one window, replacing it every `pause` seconds.

    records: iterable of dicts as made by SpectraFormat.iterate_spectra
             (index, total, timestamp, energies, weights, beam_eV, fit_params,
             fit_curve).
    A red vertical line marks the energy of the event's dxtbx Beam (beam_eV);
    the blue curve is FormatXTC's Gaussian fit to the spectrum (fit_curve).
    The axis limits come from the spectrum alone; the fit is clipped to them.
    The x range is always the spectrum's energy range; a beam energy outside
    it is not drawn, and the title says "off scale".
    Title: line 1 = run label, event, timestamp; line 2 = fit and beam.
    The Pause/Resume button stops and restarts the playback (no new events
    are read while paused).
    Stops early if the window is closed.  Returns the number of events shown.
    """
    plt.ion()
    fig, axis = plt.subplots(figsize=(10, 5))
    (line,) = axis.plot([], [], color="black", linewidth=0.8)
    (fit_line,) = axis.plot([], [], color="blue", linewidth=1.2)
    beam_line = axis.axvline(0.0, color="red", linewidth=1.5, visible=False)
    axis.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    axis.set_xlabel("energy (eV)")
    axis.set_ylabel("spectrum weight")
    axis.set_title("placeholder\nplaceholder")  # reserve room for the two-line title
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
        else:
            line.set_data(energies, weights)
            # limits from the spectrum only, so an odd beam energy cannot rescale the plot
            ene_lo, ene_hi = float(np.min(energies)), float(np.max(energies))
            wts_lo, wts_hi = float(np.min(weights)), float(np.max(weights))
            margin = 0.05 * ((wts_hi - wts_lo) or 1.0)
            axis.set_xlim(ene_lo, ene_hi)
            axis.set_ylim(min(wts_lo, 0.0) - margin, wts_hi + margin)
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
        fig.canvas.draw_idle()
        plt.pause(pause)
        while state["paused"] and plt.fignum_exists(fig.number):
            plt.pause(0.05)  # keep the window (and the button) responsive
        shown += 1
    plt.ioff()
    return shown
