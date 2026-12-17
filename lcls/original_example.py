"""Play the per-event hutch spectrum of one run, as FormatXTC computes it.

Usage (after `source ~/src_envspsp`):
    libtbx.python $MODULES/r2a_spread/lcls/original_example.py \\
        $MODULES/r2a_spread/lcls/original_example.loc

Everything (experiment, run, spectrometer, ROI rows, eV calibration) comes
from the locator file.  Each event's 1D spectrum is shown for 0.1 s, then
replaced by the next one.  Close the window to stop.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import spectrum_processing as proc  # noqa: E402
import spectrum_display as disp  # noqa: E402


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    loc_path = sys.argv[1]
    print("opening %s (reads the run index; takes about a minute)" % loc_path)
    spf = proc.open_locator(loc_path)
    print("%s  run(s) %s  %d events" % (spf.params.experiment, spf.runs, spf.num_events))
    shown = disp.play_spectra(spf.iterate_spectra(last=100), pause=0.3, label=spf.label)
    print("%d events shown" % shown)


if __name__ == "__main__":
    main()
