"""Print, for one event, the eV of each assembled epix column by the quadratic DCCM fit.

Usage (after `source ~/src_envspsp`):
    libtbx.python $MODULES/r2a_spread/lcls/energy_table.py \\
        $MODULES/r2a_spread/lcls/original_example.loc

For each epix detector read (SpectraFormat.epix_calib) in the first event of the
locator's run, prints the quadratic fit's c2, c1, c0 and a table of assembled
column, whether det["assembled"] is NaN or a real number, and the column's eV.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import spectrum_processing as proc  # noqa: E402

EVENT_INDEX = 0


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    loc_path = sys.argv[1]
    print("opening %s (reads the run index; takes about a minute)" % loc_path)
    spf = proc.open_locator(loc_path)
    print("%s  run(s) %s  %d events" % (spf.params.experiment, spf.runs, spf.num_events))
    epix = spf.epix_calib(EVENT_INDEX)
    if epix is None:
        raise SystemExit("run %s is not one of the spread_runs" % spf.runs)
    for name, det in epix.items():
        if det is None:
            continue
        print("\n%s, event %d" % (name, EVENT_INDEX))
        print("\n".join(proc.column_energy_table(det)))


if __name__ == "__main__":
    main()
