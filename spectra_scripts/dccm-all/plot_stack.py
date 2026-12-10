"""Energy calibration of an epix100 spectrometer from a monochromator scan.

Run it from the directory holding the data. For each run, it reads the accumulated
images roi_<det>_run<R>_accum.npz from the current working directory, keeps
rows 0-351 (the top half of the detector), and shows on screen:
  1. a grid of the mean images, with the signal ROI (red) and baseline ROI (blue) outlined
  2. the column-mean row profiles of all runs, with the two ROIs shaded
  3. a grid of 1D spectra (signal row sum - baseline row sum), peak marked in orange
  4. a linear least-squares fit of X-ray energy (eV) vs. peak column, with residuals
  5. a quadratic least-squares fit of the same, with residuals

Runs and their calibrated energies are required, in matching order:
    python plot_stack.py --runs 119 120 121 122 123 124 125 126 127 \\
        --energies 7080 7090 7100 7110 7120 7130 7140 7150 7160
Options: --det NAME (default epix100_0), --signal-rows FIRST LAST (default 128 162),
         --baseline-rows FIRST LAST (default 164 198), --kind mean_img|hits,
         --vmin/--vmax (color scale), --exclude RUN ... (leave out of fits)
Row ranges are inclusive and must lie within rows 0-351.
"""
import argparse
import math

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROW_FIRST, ROW_LAST = 0, 351  # inclusive, top half of the detector
DEFAULT_DET = "epix100_0"
DEFAULT_SIGNAL_ROWS = (128, 162)    # inclusive slow-axis range, drawn in red
DEFAULT_BASELINE_ROWS = (164, 198)  # inclusive slow-axis range, drawn in blue


def make_rois(signal_rows, baseline_rows):
    return ((tuple(signal_rows), "red", "signal"), (tuple(baseline_rows), "blue", "baseline"))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, nargs="+", required=True,
                        help="run numbers to process")
    parser.add_argument("--energies", type=float, nargs="+", required=True,
                        help="calibrated X-ray energy (eV) of each run, same order as --runs")
    parser.add_argument("--det", default=DEFAULT_DET,
                        help=f"detector name in the npz file names (default {DEFAULT_DET})")
    parser.add_argument("--signal-rows", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        default=list(DEFAULT_SIGNAL_ROWS),
                        help="inclusive slow-axis signal range (default %(default)s)")
    parser.add_argument("--baseline-rows", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        default=list(DEFAULT_BASELINE_ROWS),
                        help="inclusive slow-axis baseline range (default %(default)s)")
    parser.add_argument("--kind", default="mean_img", choices=["mean_img", "hits"])
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--exclude", type=int, nargs="*", default=[],
                        help="runs to leave out of the energy calibration fits (still plotted)")
    args = parser.parse_args()
    if len(args.runs) != len(args.energies):
        parser.error(f"--runs has {len(args.runs)} values but --energies has "
                     f"{len(args.energies)}; they must match one to one")
    if len(set(args.runs)) != len(args.runs):
        parser.error("--runs contains duplicates")
    unknown = set(args.exclude) - set(args.runs)
    if unknown:
        parser.error(f"--exclude names runs not in --runs: {sorted(unknown)}")
    for opt, (rlo, rhi) in (("--signal-rows", args.signal_rows),
                            ("--baseline-rows", args.baseline_rows)):
        if not ROW_FIRST <= rlo <= rhi <= ROW_LAST:
            parser.error(f"{opt} {rlo} {rhi}: need {ROW_FIRST} <= FIRST <= LAST <= {ROW_LAST}")
    sig, base = args.signal_rows, args.baseline_rows
    if sig[0] <= base[1] and base[0] <= sig[1]:
        parser.error(f"--signal-rows {sig} and --baseline-rows {base} overlap")
    return args


def load_stack(runs, kind, det):
    """Return an array (nrun, nrow, ncol) of the chosen accumulated map, rows ROW_FIRST..ROW_LAST."""
    stack = []
    for run in runs:
        npz = np.load(f"roi_{det}_run{run}_accum.npz")  # relative to the working directory
        img = npz[kind][ROW_FIRST:ROW_LAST + 1].astype(float)
        if kind == "hits":
            img /= int(npz["used"])  # hit fraction per pixel
        stack.append(img)
    return np.array(stack)


def run_grid(nrun):
    """A near-square subplot grid for nrun panels; unused panels are hidden."""
    ncols = math.ceil(math.sqrt(nrun))
    nrows = math.ceil(nrun / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 10), sharex=True, sharey=True,
                             squeeze=False)
    for axi in axes.flat[nrun:]:
        axi.set_visible(False)
    return fig, axes


def label_grid(axes, nrun, xlabel, ylabel):
    """Put x labels on the lowest visible panel of each column, y labels on the left column."""
    nrows, ncols = axes.shape
    for col in range(ncols):
        last_row = max(row for row in range(nrows) if row * ncols + col < nrun)
        axes[last_row, col].set_xlabel(xlabel)
        axes[last_row, col].xaxis.set_tick_params(labelbottom=True)
    for axi in axes[:, 0]:
        axi.set_ylabel(ylabel)


def plot_images(runs, stack, kind, vmin, vmax, det, rois):
    # Common color scale, default from robust percentiles of the whole stack
    vlo = vmin if vmin is not None else np.percentile(stack, 1)
    vhi = vmax if vmax is not None else np.percentile(stack, 99)
    fig, axes = run_grid(len(runs))
    for axi, run, img in zip(axes.flat, runs, stack):
        ima = axi.imshow(img, origin="upper", aspect="auto", vmin=vlo, vmax=vhi,
                         cmap="viridis", interpolation="nearest")
        axi.set_title(f"run {run}")
        for (rlo, rhi), color, _ in rois:
            # pixel centers are at integer rows, so the inclusive range spans rlo-0.5 .. rhi+0.5
            axi.add_patch(Rectangle((-0.5, rlo - ROW_FIRST - 0.5), img.shape[1], rhi - rlo + 1,
                                    fill=False, edgecolor=color, linewidth=1.5))
    label_grid(axes, len(runs), "fast axis (column)", "slow axis (row)")
    fig.colorbar(ima, ax=axes, shrink=0.8, label=kind)
    fig.suptitle(f"{det} {kind}, rows {ROW_FIRST}-{ROW_LAST}")


def plot_row_profiles(runs, stack, kind, det, rois):
    fig, axp = plt.subplots(figsize=(10, 5))
    rows = np.arange(ROW_FIRST, ROW_LAST + 1)
    for run, img in zip(runs, stack):
        axp.plot(rows, img.mean(axis=1), label=f"run {run}")
    for (rlo, rhi), color, name in rois:
        axp.axvspan(rlo - 0.5, rhi + 0.5, color=color, alpha=0.15, label=f"{name} {rlo}-{rhi}")
    axp.set_xlabel("slow axis (row)")
    axp.set_ylabel(f"column-mean {kind}")
    axp.set_title(f"{det} row profiles")
    axp.legend(ncol=3)


def row_sum(img, rows):
    return img[rows[0] - ROW_FIRST:rows[1] - ROW_FIRST + 1].sum(axis=0)


def spectra(stack, signal_rows, baseline_rows):
    """Signal row sum minus baseline row sum, per column.  The baseline is scaled by
    nsig/nbase so unequal row counts still subtract correctly."""
    nsig = signal_rows[1] - signal_rows[0] + 1
    nbase = baseline_rows[1] - baseline_rows[0] + 1
    return np.array([row_sum(img, signal_rows) - row_sum(img, baseline_rows) * (nsig / nbase)
                     for img in stack])


def plot_spectra(runs, specs, peak_cols, kind, det, signal_rows, baseline_rows):
    fig, axes = run_grid(len(runs))
    cols = np.arange(specs.shape[1])
    for axi, run, spec, pkc in zip(axes.flat, runs, specs, peak_cols):
        axi.plot(cols, spec, color="black", linewidth=0.8)
        axi.axhline(0, color="gray", linewidth=0.5)
        # orange hash mark at the peak, labeled with its fast-axis position
        axi.plot([pkc], [spec[pkc]], marker="|", markersize=20, markeredgewidth=2.5,
                 color="orange")
        axi.annotate(f"col {pkc}", (pkc, spec[pkc]), xytext=(6, 6),
                     textcoords="offset points", color="darkorange", fontweight="bold")
        axi.set_title(f"run {run}")
    label_grid(axes, len(runs), "fast axis (column)", f"signal - baseline ({kind})")
    fig.suptitle(f"{det} spectra: rows {signal_rows[0]}-{signal_rows[1]} minus "
                 f"rows {baseline_rows[0]}-{baseline_rows[1]}")


def poly_label(coeffs):
    """'E = a col^2 + b col + c eV' style label, highest power first."""
    deg = len(coeffs) - 1
    terms = []
    for power, coef in zip(range(deg, -1, -1), coeffs):
        if power == 0:
            terms.append(f"{coef:.2f}")
        elif power == 1:
            terms.append(f"{coef:.5f} col")
        else:
            terms.append(f"{coef:.4e} col$^{power}$")
    return "E = " + " + ".join(terms) + " eV"


def fit_and_plot(runs, peak_cols, energies, use, deg, ncol, exclude, det):
    """Least-squares polynomial fit of energy vs. peak column; prints a table and plots
    the fit (top) and residuals (bottom).  Returns the coefficients, highest power first."""
    name = {1: "linear", 2: "quadratic"}.get(deg, f"degree-{deg}")
    coeffs = np.polyfit(peak_cols[use], energies[use], deg)
    resid = energies - np.polyval(coeffs, peak_cols)
    rms = np.sqrt(np.mean(resid[use] ** 2))

    print(f"\n{name} fit: {poly_label(coeffs).replace('$^2$', '^2')}"
          f"   (rms residual {rms:.2f} eV, {use.sum()} runs"
          + (f", excluded {exclude})" if exclude else ")"))
    print(f"{'run':>4} {'peak_col':>8} {'energy':>8} {'fit':>9} {'resid':>8}")
    for run, pkc, ene, res, used in zip(runs, peak_cols, energies, resid, use):
        print(f"{run:4d} {pkc:8.0f} {ene:8.1f} {ene - res:9.2f} {res:8.2f}"
              + ("" if used else "  (excluded)"))

    fig, (axf, axr) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    colfine = np.linspace(0, ncol - 1, 400)
    axf.plot(colfine, np.polyval(coeffs, colfine), color="gray", linewidth=1,
             label=poly_label(coeffs))
    for axi, yval in ((axf, energies), (axr, resid)):
        axi.plot(peak_cols[use], yval[use], "o", color="orange", markeredgecolor="black",
                 label="fitted")
        if (~use).any():
            axi.plot(peak_cols[~use], yval[~use], "o", mfc="none", color="red",
                     label="excluded")
    for run, pkc, ene in zip(runs, peak_cols, energies):
        axf.annotate(str(run), (pkc, ene), xytext=(5, -12), textcoords="offset points",
                     fontsize=8)
    axf.set_ylabel("X-ray energy (eV)")
    axf.set_title(f"{det} {name} energy calibration, rms residual {rms:.2f} eV")
    axf.legend()
    axr.axhline(0, color="gray", linewidth=0.5)
    axr.set_xlabel("peak position, fast axis (column)")
    axr.set_ylabel("residual (eV)")
    return coeffs


def run(runs, energies, det=DEFAULT_DET, signal_rows=DEFAULT_SIGNAL_ROWS,
        baseline_rows=DEFAULT_BASELINE_ROWS, kind="mean_img", vmin=None, vmax=None, exclude=()):
    runs = np.asarray(runs)
    energies = np.asarray(energies, dtype=float)
    signal_rows, baseline_rows = tuple(signal_rows), tuple(baseline_rows)
    rois = make_rois(signal_rows, baseline_rows)
    print(f"det {det}: signal rows {signal_rows[0]}-{signal_rows[1]}, "
          f"baseline rows {baseline_rows[0]}-{baseline_rows[1]}")
    stack = load_stack(runs, kind, det)

    plot_images(runs, stack, kind, vmin, vmax, det, rois)
    plot_row_profiles(runs, stack, kind, det, rois)

    specs = spectra(stack, signal_rows, baseline_rows)
    peak_cols = np.argmax(specs, axis=1)
    print(f"{'run':>4} {'peak_col':>8} {'peak_val':>10}")
    for run_num, spec, pkc in zip(runs, specs, peak_cols):
        print(f"{run_num:4d} {pkc:8d} {spec[pkc]:10.3f}")
    plot_spectra(runs, specs, peak_cols, kind, det, signal_rows, baseline_rows)

    use = ~np.isin(runs, list(exclude))
    peak_flt = peak_cols.astype(float)
    for deg in (1, 2):
        if use.sum() > deg:
            fit_and_plot(runs, peak_flt, energies, use, deg, stack.shape[2], list(exclude),
                         det)
        else:
            print(f"\nskipping degree-{deg} fit: needs at least {deg + 1} runs")

    plt.show()


if __name__ == "__main__":
    cli = parse_args()
    run(cli.runs, cli.energies, det=cli.det, signal_rows=cli.signal_rows,
        baseline_rows=cli.baseline_rows, kind=cli.kind, vmin=cli.vmin, vmax=cli.vmax,
        exclude=cli.exclude)
