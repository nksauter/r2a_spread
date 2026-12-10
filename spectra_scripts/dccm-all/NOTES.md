# dccm-all — session notes (2026-12-09)

Experiment `mfx101404225`. Environment: `source ~/src_envspsp` is assumed to have been run before any work
(scripts do not source it; `dccm.sh` inherits it from the submitting shell). Plain `python3` is
enough for `plot_stack.py`. Code for ROI finding lives in `../three-spectrometer/find_roi.py` (see its NOTES.md).

## Inputs in this directory
- `roi_<det>_run<R>.json` (131 files: 77 epix100_0, 54 epix100_1) — auto ROI results from
  `find_roi.py` via `dccm.sh` (sbatch, premium QOS). Row ranges inclusive, `det.raw.image()` frame
  709x773 (slow x fast); valid row blocks 0-351 and 357-708.
- `roi_<det>_run<R>_accum.npz` — `mean_img`, `hits` (709x773), `valid`, `used` (event count), `threshold`.
- epix100_1 is missing for runs 410-452: psana raises `KeyError: No available detector class matched
  with epix100_1` (detector absent in those runs).
- The automatic epix100_0 ROIs for runs 119-127 are not trustworthy (peak at row 0, bands 150-285 rows
  wide, weak-contrast warnings). Manual ROIs below replace them.

## Energy calibration of epix100_0, runs 119-127 (monochromator scan)
Energies (eV): 119→7080, 120→7090, ... 127→7160, 10 eV steps.
(An initial list had 7060 for run 127; the fit flagged it and it was corrected to 7160.)

Manual ROIs (rows 0-351 only): signal rows 128-162, baseline rows 164-198 (current defaults).
Spectrum = sum(signal rows) − sum(baseline rows) × nsig/nbase, per fast-axis column; peak = argmax.

Peak columns: 47, 118, 185, 251, 314, 376, 437, 496, 554 (runs 119-127).

| fit | result | rms residual |
|---|---|---|
| linear | E = 0.158119 col + 7071.194 eV | 0.80 eV (residuals clearly quadratic) |
| quadratic | E = 3.3790e-05 col² + 0.137706 col + 7073.375 eV | **0.06 eV** |

Quadratic: dispersion 0.138 eV/col at col 0 → 0.190 eV/col at col 772; detector spans ≈ 7073-7200 eV.
Calibration points cover cols 47-554 only; beyond that is extrapolation.

Earlier ROI choice (signal 128-152, baseline 158-182) gave peaks identical except run 127 at col 556;
linear rms 0.75 eV, quadratic E = 3.1188e-05 col² + 0.138921 col + 7073.279 eV, rms 0.10 eV.

Peaks are integer columns (~0.14-0.19 eV), so the quadratic residuals are at the quantization limit.

## Script: plot_stack.py
```
python plot_stack.py --runs 119 120 121 122 123 124 125 126 127 \
    --energies 7080 7090 7100 7110 7120 7130 7140 7150 7160 \
    [--det epix100_0] [--signal-rows 128 162] [--baseline-rows 164 198] \
    [--kind mean_img|hits] [--vmin V --vmax V] [--exclude RUN ...]
```
`--runs`/`--energies` required (matched one to one). Shows 5 figures on screen (no files saved):
image grid with ROI rectangles (red signal, blue baseline), row profiles, spectra grid with orange
peak mark, linear fit + residuals, quadratic fit + residuals. Prints peak and fit tables.
All work is in `run(...)`, importable. Rows limited to 0-351 (`ROW_FIRST`, `ROW_LAST`).
Reads the npz files from the current working directory: run it from this directory.
`dccm.sh` likewise uses only paths relative to the directory it is submitted from.

## Possible next steps
- Sub-column peak positions (Gaussian or centroid fit) to see below the 1-column quantization.
- Apply the calibration to per-shot spectra.
- Same treatment for epix100_1 (choose ROIs by eye; its band can sit in rows 315-348 or 360-380,
  so the 0-351 row limit would need to become an option).
- Other scans in the run list (154-171, 188-196, 272-280, 410-418, 439-452) need their energies.
