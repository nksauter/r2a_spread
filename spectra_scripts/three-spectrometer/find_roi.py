#!/usr/bin/env python
"""
Determine slow-axis regions of interest for an epix100 spectrometer, in
preparation for squashing each image into a 1D spectrum along the fast axis.

Two regions are found, both as ranges of rows (slow axis) of the assembled
image from det.raw.image():

  signal rows   : the band containing the dispersed spectrum.  These rows are
                  summed to make the 1D spectrum.
  baseline rows : rows away from the band.  Their per-column mean is the
                  baseline subtracted from every signal row of that column
                  (removes column-wise offsets / common-mode stripes).

Method
  1. Accumulate over the run (or every --step'th event):
       - the mean calibrated image
       - a hit map: how often each pixel exceeds --nsigma times the noise
         (noise estimated robustly from the first event)
  2. Pixels that are zero in every event are gaps between ASICs/panels;
     rows made entirely of such pixels split the detector into row blocks.
  3. Row profile = mean over valid pixels of each row (from the mean image,
     or from the hit map with --metric hits).  The signal band is the
     contiguous set of rows around the profile maximum where the smoothed
     profile exceeds  floor + --frac * (peak - floor),  floor = median.
  4. Baseline rows = valid rows at least --guard rows away from the band,
     taken from the same row block(s) as the band when enough exist.
  Either region can be fixed by hand with --signal-rows / --baseline-rows;
  the plots and the JSON are then made with those choices.

Outputs (in --outdir):
  roi_<det>_run<run>.json   regions, for use by the 1D spectrum script
  roi_<det>_run<run>.png    diagnostic plots: mean image, hit map, both row
                            profiles with regions shaded, and the resulting
                            baseline-subtracted 1D spectrum of the mean image

Usage (after `source ~/src_envspsp`):
    python find_roi.py --det epix100_0
    python find_roi.py --det epix100_1 --step 4
    python find_roi.py --det epix100_0 --signal-rows 400 440 --baseline-rows 360 390 460 500
"""
import argparse
import json
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from psana import DataSource


def robust_sigma(values):
    """Noise estimate insensitive to outliers (median absolute deviation)."""
    values = values[np.isfinite(values)]
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def contiguous_ranges(rows):
    """[3,4,5,9,10] -> [[3,5],[9,10]]  (inclusive ranges)."""
    ranges = []
    for row in sorted(int(val) for val in rows):   # plain int, so the ranges are JSON-serializable
        if ranges and row == ranges[-1][1] + 1:
            ranges[-1][1] = row
        else:
            ranges.append([row, row])
    return ranges


def json_default(obj):
    """Convert numpy scalars/arrays that json cannot handle natively."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError('Object of type %s is not JSON serializable' % type(obj).__name__)


def ranges_to_rows(ranges):
    rows = []
    for first, last in ranges:
        rows.extend(range(first, last + 1))
    return np.array(rows, dtype=int)


def accumulate(args):
    """One pass over the run: mean image, hit map, ever-nonzero map."""
    dsrc = DataSource(exp=args.exp, run=args.run, max_events=args.max_events)
    total = None
    hits = None
    nonzero = None
    used = 0
    threshold = None
    for run in dsrc.runs():
        det = run.Detector(args.det)
        for seq, evt in enumerate(run.events()):
            if seq % args.step:
                continue
            img = det.raw.image(evt)
            if img is None:
                continue
            img = img.astype(np.float64)
            if total is None:
                total = np.zeros_like(img)
                hits = np.zeros(img.shape, dtype=np.int32)
                nonzero = np.zeros(img.shape, dtype=bool)
                noise = robust_sigma(img[img != 0])
                threshold = args.nsigma * noise
                print('noise sigma (first event) = %.4f ; hit threshold = %.4f' % (noise, threshold))
            total += img
            hits += img > threshold
            nonzero |= img != 0
            used += 1
            if used % 200 == 0:
                print('  %d events accumulated (event %d)' % (used, seq))
    if used == 0:
        raise SystemExit('no %s data found' % args.det)
    print('accumulated %d events' % used)
    return total / used, hits, nonzero, used, threshold


def row_profile(image, valid):
    """Mean of valid pixels in each row; NaN for rows with no valid pixel."""
    counts = valid.sum(axis=1)
    sums = np.where(valid, image, 0.0).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(counts > 0, sums / counts, np.nan)


def smooth(profile, width):
    if width <= 1:
        return profile.copy()
    kernel = np.ones(width) / width
    filled = np.where(np.isfinite(profile), profile, np.nanmedian(profile))
    return np.convolve(filled, kernel, mode='same')


def find_signal_band(profile, valid_rows, frac, width):
    """Contiguous rows around the maximum of the smoothed profile."""
    smoothed = smooth(profile, width)
    candidates = np.where(valid_rows)[0]
    floor = np.median(smoothed[candidates])
    peak_row = candidates[np.argmax(smoothed[candidates])]
    peak = smoothed[peak_row]
    level = floor + frac * (peak - floor)
    row_low = peak_row
    while row_low - 1 >= 0 and valid_rows[row_low - 1] and smoothed[row_low - 1] > level:
        row_low -= 1
    row_high = peak_row
    while row_high + 1 < len(smoothed) and valid_rows[row_high + 1] and smoothed[row_high + 1] > level:
        row_high += 1
    contrast = (peak - floor) / (robust_sigma(smoothed[candidates]) or np.inf)
    return [int(row_low), int(row_high)], int(peak_row), float(contrast), smoothed, float(level)


def choose_baseline(signal_ranges, valid_rows, blocks, guard, min_rows):
    signal_rows = ranges_to_rows(signal_ranges)
    sig_low, sig_high = signal_rows.min(), signal_rows.max()
    away = np.array([valid_rows[row] and (row < sig_low - guard or row > sig_high + guard)
                     for row in range(len(valid_rows))])
    # Prefer rows in the same block(s) (detector halves) as the signal band.
    same_block = np.zeros_like(away)
    for first, last in blocks:
        if last >= sig_low and first <= sig_high:
            same_block[first:last + 1] = True
    preferred = away & same_block
    chosen = preferred if preferred.sum() >= min_rows else away
    if chosen is not preferred:
        print('WARNING: fewer than %d baseline rows in the signal block(s); using all blocks' % min_rows)
    return contiguous_ranges(np.where(chosen)[0])


def spectrum_1d(image, valid, signal_ranges, baseline_ranges):
    """Sum over signal rows of (pixel - per-column baseline mean)."""
    sig = ranges_to_rows(signal_ranges)
    base = ranges_to_rows(baseline_ranges)
    base_valid = valid[base]
    with np.errstate(invalid='ignore', divide='ignore'):
        column_base = np.where(base_valid, image[base], 0.0).sum(axis=0) / base_valid.sum(axis=0)
    column_base = np.nan_to_num(column_base)
    sig_valid = valid[sig]
    return (np.where(sig_valid, image[sig] - column_base, 0.0)).sum(axis=0)


def shade(axis, ranges, color, label):
    for idx, (first, last) in enumerate(ranges):
        axis.axvspan(first - 0.5, last + 0.5, color=color, alpha=0.25, label=label if idx == 0 else None)


def hlines(axis, ranges, color):
    for first, last in ranges:
        axis.axhline(first - 0.5, color=color, lw=0.8)
        axis.axhline(last + 0.5, color=color, lw=0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', default='mfx101404225')
    parser.add_argument('--run', type=int, default=329)
    parser.add_argument('--det', default='epix100_0')
    parser.add_argument('--max-events', type=int, default=0, help='0 = all')
    parser.add_argument('--step', type=int, default=1, help='use every Nth event (speed)')
    parser.add_argument('--nsigma', type=float, default=5.0, help='hit threshold in units of noise sigma')
    parser.add_argument('--metric', choices=['mean', 'hits'], default='mean',
                        help='row profile used for automatic band finding')
    parser.add_argument('--frac', type=float, default=0.1,
                        help='band edge at floor + frac*(peak-floor) of the smoothed profile')
    parser.add_argument('--smooth', type=int, default=5, help='smoothing width (rows) of the profile')
    parser.add_argument('--guard', type=int, default=10, help='rows between signal band and baseline')
    parser.add_argument('--min-baseline-rows', type=int, default=20)
    parser.add_argument('--signal-rows', type=int, nargs='+', metavar='ROW',
                        help='manual signal range(s): first last [first last ...] (inclusive)')
    parser.add_argument('--baseline-rows', type=int, nargs='+', metavar='ROW',
                        help='manual baseline range(s): first last [first last ...] (inclusive)')
    parser.add_argument('--outdir', default='.')
    parser.add_argument('--show', action='store_true', help='also open the plot window')
    parser.add_argument('--reuse', action='store_true',
                        help='load roi_<det>_run<run>_accum.npz from a previous pass instead of reading '
                             'the data again (fast; for re-choosing ROIs)')
    args = parser.parse_args()
    if not args.show:
        matplotlib.use('Agg')

    os.makedirs(args.outdir, exist_ok=True)
    stem = os.path.join(args.outdir, 'roi_%s_run%d' % (args.det, args.run))
    cache = stem + '_accum.npz'
    if args.reuse and os.path.exists(cache):
        with np.load(cache) as saved:
            mean_img, hits, valid = saved['mean_img'], saved['hits'], saved['valid']
            used, threshold = int(saved['used']), float(saved['threshold'])
        print('reused accumulated data from %s (%d events)' % (cache, used))
    else:
        mean_img, hits, valid, used, threshold = accumulate(args)
        np.savez_compressed(cache, mean_img=mean_img, hits=hits, valid=valid,
                            used=used, threshold=threshold)
        print('saved accumulated data to %s' % cache)
    nrows, ncols = mean_img.shape
    valid_rows = valid.any(axis=1)
    blocks = contiguous_ranges(np.where(valid_rows)[0])
    print('image shape %s ; valid row blocks %s' % (mean_img.shape, blocks))

    mean_prof = row_profile(mean_img, valid)
    hit_prof = row_profile(hits / used, valid)
    profile = mean_prof if args.metric == 'mean' else hit_prof

    band, peak_row, contrast, smoothed, level = find_signal_band(profile, valid_rows, args.frac, args.smooth)
    if args.signal_rows:
        signal_ranges = [list(pair) for pair in zip(args.signal_rows[::2], args.signal_rows[1::2])]
        source = 'manual'
    else:
        signal_ranges = [band]
        source = 'auto'
    print('signal rows (%s): %s   [auto: peak row %d, contrast %.1f sigma]'
          % (source, signal_ranges, peak_row, contrast))
    if source == 'auto' and contrast < 5:
        print('WARNING: weak contrast; the band may not be real.  Inspect the plots and '
              'consider --metric hits or --signal-rows.')

    if args.baseline_rows:
        baseline_ranges = [list(pair) for pair in zip(args.baseline_rows[::2], args.baseline_rows[1::2])]
    else:
        baseline_ranges = choose_baseline(signal_ranges, valid_rows, blocks, args.guard,
                                          args.min_baseline_rows)
    print('baseline rows: %s' % baseline_ranges)

    spectrum = spectrum_1d(mean_img, valid, signal_ranges, baseline_ranges)

    result = {
        'exp': args.exp, 'run': args.run, 'det': args.det,
        'events_used': used, 'step': args.step,
        'image_shape': [nrows, ncols], 'fast_axis': 1, 'slow_axis': 0,
        'valid_row_blocks': blocks,
        'signal_rows': signal_ranges, 'signal_source': source,
        'baseline_rows': baseline_ranges,
        'auto': {'metric': args.metric, 'peak_row': peak_row, 'contrast_sigma': contrast,
                 'frac': args.frac, 'smooth': args.smooth, 'guard': args.guard},
        'hit_threshold': threshold, 'nsigma': args.nsigma,
        'note': 'row ranges are inclusive [first, last] in the det.raw.image() frame',
    }
    with open(stem + '.json', 'w') as handle:
        json.dump(result, handle, indent=2, default=json_default)

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    show = np.where(valid, mean_img, np.nan)
    axs[0, 0].imshow(show, vmin=np.nanpercentile(show, 1), vmax=np.nanpercentile(show, 99.5),
                     interpolation='nearest', aspect='auto')
    hlines(axs[0, 0], signal_ranges, 'red')
    hlines(axs[0, 0], baseline_ranges, 'cyan')
    axs[0, 0].set_title('mean calib image (%d events)' % used)
    axs[0, 1].imshow(hits / used, vmin=0, vmax=max(np.percentile(hits / used, 99.5), 1e-6),
                     interpolation='nearest', aspect='auto')
    hlines(axs[0, 1], signal_ranges, 'red')
    hlines(axs[0, 1], baseline_ranges, 'cyan')
    axs[0, 1].set_title('hit fraction (> %.3f = %.1f sigma)' % (threshold, args.nsigma))

    rows = np.arange(nrows)
    for axis, prof, name in ((axs[1, 0], mean_prof, 'mean'), (axs[1, 1], hit_prof, 'hit fraction')):
        axis.plot(rows, prof, lw=0.7, color='gray', label='row %s' % name)
        axis.plot(rows, smooth(prof, args.smooth), lw=1.2, color='black', label='smoothed')
        if (name == 'mean') == (args.metric == 'mean'):
            axis.axhline(level, color='orange', ls='--', lw=0.8, label='band threshold')
        shade(axis, signal_ranges, 'red', 'signal')
        shade(axis, baseline_ranges, 'cyan', 'baseline')
        axis.set_xlabel('slow-axis row')
        axis.set_title('row profile: %s' % name)
        axis.legend(fontsize=8)

    axs[1, 2].plot(np.arange(ncols), spectrum, lw=0.8)
    axs[1, 2].set_xlabel('fast-axis pixel')
    axs[1, 2].set_title('1D spectrum of mean image (signal - column baseline)')

    axs[0, 2].axis('off')
    summary = ('exp %s run %d  %s\nevents used: %d (step %d)\n\nsignal rows (%s): %s\n'
               'baseline rows: %s\n\nauto peak row: %d\ncontrast: %.1f sigma\nvalid row blocks: %s'
               % (args.exp, args.run, args.det, used, args.step, source, signal_ranges,
                  baseline_ranges, peak_row, contrast, blocks))
    axs[0, 2].text(0.0, 1.0, summary, va='top', family='monospace', fontsize=10)

    fig.tight_layout()
    fig.savefig(stem + '.png', dpi=80)
    print('wrote %s.json and %s.png' % (stem, stem))
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
