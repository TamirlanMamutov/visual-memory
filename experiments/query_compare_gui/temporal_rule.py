"""Same window5/peak.8 box-track rule, with JSON output directly.
Adapted from this repository at be70872c; no evaluator dependency for live use.
"""
import numpy as np

def track_from_trace(trace, window=5, peak=0.8, extend=None, gap=0, pick='last'):
    """Per-frame confidences -> response track.

    Paper rule (the defaults): median filter (window 5) -> peaks -> threshold 0.8 x max peak ->
    the last peak above it, extended while the smoothed score stays above the threshold.
    extend: extend while above extend x max peak instead (hysteresis; must be <= peak).
    gap: bridge up to this many consecutive frames below the extension threshold.
    pick: 'last' peak above the threshold, or the 'best' (highest) peak."""
    s = np.asarray(trace['scores'], dtype=float); n = len(s)
    if n == 0 or s.max() <= 0:
        return dict(score=0.,bboxes=[])
    h = window // 2
    pad = np.pad(s, h, mode='edge')
    sm = np.median(np.stack([pad[i:i + n] for i in range(2 * h + 1)]), 0)
    peaks = [i for i in range(n) if sm[i] > 0 and sm[i] >= sm[max(0, i - 1)] and sm[i] >= sm[min(n - 1, i + 1)]]
    if not peaks:
        return dict(score=0.,bboxes=[])
    top = max(sm[p] for p in peaks)
    thr, ext = peak * top, (peak if extend is None else extend) * top
    if pick == 'best':
        centre = max(p for p in peaks if sm[p] == top)
    else:
        centre = max(p for p in peaks if sm[p] >= thr)

    def grow(j, step):
        while True:
            k = next((j + step * d for d in range(1, gap + 2) if 0 <= j + step * d < n and sm[j + step * d] >= ext), None)
            if k is None:
                return j
            j = k
    start, end = grow(centre, -1), grow(centre, 1)
    boxes = {b[0]: b[1:] for b in trace['boxes']}
    bboxes, last = [], None
    for fno in range(start, end + 1):
        b = boxes.get(fno, last)
        if b is None:
            b = next((boxes[k] for k in range(fno, end + 1) if k in boxes), None)
        if b is None:
            continue
        last = b
        bboxes.append([fno]+list(b))
    return dict(score=float(sm[start:end + 1].max()),bboxes=bboxes)

def track_to_json(track):return track
