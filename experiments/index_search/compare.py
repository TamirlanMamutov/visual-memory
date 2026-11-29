"""Index search vs EAGLE on VQ2D val queries.

Queries: the 100 used for the component-box check (one per clip, query frame <= 600, seed 0) as the report
set, and the next 40 clips as a development set on which the index settings are chosen. EAGLE's numbers
for the same 100 queries come from that check (eagle-20261114-002928, the manual test's default model).

  python experiments/index_search/compare.py [--res 518] [--dev 40] [--report 100] [--out output/index-search]
"""
import argparse
import contextlib
import io
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'VQLoC')); sys.path.insert(0, str(Path(__file__).parent))
import eagle.data as D                                      # noqa: E402
import eagle_manual as M                                    # noqa: E402
from eagle.infer import track_from_trace                    # noqa: E402
from eagle_demo import query_stats                          # noqa: E402
from index_search import Backbone, VideoIndex, query_prototypes, search, to_trace   # noqa: E402

# crop: run 6's rule, frames up to the query's own frame score 0 when it comes before the search frame (a
# frame query matches itself best). Not applied to photo queries, which have no frame.
VARIANTS = [dict(mode=m, floor=fl, crop=c) for m in ('mean', 'max', 'top5') for fl in (0.3, 0.5, 0.7) for c in (False, True)]


def pick_queries(n_report, n_dev):
    val = M.val_queries()
    rng = random.Random(0)
    byclip = {}
    for r in val.values():
        if r['query_frame'] <= 600 and D.clip_path(r['clip_uid']).exists():
            byclip.setdefault(r['clip_uid'], []).append(r)
    clips = sorted(byclip); rng.shuffle(clips)
    picked = [rng.choice(byclip[c]) for c in clips[:n_report]]      # same draws as the earlier checks
    dev = [byclip[c][0] for c in clips[n_report:n_report + n_dev]]
    return picked, dev


@contextlib.contextmanager
def raw_frames():
    """ClipReader yields decoded frames unchanged (no 448 letterbox)."""
    orig = D.letterbox
    D.letterbox = lambda img, size=D.SIZE: (img, 1.0)
    try:
        yield
    finally:
        D.letterbox = orig


def closeup(img, box, k=2.0):
    x1, y1, x2, y2 = box; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * k
    H, W = img.shape[:2]
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return np.ascontiguousarray(img[b:d, a:c]), [x1 - a, y1 - b, x2 - a, y2 - b]


def as_pred(t):
    return dict(score=t.score, bboxes=[[b.fno, b.x1, b.y1, b.x2, b.y2] for b in t.bboxes])


def run_query(bb, sam, r, res, photos=(False,)):
    """Index the clip up to the query frame once, search with every variant (and query kind) ->
    [{variant: stats} per entry of photos], timings."""
    with raw_frames():
        rd = D.ClipReader(r['clip_uid'], r['orig_size'])
        w = rd.frame_size[0]
        qimg = dict(rd.frames([r['visual_crop'][0]]))[r['visual_crop'][0]]
        idx = VideoIndex(bb, res).build(rd.all_frames(r['query_frame']))
        rd.close()
    s = w / r['orig_size'][0]                                        # annotation px -> decoded px
    box0 = [v * s for v in r['visual_crop'][1]]
    results = []
    for photo in photos:
      qimg_, box = closeup(qimg, box0) if photo else (qimg, box0)
      t0 = time.time()
      protos = query_prototypes(bb, qimg_, box, sam, res)
      out = {}
      raw = {}
      for v in VARIANTS:
        key = (v['mode'],)
        if key not in raw:
            raw[key] = search(idx, protos, v['mode'])
        scores, boxes = raw[key]
        f0 = r['visual_crop'][0]
        if v['crop'] and not photo and f0 < r['query_frame']:
            scores = [0.0 if f <= f0 else x for f, x in zip(idx.frames, scores)]
        tr = to_trace(idx, scores, {f: [c / s for c in b] for f, b in boxes.items()}, r['query_frame'], v['floor'])
        with contextlib.redirect_stdout(io.StringIO()):
            t = track_from_trace(tr)
        out[json.dumps(v, sort_keys=True)] = query_stats(r, as_pred(t)) | dict(span=[t.bboxes[0].fno, t.bboxes[-1].fno] if t.bboxes else None)
      results.append(out)
    return results, dict(frames=len(idx.frames), index_s=idx.seconds, search_s=(time.time() - t0) / len(raw), mb=idx.nbytes() / 2**20)


def summary(rows, v):
    s = [r[v] for r in rows]
    return 100 * np.mean([x['success'] for x in s]), np.mean([x['stiou'] for x in s]), np.mean([x['tiou'] for x in s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=518)
    ap.add_argument('--dev', type=int, default=40)
    ap.add_argument('--report', type=int, default=100)
    ap.add_argument('--out', default=str(HERE / 'output' / 'index-search'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev_t = torch.device('cuda')
    bb = Backbone(dev_t)
    sam = D.SamMasker(dev_t)
    report, dev = pick_queries(a.report, a.dev)
    res = {}
    for name, qs in (('dev', dev), ('report', report)):
        rows, times = [], []
        for i, r in enumerate(qs):
            sts, tm = run_query(bb, sam, r, a.res, (False, True) if name == 'report' else (False,))
            rows.append(sts[0]); times.append(tm)
            if name == 'report':
                res.setdefault('report_photo', []).append(sts[1])
            print(f'{name} {i + 1}/{len(qs)} {r["key"]} frames {tm["frames"]} index {tm["index_s"]:.1f}s search {tm["search_s"]:.2f}s', flush=True)
        res[name] = rows; res[name + '_times'] = times
        pickle.dump(res, open(out / f'compare-res{a.res}.pkl', 'wb'))
    best = max((json.dumps(v, sort_keys=True) for v in VARIANTS), key=lambda v: summary(res['dev'], v)[0])
    print('\nsettings (dev Succ / report Succ):')
    for v in (json.dumps(v, sort_keys=True) for v in VARIANTS):
        print(f'  {v}: dev {summary(res["dev"], v)[0]:.1f}  report {summary(res["report"], v)[0]:.1f}{"   <- chosen on dev" if v == best else ""}')
    eagle = pickle.load(open(out / 'eagle-100.pkl', 'rb'))   # EAGLE on the same queries, from the component-box check
    keys = [r['key'] for r in report]
    def e(flag, t):
        s = [eagle[(flag, f'{k}|{t}')] for k in keys]
        return 100 * np.mean([x['success'] for x in s]), np.mean([x['stiou'] for x in s]), np.mean([x['tiou'] for x in s])
    tm = res['report_times']
    print(f'\nreport set ({len(keys)} queries)          Succ    stIoU   tIoU')
    print('  EAGLE, paper boxes       query = frame  %5.1f  %.3f  %.3f' % e(False, 'A'))
    print('  EAGLE, component boxes   query = frame  %5.1f  %.3f  %.3f' % e(True, 'A'))
    print('  index search (chosen)    query = frame  %5.1f  %.3f  %.3f' % summary(res['report'], best))
    print('  EAGLE, component boxes   query = photo  %5.1f  %.3f  %.3f' % e(True, 'C'))
    print('  index search (chosen)    query = photo  %5.1f  %.3f  %.3f' % summary(res['report_photo'], best))
    fr = sum(t['frames'] for t in tm)
    print(f'\nindex: {sum(t["index_s"] for t in tm) / fr * 1000:.1f} ms per frame (decode + DINOv2), '
          f'{sum(t["mb"] for t in tm) / fr:.2f} MB per frame; search {np.mean([t["search_s"] for t in tm]):.2f} s per query '
          f'(mean {fr / len(tm):.0f} frames)')
    a_win = sum(res['report'][i][best]['success'] > eagle[(True, f'{k}|A')]['success'] for i, k in enumerate(keys))
    a_lose = sum(res['report'][i][best]['success'] < eagle[(True, f'{k}|A')]['success'] for i, k in enumerate(keys))
    print(f'per query vs EAGLE (component boxes, frame query): index found {a_win} that EAGLE missed, missed {a_lose} that EAGLE found')


if __name__ == '__main__':
    main()
