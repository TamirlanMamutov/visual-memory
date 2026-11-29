"""Re-rank EAGLE's candidate sightings with DINOv2 appearance similarity to the query.

For every query, the candidates are EAGLE's answer (its response track) and up to 4 other moments it was
confident about: peaks of the median-smoothed trace (window 5), each grown while above 0.8 x its peak,
not overlapping each other or the answer (the manual test's "Other possible sightings"). Each candidate
keeps EAGLE's confidence (the track score / smoothed peak) and gets an appearance similarity: cosine
between the query object's mean DINOv2 patch feature (SAM mask) and the mean feature of the patches in
the candidate's box on its most confident frame. Every candidate's own track is scored against the
ground truth once, so selection rules are compared offline.

  python experiments/index_search/rerank.py frames      # all val queries, saved EAGLE traces (no EAGLE run)
  python experiments/index_search/rerank.py photos      # 140 close-up 'photo' queries (EAGLE is rerun)
  python experiments/index_search/rerank.py report      # selection rules: tuned on one half, reported on the other
"""
import contextlib
import hashlib
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'VQLoC')); sys.path.insert(0, str(Path(__file__).parent))
import eagle.data as D                                      # noqa: E402
import eagle_demo as E                                      # noqa: E402
from compare import closeup, pick_queries, raw_frames       # noqa: E402
from index_search import Backbone                           # noqa: E402

RUN = HERE / 'output' / 'eagle-20261114-002928'
OUT = HERE / 'output' / 'index-search'
RES = 518


def smooth(sc):
    n = len(sc); pad = np.pad(np.asarray(sc, float), 2, mode='edge')
    return np.median(np.stack([pad[i:i + n] for i in range(5)]), 0)


def candidates(pred, max_other=4):
    """[answer, others...] as dicts: lo, hi, f (best frame), box (annotation px), conf, bboxes (its track)."""
    tr = pred['trace']; sc = np.asarray(tr['scores'], float); n = len(sc)
    bx = {b[0]: b[1:] for b in tr['boxes']}
    out = []
    if pred['bboxes']:
        fr = [b[0] for b in pred['bboxes']]
        f = max((b for b in pred['bboxes']), key=lambda b: sc[b[0]] if b[0] < n else 0)
        out.append(dict(lo=fr[0], hi=fr[-1], f=f[0], box=f[1:], conf=pred['score'], bboxes=pred['bboxes'], answer=True))
    if n == 0:
        return out
    sm = smooth(sc)
    peaks = [i for i in range(n) if sm[i] > 0 and sm[i] >= sm[max(0, i - 1)] and sm[i] >= sm[min(n - 1, i + 1)]]
    peaks.sort(key=lambda i: -sm[i])
    taken = [(c['lo'], c['hi']) for c in out]
    others = 0
    for p in peaks:
        if others >= max_other:
            break
        lo = hi = p; thr = 0.8 * sm[p]
        while lo > 0 and sm[lo - 1] >= thr: lo -= 1
        while hi < n - 1 and sm[hi + 1] >= thr: hi += 1
        if any(lo <= b + 2 and hi >= a - 2 for a, b in taken):
            continue
        fs = [i for i in range(lo, hi + 1) if i in bx]
        if not fs:
            continue
        f = max(fs, key=lambda i: sc[i])
        taken.append((lo, hi)); others += 1
        out.append(dict(lo=lo, hi=hi, f=f, box=bx[f], conf=float(sm[p]), answer=False,
                        bboxes=[[i] + bx[i] for i in fs]))
    return out


@torch.no_grad()
def box_feature(feat, box, size):
    """Mean of the (normalised) patch features whose centres fall in box (decoded px); the centre patch if none."""
    gh, gw = feat.shape[:2]
    xs = (torch.arange(gw, device=feat.device) + 0.5) * size[0] / gw
    ys = (torch.arange(gh, device=feat.device) + 0.5) * size[1] / gh
    m = (ys[:, None] >= box[1]) & (ys[:, None] <= box[3]) & (xs[None] >= box[0]) & (xs[None] <= box[2])
    if not m.any():
        cy = min(gh - 1, int((box[1] + box[3]) / 2 / size[1] * gh)); cx = min(gw - 1, int((box[0] + box[2]) / 2 / size[0] * gw))
        m[cy, cx] = True
    return F.normalize(feat[m].float().mean(0), dim=0)


@torch.no_grad()
def query_feature(bb, sam, img, box):
    f = bb([img], RES)[0].float(); gh, gw = f.shape[:2]
    mask = sam(img, box).astype(np.float32)
    m = F.adaptive_avg_pool2d(torch.from_numpy(mask)[None, None], (gh, gw))[0, 0].to(f.device)
    sel = m >= 0.5
    if not sel.any():
        sel = m >= m.max() * 0.999
    return F.normalize(F.normalize(f[sel], dim=-1).mean(0), dim=0)


def score_candidates(bb, sam, items):
    """items: [(rec, pred, query_img or None)] of ONE clip -> per query: list of candidates with sim and stats."""
    rec0 = items[0][0]
    want = set()
    cands = []
    for rec, pred, qimg in items:
        cs = candidates(pred)
        cands.append(cs)
        want |= {c['f'] for c in cs}
        if qimg is None:
            want.add(rec['visual_crop'][0])
    with raw_frames():
        rd = D.ClipReader(rec0['clip_uid'], rec0['orig_size'])
        frames = dict(rd.frames(sorted(want)))
        w = rd.frame_size[0]; size = rd.frame_size
        rd.close()
    s = w / rec0['orig_size'][0]
    feats = {}
    keys = sorted(f for f in want if f in frames)
    for a in range(0, len(keys), 16):
        out = bb([frames[f] for f in keys[a:a + 16]], RES)
        feats.update({f: out[i] for i, f in enumerate(keys[a:a + 16])})
    res = []
    for (rec, pred, qimg), cs in zip(items, cands):
        if qimg is None:
            f0 = rec['visual_crop'][0]
            if f0 not in frames:
                res.append(None); continue
            q = query_feature(bb, sam, frames[f0], [v * s for v in rec['visual_crop'][1]])
        else:
            q = query_feature(bb, sam, qimg[0], qimg[1])
        for c in cs:
            c['sim'] = float(box_feature(feats[c['f']], [v * s for v in c['box']], size) @ q) if c['f'] in feats else 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                c['stats'] = E.query_stats(rec, dict(score=c['conf'], bboxes=c['bboxes']))
            del c['bboxes']
        res.append(cs)
    return res


def frames_mode():
    preds = E.load_predictions(RUN); recs = E.records('val')
    keys = [k for k in preds if k in recs and recs[k]['response_track'] and preds[k].get('trace')]
    byclip = {}
    for k in keys:
        byclip.setdefault(recs[k]['clip_uid'], []).append(k)
    out_f = OUT / 'rerank-frames.pkl'
    done = pickle.load(open(out_f, 'rb')) if out_f.exists() else {}
    dev = torch.device('cuda'); bb, sam = Backbone(dev), D.SamMasker(dev)
    t0 = time.time()
    for i, (clip, ks) in enumerate(sorted(byclip.items())):
        if all(k in done for k in ks):
            continue
        try:
            res = score_candidates(bb, sam, [(recs[k], preds[k], None) for k in ks])
        except Exception as e:                                          # an undecodable clip: skip, say so
            print(f'  {clip}: {type(e).__name__}: {e}', flush=True); continue
        done.update({k: r for k, r in zip(ks, res) if r is not None})
        if i % 20 == 0:
            pickle.dump(done, open(out_f, 'wb'))
            print(f'{i + 1}/{len(byclip)} clips, {len(done)} queries, {time.time() - t0:.0f} s', flush=True)
    pickle.dump(done, open(out_f, 'wb'))
    print(f'done: {len(done)} queries in {time.time() - t0:.0f} s', flush=True)


def photos_mode():
    """EAGLE (paper boxes, as in the saved traces) on 2x close-ups of the crop as 'photos'; then candidates."""
    import eagle_manual as M
    from eagle.infer import run_inference
    report, devq = pick_queries(100, 40)
    qs = devq + report
    ck = str(M.CK_DIR / 'eagle-20261114-002928' / 'last.pt')
    M.ENGINE.load(ck); model, args, sam_e, dev = M.ENGINE.model, M.ENGINE.args, M.ENGINE.sam, M.ENGINE.dev
    args.box_component = False
    bb = Backbone(dev)
    out = {}
    t0 = time.time()
    for i, r in enumerate(qs):
        with raw_frames():
            rd = D.ClipReader(r['clip_uid'], r['orig_size'])
            img = dict(rd.frames([r['visual_crop'][0]]))[r['visual_crop'][0]]; w = rd.frame_size[0]; rd.close()
        s = w / r['orig_size'][0]
        cu, cbox = closeup(img, [v * s for v in r['visual_crop'][1]])
        rr = dict(r, key=r['key'] + '|C', query_image=cu, visual_crop=(-1, cbox))
        with tempfile_dir() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run_inference(model, [rr], sam_e, dev, args, lambda *a: None, parts_dir=tmp)
            pred = json.loads((tmp / f'{r["clip_uid"]}.json').read_text(encoding='utf-8'))[rr['key']]
        res = score_candidates(bb, sam_e, [(r, pred, (cu, cbox))])[0]
        out[r['key']] = res
        print(f'{i + 1}/{len(qs)} {r["key"]} {time.time() - t0:.0f} s', flush=True)
    pickle.dump(dict(rows=out, dev=[r['key'] for r in devq], report=[r['key'] for r in report]), open(OUT / 'rerank-photos.pkl', 'wb'))


@contextlib.contextmanager
def tempfile_dir():
    import tempfile
    with tempfile.TemporaryDirectory(dir=OUT) as t:
        yield Path(t)


# ------------------------------------------------------------------------------- selection rules ----

def rules():
    """(rule, weight on similarity, crop): crop drops candidates ending at or before the query's own frame when
    that frame comes before the search frame (run 6's rule; a frame query matches its own moment best)."""
    out = [('paper', None, False)]
    for crop in (False, True):
        for w in (0.25, 0.5, 0.75, 1.0):
            out.append(('argmax', w, crop))
            for a in (0.9, 0.95):
                out.append((f'last@{a}', w, crop))
    return out


CROP = {}                                         # query key -> crop frame if it comes before the search frame


def choose(cs, rule, w, crop=False, key=None):
    if not cs:
        return None
    if rule == 'paper':
        return next((c for c in cs if c['answer']), None)
    if crop and key in CROP:
        cs = [c for c in cs if c['hi'] > CROP[key]] or cs
    comb = [(1 - w) * c['conf'] + w * c['sim'] for c in cs]
    if rule == 'argmax':
        return cs[int(np.argmax(comb))]
    a = float(rule.split('@')[1]); top = max(comb)
    return max((c for c, v in zip(cs, comb) if v >= a * top), key=lambda c: c['hi'])


def evaluate(rows, keys, rule, w, crop=False):
    st = []
    for k in keys:
        c = choose(rows.get(k) or [], rule, w, crop, k)
        st.append(c['stats'] if c else dict(success=0, stiou=0, tiou=0))
    return 100 * np.mean([x['success'] for x in st]), np.mean([x['stiou'] for x in st]), np.mean([x['tiou'] for x in st])


def report_mode():
    recs = E.records('val')
    CROP.update({k: r['visual_crop'][0] for k, r in recs.items() if r['visual_crop'][0] < r['query_frame']})
    rows = pickle.load(open(OUT / 'rerank-frames.pkl', 'rb'))
    keys = sorted(rows)
    half = {k: int(hashlib.md5(recs[k]['clip_uid'].encode()).hexdigest(), 16) % 2 for k in keys}
    print(f'frame queries with candidates: {len(keys)}')
    ceiling = 100 * np.mean([max((c['stats']['success'] for c in rows[k]), default=0) for k in keys])
    print(f'ceiling (some candidate is right): {ceiling:.1f}%   answer right: {evaluate(rows, keys, "paper", None, False)[0]:.1f}%')
    for tune_h in (0, 1):
        tune = [k for k in keys if half[k] == tune_h]; rep = [k for k in keys if half[k] != tune_h]
        best = max(rules(), key=lambda r: evaluate(rows, tune, *r)[0])
        b, p = evaluate(rows, rep, *best), evaluate(rows, rep, 'paper', None, False)
        print(f'tuned on half {tune_h} ({len(tune)}): chose {best}; on the other half ({len(rep)}): '
              f'paper Succ {p[0]:.2f} stIoU {p[1]:.3f} tIoU {p[2]:.3f} -> re-ranked Succ {b[0]:.2f} stIoU {b[1]:.3f} tIoU {b[2]:.3f}')
    print('all rules on all frame queries (for reference, not for choosing):')
    for r in rules():
        s = evaluate(rows, keys, *r); print(f'  {r}: Succ {s[0]:.2f} stIoU {s[2 - 1]:.3f}')
    pf = OUT / 'rerank-photos.pkl'
    if pf.exists():
        d = pickle.load(open(pf, 'rb')); prow = d['rows']
        best = max((r for r in rules() if not r[2]), key=lambda r: evaluate(prow, d['dev'], *r)[0])   # a photo has no frame: no crop rule
        print(f'\nphoto queries: chose {best} on {len(d["dev"])} dev queries; on the 100 report queries: '
              f'paper {evaluate(prow, d["report"], "paper", None, False)} -> re-ranked {evaluate(prow, d["report"], *best)}')
        print(f'  ceiling on report: {100 * np.mean([max((c["stats"]["success"] for c in prow[k] or []), default=0) for k in d["report"]]):.1f}%')


if __name__ == '__main__':
    {'frames': frames_mode, 'photos': photos_mode, 'report': report_mode}[sys.argv[1]]()
