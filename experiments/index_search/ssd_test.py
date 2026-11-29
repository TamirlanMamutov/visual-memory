"""Index search on the manual test's SSD video (IMG_7017, 2026-11-28): the SSD was last seen on the laptop,
frames 53-57 (boxes marked by hand). Queries: the close-up photo (boxed and whole) and a box on frame 14."""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'VQLoC')); sys.path.insert(0, str(Path(__file__).parent))
import eagle.data as D                                      # noqa: E402
import eagle_manual as M                                    # noqa: E402
from eagle.infer import track_from_trace                    # noqa: E402
from compare import VARIANTS, raw_frames                    # noqa: E402
from index_search import Backbone, VideoIndex, query_prototypes, search, to_trace   # noqa: E402

CLIP, N = 'IMG_7017-20261128-223217', 132
G = {53: [1270, 410, 1365, 500], 55: [895, 365, 985, 455], 57: [455, 395, 545, 470]}
G[54] = [(a + b) / 2 for a, b in zip(G[53], G[55])]; G[56] = [(a + b) / 2 for a, b in zip(G[55], G[57])]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main(res=518):
    dev = torch.device('cuda')
    bb, sam = Backbone(dev), D.SamMasker(dev)
    with raw_frames():
        rd = D.ClipReader(CLIP, (1440, 810))
        f14 = dict(rd.frames([14]))[14]
        idx = VideoIndex(bb, res).build(rd.all_frames(N))
        rd.close()
    print(f'index: {len(idx.frames)} frames in {idx.seconds:.1f} s, {idx.nbytes() / 2**20:.0f} MB')
    photo = np.asarray(Image.open(M.PHOTOS / 'photo-20261128-223321-93ca.jpg').convert('RGB'))
    queries = {'photo, boxed': (photo, [67, 267, 1333, 883]), 'photo, whole': (photo, [0, 0, 1600, 1200]),
               'frame 14 box': (f14, [655, 490, 800, 620])}
    for qn, (img, box) in queries.items():
        t0 = time.time()
        protos = query_prototypes(bb, img, box, sam, res)
        for v in VARIANTS:
            scores, boxes = search(idx, protos, v['mode'])
            if v['crop'] and qn.startswith('frame'):
                scores = [0.0 if f <= 14 else x for f, x in zip(idx.frames, scores)]
            elif v['crop']:
                continue
            tr = to_trace(idx, scores, boxes, N, v['floor'])
            with contextlib.redirect_stdout(io.StringIO()):
                t = track_from_trace(tr)
            span = [t.bboxes[0].fno, t.bboxes[-1].fno] if t.bboxes else None
            hit = sum(1 for f in G if f in boxes and iou(boxes[f], G[f]) > 0.3)
            s = np.asarray(scores); top = [int(i) for i in np.argsort(-s)[:5]]
            ok = bool(span and 50 <= span[1] <= 59)
            print(f'{qn:14s} {json.dumps(v, sort_keys=True):32s} answer {span} {"RIGHT" if ok else "wrong"} | SSD boxed on {hit}/5 true frames | top frames {top}')
        print(f'   query + 9 searches: {time.time() - t0:.2f} s')


if __name__ == '__main__':
    main()
