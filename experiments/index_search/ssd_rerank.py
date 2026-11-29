"""Re-ranking on the SSD video: EAGLE (the manual test's default model, through the running server on
port 8765) for three queries, then DINOv2 similarity of each candidate sighting. Right = frames 50-59."""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'VQLoC')); sys.path.insert(0, str(Path(__file__).parent))
import eagle.data as D                                      # noqa: E402
import eagle_manual as M                                    # noqa: E402
import rerank as R                                          # noqa: E402

B = 'http://127.0.0.1:8765'
CLIP = 'IMG_7017-20261128-223217'


def run(d):
    get = lambda p: json.load(urllib.request.urlopen(B + p))
    urllib.request.urlopen(urllib.request.Request(B + '/api/run', json.dumps(d).encode(), {'Content-Type': 'application/json'}, method='POST'))
    while (j := get('/api/status')['job'])['state'] == 'running':
        time.sleep(0.3)
    return j['result']['pred']


ck = [c['path'] for c in json.load(urllib.request.urlopen(B + '/api/checkpoints')) if c['group'] == 'trained'][0]
dev = torch.device('cuda'); bb, sam = R.Backbone(dev), D.SamMasker(dev)
photo = np.asarray(Image.open(M.PHOTOS / 'photo-20261128-223321-93ca.jpg').convert('RGB'))
rec = dict(key='ssd', clip_uid=CLIP, orig_size=(1440, 810), query_frame=132, visual_crop=(14, [655, 490, 800, 620]),
           object_title='ssd', response_track=[(53, [1270, 410, 1365, 500]), (55, [895, 365, 985, 455]), (57, [455, 395, 545, 470])])
Q = {'photo, boxed': (dict(photo='photo-20261128-223321-93ca', crop_box=[67, 267, 1333, 883]), (photo, [67, 267, 1333, 883])),
     'photo, whole': (dict(photo='photo-20261128-223321-93ca', crop_box=[0, 0, 1600, 1200]), (photo, [0, 0, 1600, 1200])),
     'frame 14 box': (dict(crop_frame=14, crop_box=[655, 490, 800, 620]), None)}
for name, (req, qimg) in Q.items():
    pred = run(dict(clip=CLIP, query_frame=132, checkpoint=ck, **req))
    cs = R.score_candidates(bb, sam, [(rec, pred, qimg)])[0]
    print(name)
    for c in sorted(cs, key=lambda c: -c['sim']):
        ok = 50 <= c['hi'] <= 59
        print(f"   frames {c['lo']:3d}-{c['hi']:3d}  model conf {c['conf']:.2f}  appearance {c['sim']:.2f}  {'answer' if c['answer'] else '      '}  {'<- the SSD on the laptop' if ok else ''}")
