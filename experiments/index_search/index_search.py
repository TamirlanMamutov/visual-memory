"""Training-free index search for "where did I last see this object?" (prototype).

Index (query-independent, built once per video): DINOv2-base patch features of every 5-fps frame,
long side `RES` px (patches of 14 px), L2-normalised, fp16, kept on the CPU.

Query: the object's patches in the query image (SAM mask from the box, as EAGLE builds its query),
their L2-normalised features as prototypes. Each indexed patch gets a similarity to the prototypes
(`mode`: cosine to the mean prototype, or max / top-k mean over prototypes); a frame's score is its best
patch, its box the connected region around that patch above `region` x the frame's best score.
Scores are rescaled per query to [0, 1] (median -> 0, max -> 1) and the response track is picked with
EAGLE's own rule (eagle.infer.track_from_trace: median filter, last peak >= 0.8 x max).

Nothing is trained; DINOv2 and SAM are Meta's public weights already used by the project.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Backbone:
    def __init__(self, dev, name='facebook/dinov2-base'):
        from transformers import Dinov2Model
        self.model = Dinov2Model.from_pretrained(name).to(dev).eval().half()
        self.dev = dev

    def grid(self, w, h, res):
        s = res / max(w, h)
        return max(1, round(w * s / 14)), max(1, round(h * s / 14))      # patches across, down

    @torch.no_grad()
    def __call__(self, imgs, res):
        """imgs: list of HxWx3 uint8 RGB (same size) -> [B, gh, gw, C] normalised fp16 features."""
        h, w = imgs[0].shape[:2]
        gw, gh = self.grid(w, h, res)
        x = torch.from_numpy(np.stack(imgs)).to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(gh * 14, gw * 14), mode='bilinear', antialias=True, align_corners=False)
        x = ((x - MEAN.to(self.dev)) / STD.to(self.dev)).half()
        out = self.model(pixel_values=x).last_hidden_state[:, 1:]               # drop CLS
        return F.normalize(out.float(), dim=-1).half().view(len(imgs), gh, gw, -1)


class VideoIndex:
    """Patch features of every frame: feats [T, gh, gw, C] fp16 (CPU), plus the decoded frame size."""

    def __init__(self, backbone, res=518):
        self.bb, self.res = backbone, res
        self.feats, self.frames, self.size, self.seconds = None, [], None, 0.0

    def build(self, frame_iter, batch=16):
        t0 = time.time()
        chunks, buf, fnos = [], [], []
        for f, img in frame_iter:
            self.size = (img.shape[1], img.shape[0])
            buf.append(img); fnos.append(f)
            if len(buf) == batch:
                chunks.append(self.bb(buf, self.res).cpu()); buf = []
        if buf:
            chunks.append(self.bb(buf, self.res).cpu())
        self.feats = torch.cat(chunks) if chunks else None
        self.frames = fnos
        self.seconds = time.time() - t0
        return self

    def nbytes(self):
        return self.feats.numel() * 2 if self.feats is not None else 0


def query_prototypes(backbone, img, box, sam, res):
    """Features of the patches covered by the object's mask (at least the box centre's patch)."""
    f = backbone([img], res)[0].float()                                         # [gh, gw, C]
    gh, gw = f.shape[:2]
    if sam is not None:
        mask = sam(img, box).astype(np.float32)
    else:
        mask = np.zeros(img.shape[:2], np.float32)
        x1, y1, x2, y2 = [int(round(v)) for v in box]; mask[y1:y2, x1:x2] = 1
    m = F.adaptive_avg_pool2d(torch.from_numpy(mask)[None, None], (gh, gw))[0, 0]
    sel = m >= 0.5
    if not sel.any():
        sel = m >= m.max() * 0.999
    return F.normalize(f[sel.to(f.device)], dim=-1)                              # [K, C]


@torch.no_grad()
def search(index, protos, mode='mean', region=0.9, chunk=256):
    """-> raw per-frame scores (list) and boxes {frame: [x1, y1, x2, y2] in decoded pixels}."""
    dev = protos.device
    P = protos.half()
    if mode == 'mean':
        P = F.normalize(protos.mean(0, keepdim=True), dim=-1).half()
    T, gh, gw, C = index.feats.shape
    sx, sy = index.size[0] / gw, index.size[1] / gh
    scores, boxes = [], {}
    for a in range(0, T, chunk):
        x = index.feats[a:a + chunk].to(dev, non_blocking=True)                 # [t, gh, gw, C]
        sim = x.view(-1, C) @ P.T                                               # [t*gh*gw, K]
        if mode == 'mean' or sim.shape[1] == 1:
            s = sim[:, 0]
        elif mode == 'max':
            s = sim.max(1).values
        else:                                                                   # 'top5': mean of the 5 best prototypes
            s = sim.topk(min(5, sim.shape[1]), dim=1).values.mean(1)
        s = s.float().view(-1, gh, gw)
        s = F.avg_pool2d(s[:, None], 3, 1, 1)[:, 0] * 0.5 + s * 0.5             # light spatial smoothing
        for i in range(s.shape[0]):
            m = s[i]; best = float(m.max()); scores.append(best)
            iy, ix = divmod(int(m.argmax()), gw)
            on = (m >= region * best).cpu().numpy().astype(np.uint8)
            import cv2
            _, lab = cv2.connectedComponents(on, connectivity=8)
            ys, xs = np.nonzero(lab == lab[iy, ix])
            boxes[index.frames[a + i]] = [xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy]
    return scores, boxes


def to_trace(index, scores, boxes, n_frames, floor=0.5):
    """Raw scores -> EAGLE-style trace: rescaled so the median frame is 0 and the best is 1 (frames below
    `floor` of the way up count as no detection), boxes for frames with a score."""
    s = np.asarray(scores, dtype=float)
    live = s[s > 0] if (s > 0).any() else s                 # frames a rule suppressed (score 0) don't count
    lo, hi = np.median(live), s.max()
    z = np.clip((s - lo) / max(1e-6, hi - lo), 0, 1)
    z[z < floor] = 0
    out = [0.0] * n_frames
    bx = []
    for i, f in enumerate(index.frames):
        if f < n_frames and z[i] > 0:
            out[f] = round(float(z[i]), 6)
            bx.append([f] + [round(float(v), 2) for v in boxes[f]])
    return dict(scores=out, boxes=bx)
