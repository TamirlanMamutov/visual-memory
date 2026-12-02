"""EAGLE manual test: a local web page for trying the model on a query you make yourself.

Pick an Ego4D VQ2D query, any local Ego4D clip or a video of your own, scrub to a
frame, draw a box around an object, choose the last frame to search, and run
EAGLE. The page plays the video and overlays the predicted response track (and
the ground truth when the query comes from VQ2D).

  python eagle_manual.py             serve on http://127.0.0.1:8765 (or the next free port)
  python eagle_manual.py --open      also open the page in the browser
  python eagle_manual.py --lan       also let phones on the same Wi-Fi open it (with an access key)

Runs in the GPU environment (started with another Python, it restarts itself there).
Without --lan the server only listens on this computer. With --lan it also listens on the
local network; other devices then need the link it prints (PHONE ...). Its access key is kept
in output/manual-test/access-key.txt across restarts (--new-key makes a new one). The search is the same online inference as
the evaluation (eagle/infer.py run_inference) on a single query, so a VQ2D query run
unchanged reproduces that run's saved prediction.

The checkpoint list starts with the best single checkpoint (the default, fastest), then run 6,
our final method (VQ2D_SUMMARY.md): runs 2, 3
and 5 search the video one after another (decoded once), their traces are averaged,
frames up to the box frame are suppressed when it comes before the search frame, and
SAM 2 redraws and extends the track (eagle_ensemble.py + eagle_sam2.py, 'extend').
It takes about three times as long as one checkpoint.
Frame numbers are VQ2D annotation frames at 5 fps (frame f = time f / 5 s).

The query can also be a photo of the object (taken with the phone's camera or picked from
the album): EAGLE then builds its query from the photo instead of a video frame. EAGLE was
trained only on queries cut from the same video, so a photo is a harder, untested setting.

Models: the evaluated trained models, any checkpoint file in cs230-cache/eagle/checkpoints,
or a checkpoint saved from this page. Saving after a search stores EAGLE's memory of the
object at the end of that search (memory frames, AMM kernel, GLM filter), a reference to the
model weights and the videos searched so far, in output/manual-test/checkpoints. Searching
with a saved checkpoint looks for the same object in another video, starting from that
memory, with no new box or photo.

Your own videos are converted to H.264 at 30 fps (rotation applied, long side at most
1440 px) and kept in output/manual-test/videos; saved queries go to
output/manual-test/queries; query photos go to output/manual-test/photos.
"""
import argparse
import json
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import CACHE, ROOT, write_json  # noqa: E402
import eagle.data as D  # noqa: E402

MT = HERE / 'output' / 'manual-test'
VIDEOS, QUERIES, PHOTOS, TMP = MT / 'videos', MT / 'queries', MT / 'photos', MT / 'tmp'
MEMORIES = MT / 'checkpoints'          # saved checkpoints with an object's memory
CK_DIR = CACHE / 'eagle' / 'checkpoints'
PAGE = HERE / 'eagle_manual.html'
D.EXTRA_CLIP_DIRS.append(VIDEOS)
FPS = D.ANN_FPS
NAME_RE = re.compile(r'^[A-Za-z0-9_-]{1,80}$')
MAX_PHOTO = 25 << 20
ACCESS_KEY = secrets.token_urlsafe(6)      # needed by other devices when serving with --lan
PHONE_URL = None


# ------------------------------------------------------------- catalogue ----

def resolve_checkpoint(path):
    """Checkpoint paths in run files may be absolute paths from another machine; re-root them
    on this machine's cs230-cache."""
    p = Path(path)
    if p.exists():
        return p
    parts = [x.lower() for x in p.parts]
    if CACHE.name.lower() in parts:
        q = CACHE.joinpath(*p.parts[parts.index(CACHE.name.lower()) + 1:])
        if q.exists():
            return q
    q = ROOT / path
    return q if q.exists() else None


# Run 6 (VQ2D_SUMMARY.md): trace ensemble of runs 2, 3 and 5, visual-crop constraint, SAM 2 extend.
RUN6 = 'run6'
RUN6_RUNS = ('eagle-20261111-221053', 'eagle-20261114-002928', 'eagle-20261114-204835')
RUN6_SAM2, RUN6_MARGIN, RUN6_MAX_FRAMES = 'facebook/sam2.1-hiera-small', 30, 300
# Run numbers and short names as in EAGLE_RUNS.md (run 4 is run 2 + SAM 2, run 6 the ensemble).
RUN_NAMES = {'eagle-20261110-084401': ('Run 1', 'baseline'),
             'eagle-20261111-221053': ('Run 2', '+ EgoTracks'),
             'eagle-20261114-002928': ('Run 3', '+ fine-tuned 4 DINOv2 blocks'),
             'eagle-20261114-204835': ('Run 5', '+ VISOR')}


def run_title(run):
    """'Run 3 · + fine-tuned 4 DINOv2 blocks' for a numbered run, else the run folder name."""
    return ' · '.join(RUN_NAMES[run]) if run in RUN_NAMES else run


FRAME_CACHE_MAX = 1500          # decoded frames kept for the 2nd and 3rd model (5 min at 5 fps, ~0.9 GB)


def run6_checkpoints():
    out = []
    for name in RUN6_RUNS:
        f = HERE / 'output' / name / 'metrics_official.json'
        ck = resolve_checkpoint(json.loads(f.read_text(encoding='utf-8'))['checkpoint']) if f.exists() else None
        if ck is None:
            return None
        out.append(str(ck))
    return out


def checkpoints():
    """The best single checkpoint first (the page's default: about 3x faster than run 6), then run 6 (when its
    three checkpoints exist), then the other single checkpoints of finished EAGLE evaluations, best official
    Success first."""
    out = []
    for run in sorted((HERE / 'output').glob('eagle-*')):
        for name in ('metrics_official.json', 'metrics.json'):
            f = run / name
            if f.exists():
                m = json.loads(f.read_text(encoding='utf-8'))
                ck = resolve_checkpoint(m['checkpoint']) if m.get('checkpoint') else None
                fin = m.get('final', {})
                if ck and fin.get('queries', 0) >= 100:
                    official = m.get('pairing') == 'all'
                    out.append(dict(path=str(ck), run=run.name, succ=fin.get('Succ'), stap25=fin.get('stAP25'),
                                    label=f"{run_title(run.name)} · Succ {fin.get('Succ', 0):.1f}" + ('' if official else ' (old scorer)')))
                break
    out.sort(key=lambda c: -(c['succ'] or 0))
    if out:
        out[0]['label'] += ' · default, fastest (~3 s for a 30 s video)'
    if run6_checkpoints():
        out.insert(min(1, len(out)), dict(path=RUN6, run='run 6', succ=64.12, stap25=0.4228,
                   label='Run 6 · ensemble of runs 2+3+5, crop rule, SAM 2 · Succ 64.1 · most accurate, ~3x slower'))
    for c in out:
        c['group'] = 'trained'
    for run in sorted(CK_DIR.glob('eagle-*'), reverse=True):             # every checkpoint file, newest run first
        files = sorted(run.glob('*.pt'), key=lambda f: (f.stem != 'last', -int(f.stem.split('_')[-1]) if f.stem.startswith('iter_') else 0))
        for f in files:
            out.append(dict(path=str(f), run=run.name, group='file', label=f'{RUN_NAMES[run.name][0] + " · " if run.name in RUN_NAMES else ""}{run.name} / {f.stem}'))
    for m in saved_memories():
        out.append(dict(path='mem:' + m['name'], run=m['name'], group='memory', base=m['base'], label=m['label'],
                        videos=m['videos'], query=m.get('query')))
    return out


def saved_memories():
    out = []
    for f in sorted(MEMORIES.glob('*.json'), reverse=True) if MEMORIES.exists() else []:
        try:
            m = json.loads(f.read_text(encoding='utf-8'))
        except ValueError:
            continue
        if (MEMORIES / f'{f.stem}.pt').exists():
            n = len(m.get('videos', []))
            out.append(dict(m, name=f.stem, label=f"{f.stem} · {n} video{'s' * (n != 1)} · {m.get('base_label', '')}"))
    return out


def memory_meta(name):
    if not NAME_RE.match(name) or not (MEMORIES / f'{name}.json').exists():
        raise ValueError(f'No saved checkpoint {name}')
    return json.loads((MEMORIES / f'{name}.json').read_text(encoding='utf-8'))


_val = None


def val_queries():
    global _val
    if _val is None:
        _val = {r['key']: r for r in D.load_vq('val') if r['response_track']}
    return _val


_info = {}


def video_info(clip):
    if clip not in _info:
        import av
        path = D.clip_path(clip)
        if not path.exists():
            raise ValueError(f'No video for {clip}')
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            dur = float(s.duration * s.time_base) if s.duration else c.duration / 1e6
            _info[clip] = dict(clip=clip, width=s.codec_context.width, height=s.codec_context.height,
                               duration=round(dur, 3), frames=int(dur * FPS), own=path.parent == VIDEOS)
    return _info[clip]


def frame_jpeg(clip, f, long_side=960):
    """The decoded frame the model saw as 5-fps frame f (same rule as eagle.data.ClipReader), as JPEG."""
    import io
    import av
    path = D.clip_path(clip)
    if not path.exists():
        raise ValueError(f'No video for {clip}')
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        c.seek(int(max(0, f / FPS - 1.0) / tb), stream=s, backward=True)
        img = None
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            img = fr
            if f / FPS <= fr.pts * tb + 0.5 / 30:
                break
        if img is None:
            raise ValueError(f'Frame {f} of {clip} could not be decoded.')
        im = img.to_image()
    im.thumbnail((long_side, long_side))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=88)
    return buf.getvalue()


def sources():
    q = val_queries()
    queries = sorted(([k, r['clip_uid'], r['object_title'], r['query_frame']] for k, r in q.items()),
                     key=lambda x: (x[2].lower(), x[0]))
    with_q = {r['clip_uid'] for r in q.values()}
    clips = sorted(D.local_clip_uids(), key=lambda c: (c not in with_q, c))
    own = sorted((p.stem for p in VIDEOS.glob('*.mp4')), reverse=True) if VIDEOS.exists() else []
    return dict(queries=queries, clips=clips, own=own)


def scaled(box, sx, sy):
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def query_detail(key):
    """A VQ2D query with every box converted to the video's decoded pixels (what the page draws in)."""
    r = val_queries()[key]
    info = video_info(r['clip_uid'])
    sx, sy = info['width'] / r['orig_size'][0], info['height'] / r['orig_size'][1]
    return dict(key=key, clip=r['clip_uid'], object=r['object_title'], query_frame=r['query_frame'],
                crop_frame=r['visual_crop'][0], crop_box=scaled(r['visual_crop'][1], sx, sy),
                gt=[[f] + scaled(b, sx, sy) for f, b in r['response_track']], video=info)


def load_photo(name):
    import numpy as np
    from PIL import Image
    if not NAME_RE.match(name) or not (PHOTOS / f'{name}.jpg').exists():
        raise ValueError(f'No query photo {name}')
    with Image.open(PHOTOS / f'{name}.jpg') as im:
        return np.asarray(im.convert('RGB'))


def save_photo(data):
    """An uploaded image (any format Pillow reads) -> upright RGB JPEG, long side <= 1600 px."""
    import io
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((1600, 1600), Image.LANCZOS)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    name = f'photo-{time.strftime("%Y%m%d-%H%M%S")}-{secrets.token_hex(2)}'
    im.save(PHOTOS / f'{name}.jpg', quality=92)
    return dict(photo=name, width=im.width, height=im.height)


# ----------------------------------------------------------------- model ----

class Engine:
    """Holds the model and SAM on the GPU; runs one query at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = self.args = self.sam = self.dev = self.sam2 = None
        self.models = {}               # checkpoint path -> (model, args); run 6 keeps three
        self.checkpoint = None
        self.last = None               # the last search's final memory, for "Save checkpoint"
        self.state = 'idle'            # idle | loading | ready | error
        self.error = None

    def _model(self, checkpoint):
        import torch
        import run_eagle
        from eagle.model import EAGLE
        if checkpoint in self.models:
            return self.models[checkpoint]
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        argv, sys.argv = sys.argv, ['run_eagle.py']
        try:
            args = run_eagle.parse()                          # evaluation defaults
        finally:
            sys.argv = argv
        for k, v in ck.get('args', {}).items():               # architecture and memory settings of the checkpoint
            if k in ('backbone', 'no_amm', 'no_glm', 'finetune_blocks', 'init_iters', 'update_iters', 'sam'):
                setattr(args, k, v)
        model = EAGLE(args.backbone, use_glm=not args.no_glm, use_amm=not args.no_amm,
                      finetune_blocks=args.finetune_blocks).to(self.dev)
        run_eagle.load_weights(model, ck)                     # copies the CPU tensors into the GPU model
        self.models[checkpoint] = (model, args)
        return model, args

    def load(self, checkpoint):
        import torch
        from common import device
        if checkpoint.startswith('mem:'):
            checkpoint = memory_meta(checkpoint[4:])['base']       # a saved memory runs on its base model
        if self.checkpoint == checkpoint and self.model is not None:
            return
        self.state = 'loading'
        try:
            self.dev = self.dev or device()
            want = run6_checkpoints() if checkpoint == RUN6 else [checkpoint]
            if not want:
                raise ValueError('Run 6 needs the checkpoints of runs 2, 3 and 5 in cs230-cache/eagle/checkpoints.')
            for k in [k for k in self.models if k not in want]:   # free GPU memory of models no longer used
                del self.models[k]
            self.model = None
            if self.dev.type == 'cuda':
                torch.cuda.empty_cache()
            loaded = [self._model(c) for c in want]
            if self.sam is None:
                self.sam = D.SamMasker(self.dev, loaded[0][1].sam)
            if checkpoint == RUN6 and self.sam2 is None:
                from eagle_sam2 import Sam2Tracker
                self.sam2 = Sam2Tracker(self.dev, RUN6_SAM2)
            (self.model, self.args), self.checkpoint = loaded[0], checkpoint
            self.state, self.error = 'ready', None
        except BaseException as e:
            self.state, self.error = 'error', f'{type(e).__name__}: {e}'
            raise

    def run(self, clip, crop_frame, crop_box, query_frame, checkpoint, job, decode_until=0, photo=None):
        """photo: name of a saved query photo; crop_box is then in that photo's pixels and crop_frame unused.
        checkpoint 'mem:<name>': a saved checkpoint; the query is the object memory stored in it."""
        import torch
        memory = None
        if checkpoint.startswith('mem:'):
            mem_name = checkpoint[4:]
            meta = memory_meta(mem_name)
            job.update(phase='Reading the saved checkpoint')
            memory = torch.load(MEMORIES / f'{mem_name}.pt', map_location='cpu', weights_only=False)
            memory['states'] = cast(memory['states'], torch.float32)
            checkpoint = meta['base']
        with self.lock:
            job.update(phase='Loading the model' + ('s (run 6: three EAGLE models and SAM 2)' if checkpoint == RUN6 else ''))
            self.load(checkpoint)
            info = video_info(clip)
            rec = dict(key='manual', clip_uid=clip, annotation=0, query_set='1', object_title='',
                       query_frame=int(query_frame), orig_size=(info['width'], info['height']),
                       visual_crop=(int(crop_frame), [float(v) for v in crop_box]), response_track=[])
            if photo or memory:
                # visual_crop frame -1: no video frame, and run 6's rule "ignore frames up to the box frame" is off
                rec['visual_crop'] = (-1, rec['visual_crop'][1])
            if photo:
                rec['query_image'] = load_photo(photo)
            models = run6_checkpoints() if checkpoint == RUN6 else [checkpoint]
            if memory and len(memory['states']) != len(models):
                raise ValueError('The saved checkpoint does not match its model.')
            states, out = [], []
            cache = {} if checkpoint == RUN6 else None
            for i, c in enumerate(models):
                r = dict(rec, memory=memory['states'][i]) if memory else rec
                phase = f'Searching with run {(2, 3, 5)[i]} ({i + 1} of 3)' if checkpoint == RUN6 else 'Searching'
                pred, st = self._search(*self.models[c], r, decode_until, job, phase, cache)
                out.append(pred); states.append(st)
            pred = self._run6(out, rec, job) if checkpoint == RUN6 else out[0]
            history = list(memory['videos']) if memory else []
            history.append(dict(clip=clip, query_frame=int(query_frame), score=pred['score'],
                                last_seen=[pred['bboxes'][0][0], pred['bboxes'][-1][0]] if pred['bboxes'] else None,
                                                time=time.strftime('%Y-%m-%d %H:%M:%S'),
                                memory_frames=[st['memory_frames'] for st in states]))
            self.last = dict(base=checkpoint, models=models, states=states, videos=history,
                             query=memory['query'] if memory else dict(photo=photo, clip=clip, frame=int(crop_frame),
                                                                       box=[float(v) for v in crop_box]),
                             parent=checkpoint if not memory else f'mem:{mem_name}')
            return pred

    def _search(self, model, args, rec, decode_until, job, phase, cache=None):
        """One EAGLE model on one query -> (prediction, final memory). cache (a dict) keeps the decoded
        frames for the next model."""
        from eagle.infer import run_inference
        args.decode_until = decode_until
        args.keep_memory = True                 # Save checkpoint keeps the memory a reset would discard
        args.box_component = getattr(self, 'box_component', False)
        orig = D.ClipReader.all_frames

        def counted(reader, stop):
            if cache is not None and cache.get('stop') == stop:
                src, keep = cache['frames'], None
            else:
                src = orig(reader, stop)
                keep = [] if cache is not None and stop <= FRAME_CACHE_MAX else None
            for f, img in src:
                if keep is not None:
                    keep.append((f, img))
                job.update(phase=phase, progress=[f + 1, stop])
                yield f, img
            if keep is not None:
                cache.update(stop=stop, frames=keep)
        TMP.mkdir(parents=True, exist_ok=True)
        D.ClipReader.all_frames = counted
        try:
            with tempfile.TemporaryDirectory(dir=TMP) as tmp:
                job.update(phase='Reading the query frame')
                states = {}
                run_inference(model, [rec], self.sam, self.dev, args, lambda *a: None, parts_dir=Path(tmp),
                              states_out=states)
                part = Path(tmp) / f'{rec["clip_uid"]}.json'
                if not part.exists():
                    raise ValueError(f'Frame {rec["visual_crop"][0]} of {rec["clip_uid"]} could not be decoded.')
                return json.loads(part.read_text(encoding='utf-8'))['manual'], states['manual']
        finally:
            D.ClipReader.all_frames = orig

    def _run6(self, preds, rec, job):
        """Same steps as eagle_ensemble.py + eagle_sam2.py (variant 'extend') for one query."""
        from eagle.infer import POSTPROC_DEFAULTS, track_from_trace, track_to_json
        from eagle_ensemble import crop_constraint, fuse
        from eagle_sam2 import refine_clip, variants
        job.update(phase='Fusing the three traces', progress=None)
        fused = fuse([p['trace'] for p in preds], [1.0] * len(preds))
        shown = crop_constraint(fused, rec, 0)                # scores up to the crop frame set to 0
        track = track_to_json(track_from_trace(shown, **POSTPROC_DEFAULTS))
        job.update(phase='Refining the boxes with SAM 2')
        sam = refine_clip(self.sam2, rec['clip_uid'], {'manual': dict(track, trace=fused)}, [rec],
                          RUN6_MARGIN, RUN6_MAX_FRAMES)['manual']
        return dict(score=track['score'], bboxes=variants(track, sam)['extend'], trace=shown,
                    eagle_bboxes=track['bboxes'])


ENGINE = Engine()


# ------------------------------------------------------------ background ----

class Job:
    """The one long task (search or video conversion) running at a time; the page polls it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.d = dict(id=0, kind=None, state='idle')

    def start(self, kind, fn):
        with self.lock:
            if self.d['state'] == 'running':
                return None
            self.d = dict(id=self.d['id'] + 1, kind=kind, state='running', phase='Starting', progress=None,
                          started=time.time())
            jid = self.d['id']

        def work():
            try:
                result = fn(self)
                self.update(state='done', result=result)
            except BaseException as e:
                traceback.print_exc()
                self.update(state='error', error=str(e) or type(e).__name__)
            self.update(seconds=round(time.time() - self.d['started'], 1))
        threading.Thread(target=work, daemon=True).start()
        return jid

    def update(self, **kw):
        with self.lock:
            self.d.update(kw)

    def snapshot(self):
        with self.lock:
            d = dict(self.d)
        if d['state'] == 'running':
            d['seconds'] = round(time.time() - d['started'], 1)
        return d


JOB = Job()


def search(req, job):
    clip, key = req['clip'], req.get('key')
    # A VQ2D clip's evaluation decoded up to its last query frame in batches of 16 frames, and the
    # feature BatchNorm uses batch statistics; decoding as far gives the same features, so an
    # unchanged VQ2D query reproduces the saved evaluation prediction.
    until = max((r['query_frame'] for r in val_queries().values() if r['clip_uid'] == clip), default=0)
    photo = req.get('photo')
    # Boxes from the strongest connected region instead of around every foreground pixel (eagle.infer
    # component_box): +4 Success on 100 val queries, none lost. VQ2D val clips keep the paper's rule so an
    # unchanged query still reproduces the saved evaluation.
    ENGINE.box_component = clip not in {r['clip_uid'] for r in val_queries().values()}
    pred = ENGINE.run(clip, req.get('crop_frame', -1), req['crop_box'], req['query_frame'], req['checkpoint'], job,
                      decode_until=until if req.get('match_eval', True) else 0, photo=photo)
    out = dict(pred=pred, query=req)
    if key in val_queries() and not photo and not str(req['checkpoint']).startswith('mem:'):
        from eagle_demo import query_stats
        d = query_detail(key)
        if d['query_frame'] == int(req['query_frame']):    # the ground truth only answers its own query frame
            rec = dict(key=key, clip_uid=clip, object_title=d['object'], query_frame=d['query_frame'],
                       response_track=[(g[0], g[1:]) for g in d['gt']])
            out['stats'] = query_stats(rec, pred)
    return out


def convert(src, name, job):
    """Your own video -> H.264, 30 fps constant, rotation applied, long side <= 1440, no audio."""
    import av
    import cv2
    import numpy as np
    VIDEOS.mkdir(parents=True, exist_ok=True)
    dst = VIDEOS / f'{name}.mp4'
    part = dst.with_suffix('.part.mp4')
    try:
        with av.open(str(src)) as inp:
            vs = inp.streams.video[0]
            vs.thread_type = 'AUTO'
            dur = float(vs.duration * vs.time_base) if vs.duration else (inp.duration or 0) / 1e6
            job.update(phase='Converting', progress=[0, round(dur, 1)] if dur else None)
            with av.open(str(part), 'w', format='mp4', options={'movflags': 'faststart'}) as out:
                os_ = None
                prev, i, t0 = None, 0, None

                def emit(img):
                    nonlocal os_
                    if os_ is None:
                        h, w = img.shape[:2]
                        os_ = out.add_stream('libx264', rate=30)
                        os_.width, os_.height, os_.pix_fmt = w, h, 'yuv420p'
                        os_.options = {'crf': '20', 'preset': 'veryfast'}
                    for pkt in os_.encode(av.VideoFrame.from_ndarray(img, format='rgb24')):
                        out.mux(pkt)
                for frame in inp.decode(vs):
                    if frame.pts is None:
                        continue
                    t = float(frame.pts * vs.time_base)
                    t0 = t if t0 is None else t0
                    t -= t0
                    img = frame.to_ndarray(format='rgb24')
                    k = round(getattr(frame, 'rotation', 0) / 90) % 4      # counter-clockwise quarter turns
                    if k:
                        img = np.ascontiguousarray(np.rot90(img, k))
                    h, w = img.shape[:2]
                    s = min(1.0, 1440 / max(h, w))
                    W, H = int(w * s) // 2 * 2, int(h * s) // 2 * 2
                    if (W, H) != (w, h):
                        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                    while prev is not None and i / 30 < t:
                        emit(prev); i += 1
                    prev = img
                    if dur:
                        job.update(phase='Converting', progress=[round(min(t, dur), 1), round(dur, 1)])
                while prev is not None and (i == 0 or i / 30 < (dur or 0)):
                    emit(prev); i += 1
                if os_ is None:
                    raise ValueError('No video frames found in the file.')
                for pkt in os_.encode():
                    out.mux(pkt)
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
        Path(src).unlink(missing_ok=True)
    return dict(clip=name, video=video_info(name))


def cast(x, dtype):
    """Floating-point tensors in nested dicts/lists/tuples -> dtype (saved memories are stored in float16)."""
    import torch
    if torch.is_tensor(x):
        return x.to(dtype) if x.is_floating_point() else x
    if isinstance(x, dict):
        return {k: cast(v, dtype) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
    return x


def save_memory(name, label_of):
    """Write the last search's memory as a saved checkpoint (weights stay in the base checkpoint file)."""
    import torch
    last = ENGINE.last
    if last is None:
        raise ValueError('Run a search first: the checkpoint stores the memory EAGLE ends a search with.')
    name = re.sub(r'[^A-Za-z0-9_-]+', '-', name or '').strip('-')[:50] or 'object'
    if (MEMORIES / f'{name}.pt').exists():
        name = f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    MEMORIES.mkdir(parents=True, exist_ok=True)
    meta = dict(kind='eagle-object-memory', base=last['base'], base_label=label_of(last['base']), models=last['models'],
                query=last['query'], videos=last['videos'], parent=last['parent'], saved=time.strftime('%Y-%m-%d %H:%M:%S'))
    torch.save(dict(meta, states=cast(last['states'], torch.float16)), MEMORIES / f'{name}.pt')   # half the size
    write_json(MEMORIES / f'{name}.json', meta)
    return dict(name=name, path=f'output/manual-test/checkpoints/{name}.pt', memory_frames=last['videos'][-1]['memory_frames'],
                mb=round((MEMORIES / f'{name}.pt').stat().st_size / 2 ** 20, 1))


def safe_name(filename):
    stem = re.sub(r'[^A-Za-z0-9_-]+', '-', Path(filename).stem).strip('-')[:40] or 'video'
    return f'{stem}-{time.strftime("%Y%m%d-%H%M%S")}'


# ------------------------------------------------------------------ http ----

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json', cookie=None):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        if cookie:
            self.send_header('Set-Cookie', cookie)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def local(self):
        return self.client_address[0] in ('127.0.0.1', '::1', '::ffff:127.0.0.1')

    def allowed(self, q=None):
        """This computer always; other devices (with --lan) only with the access key, given once in the link
        and then kept in a cookie."""
        if self.local():
            return True
        cookie = re.search(r'(?:^|;\s*)mt_key=([^;]+)', self.headers.get('Cookie', ''))
        if (cookie and secrets.compare_digest(cookie.group(1), ACCESS_KEY)) or \
                (q and secrets.compare_digest(q.get('k', ''), ACCESS_KEY)):
            return True
        self.send(403, 'Open the link shown on the computer running the manual test (it includes an access key).'
                  .encode('utf-8'), 'text/plain; charset=utf-8')
        return False

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if not self.allowed(q):
            return
        try:
            if u.path in ('/', '/index.html'):
                cookie = None if self.local() else f'mt_key={ACCESS_KEY}; Path=/; SameSite=Strict; HttpOnly'
                return self.send(200, PAGE.read_bytes(), 'text/html; charset=utf-8', cookie)
            if u.path == '/api/status':
                return self.send(200, dict(model=ENGINE.state, error=ENGINE.error, checkpoint=ENGINE.checkpoint,
                                           job=JOB.snapshot(), phone=PHONE_URL if self.local() else None))
            if u.path == '/api/checkpoints':
                return self.send(200, checkpoints())
            if u.path == '/api/sources':
                return self.send(200, sources())
            if u.path == '/api/query':
                return self.send(200, query_detail(q['key']))
            if u.path == '/api/video_info':
                if not NAME_RE.match(q.get('clip', '')):
                    return self.send(400, dict(error='bad clip name'))
                return self.send(200, video_info(q['clip']))
            if u.path == '/api/frame':
                if not NAME_RE.match(q.get('clip', '')) or not q.get('f', '').isdigit():
                    return self.send(400, dict(error='bad clip or frame'))
                return self.send(200, frame_jpeg(q['clip'], int(q['f'])), 'image/jpeg')
            if u.path.startswith('/video/'):
                return self.video(unquote(u.path[len('/video/'):]).removesuffix('.mp4'))
            self.send(404, dict(error='not found'))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:
            self.send(500, dict(error=f'{type(e).__name__}: {e}'))

    def video(self, clip):
        if not NAME_RE.match(clip):
            return self.send(400, dict(error='bad clip name'))
        path = D.clip_path(clip)
        if not path.exists():
            return self.send(404, dict(error='no such video'))
        size = path.stat().st_size
        start, end = 0, size - 1
        m = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        if m:
            if m.group(1):
                start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
        self.send_response(206 if m else 200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if m:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_POST(self):
        u = urlparse(self.path)
        if not self.allowed():
            return
        try:
            if u.path == '/api/photo':
                n = int(self.headers.get('Content-Length') or 0)
                if not 0 < n <= MAX_PHOTO:
                    return self.send(400, dict(error='The photo must be under 25 MB.'))
                data = self.rfile.read(n)
                try:
                    return self.send(200, save_photo(data))
                except (OSError, ValueError):
                    return self.send(400, dict(error='The server could not read this file as an image (HEIC/HEIF and '
                                                     'RAW photos are not supported). Choose a JPEG or PNG, or on an iPhone '
                                                     'set Camera → Formats → Most Compatible.'))
            if u.path == '/api/run':
                req = self.body()
                if not NAME_RE.match(req.get('clip', '')):
                    return self.send(400, dict(error='bad clip name'))
                ck = str(req.get('checkpoint', ''))
                if ck != RUN6 and not ck.startswith('mem:') and ck not in {c['path'] for c in checkpoints()}:
                    return self.send(400, dict(error='Unknown checkpoint.'))
                if req.get('photo') and not NAME_RE.match(req['photo']):
                    return self.send(400, dict(error='bad photo name'))
                if int(req['query_frame']) < 1:
                    return self.send(400, dict(error='The last frame to search must be after frame 0.'))
                jid = JOB.start('search', lambda job: search(req, job))
                return self.send(202 if jid else 409, dict(job=jid) if jid else dict(error='Another task is running.'))
            if u.path == '/api/save_checkpoint':
                req = self.body()
                labels = {c['path']: c['label'] for c in checkpoints()}
                if JOB.snapshot()['state'] == 'running':
                    return self.send(409, dict(error='Wait for the search to finish.'))
                return self.send(200, save_memory(req.get('name', ''), lambda b: labels.get(b, Path(b).name)))
            if u.path == '/api/save':
                req = self.body()
                QUERIES.mkdir(parents=True, exist_ok=True)
                name = f"{time.strftime('%Y%m%d-%H%M%S')}-{req.get('query', {}).get('clip', 'query')[:40]}.json"
                write_json(QUERIES / name, dict(req, saved=time.strftime('%Y-%m-%d %H:%M:%S')))
                return self.send(200, dict(saved=f'output/manual-test/queries/{name}'))
            self.send(404, dict(error='not found'))
        except Exception as e:
            self.send(500, dict(error=f'{type(e).__name__}: {e}'))

    def do_PUT(self):
        u = urlparse(self.path)
        if not self.allowed():
            return
        if u.path != '/api/upload':
            return self.send(404, dict(error='not found'))
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if JOB.snapshot()['state'] == 'running':
            return self.send(409, dict(error='Another task is running.'))
        name = safe_name(q.get('name', 'video'))
        TMP.mkdir(parents=True, exist_ok=True)
        raw = TMP / f'{name}.upload'
        left = int(self.headers.get('Content-Length') or 0)
        with raw.open('wb') as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk); left -= len(chunk)
        if left:
            raw.unlink(missing_ok=True)
            return self.send(400, dict(error='Upload incomplete.'))
        jid = JOB.start('convert', lambda job: convert(raw, name, job))
        if not jid:
            raw.unlink(missing_ok=True)
        self.send(202 if jid else 409, dict(job=jid) if jid else dict(error='Another task is running.'))


class Server(ThreadingHTTPServer):
    """Refuses a port another program already listens on (the default SO_REUSEADDR would share it on Windows)."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def lan_ip():
    """This computer's address on the local network: the one its default route uses (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))
            ip = s.getsockname()[0]
        return None if ip.startswith('127.') else ip
    except OSError:
        return None


def restart_in_gpu_env():
    """Started with another Python (e.g. by double-clicking this file, which uses py.exe)? Run again in
    the GPU environment (CS230_PYTHON, or <project>/cs230-venv/env), which has CUDA PyTorch and transformers."""
    import os
    import subprocess
    from experiment_paths import project_dir
    exe = Path(os.environ.get('CS230_PYTHON') or
               project_dir('cs230-venv') / 'env' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    if not exe.is_file() or Path(sys.executable).resolve() == exe.resolve():
        return
    print(f'Restarting in the GPU environment: {exe}', flush=True)
    raise SystemExit(subprocess.call([str(exe), str(Path(__file__).resolve()), *sys.argv[1:]]))


def main():
    restart_in_gpu_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8765, help='first port to try (the next free one is used)')
    p.add_argument('--open', action='store_true', help='open the page in the browser')
    p.add_argument('--lan', action='store_true',
                   help='also listen on the local network so a phone on the same Wi-Fi can open the page (access key required)')
    p.add_argument('--no-preload', action='store_true', help='load the model on the first search instead of now')
    p.add_argument('--phone', action='store_true',
                   help='for the double-click starters: --lan --open, and the page opens showing the QR code for a phone')
    p.add_argument('--new-key', action='store_true',
                   help='make a new access key (other devices then need the new link); otherwise the saved one is kept')
    a = p.parse_args()
    if a.phone:
        a.lan = a.open = True
    if a.lan:
        # The key stays the same across restarts (output/manual-test/access-key.txt), so a phone's link keeps working.
        global ACCESS_KEY
        kf = MT / 'access-key.txt'
        saved = kf.read_text(encoding='utf-8').strip() if kf.exists() and not a.new_key else ''
        if re.fullmatch(r'[A-Za-z0-9_-]{8,}', saved):
            ACCESS_KEY = saved
        else:
            MT.mkdir(parents=True, exist_ok=True)
            kf.write_text(ACCESS_KEY, encoding='utf-8')
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)        # leftovers of an interrupted upload or search
    for port in range(a.port, a.port + 20):
        try:
            server = Server(('0.0.0.0' if a.lan else '127.0.0.1', port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f'No free port in {a.port}-{a.port + 19}.')
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'MANUAL {url}', flush=True)
    if a.lan:
        global PHONE_URL
        ip = lan_ip()
        PHONE_URL = f'http://{ip}:{server.server_port}/?k={ACCESS_KEY}' if ip else None
        print(f'PHONE {PHONE_URL}' if PHONE_URL else 'PHONE none (no network address found)', flush=True)
    if not a.no_preload:
        cks = checkpoints()
        if cks:
            def preload():
                with ENGINE.lock:
                    try:
                        ENGINE.load(cks[0]['path'])
                    except BaseException:
                        traceback.print_exc()
            threading.Thread(target=preload, daemon=True).start()
    if a.phone and PHONE_URL:
        print('\n  Phone: scan the QR code on the page that just opened (phone on the same Wi-Fi), or open\n'
              f'  {PHONE_URL}\n  Keep this window open while you test; close it to stop the server.\n', flush=True)
    if a.open:
        webbrowser.open(url + ('#phone' if a.phone else ''))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
