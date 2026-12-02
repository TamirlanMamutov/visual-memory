"""Portable cached examples and resources; GT never enters worker rows."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess,sys,time,platform
from settings import CODE,CFG,DATA,OUTPUT,LIVE,asset_path,media_path

ROOT=OUTPUT
TREN=asset_path('tren_root') if LIVE else None
REGION_CACHE=asset_path('region_cache') if LIVE else None


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def cases():
    data=read(DATA/'catalog.json')['examples'];out={}
    for c in data:
        r=dict(c['metadata'])
        for field in ['video_path','reference_image']:r[field]=str(media_path(r[field]))
        out[c['key']]=dict(key=c['key'],reference_and_video_metadata=r)
    return out


def guard():
    if (ROOT/'PAUSE').exists():raise InterruptedError('Multimodal experiment PAUSE file exists')
    ROOT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ROOT).free<float(CFG.get('min_free_gib',20))*1024**3:raise InterruptedError('Free disk below configured minimum')
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform!='darwin':rss*=1024
        if rss>float(CFG.get('max_rss_gib',10))*1024**3:raise InterruptedError('Peak process RSS above configured limit')
    except ImportError:pass
    if platform.system()=='Darwin':
        power=subprocess.run(['/usr/bin/pmset','-g','batt'],capture_output=True,text=True).stdout
        match=re.search(r'(\d+)%;',power)
        if "'Battery Power'" in power and match and int(match[1])<20:raise InterruptedError('Battery below20percent')


def unit(a):
    import numpy as np
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))


def iou(boxes,box):
    import numpy as np
    size=np.maximum(0,np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2]));inter=size[:,0]*size[:,1]
    area=np.prod(np.maximum(0,boxes[:,2:]-boxes[:,:2]),axis=1);other=np.prod(np.maximum(0,box[2:]-box[:2]))
    return inter/np.maximum(1e-12,area+other-inter)


def load_job(path):
    path=Path(path).resolve()
    if path.parent!=ROOT/'jobs':raise ValueError('Invalid local job path')
    d=read(path/'request.json');case=cases()[d['key']]
    return path,d,case['reference_and_video_metadata']


if LIVE:
    # Imported only inside explicitly enabled live-inference subprocesses.
    import numpy as np
    import types
    from frame_reader import original_frames
    from temporal_rule import track_from_trace,track_to_json
    parent=types.SimpleNamespace(original_frames=original_frames,SAM_SOURCE=asset_path('sam_source'),
        SAM_CHECKPOINT=asset_path('sam_checkpoint'),infer_tools=lambda:(track_from_trace,track_to_json))
