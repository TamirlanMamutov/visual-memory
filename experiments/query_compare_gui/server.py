"""Isolated localhost demo. Does not import, edit or proxy the teammate GUI."""
import argparse,json,threading,subprocess,os,time,re,uuid,traceback,math
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from demo_io import *
from quality_metrics import quality

CATALOG=cases();LOCK=threading.Lock();CURRENT={'state':'idle'}
GT=read(DATA/'evaluation_only/ground_truth.json')['queries'] if (DATA/'evaluation_only/ground_truth.json').exists() else {}
SAVED={c['key']:c for c in read(DATA/'catalog.json')['examples']}


def background_run():
    for item in CFG.get('background_locks',[]):
        try:
            lock=Path(item['path']).expanduser()
            if lock.exists():os.kill(int(lock.read_text()),0);return item['label']
        except (OSError,ValueError):pass
    return None


def env():
    e=os.environ.copy();e.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    e['PYTHONPATH']=os.pathsep.join(str(Path(p).expanduser().resolve()) for p in CFG.get('dependency_dirs',[]))
    return e


def execute(folder):
    awake=None;child=None;started=time.monotonic()
    try:
        if sys.platform=='darwin':awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for stage in ['encode','retrieve','masks','track']:
            guard();remaining=float(CFG.get('job_timeout_seconds',900))-(time.monotonic()-started)
            if remaining<=0:raise RuntimeError('15-minute local-demo limit reached')
            CURRENT.update(stage=stage)
            with (folder/(stage+'.log')).open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',str(CODE/'demo_worker.py'),stage,str(folder)],cwd=CODE,env=env(),stdout=log,stderr=subprocess.STDOUT)
                save(folder/'worker.json',dict(pid=child.pid,stage=stage))
                try:code=child.wait(timeout=remaining)
                except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30);raise RuntimeError('15-minute local-demo limit reached')
            if code:raise RuntimeError(stage+' failed; inspect local job log')
        CURRENT.update(state='complete',stage='complete',result=read(folder/'result.json'))
    except BaseException as error:
        CURRENT.update(state='failed',error=str(error));save(folder/'error.json',dict(error=str(error),traceback=traceback.format_exc()))
    finally:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=30)
        if awake is not None:awake.terminate()
        save(folder/'status.json',dict(CURRENT))
        LOCK.release()


def example(key):
    c=CATALOG[key];r=c['reference_and_video_metadata'];tracks=SAVED[key]['tracks']
    return dict(key=key,object=r['object_name'],description=r['texts']['detailed'],short_description=r['texts']['one_attribute'],
        query_frame=r['query_frame'],fps=5,source_offset=r['source_offset'],original_size=r['original_size'],
        tracks=tracks,ground_truth=GT.get(key),quality={n:quality(pred,GT.get(key)) for n,pred in tracks.items()},
        cached_predictions_use_frozen_description=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,code,data,ctype='application/json'):
        if ctype=='application/json':data=json.dumps(data,allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        try:
            url=urlparse(self.path);q={k:v[0] for k,v in parse_qs(url.query).items()}
            if url.path=='/':return self.send(200,(CODE/'index.html').read_bytes(),'text/html; charset=utf-8')
            if url.path=='/api/catalog':return self.send(200,[dict(key=k,object=c['reference_and_video_metadata']['object_name']) for k,c in CATALOG.items()])
            if url.path=='/api/evidence':return self.send(200,read(CODE/'evidence.json'))
            if url.path=='/api/example':return self.send(200,example(q['key']))
            if url.path=='/api/status':
                result=dict(CURRENT)
                result['confirmation_running']=False
                result['live_disabled_reason']=None if LIVE else 'Saved-results mode. Start the launcher with --live in the configured ML environment to run edited inputs.'
                result['background_run']=background_run()
                if result.get('state')=='complete' and result.get('result',{}).get('modes'):
                    key=result['request']['key'];result['result']=dict(result['result'],modes={n:dict(value,quality=quality(value['prediction'],GT.get(key))) for n,value in result['result']['modes'].items()})
                if 'id' in result:
                    p=ROOT/'jobs'/result['id']/'progress.json'
                    if p.exists():result['progress']=read(p)
                return self.send(200,result)
            if url.path=='/api/reference':return self.send(200,Path(CATALOG[q['key']]['reference_and_video_metadata']['reference_image']).read_bytes(),'image/png')
            if url.path=='/api/video':return self.video(Path(CATALOG[q['key']]['reference_and_video_metadata']['video_path']))
            self.send(404,dict(error='Not found'))
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as error:self.send(400,dict(error=str(error)))
    def video(self,path):
        size=path.stat().st_size;start,end=0,size-1;partial=False
        match=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        if match:start=int(match[1]);end=min(size-1,int(match[2])) if match[2] else size-1;partial=True
        if start> end or start>=size:return self.send(416,b'Invalid range','text/plain')
        self.send_response(206 if partial else 200);self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(end-start+1))
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start);remaining=end-start+1
            while remaining:
                chunk=stream.read(min(256*1024,remaining))
                if not chunk:break
                self.wfile.write(chunk);remaining-=len(chunk)
    def do_POST(self):
        global CURRENT
        if self.path!='/api/search':return self.send(404,dict(error='Not found'))
        if not LIVE:return self.send(409,dict(error='Saved-results mode; restart with --live to run edited inputs.'))
        background=background_run()
        if background:return self.send(409,dict(error=background+' is running. Saved comparisons remain available; new live searches resume after it finishes.'))
        origin=self.headers.get('Origin')
        if origin and origin!=f'http://127.0.0.1:{self.server.server_port}':return self.send(403,dict(error='Local page origin required'))
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send(400,dict(error='JSON request required'))
        acquired=False
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=4096:raise ValueError('Request too large or empty')
            req=json.loads(self.rfile.read(length));key=req['key'];CATALOG[key]
            modes=req.get('modes',['image_only','description_only','combined'])
            if not isinstance(modes,list) or not modes or len(modes)!=len(set(modes)) or not set(modes)<={'image_only','description_only','combined'}:raise ValueError('Invalid input modes')
            description=req.get('description','').strip()
            if len(description)>300 or (any(m!='image_only' for m in modes) and not description):raise ValueError('Enter an object description of1–300 characters')
            cue=req.get('cues') or {};anchor=str(cue.get('anchor_description','')).strip();seen=cue.get('time_seconds');cues={}
            if anchor or seen is not None:
                if len(anchor)>200:raise ValueError('Anchor description is too long')
                relation=cue.get('relation','near')
                if relation not in ['near','left_of','right_of','above','below']:raise ValueError('Invalid spatial relation')
                uncertainty=float(cue.get('uncertainty_seconds',5.));confidence=float(cue.get('confidence',.5))
                if not math.isfinite(uncertainty) or not 1<=uncertainty<=3600 or not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('Invalid cue uncertainty/confidence')
                if seen is not None:
                    seen=float(seen)
                    if not math.isfinite(seen) or not 0<=seen<CATALOG[key]['reference_and_video_metadata']['query_frame']/5:raise ValueError('Sighting time must be within this clip search interval')
                cues=dict(anchor_description=anchor,relation=relation,time_seconds=seen,uncertainty_seconds=uncertainty,confidence=confidence,provenance='user_supplied_optional_context')
                if 'description_only' in modes:modes=modes+['description_context']
                if 'combined' in modes:modes=modes+['combined_context']
                if modes==['image_only']:cues={}
            count=int(req.get('candidate_count',1))
            if count not in [1,2]:raise ValueError('Choose one or two candidates')
            guard()
            if not LOCK.acquire(blocking=False):return self.send(409,dict(error='One local search is already running'))
            acquired=True;ident=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8];folder=ROOT/'jobs'/ident;folder.mkdir(parents=True)
            request=dict(key=key,description=description,modes=modes,candidate_count=count,cues=cues)
            save(folder/'request.json',request);save(folder/'source_freeze.json',{f.name:sha(f) for f in CODE.glob('*.py')})
            CURRENT=dict(id=ident,state='running',stage='starting',request=request)
            threading.Thread(target=execute,args=(folder,),daemon=True).start();return self.send(202,dict(id=ident,state='running'))
        except Exception as error:
            if acquired:LOCK.release()
            self.send(400,dict(error=str(error)))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=8781);args=a.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    if os.environ.get('QUERY_GUI_NO_BROWSER')!='1':
        import webbrowser
        timer=threading.Timer(1.,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}/'))
        timer.daemon=True;timer.start()
    print(f'DESCRIPTION_DEMO http://127.0.0.1:{args.port}/',flush=True);server.serve_forever()
