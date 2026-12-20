"""Noninteractive image/text/combined T-REN seed retrieval and frozen tracking."""
import argparse,json,os,re,subprocess,sys,time,uuid
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','infer']);p.add_argument('--config',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--keys',nargs='+');group.add_argument('--all',action='store_true')
    p.add_argument('--modes',nargs='+',choices=['image_only','description_only','combined'],default=['image_only','description_only','combined'])
    p.add_argument('--text-level',choices=['category','one_attribute','detailed'],default='detailed')
    p.add_argument('--descriptions',type=Path,help='Optional JSON mapping each selected key to independently supplied appearance text')
    p.add_argument('--cues',type=Path,help='Optional JSON mapping keys to fallible timing/nearby-object cues; missing keys stay neutral')
    p.add_argument('--candidates',type=int,choices=[1,2],default=1);a=p.parse_args()
    os.environ['MULTI_QUERY_CONFIG']=str(a.config.expanduser().resolve())
    os.environ['MULTI_QUERY_LIVE']='1' if a.action=='infer' else '0'
    code=Path(__file__).resolve().parent;sys.path.insert(0,str(code))
    from experiment_io import CFG,CODE,ROOT,cases,read,save,sha,guard
    catalog=cases();keys=list(catalog) if a.all else a.keys
    if len(keys)!=len(set(keys)) or not set(keys)<=set(catalog):raise ValueError('Unique known query keys required')
    texts=read(a.descriptions) if a.descriptions else None;cues=read(a.cues) if a.cues else {}
    if texts is not None and set(texts)!=set(keys):raise ValueError('Descriptions must have exact selected-query coverage')
    if not isinstance(cues,dict) or not set(cues)<=set(keys):raise ValueError('Cue keys must be a subset of the selected queries')
    requests=[]
    for key in keys:
        row=catalog[key]['reference_and_video_metadata']
        description=texts[key] if texts is not None else row['object_name'] if a.text_level=='category' else row['texts'][a.text_level]
        if not isinstance(description,str) or not 0<len(description.strip())<=300:raise ValueError('Description must contain1–300 characters')
        cue=cues.get(key,{})
        if not isinstance(cue,dict):raise ValueError('Cue must be an object')
        allowed={'time_seconds','uncertainty_seconds','anchor_description','relation','confidence','provenance'}
        if not set(cue)<=allowed:raise ValueError('Unrecognized cue field')
        if cue:
            import math
            if cue.get('relation','near') not in ['near','left_of','right_of','above','below']:raise ValueError('Invalid relation')
            for field,default,low,high in [('uncertainty_seconds',5.,1.,3600.),('confidence',.5,0.,1.)]:
                value=float(cue.get(field,default))
                if not math.isfinite(value) or not low<=value<=high:raise ValueError('Invalid '+field)
            if cue.get('time_seconds') is not None:
                value=float(cue['time_seconds'])
                if not math.isfinite(value) or not 0<=value<row['query_frame']/5:raise ValueError('Time must be within the clip search interval')
            if not isinstance(cue.get('anchor_description',''),str) or len(cue.get('anchor_description',''))>200:raise ValueError('Invalid anchor text')
        modes=list(dict.fromkeys(a.modes))
        if cue and (cue.get('anchor_description') or cue.get('time_seconds') is not None):
            if 'description_only' in modes:modes.append('description_context')
            if 'combined' in modes:modes.append('combined_context')
        requests.append(dict(key=key,description=description.strip(),modes=modes,candidate_count=a.candidates,cues=cue))
    if a.action=='plan':
        print(json.dumps(dict(queries=len(requests),requests=requests,models_started=False),indent=2));return
    for item in CFG.get('background_locks',[]):
        path=Path(item['path']).expanduser()
        try:
            if path.exists():os.kill(int(path.read_text()),0);raise RuntimeError('Wait for '+item['label'])
        except (ProcessLookupError,ValueError):pass
    from preflight import checks
    report=checks(live=True)
    if not report['ok']:raise RuntimeError(json.dumps(report))
    guard();lock=ROOT/'execution.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    awake=None;run_id=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8];all_results={}
    try:
        if sys.platform=='darwin':awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        for req in requests:
            folder=ROOT/'jobs'/(run_id+'_'+req['key']);folder.mkdir(parents=True)
            save(folder/'request.json',req);save(folder/'source_freeze.json',{f.name:sha(f) for f in CODE.glob('*.py')})
            started=time.monotonic()
            for stage in ['encode','retrieve','masks','track']:
                guard();remaining=float(CFG.get('job_timeout_seconds',900))-(time.monotonic()-started)
                if remaining<=0:raise TimeoutError('Per-query time limit reached')
                save(ROOT/'status.json',dict(active=True,query=req['key'],stage=stage,completed_queries=len(all_results),planned_queries=len(requests)))
                with (folder/(stage+'.log')).open('w') as log:
                    subprocess.run([sys.executable,'-u',str(CODE/'worker.py'),stage,str(folder)],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
            all_results[req['key']]=read(folder/'result.json')
            save(ROOT/(run_id+'_results.json'),dict(query_order=keys,completed=list(all_results),results=all_results))
            print('QUERY_COMPLETE',req['key'],len(all_results),'/',len(keys),flush=True)
        save(ROOT/'status.json',dict(active=False,stage='complete',queries=len(all_results),result=run_id+'_results.json'))
    except BaseException as error:
        save(ROOT/'status.json',dict(active=False,stage='stopped',error=str(error),completed_queries=len(all_results)));raise
    finally:
        if awake is not None:awake.terminate()
        lock.unlink(missing_ok=True)


if __name__=='__main__':main()
