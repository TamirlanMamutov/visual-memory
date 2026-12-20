"""Independent official all/all scoring; this is the only runner that reads GT."""
import argparse,contextlib,hashlib,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','truth','evaluator-root','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--predictions',type=Path,help='Optional new run.py output; otherwise replay the saved arms')
    p.add_argument('--bootstrap',type=int,default=0);a=p.parse_args()
    import numpy as np
    from experiments.candidate_tools.evaluate import official_api
    read=lambda p:json.loads(p.read_text());bundle=read(a.bundle);truth=read(a.truth)['queries'];rows=bundle['queries'];keys=[r['key'] for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(truth):raise ValueError('Exact unique query/GT coverage required')
    arms=bundle['arms']
    if a.predictions:
        data=read(a.predictions)['results']
        if set(data)!=set(keys):raise ValueError('New results need exact query coverage')
        names=list(next(iter(data.values()))['modes'])
        if any(set(d['modes'])!=set(names) for d in data.values()):raise ValueError('Input modes differ between queries')
        arms={n:{k:data[k]['modes'][n]['prediction'] for k in keys} for n in names}
    compute,BBox,ResponseTrack=official_api(a.evaluator_root)
    target={k:ResponseTrack([BBox(*b) for b in truth[k]]) for k in keys}
    crops={r['key']:BBox(r['reference_frame'],*r['reference_box']) for r in rows}
    for name,pred in arms.items():
        if set(pred)!=set(keys):raise ValueError('Exact arm coverage required: '+name)
        for row in rows:
            d=pred[row['key']];frames=[b[0] for b in d['bboxes']]
            if frames!=sorted(set(frames)) or any(not 0<=f<row['query_frame'] for f in frames):raise ValueError('Invalid/post-query frame')
            if not np.isfinite([d['score']]+[x for b in d['bboxes'] for x in b]).all():raise ValueError('Nonfinite prediction')
    mapping={'stAP25':('SpatioTemporal AP','IoU=0.25'),'tAP25':('Temporal AP','IoU=0.25'),'Recovery':('Tracking','IoU=0.50'),'Success':('Success','IoU=0.05')}
    def score(pred,selection):
        tracks=[[ResponseTrack([BBox(*b) for b in pred[k]['bboxes']],score=pred[k]['score'])] for k in selection]
        with contextlib.redirect_stdout(io.StringIO()):
            raw=compute(tracks,[target[k] for k in selection],[crops[k] for k in selection],vc_rt_pairings={'all':('all','all')})['all']
        return {n:float(next(v for k,v in raw.items() if k.strip().startswith(prefix) and k.strip().endswith(suffix))) for n,(prefix,suffix) in mapping.items()}
    metrics={name:score(pred,keys) for name,pred in arms.items()};verified=None
    if not a.predictions:
        for name,m in metrics.items():
            for label,value in m.items():
                if abs(value-bundle['expected_metrics'][name][label])>1e-10:raise AssertionError((name,label,value,bundle['expected_metrics'][name][label]))
        verified=True
    uncertainty={}
    if a.bootstrap:
        groups={}
        for row in rows:groups.setdefault(row['source'],[]).append(row['key'])
        sources=list(groups);rng=np.random.default_rng(2301203);contrasts=bundle.get('contrasts',{}) if not a.predictions else {}
        draws={name:[] for name in contrasts}
        for _ in range(a.bootstrap):
            sampled=[k for i in rng.integers(0,len(sources),len(sources)) for k in groups[sources[i]]]
            value={n:score(pred,sampled)['stAP25'] for n,pred in arms.items()}
            for name,c in contrasts.items():draws[name].append(value[c['method']]-value[c['reference']])
        uncertainty={name:dict(delta_stAP25=metrics[c['method']]['stAP25']-metrics[c['reference']]['stAP25'],paired_source_bootstrap95=np.quantile(draws[name],[.025,.975]).tolist()) for name,c in contrasts.items()}
    result=dict(queries=len(keys),source_videos=len({r['source'] for r in rows}),metrics=metrics,uncertainty=uncertainty,
        official_pairing='all/all',expected_metrics_verified=verified,scope=bundle.get('scope'),bootstrap_samples=a.bootstrap,
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.bundle,a.truth]+([a.predictions] if a.predictions else [])},models_loaded=False)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['queries','source_videos','metrics','expected_metrics_verified']},indent=2))


if __name__=='__main__':main()
