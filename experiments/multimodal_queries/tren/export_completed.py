"""Export a PRIVATE scientific replay of the seven completed matched20 arms."""
import argparse,hashlib,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise ValueError('Choose a new private output directory')
    w=a.workspace;read=lambda p:json.loads(p.read_text());rows=[c['reference_and_video_metadata'] for c in read(w/'tren_temporal_recovery_20261130_v1/protocol.json')['cases']]
    old=read(w/'tren_temporal_recovery_20261130_v1/predictions.json')
    mapping={'image_only':'image_box__full_model_conf','description_only':'detailed_box__full_model_conf','image_description':'joint_box__full_model_conf',
        'native_EAGLE_image':'native_EAGLE_image_control','fixed_window_image_description':'joint_box__fixed_original_conf'}
    arms={name:{r['key']:old[r['key']][mode] for r in rows} for name,mode in mapping.items()}
    arms['image_short_description']={};arms['two_candidate_image_description']={}
    for r in rows:
        d=read(w/'tren_candidate_study_20261201_v1/candidate_predictions'/(r['key']+'.json'))
        arms['image_short_description'][r['key']]=d['candidates']['image_attribute_first']
        arms['two_candidate_image_description'][r['key']]=d['candidates'][d['decisions']['joint__two_semantic_margin2']]
    gt=read(w/'description_gui_pilot_20261201_v1/evaluation_only/ground_truth.json')['queries']
    evidence=read(w/'description_gui_pilot_20261201_v1/evidence.json')
    a.out.mkdir(parents=True)
    data=dict(schema_version=1,queries=[dict(key=r['key'],source=r['source'],query_frame=r['query_frame'],reference_box=r['reference_box'],reference_frame=r['reference_frame']) for r in rows],arms=arms,
        scope='20 exposed official-training sources; assistant descriptions; no independent/full-benchmark claim',expected_metrics=evidence['metrics'],contrasts=evidence['contrasts'])
    for name,value in [('bundle.json',data),('truth.json',dict(queries={r['key']:gt[r['key']] for r in rows}))]:
        (a.out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.iterdir() if p.is_file()}
    (a.out/'SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('PRIVATE_REPLAY_EXPORTED',len(rows),'queries',len(arms),'arms; no images, video, weights or feature caches')


if __name__=='__main__':main()
