"""Export only the existing development examples into a PRIVATE replay bundle.

No model inference, new annotations, upload, or checkpoint copying.
"""
import argparse,hashlib,json,os,shutil
from pathlib import Path


def read(p):return json.loads(p.read_text())


def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def export(workspace,output,media='metadata',keys=None):
    w=workspace.resolve();out=output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty private destination')
    rows=read(w/'tren_temporal_recovery_20261130_v1/protocol.json')['cases']
    if keys:
        wanted=set(keys);rows=[r for r in rows if r['key'] in wanted]
        if len(rows)!=len(wanted):raise ValueError('A requested development query was not found')
    predictions=read(w/'tren_temporal_recovery_20261130_v1/predictions.json')
    source_gt=read(w/'description_gui_pilot_20261201_v1/evaluation_only/ground_truth.json')['queries']
    examples=[];files={}
    for c in rows:
        r=c['reference_and_video_metadata'];key=c['key']
        metadata={k:r[k] for k in ['key','clip_uid','source','query_frame','fps','original_size',
            'reference_frame','reference_box','source_offset','object_name','texts']}
        for name,relative in [('reference_image','media/references/'+key+'.png'),('video_path','media/videos/'+r['clip_uid']+'.mp4')]:
            source=Path(r[name]);metadata[name]=relative
            files[relative]=source
        old=predictions[key]
        examples.append(dict(key=key,metadata=metadata,tracks=dict(image_only=old['image_box__full_model_conf'],
            description_only=old['detailed_box__full_model_conf'],combined=old['joint_box__full_model_conf'])))
    total=sum(p.stat().st_size for p in files.values());out.mkdir(parents=True,exist_ok=True)
    if media=='copy' and shutil.disk_usage(out).free<total+20*1024**3:raise RuntimeError('Copy would leave less than20GiB; use metadata or same-volume hardlinks')
    entries=[]
    for relative,source in files.items():
        dest=out/relative
        if media!='metadata':
            dest.parent.mkdir(parents=True,exist_ok=True)
            if media=='hardlink':os.link(source.resolve(),dest)
            else:shutil.copy2(source,dest)
        entries.append(dict(path=relative,bytes=source.stat().st_size,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.suffix.lower()=='.png' else None))
    write(out/'catalog.json',dict(schema_version=1,development_only=True,examples=examples))
    write(out/'evaluation_only/ground_truth.json',dict(queries={c['key']:source_gt[c['key']] for c in rows if c['key'] in source_gt}))
    write(out/'bundle_manifest.json',dict(schema_version=1,examples=len(rows),media_mode=media,
        media_bytes=total,files=entries,video_checksums_not_computed=True,
        licensed_private_assets=True,no_checkpoints=True,no_region_features=True))
    return dict(examples=len(rows),media_bytes=total,media_mode=media)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    group=p.add_mutually_exclusive_group();group.add_argument('--copy-media',action='store_true');group.add_argument('--hardlink-media',action='store_true')
    p.add_argument('--keys',nargs='+');a=p.parse_args()
    print(json.dumps(export(a.workspace,a.output,'copy' if a.copy_media else 'hardlink' if a.hardlink_media else 'metadata',a.keys),indent=2))
