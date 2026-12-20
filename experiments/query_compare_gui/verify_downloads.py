"""Check downloaded model assets using stdlib only; never load tensors."""
import argparse,hashlib,json
from pathlib import Path


def verify(config_path,hash_files=False):
    config_path=Path(config_path).expanduser().resolve();config=json.loads(config_path.read_text())
    manifest=json.loads(Path(__file__).with_name('download_manifest.json').read_text());results=[]
    def resolve(key):
        p=Path(config[key]).expanduser()
        return p.resolve() if p.is_absolute() else (config_path.parent/p).resolve()
    for asset in manifest['weight_files']:
        result=dict(file=asset['file'],config_key=asset['config_key'],ok=False)
        if not config.get(asset['config_key']):result['error']='Configuration path missing'
        else:
            path=resolve(asset['config_key'])
            if asset['relative_path']:path/=asset['relative_path']
            if not path.is_file():result['error']='File missing'
            elif path.stat().st_size!=asset['bytes']:result['error']='File size differs from tested asset'
            elif hash_files:
                h=hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
                result.update(ok=h.hexdigest()==asset['sha256'],sha256=h.hexdigest())
                if not result['ok']:result['error']='SHA-256 differs from tested asset'
            else:result.update(ok=True,checksum_not_computed=True)
        results.append(result)
    backbone=manifest['dinov2_backbone'];missing=[]
    if config.get(backbone['config_key']):
        missing=[name for name in backbone['files'] if not (resolve(backbone['config_key'])/name).is_file()]
    else:missing=backbone['files']
    results.append(dict(file='DINOv2-base directory',ok=not missing,missing=missing,revision_expected=backbone['revision'],revision_not_inferred_from_local_files=True))
    return dict(ok=all(r['ok'] for r in results),files=results,hash_files=hash_files,models_loaded=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--sha256',action='store_true');a=p.parse_args()
    result=verify(a.config,a.sha256);print(json.dumps(result,indent=2));raise SystemExit(0 if result['ok'] else 1)
