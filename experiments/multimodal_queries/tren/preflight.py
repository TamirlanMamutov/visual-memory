"""Check files and optional live prerequisites without loading any model."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import CODE,DATA,CFG,asset_path,media_path


def checks(live=False,hash_weights=False):
    failures=[];catalog=json.loads((DATA/'catalog.json').read_text())['examples']
    for c in catalog:
        for key in ['reference_image','video_path']:
            if not media_path(c['metadata'][key]).is_file():failures.append(c['key']+': missing '+key)
    if live:
        for name in ['torch','torchvision','numpy','transformers','PIL','av','cv2','yaml','hydra','kornia','timm','einops','ftfy','regex','matplotlib','sklearn']:
            if importlib.util.find_spec(name) is None:failures.append('Missing Python module '+name)
        required={'eagle_checkpoint':None,'sam_checkpoint':None,'dinov2_backbone':'config.json',
            'sam_source':'sam2/build_sam.py','eagle_source':'eagle/model.py','tren_root':'assets/tren_region_encoder.pth'}
        for name,child in required.items():
            path=asset_path(name);path=path/child if child else path
            if not path.is_file():failures.append('Missing '+name+(' / '+child if child else ''))
        manifest=json.loads((CODE/'model_manifest.json').read_text())
        for name,digest in manifest['source_hashes'].items():
            path=asset_path('tren_root')/'source'/name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:failures.append('T-REN source missing/mismatch: '+name)
        for name,digest in manifest['eagle_source_hashes'].items():
            path=asset_path('eagle_source')/name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:failures.append('Pinned EAGLE source missing/mismatch: '+name)
        for child in ['assets/bpe_simple_vocab_16e6.txt.gz','assets/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
            'assets/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth','dinov3_source/dinov3/hub/dinotxt.py']:
            if not (asset_path('tren_root')/child).is_file():failures.append('Missing tren_root/'+child)
        for c in catalog:
            root=asset_path('region_cache')/c['key']
            if not (root/'reference.npz').is_file():failures.append('Missing image-query vector: '+c['key'])
            missing=[i for i in range(c['metadata']['query_frame']) if not (root/'frames'/(str(i)+'.npz')).is_file()]
            if missing:failures.append('Missing '+str(len(missing))+' region frames: '+c['key'])
        if hash_weights:
            for entry in manifest['checkpoints']:
                path=asset_path('eagle_checkpoint') if entry['file'].endswith('/last.pt') else asset_path('tren_root')/'assets'/entry['file']
                if not path.is_file():continue
                h=hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
                if h.hexdigest()!=entry['sha256']:failures.append('Checkpoint mismatch: '+entry['file'])
    return dict(mode='live' if live else 'saved_replay',examples=len(catalog),ok=not failures,failures=failures,models_loaded=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--hash-weights',action='store_true');a=p.parse_args()
    result=checks(a.live,a.hash_weights);print(json.dumps(result,indent=2));raise SystemExit(0 if result['ok'] else 1)
