"""Offline, memory-mapped loading of the unmodified T-REN model definitions."""
from pathlib import Path
import copy
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time

from settings import CFG, asset_path
ROOT = asset_path('tren_root')
W = ROOT.parent
sys.path.insert(0, str(ROOT / 'source'))
sys.path.insert(0, str(ROOT / 'dinov3_source'))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def guard():
    from experiment_io import guard as check_resources
    check_resources()


def config():
    import yaml
    result = yaml.safe_load((ROOT / 'source/video_query_search/config.yaml').read_text())['tren']
    result['logging'] = dict(save_dir=str(ROOT), exp_name='assets')
    result['parameters']['batch_size'] = 1
    result['parameters']['num_workers'] = 0
    return result


class Runtime:
    def __init__(self):
        import numpy as np
        import torch
        from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
        import model as author
        self.torch = torch
        torch.set_num_threads(4)
        torch.manual_seed(7)
        np.random.seed(7)
        guard()
        started = time.monotonic()
        # No random CPU-sized model allocation. Every learned tensor below must
        # be assigned from an approved checkpoint; meta tensors are rejected.
        with torch.device('meta'):
            bundle, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
                pretrained=False, bpe_path_or_url=str(ROOT / 'assets/bpe_simple_vocab_16e6.txt.gz'))
        print('TREN_ARCHITECTURE_CREATED', flush=True)
        backbone_state = torch.load(ROOT / 'assets/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
            map_location='cpu', weights_only=True, mmap=True)
        backbone_result = bundle.visual_model.backbone.load_state_dict(backbone_state, strict=True, assign=True)
        del backbone_state
        text_state = torch.load(ROOT / 'assets/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth',
            map_location='cpu', weights_only=True, mmap=True)
        expected_missing = {'visual_model.backbone.' + key for key in bundle.visual_model.backbone.state_dict()}
        result = bundle.load_state_dict(text_state, strict=False, assign=True)
        if set(result.missing_keys) != expected_missing or result.unexpected_keys:
            raise ValueError('Unexpected DINOv3/dino.txt checkpoint key mismatch')
        del text_state
        bundle.eval().requires_grad_(False)
        self.bundle = bundle
        self.tokenizer = tokenizer
        self.config = config()
        # The author's constructors each call torch.hub. Supply independent
        # wrapper registries sharing the same immutable tensors, avoiding three
        # duplicate backbones and any network access. Source files stay intact.
        def local_hub(repository, name, *args, **kwargs):
            if repository != 'facebookresearch/dinov3' or name != 'dinov3_vitl16_dinotxt_tet1280d20h24l':
                raise ValueError('Unexpected torch.hub request')
            wrapper = copy.copy(bundle)
            wrapper._modules = bundle._modules.copy()
            return wrapper, tokenizer
        original_hub = torch.hub.load
        torch.hub.load = local_hub
        try:
            self.image_encoder = author.FeatureExtractor(self.config, device='cpu').eval().requires_grad_(False)
            self.text_encoder = author.TextEncoder(self.config, device='cpu').eval().requires_grad_(False)
        finally:
            torch.hub.load = original_hub
        checkpoint = torch.load(ROOT / 'assets/tren_region_encoder.pth',
            map_location='cpu', weights_only=True, mmap=True)
        region_state = checkpoint['ren_region_encoder_state']
        checkpoint_info = {k: v for k, v in checkpoint.items() if isinstance(v, (int, float))}
        del checkpoint
        with torch.device('meta'):
            self.region_encoder = author.RegionEncoder(self.config)
        region_result = self.region_encoder.load_state_dict(region_state, strict=True, assign=True)
        del region_state
        self.region_encoder.eval().requires_grad_(False)
        all_modules = [bundle, self.region_encoder]
        if any(t.is_meta for m in all_modules for t in list(m.parameters()) + list(m.buffers())):
            raise ValueError('Uninitialized meta tensor retained')
        self.resolution = self.config['parameters']['image_resolution']
        self.patch_size = self.config['architecture']['patch_size']
        coords = np.linspace(self.patch_size // 2, self.resolution - self.patch_size // 2,
            self.resolution // self.patch_size, dtype=int)
        self.grid = torch.tensor([(y, x) for y in coords for x in coords])
        self.load_audit = dict(torch_version=str(torch.__version__), device='cpu', dtype='float32',
            image_resolution=self.resolution, batch_size=1, all_weights_frozen=True,
            meta_parameters_remaining=False, backbone_strict_load=True, region_strict_load=True,
            text_head_missing_keys_only_preloaded_backbone=True,
            region_missing=list(region_result.missing_keys), region_unexpected=list(region_result.unexpected_keys),
            checkpoint=checkpoint_info, model_load_seconds=time.monotonic() - started,
            adaptation='CPU, memory-mapped assign load, shared frozen modules; author inference definitions unchanged')
        save(ROOT / 'model_load_audit.json', self.load_audit)
        print('TREN_ALL_CHECKPOINTS_LOADED', self.load_audit['model_load_seconds'], flush=True)
        gc.collect()

    def encode_image(self, image):
        import numpy as np
        from torchvision.transforms import functional as tf
        torch = self.torch
        guard()
        image = np.asarray(image).copy()
        tensor = tf.resize(tf.to_tensor(image), [self.resolution, self.resolution], antialias=True)[None]
        with torch.inference_mode():
            features = self.image_encoder(tensor)['feature_maps']
            outputs = self.region_encoder(features, [self.grid], aggregate_tokens=True)
        result = {key: outputs[key][0].detach().cpu() for key in ['pred_tokens', 'text_aligned_tokens', 'region_masks']}
        if any(not torch.isfinite(value).all() for value in result.values()):
            raise ValueError('Nonfinite T-REN output')
        if result['pred_tokens'].shape[0] < 1:
            raise ValueError('No T-REN regions')
        return result

    def encode_texts(self, texts):
        # Keep the author's prompt while removing redundant user-supplied
        # leading articles, e.g. "a red tin" -> "photo of a red tin".
        clean = [re.sub(r'^(?:a|an)\s+', '', text.strip(), flags=re.I) for text in texts]
        with self.torch.inference_mode():
            tokens = self.text_encoder(clean)
        if not self.torch.isfinite(tokens).all():
            raise ValueError('Nonfinite T-REN text output')
        return tokens


def original_frames(row, wanted):
    """Read original RGB frames at existing 5-fps benchmark indices, with offsets."""
    import av
    wanted = sorted(set(map(int, wanted)))
    if not wanted:
        return
    with av.open(row['video_path']) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        tb = float(stream.time_base)
        offset = row['source_offset']
        index = 0
        def seek(frame):
            container.seek(int(max(0, offset + frame / 5 - 1) / tb), stream=stream, backward=True)
        seek(wanted[0])
        while index < len(wanted):
            reseek = False
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = frame.pts * tb
                while index < len(wanted) and offset + wanted[index] / 5 <= t + .5 / 30:
                    yield wanted[index], frame.to_ndarray(format='rgb24')
                    index += 1
                if index >= len(wanted):
                    return
                if offset + wanted[index] / 5 - t > 10:
                    seek(wanted[index]); reseek = True; break
            if not reseek:
                raise ValueError('Requested frame was not decoded')
