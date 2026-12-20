"""Use the pinned EAGLE implementation without changing that checkout."""
from types import SimpleNamespace
import sys
import numpy as np
import torch
from settings import asset_path
sys.path.insert(0,str(asset_path('eagle_source')))
from eagle import data as D
from eagle.model import EAGLE,confidence,use_batch_norm_stats
from eagle.infer import QueryState,augment_query
BACKBONE=asset_path('dinov2_backbone')


def load_checkpoint():
    reconstruct=np._core.multiarray._reconstruct if hasattr(np,'_core') else np.core.multiarray._reconstruct
    with torch.serialization.safe_globals([reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))]):
        return torch.load(asset_path('eagle_checkpoint'),map_location='cpu',weights_only=True)


def initialize(model,image,mask,box,cutoff,args):
    aug=augment_query(image,mask,box)
    with torch.no_grad():features=model.features(torch.from_numpy(np.stack([x[0] for x in aug])))
    masks=torch.from_numpy(np.stack([x[1] for x in aug])).float()[:,None]
    return QueryState(model,dict(query_frame=cutoff),features,masks,[x[2] for x in aug],torch.device('cpu'),args)
