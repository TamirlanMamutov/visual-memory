"""Matched author-threshold selection; no labels are read here."""
import importlib.util
from settings import asset_path
ROOT=asset_path("tren_root")

def author_models():
    spec=importlib.util.spec_from_file_location('tren_query_models',ROOT/'source/video_query_search/models.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def prediction(track_info,scores,selector,boxes):
    import numpy as np
    if not len(scores):return dict(score=0.,bboxes=[],temporal_interval=None,selected_track_ids=[])
    if selector=='author_threshold':
        selected=np.flatnonzero(scores>=.18).tolist()
        if not selected:selected=[int(scores.argmax())]
        confidence=1.
    else:
        selected=[int(scores.argmax())];confidence=float(np.clip((scores[selected[0]]+1)/2,0,1))
    choices={}
    for track in selected:
        for frame,region in track_info['track_members'][track]:
            previous=choices.get(frame)
            if previous is None or float(scores[track])>previous[0]:choices[frame]=(float(scores[track]),region)
    if not choices:return dict(score=0.,bboxes=[],temporal_interval=None,selected_track_ids=selected)
    end=max(choices);start=end
    while start-1 in choices:start-=1
    output=[]
    for frame in range(start,end+1):
        box=boxes[frame][choices[frame][1]].tolist()
        if box[2]>box[0] and box[3]>box[1]:output.append([int(frame)]+box)
    if not output:return dict(score=0.,bboxes=[],temporal_interval=None,selected_track_ids=selected)
    return dict(score=confidence,bboxes=output,temporal_interval=[start,end],selected_track_ids=selected)
