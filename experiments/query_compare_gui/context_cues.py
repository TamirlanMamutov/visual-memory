"""Exploratory soft cue scoring over unchanged T-REN seed candidates."""
import math
import numpy as np


def geometry(target,anchor,relation,diagonal):
    inter=max(0,min(target[2],anchor[2])-max(target[0],anchor[0]))*max(0,min(target[3],anchor[3])-max(target[1],anchor[1]))
    union=(target[2]-target[0])*(target[3]-target[1])+(anchor[2]-anchor[0])*(anchor[3]-anchor[1])-inter
    if union>0 and inter/union>.6:return 0.
    tx,ty=(target[0]+target[2])/2,(target[1]+target[3])/2;ax,ay=(anchor[0]+anchor[2])/2,(anchor[1]+anchor[3])/2
    direction={'near':True,'left_of':tx<ax,'right_of':tx>ax,'above':ty<ay,'below':ty>ay}[relation]
    gap=math.hypot(max(target[0]-anchor[2],anchor[0]-target[2],0),max(target[1]-anchor[3],anchor[1]-target[3],0))
    return float(direction)*math.exp(-gap/max(1.,.15*diagonal))


def rank(items,cues,anchor_regions,original_size):
    if not items:return [],dict(missing_cue_fallback=True)
    raw=np.asarray([p['score'] for p in items]);z=(raw-raw.mean())/max(.01,float(raw.std()));bonus=np.zeros(len(items));used_anchor=set()
    confidence=float(cues.get('confidence',.5));time=cues.get('time_seconds');sigma=float(cues.get('uncertainty_seconds',5.))
    for i,item in enumerate(items):
        if time is not None:bonus[i]+=.25*confidence*math.exp(-.5*((item['frame']/5-time)/sigma)**2)
        anchor=anchor_regions.get(item['frame'])
        if anchor and anchor['quality']>=.20 and anchor['quality']-anchor['frame_median']>=.03:
            compat=geometry(item['box'],anchor['box'],cues.get('relation','near'),math.hypot(*original_size))
            bonus[i]+=.25*confidence*min(1.,max(0.,(anchor['quality']-.20)/.10))*compat
            used_anchor.add(item['frame'])
    if not np.any(bonus):return [dict(p) for p in items],dict(missing_cue_fallback=True,anchor_gate_frames=len(used_anchor))
    return [dict(p,appearance_score=p['score'],score=float(v)) for p,v in zip(items,z+np.minimum(.5,bonus))],dict(missing_cue_fallback=False,anchor_gate_frames=len(used_anchor),maximum_bonus=float(bonus.max()),cue_weights=dict(time=.25,anchor=.25),not_calibrated_probability=True)
