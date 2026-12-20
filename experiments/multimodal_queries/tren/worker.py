"""Real text-conditioned retrieval, then sequential frozen SAM2/EAGLE inference."""
import argparse,gc,importlib.util
from types import SimpleNamespace
from PIL import Image
from experiment_io import *


def encode(folder,request,row):
    if request['modes']==['image_only']:
        save(folder/'text_audit.json',dict(text_encoding_skipped=True,image_only_control=True,response_annotations_used=False));return
    # No backbone is run on the video. Only the typed text is newly encoded.
    spec=importlib.util.spec_from_file_location('demo_readonly_tren_runtime',CODE/'model_runtime.py')
    runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    runtime.save=lambda path,value:save(folder/'audit'/Path(path).name,value)
    model=runtime.Runtime();encoder=model.text_encoder
    del model.image_encoder,model.region_encoder,model.bundle;del model;gc.collect()
    # The original author wrapper uses the same released dino.txt text module.
    import torch,re
    clean=re.sub(r'^(?:a|an)\s+','',request['description'].strip(),flags=re.I)
    with torch.inference_mode():text=encoder([clean])[0].detach().numpy()
    if not np.isfinite(text).all():raise ValueError('Nonfinite description encoding')
    np.save(folder/'text.npy',unit(text));save(folder/'text_audit.json',dict(description=request['description'],text_only_new_encoding=True,
        video_backbone_reextraction=False,response_annotations_used=False))
    anchor=request.get('cues',{}).get('anchor_description','').strip()
    if anchor and any(m.endswith('_context') for m in request['modes']):
        clean_anchor=re.sub(r'^(?:a|an)\s+','',anchor,flags=re.I)
        with torch.inference_mode():vector=encoder([clean_anchor])[0].detach().numpy()
        if not np.isfinite(vector).all():raise ValueError('Nonfinite anchor encoding')
        np.save(folder/'anchor.npy',unit(vector))


def retrieve(folder,request,row):
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0,str(TREN))
    spec=importlib.util.spec_from_file_location('demo_readonly_pilot',CODE/'retrieval_helpers.py')
    pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot);author=pilot.author_models()
    text=np.load(folder/'text.npy') if any(m!='image_only' for m in request['modes']) else None
    image=None
    if any(m in ['image_only','combined','combined_context'] for m in request['modes']):
        with np.load(REGION_CACHE/row['key']/'reference.npz') as d:image=unit(d['visual'][0].copy())
    cache=ROOT/'video_tracks'/row['key'];boxes={}
    if (cache/'members.json').exists():
        result=read(cache/'members.json')
        with np.load(cache/'vectors.npz') as d:
            result.update(track_pred_tokens=torch.from_numpy(d['visual'].copy()),track_text_aligned_tokens=torch.from_numpy(d['text'].copy()))
    else:
        aggregator=author.TemporalTokenAggregator(merging_threshold=.1)
        for frame in range(row['query_frame']):
            if frame%25==0:guard()
            with np.load(REGION_CACHE/row['key']/'frames'/(str(frame)+'.npz')) as d:
                features={n:torch.from_numpy(d[n].copy()) for n in ['pred_tokens','text_aligned_tokens','region_masks']};size=d['original_frame_size']
            aggregator.update(features['pred_tokens'],features['text_aligned_tokens'],features['region_masks'],frame,(int(size[1]),int(size[0])))
        result=aggregator.get_result();cache.mkdir(parents=True,exist_ok=True)
        with (cache/'vectors.tmp').open('wb') as stream:np.savez_compressed(stream,visual=result['track_pred_tokens'].numpy(),text=result['track_text_aligned_tokens'].numpy())
        (cache/'vectors.tmp').replace(cache/'vectors.npz')
        save(cache/'members.json',dict(track_members=result['track_members'],query_frame=row['query_frame'],merging_threshold=.1,response_annotations_used=False))
    for frame in range(row['query_frame']):
        with np.load(REGION_CACHE/row['key']/'frames'/(str(frame)+'.npz')) as d:boxes[frame]=d['boxes'].copy()
    track_visual=(torch.nn.functional.normalize(result['track_pred_tokens'],dim=-1)@torch.from_numpy(image)) if image is not None else None
    track_text=(torch.nn.functional.normalize(result['track_text_aligned_tokens'],dim=-1)@torch.from_numpy(text)) if text is not None else None
    proposals={mode:[] for mode in request['modes']};retrieved_intervals={}
    base_modes=list(dict.fromkeys('description_only' if m=='description_context' else 'combined' if m=='combined_context' else m for m in request['modes']))
    proposals={mode:[] for mode in base_modes};retrieved_intervals={}
    for mode in base_modes:
        values=track_visual if mode=='image_only' else track_text if mode=='description_only' else track_visual*track_text
        prediction=pilot.prediction(result,values.numpy(),'author_threshold',boxes)
        retrieved_intervals[mode]=prediction['temporal_interval']
        for b in prediction['bboxes']:
            frame=b[0];index=int(np.max(np.abs(boxes[frame]-np.asarray(b[1:])[None]),axis=1).argmin())
            with np.load(REGION_CACHE/row['key']/'frames'/(str(frame)+'.npz')) as d:
                visual=float(unit(d['pred_tokens'][index])@image) if image is not None else None
                lexical=float(unit(d['text_aligned_tokens'][index])@text) if text is not None else None
            value=visual if mode=='image_only' else lexical if mode=='description_only' else visual*lexical
            proposals[mode].append(dict(frame=frame,region_index=index,box=b[1:],score=float(value)))
    context_modes=[m for m in request['modes'] if m.endswith('_context')];cue_audit={}
    if context_modes:
        from context_cues import rank
        anchor_regions={};cues=request.get('cues',{})
        if (folder/'anchor.npy').exists():
            anchor=np.load(folder/'anchor.npy')
            for frame in sorted({p['frame'] for items in proposals.values() for p in items}):
                with np.load(REGION_CACHE/row['key']/'frames'/(str(frame)+'.npz')) as d:
                    similarities=unit(d['text_aligned_tokens'])@anchor;index=int(similarities.argmax())
                    anchor_regions[frame]=dict(box=d['boxes'][index].tolist(),quality=float(similarities[index]),frame_median=float(np.median(similarities)))
        for mode in context_modes:
            base='description_only' if mode=='description_context' else 'combined'
            proposals[mode],cue_audit[mode]=rank(proposals[base],cues,anchor_regions,row['original_size'])
            retrieved_intervals[mode]=retrieved_intervals[base]
        save(folder/'context_audit.json',dict(cues=cues,diagnostics=cue_audit,
            fixed_candidate_pool=True,soft_seed_ranking_only=True,response_annotations_used=False,
            does_not_hard_truncate_tracker=True,experimental_not_part_of50_query_confirmation=True))
    # Select seed appearance only within each modality's released T-REN window,
    # matching the completed20-source experiment's first-seed convention.
    chosen=[]
    for mode,items in proposals.items():
        items.sort(key=lambda d:(-d['score'],d['frame'],d['region_index']));mode_chosen=[];vectors=[]
        for proposal in items:
            with np.load(REGION_CACHE/row['key']/'frames'/(str(proposal['frame'])+'.npz')) as d:
                vector=unit(d['pred_tokens'][proposal['region_index']].copy())
            if any(float(vector@v)>=.90 or (abs(proposal['frame']-s['frame'])<=5 and iou(np.asarray([proposal['box']]),np.asarray(s['box']))[0]>=.5) for s,v in zip(mode_chosen,vectors)):continue
            mode_chosen.append(dict(proposal,mode=mode,name=mode+'_'+str(len(mode_chosen))));vectors.append(vector)
            if len(mode_chosen)>=request['candidate_count']:break
        chosen.extend(mode_chosen)
    if not chosen:raise ValueError('No valid retrieved seed')
    save(folder/'seeds.json',dict(seeds=chosen,retrieved_intervals=retrieved_intervals,seed_rule='T-REN author window then highest regional similarity; matched completed20-source default',provided_image_used=any(m in ['image_only','combined','combined_context'] for m in request['modes']),text_used=text is not None,response_annotations_used=False,
        diversity_is_proxy_not_verified_identity=True))


def masks(folder,request,row):
    import torch
    torch.set_num_threads(4);torch.manual_seed(230301)
    sys.path.insert(0,str(parent.SAM_SOURCE))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(parent.SAM_CHECKPOINT),device='cpu').eval().requires_grad_(False))
    seeds=read(folder/'seeds.json')['seeds'];out=[]
    for frame,image in parent.original_frames(row,sorted({s['frame'] for s in seeds})):
        guard();h,w=image.shape[:2];ow,oh=row['original_size']
        with torch.inference_mode():predictor.set_image(image)
        for index,seed in enumerate(seeds):
            if seed['frame']!=frame:continue
            box=np.asarray(seed['box'])*np.asarray([w/ow,h/oh,w/ow,h/oh])
            with torch.inference_mode():ms,qs,_=predictor.predict(box=box,multimask_output=True)
            j=int(qs.argmax());mask=ms[j]>.5;path=folder/('seed_'+str(index)+'.png');Image.fromarray(mask.astype(np.uint8)*255).save(path)
            out.append(dict(seed,index=index,mask_path=str(path),mask_sha256=sha(path),empty=not bool(mask.any()),predicted_quality=float(qs[j])))
        predictor.reset_predictor()
    save(folder/'masks.json',dict(seeds=out,response_annotations_used=False))


def track(folder,request,row):
    import torch,cv2
    torch.set_num_threads(4);torch.manual_seed(23030)
    import tracker_bridge as worker
    ck=worker.load_checkpoint();model=worker.EAGLE(str(worker.BACKBONE)).cpu().eval()
    missing,extra=model.load_state_dict(ck['model'],strict=False)
    if extra or any(not k.startswith('backbone.') for k in missing):raise ValueError('EAGLE checkpoint mismatch')
    model.requires_grad_(False);worker.use_batch_norm_stats(model);args=SimpleNamespace(**ck['args'])
    seeds=read(folder/'masks.json')['seeds'];states={};traces={}
    for frame,image in parent.original_frames(row,sorted({s['frame'] for s in seeds})):
        padded,scale=worker.D.letterbox(image);h,w=image.shape[:2]
        for seed in seeds:
            if seed['frame']!=frame or seed['empty']:continue
            mask=np.asarray(Image.open(seed['mask_path']))>0;query=np.zeros((448,448),dtype=np.uint8)
            cw,ch=round(w*scale),round(h*scale);query[:ch,:cw]=cv2.resize(mask.astype(np.uint8),(cw,ch),interpolation=cv2.INTER_NEAREST)
            box=worker.D.mask_to_box(query)
            if box is None:continue
            name=seed['name'];states[name]=worker.initialize(model,padded,query,box,row['query_frame'],args)
            traces[name]=dict(scores=[],boxes=[])
    if not states:raise ValueError('All retrieved seed masks were empty')
    for frame,image in parent.original_frames(row,range(row['query_frame'])):
        guard();padded,scale=worker.D.letterbox(image);h,w=image.shape[:2];ow,oh=row['original_size']
        with torch.no_grad():features=model.features(torch.from_numpy(padded[None]))
        for name,state in states.items():
            with torch.no_grad():logits,_=model.segment(features,state.sigma,state.c)
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite EAGLE logits')
            box=worker.D.mask_to_box((logits[0,0]>0).numpy());confidence=0.
            if box is not None:
                box=[float(np.clip(box[0]/scale*ow/w,0,ow)),float(np.clip(box[1]/scale*oh/h,0,oh)),float(np.clip(box[2]/scale*ow/w,0,ow)),float(np.clip(box[3]/scale*oh/h,0,oh))]
                if box[2]>box[0] and box[3]>box[1]:
                    traces[name]['boxes'].append([frame]+box);confidence=float(worker.confidence(logits)[0])
            traces[name]['scores'].append(round(confidence,6))
        if frame%10==0 or frame+1==row['query_frame']:save(folder/'progress.json',dict(frame=frame,total_frames=row['query_frame'],updated=time.time()))
    from_trace,to_json=parent.infer_tools();predictions={n:to_json(from_trace(t,window=5,peak=.8)) for n,t in traces.items()}
    results={}
    for mode in request['modes']:
        pool={s['name']:predictions[s['name']] for s in seeds if s['mode']==mode and s['name'] in predictions}
        if not pool:results[mode]=dict(prediction=dict(score=0.,bboxes=[]),candidates={},selected_candidate=None,candidate_count=0);continue
        chosen=max(pool,key=lambda n:pool[n]['score']);results[mode]=dict(prediction=pool[chosen],candidates=pool,selected_candidate=chosen,candidate_count=len(pool))
    preferred=results.get('combined_context',results.get('combined',results.get('description_context',results.get('description_only',results.get('image_only')))))
    save(folder/'result.json',dict(prediction=preferred['prediction'],modes=results,
        description=request['description'],candidate_count_per_mode=request['candidate_count'],
        actual_text_conditioned_seed_retrieval=any(m!='image_only' for m in request['modes']),reranking_saved_image_candidates_only=False,
        description_branch_uses_provided_image=False,image_branch_uses_text=False,no_global_training=True,
        confidence_is_not_accuracy_or_calibrated_probability=True,
        optional_context=request.get('cues',{}),context_experimental=bool(request.get('cues')),
        frozen_memory_no_online_updates=True,development_demo_not_new_benchmark=True))
    save(folder/'traces.json',traces)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['encode','retrieve','masks','track']);parser.add_argument('job');args=parser.parse_args()
    guard();folder,request,row=load_job(args.job)
    globals()[args.stage](folder,request,row)
