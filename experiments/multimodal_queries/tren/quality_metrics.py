"""Per-query GT metrics for display only. Never used by model retrieval/tracking."""


def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])


def intersection(a,b):return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))


def quality(prediction,ground_truth):
    if not ground_truth:return None
    pred={int(b[0]):b[1:] for b in prediction['bboxes']};gt={int(b[0]):b[1:] for b in ground_truth}
    total_intersection=sum(intersection(pred[f],b) for f,b in gt.items() if f in pred)
    union=sum(area(b) for b in pred.values())+sum(area(b) for b in gt.values())-total_intersection
    stiou=total_intersection/union if union>0 else 0.
    recovered=0;spatial=[]
    for f,b in gt.items():
        inter=intersection(pred[f],b) if f in pred else 0.;den=area(pred[f])+area(b)-inter if f in pred else 0.
        overlap=inter/den if den>0 else 0.;spatial.append(overlap);recovered+=int(overlap>=.5)
    if pred:
        overlap=max(0,min(max(pred),max(gt))-max(min(pred),min(gt))+1)
        tiou=overlap/(max(pred)-min(pred)+1+max(gt)-min(gt)+1-overlap)
    else:tiou=0.
    return dict(stIoU=stiou,tIoU=tiou,recovery_percent=100*recovered/len(gt),recovered_frames=recovered,ground_truth_frames=len(gt),
                mean_box_IoU_on_GT_frames_missing_zero=sum(spatial)/len(gt),evaluation_only=True,against_selected_benchmark_target=True)
