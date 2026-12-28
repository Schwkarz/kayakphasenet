#!/usr/bin/env python3
"""Locked paper metrics for contiguous fine-grained phase segmentation predictions."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

VERSION='kayak-temporal-metrics-v2-20260914'
PHASES=['entry_catch','pull_drive','exit_release','recovery']
OVERLAPS=[0.10,0.25,0.50]
BOUNDARY_MS=[100,200,400]

def split_sequences(labels,predictions,timestamps):
    y=np.asarray(labels).reshape(-1);p=np.asarray(predictions).reshape(-1);t=np.asarray(timestamps).reshape(-1)
    assert y.shape==p.shape==t.shape and np.isfinite(t).all()
    out=[];cy=[];cp=[];ct=[];last=None
    for yy,pp,tt in zip(y,p,t):
        valid=yy>=0 and 0<=pp<4
        contiguous=last is not None and 0<float(tt-last)<=15.0
        if not valid or (cy and not contiguous):
            if cy:out.append((np.asarray(cy),np.asarray(cp),np.asarray(ct)))
            cy=[];cp=[];ct=[]
        if valid:
            cy.append(int(yy));cp.append(int(pp));ct.append(float(tt));last=float(tt)
        else:last=None
    if cy:out.append((np.asarray(cy),np.asarray(cp),np.asarray(ct)))
    assert out and all(len(a)==len(b)==len(c) for a,b,c in out)
    return out

def segments(x):
    x=np.asarray(x,dtype=int);cuts=np.r_[0,1+np.flatnonzero(np.diff(x)!=0),len(x)]
    return [(int(x[a]),int(a),int(b)) for a,b in zip(cuts[:-1],cuts[1:])]

def levenshtein(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def segmental_counts(seqs,threshold):
    tp=fp=total_gt=0
    for y,p,_ in seqs:
        gt=segments(y);pred=segments(p);used=set();total_gt+=len(gt)
        for lab,a,b in pred:
            candidates=[]
            for j,(gl,ga,gb) in enumerate(gt):
                if gl!=lab or j in used:continue
                inter=max(0,min(b,gb)-max(a,ga));union=max(b,gb)-min(a,ga)
                candidates.append((inter/union if union else 0,j))
            best=max(candidates,default=(0,None))
            if best[0]>=threshold:tp+=1;used.add(best[1])
            else:fp+=1
    fn=total_gt-tp;precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(f1=100*f1,precision=100*precision,recall=100*recall,tp=tp,fp=fp,fn=fn)

def transition_boundaries(x,t):
    x=np.asarray(x);idx=1+np.flatnonzero(np.diff(x)!=0)
    return [(int(x[i-1]),int(x[i]),float(t[i])) for i in idx]

def boundary_counts(seqs,tolerance_ms):
    tp=fp=total_gt=0;errors=[]
    for y,p,t in seqs:
        gt=transition_boundaries(y,t);pred=transition_boundaries(p,t);used=set();total_gt+=len(gt)
        for a,b,tt in pred:
            cand=[(abs(tt-gg),j) for j,(ga,gb,gg) in enumerate(gt) if (ga,gb)==(a,b) and j not in used]
            best=min(cand,default=(float('inf'),None))
            if best[0]<=tolerance_ms:tp+=1;used.add(best[1]);errors.append(best[0])
            else:fp+=1
    fn=total_gt-tp;precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(f1=100*f1,precision=100*precision,recall=100*recall,tp=tp,fp=fp,fn=fn,
        matched_mae_ms=float(np.mean(errors)) if errors else None,matched=len(errors))

def duration_summary(seqs):
    gt={k:[] for k in range(4)};pred={k:[] for k in range(4)}
    for y,p,t in seqs:
        dt=float(np.median(np.diff(t))) if len(t)>1 else 10.0
        for lab,a,b in segments(y):gt[lab].append((b-a)*dt)
        for lab,a,b in segments(p):pred[lab].append((b-a)*dt)
    rows={}
    for k,name in enumerate(PHASES):
        gm=float(np.mean(gt[k])) if gt[k] else None;pm=float(np.mean(pred[k])) if pred[k] else None
        rows[name]=dict(true_mean_ms=gm,pred_mean_ms=pm,absolute_mean_error_ms=abs(pm-gm) if gm is not None and pm is not None else None,
            true_segments=len(gt[k]),pred_segments=len(pred[k]))
    return rows

def evaluate(labels,predictions,timestamps):
    seqs=split_sequences(labels,predictions,timestamps)
    y=np.concatenate([s[0] for s in seqs]);p=np.concatenate([s[1] for s in seqs])
    edit=[];illegal=transitions=pred_segments=true_segments=0
    for yy,pp,_ in seqs:
        gy=[x[0] for x in segments(yy)];gp=[x[0] for x in segments(pp)]
        edit.append(100*(1-levenshtein(gp,gy)/max(len(gp),len(gy),1)))
        pred_segments+=len(gp);true_segments+=len(gy)
        for a,b in zip(gp[:-1],gp[1:]):transitions+=1;illegal+=int(b!=(a+1)%4)
    return dict(version=VERSION,sequences=len(seqs),valid_samples=len(y),
        point=dict(macro_f1=float(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)),
            micro_f1=float(f1_score(y,p,labels=[0,1,2,3],average='micro',zero_division=0)),
            balanced_accuracy=float(balanced_accuracy_score(y,p)),accuracy=float(accuracy_score(y,p))),
        segmental={f'f1_at_{int(v*100)}':segmental_counts(seqs,v) for v in OVERLAPS},
        edit_score=float(np.mean(edit)),
        boundary={f'at_{v}ms':boundary_counts(seqs,v) for v in BOUNDARY_MS},
        structure=dict(illegal_transitions=illegal,total_predicted_transitions=transitions,
            illegal_transition_rate=illegal/transitions if transitions else 0.,predicted_segments=pred_segments,true_segments=true_segments,
            predicted_to_true_segment_ratio=pred_segments/true_segments if true_segments else None),
        duration_by_phase=duration_summary(seqs))

def flatten(result,run_id):
    row=dict(run_id=run_id,version=result['version'],sequences=result['sequences'],valid_samples=result['valid_samples'],
        macro_f1=result['point']['macro_f1'],micro_f1=result['point']['micro_f1'],
        balanced_accuracy=result['point']['balanced_accuracy'],accuracy=result['point']['accuracy'],
        edit_score=result['edit_score'],illegal_transition_rate=result['structure']['illegal_transition_rate'],
        predicted_to_true_segment_ratio=result['structure']['predicted_to_true_segment_ratio'])
    for k,v in result['segmental'].items():row[k]=v['f1']
    for k,v in result['boundary'].items():row['boundary_f1_'+k]=v['f1'];row['boundary_mae_'+k]=v['matched_mae_ms']
    return row

def self_test():
    t=np.arange(16)*10.;y=np.repeat(np.arange(4),4);perfect=evaluate(y,y,t)
    assert all(abs(v['f1']-100)<1e-12 for v in perfect['segmental'].values())
    assert perfect['point']['micro_f1']==perfect['point']['accuracy']==1.0
    assert perfect['edit_score']==100 and perfect['structure']['illegal_transition_rate']==0
    assert all(abs(v['f1']-100)<1e-12 and v['matched_mae_ms']==0 for v in perfect['boundary'].values())
    p=y.copy();p[5:7]=3;bad=evaluate(y,p,t)
    assert bad['edit_score']<100 and bad['structure']['illegal_transition_rate']>0 and bad['structure']['predicted_to_true_segment_ratio']>1
    yg=np.r_[y[:8],-100,y[8:]];pg=np.r_[y[:8],-100,y[8:]];tg=np.r_[t[:8],80,t[8:]+10]
    assert evaluate(yg,pg,tg)['sequences']==2
    print(json.dumps(dict(status='passed',version=VERSION,tests=3)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:self_test();return
    assert args.run and (args.run/'predictions/test_predictions.npz').is_file()
    with np.load(args.run/'predictions/test_predictions.npz') as z:r=evaluate(z['labels'],z['predictions'],z['timestamp_ms'])
    r.update(run_id=args.run.name)
    mpath=args.run/'metrics.json'
    if mpath.is_file():
        m=json.loads(mpath.read_text());r.update(experiment=m.get('experiment'),seed=m.get('seed'),test_athlete=m.get('test_athlete'))
        assert abs(r['point']['macro_f1']-m['macro_f1'])<1e-12
        assert abs(r['point']['micro_f1']-r['point']['accuracy'])<1e-12
    out=args.run/'artifacts';out.mkdir(exist_ok=True)
    (out/'temporal_metrics.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    row=flatten(r,args.run.name)
    with (out/'temporal_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    print(json.dumps(dict(status='passed',run_id=args.run.name,macro_f1=row['macro_f1'],micro_f1=row['micro_f1'],f1_at_25=row['f1_at_25'],edit=row['edit_score']),ensure_ascii=False))

if __name__=='__main__':main()
