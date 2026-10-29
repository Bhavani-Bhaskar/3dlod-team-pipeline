"""Train and evaluate the local PointPillars prototype."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import time

import numpy as np

from .pointpillars_model import focal_loss, make_model, pillarize, require_torch, targets
from .training_data import CLASSES, OUTPUT_STRIDE, PILLAR_SIZE, RANGE, public_audit, scan_dataset


def atomic_json(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def select(items,limit,seed):
    items=list(items)
    if not limit or len(items)<=limit:return items
    random.Random(seed).shuffle(items);return sorted(items[:limit],key=lambda x:(x['record'],x['frame']))


class Dataset:
    def __init__(self,items):self.items=items
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        item=self.items[index];points=np.fromfile(item['cloud'],dtype='<f4')
        if len(points)%4:raise ValueError(f"Invalid point cloud: {item['cloud']}")
        pillars,coords,shape=pillarize(points.reshape(-1,4));heat,reg,mask,_=targets(item['boxes'])
        return (pillars,coords,shape),heat,reg,mask,item


def collate(batch):
    torch=require_torch();samples=[]
    for pillars,coords,shape in [x[0] for x in batch]:
        samples.append(([torch.from_numpy(x) for x in pillars],coords,shape))
    return samples,torch.from_numpy(np.stack([x[1] for x in batch])),torch.from_numpy(np.stack([x[2] for x in batch])),torch.from_numpy(np.stack([x[3] for x in batch])),[x[4] for x in batch]


def box_iou(a,b):
    ax,ay,_=a['center'];al,aw,_=a['dimensions'];bx,by,_=b['center'];bl,bw,_=b['dimensions']
    ix=max(0,min(ax+al/2,bx+bl/2)-max(ax-al/2,bx-bl/2));iy=max(0,min(ay+aw/2,by+bw/2)-max(ay-aw/2,by-bw/2))
    inter=ix*iy;return inter/max(al*aw+bl*bw-inter,1e-8)


def decode(heat,reg,threshold=0.0,topk=100):
    torch=require_torch();pool=torch.nn.functional.max_pool2d(heat,3,1,1);scores=(heat*(heat==pool)).flatten()
    values,indices=torch.topk(scores,min(topk,scores.numel()));result=[];_,h,w=heat.shape;xmin,ymin,*_=RANGE;scale=PILLAR_SIZE*OUTPUT_STRIDE
    for score,index in zip(values.tolist(),indices.tolist()):
        if score<threshold:break
        c=index//(h*w);cell=index%(h*w);y,x=divmod(cell,w);r=reg[:,y,x]
        dims=np.exp(np.clip(r[3:6].cpu().numpy(),-3,4));yaw=float(np.arctan2(r[6].item(),r[7].item()))
        result.append(dict(class_name=CLASSES[c],score=score,center=[xmin+(x+r[0].item())*scale,ymin+(y+r[1].item())*scale,r[2].item()],dimensions=dims.tolist(),yaw=yaw))
    return result


def metrics(predictions,truth,threshold):
    result={};aps=[]
    for name in CLASSES:
        gt={(i):[b for b in boxes if b['class_name']==name] for i,boxes in enumerate(truth)};total=sum(map(len,gt.values()))
        preds=sorted([(p['score'],i,p) for i,boxes in enumerate(predictions) for p in boxes if p['class_name']==name],reverse=True,key=lambda x:x[0]);used={i:set() for i in gt};tp=[];fp=[]
        for _,i,p in preds:
            options=[(box_iou(p,b),j) for j,b in enumerate(gt[i]) if j not in used[i]]
            best=max(options,default=(0,-1))
            if best[0]>=threshold:tp.append(1);fp.append(0);used[i].add(best[1])
            else:tp.append(0);fp.append(1)
        if total:
            ctp=np.cumsum(tp);cfp=np.cumsum(fp);recall=ctp/total;precision=ctp/np.maximum(ctp+cfp,1)
            ap=float(np.mean([precision[recall>=r].max() if np.any(recall>=r) else 0 for r in np.linspace(0,1,101)]));aps.append(ap)
            result[name]=dict(ground_truth=total,predictions=len(preds),precision=float(precision[-1]) if len(preds) else 0,recall=float(recall[-1]) if len(preds) else 0,ap=ap)
        else:result[name]=dict(ground_truth=0,predictions=len(preds),precision=None,recall=None,ap=None)
    result['mAP']=float(np.mean(aps)) if aps else None;return result


def center_recall(predictions,truth,distances=(1.0,2.0,5.0)):
    totals=sum(len(x) for x in truth);hits={d:0 for d in distances}
    for predicted,actual in zip(predictions,truth):
        for gt in actual:
            closest=min((math.hypot(p['center'][0]-gt['center'][0],p['center'][1]-gt['center'][1]) for p in predicted),default=float('inf'))
            for distance in distances:hits[distance]+=closest<=distance
    return {f'recall_{d:g}m':hits[d]/totals if totals else None for d in distances}|{'ground_truth':totals,'candidates_per_frame':100}


def evaluate(model,loader,device):
    torch=require_torch();model.eval();losses=[];predictions=[];truth=[]
    with torch.no_grad():
        for samples,heat,reg,mask,items in loader:
            samples=[([x.to(device) for x in fs],c,s) for fs,c,s in samples];heat=heat.to(device);reg=reg.to(device);mask=mask.to(device)
            hp,rp=model(samples);positive=mask[:,None]
            loss=focal_loss(hp,heat)+(torch.nn.functional.smooth_l1_loss(rp*positive,reg*positive,reduction='sum')/positive.sum().clamp(min=1))*.2;losses.append(loss.item())
            for h,r,item in zip(hp.sigmoid().cpu(),rp.cpu(),items):predictions.append(decode(h,r));truth.append(item['boxes'])
    return dict(loss=float(np.mean(losses)),bev_iou_025=metrics(predictions,truth,.25),bev_iou_050=metrics(predictions,truth,.50),center_recall=center_recall(predictions,truth),evaluation='Axis-aligned BEV AP plus top-100 center recall; prototype metrics, not official KITTI AP')


def run(args):
    torch=require_torch();torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    report=Path(args.report);checkpoint=Path(args.checkpoint);report.mkdir(parents=True,exist_ok=False);checkpoint.mkdir(parents=True,exist_ok=False)
    status=dict(state='preparing',run_id=report.name,started_at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),epoch=0,epochs=args.epochs)
    atomic_json(report/'status.json',status);snapshot=scan_dataset(args.cache);atomic_json(report/'dataset.json',public_audit(snapshot))
    train_items=select(snapshot['train'],args.max_frames,args.seed);val_limit=max(32,min(len(snapshot['validation']),args.max_frames//4 if args.max_frames else len(snapshot['validation'])));val_items=select(snapshot['validation'],val_limit,args.seed)
    if not train_items or not val_items:raise ValueError('Training and validation splits must both contain frames')
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu');model=make_model().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    train_loader=torch.utils.data.DataLoader(Dataset(train_items),batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    val_loader=torch.utils.data.DataLoader(Dataset(val_items),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    hardware=dict(platform=platform.platform(),python=platform.python_version(),torch=torch.__version__,device=str(device),cuda=torch.version.cuda,cpu=platform.processor(),train_frames=len(train_items),validation_frames=len(val_items))
    atomic_json(report/'hardware.json',hardware);history=[];best=float('inf');stopping=False
    def stop(*_):
        nonlocal stopping;stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for epoch in range(1,args.epochs+1):
            if stopping:break
            model.train();losses=[];started=time.time()
            for samples,heat,reg,mask,_ in train_loader:
                if stopping:break
                samples=[([x.to(device) for x in fs],c,s) for fs,c,s in samples];heat=heat.to(device);reg=reg.to(device);mask=mask.to(device);optimizer.zero_grad(set_to_none=True)
                hp,rp=model(samples);positive=mask[:,None];loss=focal_loss(hp,heat)+(torch.nn.functional.smooth_l1_loss(rp*positive,reg*positive,reduction='sum')/positive.sum().clamp(min=1))*.2
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step();losses.append(loss.item())
            if stopping:break
            validation=evaluate(model,val_loader,device);row=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=validation['loss'],seconds=round(time.time()-started,2),mAP_025=validation['bev_iou_025']['mAP'],mAP_050=validation['bev_iou_050']['mAP'])
            row['center_recall_2m']=validation['center_recall']['recall_2m'];history.append(row);atomic_json(report/'history.json',history);atomic_json(report/'latest_metrics.json',validation)
            torch.save(dict(model=model.state_dict(),classes=CLASSES,range=RANGE,pillar_size=PILLAR_SIZE,epoch=epoch,dataset_fingerprint=snapshot['fingerprint']),checkpoint/'latest.pt')
            if validation['loss']<best:best=validation['loss'];torch.save(model.state_dict(),checkpoint/'best.pt')
            status.update(state='running',epoch=epoch,latest=row);atomic_json(report/'status.json',status);print(json.dumps(row),flush=True)
        status.update(state='stopped' if stopping else 'complete',finished_at=datetime.now(timezone.utc).isoformat());atomic_json(report/'status.json',status)
    except Exception as error:
        status.update(state='failed',error=str(error),finished_at=datetime.now(timezone.utc).isoformat());atomic_json(report/'status.json',status);raise
    finally:
        if history:
            with (report/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
            last=history[-1];(report/'summary.md').write_text(f"# PointPillars prototype run {report.name}\n\nState: {status['state']}  \nTrain frames: {len(train_items)}  \nValidation: final contiguous 20% of MCAP 0, {len(val_items)} frames  \nLast epoch: {last['epoch']}  \nPrototype mAP@0.25 BEV: {last['mAP_025']:.4f}  \nPrototype mAP@0.50 BEV: {last['mAP_050']:.4f}  \nTop-100 center recall at 2 m: {last['center_recall_2m']:.4f}  \n\nThese are prototype metrics, not official KITTI benchmark accuracy.\n")


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch-size',type=int,default=2);p.add_argument('--learning-rate',type=float,default=3e-4);p.add_argument('--max-frames',type=int,default=0);p.add_argument('--seed',type=int,default=17);p.add_argument('--cpu',action='store_true');args=p.parse_args()
    if not 1<=args.epochs<=500 or not 1<=args.batch_size<=16 or not 0<=args.max_frames<=100000 or not 1e-6<=args.learning_rate<=.1:raise ValueError('Invalid training settings')
    run(args)


if __name__=='__main__':main()
