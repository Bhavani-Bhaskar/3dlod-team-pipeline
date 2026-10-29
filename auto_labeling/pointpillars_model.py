"""A compact PointPillars-style network and dense BEV training targets."""
from __future__ import annotations

import math
import numpy as np

from .training_data import CLASSES, OUTPUT_STRIDE, PILLAR_SIZE, RANGE


def require_torch():
    try:import torch
    except ImportError as error:raise RuntimeError('PyTorch is not installed. Run: .venv/bin/pip install -r requirements-train.txt') from error
    return torch


def pillarize(points,max_points=32,max_pillars=6000):
    """PointPillars features: xyz/intensity, cluster offset and pillar-center offset."""
    xmin,ymin,zmin,xmax,ymax,zmax=RANGE
    mask=(points[:,0]>=xmin)&(points[:,0]<xmax)&(points[:,1]>=ymin)&(points[:,1]<ymax)&(points[:,2]>=zmin)&(points[:,2]<zmax)
    points=points[mask].astype(np.float32,copy=False)
    gx=int((xmax-xmin)/PILLAR_SIZE);gy=int((ymax-ymin)/PILLAR_SIZE)
    ix=np.floor((points[:,0]-xmin)/PILLAR_SIZE).astype(np.int32);iy=np.floor((points[:,1]-ymin)/PILLAR_SIZE).astype(np.int32)
    key=iy*gx+ix;order=np.argsort(key,kind='stable');points,ix,iy,key=points[order],ix[order],iy[order],key[order]
    unique,start,count=np.unique(key,return_index=True,return_counts=True)
    if len(unique)>max_pillars:
        chosen=np.argsort(count)[-max_pillars:];start,count=start[chosen],count[chosen]
    features=[];coords=[]
    for s,n in zip(start,count):
        p=points[s:s+min(int(n),max_points)];mean=p[:,:3].mean(0)
        cx=xmin+(ix[s]+.5)*PILLAR_SIZE;cy=ymin+(iy[s]+.5)*PILLAR_SIZE
        f=np.column_stack([p[:,:4],p[:,:3]-mean,p[:,0]-cx,p[:,1]-cy]).astype(np.float32)
        features.append(f);coords.append((iy[s],ix[s]))
    return features,np.asarray(coords,dtype=np.int64),(gy,gx)


def targets(boxes):
    xmin,ymin,_,xmax,ymax,_=RANGE;scale=PILLAR_SIZE*OUTPUT_STRIDE
    w=int((xmax-xmin)/scale);h=int((ymax-ymin)/scale)
    heat=np.zeros((len(CLASSES),h,w),np.float32);reg=np.zeros((9,h,w),np.float32);mask=np.zeros((h,w),np.float32);cls=np.full((h,w),-1,np.int64)
    for box in boxes:
        x,y,z=box['center'];l,bw,bh=box['dimensions'];fx=(x-xmin)/scale;fy=(y-ymin)/scale;ix,iy=int(fx),int(fy)
        if not (0<=ix<w and 0<=iy<h):continue
        c=CLASSES.index(box['class_name']);radius=max(1,min(5,int(max(l,bw)/scale/2)))
        for yy in range(max(0,iy-radius),min(h,iy+radius+1)):
            for xx in range(max(0,ix-radius),min(w,ix+radius+1)):
                heat[c,yy,xx]=max(heat[c,yy,xx],math.exp(-((xx-fx)**2+(yy-fy)**2)/(2*max(radius/2,0.5)**2)))
        if mask[iy,ix] and l*bw<math.exp(reg[3,iy,ix]+reg[4,iy,ix]):continue
        reg[:,iy,ix]=[fx-ix,fy-iy,z,math.log(l),math.log(bw),math.log(bh),math.sin(box['yaw']),math.cos(box['yaw']),1]
        mask[iy,ix]=1;cls[iy,ix]=c
    return heat,reg,mask,cls


def make_model():
    torch=require_torch();nn=torch.nn
    class PointPillars(nn.Module):
        def __init__(self):
            super().__init__();self.pfn=nn.Sequential(nn.Linear(9,32),nn.ReLU())
            self.backbone=nn.Sequential(nn.Conv2d(32,48,3,2,1),nn.BatchNorm2d(48),nn.ReLU(),nn.Conv2d(48,64,3,1,1),nn.BatchNorm2d(64),nn.ReLU(),nn.Conv2d(64,64,3,1,1),nn.BatchNorm2d(64),nn.ReLU())
            self.heat=nn.Conv2d(64,len(CLASSES),1);self.reg=nn.Conv2d(64,9,1);nn.init.constant_(self.heat.bias,-2.19)
        def forward(self,samples):
            pseudo=[]
            for features,coords,shape in samples:
                canvas=torch.zeros((32,*shape),device=self.heat.weight.device)
                if features:
                    lengths=torch.tensor([len(f) for f in features],device=canvas.device)
                    encoded=self.pfn(torch.cat(features));ids=torch.repeat_interleave(torch.arange(len(features),device=canvas.device),lengths)
                    pooled=torch.full((len(features),32),-torch.inf,device=canvas.device)
                    pooled.scatter_reduce_(0,ids[:,None].expand(-1,32),encoded,reduce='amax',include_self=False)
                    positions=torch.as_tensor(coords,device=canvas.device);canvas[:,positions[:,0],positions[:,1]]=pooled.T
                pseudo.append(canvas)
            x=self.backbone(torch.stack(pseudo));return self.heat(x),self.reg(x)
    return PointPillars()


def focal_loss(logits,target):
    torch=require_torch();p=logits.sigmoid().clamp(1e-4,1-1e-4);pos=target.eq(1);neg=target.lt(1);weight=(1-target).pow(4)
    loss=-(torch.log(p)*(1-p).pow(2)*pos + torch.log(1-p)*p.pow(2)*weight*neg)
    return loss.sum()/pos.sum().clamp(min=1)
