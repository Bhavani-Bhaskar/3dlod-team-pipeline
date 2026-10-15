"""Optional local camera detector: supporting evidence, never automatic ground truth."""
import threading
import numpy as np


def overlap(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:])
    intersection=float(np.prod(np.maximum(hi-lo,0)))
    aa=float(np.prod(np.maximum(np.array(a[2:])-a[:2],0)))
    bb=float(np.prod(np.maximum(np.array(b[2:])-b[:2],0)))
    return intersection/max(aa+bb-intersection,1e-9)


def attach_evidence(boxes,detections):
    for box in boxes:
        image_box=box.get('image_bbox')
        if image_box is None:
            box['camera_evidence']='outside_camera_or_unprojectable';continue
        matches=[(overlap(image_box,d['bbox']),d) for d in detections]
        score,detection=max(matches,key=lambda item:item[0]) if matches else (0,None)
        if detection and score>=.15:
            box['camera_evidence']=dict(label=detection['label'],score=detection['score'],iou=score)
            box['suggested_class']={'person':'Pedestrian','car':'Car','truck':'Car','bus':'Car','motorcycle':'Bikes','bicycle':'Bikes'}[detection['label']]
            if detection['label']=='person':box['review_priority']='candidate'
            # Keep user's Pedestrian default until the reviewer deliberately changes it.
        else:
            box['camera_evidence']='no_detection_support'
            box['review_priority']='uncertain'
            box['flags'].append('no_camera_detection_support_not_proof_of_absence')


class CameraDetector:
    def __init__(self,cache):
        import torch
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large,SSDLite320_MobileNet_V3_Large_Weights
        torch.hub.set_dir(str(cache))
        self.torch=torch;self.lock=threading.Lock();self.weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model=ssdlite320_mobilenet_v3_large(weights=self.weights).eval()
        self.transform=self.weights.transforms();self.names=self.weights.meta['categories']

    def __call__(self,path):
        from PIL import Image
        with Image.open(path) as image:tensor=self.transform(image.convert('RGB'))
        with self.lock,self.torch.inference_mode():result=self.model([tensor])[0]
        wanted={'person','car','truck','bus','motorcycle','bicycle'}
        return [dict(label=self.names[int(label)],score=float(score),bbox=box.tolist()) for box,label,score in
                zip(result['boxes'],result['labels'],result['scores']) if float(score)>=.5 and self.names[int(label)] in wanted]
