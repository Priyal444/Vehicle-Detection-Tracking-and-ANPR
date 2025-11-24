from ultralytics import YOLO
import numpy as np

# Mapping of COCO dataset class IDs to your vehicle types
VEHICLE_CLASS_MAP = {
    2: '4-wheeler', # car
    3: '2-wheeler', # motorcycle
    5: 'heavy',     # bus
    7: 'heavy'      # truck
}

class Detector:
    def __init__(self, cfg):
        model_path = cfg.get('model', 'yolov8n.pt')
        self.model = YOLO(model_path)
        self.conf = cfg.get('conf_thres', 0.25)
        self.iou = cfg.get('iou_thres', 0.45)
        self.keep_classes = cfg.get('classes', None)
        self.class_map = VEHICLE_CLASS_MAP

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            imgsz=640,
            conf=self.conf,
            iou=self.iou,
            device=0 if self.model.device.type=='cuda' else 'cpu'
        )
        res = results[0]
        detections = []
        if res.boxes is None:
            return detections
        
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        
        for (x1, y1, x2, y2), s, cid in zip(boxes, scores, cls_ids):
            if self.keep_classes and cid not in self.keep_classes:
                continue
            
            vehicle_type = self.class_map.get(cid, 'unknown')
            detections.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'conf': float(s),
                'class_id': int(cid),
                'class_name': vehicle_type
            })
        return detections