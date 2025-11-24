import easyocr
import cv2
import numpy as np
from collections import deque, Counter
from ultralytics import YOLO
import re

class ANPR:
    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = cfg.get('enabled', False)
        if not self.enabled:
            return

        self.detector = YOLO(cfg['detector_model'])
        self.min_det_conf = cfg['min_det_conf']

        self.reader = easyocr.Reader(cfg['ocr_params']['languages'], gpu=False)
        self.allowlist = cfg['ocr_params'].get('allowlist', None)
        
        self.voting_window = cfg['voting_window']
        self.min_votes = cfg['min_votes']
        self.min_ocr_conf = cfg['min_ocr_conf']
        self.region_regex = cfg.get('region_regex', None)
        self.preprocess_params = cfg['preprocess']
        
        self.plate_buffers = {}

    def process_vehicle(self, vehicle_crop, track_id):
        if not self.enabled:
            return None, 0.0

        if vehicle_crop is None or vehicle_crop.size == 0:
            return None, 0.0

        plate_results = self.detector(vehicle_crop, verbose=False, conf=self.min_det_conf)
        if not plate_results or not plate_results[0].boxes:
            return None, 0.0

        best_plate_box = plate_results[0].boxes.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, best_plate_box)
        plate_crop = vehicle_crop[y1:y2, x1:x2]
        
        processed_plate = self._preprocess_image(plate_crop)

        ocr_results = self.reader.readtext(processed_plate, allowlist=self.allowlist, detail=1)
        
        if ocr_results:
            best_read = ocr_results[0]
            raw_text, confidence = best_read[1], best_read[2]
            return self._temporal_vote(track_id, raw_text, confidence)
        
        return None, 0.0

    def _preprocess_image(self, img):
        if img.size == 0:
            return img
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.preprocess_params.get('denoise', False):
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
        if self.preprocess_params.get('use_clahe', False):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        return gray

    def _temporal_vote(self, track_id, new_read, confidence):
        if track_id not in self.plate_buffers:
            self.plate_buffers[track_id] = deque(maxlen=self.voting_window)
        
        if new_read and confidence >= self.min_ocr_conf:
            self.plate_buffers[track_id].append(new_read)

        if len(self.plate_buffers[track_id]) >= self.min_votes:
            vote_counts = Counter(self.plate_buffers[track_id])
            most_common_read, count = vote_counts.most_common(1)[0]
            
            if self.region_regex and not re.match(self.region_regex, most_common_read):
                return None, 0.0
            
            if count >= self.min_votes:
                stability_score = count / self.voting_window
                return most_common_read, stability_score
        return None, 0.0