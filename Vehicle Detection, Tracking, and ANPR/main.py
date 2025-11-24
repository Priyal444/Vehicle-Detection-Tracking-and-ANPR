import os
import argparse
import yaml
import cv2
import pandas as pd
from tqdm import tqdm
from detector import Detector
from tracker import Tracker
from anpr import ANPR
from utils import Annotator, save_csv, save_json, compute_summary
import math

# A dictionary to store the history of each tracked object's position
history = {}
# Dictionaries to track which objects have crossed the lines
counted_down = {}
counted_up = {}

def run_pipeline(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    os.makedirs(cfg['output_dir'], exist_ok=True)
    input_video = cfg['input_video']

    det = Detector(cfg['detector'])
    trk = Tracker(cfg['tracker'])
    anpr = ANPR(cfg.get('anpr', {'enabled': False}))

    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_vid = None
    if cfg.get('save_video', True):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_vid = cv2.VideoWriter(os.path.join(cfg['output_dir'], 'annotated.mp4'), fourcc, fps, (width, height))

    rows = []
    frame_idx = 0
    pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), desc='Processing')

    red_line_y = int(height * 0.2)
    blue_line_y = int(height * 0.8)
    offset = 10

    total_down_count = 0
    total_up_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = det.detect(frame)
        tracks = trk.update_tracks(detections, frame=frame)
        
        ann = Annotator(frame)
        
        ann.line((0, red_line_y), (width, red_line_y), (0, 0, 255), 2)
        ann.line((0, blue_line_y), (width, blue_line_y), (255, 0, 0), 2)

        for t in tracks:
            bbox = t['bbox']
            tid = t['track_id']
            cls = t.get('class_name', 'unknown')
            x1, y1, x2, y2 = map(int, bbox)
            
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            plate_text, plate_conf = None, None
            if anpr.enabled:
                vehicle_crop = frame[y1:y2, x1:x2]
                if vehicle_crop.size > 0:
                    plate_text, plate_conf = anpr.process_vehicle(vehicle_crop, tid)

            speed = None
            if tid in history:
                prev_cx, prev_cy = history[tid]
                pixel_distance = math.hypot(cx - prev_cx, cy - prev_cy)
                speed = pixel_distance * cfg.get('speed_estimation', {}).get('px_to_m', 0) * fps
            history[tid] = (cx, cy)
            
            if red_line_y - offset < cy < red_line_y + offset:
                counted_down[tid] = True
            if tid in counted_down and blue_line_y - offset < cy < blue_line_y + offset:
                if counted_down[tid]:
                    total_down_count += 1
                    counted_down[tid] = False

            if blue_line_y - offset < cy < blue_line_y + offset:
                counted_up[tid] = True
            if tid in counted_up and red_line_y - offset < cy < red_line_y + offset:
                if counted_up[tid]:
                    total_up_count += 1
                    counted_up[tid] = False

            label = f"ID:{tid} Type:{cls}"
            if speed is not None:
                label += f" | Speed:{speed:.1f} m/s"
            if plate_text:
                label += f" | Plate:{plate_text} ({plate_conf:.2f})"
            ann.box_label(bbox, label)
            ann.circle((cx, cy), 4, (0, 0, 255), -1)

            rows.append({
                'frame': frame_idx,
                'track_id': tid,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'type': cls,
                'speed': speed,
                'lane': None,
                'plate_text': plate_text,
                'plate_confidence': plate_conf
            })
            
        ann.text((20, 30), f"Down: {total_down_count}", (0, 0, 255), 1)
        ann.text((20, 60), f"Up: {total_up_count}", (255, 0, 0), 1)

        out_frame = ann.result()
        if out_vid is not None:
            out_vid.write(out_frame)

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    if out_vid is not None:
        out_vid.release()
    
    df = pd.DataFrame(rows)
    if cfg.get('save_csv', True):
        save_csv(df, os.path.join(cfg['output_dir'], 'frames.csv'))
    
    if not df.empty:
        summary = compute_summary(df)
        if cfg.get('save_json', True):
            save_json(summary, os.path.join(cfg['output_dir'], 'summary.json'))
    else:
        print("No vehicles detected in the video. Skipping JSON summary.")
        if cfg.get('save_json', True):
            save_json({'counts_by_type': {}, 'total_tracks': 0}, os.path.join(cfg['output_dir'], 'summary.json'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run_pipeline(args.config)