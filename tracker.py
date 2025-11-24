from deep_sort_realtime.deepsort_tracker import DeepSort

class Tracker:
    def __init__(self, cfg):
        self.max_age = cfg.get('max_age', 30)
        self.n_init = cfg.get('n_init', 3)
        self.tracker = DeepSort(max_age=self.max_age, n_init=self.n_init)

    def update_tracks(self, detections, frame=None):
        dets_for_deepsort = []
        for d in detections:
            x1, y1, x2, y2 = d['bbox']
            score = d.get('conf', 0.5)
            # DeepSORT expects [x, y, w, h] format
            dets_for_deepsort.append(([x1, y1, x2 - x1, y2 - y1], score, d.get('class_name', '')))
        
        tracks = self.tracker.update_tracks(dets_for_deepsort, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            ltrb = t.to_ltrb() # left, top, right, bottom
            cls = t.get_det_class() if hasattr(t, 'get_det_class') else 'vehicle'
            out.append({
                'track_id': tid,
                'bbox': [ltrb[0], ltrb[1], ltrb[2], ltrb[3]],
                'class_name': cls
            })
        return out