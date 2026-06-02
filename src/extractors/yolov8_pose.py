import numpy as np
from typing import List, Dict
from .base import BaseExtractor

COCO_KEYPOINT_NAMES = [
    'nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder','left_elbow',
    'right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle'
]

class YOLOv8PoseExtractor(BaseExtractor):
    def load_model(self):
        from ultralytics import YOLO
        model_path = self.config.get('model_path', 'models/yolo/yolov8n-pose.pt')
        self._conf = float(self.config.get('conf', 0.25))
        self._model = YOLO(model_path)
        self._loaded = True

    def extract(self, frame: np.ndarray) -> List[Dict]:
        self.validate_frame(frame)
        if not self._loaded:
            self.load_model()
        results = self._model.predict(frame, conf=self._conf, verbose=False)
        out = []
        if results and results[0].keypoints is not None and results[0].keypoints.xy is not None:
            xy = results[0].keypoints.xy.cpu().numpy()
            conf = results[0].keypoints.conf.cpu().numpy() if results[0].keypoints.conf is not None else None
            for pid, person in enumerate(xy):
                for idx, kp in enumerate(person):
                    vis = float(conf[pid][idx]) if conf is not None else 1.0
                    out.append({
                        'person_id': pid,
                        'keypoint_id': idx,
                        'keypoint_name': self.keypoint_names[idx] if idx < len(self.keypoint_names) else f'kp_{idx}',
                        'x': float(kp[0]),
                        'y': float(kp[1]),
                        'z': 0.0,
                        'visibility': vis,
                    })
        return out

    @property
    def keypoint_names(self):
        return COCO_KEYPOINT_NAMES
