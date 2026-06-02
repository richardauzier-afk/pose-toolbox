import cv2
import numpy as np
from typing import List, Dict
from .base import BaseExtractor

MOVENET_KEYPOINT_NAMES = [
    'nose','left_eye','right_eye','left_ear','right_ear','left_shoulder','right_shoulder','left_elbow',
    'right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle'
]

class MoveNetExtractor(BaseExtractor):
    def load_model(self):
        import tensorflow as tf
        import tensorflow_hub as hub
        model_name = self.config.get('model_name', 'movenet_thunder')
        url = 'https://tfhub.dev/google/movenet/singlepose/thunder/4' if model_name == 'movenet_thunder' else 'https://tfhub.dev/google/movenet/singlepose/lightning/4'
        self._tf = tf
        self._model = hub.load(url)
        self._infer = self._model.signatures['serving_default']
        self._input_size = 256 if model_name == 'movenet_thunder' else 192
        self._loaded = True

    def extract(self, frame: np.ndarray) -> List[Dict]:
        self.validate_frame(frame)
        if not self._loaded:
            self.load_model()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, (self._input_size, self._input_size))
        tensor = self._tf.expand_dims(img, axis=0)
        tensor = self._tf.cast(tensor, dtype=self._tf.int32)
        outputs = self._infer(tensor)
        keypoints = outputs['output_0'].numpy()[0, 0]
        h, w = frame.shape[:2]
        rows = []
        for idx, (y, x, score) in enumerate(keypoints):
            rows.append({
                'keypoint_id': idx,
                'keypoint_name': self.keypoint_names[idx] if idx < len(self.keypoint_names) else f'kp_{idx}',
                'x': float(x * w),
                'y': float(y * h),
                'z': 0.0,
                'visibility': float(score),
            })
        return rows

    @property
    def keypoint_names(self):
        return MOVENET_KEYPOINT_NAMES
