import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict
from .base import BaseExtractor

MEDIAPIPE_KEYPOINT_NAMES = [
    'nose','left_eye_inner','left_eye','left_eye_outer','right_eye_inner','right_eye','right_eye_outer',
    'left_ear','right_ear','mouth_left','mouth_right','left_shoulder','right_shoulder','left_elbow',
    'right_elbow','left_wrist','right_wrist','left_pinky','right_pinky','left_index','right_index',
    'left_thumb','right_thumb','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle',
    'left_heel','right_heel','left_foot_index','right_foot_index'
]

class MediaPipeExtractor(BaseExtractor):
    def load_model(self):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        model_path = self.config.get('model_path', 'models/mediapipe/pose_landmarker.task')
        if not Path(model_path).exists():
            raise FileNotFoundError(f'Modelo MediaPipe nao encontrado: {model_path}')
        self._mp = mp
        self._fps_hint = self.config.get('fps_hint', 30)
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=self.config.get('num_poses', 1),
            min_pose_detection_confidence=self.config.get('min_detection_confidence', 0.5),
            min_pose_presence_confidence=self.config.get('min_pose_presence_confidence', 0.5),
            min_tracking_confidence=self.config.get('min_tracking_confidence', 0.5),
            output_segmentation_masks=self.config.get('output_segmentation_masks', False),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._frame_idx = 0
        self._loaded = True

    def extract(self, frame: np.ndarray) -> List[Dict]:
        self.validate_frame(frame)
        if not self._loaded:
            self.load_model()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(self._frame_idx * (1000 / max(1, self._fps_hint)))
        self._frame_idx += 1
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        rows = []
        for person_id, person_landmarks in enumerate(result.pose_landmarks):
            world_landmarks = result.pose_world_landmarks[person_id] if person_id < len(result.pose_world_landmarks) else None
            for idx, lm in enumerate(person_landmarks):
                world_z = float(world_landmarks[idx].z) if world_landmarks and idx < len(world_landmarks) else 0.0
                rows.append({
                    'person_id': person_id,
                    'keypoint_id': idx,
                    'keypoint_name': self.keypoint_names[idx] if idx < len(self.keypoint_names) else f'kp_{idx}',
                    'x': float(lm.x),
                    'y': float(lm.y),
                    'z': world_z,
                    'visibility': float(getattr(lm, 'visibility', 1.0)),
                })
        return rows

    @property
    def keypoint_names(self):
        return MEDIAPIPE_KEYPOINT_NAMES
