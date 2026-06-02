import cv2
from pathlib import Path
from typing import Generator, Tuple, Dict
import numpy as np

def get_video_info(video_path: str) -> Dict:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f'Video nao encontrado: {video_path}')
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f'Nao foi possivel abrir: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
        'path': str(path.resolve()),
        'filename': path.name,
        'fps': fps,
        'total_frames': total_frames,
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration_s': total_frames / fps if fps > 0 else 0,
    }
    cap.release()
    return info

def frame_generator(video_path: str, start_frame: int = 0, end_frame: int = None, step: int = 1) -> Generator[Tuple[int, np.ndarray], None, None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f'Erro ao abrir video: {video_path}')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame is None:
        end_frame = total
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame
    try:
        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame_idx, frame
            frame_idx += step
            if step > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    finally:
        cap.release()
