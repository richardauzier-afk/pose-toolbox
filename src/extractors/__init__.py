from .base import BaseExtractor
from .mediapipe import MediaPipeExtractor
from .yolov8_pose import YOLOv8PoseExtractor
from .movenet import MoveNetExtractor

_REGISTRY = {
    'mediapipe': MediaPipeExtractor,
    'yolov8_pose': YOLOv8PoseExtractor,
    'movenet': MoveNetExtractor,
}

def get_extractor(name: str, config: dict, device: str = 'cpu') -> BaseExtractor:
    name = name.lower().strip()
    if name not in _REGISTRY:
        raise ValueError(f"Modelo invalido: {name}")
    return _REGISTRY[name](config=config, device=device)

def list_models() -> list:
    return list(_REGISTRY.keys())
