from abc import ABC, abstractmethod
from typing import List, Dict
import numpy as np

class BaseExtractor(ABC):
    def __init__(self, config: dict, device: str = 'cpu'):
        self.config = config
        self.device = device
        self.model = None
        self._loaded = False

    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    def extract(self, frame: np.ndarray) -> List[Dict]:
        pass

    @property
    @abstractmethod
    def keypoint_names(self) -> List[str]:
        pass

    def warmup(self, dummy_size=(480, 640)):
        if not self._loaded:
            self.load_model()
        dummy = np.zeros((*dummy_size, 3), dtype=np.uint8)
        self.extract(dummy)

    def validate_frame(self, frame: np.ndarray):
        if not isinstance(frame, np.ndarray):
            raise TypeError('Frame deve ser np.ndarray')
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f'Frame invalido: {frame.shape}')
