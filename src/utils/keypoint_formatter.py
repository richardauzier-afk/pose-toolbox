import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict

CSV_COLUMNS = ['frame', 'model', 'person_id', 'keypoint_id', 'keypoint_name', 'x', 'y', 'z', 'visibility']

def keypoints_to_rows(frame_idx: int, model_name: str, keypoints: List[Dict]) -> List[Dict]:
    persons = [keypoints] if (not keypoints or isinstance(keypoints[0], dict)) else keypoints
    rows = []
    for pid, person_kps in enumerate(persons):
        for kp in person_kps:
            rows.append({
                'frame': frame_idx,
                'model': model_name,
                'person_id': kp.get('person_id', pid),
                'keypoint_id': kp.get('keypoint_id', -1),
                'keypoint_name': kp.get('keypoint_name', 'unknown'),
                'x': kp.get('x', 0.0),
                'y': kp.get('y', 0.0),
                'z': kp.get('z', 0.0),
                'visibility': kp.get('visibility', 0.0),
            })
    return rows

class KeypointWriter:
    def __init__(self, output_path: str, model_name: str):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self._file = open(self.output_path, 'w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self._count = 0

    def write_frame(self, frame_idx: int, keypoints: List[Dict]) -> None:
        rows = keypoints_to_rows(frame_idx, self.model_name, keypoints)
        self._writer.writerows(rows)
        self._count += len(rows)

    def close(self):
        self._file.close()
        print(f'[Writer] {self._count} linhas salvas em: {self.output_path}')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

def save_as_numpy(rows: List[Dict], output_path: str) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    arr = df[['frame', 'person_id', 'keypoint_id', 'x', 'y', 'z', 'visibility']].values.astype(np.float32)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out), arr)
    print(f'[NumPy] Array {arr.shape} salvo em: {out}')

def load_csv(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)
