import argparse
import sys
import time
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extractors import get_extractor, list_models
from src.utils.video_io import get_video_info, frame_generator
from src.utils.keypoint_formatter import KeypointWriter, save_as_numpy, keypoints_to_rows

def parse_args():
    p = argparse.ArgumentParser(prog='pose-toolbox')
    p.add_argument('--video', '-v')
    p.add_argument('--model', '-m', choices=list_models())
    p.add_argument('--output', '-o', default='data/output/')
    p.add_argument('--format', '-f', choices=['csv', 'numpy', 'both'], default='csv')
    p.add_argument('--device', '-d', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--config', '-c', default='config/models_config.yaml')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--end-frame', type=int, default=None)
    p.add_argument('--step', type=int, default=1)
    p.add_argument('--confidence', type=float, default=0.3)
    p.add_argument('--warmup', action='store_true')
    p.add_argument('--list-models', action='store_true')
    args = p.parse_args()
    if args.list_models:
        return args
    if not args.video or not args.model:
        p.error('the following arguments are required: --video/-v, --model/-m')
    return args

def load_model_config(config_path, model_name):
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        return {}
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg.get('models', {}).get(model_name, {}).get('params', {})

def filter_confidence(kps, threshold):
    if not kps:
        return kps
    if isinstance(kps[0], list):
        return [[k for k in p if k.get('visibility', 1.0) >= threshold] for p in kps]
    return [k for k in kps if k.get('visibility', 1.0) >= threshold]

def run_extraction(args):
    info = get_video_info(args.video)
    cfg = load_model_config(args.config, args.model)
    extractor = get_extractor(args.model, config=cfg, device=args.device)
    extractor.load_model()
    if args.warmup:
        extractor.warmup()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.video).stem}_{args.model}"
    csv_path = out_dir / f"{stem}.csv"
    npy_path = out_dir / f"{stem}.npy"
    end = args.end_frame or info['total_frames']
    total = len(range(args.start_frame, end, args.step))
    rows = []
    t0 = time.perf_counter()
    with KeypointWriter(str(csv_path), args.model) as writer:
        for fidx, frame in tqdm(frame_generator(args.video, args.start_frame, args.end_frame, args.step), total=total, unit='frame'):
            kps = filter_confidence(extractor.extract(frame), args.confidence)
            writer.write_frame(fidx, kps)
            if args.format in ('numpy', 'both'):
                rows.extend(keypoints_to_rows(fidx, args.model, kps))
    elapsed = time.perf_counter() - t0
    if args.format in ('numpy', 'both'):
        save_as_numpy(rows, str(npy_path))
    print(f'Concluido em {elapsed:.1f}s')

def main():
    args = parse_args()
    if args.list_models:
        for n in list_models():
            print(n)
        sys.exit(0)
    run_extraction(args)

if __name__ == '__main__':
    main()
