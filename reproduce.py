"""Re-evaluate frozen experiment configurations or repeat stable QAT."""
import argparse
import json
from pathlib import Path
from dataclasses import fields

import torch
from src.config import CONFIG, RESULTS_DIR, CHECKPOINT_DIR
from src.dataset import build_dataloaders
from src.model import build_model
from src.evaluate import evaluate_model
from src.utils import set_seed, get_device
from src.compression.config import CompressionConfig
from src.compression.restore_model import restore_experimental_model
from src.compression.profiling import profile_inference_memory
from src.compression.memory import measure_model_storage
from src.compression.optimized_memory import measure_optimized_storage


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=CHECKPOINT_DIR/'baseline/best.pt')
    parser.add_argument('--master', type=Path, default=CHECKPOINT_DIR/'qat_stable/best_master_weights.pt')
    parser.add_argument('--experiment', default='all', help='all, baseline, or exact experiment name')
    parser.add_argument('--profile', action='store_true', help='Measure CUDA allocation using 32 validation images')
    args = parser.parse_args()
    set_seed(CONFIG.seed)
    device = get_device()
    baseline = build_model()
    baseline.load_state_dict(torch.load(args.baseline, map_location='cpu', weights_only=True)['model_state'])
    baseline.eval()
    _, validation, test = build_dataloaders()
    ranges = read_json(RESULTS_DIR/'activation_calibration.json')['ranges']
    bounds = read_json(RESULTS_DIR/'adaptive_activation_bounds.json')
    sample = next(iter(validation))[0][:32]
    if args.experiment == 'baseline':
        print(evaluate_model(baseline.to(device), test, device))
        if args.profile:
            print(profile_inference_memory(baseline, sample, device))
        return
    paths = sorted((RESULTS_DIR/'compression_experiments').glob('exp-*.json'))
    if args.experiment != 'all':
        paths = [p for p in paths if p.stem == args.experiment]
    if not paths:
        parser.error('Unknown experiment')
    for path in paths:
        result = read_json(path)
        model, _ = restore_experimental_model(result, baseline, ranges, bounds, args.master)
        storage = (measure_optimized_storage(model) if result['compression_method'] == 'adaptive_affine_chunked_bitpacking' else measure_model_storage(model))
        assert storage['model_bytes'] == result['model_bytes']
        metrics = evaluate_model(model.to(device), test, device)
        print(path.stem, metrics, 'model_bytes:', storage['model_bytes'], flush=True)
        if args.profile:
            print(profile_inference_memory(model, sample, device), flush=True)
        model.cpu()
        del model


if __name__ == '__main__':
    main()
