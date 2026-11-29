# CS6886W Assignment 2 — MobileNetV2 compression

Custom low-bit weight and activation compression on CIFAR-10. The repository contains the original experimental implementation, frozen configurations, recorded metrics, selected packed checkpoints and final analysis.

## Results

| Model | Test top-1 (%) | Model size (MB) | Model ratio | Weight ratio | Activation representation ratio | Peak CUDA allocation (MB) |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 92.84 | 9.0836 | 1.00 | 1.00 | 1.00 | 69.3268 |
| EXP-01 | 92.58 | 2.5454 | 3.5686 | 3.8798 | 4.0000 | 105.2959 |
| EXP-03 | 90.28 | 1.4441 | 6.2901 | 7.5331 | 4.0000 | 104.1976 |
| EXP-11 | 91.71 | 1.4542 | 6.2465 | 7.4687 | 4.0000 | 105.1244 |
| EXP-18 | 91.25 | 1.4544 | 6.2456 | 7.4687 | 4.3345 | 61.7723 |

EXP-18 is the memory-efficient final candidate: 83.99% model storage reduction and 10.90% lower measured peak GPU allocation, with a 1.59 percentage-point test accuracy loss. Selection was based on validation metrics. All 18 frozen configurations were tested independently.

## Environment

Recorded Kaggle environment: Linux, CPython 3.13.16, CUDA 13.0, Tesla T4 (two available, one used). Exact package versions are in `requirements.txt`; runtime metadata is in `environment.json`. Seed: 42. Use a compatible CUDA driver and PyTorch wheel index, or the original Kaggle environment. In Kaggle the dependencies were already installed.

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

## Reproduce

Run commands from the repository root. CIFAR-10 downloads automatically. For W&B online logging, authenticate with `wandb login` or set `WANDB_API_KEY` securely in the environment; never commit credentials.

### Baseline checkpoint and evaluation

The trained FP32 baseline is included at `checkpoints/baseline/best.pt`. Use the supplied checkpoint to reproduce the recorded compression experiments without repeating baseline training. No W&B artifact access is needed for local evaluation.

```bash
python reproduce.py --experiment baseline
python reproduce.py --experiment exp-18-qat-optimized --profile
python reproduce.py --experiment all --profile
python phase9_analysis.py --project-dir .
```

The reproduction driver evaluates the frozen configurations with the saved calibration statistics and original baseline checkpoint. EXP-18 uses the included fine-tuned master weights. `--profile` requires CUDA; omit it for CPU evaluation. The driver prints fresh results without overwriting the recorded experiment tables. The analysis command regenerates tables and figures from the original recorded results without GPU computation.

### Optional baseline retraining

Only run the following command if a fresh baseline is required. It may replace the supplied baseline checkpoint, so back up `checkpoints/baseline/best.pt` first. Retraining may produce slightly different metrics.

```bash
python -m src.train --epochs 150 --run-name baseline --wandb-mode disabled
```

### Experimental procedure

- CIFAR-10: 45,000 training, 5,000 validation and 10,000 test images. Seeded split, random crop with padding 4, horizontal flip, channel normalization; evaluation uses deterministic normalization.
- MobileNetV2 adapted to 32×32 inputs, width multiplier 1, dropout 0.2; SGD momentum 0.9, weight decay 0.0005, label smoothing 0.1, batch size 128, five warmup epochs and cosine LR decay from 0.1 to 0.00001.
- Calibrate convolution and linear inputs on 4,096 training images (32 batches). Original symmetric calibration and adaptive percentile bounds are saved under `results/`.
- EXP-01–08: uniform 2/4/8-bit experiments. EXP-09–11: sensitivity-guided mixed weights. EXP-12–17: percentile-calibrated affine activations and chunked reconstruction. Exact overrides are in each experiment JSON.
- Sensitivity screening uses a seeded 1,024-image validation subset, restoring individual weight layers to 8 bits or reducing individual activation layers to 4 bits. Combined configurations are evaluated on all 5,000 validation images.
- EXP-18: EXP-17 precision configuration with five stable QAT epochs, SGD LR 0.0001, momentum 0.9, weight decay 0.0001, gradient clipping 1.0, frozen BatchNorm parameters/statistics and clipping-aware STE. Initial unrestricted QAT failed with NaN loss; the failed history is preserved. Best validation checkpoint was epoch 5. Training modules are in `src/compression/qat.py` and `qat_training.py`. The full notebook orchestration was executed in Kaggle; this repository includes the modules and a frozen-model evaluation driver, rather than a one-command recreation of every sensitivity and QAT training run.

## Memory accounting

Weight ratio = original targeted weight bytes / (packed weight bytes + weight scales). Activation representation ratio = accumulated original input activation payload / (accumulated packed payload + stored scales and zero points). Model size includes registered parameters and buffers and estimated compact metadata; it excludes full Python object overhead. MB uses 1,000,000 bytes. Custom bit packing stores physical uint8 bytes; standard convolution reconstructs floating-point operands. The activation representation ratio is not an end-to-end memory reduction. CUDA profiling reports incremental allocated tensor memory, with a fixed validation batch of 32; allocator-reserved memory and all process overhead are not measured.

## Repository layout

- `src/`: baseline model, dataset, training, evaluation and custom compression modules.
- `reproduce.py`: frozen-configuration evaluation and optional CUDA profiling.
- `phase9_analysis.py`: final numerical analysis and figures.
- `results/compression_experiments/`: exact configurations and validation metrics.
- `results/compression_test_results/`: independent test metrics.
- `results/tables/`, `results/figures/`, `results/phase9/`: results and report graphics.
- `checkpoints/baseline/best.pt`: original trained FP32 baseline checkpoint.
- `checkpoints/compressed/`: four selected physically packed model state dictionaries.
- `checkpoints/qat_stable/`: fine-tuned master and best QAT checkpoints.

## Experiment tracking

[W&B project](https://wandb.ai/cs25m534-iitm/CS6886W-Assignment2). The exported Parallel Coordinates chart is included below; the seven axes are effective weight bits, effective activation bits, weight ratio, activation ratio, model ratio, GPU peak inference MB and test accuracy.

![W&B Parallel Coordinates chart](results/figures/wandb_parallel_coordinates.png)

The saved figures and tables reflect the actual Kaggle runs. The additional reproduction driver was prepared after the experiments and has not been GPU-tested independently.
