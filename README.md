# Motion Capture: 3D Human Pose Reconstruction from Video

This project compares two pretrained 2D-to-3D human pose-lifting models:

- **VideoPose3D**, a dilated temporal CNN;
- **PoseFormerV2**, a spatio-temporal Transformer with frequency-domain encoding.

The repository contains the evaluation code, a cleared-output notebook, tests, and compact benchmark results. Human3.6M data, model checkpoints, source videos, and generated video outputs are not included.

## Evaluation protocol

The quantitative benchmark uses Human3.6M pose files for test subjects S9 and S11: 8,234 sampled frames across 15 actions and 20 sequences. Forward kinematics reconstructs 3D joints from the recorded joint rotations. A virtual camera projects those 3D poses into 2D keypoints, and both models receive the same projected input.

This is a controlled **2D-to-3D lifting** comparison, not an end-to-end evaluation from RGB video. The 2D inputs are oracle projections, not detections from the original images. Results should not be compared directly with published Human3.6M benchmarks.

| Model | MPJPE (mm) | PA-MPJPE (mm) | Forward pass (ms/window) | End-to-end (FPS) |
|---|---:|---:|---:|---:|
| VideoPose3D | 101.8 | 67.3 | **8.6** | 139.5 |
| PoseFormerV2 | **98.4** | **60.3** | 15.9 | **182.4** |

These are different speed measures: VideoPose3D has lower latency for one forward pass; PoseFormerV2 has higher measured end-to-end throughput.

The noise experiment adds Gaussian noise to the 2D keypoints and drops 10% of joints. At 40 px noise, MPJPE is 309.8 mm for VideoPose3D and 179.7 mm for PoseFormerV2. The clean baseline is reported separately from noise-plus-dropout results.

## Repository contents

```text
configs/                  benchmark and camera settings
notebooks/                interactive project notebook (outputs cleared)
results/                  CSV summaries, JSON metadata, and plots
scripts/                  data preparation, benchmark, and plotting commands
src/                      data, geometry, model wrappers, metrics, and demos
tests/                    unit tests
third_party/              required upstream model modules with license notices
```

## Setup and reproduction

Use Python 3.11. Install a PyTorch build compatible with your CUDA setup if GPU inference is required, then install the remaining dependencies:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Human3.6M input

The dataset is not included in this repository. Download it with KaggleHub:

```bash
python -m pip install kagglehub
```

```python
import kagglehub

path = kagglehub.dataset_download("ducop4/human36m")
print("Path to dataset files:", path)
```

Set `data.raw_dir` in `configs/default.json` to the printed download path (use forward slashes on Windows), then run:

```bash
python scripts/prepare_data.py
```

The script scans the downloaded subject folders for Human3.6M `.txt` pose files and creates the local `data/processed/eval_dataset.npz`. The `data/` directory is ignored by Git.

### Model checkpoints

The pretrained weights are not included. Obtain them from the upstream [VideoPose3D](https://github.com/facebookresearch/VideoPose3D) and [PoseFormerV2](https://github.com/QitaoZhao/PoseFormerV2) projects and place them at the paths configured in `configs/default.json`:

```text
checkpoints/pretrained_h36m_detectron_coco.bin
checkpoints/poseformerv2_27_243_45.2.bin
```

### Run the benchmark and plots

```bash
python scripts/run_benchmark.py
python scripts/make_plots.py
python -m unittest discover -s tests -v
```

Benchmark outputs are written to `results/`. The tracked CSV files and plots are the reported run; generated arrays and video files are ignored.

### Optional video demonstrations

Source videos and rendered MP4s are not included. To reproduce the visual demos, use videos you have permission to process and place them in `data/videos/`. The demo uses YOLOv8n-pose for 2D detection; 3D ground truth is unavailable for ordinary videos, so these clips demonstrate visual plausibility rather than quantitative accuracy.

Some upstream model code is kept under `third_party/`; its original attribution and terms remain alongside it.
