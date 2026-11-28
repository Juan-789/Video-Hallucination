# Video Hallucination

An experiment comparing future-frame prediction with frame hold for video-loss concealment. It uses the pretrained [DMVFN](https://github.com/megvii-research/CVPR2023-DMVFN) model and recordings from Melquiades. It measures PSNR, SSIM, inference time, and estimated frame deadlines.

## Setup

Requirements: Python, an NVIDIA GPU with CUDA-enabled PyTorch, the external DMVFN repository and checkpoint, and Melquiades recordings. CPU inference is not supported.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$env:DMVFN_ROOT = "C:\Users\juana\Desktop\CVPR2023-DMVFN"
```

If CUDA is unavailable, install a CUDA-enabled PyTorch build appropriate for your system. Put the DMVFN checkpoint at `CVPR2023-DMVFN/pretrained_models/dmvfn_vimeo.pkl`.

## Run

From the project directory, evaluate recorded frames against frame hold:

```powershell
.\.venv\Scripts\python.exe experiments\evaluate_capture.py ..\Melquiades\captures\run_003 --output results\run_003_repeat --stop-at-first-gap --max-horizon-ms 2000 --detection-delay-ms 66.7
```

Analyze interruptions in a recording:

```powershell
.\.venv\Scripts\python.exe experiments\reconstruct_capture.py ..\Melquiades\captures\run_005 --output results\run_005_repeat --timestamp-threshold-ms 250 --video-fps 15
```

Generate a prediction demo using an assumed 15 FPS time grid:

```powershell
.\.venv\Scripts\python.exe experiments\reconstruct_capture.py ..\Melquiades\captures\run_005 --output results\run_005_demo_repeat --timestamp-threshold-ms 250 --demo-time-grid --max-missing 500 --video-fps 15
```

Choose a new output directory for each command. The controlled evaluator requires two valid consecutive seeds and stops at the first gap when `--stop-at-first-gap` is used. Interruption candidates do not establish the cause of a gap. The demo uses simulated prediction times, not verified missing-frame positions.

## Results

| Folder | Contents |
|---|---|
| `results/run_001_complete/` | Exploratory DMVFN versus hold evaluation; recording conditions unknown. |
| `results/run_002_controlled_final/` | Static cat comparison; hold performed better. |
| `results/run_003_controlled_prefix/` | Lofi Girl comparison using frames before the first ID gap. |
| `results/run_004_interruption_analysis/` | Recording with reported 1% loss; no recorded recovery. |
| `results/run_005_interruption_analysis/` | Recording with reported 5% loss; hold-only analysis. |
| `results/run_005_timed_prediction_demo/` | DMVFN demo on an assumed time grid. |
| `results/run_006_interruption_analysis/` | Recording with reported 0.1% loss; hold-only analysis. |
| `results/run_007_interruption_analysis/` | Recording with reported 0.5% loss; recording-queue drops limit interpretation. |

`evaluation.csv` contains quality scores, `inference.csv` contains timing, and `summary.json` contains run settings and summary results. Comparison videos and plots show selected results. Inference and deadline figures are model-side measurements, not live streaming latency.
