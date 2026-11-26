"""Offline evaluation of a recorded two-seed rollout."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

WIDTH, HEIGHT = 448, 256
SCALE = [4, 4, 4, 2, 2, 2, 1, 1, 1]


def read_capture(path, stop_at_gap=False):
    metadata = json.loads((path / "metadata.json").read_text())
    with (path / "timestamps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 3 or [r["role"] for r in rows[:2]] != ["seed", "seed"]:
        raise ValueError("Expected two leading seeds and at least one target")
    if any(r["role"] != "actual" for r in rows[2:]):
        raise ValueError("Unexpected roles after seeds")
    stop_reason = None
    original_count = len(rows)
    if metadata.get("successful_frames") != sum(r["recorded"].lower() == "true" for r in rows):
        raise ValueError("successful_frames disagrees with CSV")
    for i, row in enumerate(rows):
        row["frame_id"] = int(row["frame_id"])
        row["timestamp_ms"] = int(row["timestamp_ms"])
        if not 0 <= row["frame_id"] <= 0xffffffff:
            raise ValueError(f"Invalid frame ID at row {i + 2}")
        if row["recorded"].lower() not in ("true", "false"):
            raise ValueError(f"Invalid recorded flag at row {i + 2}")
        file = (path / row["filename"]).resolve()
        if not file.is_relative_to(path.resolve()):
            raise ValueError("Frame path leaves capture")
        row["path"] = file
        if row["recorded"].lower() != "true" or not file.is_file():
            stop_reason = f"Missing or unrecorded row {i + 2}: {file}"
        elif i and (row["frame_id"] != (rows[i-1]["frame_id"] + 1) % 2**32 or row["timestamp_ms"] <= rows[i-1]["timestamp_ms"]):
            stop_reason = f"ID gap or non-increasing timestamp at row {i + 2}"
        if stop_reason:
            if not stop_at_gap or i < 3:
                raise ValueError(stop_reason)
            rows = rows[:i]
            break
    return metadata, rows, dict(total_rows=original_count, prefix_rows=len(rows), excluded_rows=original_count-len(rows), stop_reason=stop_reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--dmvfn-root", type=Path, default=Path(os.environ.get("DMVFN_ROOT", "../CVPR2023-DMVFN")))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-horizon-ms", type=float, default=2000)
    p.add_argument("--detection-delay-ms", type=float, default=0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--stop-at-first-gap", action="store_true")
    args = p.parse_args()
    if args.max_horizon_ms <= 0 or args.detection_delay_ms < 0:
        p.error("Horizon must be positive and delay nonnegative")
    if args.output.exists():
        p.error("Output already exists; choose a new directory")
    metadata, rows, selection = read_capture(args.capture, args.stop_at_first_gap)
    import cv2
    import numpy as np
    import torch
    from skimage.metrics import structural_similarity
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required; CPU operation is not supported")
    sys.path.insert(0, str(args.dmvfn_root.resolve()))
    from model.arch import DMVFN
    def image(row):
        result = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
        if result is None or result.shape != (metadata["frame_height"], metadata["frame_width"], 3):
            raise ValueError(f"Unreadable or inconsistent image: {row['path']}")
        return cv2.resize(result, (WIDTH, HEIGHT))
    def psnr(actual, candidate):
        return float("inf") if np.array_equal(actual, candidate) else cv2.PSNR(actual, candidate)
    seeds = [image(r) for r in rows[:2]]
    targets = [r for r in rows[2:] if r["timestamp_ms"] - rows[1]["timestamp_ms"] <= args.max_horizon_ms]
    if not targets:
        raise ValueError("No targets within requested horizon")
    checkpoint = args.dmvfn_root / "pretrained_models/dmvfn_vimeo.pkl"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    start = time.perf_counter_ns()
    model = DMVFN().cuda()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()}, strict=True)
    model.eval()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter_ns() - start) / 1e6
    def predict(a, b):
        pair = torch.cat([a, b], dim=1)
        for attempt in range(8):
            outputs = model(pair, scale=SCALE, training=False)
            if outputs:
                return outputs[-1], attempt
        raise RuntimeError("Eight empty stochastic routes")
    start = time.perf_counter_ns()
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, HEIGHT, WIDTH, device="cuda")
        for _ in range(3):
            predict(dummy, dummy)
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter_ns() - start) / 1e6
    start = time.perf_counter_ns()
    a, b = [torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device="cuda", dtype=torch.float32) / 255 for x in seeds]
    torch.cuda.synchronize()
    preprocess_ms = (time.perf_counter_ns() - start) / 1e6
    predictions, timings = [], []
    rollout_start = time.perf_counter_ns()
    with torch.inference_mode():
        for index, row in enumerate(targets):
            start = time.perf_counter_ns()
            pred, retries = predict(a, b)
            torch.cuda.synchronize()
            inference_end = time.perf_counter_ns()
            out = pred[0].clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
            end = time.perf_counter_ns()
            predictions.append(out)
            timings.append(dict(step=index+1, frame_id=row["frame_id"], inference_ms=(inference_end-start)/1e6,
                                postprocess_ms=(end-inference_end)/1e6, availability_ms=(end-rollout_start)/1e6,
                                cumulative_inference_ms=sum(t["inference_ms"] for t in timings)+(inference_end-start)/1e6, retries=retries))
            a, b = b, pred
    args.output.mkdir(parents=True, exist_ok=True)
    evaluation = []
    video = cv2.VideoWriter(str(args.output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(metadata["nominal_source_fps"]), (WIDTH*3, HEIGHT))
    if not video.isOpened():
        raise RuntimeError("Could not open comparison video")
    for i, (row, pred, timing) in enumerate(zip(targets, predictions, timings)):
        actual = image(row)
        hold = seeds[1]
        result = dict(step=i+1, frame_id=row["frame_id"], timestamp_ms=row["timestamp_ms"], horizon_ms=row["timestamp_ms"]-rows[1]["timestamp_ms"],
                      dmvfn_psnr=psnr(actual, pred), hold_psnr=psnr(actual, hold),
                      dmvfn_ssim=structural_similarity(actual, pred, channel_axis=2, data_range=255),
                      hold_ssim=structural_similarity(actual, hold, channel_axis=2, data_range=255))
        evaluation.append(result)
        panels = []
        for label, frame in (("Ground truth", actual), ("Frame hold", hold), ("DMVFN", pred)):
            panel = frame.copy()
            cv2.rectangle(panel, (0, 0), (165, 27), (0, 0, 0), -1)
            cv2.putText(panel, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            panels.append(panel)
        comparison = np.hstack(panels)
        video.write(comparison)
        if i in {0, len(targets)//2, len(targets)-1}:
            cv2.imwrite(str(args.output / f"comparison_{i+1:03d}.png"), comparison)
    video.release()
    for name, data in (("evaluation.csv", evaluation), ("inference.csv", timings)):
        with (args.output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    for metric in ("psnr", "ssim"):
        for method in ("dmvfn", "hold"):
            plt.plot([r["horizon_ms"] for r in evaluation], [r[f"{method}_{metric}"] for r in evaluation], label=method)
        plt.xlabel("Observed timestamp horizon (ms)")
        plt.ylabel(metric.upper())
        plt.legend(); plt.tight_layout(); plt.savefig(args.output / f"{metric}.png"); plt.close()
    plt.plot([t["step"] for t in timings], [t["inference_ms"] for t in timings], label="Per-frame inference")
    plt.plot([t["step"] for t in timings], [t["availability_ms"] for t in timings], label="CPU availability")
    plt.xlabel("Prediction step"); plt.ylabel("Milliseconds"); plt.legend(); plt.tight_layout(); plt.savefig(args.output / "latency.png"); plt.close()
    values = [t["inference_ms"] for t in timings]
    deadlines = {}
    for fps in (15, 30):
        for delay in (0, args.detection_delay_ms):
            deadlines[f"{fps}fps_delay_{delay:g}ms"] = sum(preprocess_ms + delay + t["availability_ms"] <= t["step"] * 1000 / fps for t in timings)
    deadlines["recorded_timestamps"] = sum(preprocess_ms + t["availability_ms"] <= r["horizon_ms"] for t, r in zip(timings, evaluation))
    summary = dict(capture=str(args.capture.resolve()), metadata=metadata, selection=selection, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   seed=args.seed, torch_version=torch.__version__, cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(), input_size=[WIDTH, HEIGHT],
                   predictions=len(timings), load_ms=load_ms, warmup_ms=warmup_ms, seed_preprocess_ms=preprocess_ms,
                   first_inference_ms=values[0], first_cpu_available_ms=timings[0]["availability_ms"], mean_inference_ms=statistics.mean(values),
                   median_inference_ms=statistics.median(values), p95_inference_ms=float(np.percentile(values,95)), max_inference_ms=max(values),
                   cumulative_inference_ms=timings[-1]["cumulative_inference_ms"], retries=sum(t["retries"] for t in timings), deadline_counts=deadlines,
                   deadline_assumption="All deadlines start at last seed; preprocessing and detection delay included; CPU availability is measured after preprocessing.",
                   video_fps=metadata["nominal_source_fps"], video_note="Constant-rate visualization; use CSV timestamps for horizons.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
