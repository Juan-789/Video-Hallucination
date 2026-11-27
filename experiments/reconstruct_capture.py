"""Analyze observed capture interruptions and reconstruct assumed ID gaps offline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from evaluate_capture import HEIGHT, SCALE, WIDTH


def load_capture(path):
    metadata = json.loads((path / "metadata.json").read_text())
    with (path / "timestamps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError("At least two CSV rows are required")
    issues = []
    for index, row in enumerate(rows):
        row["frame_id"] = int(row["frame_id"])
        row["timestamp_ms"] = int(row["timestamp_ms"])
        if not 0 <= row["frame_id"] < 2**32:
            raise ValueError(f"Invalid ID at row {index + 2}")
        if row["recorded"].lower() not in ("true", "false"):
            raise ValueError(f"Invalid recorded flag at row {index + 2}")
        if index and row["timestamp_ms"] <= rows[index-1]["timestamp_ms"]:
            raise ValueError(f"Non-increasing timestamp at row {index + 2}")
        file = (path / row["filename"]).resolve()
        if not file.is_relative_to(path.resolve()):
            raise ValueError("Frame path leaves capture")
        row["path"] = file
        row["available"] = row["recorded"].lower() == "true" and file.is_file()
        if not row["available"]:
            issues.append(f"Row {index + 2}: unrecorded or missing file {row['filename']}")
    recorded_count = sum(r["recorded"].lower() == "true" for r in rows)
    if metadata.get("successful_frames") != recorded_count:
        issues.append("successful_frames disagrees with CSV recorded flags")
    if metadata.get("dropped_frames") != len(rows) - recorded_count:
        issues.append("dropped_frames disagrees with CSV recorded flags")
    return metadata, rows, issues


def find_interruptions(rows, threshold_ms, assume_ids, max_missing):
    events = []
    for index in range(1, len(rows)):
        previous, recovery = rows[index-1], rows[index]
        delta = (recovery["frame_id"] - previous["frame_id"]) % 2**32
        elapsed = recovery["timestamp_ms"] - previous["timestamp_ms"]
        reasons = []
        if delta != 1:
            reasons.append("transport_id_discontinuity")
        if elapsed > threshold_ms:
            reasons.append("timestamp_threshold")
        if not previous["available"] or not recovery["available"]:
            reasons.append("recording_unavailable")
        if not reasons:
            continue
        missing = delta - 1 if 1 < delta <= max_missing + 1 and assume_ids else None
        seeds_valid = (index >= 2 and rows[index-2]["available"] and previous["available"] and
                       (previous["frame_id"] - rows[index-2]["frame_id"]) % 2**32 == 1)
        reconstructable = bool(missing and seeds_valid and recovery["available"])
        if reconstructable:
            reason = ""
        elif not missing:
            reason = "No justified bounded ID-position estimate"
        elif not seeds_valid:
            reason = "Two consecutive available seed rows required"
        else:
            reason = "Recovery frame unavailable"
        events.append(dict(event=len(events)+1, previous_index=index-1, recovery_index=index,
                           previous_id=previous["frame_id"], recovery_id=recovery["frame_id"],
                           start_ms=previous["timestamp_ms"], observed_end_ms=recovery["timestamp_ms"],
                           recovery_ms=recovery["timestamp_ms"] if recovery["available"] else None,
                           observed_interval_ms=elapsed, id_delta=delta, triggers=reasons,
                           cause="uncertain", estimated_positions=missing,
                           reconstructable=reconstructable, unreconstructable_reason=reason))
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--dmvfn-root", type=Path, default=Path(os.environ.get("DMVFN_ROOT", "../CVPR2023-DMVFN")))
    p.add_argument("--timestamp-threshold-ms", required=True, type=float)
    p.add_argument("--assume-id-steps", action="store_true")
    p.add_argument("--max-missing", type=int, default=60)
    p.add_argument("--detection-delay-ms", type=float, default=0)
    p.add_argument("--video-fps", type=float, default=15)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--benchmark-normal", action="store_true")
    p.add_argument("--demo-time-grid", action="store_true", help="Simulate predictions at video FPS inside observed gaps")
    args = p.parse_args()
    if args.timestamp_threshold_ms <= 0 or args.max_missing < 1 or args.detection_delay_ms < 0 or args.video_fps <= 0:
        p.error("Invalid threshold, maximum, delay, or video rate")
    if args.output.exists():
        p.error("Output already exists; choose a new directory")
    metadata, rows, issues = load_capture(args.capture)
    import cv2
    import numpy as np
    for index, row in enumerate(rows):
        if row["available"]:
            frame = cv2.imread(str(row["path"]), cv2.IMREAD_COLOR)
            if frame is None or frame.shape != (metadata["frame_height"], metadata["frame_width"], 3):
                issues.append(f"Row {index+2}: unreadable or inconsistent image {row['filename']}")
                row["available"] = False
    events = find_interruptions(rows, args.timestamp_threshold_ms, args.assume_id_steps, args.max_missing)
    if args.demo_time_grid:
        for event in events:
            index = event["recovery_index"]
            seeds_valid = (index >= 2 and rows[index-2]["available"] and rows[index-1]["available"] and
                           (rows[index-1]["frame_id"] - rows[index-2]["frame_id"]) % 2**32 == 1)
            count = max(0, int(event["observed_interval_ms"] * args.video_fps / 1000) - 1)
            eligible = (event["observed_interval_ms"] > args.timestamp_threshold_ms and
                        seeds_valid and rows[index]["available"] and 0 < count <= args.max_missing)
            event["estimated_positions"] = count if eligible else None
            event["reconstructable"] = eligible
            event["unreconstructable_reason"] = "" if eligible else "No eligible timed gap or valid seeds"
            event["position_basis"] = "simulated uniform time grid, not source frame positions"
    stop_ms = metadata.get("recording_stop_ms")
    censored = None
    if stop_ms is not None:
        stop_ms = int(stop_ms)
        if stop_ms < rows[-1]["timestamp_ms"]:
            issues.append("Recording stop precedes final CSV timestamp")
        elif stop_ms - rows[-1]["timestamp_ms"] > args.timestamp_threshold_ms:
            censored = dict(last_row_id=rows[-1]["frame_id"], last_row_ms=rows[-1]["timestamp_ms"],
                            recording_stop_ms=stop_ms, elapsed_ms=stop_ms-rows[-1]["timestamp_ms"],
                            cause="uncertain", recovery_ms=None, estimated_positions=None,
                            reconstructable=False, reason="No observed recovery or justified missing positions")
    valid_events = [e for e in events if e["reconstructable"]]
    timings, results = [], {}
    model_info = None
    def image(row):
        return cv2.resize(cv2.imread(str(row["path"]), cv2.IMREAD_COLOR), (WIDTH, HEIGHT))
    if valid_events:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA PyTorch is required for reconstruction")
        sys.path.insert(0, str(args.dmvfn_root.resolve()))
        from model.arch import DMVFN
        checkpoint = args.dmvfn_root / "pretrained_models/dmvfn_vimeo.pkl"
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        start = time.perf_counter_ns()
        model = DMVFN().cuda()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()}, strict=True)
        model.eval()
        torch.cuda.synchronize()
        load_ms = (time.perf_counter_ns()-start)/1e6
        def predict(a, b):
            pair = torch.cat([a, b], dim=1)
            for retry in range(8):
                outputs = model(pair, scale=SCALE, training=False)
                if outputs:
                    return outputs[-1], retry
            raise RuntimeError("Eight empty stochastic routes")
        start = time.perf_counter_ns()
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, HEIGHT, WIDTH, device="cuda")
            for _ in range(3):
                predict(dummy, dummy)
        torch.cuda.synchronize()
        warmup_ms = (time.perf_counter_ns()-start)/1e6
        model_info = dict(device=torch.cuda.get_device_name(), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                          checkpoint=str(checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                          seed=args.seed, load_ms=load_ms, warmup_ms=warmup_ms, input_size=[WIDTH, HEIGHT])
        for event in valid_events:
            start = time.perf_counter_ns()
            seeds = [image(rows[event["previous_index"]-1]), image(rows[event["previous_index"]])]
            a, b = [torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device="cuda", dtype=torch.float32)/255 for x in seeds]
            torch.cuda.synchronize()
            preprocessing = (time.perf_counter_ns()-start)/1e6
            event["seed_preprocessing_ms"] = preprocessing
            result = []
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state()
            begin = time.perf_counter_ns()
            cumulative = 0.0
            with torch.inference_mode():
                for step in range(1, event["estimated_positions"]+1):
                    start = time.perf_counter_ns()
                    pred, retries = predict(a, b)
                    torch.cuda.synchronize()
                    inferred = time.perf_counter_ns()
                    frame = pred[0].clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
                    end = time.perf_counter_ns()
                    inference = (inferred-start)/1e6
                    cumulative += inference
                    available = (end-begin)/1e6
                    position_ms = event["start_ms"] + event["observed_interval_ms"] * step / (event["estimated_positions"]+1)
                    timing = dict(event=event["event"], step=step, assumed_frame_id=None if args.demo_time_grid else (event["previous_id"]+step) % 2**32,
                                  assumed_timestamp_ms=position_ms, inference_ms=inference, postprocess_ms=(end-inferred)/1e6,
                                  cumulative_inference_ms=cumulative, cpu_availability_ms=available, seed_preprocessing_ms=preprocessing, retries=retries)
                    for fps in (15, 30):
                        timing[f"meets_{fps}fps_immediate"] = preprocessing + available <= step*1000/fps
                        timing[f"meets_{fps}fps_delayed"] = preprocessing + args.detection_delay_ms + available <= step*1000/fps
                    timing["meets_interpolated_immediate"] = preprocessing + available <= position_ms-event["start_ms"]
                    timing["meets_interpolated_delayed"] = preprocessing + args.detection_delay_ms + available <= position_ms-event["start_ms"]
                    timings.append(timing)
                    result.append((position_ms, frame))
                    a, b = b, pred
            event["instrumented_rollout_ms"] = (time.perf_counter_ns()-begin)/1e6
            if args.benchmark_normal:
                after_cpu = torch.get_rng_state()
                after_cuda = torch.cuda.get_rng_state()
                torch.set_rng_state(rng_cpu)
                torch.cuda.set_rng_state(rng_cuda)
                a, b = [torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device="cuda", dtype=torch.float32)/255 for x in seeds]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                with torch.inference_mode():
                    for _ in result:
                        pred, _ = predict(a, b)
                        pred[0].clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
                        a, b = b, pred
                torch.cuda.synchronize()
                event["normal_rollout_ms"] = (time.perf_counter_ns()-start)/1e6
                torch.set_rng_state(after_cpu)
                torch.cuda.set_rng_state(after_cuda)
            results[event["recovery_index"]] = result
    args.output.mkdir(parents=True)
    timeline = []
    for index, row in enumerate(rows):
        for position, pred in results.get(index, []):
            timeline.append((position, "prediction", pred, None))
        if row["available"]:
            timeline.append((row["timestamp_ms"], "actual", image(row), None))
    if timeline:
        writer = cv2.VideoWriter(str(args.output / "reconstruction.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (WIDTH*2, HEIGHT))
        if not writer.isOpened():
            raise RuntimeError("Could not create video")
        first = timeline[0][0]
        last = censored["recording_stop_ms"] if censored else timeline[-1][0]
        index, held, current = 0, None, None
        for tick in range(int((last-first)*args.video_fps/1000)+1):
            now = first + tick*1000/args.video_fps
            while index < len(timeline) and timeline[index][0] <= now:
                _, kind, frame, _ = timeline[index]
                if kind == "actual":
                    held = frame
                current = frame
                index += 1
            if held is not None:
                panels = np.hstack([held, current])
                if args.demo_time_grid:
                    for x, label in ((5, "RECEIVED / HOLD"), (WIDTH+5, "DMVFN DEMO" if kind == "prediction" else "RECEIVED")):
                        cv2.putText(panels, label, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3)
                        cv2.putText(panels, label, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
                writer.write(panels)
        if not censored and timeline[-1][1] == "actual" and (first + int((last-first)*args.video_fps/1000)*1000/args.video_fps) < last:
            writer.write(np.hstack([timeline[-1][2], timeline[-1][2]]))
        writer.release()
    with (args.output / "inference.csv").open("w", newline="") as f:
        fields = list(timings[0]) if timings else ["event", "step", "inference_ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(timings)
    deadline_counts = {key: sum(t[key] for t in timings) for key in ("meets_15fps_immediate", "meets_15fps_delayed", "meets_30fps_immediate", "meets_30fps_delayed", "meets_interpolated_immediate", "meets_interpolated_delayed")}
    values = [t["inference_ms"] for t in timings]
    summary = dict(capture=str(args.capture.resolve()), metadata=metadata, issues=issues, model=model_info,
                   settings=dict(timestamp_threshold_ms=args.timestamp_threshold_ms, assume_id_steps=args.assume_id_steps,
                                 max_missing=args.max_missing, detection_delay_ms=args.detection_delay_ms, video_fps=args.video_fps,
                                 benchmark_normal=args.benchmark_normal, demo_time_grid=args.demo_time_grid),
                   assumptions="Adjacent CSV gaps are observed intervals, not confirmed network losses. ID positions and linearly interpolated times are assumptions; nominal FPS does not establish either. Unavailable recording rows are not network loss. Video samples a held timeline at constant rate.",
                   events=events, right_censored_interval=censored, observed_interruption_candidates=len(events)+(1 if censored else 0), reconstructable_interruptions=len(valid_events),
                   generated_predictions=len(timings), deadline_counts=deadline_counts,
                   inference_stats_ms=dict(mean=statistics.mean(values), median=statistics.median(values), p95=float(np.percentile(values,95)), maximum=max(values)) if values else None)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
