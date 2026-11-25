import os
import cv2
import numpy as np
import torch
from model.arch import DMVFN
import csv
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim


# config
VIDEO_PATH = "webcam.mp4"
CHECKPOINT_PATH = "pretrained_models/dmvfn_vimeo.pkl"
OUTPUT_DIR = "results_webcam"

START_FRAME = 30*30 - 2          # first real frame used
NUM_PREDICTIONS = 15     # 5 seconds at 30 FPS
WIDTH = 448
HEIGHT = 256

SCALE = [4, 4, 4, 2, 2, 2, 1, 1, 1]

# setup
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(1234)
torch.cuda.manual_seed_all(1234)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# load model
model = DMVFN().to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True,
)

checkpoint = {
    k.removeprefix("module."): v
    for k, v in checkpoint.items()
}

model.load_state_dict(checkpoint, strict=True)
model.eval()

print("Model loaded successfully.")

# helper functions
def resize_frame(frame):
    return cv2.resize(frame, (WIDTH, HEIGHT))


def frame_to_tensor(frame):
    return (
        torch.from_numpy(frame.transpose(2, 0, 1).copy())
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )

def tensor_to_frame(tensor):
    return (
        tensor[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .mul(255)
        .byte()
        .cpu()
        .numpy()
    )

def tensor_to_bgr(tensor):
    return (
        tensor[0]
            .clamp(0, 1)
            .permute(1, 2, 0)
            .mul(255)
            .byte()
            .cpu()
            .numpy()
    )

def predict_next_frame(frame_a, frame_b):
    # both inputs are float32 tensors on the GPU
    x = torch.cat([frame_a, frame_b], dim=1)

    with torch.inference_mode():
        outputs = model(
            x,
            scale=SCALE,
            training=False,
        )

    if not outputs:
        raise RuntimeError("DMVFN produced no output")

    return outputs[-1]


def draw_label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (220, 40), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out

# read actual frames
# need: 2 seed frames + 150 target frames = 152 total frames
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Could not open {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0

cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

actual_frames = []
frames_needed = NUM_PREDICTIONS + 2

for i in range(frames_needed):
    ok, frame = cap.read()
    if not ok:
        break
    frame = resize_frame(frame)
    actual_frames.append(frame)

cap.release()

if len(actual_frames) < frames_needed:
    raise RuntimeError(
        f"Needed {frames_needed} frames from frame {START_FRAME}, "
        f"but only got {len(actual_frames)}. "
        f"Use a longer video or reduce NUM_PREDICTIONS."
    )

print(f"Loaded {len(actual_frames)} actual frames starting at frame {START_FRAME}.")
print(f"FPS reported by source video: {fps}")

# save seed and first ground truth frames for inspection
cv2.imwrite(os.path.join(OUTPUT_DIR, "seed_0.png"), actual_frames[0])
cv2.imwrite(os.path.join(OUTPUT_DIR, "seed_1.png"), actual_frames[1])
cv2.imwrite(os.path.join(OUTPUT_DIR, "actual_first_target.png"), actual_frames[2])

# diagnostic: one-step predictions using real history
def mae(a, b):
    return float(np.mean(cv2.absdiff(a, b)))

motion_actual = []
motion_predicted = []
errors_model = []
errors_hold = []

for j in range(2, min(32, len(actual_frames))):
    previous_real = actual_frames[j - 1]
    ground_truth = actual_frames[j]

    prediction = predict_next_frame(
        frame_to_tensor(actual_frames[j - 2]),
        frame_to_tensor(previous_real),
    )

    predicted_image = tensor_to_frame(prediction)

    motion_actual.append(mae(previous_real, ground_truth))
    motion_predicted.append(mae(previous_real, predicted_image))

    errors_model.append(mae(predicted_image, ground_truth))
    errors_hold.append(mae(previous_real, ground_truth))

    if j in [2, 11, 21, 31]:
        comparison = np.hstack([
            previous_real,
            predicted_image,
            ground_truth,
        ])
        cv2.imwrite(
            os.path.join(OUTPUT_DIR, f"one_step_{j}.png"),
            comparison,
        )

print("\n=== ONE-STEP TEST ===")
print("Actual motion:", np.mean(motion_actual))
print("Predicted motion:", np.mean(motion_predicted))
print("DMVFN error:", np.mean(errors_model))
print("Frame-hold error:", np.mean(errors_hold))

# recursive prediction
predicted_frames = []
times_ms = []

frame_a = frame_to_tensor(actual_frames[0])
frame_b = frame_to_tensor(actual_frames[1])

for i in range(NUM_PREDICTIONS):
    torch.cuda.synchronize()
    start_tick = cv2.getTickCount()

    # prediction stays on the GPU as float32
    pred_tensor = predict_next_frame(frame_a, frame_b)

    # convert only for saving/displaying
    pred_image = tensor_to_frame(pred_tensor)

    torch.cuda.synchronize()
    elapsed_ms = (
        (cv2.getTickCount() - start_tick)
        * 1000.0 / cv2.getTickFrequency()
    )

    times_ms.append(elapsed_ms)
    predicted_frames.append(pred_image)

    # recursive feedback without uint8 quantization
    frame_a = frame_b
    frame_b = pred_tensor

    if i % 10 == 0:
        print(
            f"Frame {i+1}/{NUM_PREDICTIONS}: "
            f"{elapsed_ms:.2f} ms"
        )

print("Finished recursive prediction.")

# evaluate predictions

def frame_difference(a, b):
    """Mean absolute pixel change between two BGR frames."""
    return float(np.mean(cv2.absdiff(a, b)))

held_frame = actual_frames[1]
rows = []

for i, prediction in enumerate(predicted_frames):
    target = actual_frames[i + 2]

    # Previous frame in each sequence
    previous_actual = actual_frames[i + 1]
    previous_prediction = (
        held_frame if i == 0 else predicted_frames[i - 1]
    )

    row = {
        "time_s": (i + 1) / fps,
        "dmvfn_psnr": cv2.PSNR(target, prediction),
        "hold_psnr": cv2.PSNR(target, held_frame),
        "dmvfn_ssim": ssim(
            target, prediction,
            channel_axis=2, data_range=255
        ),
        "hold_ssim": ssim(
            target, held_frame,
            channel_axis=2, data_range=255
        ),
        "actual_motion": frame_difference(
            target, previous_actual
        ),
        "predicted_motion": frame_difference(
            prediction, previous_prediction
        ),
        "inference_ms": times_ms[i],
    }

    rows.append(row)

csv_path = os.path.join(OUTPUT_DIR, "evaluation.csv")

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Saved evaluation:", csv_path)


# plot evaluation results
time_axis = [r["time_s"] for r in rows]

def plot_metric(name, series, ylabel):
    plt.figure(figsize=(9, 5))

    for label, key in series.items():
        values = [r[key] for r in rows]
        plt.plot(time_axis, values, label=label)

    plt.xlabel("Seconds into interruption")
    plt.ylabel(ylabel)
    plt.title(name)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        name.lower().replace(" ", "_") + ".png"
    )

    plt.savefig(path, dpi=160)
    plt.close()
    print("Saved:", path)

plot_metric(
    "PSNR versus Prediction Horizon",
    {"DMVFN": "dmvfn_psnr", "Frame hold": "hold_psnr"},
    "PSNR (dB)"
)

plot_metric(
    "SSIM versus Prediction Horizon",
    {"DMVFN": "dmvfn_ssim", "Frame hold": "hold_ssim"},
    "SSIM"
)

plot_metric(
    "Temporal Frame Difference",
    {"Actual": "actual_motion", "DMVFN": "predicted_motion"},
    "Mean absolute frame-to-frame pixel difference"
)

# save first prediction for sanity check
cv2.imwrite(os.path.join(OUTPUT_DIR, "pred_000.png"), predicted_frames[0])

# save predicted-only video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

pred_video_path = os.path.join(OUTPUT_DIR, "predicted_clip.mp4")
pred_writer = cv2.VideoWriter(pred_video_path, fourcc, fps, (WIDTH, HEIGHT))

for frame in predicted_frames:
    pred_writer.write(frame)

pred_writer.release()

# save actual hidden clip video
# actual hidden frames are actual_frames[2:] because
# predictions correspond to frames 32..(32+149)
actual_video_path = os.path.join(OUTPUT_DIR, "actual_clip.mp4")
actual_writer = cv2.VideoWriter(actual_video_path, fourcc, fps, (WIDTH, HEIGHT))

for frame in actual_frames[2:2 + NUM_PREDICTIONS]:
    actual_writer.write(frame)

actual_writer.release()

# save side-by-side comparison video
comparison_path = os.path.join(OUTPUT_DIR, "comparison_side_by_side.mp4")
comparison_writer = cv2.VideoWriter(comparison_path, fourcc, fps, (WIDTH * 2, HEIGHT))

for i in range(NUM_PREDICTIONS):
    actual = draw_label(actual_frames[2 + i], "Actual")
    pred = draw_label(predicted_frames[i], "Predicted")

    side_by_side = np.hstack([actual, pred])
    comparison_writer.write(side_by_side)

comparison_writer.release()

# save a grid of some checkpoints
sample_indices = [0, 9, 29, 59, 89, 119, 149]
rows = []

for idx in sample_indices:
    if idx >= NUM_PREDICTIONS:
        continue

    actual = draw_label(actual_frames[2 + idx], f"Actual {idx+1}")
    pred = draw_label(predicted_frames[idx], f"Pred {idx+1}")
    row = np.hstack([actual, pred])
    rows.append(row)

if rows:
    grid = np.vstack(rows)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "comparison_grid.png"), grid)

# print timing summary
times_ms = np.array(times_ms, dtype=np.float32)
median_ms = float(np.median(times_ms))
p95_ms = float(np.percentile(times_ms, 95))
max_ms = float(np.max(times_ms))

print("\n=== Timing summary ===")
print(f"Median: {median_ms:.2f} ms/frame")
print(f"P95:    {p95_ms:.2f} ms/frame")
print(f"Max:    {max_ms:.2f} ms/frame")
print(f"30 FPS budget: 33.33 ms/frame")

ready_fraction = float(np.mean(times_ms <= 33.33))
print(f"Fraction meeting 30 FPS deadline: {ready_fraction:.3f}")

print("\nSaved files:")
print(pred_video_path)
print(actual_video_path)
print(comparison_path)
print(os.path.join(OUTPUT_DIR, "comparison_grid.png"))