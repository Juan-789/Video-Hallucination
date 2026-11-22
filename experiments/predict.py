import cv2
import numpy as np
import torch
from model.arch import DMVFN

torch.manual_seed(1234)
torch.cuda.manual_seed_all(1234)

# load the pretrained network
model = DMVFN().cuda()

checkpoint = torch.load(
    "pretrained_models/dmvfn_vimeo.pkl",
    map_location="cpu",
    weights_only=True,
)

# the original checkpoint was saved with 'module.' prefixes
checkpoint = {
    key.removeprefix("module."): value
    for key, value in checkpoint.items()
}

model.load_state_dict(checkpoint)
model.eval()
print("DMVFN loaded onto GPU!")

# read two consecutive video frames
cap = cv2.VideoCapture("sample.mp4")

# jump to frame 30
cap.set(cv2.CAP_PROP_POS_FRAMES, 30)

ok0, frame0 = cap.read()  # Frame 30
ok1, frame1 = cap.read()  # Frame 31
ok2, actual = cap.read()  # Frame 32 (ground truth)

cap.release()

if not (ok0 and ok1 and ok2):
    raise RuntimeError("Could not read frames 30–32")


# Resize both frames to the same dimensions
frame0 = cv2.resize(frame0, (448, 256))
frame1 = cv2.resize(frame1, (448, 256))


actual = cv2.resize(actual, (448, 256))
cv2.imwrite("actual.png", actual)

cv2.imwrite("frame0.png", frame0)
cv2.imwrite("frame1.png", frame1)

# combine two BGR images into a six-channel tensor
combined = np.concatenate([frame0, frame1], axis=2)
x = torch.from_numpy(
    combined.transpose(2, 0, 1).copy()
).unsqueeze(0).float().cuda() / 255.0

print("Input tensor:", x.shape)

# predict the next frame
with torch.inference_mode():
    outputs = model(
        x,
        scale=[4, 4, 4, 2, 2, 2, 1, 1, 1],
        training=False,
    )

if len(outputs) == 0:
    raise RuntimeError("DMVFN produced no output")

prediction = outputs[-1][0]
prediction = (
    prediction.clamp(0, 1)
    .permute(1, 2, 0)
    .mul(255)
    .byte()
    .cpu()
    .numpy()
)

cv2.imwrite("prediction.png", prediction)
print("Success! Saved prediction.png")
