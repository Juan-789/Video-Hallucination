import cv2
import numpy as np

for name in ["actual_clip.mp4", "predicted_clip.mp4"]:
    cap = cv2.VideoCapture(f"recursive_output/{name}")

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    print(f"\n{name}: {len(frames)} frames")

    if len(frames) < 2:
        continue

    for i in [1, 5, 10, 30, 60, 100, 149]:
        if i >= len(frames):
            continue

        difference = np.mean(
            cv2.absdiff(frames[i], frames[i-1])
        )

        print(
            f"Frame {i} vs frame 0: "
            f"mean pixel difference = {difference:.3f}"
        )

        cv2.imwrite(
            f"debug_{name.split('.')[0]}_{i}.png",
            frames[i]
        )
