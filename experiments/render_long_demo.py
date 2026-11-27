"""Compare recorded images, held image, and simulated predictions."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("reconstruction", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-index", type=int, default=0)
    args = parser.parse_args()
    with (args.capture / "timestamps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows = rows[args.seed_index:]
    source = cv2.VideoCapture(str(args.reconstruction))
    fps = source.get(cv2.CAP_PROP_FPS)
    if not source.isOpened() or fps <= 0 or args.output.exists():
        parser.error("Readable video and new output required")
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (448 * 3, 256))
    if not writer.isOpened():
        raise RuntimeError("Cannot create video")
    first = int(rows[0]["timestamp_ms"])
    index, frame_number, actual = 0, 0, None
    while True:
        ok, panels = source.read()
        if not ok:
            break
        now = first + frame_number * 1000 / fps
        while index < len(rows) and int(rows[index]["timestamp_ms"]) <= now:
            if rows[index]["recorded"].lower() == "true":
                image = cv2.imread(str(args.capture / rows[index]["filename"]))
                if image is None:
                    raise ValueError(f"Cannot read {rows[index]['filename']}")
                actual = cv2.resize(image, (448, 256))
            index += 1
        if actual is None:
            raise ValueError("First image unavailable")
        combined = np.hstack([actual, panels[:, :448], panels[:, 448:]])
        for x, label in ((5, "RECORDED"), (453, "FRAME HOLD"), (901, "DMVFN SIMULATED")):
            cv2.putText(combined, label, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3)
            cv2.putText(combined, label, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        writer.write(combined)
        frame_number += 1
    source.release()
    writer.release()
    print(f"Rendered {frame_number} frames at {fps} FPS")


if __name__ == "__main__":
    main()
