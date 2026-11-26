"""Summarize capture integrity and write a visual contact sheet."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    metadata = json.loads((args.capture / "metadata.json").read_text())
    with (args.capture / "timestamps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    issues, gaps, times, frames = [], [], [], []
    for i, row in enumerate(rows):
        path = (args.capture / row["filename"]).resolve()
        if not path.is_relative_to(args.capture.resolve()):
            raise ValueError("Frame path leaves capture")
        frame = cv2.imread(str(path)) if row["recorded"].lower() == "true" and path.is_file() else None
        if frame is None or frame.shape != (metadata["frame_height"], metadata["frame_width"], 3):
            issues.append(dict(row=i+2, frame_id=row["frame_id"], recorded=row["recorded"], filename=row["filename"]))
        if i:
            dt = int(row["timestamp_ms"]) - int(rows[i-1]["timestamp_ms"])
            delta = (int(row["frame_id"]) - int(rows[i-1]["frame_id"])) % 2**32
            times.append(dt)
            if delta != 1 or dt <= 0:
                gaps.append(dict(previous_id=rows[i-1]["frame_id"], frame_id=row["frame_id"], id_delta=delta, elapsed_ms=dt))
        if frame is not None and i in {0, 1, 2, len(rows)//4, len(rows)//2, 3*len(rows)//4, len(rows)-1}:
            panel = cv2.resize(frame, (448, 256))
            cv2.putText(panel, f"row {i+2} ID {row['frame_id']} {row['timestamp_ms']} ms", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
            frames.append(panel)
    recorded = sum(r["recorded"].lower() == "true" for r in rows)
    summary = dict(metadata=metadata, row_count=len(rows), recorded_true=recorded,
                   seed_rows=rows[:2], first_actual=rows[2] if len(rows)>2 else None,
                   final_row=rows[-1], image_issues=issues, discontinuities=gaps,
                   interval_ms=dict(min=min(times), median=statistics.median(times), max=max(times)),
                   note="Transport ID gaps and decoder timestamps do not establish network loss or missed source captures.")
    args.output.mkdir(parents=True)
    (args.output / "inspection.json").write_text(json.dumps(summary, indent=2))
    if frames:
        blank = np.zeros_like(frames[0])
        if len(frames)%2:
            frames.append(blank)
        cv2.imwrite(str(args.output / "contact_sheet.png"), np.vstack([np.hstack(frames[i:i+2]) for i in range(0,len(frames),2)]))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
