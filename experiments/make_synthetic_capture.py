"""Create a labeled test capture from an existing recording."""
import argparse
import csv
import json
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    with (args.source / "timestamps.csv").open(newline="") as f:
        source = list(csv.DictReader(f))
    if len(source) < 12:
        parser.error("Source requires twelve frames")
    args.output.mkdir(parents=True)
    rows = []
    for index in (0, 1, 5, 6, 9, 10, 11):
        original = source[index]
        name = f"frame_{index:03d}.png"
        available = index != 6
        if available:
            frame = cv2.imread(str(args.source / original["filename"]))
            if frame is None:
                raise ValueError(f"Cannot read source row {index}")
            if not cv2.imwrite(str(args.output / name), cv2.resize(frame, (448, 256))):
                raise RuntimeError("Cannot write synthetic frame")
        rows.append(dict(frame_id=100+index, timestamp_ms=1000+index*100, role="seed" if index < 2 else "actual",
                         filename=name, recorded=str(available).lower()))
    with (args.output / "timestamps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(frame_width=448, frame_height=256, nominal_source_fps=10, successful_frames=6,
                    dropped_frames=1, recording_queue_drops=1, display_channel_drops=0,
                    synthetic=True, description="Synthetic omitted IDs and a synthetic recording failure; no network loss is asserted.",
                    source=str(args.source.resolve()))
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
