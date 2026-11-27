"""Prepare a simulated long interruption from a recording."""
import argparse
import csv
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--seed-index", type=int, default=0)
    args = parser.parse_args()
    if args.fps <= 0 or args.output.exists():
        parser.error("FPS must be positive and output must be new")
    metadata = json.loads((args.source / "metadata.json").read_text())
    with (args.source / "timestamps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if args.seed_index < 0:
        parser.error("Seed index must be nonnegative")
    rows = rows[args.seed_index:]
    if len(rows) < 3 or any(r["recorded"].lower() != "true" for r in (rows[0], rows[1], rows[-1])):
        parser.error("Two seeds and a final recorded frame are required")
    if (int(rows[1]["frame_id"]) - int(rows[0]["frame_id"])) % 2**32 != 1:
        parser.error("Seed IDs must be consecutive")
    start, end = int(rows[1]["timestamp_ms"]), int(rows[-1]["timestamp_ms"])
    steps = int((end - start) * args.fps / 1000)
    if steps < 2:
        parser.error("Recording is too short")
    args.output.mkdir(parents=True)
    result = []
    for index, row in enumerate((rows[0], rows[1], rows[-1])):
        name = f"frame_{index}.ppm"
        shutil.copyfile(args.source / row["filename"], args.output / name)
        result.append(dict(frame_id=[100, 101, 101 + steps][index],
                           timestamp_ms=int(row["timestamp_ms"]),
                           role="seed" if index < 2 else "actual", filename=name, recorded="true"))
    with (args.output / "timestamps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    metadata.update(successful_frames=3, dropped_frames=0, recording_queue_drops=0,
                    display_channel_drops=0, synthetic=True,
                    description="Simulated interruption; intermediate recording frames deliberately withheld. IDs and positions are artificial.",
                    source=str(args.source.resolve()))
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
