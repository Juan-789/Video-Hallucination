from pathlib import Path
import socket
import struct

import cv2
import numpy as np
import torch
from model.arch import DMVFN

HOST = "127.0.0.1"
PORT = 5055
MODEL_WIDTH = 448
MODEL_HEIGHT = 256
SCALE = [4, 4, 4, 2, 2, 2, 1, 1, 1]
MAX_INPUT_DIMENSION = 4096
MAX_PREDICTIONS = 150

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "pretrained_models" / "dmvfn_vimeo.pkl"
SNAPSHOTS = ROOT / "live_predictions"


SNAPSHOTS = ROOT/"live_predictions"


def recv_exact(conn: socket.socket, count: int) -> bytearray:
    """A single socket.recv() isn't guaranteed to return the requested bytes"""
    data = bytearray(count)
    view = memoryview(data)
    while view:
        received = conn.recv_into(view)
        if received == 0:
            raise EOFError("TCP connection closed")
        view = view[received:]
    return data


def bgra_to_tensor(raw: bytearray, width: int, height: int) -> torch.Tensor:
    # Windows sends four bytes per pixel, in BGRA order.
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    bgr = cv2.resize(bgra[:, :, :3], (MODEL_WIDTH, MODEL_HEIGHT))
    return (
        torch.from_numpy(bgr.transpose(2, 0, 1).copy())
        .unsqueeze(0)
        .to(device="cuda", dtype=torch.float32)
        / 255.0
    )


def tensor_to_bgr(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(
        tensor[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .mul(255)
        .byte()
        .cpu()
        .numpy()
    )


def predict_next(model, frame_a, frame_b):
    input_pair = torch.cat([frame_a, frame_b], dim=1)
    # DMVFN's stochastic routing can sometimes select zero blocks, resampling the route instead of terminating the TCP server
    for attempt in range(8):
        outputs = model(input_pair, scale=SCALE, training=False)
        if outputs:
            if attempt > 0:
                print(
                    f"DMVFN resampled an empty route {attempt} time(s)",
                    flush=True,)
            return outputs[-1]

    raise RuntimeError("DMVFN selected an empty route 8 times")



def load_model() -> DMVFN:
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    model = DMVFN().cuda()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    checkpoint = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    print("DMVFN loaded on GPU", flush=True)

    # warm up CUDA before the first live request
    with torch.inference_mode():
        dummy = torch.zeros(1, 6, MODEL_HEIGHT, MODEL_WIDTH, device="cuda")
        for _ in range(3):
            model(dummy, scale=SCALE, training=False)
    torch.cuda.synchronize()
    print("DMVFN warmed up", flush=True)
    return model


def handle_connection(conn: socket.socket, model: DMVFN) -> None:
    while True:
        try:
            header = recv_exact(conn, 20)
        except EOFError:
            return

        magic, target_id, width, height, count = struct.unpack("<4sIIII", header)
        if magic != b"SEED":
            raise ValueError(f"Unexpected request type: {magic!r}")
        if not (1 <= width <= MAX_INPUT_DIMENSION and 1 <= height <= MAX_INPUT_DIMENSION):
            raise ValueError(f"Invalid source frame dimensions: {width}x{height}")
        if not (1 <= count <= MAX_PREDICTIONS):
            raise ValueError(f"Invalid prediction count: {count}")

        payload_size = width * height * 4
        raw_a = recv_exact(conn, payload_size)
        raw_b = recv_exact(conn, payload_size)
        frame_a = bgra_to_tensor(raw_a, width, height)
        frame_b = bgra_to_tensor(raw_b, width, height)
        print(f"Received seed frames; predicting IDs {target_id}..{(target_id + count - 1) & 0xffffffff}", flush=True)

        # eecursive rollout: do not read any ground-truth frames during the outage
        with torch.inference_mode():
            for step in range(count):
                prediction = predict_next(model, frame_a, frame_b)
                image = tensor_to_bgr(prediction)
                frame_id = (target_id + step) & 0xFFFFFFFF

                response = struct.pack("<4sIII", b"PRED", frame_id, MODEL_WIDTH, MODEL_HEIGHT)
                conn.sendall(response)
                conn.sendall(image.tobytes())

                if step in {0, 10, count - 1}:
                    SNAPSHOTS.mkdir(exist_ok=True)
                    cv2.imwrite(str(SNAPSHOTS / f"target_{target_id}_step_{step:03d}.png"), image)

                frame_a, frame_b = frame_b, prediction

        print(f"Sent {count} predictions; last ID: {frame_id}", flush=True)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This server expects the working CUDA PyTorch installation")
    model = load_model()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"Waiting for Rust on {HOST}:{PORT}...", flush=True)
        while True:
            conn, address = server.accept()
            with conn:
                print(f"Rust connected from {address}", flush=True)
                try:
                    handle_connection(conn, model)
                except (EOFError, ConnectionError, OSError, ValueError, RuntimeError) as error:
                    print(f"Connection ended: {error}", flush=True)
                print("Waiting for another connection...", flush=True)


if __name__ == "__main__":
    main()