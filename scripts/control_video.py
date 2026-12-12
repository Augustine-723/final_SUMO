"""Local YOLO11n and ByteTrack turning-movement proposals, never automatic ground truth."""

import argparse
import hashlib
import json
import math
from pathlib import Path

COCO = {2: "car", 3: "motorcycle"}
EXPECTED = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def movement(points):
    # Coordinates are relative to junction centre, measured in frame heights.
    def arm(x, y):
        return ("E" if x > 0 else "W") if abs(x) > abs(y) else ("S" if y > 0 else "N")

    origin = None
    inside = False
    for t, x, y, mode in points:
        r = math.hypot(x, y)
        if origin is None and r > 0.29:
            origin = arm(x, y)
            start = t
        elif origin and r < 0.21:
            inside = True
        elif inside and r > 0.29 and arm(x, y) != origin:
            return [int(start), origin, arm(x, y), mode]
    return None


def analyse(video, weights, output, centre, stride):
    import cv2
    import torch
    from ultralytics import YOLO

    if hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Expected the pinned YOLO11n model")
    torch.set_num_threads(2)
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracks = {}
    try:
        if not cap.isOpened() or fps <= 0 or not 0 < frames / fps <= 7200:
            raise ValueError(
                "Expected a constant-frame-rate video of at most two hours"
            )
        index = 0
        while cap.grab():
            index += 1
            if (index - 1) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Frame decode failed")
            h, w = frame.shape[:2]
            result = model.track(
                frame,
                persist=True,
                classes=list(COCO),
                tracker="bytetrack.yaml",
                verbose=False,
                imgsz=640,
                conf=0.25,
                device="cpu",
            )[0]
            boxes = result.boxes
            if boxes.id is None:
                continue
            for tid, box, cls in zip(
                boxes.id.tolist(), boxes.xywh.tolist(), boxes.cls.tolist()
            ):
                x, y = box[:2]
                tracks.setdefault(int(tid), []).append(
                    (
                        (index - 1) / fps,
                        (x - w * centre[0]) / h,
                        y / h - centre[1],
                        COCO[int(cls)],
                    )
                )
    finally:
        cap.release()
    if index != frames:
        raise ValueError(f"Decoded {index} frames, expected {frames}")
    proposals = [row for track in tracks.values() if (row := movement(track))]
    with video.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    payload = {
        "video_sha256": sha,
        "duration": frames / fps,
        "tracks": len(tracks),
        "proposals": proposals,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload))
    print(f"{len(tracks)} tracks, {len(proposals)} proposals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--centre", type=float, nargs=2, default=[0.5, 0.5])
    p.add_argument("--stride", type=int, choices=range(1, 11), default=3)
    args = p.parse_args()
    analyse(args.video, args.weights, args.output, args.centre, args.stride)
