"""Extract coarse face motion aligned to the measured brain frame clock."""

import argparse
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 10
WIDTH = 96
HEIGHT = 72
VIDEO_OFFSET = 13.58266996
SECONDS_PER_FRAME = 0.2411780956
NEURAL_FRAMES = 28801


def face_motion(video, ffmpeg):
    end = VIDEO_OFFSET + SECONDS_PER_FRAME * NEURAL_FRAMES + 2
    filters = f"crop=448:324:24:132,scale={WIDTH}:{HEIGHT},fps={FPS},format=gray"
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "4",
               "-i", str(video), "-t", str(end), "-filter_threads", "2", "-vf", filters,
               "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    previous = None
    rows = []
    frame_bytes = WIDTH * HEIGHT
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        while block := decoder.stdout.read(frame_bytes * 128):
            if len(block) % frame_bytes:
                raise ValueError("Video decoder returned an incomplete grayscale frame")
            frames = np.frombuffer(block, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float32)
            preceding = frames[:1] if previous is None else previous
            difference = np.diff(np.concatenate((preceding, frames), axis=0), axis=0)
            brightness = difference.mean(axis=(1, 2))
            motion = np.abs(difference - brightness[:, None, None])
            rows.append(np.column_stack((motion.mean(axis=(1, 2)),
                                         motion[:, :, :WIDTH//2].mean(axis=(1, 2)),
                                         motion[:, :, WIDTH//2:].mean(axis=(1, 2)), np.abs(brightness))))
            previous = frames[-1:]
        if decoder.wait():
            raise RuntimeError("Video decoding failed")
    return np.concatenate(rows)


def align(values, offset):
    times = VIDEO_OFFSET + np.arange(NEURAL_FRAMES) * SECONDS_PER_FRAME + offset
    start = np.ceil((times - SECONDS_PER_FRAME / 2) * FPS).astype(int)
    stop = np.ceil((times + SECONDS_PER_FRAME / 2) * FPS).astype(int)
    if start.min() < 0 or stop.max() > len(values):
        raise ValueError("Face video does not cover the requested neural frame range")
    cumsum = np.vstack((np.zeros((1, values.shape[1])), values.cumsum(axis=0, dtype=np.float64)))
    return (cumsum[stop] - cumsum[start]) / (stop - start)[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path, default=ROOT / "data/raw/51.mp4")
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Decoding and aligning", args.video, flush=True)
    values = face_motion(args.video, args.ffmpeg)
    np.savez(args.output, motion=align(values, 0), motion_early=align(values, -0.12),
             motion_late=align(values, 0.12), columns=("face", "nose_side", "eye_side", "brightness"),
             fps=FPS, offset_seconds=VIDEO_OFFSET, neural_seconds_per_frame=SECONDS_PER_FRAME)
    print("Saved", args.output, "from", len(values), "video frames", flush=True)


if __name__ == "__main__":
    main()
