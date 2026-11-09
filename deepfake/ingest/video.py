"""Video probing and frame sampling through the ffmpeg / ffprobe CLIs."""

import json
import subprocess
from pathlib import Path

import numpy as np


def probe(path: str | Path) -> dict:
    """Container/stream metadata. Width/height are reported after ffmpeg's auto-rotation."""
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    info = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"no video stream in {path}")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)

    num, den = (int(x) for x in video.get("avg_frame_rate", "0/1").split("/"))
    fps = num / den if den else 0.0
    duration = float(video.get("duration") or info["format"].get("duration") or 0)
    n_frames = int(video["nb_frames"]) if video.get("nb_frames", "").isdigit() else _count_frames(path)

    rotation = 0
    for sd in video.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"]) % 360
    width, height = video["width"], video["height"]
    if rotation in (90, 270):
        width, height = height, width

    return {
        "width": width,
        "height": height,
        "rotation": rotation,
        "fps": round(fps, 4),
        "n_frames": n_frames,
        "duration": round(duration, 3),
        "video_codec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "video_bit_rate": int(video["bit_rate"]) if video.get("bit_rate") else None,
        "container": info["format"].get("format_name"),
        "encoder": info["format"].get("tags", {}).get("encoder"),
        "has_audio": audio is not None,
        "audio_codec": audio.get("codec_name") if audio else None,
        "audio_sample_rate": int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
    }


def _count_frames(path) -> int:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
           "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
    return int(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(",")[0])


def uniform_indices(n_frames: int, k: int) -> list[int]:
    """k frame indices spread evenly over [0, n_frames), including both ends when possible."""
    if n_frames <= 0:
        return []
    if n_frames <= k:
        return list(range(n_frames))
    return sorted({int(round(i)) for i in np.linspace(0, n_frames - 1, k)})


def read_frames(path: str | Path, indices: list[int], width: int, height: int) -> tuple[list[int], list[np.ndarray]]:
    """Decode only the requested frame indices as RGB uint8 arrays.

    Returns the indices actually decoded (a container's frame count can overstate the
    real number of frames, so trailing indices may be dropped).
    """
    if not indices:
        return [], []
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
           "-vf", f"select='{select}'", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    frames = [np.frombuffer(raw, np.uint8, frame_bytes, i * frame_bytes).reshape(height, width, 3)
              for i in range(n)]
    return indices[:n], frames


def extract_audio(path: str | Path, out_path: str | Path, sample_rate: int = 16000) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-vn",
           "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_path)]
    subprocess.run(cmd, capture_output=True, check=True)
