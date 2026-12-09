#!/usr/bin/env python3
"""
Download 360-frame HTTP prefixes of 5 diverse Xiph Derf sequences and prepare:
  - Regime 30fps: 180 frames @ 30 fps (1:2 temporal decimation of 360 frames, 6.0 s)
  - Regime 60fps: 240 frames @ native 50/60 fps (4.0 - 4.8 s)
Writes data/clips/manifest.json.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = REPO_ROOT / "data" / "clips"
MANIFEST_PATH = CLIPS_DIR / "manifest.json"
BASE_URL = "https://media.xiph.org/video/derf/y4m"

CLIP_SPECS = [
    {
        "clip_id": "four_people",
        "category": "conferencing_talking_head",
        "candidates": [
            "FourPeople_1280x720_60.y4m",
            "Johnny_1280x720_60.y4m",
            "KristenAndSara_1280x720_60.y4m",
        ],
    },
    {
        "clip_id": "kristen_and_sara",
        "category": "conferencing_medium_motion",
        "candidates": [
            "KristenAndSara_1280x720_60.y4m",
            "vidyo1_720p_60fps.y4m",
            "Johnny_1280x720_60.y4m",
        ],
    },
    {
        "clip_id": "crowd_run",
        "category": "sports_high_crowd_motion",
        "candidates": [
            "crowd_run_1080p50.y4m",
            "720p50_parkrun_ter.y4m",
        ],
    },
    {
        "clip_id": "park_joy",
        "category": "nature_water_panning",
        "candidates": [
            "park_joy_1080p50.y4m",
            "ducks_take_off_1080p50.y4m",
            "park_joy_420_720p50.y4m",
        ],
    },
    {
        "clip_id": "old_town_cross",
        "category": "broadcast_aerial_pan",
        "candidates": [
            "old_town_cross_720p50.y4m",
            "old_town_cross_420_720p50.y4m",
            "720p5994_stockholm_ter.y4m",
            "720p50_shields_ter.y4m",
        ],
    },
]

WIDTH = 1280
HEIGHT = 720
FRAME_BYTES_I420 = WIDTH * HEIGHT * 3 // 2


def get_ffmpeg_bin() -> str:
    conda_ffmpeg = Path(sys.prefix) / "bin" / "ffmpeg"
    if conda_ffmpeg.exists():
        return str(conda_ffmpeg)
    return shutil.which("ffmpeg") or "ffmpeg"


def probe_y4m_url(filename: str) -> tuple[bool, str | None]:
    url = f"{BASE_URL}/{filename}"
    req_head = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req_head, timeout=15) as resp:
            if resp.status != 200:
                return False, None
    except (urllib.error.URLError, urllib.error.HTTPError):
        return False, None

    req_range = urllib.request.Request(url, headers={"Range": "bytes=0-255"})
    try:
        with urllib.request.urlopen(req_range, timeout=15) as resp:
            first_line = resp.read(256).splitlines()[0].decode("ascii", errors="replace")
            return first_line.startswith("YUV4MPEG2"), first_line
    except (urllib.error.URLError, urllib.error.HTTPError, IndexError):
        return True, None


def parse_y4m_header_line(line: str) -> dict:
    parts = line.strip().split()
    if not parts or parts[0] != "YUV4MPEG2":
        raise ValueError(f"Invalid Y4M header: {line}")
    w = h = 0
    fps_num = fps_den = 1
    chroma = "420"
    for tok in parts[1:]:
        if tok.startswith("W"):
            w = int(tok[1:])
        elif tok.startswith("H"):
            h = int(tok[1:])
        elif tok.startswith("F"):
            fn, fd = tok[1:].split(":")
            fps_num, fps_den = int(fn), int(fd)
        elif tok.startswith("C"):
            chroma = tok[1:]
    return {
        "width": w,
        "height": h,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": fps_num / fps_den,
        "chroma": chroma,
        "header_line": line.strip(),
    }


def validate_y4m_file(path: Path, expected_frames: int, expected_fps: float | None = None) -> dict:
    with path.open("rb") as fp:
        hdr_bytes = fp.readline()
        meta = parse_y4m_header_line(hdr_bytes.decode("ascii"))
        if meta["width"] != WIDTH or meta["height"] != HEIGHT:
            raise AssertionError(f"{path}: unexpected dims {meta['width']}x{meta['height']}")
        if expected_fps is not None and abs(meta["fps"] - expected_fps) > 0.05:
            raise AssertionError(f"{path}: expected fps {expected_fps}, got {meta['fps']}")
        count = 0
        while True:
            marker = fp.readline()
            if not marker:
                break
            if not marker.startswith(b"FRAME"):
                raise AssertionError(f"{path}: invalid FRAME marker at frame {count}: {marker!r}")
            payload = fp.read(FRAME_BYTES_I420)
            if len(payload) != FRAME_BYTES_I420:
                raise AssertionError(f"{path}: truncated frame {count}")
            count += 1
        if count != expected_frames:
            raise AssertionError(f"{path}: expected {expected_frames} frames, got {count}")
    meta["frames"] = count
    meta["file_bytes"] = path.stat().st_size
    return meta


def run_checked(cmd: list[str], desc: str) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (exit={proc.returncode}):\n{' '.join(cmd)}\n{proc.stderr}")


def prepare_one_clip(spec: dict, ffmpeg_bin: str) -> dict:
    clip_id = spec["clip_id"]
    chosen_file = None
    src_header = None
    for cand in spec["candidates"]:
        ok, hdr = probe_y4m_url(cand)
        if ok:
            chosen_file = cand
            src_header = hdr
            break
    if chosen_file is None:
        raise RuntimeError(f"No valid HTTP-200 Xiph URL found for {clip_id}: {spec['candidates']}")

    url = f"{BASE_URL}/{chosen_file}"
    src_info = parse_y4m_header_line(src_header) if src_header else None
    needs_scale = src_info is None or src_info["width"] != WIDTH or src_info["height"] != HEIGHT

    tmp_360 = CLIPS_DIR / f"_tmp_{clip_id}_360f.y4m"
    out_60 = CLIPS_DIR / f"{clip_id}_60fps.y4m"
    out_30 = CLIPS_DIR / f"{clip_id}_30fps.y4m"

    # Skip re-download if both validated targets already exist
    if out_60.exists() and out_30.exists():
        try:
            m60 = validate_y4m_file(out_60, 240)
            m30 = validate_y4m_file(out_30, 180, expected_fps=30.0)
            return {
                "clip_id": clip_id,
                "category": spec["category"],
                "source_filename": chosen_file,
                "source_url": url,
                "source_header": src_info,
                "regimes": {
                    "30fps": {"path": str(out_30), **m30},
                    "60fps": {"path": str(out_60), **m60},
                },
            }
        except AssertionError:
            pass

    if not (tmp_360.exists() and tmp_360.stat().st_size > 0):
        cmd_fetch = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            url,
            "-frames:v",
            "360",
        ]
        if needs_scale:
            cmd_fetch += ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos"]
        cmd_fetch += ["-pix_fmt", "yuv420p", str(tmp_360)]
        run_checked(cmd_fetch, f"fetch 360 frames for {clip_id}")

    try:
        tmp_info = validate_y4m_file(tmp_360, 360)
    except AssertionError:
        cmd_fetch = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            url,
            "-frames:v",
            "360",
        ]
        if needs_scale:
            cmd_fetch += ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos"]
        cmd_fetch += ["-pix_fmt", "yuv420p", str(tmp_360)]
        run_checked(cmd_fetch, f"fetch 360 frames for {clip_id}")
        tmp_info = validate_y4m_file(tmp_360, 360)

    # Extract Regime 60fps (first 240 frames) and Regime 30fps (even frames 0, 2, ..., 358)
    # directly in Python to guarantee exact frame correspondence and zero FFmpeg CFR quirks.
    with tmp_360.open("rb") as f_in:
        raw_hdr = f_in.readline().decode("ascii").strip()
        tokens = raw_hdr.split()
        hdr_30_tokens = [tok if not tok.startswith("F") else "F30:1" for tok in tokens]
        if not any(tok.startswith("F") for tok in hdr_30_tokens[1:]):
            hdr_30_tokens.append("F30:1")

        with out_60.open("wb") as f60, out_30.open("wb") as f30:
            f60.write((raw_hdr + "\n").encode("ascii"))
            f30.write((" ".join(hdr_30_tokens) + "\n").encode("ascii"))
            for idx in range(360):
                marker = f_in.readline()
                payload = f_in.read(FRAME_BYTES_I420)
                if idx < 240:
                    f60.write(marker)
                    f60.write(payload)
                if idx % 2 == 0:
                    f30.write(marker)
                    f30.write(payload)

    if tmp_360.exists():
        tmp_360.unlink()

    m60 = validate_y4m_file(out_60, 240, expected_fps=tmp_info["fps"])
    m30 = validate_y4m_file(out_30, 180, expected_fps=30.0)

    return {
        "clip_id": clip_id,
        "category": spec["category"],
        "source_filename": chosen_file,
        "source_url": url,
        "source_header": src_info,
        "regimes": {
            "30fps": {"path": str(out_30), **m30},
            "60fps": {"path": str(out_60), **m60},
        },
    }


def main() -> int:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_ffmpeg_bin()

    results_by_id = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(prepare_one_clip, spec, ffmpeg_bin): spec["clip_id"] for spec in CLIP_SPECS}
        for fut in as_completed(futs):
            cid = futs[fut]
            results_by_id[cid] = fut.result()
            print(f"[prepared] {cid}: {results_by_id[cid]['source_filename']}")

    manifest = {
        "width": WIDTH,
        "height": HEIGHT,
        "clips": [results_by_id[spec["clip_id"]] for spec in CLIP_SPECS],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
