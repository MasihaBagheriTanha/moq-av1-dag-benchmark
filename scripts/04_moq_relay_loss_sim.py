#!/usr/bin/env python3
"""
MoQ Burst-Loss Relay Pruning Simulation, 100-Viewer Heterogeneous Fan-Out,
and Real Decoded Freeze-Hold Playback VMAF Verification.

Writes:
  - outputs/killtest/moq_loss_eval.csv
  - outputs/killtest/decoded_loss_vmaf.csv
  - outputs/killtest/fanout_summary.csv
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "clips" / "manifest.json"
KILLTEST_DIR = REPO_ROOT / "outputs" / "killtest"
RD_CSV = KILLTEST_DIR / "rd_points.csv"
PRUNE_TMP_DIR = REPO_ROOT / "outputs" / "bitstreams" / "_pruned_tmp"

MTU_BYTES = 1200
NUM_SEEDS = 100
WIDTH = 1280
HEIGHT = 720
Y_BYTES = WIDTH * HEIGHT
FRAME_BYTES_I420 = WIDTH * HEIGHT * 3 // 2

LOSS_REGIMES = [
    ("loss_1pct", 0.01, 3.0),
    ("loss_2pct", 0.02, 3.0),
    ("loss_5pct", 0.05, 3.0),
    ("loss_5pct_longburst", 0.05, 6.0),
]
LOSS_INDEX = {name: idx for idx, (name, _, _) in enumerate(LOSS_REGIMES)}

DECODE_WORKERS = 16
VMAF_THREADS_PER_WORKER = 4  # 16 * 4 = 64 cores max on 128-core host

# Cache uncompressed source YUV bytes per worker process
_SRC_YUV_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def get_ffmpeg_bins() -> tuple[str, str]:
    conda_ffmpeg = str(Path(sys.prefix) / "bin" / "ffmpeg")
    if not Path(conda_ffmpeg).exists():
        conda_ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    vmaf_ffmpeg = str(Path.home() / ".local" / "bin" / "ffmpeg")
    if not Path(vmaf_ffmpeg).exists():
        vmaf_ffmpeg = conda_ffmpeg
    return conda_ffmpeg, vmaf_ffmpeg


def load_y4m_frames(y4m_path: str) -> tuple[np.ndarray, np.ndarray]:
    if y4m_path in _SRC_YUV_CACHE:
        return _SRC_YUV_CACHE[y4m_path]
    frames = []
    with open(y4m_path, "rb") as fp:
        _ = fp.readline()  # YUV4MPEG2 header
        while True:
            marker = fp.readline()
            if not marker:
                break
            payload = fp.read(FRAME_BYTES_I420)
            if len(payload) != FRAME_BYTES_I420:
                break
            frames.append(np.frombuffer(payload, dtype=np.uint8))
    arr = np.vstack(frames)  # (N, FRAME_BYTES_I420)
    y_arr = arr[:, :Y_BYTES].copy()
    _SRC_YUV_CACHE[y4m_path] = (arr, y_arr)
    return arr, y_arr


def parse_ivf_packets(ivf_path: Path) -> tuple[bytes, list[tuple[int, bytes]]]:
    data = ivf_path.read_bytes()
    header = data[:32]
    pkts: list[tuple[int, bytes]] = []
    pos = 32
    while pos < len(data):
        sz, pts = struct.unpack_from("<IQ", data, pos)
        pos += 12
        pkts.append((pts, data[pos : pos + sz]))
        pos += sz
    return header, pkts


def simulate_gilbert_elliott_trial(
    byte_sizes: np.ndarray,
    is_kfs: np.ndarray,
    parents: np.ndarray,
    pi: float,
    l_burst: float,
    seed_val: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate packet-level Gilbert-Elliott loss + MoQ relay RESET_STREAM pruning."""
    rng = np.random.default_rng(seed_val)
    r = 1.0 / l_burst
    p = (pi * r) / (1.0 - pi)

    n_frames = len(byte_sizes)
    n_pkts = np.maximum(1, (byte_sizes + MTU_BYTES - 1) // MTU_BYTES)
    total_pkts = int(n_pkts.sum())

    # Generate packet loss flags via 2-state Markov chain
    bad = bool(rng.random() < pi)
    u = rng.random(total_pkts)
    pkt_lost_flat = np.empty(total_pkts, dtype=bool)
    for k in range(total_pkts):
        if bad:
            pkt_lost_flat[k] = True
            if u[k] < r:
                bad = False
        else:
            pkt_lost_flat[k] = False
            if u[k] < p:
                bad = True

    frame_pkt_lost = np.empty(n_frames, dtype=bool)
    pos = 0
    for t in range(n_frames):
        c = int(n_pkts[t])
        frame_pkt_lost[t] = bool(pkt_lost_flat[pos : pos + c].any())
        pos += c

    decodable = np.empty(n_frames, dtype=bool)
    pruned = np.zeros(n_frames, dtype=bool)
    for t in range(n_frames):
        if is_kfs[t]:
            decodable[t] = not frame_pkt_lost[t]
            pruned[t] = False
        else:
            par = int(parents[t])
            if not decodable[par]:
                pruned[t] = True
                decodable[t] = False
            else:
                pruned[t] = False
                decodable[t] = not frame_pkt_lost[t]

    return decodable, pruned


def compute_trial_metrics(
    decodable: np.ndarray,
    pruned: np.ndarray,
    byte_sizes: np.ndarray,
    fps: float,
) -> dict:
    n_frames = len(decodable)
    dt_ms = 1000.0 / fps
    total_ms = n_frames * dt_ms

    # Contiguous runs of decodable == False
    freeze_150_ms = 0.0
    freeze_100_ms = 0.0
    max_freeze_ms = 0.0

    run = 0
    for ok in decodable:
        if not ok:
            run += 1
        elif run > 0:
            run_ms = run * dt_ms
            if run_ms >= 150.0 - 1e-6:
                freeze_150_ms += run_ms
                if run_ms > max_freeze_ms:
                    max_freeze_ms = run_ms
            if run_ms > 100.0 + 1e-6:
                freeze_100_ms += run_ms
            run = 0
    if run > 0:
        run_ms = run * dt_ms
        if run_ms >= 150.0 - 1e-6:
            freeze_150_ms += run_ms
            if run_ms > max_freeze_ms:
                max_freeze_ms = run_ms
        if run_ms > 100.0 + 1e-6:
            freeze_100_ms += run_ms

    total_bytes = float(byte_sizes.sum())
    saved_bytes = float(byte_sizes[pruned].sum())
    return {
        "freeze_time_pct": 100.0 * freeze_150_ms / total_ms,
        "freeze_time_100ms_pct": 100.0 * freeze_100_ms / total_ms,
        "max_freeze_ms": max_freeze_ms,
        "effective_fps": float(decodable.sum()) / (n_frames / fps),
        "relay_bytes_saved_pct": 100.0 * saved_bytes / total_bytes if total_bytes > 0 else 0.0,
        "delivered_frac": float(decodable.mean()),
    }


def decode_and_score_mask(task: dict) -> dict:
    """Physically strip pruned frames, decode with libdav1d, freeze-hold, and run libvmaf."""
    ivf_path = Path(task["ivf_path"])
    clip_path = str(task["clip_path"])
    fps_num = int(task["fps_num"])
    fps_den = int(task["fps_den"])
    mask_bits: bytes = task["mask_bits"]
    n_frames = int(task["frames"])
    ffmpeg_bin = task["ffmpeg_bin"]
    vmaf_ffmpeg = task["vmaf_ffmpeg"]

    decodable = np.unpackbits(np.frombuffer(mask_bits, dtype=np.uint8))[:n_frames].astype(bool)
    _, src_y = load_y4m_frames(clip_path)

    if not decodable.any():
        # Extreme case: all frames lost -> neutral gray freeze-hold
        recon_raw = np.full((n_frames, FRAME_BYTES_I420), 128, dtype=np.uint8)
    else:
        header, pkts = parse_ivf_packets(ivf_path)
        kept_indices = [t for t in range(n_frames) if decodable[t]]
        new_hdr = bytearray(header)
        struct.pack_into("<I", new_hdr, 24, len(kept_indices))

        PRUNE_TMP_DIR.mkdir(parents=True, exist_ok=True)
        tmp_ivf = PRUNE_TMP_DIR / f"prune_{os.getpid()}_{time.monotonic_ns()}.ivf"
        try:
            with tmp_ivf.open("wb") as fp:
                fp.write(new_hdr)
                for t in kept_indices:
                    pts, payload = pkts[t]
                    fp.write(struct.pack("<IQ", len(payload), pts))
                    fp.write(payload)

            proc_dec = subprocess.run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-v",
                    "error",
                    "-err_detect",
                    "explode",
                    "-c:v",
                    "libdav1d",
                    "-threads",
                    "2",
                    "-i",
                    str(tmp_ivf),
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stderr_txt = proc_dec.stderr.decode("utf-8", errors="replace").strip()
            if proc_dec.returncode != 0 or stderr_txt:
                raise RuntimeError(
                    f"libdav1d decode FAILED for pruned {ivf_path}: rc={proc_dec.returncode}, stderr={stderr_txt}"
                )
            dec_bytes = proc_dec.stdout
            expected_dec_bytes = len(kept_indices) * FRAME_BYTES_I420
            if len(dec_bytes) != expected_dec_bytes:
                raise AssertionError(
                    f"Decoded byte mismatch for {ivf_path}: {len(dec_bytes)} != {expected_dec_bytes}"
                )
            dec_arr = np.frombuffer(dec_bytes, dtype=np.uint8).reshape((len(kept_indices), FRAME_BYTES_I420))
        finally:
            if tmp_ivf.exists():
                tmp_ivf.unlink()

        # Exact freeze-hold display reconstruction
        recon_raw = np.empty((n_frames, FRAME_BYTES_I420), dtype=np.uint8)
        last_frame = np.full(FRAME_BYTES_I420, 128, dtype=np.uint8)
        k_pos = 0
        for t in range(n_frames):
            if decodable[t]:
                last_frame = dec_arr[k_pos]
                k_pos += 1
            recon_raw[t] = last_frame

    # Exact Y-plane PSNR in NumPy
    recon_y = recon_raw[:, :Y_BYTES].astype(np.float64)
    mse_per_frame = np.mean((recon_y - src_y.astype(np.float64)) ** 2, axis=1)
    psnr_per_frame = np.where(mse_per_frame > 0.0, 10.0 * np.log10((255.0 ** 2) / mse_per_frame), 100.0)
    psnr_y = float(np.mean(psnr_per_frame))

    # Real libvmaf via pipe
    fps_str = f"{fps_num}/{fps_den}"
    proc_vmaf = subprocess.run(
        [
            vmaf_ffmpeg,
            "-hide_banner",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s:v",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            fps_str,
            "-i",
            "pipe:0",
            "-i",
            clip_path,
            "-lavfi",
            f"[0:v]setpts=N/FRAME_RATE/TB[d];[1:v]setpts=N/FRAME_RATE/TB[r];[d][r]libvmaf=n_threads={VMAF_THREADS_PER_WORKER}",
            "-f",
            "null",
            "-",
        ],
        input=recon_raw.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr_v = proc_vmaf.stderr.decode("utf-8", errors="replace")
    if proc_vmaf.returncode != 0:
        raise RuntimeError(f"libvmaf failed for {ivf_path}: {stderr_v}")
    m_vmaf = re.search(r"VMAF score:\s*([0-9.]+)", stderr_v)
    if not m_vmaf:
        raise RuntimeError(f"Failed to parse VMAF output:\n{stderr_v}")

    return {
        "key": task["key"],
        "vmaf": float(m_vmaf.group(1)),
        "psnr_y": psnr_y,
    }


def main() -> int:
    if not RD_CSV.exists() or not MANIFEST_PATH.exists():
        raise FileNotFoundError("Run 02_prepare_clips.py and 03_encode_rd_sweep.py first.")

    df_rd = pd.read_csv(RD_CSV)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clip_meta_map = {c["clip_id"]: c for c in manifest["clips"]}
    ffmpeg_bin, vmaf_ffmpeg = get_ffmpeg_bins()

    # Preload metadata arrays for every encoded stream
    stream_meta: dict[tuple[str, str, str, int], dict] = {}
    for _, row in df_rd.iterrows():
        regime = row["regime"]
        clip_id = row["clip_id"]
        method = row["method"]
        cq = int(row["cq"])
        m_rows = [
            json.loads(line)
            for line in Path(row["meta_path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        r_info = clip_meta_map[clip_id]["regimes"][regime]
        stream_meta[(regime, clip_id, method, cq)] = {
            "byte_sizes": np.array([int(r["byte_size"]) for r in m_rows], dtype=np.int64),
            "is_kfs": np.array([bool(r["is_kf"]) for r in m_rows], dtype=bool),
            "parents": np.array([int(r["parent_frame"]) for r in m_rows], dtype=np.int64),
            "fps": float(r_info["fps"]),
            "fps_num": int(r_info["fps_num"]),
            "fps_den": int(r_info["fps_den"]),
            "frames": int(r_info["frames"]),
            "clip_path": r_info["path"],
            "ivf_path": row["ivf_path"],
            "bitrate_kbps": float(row["bitrate_kbps"]),
            "lossless_vmaf": float(row["vmaf"]),
            "lossless_psnr_y": float(row["psnr_y"]),
        }

    # 1. Run 100-seed Gilbert-Elliott burst-loss simulation for all streams & loss regimes
    print("Running 100-seed Gilbert-Elliott MoQ relay pruning simulation...")
    t0 = time.perf_counter()
    eval_rows = []
    # Store trial masks & metrics for cq=36 fanout and decoded VMAF scheduling
    trial_store: dict[tuple[str, str, str, int, str, int], tuple[np.ndarray, dict]] = {}

    for (regime, clip_id, method, cq), sm in sorted(stream_meta.items()):
        for loss_name, pi, l_burst in LOSS_REGIMES:
            l_idx = LOSS_INDEX[loss_name]
            metrics_list = []
            for seed in range(NUM_SEEDS):
                # Independent deterministic seed per (loss_regime, seed)
                seed_val = (l_idx + 1) * 1000000 + seed * 97 + hash((regime, clip_id, method, cq)) % 100000
                decodable, pruned = simulate_gilbert_elliott_trial(
                    sm["byte_sizes"], sm["is_kfs"], sm["parents"], pi, l_burst, seed_val
                )
                tm = compute_trial_metrics(decodable, pruned, sm["byte_sizes"], sm["fps"])
                metrics_list.append(tm)
                if (cq == 36 and seed < 30) or (seed < 10):
                    trial_store[(regime, clip_id, method, cq, loss_name, seed)] = (decodable, tm)

            df_t = pd.DataFrame(metrics_list)
            eval_rows.append(
                {
                    "regime": regime,
                    "clip_id": clip_id,
                    "method": method,
                    "cq": cq,
                    "loss_regime": loss_name,
                    "pi": pi,
                    "l_burst": l_burst,
                    "seeds": NUM_SEEDS,
                    "bitrate_kbps": sm["bitrate_kbps"],
                    "freeze_time_pct": round(float(df_t["freeze_time_pct"].mean()), 4),
                    "freeze_time_100ms_pct": round(float(df_t["freeze_time_100ms_pct"].mean()), 4),
                    "p95_max_freeze_ms": round(float(np.percentile(df_t["max_freeze_ms"], 95)), 2),
                    "effective_fps": round(float(df_t["effective_fps"].mean()), 3),
                    "relay_bytes_saved_pct": round(float(df_t["relay_bytes_saved_pct"].mean()), 3),
                    "delivered_frac": round(float(df_t["delivered_frac"].mean()), 4),
                }
            )

    df_eval_clips = pd.DataFrame(eval_rows)
    mean_eval = (
        df_eval_clips.groupby(["regime", "method", "cq", "loss_regime", "pi", "l_burst"], as_index=False)
        .agg(
            seeds=("seeds", "first"),
            bitrate_kbps=("bitrate_kbps", "mean"),
            freeze_time_pct=("freeze_time_pct", "mean"),
            freeze_time_100ms_pct=("freeze_time_100ms_pct", "mean"),
            p95_max_freeze_ms=("p95_max_freeze_ms", "mean"),
            effective_fps=("effective_fps", "mean"),
            relay_bytes_saved_pct=("relay_bytes_saved_pct", "mean"),
            delivered_frac=("delivered_frac", "mean"),
        )
    )
    mean_eval["clip_id"] = "MEAN"
    df_eval = pd.concat([df_eval_clips, mean_eval], ignore_index=True)
    moq_csv = KILLTEST_DIR / "moq_loss_eval.csv"
    df_eval.to_csv(moq_csv, index=False)
    print(f"Saved {moq_csv} ({len(df_eval)} rows) in {time.perf_counter() - t0:.1f}s.")

    # 2. Schedule Real Decoded Freeze-Hold Playback VMAF
    # - cq=36: 10 seeds (0..9) across loss_2pct, loss_5pct, loss_5pct_longburst
    # - cq in {28, 44, 52}: 5 seeds (0..4) across loss_2pct, loss_5pct for full 4-CQ Pareto curves
    decode_targets: list[tuple[str, str, str, int, str, int]] = []
    for (regime, clip_id, method, cq), _ in sorted(stream_meta.items()):
        if cq == 36:
            for loss_name in ("loss_2pct", "loss_5pct", "loss_5pct_longburst"):
                for seed in range(10):
                    decode_targets.append((regime, clip_id, method, cq, loss_name, seed))
        else:
            for loss_name in ("loss_2pct", "loss_5pct"):
                for seed in range(5):
                    decode_targets.append((regime, clip_id, method, cq, loss_name, seed))

    unique_tasks: dict[tuple[str, bytes], dict] = {}
    cached_scores: dict[tuple[str, bytes], tuple[float, float]] = {}

    for tup in decode_targets:
        regime, clip_id, method, cq, loss_name, seed = tup
        sm = stream_meta[(regime, clip_id, method, cq)]
        decodable, _ = trial_store[tup]
        if bool(decodable.all()):
            # Zero dropped frames -> lossless VMAF & PSNR
            continue
        mask_bits = np.packbits(decodable.astype(np.uint8)).tobytes()
        ukey = (sm["ivf_path"], mask_bits)
        if ukey not in unique_tasks:
            unique_tasks[ukey] = {
                "key": ukey,
                "ivf_path": sm["ivf_path"],
                "clip_path": sm["clip_path"],
                "fps_num": sm["fps_num"],
                "fps_den": sm["fps_den"],
                "frames": sm["frames"],
                "mask_bits": mask_bits,
                "ffmpeg_bin": ffmpeg_bin,
                "vmaf_ffmpeg": vmaf_ffmpeg,
            }

    print(
        f"Running real libdav1d + libvmaf decode for {len(unique_tasks)} unique pruned masks "
        f"(covering {len(decode_targets)} trials; {DECODE_WORKERS} workers x {VMAF_THREADS_PER_WORKER} threads)..."
    )
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        futs = [pool.submit(decode_and_score_mask, task) for task in unique_tasks.values()]
        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            cached_scores[res["key"]] = (res["vmaf"], res["psnr_y"])
            done_cnt += 1
            if done_cnt % 150 == 0 or done_cnt == len(unique_tasks):
                print(
                    f"[decode+vmaf {done_cnt}/{len(unique_tasks)}] elapsed={time.perf_counter() - t1:.1f}s "
                    f"last_vmaf={res['vmaf']:.2f}"
                )

    # Assemble decoded_loss_vmaf.csv
    trial_vmaf_rows = []
    for tup in decode_targets:
        regime, clip_id, method, cq, loss_name, seed = tup
        sm = stream_meta[(regime, clip_id, method, cq)]
        decodable, tm = trial_store[tup]
        if bool(decodable.all()):
            vmaf_val, psnr_val = sm["lossless_vmaf"], sm["lossless_psnr_y"]
        else:
            mask_bits = np.packbits(decodable.astype(np.uint8)).tobytes()
            vmaf_val, psnr_val = cached_scores[(sm["ivf_path"], mask_bits)]
        trial_vmaf_rows.append(
            {
                "regime": regime,
                "clip_id": clip_id,
                "method": method,
                "cq": cq,
                "loss_regime": loss_name,
                "seed": seed,
                "bitrate_kbps": sm["bitrate_kbps"],
                "decoded_vmaf": vmaf_val,
                "decoded_psnr_y": psnr_val,
                "freeze_time_pct": tm["freeze_time_pct"],
            }
        )

    df_dv_trials = pd.DataFrame(trial_vmaf_rows)
    df_dv_clips = (
        df_dv_trials.groupby(["regime", "clip_id", "method", "cq", "loss_regime"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            bitrate_kbps=("bitrate_kbps", "first"),
            decoded_vmaf=("decoded_vmaf", "mean"),
            decoded_vmaf_p10=("decoded_vmaf", lambda s: float(np.percentile(s, 10))),
            decoded_psnr_y=("decoded_psnr_y", "mean"),
            sample_freeze_pct=("freeze_time_pct", "mean"),
        )
    )
    df_dv_mean = (
        df_dv_clips.groupby(["regime", "method", "cq", "loss_regime"], as_index=False)
        .agg(
            n_seeds=("n_seeds", "first"),
            bitrate_kbps=("bitrate_kbps", "mean"),
            decoded_vmaf=("decoded_vmaf", "mean"),
            decoded_vmaf_p10=("decoded_vmaf_p10", "mean"),
            decoded_psnr_y=("decoded_psnr_y", "mean"),
            sample_freeze_pct=("sample_freeze_pct", "mean"),
        )
    )
    df_dv_mean["clip_id"] = "MEAN"
    df_dv = pd.concat([df_dv_clips, df_dv_mean], ignore_index=True)
    dv_csv = KILLTEST_DIR / "decoded_loss_vmaf.csv"
    df_dv.to_csv(dv_csv, index=False)
    print(f"Saved {dv_csv} ({len(df_dv)} rows).")

    # 3. 100-Viewer Heterogeneous MoQ Fan-Out (50 @ 0%, 30 @ 2%, 20 @ 5%) at cq=36
    fanout_clip_rows = []
    for (regime, clip_id, method, cq), sm in sorted(stream_meta.items()):
        if cq != 36:
            continue
        viewer_freezes = []
        viewer_max_freezes = []
        saved_pcts = []
        # 50 clean viewers
        for _ in range(50):
            viewer_freezes.append(0.0)
            viewer_max_freezes.append(0.0)
            saved_pcts.append(0.0)
        # 30 @ loss_2pct (seeds 0..29)
        for seed in range(30):
            _, tm = trial_store[(regime, clip_id, method, 36, "loss_2pct", seed)]
            viewer_freezes.append(tm["freeze_time_pct"])
            viewer_max_freezes.append(tm["max_freeze_ms"])
            saved_pcts.append(tm["relay_bytes_saved_pct"])
        # 20 @ loss_5pct (seeds 0..19)
        for seed in range(20):
            _, tm = trial_store[(regime, clip_id, method, 36, "loss_5pct", seed)]
            viewer_freezes.append(tm["freeze_time_pct"])
            viewer_max_freezes.append(tm["max_freeze_ms"])
            saved_pcts.append(tm["relay_bytes_saved_pct"])

        vmaf_2 = float(
            df_dv_clips[
                (df_dv_clips["regime"] == regime)
                & (df_dv_clips["clip_id"] == clip_id)
                & (df_dv_clips["method"] == method)
                & (df_dv_clips["cq"] == 36)
                & (df_dv_clips["loss_regime"] == "loss_2pct")
            ]["decoded_vmaf"].iloc[0]
        )
        vmaf_5 = float(
            df_dv_clips[
                (df_dv_clips["regime"] == regime)
                & (df_dv_clips["clip_id"] == clip_id)
                & (df_dv_clips["method"] == method)
                & (df_dv_clips["cq"] == 36)
                & (df_dv_clips["loss_regime"] == "loss_5pct")
            ]["decoded_vmaf"].iloc[0]
        )
        fleet_vmaf = 0.50 * sm["lossless_vmaf"] + 0.30 * vmaf_2 + 0.20 * vmaf_5

        pub_kbps = sm["bitrate_kbps"]
        naive_mbps = 100.0 * pub_kbps / 1000.0
        pruned_mbps = sum((1.0 - s / 100.0) * pub_kbps for s in saved_pcts) / 1000.0
        egress_saved = 100.0 * (1.0 - pruned_mbps / naive_mbps) if naive_mbps > 0 else 0.0

        fanout_clip_rows.append(
            {
                "regime": regime,
                "clip_id": clip_id,
                "method": method,
                "cq": 36,
                "publisher_bitrate_kbps": round(pub_kbps, 2),
                "naive_relay_egress_mbps": round(naive_mbps, 2),
                "pruned_relay_egress_mbps": round(pruned_mbps, 2),
                "relay_egress_saved_pct": round(egress_saved, 2),
                "fleet_mean_freeze_pct": round(float(np.mean(viewer_freezes)), 3),
                "p95_viewer_freeze_pct": round(float(np.percentile(viewer_freezes, 95)), 3),
                "p95_viewer_max_freeze_ms": round(float(np.percentile(viewer_max_freezes, 95)), 1),
                "fleet_mean_vmaf": round(fleet_vmaf, 3),
                "tail_5pct_cohort_vmaf": round(vmaf_5, 3),
            }
        )

    df_fan_clips = pd.DataFrame(fanout_clip_rows)
    df_fan_mean = (
        df_fan_clips.groupby(["regime", "method", "cq"], as_index=False)
        .agg(
            publisher_bitrate_kbps=("publisher_bitrate_kbps", "mean"),
            naive_relay_egress_mbps=("naive_relay_egress_mbps", "mean"),
            pruned_relay_egress_mbps=("pruned_relay_egress_mbps", "mean"),
            relay_egress_saved_pct=("relay_egress_saved_pct", "mean"),
            fleet_mean_freeze_pct=("fleet_mean_freeze_pct", "mean"),
            p95_viewer_freeze_pct=("p95_viewer_freeze_pct", "mean"),
            p95_viewer_max_freeze_ms=("p95_viewer_max_freeze_ms", "mean"),
            fleet_mean_vmaf=("fleet_mean_vmaf", "mean"),
            tail_5pct_cohort_vmaf=("tail_5pct_cohort_vmaf", "mean"),
        )
    )
    df_fan_mean["clip_id"] = "MEAN"
    df_fan = pd.concat([df_fan_clips, df_fan_mean], ignore_index=True)
    fan_csv = KILLTEST_DIR / "fanout_summary.csv"
    df_fan.to_csv(fan_csv, index=False)
    print(f"Saved {fan_csv} ({len(df_fan)} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
