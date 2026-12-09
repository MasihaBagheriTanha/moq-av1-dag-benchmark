#!/usr/bin/env python3
"""
Multi-topology real libaom RD sweep across 5 clips, 2 framerate regimes (30fps, 60fps),
and 4 CQ levels {28, 36, 44, 52}.
Computes bitrate, enc_fps, PSNR-Y, SSIM-Y, and VMAF (via /home/stud/masiha/.local/bin/ffmpeg),
and exact PCHIP Bjøntegaard-Delta Rate (BD-Rate %).
Writes:
  - outputs/killtest/rd_points.csv
  - outputs/killtest/bdrate_lossless.csv
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


REPO_ROOT = Path(__file__).resolve().parent.parent
ENC_BIN = REPO_ROOT / "build" / "aom_dag_enc"
MANIFEST_PATH = REPO_ROOT / "data" / "clips" / "manifest.json"
BITSTREAM_ROOT = REPO_ROOT / "outputs" / "bitstreams"
DECODED_ROOT = REPO_ROOT / "outputs" / "decoded"
KILLTEST_DIR = REPO_ROOT / "outputs" / "killtest"

CQS = [28, 36, 44, 52]
CPU_USED = 8
THREADS_PER_JOB = 8
MAX_WORKERS = 8  # 8 * 8 = 64 cores max on 128-core host

REGIME_METHODS = {
    "30fps": [
        ("ippp_g60", "ippp", 60),
        ("ippp_g30", "ippp", 30),
        ("ippp_g15", "ippp", 15),
        ("svc_l1t2_g60", "svc_l1t2", 60),
        ("dual_dag_g60", "dual_dag", 60),
        ("tri_dag_g60", "tri_dag", 60),
    ],
    "60fps": [
        ("ippp_g120", "ippp", 120),
        ("ippp_g60", "ippp", 60),
        ("svc_l1t2_g120", "svc_l1t2", 120),
        ("dual_dag_g120", "dual_dag", 120),
        ("tri_dag_g120", "tri_dag", 120),
    ],
}

WIDTH = 1280
HEIGHT = 720
FRAME_BYTES_I420 = WIDTH * HEIGHT * 3 // 2


def get_ffmpeg_bins() -> tuple[str, str]:
    conda_ffmpeg = str(Path(sys.prefix) / "bin" / "ffmpeg")
    if not Path(conda_ffmpeg).exists():
        conda_ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    vmaf_ffmpeg = str(Path.home() / ".local" / "bin" / "ffmpeg")
    if not Path(vmaf_ffmpeg).exists():
        vmaf_ffmpeg = conda_ffmpeg
    return conda_ffmpeg, vmaf_ffmpeg


def run_checked(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (exit={proc.returncode}):\n{' '.join(cmd)}\n{proc.stderr}")
    return proc


def run_one_job(job: dict) -> dict:
    regime = job["regime"]
    clip_id = job["clip_id"]
    category = job["category"]
    clip_path = Path(job["clip_path"])
    fps = float(job["fps"])
    fps_num = int(job["fps_num"])
    fps_den = int(job["fps_den"])
    frames = int(job["frames"])
    method = job["method"]
    topology = job["topology"]
    gop = int(job["gop"])
    cq = int(job["cq"])
    ffmpeg_bin = job["ffmpeg_bin"]
    vmaf_ffmpeg = job["vmaf_ffmpeg"]

    ivf_path = BITSTREAM_ROOT / regime / clip_id / f"{method}_cq{cq}.ivf"
    meta_path = BITSTREAM_ROOT / regime / clip_id / f"{method}_cq{cq}.jsonl"
    tmp_yuv = DECODED_ROOT / f"tmp_{regime}_{clip_id}_{method}_cq{cq}_{os.getpid()}.yuv"

    ivf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_yuv.parent.mkdir(parents=True, exist_ok=True)

    try:
        t0 = time.perf_counter()
        run_checked(
            [
                str(ENC_BIN),
                "--input",
                str(clip_path),
                "--output",
                str(ivf_path),
                "--meta",
                str(meta_path),
                "--topology",
                topology,
                "--gop",
                str(gop),
                "--cq",
                str(cq),
                "--cpu-used",
                str(CPU_USED),
                "--threads",
                str(THREADS_PER_JOB),
            ],
            f"encode {regime}/{clip_id}/{method}/cq{cq}",
        )
        elapsed_s = time.perf_counter() - t0

        meta_rows = [
            json.loads(line)
            for line in meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(meta_rows) != frames:
            raise AssertionError(
                f"{regime}/{clip_id}/{method}_cq{cq}: meta rows {len(meta_rows)} != {frames}"
            )
        total_obu_bytes = sum(int(r["byte_size"]) for r in meta_rows)
        bitrate_kbps = (total_obu_bytes * 8.0) / (frames / fps) / 1000.0
        enc_fps = frames / elapsed_s

        # Decode with libdav1d and strict error detection
        proc_dec = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-v",
                "error",
                "-err_detect",
                "explode",
                "-c:v",
                "libdav1d",
                "-threads",
                str(THREADS_PER_JOB),
                "-i",
                str(ivf_path),
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                str(tmp_yuv),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc_dec.returncode != 0 or proc_dec.stderr.strip():
            raise RuntimeError(
                f"libdav1d decode error for {ivf_path}: rc={proc_dec.returncode}, stderr={proc_dec.stderr}"
            )
        expected_bytes = frames * FRAME_BYTES_I420
        actual_bytes = tmp_yuv.stat().st_size
        if actual_bytes != expected_bytes:
            raise AssertionError(
                f"Decoded size mismatch for {ivf_path}: {actual_bytes} != {expected_bytes}"
            )

        fps_str = f"{fps_num}/{fps_den}"
        # PSNR
        proc_p = run_checked(
            [
                ffmpeg_bin,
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
                str(tmp_yuv),
                "-i",
                str(clip_path),
                "-lavfi",
                "[0:v]setpts=N/FRAME_RATE/TB[d];[1:v]setpts=N/FRAME_RATE/TB[r];[d][r]psnr",
                "-f",
                "null",
                "-",
            ],
            f"psnr {regime}/{clip_id}/{method}/cq{cq}",
        )
        m_psnr = re.search(
            r"PSNR\s+y:([0-9.]+)\s+u:([0-9.]+)\s+v:([0-9.]+)\s+average:([0-9.]+)",
            proc_p.stderr,
        )
        if not m_psnr:
            raise RuntimeError(f"Failed to parse PSNR: {proc_p.stderr}")

        # SSIM
        proc_s = run_checked(
            [
                ffmpeg_bin,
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
                str(tmp_yuv),
                "-i",
                str(clip_path),
                "-lavfi",
                "[0:v]setpts=N/FRAME_RATE/TB[d];[1:v]setpts=N/FRAME_RATE/TB[r];[d][r]ssim",
                "-f",
                "null",
                "-",
            ],
            f"ssim {regime}/{clip_id}/{method}/cq{cq}",
        )
        m_ssim = re.search(r"SSIM\s+Y:([0-9.]+)\s+.*All:([0-9.]+)", proc_s.stderr)
        if not m_ssim:
            raise RuntimeError(f"Failed to parse SSIM: {proc_s.stderr}")

        # VMAF
        proc_v = run_checked(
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
                str(tmp_yuv),
                "-i",
                str(clip_path),
                "-lavfi",
                f"[0:v]setpts=N/FRAME_RATE/TB[d];[1:v]setpts=N/FRAME_RATE/TB[r];[d][r]libvmaf=n_threads={THREADS_PER_JOB}",
                "-f",
                "null",
                "-",
            ],
            f"vmaf {regime}/{clip_id}/{method}/cq{cq}",
        )
        m_vmaf = re.search(r"VMAF score:\s*([0-9.]+)", proc_v.stderr)
        if not m_vmaf:
            raise RuntimeError(f"Failed to parse VMAF: {proc_v.stderr}")

        return {
            "regime": regime,
            "clip_id": clip_id,
            "category": category,
            "fps": round(fps, 3),
            "frames": frames,
            "method": method,
            "topology": topology,
            "gop": gop,
            "cq": cq,
            "bitrate_kbps": round(bitrate_kbps, 4),
            "total_obu_bytes": total_obu_bytes,
            "encode_time_s": round(elapsed_s, 4),
            "enc_fps": round(enc_fps, 2),
            "psnr_y": float(m_psnr.group(1)),
            "psnr_avg": float(m_psnr.group(4)),
            "ssim_y": float(m_ssim.group(1)),
            "ssim_all": float(m_ssim.group(2)),
            "vmaf": float(m_vmaf.group(1)),
            "ivf_path": str(ivf_path),
            "meta_path": str(meta_path),
        }
    finally:
        if tmp_yuv.exists():
            tmp_yuv.unlink()


def compute_bdrate(
    rate_ref: np.ndarray,
    qual_ref: np.ndarray,
    rate_test: np.ndarray,
    qual_test: np.ndarray,
) -> float:
    """Exact PCHIP Bjøntegaard-Delta Rate (%) on log-bitrate over overlapping quality."""
    idx_r = np.argsort(qual_ref)
    qr = np.asarray(qual_ref[idx_r], dtype=float)
    lr = np.log(np.asarray(rate_ref[idx_r], dtype=float))

    idx_t = np.argsort(qual_test)
    qt = np.asarray(qual_test[idx_t], dtype=float)
    lt = np.log(np.asarray(rate_test[idx_t], dtype=float))

    # Deduplicate/enforce strictly increasing quality for PCHIP stability
    qr_u, idx_ru = np.unique(qr, return_index=True)
    lr_u = lr[idx_ru]
    qt_u, idx_tu = np.unique(qt, return_index=True)
    lt_u = lt[idx_tu]

    if len(qr_u) < 2 or len(qt_u) < 2:
        return float("nan")

    q_min = max(float(qr_u.min()), float(qt_u.min()))
    q_max = min(float(qr_u.max()), float(qt_u.max()))
    if q_max <= q_min:
        return float("nan")

    pchip_r = PchipInterpolator(qr_u, lr_u)
    pchip_t = PchipInterpolator(qt_u, lt_u)
    avg_diff = (pchip_t.integrate(q_min, q_max) - pchip_r.integrate(q_min, q_max)) / (q_max - q_min)
    return float((np.exp(avg_diff) - 1.0) * 100.0)


def build_bdrate_table(df: pd.DataFrame) -> pd.DataFrame:
    anchors = {
        "30fps": {
            "vs_ippp_2s": "ippp_g60",
            "vs_svc_l1t2": "svc_l1t2_g60",
            "vs_ippp_1s": "ippp_g30",
        },
        "60fps": {
            "vs_ippp_2s": "ippp_g120",
            "vs_svc_l1t2": "svc_l1t2_g120",
            "vs_ippp_1s": "ippp_g60",
        },
    }

    rows = []
    for regime, methods_spec in REGIME_METHODS.items():
        sub_reg = df[df["regime"] == regime]
        clips = sorted(sub_reg["clip_id"].unique())
        reg_anchors = anchors[regime]

        for method, topology, gop in methods_spec:
            for anchor_label, anchor_method in reg_anchors.items():
                clip_vmaf_bds = []
                clip_psnr_bds = []
                for clip_id in clips:
                    df_ref = sub_reg[(sub_reg["clip_id"] == clip_id) & (sub_reg["method"] == anchor_method)]
                    df_tst = sub_reg[(sub_reg["clip_id"] == clip_id) & (sub_reg["method"] == method)]
                    if method == anchor_method:
                        bd_v, bd_p = 0.0, 0.0
                    else:
                        bd_v = compute_bdrate(
                            df_ref["bitrate_kbps"].to_numpy(),
                            df_ref["vmaf"].to_numpy(),
                            df_tst["bitrate_kbps"].to_numpy(),
                            df_tst["vmaf"].to_numpy(),
                        )
                        bd_p = compute_bdrate(
                            df_ref["bitrate_kbps"].to_numpy(),
                            df_ref["psnr_y"].to_numpy(),
                            df_tst["bitrate_kbps"].to_numpy(),
                            df_tst["psnr_y"].to_numpy(),
                        )
                    clip_vmaf_bds.append(bd_v)
                    clip_psnr_bds.append(bd_p)
                    rows.append(
                        {
                            "regime": regime,
                            "clip_id": clip_id,
                            "method": method,
                            "topology": topology,
                            "gop": gop,
                            "anchor": anchor_label,
                            "anchor_method": anchor_method,
                            "bdrate_vmaf_pct": round(bd_v, 4),
                            "bdrate_psnr_y_pct": round(bd_p, 4),
                        }
                    )
                rows.append(
                    {
                        "regime": regime,
                        "clip_id": "MEAN",
                        "method": method,
                        "topology": topology,
                        "gop": gop,
                        "anchor": anchor_label,
                        "anchor_method": anchor_method,
                        "bdrate_vmaf_pct": round(float(np.nanmean(clip_vmaf_bds)), 4),
                        "bdrate_psnr_y_pct": round(float(np.nanmean(clip_psnr_bds)), 4),
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    if not ENC_BIN.exists():
        raise FileNotFoundError(f"Encoder binary missing: {ENC_BIN}")
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Clip manifest missing: {MANIFEST_PATH}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ffmpeg_bin, vmaf_ffmpeg = get_ffmpeg_bins()

    jobs = []
    for clip in manifest["clips"]:
        for regime, methods_spec in REGIME_METHODS.items():
            r_info = clip["regimes"][regime]
            for method, topology, gop in methods_spec:
                for cq in CQS:
                    jobs.append(
                        {
                            "regime": regime,
                            "clip_id": clip["clip_id"],
                            "category": clip["category"],
                            "clip_path": r_info["path"],
                            "fps": r_info["fps"],
                            "fps_num": r_info["fps_num"],
                            "fps_den": r_info["fps_den"],
                            "frames": r_info["frames"],
                            "method": method,
                            "topology": topology,
                            "gop": gop,
                            "cq": cq,
                            "ffmpeg_bin": ffmpeg_bin,
                            "vmaf_ffmpeg": vmaf_ffmpeg,
                        }
                    )

    print(f"Launching {len(jobs)} RD encode+decode+VMAF jobs (workers={MAX_WORKERS}, threads/job={THREADS_PER_JOB})...")
    t_start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(run_one_job, j) for j in jobs]
        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(jobs):
                print(
                    f"[{done_cnt}/{len(jobs)}] elapsed={time.perf_counter() - t_start:.1f}s "
                    f"last={res['regime']}/{res['clip_id']}/{res['method']}_cq{res['cq']} "
                    f"({res['bitrate_kbps']:.1f} kbps, VMAF={res['vmaf']:.2f})"
                )

    df_rd = pd.DataFrame(results).sort_values(["regime", "clip_id", "method", "cq"]).reset_index(drop=True)
    KILLTEST_DIR.mkdir(parents=True, exist_ok=True)
    rd_csv = KILLTEST_DIR / "rd_points.csv"
    df_rd.to_csv(rd_csv, index=False)

    df_bd = build_bdrate_table(df_rd)
    bd_csv = KILLTEST_DIR / "bdrate_lossless.csv"
    df_bd.to_csv(bd_csv, index=False)

    print(f"Saved {rd_csv} ({len(df_rd)} rows) and {bd_csv} ({len(df_bd)} rows).")
    print("\n=== MEAN Lossless BD-Rate vs ippp_2s ===")
    print(df_bd[(df_bd["clip_id"] == "MEAN") & (df_bd["anchor"] == "vs_ippp_2s")].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
