#!/usr/bin/env python3
"""
End-to-end smoke test for aom_dag_enc:
1. Generates deterministic 120-frame 1280x720 Y4M clip.
2. Encodes ippp, svc_l1t2, dual_dag, tri_dag (plus quad_dag sanity & CQ check).
3. Verifies lossless decode, RD metrics (bitrate, fps, PSNR, SSIM, VMAF), and metadata invariants.
4. Proves physical IVF branch-pruning yields 100% decodable streams with max_abs_diff == 0.
Writes outputs/smoke/smoke_report.json.
"""

import json
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
ENC_BIN = REPO_ROOT / "build" / "aom_dag_enc"
DATA_DIR = REPO_ROOT / "data"
BITSTREAM_DIR = REPO_ROOT / "outputs" / "bitstreams"
DECODED_DIR = REPO_ROOT / "outputs" / "decoded"
REPORT_PATH = REPO_ROOT / "outputs" / "smoke" / "smoke_report.json"

WIDTH = 1280
HEIGHT = 720
FPS = 30
NUM_FRAMES = 120
GOP = 60
CQ = 36
CPU_USED = 8
THREADS = 16
FRAME_BYTES_I420 = WIDTH * HEIGHT * 3 // 2


def find_ffmpeg_bins() -> tuple[str, str | None]:
    conda_ffmpeg = str(Path(sys.prefix) / "bin" / "ffmpeg")
    if not Path(conda_ffmpeg).exists():
        conda_ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    vmaf_ffmpeg = None
    for candidate in [conda_ffmpeg, str(Path.home() / ".local" / "bin" / "ffmpeg")]:
        if not Path(candidate).exists() and shutil.which(candidate) is None:
            continue
        proc = subprocess.run(
            [candidate, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if any(
            line.split()[1] == "libvmaf"
            for line in proc.stdout.splitlines()
            if len(line.split()) >= 2
        ):
            vmaf_ffmpeg = candidate
            break

    return conda_ffmpeg, vmaf_ffmpeg


def run_checked(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{desc} failed (exit={proc.returncode}):\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def generate_smoke_y4m(ffmpeg_bin: str, out_y4m: Path) -> None:
    out_y4m.parent.mkdir(parents=True, exist_ok=True)
    if out_y4m.exists() and out_y4m.stat().st_size > 0:
        return
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}:duration={NUM_FRAMES / FPS:.3f}",
        "-frames:v",
        str(NUM_FRAMES),
        "-pix_fmt",
        "yuv420p",
        str(out_y4m),
    ]
    run_checked(cmd, "generate smoke Y4M")


def parse_ivf(ivf_path: Path) -> tuple[bytes, list[tuple[int, int, bytes]]]:
    data = ivf_path.read_bytes()
    if len(data) < 32 or data[:4] != b"DKIF" or data[8:12] != b"AV01":
        raise ValueError(f"Invalid AV1 IVF header in {ivf_path}")
    header = data[:32]
    frames: list[tuple[int, int, bytes]] = []
    pos = 32
    idx = 0
    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError(f"Truncated IVF frame header at offset {pos}")
        sz, pts = struct.unpack_from("<IQ", data, pos)
        pos += 12
        if pos + sz > len(data):
            raise ValueError(f"Truncated IVF frame payload at offset {pos}")
        payload = data[pos : pos + sz]
        pos += sz
        frames.append((idx, pts, payload))
        idx += 1
    return header, frames


def write_pruned_ivf(
    header: bytes,
    frames: list[tuple[int, int, bytes]],
    drop_indices: set[int],
    out_path: Path,
) -> list[int]:
    kept = [(idx, pts, payload) for (idx, pts, payload) in frames if idx not in drop_indices]
    new_header = bytearray(header)
    struct.pack_into("<I", new_header, 24, len(kept))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(new_header)
        for _, pts, payload in kept:
            fp.write(struct.pack("<IQ", len(payload), pts))
            fp.write(payload)
    return [idx for (idx, _, _) in kept]


def decode_ivf_to_raw(
    ffmpeg_bin: str, ivf_path: Path, out_yuv: Path | None = None
) -> tuple[int, str, np.ndarray]:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-v",
        "error",
        "-err_detect",
        "explode",
        "-c:v",
        "libdav1d",
        "-i",
        str(ivf_path),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        str(out_yuv) if out_yuv is not None else "-",
    ]
    if out_yuv is not None:
        out_yuv.parent.mkdir(parents=True, exist_ok=True)
        cmd.insert(1, "-y")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        raw_bytes = out_yuv.read_bytes() if out_yuv.exists() else b""
    else:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
        raw_bytes = proc.stdout

    if len(raw_bytes) % FRAME_BYTES_I420 != 0:
        return proc.returncode, stderr_txt, np.empty((0, FRAME_BYTES_I420), dtype=np.uint8)
    n_decoded = len(raw_bytes) // FRAME_BYTES_I420
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((n_decoded, FRAME_BYTES_I420))
    return proc.returncode, stderr_txt, arr


def compute_rd_metrics(
    ffmpeg_bin: str,
    vmaf_ffmpeg: str | None,
    ref_y4m: Path,
    dist_yuv: Path,
) -> dict:
    cmd_psnr = [
        ffmpeg_bin,
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        str(dist_yuv),
        "-i",
        str(ref_y4m),
        "-lavfi",
        "psnr",
        "-f",
        "null",
        "-",
    ]
    proc_p = run_checked(cmd_psnr, "compute PSNR")
    m_psnr = re.search(r"PSNR\s+y:([0-9.]+)\s+u:([0-9.]+)\s+v:([0-9.]+)\s+average:([0-9.]+)", proc_p.stderr)
    if not m_psnr:
        raise RuntimeError(f"Could not parse PSNR output:\n{proc_p.stderr}")

    cmd_ssim = [
        ffmpeg_bin,
        "-hide_banner",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        str(dist_yuv),
        "-i",
        str(ref_y4m),
        "-lavfi",
        "ssim",
        "-f",
        "null",
        "-",
    ]
    proc_s = run_checked(cmd_ssim, "compute SSIM")
    m_ssim = re.search(r"SSIM\s+Y:([0-9.]+)\s+.*All:([0-9.]+)", proc_s.stderr)
    if not m_ssim:
        raise RuntimeError(f"Could not parse SSIM output:\n{proc_s.stderr}")

    vmaf_score = None
    vmaf_tool = None
    if vmaf_ffmpeg is not None:
        cmd_vmaf = [
            vmaf_ffmpeg,
            "-hide_banner",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s:v",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            str(dist_yuv),
            "-i",
            str(ref_y4m),
            "-lavfi",
            f"libvmaf=n_threads={min(16, THREADS)}",
            "-f",
            "null",
            "-",
        ]
        proc_v = run_checked(cmd_vmaf, "compute VMAF")
        m_vmaf = re.search(r"VMAF score:\s*([0-9.]+)", proc_v.stderr)
        if m_vmaf:
            vmaf_score = float(m_vmaf.group(1))
            vmaf_tool = vmaf_ffmpeg

    return {
        "psnr_y_db": float(m_psnr.group(1)),
        "psnr_u_db": float(m_psnr.group(2)),
        "psnr_v_db": float(m_psnr.group(3)),
        "psnr_avg_db": float(m_psnr.group(4)),
        "ssim_y": float(m_ssim.group(1)),
        "ssim_all": float(m_ssim.group(2)),
        "vmaf": vmaf_score,
        "vmaf_ffmpeg": vmaf_tool,
    }


def validate_metadata(meta_path: Path, topology: str) -> list[dict]:
    rows = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != NUM_FRAMES:
        raise AssertionError(f"{topology}: expected {NUM_FRAMES} metadata rows, got {len(rows)}")
    for idx, row in enumerate(rows):
        assert row["frame_idx"] == idx, f"{topology}: frame_idx mismatch at {idx}"
        assert row["gop_id"] == idx // GOP
        assert row["pos_in_gop"] == idx % GOP
        assert row["pts"] == idx
        assert row["byte_size"] > 0
        expected_kf = (idx % GOP) == 0
        assert row["is_kf"] is expected_kf
    return rows


def run_pruning_check(
    name: str,
    ffmpeg_bin: str,
    header: bytes,
    frames: list[tuple[int, int, bytes]],
    ref_yuv: np.ndarray,
    drop_indices: set[int],
    check_indices: list[int],
    pruned_ivf_path: Path,
    expect_clean_decode: bool,
) -> dict:
    kept_indices = write_pruned_ivf(header, frames, drop_indices, pruned_ivf_path)
    rc, stderr_txt, dec_arr = decode_ivf_to_raw(ffmpeg_bin, pruned_ivf_path, out_yuv=None)

    idx_to_pos = {orig_idx: pos for pos, orig_idx in enumerate(kept_indices)}
    max_abs_diff_all = None
    max_abs_diff_target = None

    if dec_arr.shape[0] == len(kept_indices) and dec_arr.shape[0] > 0:
        diffs_all = [
            int(np.max(np.abs(dec_arr[pos].astype(np.int16) - ref_yuv[orig_idx].astype(np.int16))))
            for pos, orig_idx in enumerate(kept_indices)
        ]
        max_abs_diff_all = max(diffs_all)
        diffs_target = [
            int(
                np.max(
                    np.abs(
                        dec_arr[idx_to_pos[orig_idx]].astype(np.int16)
                        - ref_yuv[orig_idx].astype(np.int16)
                    )
                )
            )
            for orig_idx in check_indices
            if orig_idx in idx_to_pos
        ]
        max_abs_diff_target = max(diffs_target) if diffs_target else None

    if expect_clean_decode:
        passed = (
            rc == 0
            and stderr_txt == ""
            and dec_arr.shape[0] == len(kept_indices)
            and max_abs_diff_all == 0
            and max_abs_diff_target == 0
        )
    else:
        # Negative control: breaking a base reference frame must either fail decode, emit error, or corrupt pixels
        broken = (
            rc != 0
            or stderr_txt != ""
            or dec_arr.shape[0] != len(kept_indices)
            or (max_abs_diff_target is not None and max_abs_diff_target > 0)
        )
        passed = broken

    result = {
        "name": name,
        "expect_clean_decode": expect_clean_decode,
        "passed": passed,
        "dropped_count": len(drop_indices),
        "expected_surviving_frames": len(kept_indices),
        "decoded_frames": int(dec_arr.shape[0]),
        "decoder_exit_code": rc,
        "decoder_stderr": stderr_txt,
        "max_abs_diff_all_surviving": max_abs_diff_all,
        "max_abs_diff_target_branch": max_abs_diff_target,
        "target_branch_frame_count": len(check_indices),
    }
    if not passed:
        raise AssertionError(f"Pruning check '{name}' FAILED: {json.dumps(result, indent=2)}")
    return result


def main() -> int:
    if not ENC_BIN.exists():
        raise FileNotFoundError(f"Encoder binary missing: {ENC_BIN} (run make first)")

    ffmpeg_bin, vmaf_ffmpeg = find_ffmpeg_bins()
    smoke_y4m = DATA_DIR / f"smoke_{WIDTH}x{HEIGHT}_{NUM_FRAMES}f.y4m"
    generate_smoke_y4m(ffmpeg_bin, smoke_y4m)

    BITSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    DECODED_DIR.mkdir(parents=True, exist_ok=True)

    primary_topos = ["ippp", "svc_l1t2", "dual_dag", "tri_dag"]
    all_topos = primary_topos + ["quad_dag"]

    encode_results: dict[str, dict] = {}
    parsed_streams: dict[str, tuple[bytes, list[tuple[int, int, bytes]], np.ndarray]] = {}

    for topo in all_topos:
        ivf_path = BITSTREAM_DIR / f"smoke_{topo}.ivf"
        meta_path = BITSTREAM_DIR / f"smoke_{topo}.jsonl"
        dec_yuv = DECODED_DIR / f"smoke_{topo}.yuv"

        t0 = time.perf_counter()
        run_checked(
            [
                str(ENC_BIN),
                "--input",
                str(smoke_y4m),
                "--output",
                str(ivf_path),
                "--meta",
                str(meta_path),
                "--topology",
                topo,
                "--gop",
                str(GOP),
                "--cq",
                str(CQ),
                "--cpu-used",
                str(CPU_USED),
                "--threads",
                str(THREADS),
            ],
            f"encode {topo}",
        )
        elapsed_s = time.perf_counter() - t0

        meta_rows = validate_metadata(meta_path, topo)
        header, ivf_frames = parse_ivf(ivf_path)
        assert len(ivf_frames) == NUM_FRAMES, f"{topo}: IVF frame count {len(ivf_frames)} != {NUM_FRAMES}"

        rc, stderr_txt, dec_arr = decode_ivf_to_raw(ffmpeg_bin, ivf_path, out_yuv=dec_yuv)
        assert rc == 0, f"{topo}: lossless decode exited {rc}: {stderr_txt}"
        assert stderr_txt == "", f"{topo}: lossless decode stderr not empty: {stderr_txt}"
        assert dec_arr.shape[0] == NUM_FRAMES, f"{topo}: decoded {dec_arr.shape[0]} != {NUM_FRAMES}"

        total_bytes = sum(r["byte_size"] for r in meta_rows)
        bitrate_kbps = (total_bytes * 8.0) / (NUM_FRAMES / FPS) / 1000.0
        enc_fps = NUM_FRAMES / elapsed_s

        rd = compute_rd_metrics(ffmpeg_bin, vmaf_ffmpeg, smoke_y4m, dec_yuv)
        encode_results[topo] = {
            "primary": topo in primary_topos,
            "frames": NUM_FRAMES,
            "gop": GOP,
            "cq": CQ,
            "cpu_used": CPU_USED,
            "threads": THREADS,
            "total_obu_bytes": total_bytes,
            "ivf_file_bytes": ivf_path.stat().st_size,
            "bitrate_kbps": round(bitrate_kbps, 3),
            "encode_time_s": round(elapsed_s, 3),
            "encode_fps": round(enc_fps, 2),
            **rd,
        }
        parsed_streams[topo] = (header, ivf_frames, dec_arr)

    # Quick CQ responsiveness verification (ensure AOM_Q + AOME_SET_CQ_LEVEL responds to CQ)
    cq_check = {}
    for test_cq in (28, 44):
        ivf_cq = BITSTREAM_DIR / f"smoke_dual_dag_cq{test_cq}.ivf"
        meta_cq = BITSTREAM_DIR / f"smoke_dual_dag_cq{test_cq}.jsonl"
        run_checked(
            [
                str(ENC_BIN),
                "--input",
                str(smoke_y4m),
                "--output",
                str(ivf_cq),
                "--meta",
                str(meta_cq),
                "--topology",
                "dual_dag",
                "--gop",
                str(GOP),
                "--cq",
                str(test_cq),
                "--cpu-used",
                str(CPU_USED),
                "--threads",
                str(THREADS),
            ],
            f"encode dual_dag cq={test_cq}",
        )
        cq_check[str(test_cq)] = {
            "bitrate_kbps": round(
                (ivf_cq.stat().st_size * 8.0) / (NUM_FRAMES / FPS) / 1000.0, 3
            )
        }
    assert cq_check["28"]["bitrate_kbps"] > encode_results["dual_dag"]["bitrate_kbps"] > cq_check["44"]["bitrate_kbps"], (
        f"CQ responsiveness check failed: {cq_check}, cq36={encode_results['dual_dag']['bitrate_kbps']}"
    )

    # Physical IVF branch-pruning proofs
    pruning_checks: list[dict] = []

    dual_hdr, dual_frames, dual_ref = parsed_streams["dual_dag"]
    # 2A: dual_dag drop Branch A from t=11..59 (odd frames: 11, 13, ..., 59 -> 25 frames dropped, 95 surviving)
    drop_2a = set(range(11, 60, 2))
    target_2a = list(range(12, 60, 2))
    pruning_checks.append(
        run_pruning_check(
            name="dual_dag_drop_branch_a_verify_branch_b",
            ffmpeg_bin=ffmpeg_bin,
            header=dual_hdr,
            frames=dual_frames,
            ref_yuv=dual_ref,
            drop_indices=drop_2a,
            check_indices=target_2a,
            pruned_ivf_path=BITSTREAM_DIR / "pruned_dual_drop_a.ivf",
            expect_clean_decode=True,
        )
    )

    # 2B: dual_dag drop Branch B from t=12..58 (even frames: 12, 14, ..., 58 -> 24 frames dropped, 96 surviving)
    drop_2b = set(range(12, 60, 2))
    target_2b = list(range(13, 60, 2))
    pruning_checks.append(
        run_pruning_check(
            name="dual_dag_drop_branch_b_verify_branch_a",
            ffmpeg_bin=ffmpeg_bin,
            header=dual_hdr,
            frames=dual_frames,
            ref_yuv=dual_ref,
            drop_indices=drop_2b,
            check_indices=target_2b,
            pruned_ivf_path=BITSTREAM_DIR / "pruned_dual_drop_b.ivf",
            expect_clean_decode=True,
        )
    )

    # 2C: tri_dag drop BOTH Branch A and Branch B from t=11..59 -> verify Branch C (t=12, 15, ..., 57) bit-exact
    tri_hdr, tri_frames, tri_ref = parsed_streams["tri_dag"]
    drop_2c = {t for t in range(11, 60) if (t - 1) % 3 in (0, 1)}
    target_2c = [t for t in range(12, 60) if (t - 1) % 3 == 2]
    pruning_checks.append(
        run_pruning_check(
            name="tri_dag_drop_branches_ab_verify_branch_c",
            ffmpeg_bin=ffmpeg_bin,
            header=tri_hdr,
            frames=tri_frames,
            ref_yuv=tri_ref,
            drop_indices=drop_2c,
            check_indices=target_2c,
            pruned_ivf_path=BITSTREAM_DIR / "pruned_tri_drop_ab.ivf",
            expect_clean_decode=True,
        )
    )

    # 2D: svc_l1t2 odd leaf drop vs even base drop
    svc_hdr, svc_frames, svc_ref = parsed_streams["svc_l1t2"]
    pruning_checks.append(
        run_pruning_check(
            name="svc_l1t2_drop_odd_leaf_t11_verify_base",
            ffmpeg_bin=ffmpeg_bin,
            header=svc_hdr,
            frames=svc_frames,
            ref_yuv=svc_ref,
            drop_indices={11},
            check_indices=list(range(12, 60, 2)),
            pruned_ivf_path=BITSTREAM_DIR / "pruned_svc_drop_t11.ivf",
            expect_clean_decode=True,
        )
    )
    pruning_checks.append(
        run_pruning_check(
            name="svc_l1t2_drop_even_base_t12_negative_control",
            ffmpeg_bin=ffmpeg_bin,
            header=svc_hdr,
            frames=svc_frames,
            ref_yuv=svc_ref,
            drop_indices={12},
            check_indices=list(range(14, 60, 2)),
            pruned_ivf_path=BITSTREAM_DIR / "pruned_svc_drop_t12_broken.ivf",
            expect_clean_decode=False,
        )
    )
    pruning_checks.append(
        run_pruning_check(
            name="svc_l1t2_drop_even_base_t12_full_gop_tail",
            ffmpeg_bin=ffmpeg_bin,
            header=svc_hdr,
            frames=svc_frames,
            ref_yuv=svc_ref,
            drop_indices=set(range(12, 60)),
            check_indices=list(range(0, 12)) + list(range(60, 120)),
            pruned_ivf_path=BITSTREAM_DIR / "pruned_svc_drop_t12_tail.ivf",
            expect_clean_decode=True,
        )
    )

    report = {
        "clip": {
            "path": str(smoke_y4m),
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frames": NUM_FRAMES,
        },
        "decoder_ffmpeg": ffmpeg_bin,
        "vmaf_ffmpeg": vmaf_ffmpeg,
        "encode_rd": encode_results,
        "cq_responsiveness_dual_dag": cq_check,
        "pruning_isolation_checks": pruning_checks,
        "all_passed": all(c["passed"] for c in pruning_checks),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
