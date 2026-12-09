#!/usr/bin/env python3
"""Probe the isolated moq-killtest CPU environment and log capabilities to outputs/smoke/env_probe.json."""

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "outputs" / "smoke" / "env_probe.json"


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def probe_libaom(conda_prefix: str) -> dict:
    inc_dir = Path(conda_prefix) / "include" / "aom"
    lib_path = Path(conda_prefix) / "lib" / "libaom.so"
    enc_h = inc_dir / "aom_encoder.h"
    cx_h = inc_dir / "aomcx.h"

    info = {
        "aom_encoder_h_exists": enc_h.exists(),
        "aomcx_h_exists": cx_h.exists(),
        "libaom_so_exists": lib_path.exists(),
        "libaom_so_realpath": str(lib_path.resolve()) if lib_path.exists() else None,
        "version_str": None,
        "build_config": None,
    }
    if lib_path.exists():
        lib = ctypes.CDLL(str(lib_path))
        lib.aom_codec_version_str.restype = ctypes.c_char_p
        lib.aom_codec_build_config.restype = ctypes.c_char_p
        info["version_str"] = lib.aom_codec_version_str().decode("utf-8", errors="replace")
        info["build_config"] = lib.aom_codec_build_config().decode("utf-8", errors="replace")
    return info


def probe_ffmpeg(ffmpeg_bin: str) -> dict:
    rc_v, out_v, _ = run_cmd([ffmpeg_bin, "-version"])
    version_line = out_v.splitlines()[0] if rc_v == 0 and out_v else None

    _, dec_out, _ = run_cmd([ffmpeg_bin, "-hide_banner", "-decoders"])
    _, flt_out, _ = run_cmd([ffmpeg_bin, "-hide_banner", "-filters"])

    has_libdav1d = "libdav1d" in dec_out
    has_libaom_dec = "libaom-av1" in dec_out
    has_psnr = any(line.split()[1] == "psnr" for line in flt_out.splitlines() if len(line.split()) >= 2)
    has_ssim = any(line.split()[1] == "ssim" for line in flt_out.splitlines() if len(line.split()) >= 2)
    has_libvmaf_listed = any(
        line.split()[1] == "libvmaf" for line in flt_out.splitlines() if len(line.split()) >= 2
    )

    # Live 2-frame sanity check for libvmaf filter execution
    libvmaf_exec_ok = False
    libvmaf_error = None
    if has_libvmaf_listed:
        rc_vm, _, err_vm = run_cmd(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=30:duration=0.1",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=30:duration=0.1",
                "-frames:v",
                "2",
                "-lavfi",
                "libvmaf",
                "-f",
                "null",
                "-",
            ]
        )
        libvmaf_exec_ok = rc_vm == 0
        if rc_vm != 0:
            libvmaf_error = err_vm.strip()

    # Check -fps_mode passthrough support
    rc_fm, _, _ = run_cmd(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=30:d=0.1",
            "-frames:v",
            "2",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ]
    )

    return {
        "ffmpeg_path": ffmpeg_bin,
        "version_line": version_line,
        "has_libdav1d_decoder": has_libdav1d,
        "has_libaom_decoder": has_libaom_dec,
        "has_psnr_filter": has_psnr,
        "has_ssim_filter": has_ssim,
        "has_libvmaf_listed": has_libvmaf_listed,
        "has_libvmaf_exec_ok": libvmaf_exec_ok,
        "libvmaf_error": libvmaf_error,
        "supports_fps_mode_passthrough": rc_fm == 0,
    }


def probe_gcc() -> dict:
    gcc_bin = shutil.which("gcc") or "/usr/bin/gcc"
    rc, out, err = run_cmd([gcc_bin, "--version"])
    return {
        "gcc_path": gcc_bin,
        "version_line": out.splitlines()[0] if rc == 0 and out else err.strip(),
    }


def probe_packages(pkgs: list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return versions


def main() -> int:
    conda_prefix = sys.prefix
    conda_ffmpeg = str(Path(conda_prefix) / "bin" / "ffmpeg")
    if not Path(conda_ffmpeg).exists():
        conda_ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    ffmpeg_info = probe_ffmpeg(conda_ffmpeg)
    vmaf_fallback = None
    local_ffmpeg = Path.home() / ".local" / "bin" / "ffmpeg"
    if not ffmpeg_info["has_libvmaf_exec_ok"] and local_ffmpeg.exists():
        local_probe = probe_ffmpeg(str(local_ffmpeg))
        if local_probe["has_libvmaf_exec_ok"]:
            vmaf_fallback = local_probe

    report = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "conda_prefix": conda_prefix,
        "env_conda_prefix": os.environ.get("CONDA_PREFIX"),
        "cpu_count": os.cpu_count(),
        "cpu_model": get_cpu_model(),
        "gcc": probe_gcc(),
        "libaom": probe_libaom(conda_prefix),
        "ffmpeg": ffmpeg_info,
        "ffmpeg_vmaf_fallback": vmaf_fallback,
        "python_packages": probe_packages(["numpy", "scipy", "pandas", "scikit-image", "tqdm"]),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    ok = (
        report["libaom"]["aom_encoder_h_exists"]
        and report["libaom"]["aomcx_h_exists"]
        and report["libaom"]["libaom_so_exists"]
        and (report["ffmpeg"]["has_libdav1d_decoder"] or report["ffmpeg"]["has_libaom_decoder"])
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
