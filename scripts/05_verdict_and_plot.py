#!/usr/bin/env python3
"""
Evaluate the 3 kill-gates honestly for 30fps and 60fps regimes and plot the
2x3 summary figure (outputs/killtest/dag_pareto_summary.png <= 1.5 MB).
Writes outputs/killtest/kill_verdict.json.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


REPO_ROOT = Path(__file__).resolve().parent.parent
KILLTEST_DIR = REPO_ROOT / "outputs" / "killtest"
RD_CSV = KILLTEST_DIR / "rd_points.csv"
BD_CSV = KILLTEST_DIR / "bdrate_lossless.csv"
MOQ_CSV = KILLTEST_DIR / "moq_loss_eval.csv"
DV_CSV = KILLTEST_DIR / "decoded_loss_vmaf.csv"
FAN_CSV = KILLTEST_DIR / "fanout_summary.csv"
VERDICT_JSON = KILLTEST_DIR / "kill_verdict.json"
PLOT_PNG = KILLTEST_DIR / "dag_pareto_summary.png"

REGIME_MAP = {
    "30fps": {
        "ippp_2s": "ippp_g60",
        "ippp_1s": "ippp_g30",
        "ippp_0.5s": "ippp_g15",
        "svc_l1t2": "svc_l1t2_g60",
        "dual_dag": "dual_dag_g60",
        "tri_dag": "tri_dag_g60",
    },
    "60fps": {
        "ippp_2s": "ippp_g120",
        "ippp_1s": "ippp_g60",
        "svc_l1t2": "svc_l1t2_g120",
        "dual_dag": "dual_dag_g120",
        "tri_dag": "tri_dag_g120",
    },
}

STYLE = {
    "ippp_2s": {"label": "IPPP (2s GoP)", "color": "#4c566a", "marker": "o", "ls": "-"},
    "ippp_1s": {"label": "IPPP Short-IDR (1s)", "color": "#d08770", "marker": "s", "ls": "--"},
    "ippp_0.5s": {"label": "IPPP Ultra-Short (0.5s)", "color": "#bf616a", "marker": "^", "ls": ":"},
    "svc_l1t2": {"label": "SVC L1T2 (2s)", "color": "#ebcb8b", "marker": "D", "ls": "-."},
    "dual_dag": {"label": "Dual-DAG (2s)", "color": "#2e8b57", "marker": "P", "ls": "-"},
    "tri_dag": {"label": "Tri-DAG (2s)", "color": "#1f77b4", "marker": "*", "ls": "-"},
}


def compute_bd_quality(
    rate_ref: np.ndarray, qual_ref: np.ndarray, rate_test: np.ndarray, qual_test: np.ndarray
) -> float:
    """Iso-bitrate BD-Quality (VMAF delta > 0 means test beats ref across overlapping log-bitrate)."""
    lr_r = np.log(np.asarray(rate_ref, dtype=float))
    qr = np.asarray(qual_ref, dtype=float)
    idx_r = np.argsort(lr_r)
    lr_r, qr = lr_r[idx_r], qr[idx_r]

    lr_t = np.log(np.asarray(rate_test, dtype=float))
    qt = np.asarray(qual_test, dtype=float)
    idx_t = np.argsort(lr_t)
    lr_t, qt = lr_t[idx_t], qt[idx_t]

    lr_r_u, idx_ru = np.unique(lr_r, return_index=True)
    qr_u = qr[idx_ru]
    lr_t_u, idx_tu = np.unique(lr_t, return_index=True)
    qt_u = qt[idx_tu]
    if len(lr_r_u) < 2 or len(lr_t_u) < 2:
        return float("nan")

    lr_min = max(float(lr_r_u.min()), float(lr_t_u.min()))
    lr_max = min(float(lr_r_u.max()), float(lr_t_u.max()))
    if lr_max <= lr_min:
        return float("nan")
    pr = PchipInterpolator(lr_r_u, qr_u)
    pt = PchipInterpolator(lr_t_u, qt_u)
    return float((pt.integrate(lr_min, lr_max) - pr.integrate(lr_min, lr_max)) / (lr_max - lr_min))


def evaluate_verdict(
    df_rd: pd.DataFrame, df_bd: pd.DataFrame, df_moq: pd.DataFrame, df_dv: pd.DataFrame
) -> dict:
    verdict: dict = {"regimes": {}}
    for regime, m_map in REGIME_MAP.items():
        # Gate 1: Lossless Rate Overhead <= 12.0% vs ippp_2s
        bd_sub = df_bd[(df_bd["regime"] == regime) & (df_bd["clip_id"] == "MEAN")]

        def get_bd(role: str, anchor: str) -> float:
            meth = m_map[role]
            row = bd_sub[(bd_sub["method"] == meth) & (bd_sub["anchor"] == anchor)]
            return float(row["bdrate_vmaf_pct"].iloc[0])

        dual_vs_ippp2 = get_bd("dual_dag", "vs_ippp_2s")
        dual_vs_ippp1 = get_bd("dual_dag", "vs_ippp_1s")
        dual_vs_svc = get_bd("dual_dag", "vs_svc_l1t2")
        tri_vs_ippp2 = get_bd("tri_dag", "vs_ippp_2s")
        svc_vs_ippp2 = get_bd("svc_l1t2", "vs_ippp_2s")
        ippp1_vs_ippp2 = get_bd("ippp_1s", "vs_ippp_2s")
        gate1_pass = dual_vs_ippp2 <= 12.0

        # Gate 2: Freeze Reduction at loss_2pct and loss_5pct (cq=36)
        moq_mean = df_moq[
            (df_moq["regime"] == regime) & (df_moq["clip_id"] == "MEAN") & (df_moq["cq"] == 36)
        ]
        gate2_details = {}
        gate2_pass = True
        for l_reg in ("loss_2pct", "loss_5pct"):
            sub_l = moq_mean[moq_mean["loss_regime"] == l_reg].set_index("method")
            f_ippp2 = float(sub_l.loc[m_map["ippp_2s"], "freeze_time_pct"])
            f_ippp1 = float(sub_l.loc[m_map["ippp_1s"], "freeze_time_pct"])
            f_svc = float(sub_l.loc[m_map["svc_l1t2"], "freeze_time_pct"])
            f_dual = float(sub_l.loc[m_map["dual_dag"], "freeze_time_pct"])
            f_tri = float(sub_l.loc[m_map["tri_dag"], "freeze_time_pct"])

            red_ippp2 = 100.0 * (1.0 - f_dual / f_ippp2) if f_ippp2 > 0 else 0.0
            red_svc = 100.0 * (1.0 - f_dual / f_svc) if f_svc > 0 else 0.0
            ok_l = (red_ippp2 >= 50.0) and (red_svc >= 40.0)
            if not ok_l:
                gate2_pass = False
            gate2_details[l_reg] = {
                "freeze_pct_ippp_2s": round(f_ippp2, 3),
                "freeze_pct_ippp_1s": round(f_ippp1, 3),
                "freeze_pct_svc_l1t2": round(f_svc, 3),
                "freeze_pct_dual_dag": round(f_dual, 3),
                "freeze_pct_tri_dag": round(f_tri, 3),
                "dual_reduction_vs_ippp_2s_pct": round(red_ippp2, 2),
                "dual_reduction_vs_svc_pct": round(red_svc, 2),
                "pass": ok_l,
            }

        # Gate 3: Real Decoded Playback VMAF under Loss (cq=36 AND 4-CQ Loss-BD-Rate Pareto)
        dv_mean = df_dv[(df_dv["regime"] == regime) & (df_dv["clip_id"] == "MEAN")]
        gate3_details = {}
        gate3_pass_cq36 = True
        gate3_pass_pareto = True
        for l_reg in ("loss_2pct", "loss_5pct"):
            sub_36 = dv_mean[(dv_mean["loss_regime"] == l_reg) & (dv_mean["cq"] == 36)].set_index("method")
            v_ippp2 = float(sub_36.loc[m_map["ippp_2s"], "decoded_vmaf"])
            v_ippp1 = float(sub_36.loc[m_map["ippp_1s"], "decoded_vmaf"])
            v_svc = float(sub_36.loc[m_map["svc_l1t2"], "decoded_vmaf"])
            v_dual = float(sub_36.loc[m_map["dual_dag"], "decoded_vmaf"])
            v_tri = float(sub_36.loc[m_map["tri_dag"], "decoded_vmaf"])

            best_dag_cq36 = max(v_dual, v_tri)
            beats_cq36 = (best_dag_cq36 > v_ippp2) and (best_dag_cq36 > v_ippp1) and (best_dag_cq36 > v_svc)
            if not beats_cq36:
                gate3_pass_cq36 = False

            # 4-CQ mean Iso-Bitrate BD-VMAF (decoded_vmaf integrated over log-bitrate)
            sub_all = dv_mean[dv_mean["loss_regime"] == l_reg]
            loss_bd_vmaf = {}
            for dag_role in ("dual_dag", "tri_dag"):
                d_df = sub_all[sub_all["method"] == m_map[dag_role]]
                loss_bd_vmaf[dag_role] = {}
                for base_role in ("ippp_2s", "ippp_1s", "svc_l1t2"):
                    b_df = sub_all[sub_all["method"] == m_map[base_role]]
                    loss_bd_vmaf[dag_role][f"vs_{base_role}"] = round(
                        compute_bd_quality(
                            b_df["bitrate_kbps"].to_numpy(),
                            b_df["decoded_vmaf"].to_numpy(),
                            d_df["bitrate_kbps"].to_numpy(),
                            d_df["decoded_vmaf"].to_numpy(),
                        ),
                        3,
                    )
            dual_dom = all(v > 0.0 for v in loss_bd_vmaf["dual_dag"].values())
            tri_dom = all(v > 0.0 for v in loss_bd_vmaf["tri_dag"].values())
            if not (dual_dom or tri_dom):
                gate3_pass_pareto = False

            gate3_details[l_reg] = {
                "cq36_decoded_vmaf": {
                    "ippp_2s": round(v_ippp2, 3),
                    "ippp_1s": round(v_ippp1, 3),
                    "svc_l1t2": round(v_svc, 3),
                    "dual_dag": round(v_dual, 3),
                    "tri_dag": round(v_tri, 3),
                },
                "beats_all_at_cq36": beats_cq36,
                "iso_bitrate_bd_vmaf_delta_4cq": loss_bd_vmaf,
                "pareto_dominates_all": dual_dom or tri_dom,
            }

        gate3_pass = gate3_pass_cq36 or gate3_pass_pareto
        verdict["regimes"][regime] = {
            "gate1_lossless_rate_overhead": {
                "threshold_pct": 12.0,
                "dual_dag_vs_ippp_2s_bdrate_vmaf_pct": round(dual_vs_ippp2, 3),
                "dual_dag_vs_ippp_1s_bdrate_vmaf_pct": round(dual_vs_ippp1, 3),
                "dual_dag_vs_svc_l1t2_bdrate_vmaf_pct": round(dual_vs_svc, 3),
                "tri_dag_vs_ippp_2s_bdrate_vmaf_pct": round(tri_vs_ippp2, 3),
                "svc_l1t2_vs_ippp_2s_bdrate_vmaf_pct": round(svc_vs_ippp2, 3),
                "ippp_1s_vs_ippp_2s_bdrate_vmaf_pct": round(ippp1_vs_ippp2, 3),
                "pass": gate1_pass,
            },
            "gate2_freeze_reduction": {
                "thresholds": {"vs_ippp_2s_min_reduction_pct": 50.0, "vs_svc_min_reduction_pct": 40.0},
                "by_loss_regime": gate2_details,
                "pass": gate2_pass,
            },
            "gate3_decoded_playback_vmaf": {
                "by_loss_regime": gate3_details,
                "pass_cq36_vmaf": gate3_pass_cq36,
                "pass_iso_bitrate_pareto": gate3_pass_pareto,
                "pass": gate3_pass,
            },
            "regime_overall_pass": gate1_pass and gate2_pass and gate3_pass,
        }

    verdict["overall_killtest_pass"] = all(
        r["regime_overall_pass"] for r in verdict["regimes"].values()
    )
    return verdict


def make_summary_plot(
    df_rd: pd.DataFrame, df_moq: pd.DataFrame, df_dv: pd.DataFrame, out_png: Path
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=160)

    regime_titles = {"30fps": "30 fps (180 frames, 2s GoP = 60)", "60fps": "50/60 fps (240 frames, 2s GoP = 120)"}
    loss_order = ["loss_1pct", "loss_2pct", "loss_5pct", "loss_5pct_longburst"]
    loss_labels = ["0%", "1%\n(L=3)", "2%\n(L=3)", "5%\n(L=3)", "5%\n(L=6)"]

    for r_idx, regime in enumerate(["30fps", "60fps"]):
        m_map = REGIME_MAP[regime]
        roles = list(m_map.keys())

        # Col A: Lossless RD curves (mean across 5 clips)
        ax_rd = axes[r_idx, 0]
        rd_mean = (
            df_rd[df_rd["regime"] == regime]
            .groupby(["method", "cq"], as_index=False)
            .agg(bitrate_kbps=("bitrate_kbps", "mean"), vmaf=("vmaf", "mean"))
        )
        for role in roles:
            meth = m_map[role]
            sub = rd_mean[rd_mean["method"] == meth].sort_values("bitrate_kbps")
            st = STYLE[role]
            ax_rd.plot(
                sub["bitrate_kbps"],
                sub["vmaf"],
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.8,
                markersize=5.5,
            )
        ax_rd.set_title(f"{regime_titles[regime]}\nA. Lossless RD Curve", fontweight="bold")
        ax_rd.set_xlabel("Bitrate (kbps)")
        ax_rd.set_ylabel("Lossless VMAF")
        ax_rd.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

        # Col B: Freeze Time > 150ms (%) vs Packet Loss at cq=36
        ax_fr = axes[r_idx, 1]
        moq_mean = df_moq[
            (df_moq["regime"] == regime) & (df_moq["clip_id"] == "MEAN") & (df_moq["cq"] == 36)
        ]
        x = np.arange(len(loss_labels))
        for role in roles:
            meth = m_map[role]
            sub = moq_mean[moq_mean["method"] == meth].set_index("loss_regime")
            ys = [0.0] + [float(sub.loc[lr, "freeze_time_pct"]) for lr in loss_order]
            st = STYLE[role]
            ax_fr.plot(
                x,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.8,
                markersize=5.5,
            )
        ax_fr.set_xticks(x)
        ax_fr.set_xticklabels(loss_labels)
        ax_fr.set_title(f"{regime_titles[regime]}\nB. Freeze Time >150ms @ CQ=36", fontweight="bold")
        ax_fr.set_xlabel("Gilbert-Elliott Packet Loss Regime")
        ax_fr.set_ylabel("Freeze Time (% of Playback)")
        ax_fr.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

        # Col C: Real Decoded Playback VMAF vs Bitrate at 5% Burst Loss (L=3)
        ax_lv = axes[r_idx, 2]
        dv_sub = df_dv[
            (df_dv["regime"] == regime)
            & (df_dv["clip_id"] == "MEAN")
            & (df_dv["loss_regime"] == "loss_5pct")
        ]
        for role in roles:
            meth = m_map[role]
            sub = dv_sub[dv_sub["method"] == meth].sort_values("bitrate_kbps")
            st = STYLE[role]
            ax_lv.plot(
                sub["bitrate_kbps"],
                sub["decoded_vmaf"],
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.8,
                markersize=5.5,
            )
        ax_lv.set_title(
            f"{regime_titles[regime]}\nC. Real Decoded VMAF @ 5% Burst Loss", fontweight="bold"
        )
        ax_lv.set_xlabel("Bitrate (kbps)")
        ax_lv.set_ylabel("Decoded Freeze-Hold VMAF")
        ax_lv.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        "MoQ Multi-Anchor DAG-GoP vs. IPPP / Short-IDR / SVC L1T2 (5 Real 720p Clips, libaom + libdav1d + libvmaf)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    sz_mb = out_png.stat().st_size / (1024 * 1024)
    if sz_mb > 1.5:
        raise AssertionError(f"Plot {out_png} exceeds 1.5 MB limit: {sz_mb:.2f} MB")
    print(f"Saved summary plot {out_png} ({sz_mb:.3f} MB).")


def main() -> int:
    for p in (RD_CSV, BD_CSV, MOQ_CSV, DV_CSV):
        if not p.exists():
            raise FileNotFoundError(f"Missing required CSV: {p}")

    df_rd = pd.read_csv(RD_CSV)
    df_bd = pd.read_csv(BD_CSV)
    df_moq = pd.read_csv(MOQ_CSV)
    df_dv = pd.read_csv(DV_CSV)

    verdict = evaluate_verdict(df_rd, df_bd, df_moq, df_dv)
    VERDICT_JSON.write_text(json.dumps(verdict, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2, allow_nan=False))

    make_summary_plot(df_rd, df_moq, df_dv, PLOT_PNG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
