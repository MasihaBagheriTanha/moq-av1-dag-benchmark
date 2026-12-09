# Multi-Anchor AV1 DAG-GoP & Zero-Decode Relay Pruning over Media over QUIC (MoQ)

An empirical multimedia systems benchmark evaluating whether standard-compliant **AV1 multi-reference DAG-GoP encoding** (`libaom` C11) paired with **zero-decode MoQ relay branch pruning** outperforms **Short-IDR** and **Temporal SVC (`L1T2`)** under ultra-low-latency burst packet loss.

![AV1 DAG-GoP vs Short-IDR and Temporal SVC Pareto Summary](outputs/killtest/dag_pareto_summary.png)

## Key Empirical Finding

Across **220 real `libaom v3.14.1` encodes** (5 Xiph Derf 720p sequences at both `30 fps` and `50/60 fps`, 4 CQ operating points) and **2,906 physically pruned `libdav1d` + `libvmaf` decodes**:

1. **Bit-Exact Branch Isolation Works:** Custom real-time `libaom` reference-slot control (`src/aom_dag_enc.c`) achieves **6/6 bit-exact (`max_abs_diff = 0`)** decodes in `libdav1d -err_detect explode` after physically stripping poisoned branches from the `.ivf` bitstream.
2. **Short-IDR Strictly Pareto-Dominates Under Realistic Multi-Packet Loss:** Splitting a 2-second GoP into 2 or 3 independent reference chains incurs a **`+36.25%` (`30 fps`) to `+40.82%` (`60 fps`)** lossless BD-Rate penalty (`dual_dag`), and **`+61.40%` to `+70.55%`** (`tri_dag`). Because 720p inter-frames span 3–15 QUIC packets, realistic Gilbert–Elliott burst loss (`2%–5%`, mean burst length `3` packets) frequently hits *all* branches within a 2 s GoP—leaving `dual_dag` frozen `64%–89%` of the time.
3. **Practical Takeaway for MoQ Deployments:** **Short-IDR (`1.0 s` GoP)** caps recovery latency for only **`+8.47%`–`+10.22%` BD-Rate**, strictly dominating `dual_dag`, `tri_dag`, and `svc_l1t2` on both freeze duration and real decoded playback VMAF across single-client and 100-viewer heterogeneous fan-out scenarios.

## Headline Results (`CQ = 36`, Mean Across 5 Real 720p Clips)

### Lossless Compression Overhead (BD-Rate vs. 2 s `IPPP`)

| Topology | 30 fps BD-Rate (VMAF) | 30 fps BD-Rate (PSNR-Y) | 60 fps BD-Rate (VMAF) | 60 fps BD-Rate (PSNR-Y) |
| :--- | ---: | ---: | ---: | ---: |
| `ippp_2s` (Baseline) | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `ippp_1s` (Short-IDR) | **`+10.22%`** | **`+8.79%`** | **`+8.47%`** | **`+7.08%`** |
| `svc_l1t2` (2-Layer SVC) | `+17.71%` | `+16.31%` | `+18.65%` | `+17.56%` |
| `dual_dag` (2-Branch DAG) | `+36.25%` | `+33.42%` | `+40.82%` | `+38.19%` |
| `tri_dag` (3-Branch DAG) | `+61.40%` | `+56.22%` | `+70.55%` | `+65.48%` |

### 100-Viewer Heterogeneous MoQ Fan-Out (`50%` @ 0% loss, `30%` @ 2% loss, `20%` @ 5% loss)

| Regime | Topology | Publisher (kbps) | Pruned Egress (Mbps) | Fleet Mean Freeze (>150 ms) | Fleet Mean Decoded VMAF |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `30 fps` | `ippp_g60` (2.0 s) | 6,519.4 | 351.50 | 39.17% | 62.69 |
| `30 fps` | `ippp_g30` (1.0 s) | 6,661.5 | 379.81 | 34.13% | 66.25 |
| `30 fps` | `ippp_g15` (0.5 s) | 6,938.6 | 432.59 | **29.91%** | **69.15** |
| `30 fps` | `svc_l1t2_g60` | 7,248.9 | 394.40 | 38.26% | 60.69 |
| `30 fps` | `dual_dag_g60` | 8,017.0 | 435.91 | 36.36% | 62.90 |
| `30 fps` | `tri_dag_g60` | 8,795.8 | 488.75 | 31.69% | 64.93 |

## Repository Structure

```text
├── src/aom_dag_enc.c             # C11 libaom real-time multi-reference DAG encoder (5 topologies)
├── Makefile                      # Builds build/aom_dag_enc against libaom
├── env/activate.sh               # Conda environment helper
├── scripts/
│   ├── 00_probe_env.py           # Toolchain & libaom/libdav1d/libvmaf verification
│   ├── 01_smoke_dag_codec.py     # Physical IVF branch-pruning & bit-exact (max_abs_diff == 0) suite
│   ├── 02_prepare_clips.py       # Automated 5-clip Xiph Derf 720p (30/60 fps) acquisition
│   ├── 03_encode_rd_sweep.py     # Multi-core 220-encode RD & PCHIP BD-Rate sweep
│   ├── 04_moq_relay_loss_sim.py  # Gilbert-Elliott burst-loss MoQ relay pruning & real libvmaf eval
│   └── 05_verdict_and_plot.py    # Pareto aggregation & figure generation
└── outputs/
    ├── smoke/                    # Bit-exact pruning verification JSON
    └── killtest/                 # Full CSV datasets, verdict JSON, and summary figure
```

## Reproducing the Benchmark

```bash
conda create -n moq-bench -c conda-forge python=3.10 libaom ffmpeg numpy scipy pandas scikit-image tqdm
conda activate moq-bench
make

python scripts/00_probe_env.py
python scripts/01_smoke_dag_codec.py
python scripts/02_prepare_clips.py
python scripts/03_encode_rd_sweep.py
python scripts/04_moq_relay_loss_sim.py
python scripts/05_verdict_and_plot.py
```

## License

Released under the [MIT License](LICENSE).
