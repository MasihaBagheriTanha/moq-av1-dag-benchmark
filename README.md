# MoQ Multi-Anchor DAG-GoP AV1 Kill-Test (`moq-dag-killtest`)

> **Key Empirical Finding (KILL — FAIL on Gates 1, 2, 3):**
> Across 5 real Xiph Derf 720p sequences (`30fps` & `50/60fps`) encoded with real `libaom v3.14.1`, **`dual_dag` (`+36.3%` @ 30fps / `+40.8%` @ 60fps lossless BD-Rate vs. 2s `ippp`) is strictly Pareto-dominated by Short-IDR (`ippp_1s`, `+10.2%` @ 30fps / `+8.5%` @ 60fps BD-Rate)** under multi-packet Gilbert-Elliott burst loss over MoQ (`MTU = 1200 B`). Because multi-packet 720p frames hit packet losses across all branches within a 2 s GoP (`63.8%–89.0%` freeze time at `2%–5%` loss), `dual_dag` and `tri_dag` fail to reduce freeze time enough (`< 10%` vs. `>= 50%` gate) and lose to `ippp_1s` on real decoded freeze-hold playback `VMAF`.

Empirical testbed for **Multi-Anchor DAG-GoP & Relay Sub-GoP Pruning over Media over QUIC (MoQ)** using a standard-compliant AV1 real-time encoder built on `libaom`.

![Summary RD, Freeze, and Loss-VMAF Pareto](outputs/killtest/dag_pareto_summary.png)

## 1. Environment Setup

Activate the isolated CPU-only `moq-killtest` Conda environment:

```bash
source env/activate.sh
```

Probe installed toolchain capabilities (`libaom`, `gcc`, `ffmpeg` `libdav1d`/`libvmaf`, CPU cores) and write `outputs/smoke/env_probe.json`:

```bash
python scripts/00_probe_env.py
```

## 2. Build the AV1 DAG-GoP Encoder

Compile `src/aom_dag_enc.c` into `build/aom_dag_enc`:

```bash
make
```

### CLI Usage

```bash
./build/aom_dag_enc \
  --input <in.y4m> \
  --output <out.ivf> \
  --meta <out_meta.jsonl> \
  --topology <ippp|svc_l1t2|dual_dag|tri_dag|quad_dag> \
  --gop <int> --cq <int> --cpu-used <int> --threads <int>
```

Topologies:
- `ippp`: Closed-GoP Low-Delay P (`I -> P1 -> P2 -> ...`, slot 0)
- `svc_l1t2`: 2-layer temporal SVC (even base frames on slot 0; odd non-referenced enhancement leaves)
- `dual_dag`: 2-branch symmetric interleaved DAG (Branch A on slot 0, Branch B on slot 1)
- `tri_dag`: 3-branch symmetric interleaved DAG (Branches A/B/C on slots 0/1/2)
- `quad_dag`: 4-branch symmetric interleaved DAG (Branches A/B/C/D on slots 0/1/2/3)

Each encoded frame appends one JSON line to `--meta`:
`{"frame_idx", "gop_id", "pos_in_gop", "is_kf", "branch_id", "parent_frame", "ref_slot", "refresh_slot", "byte_size", "pts"}`.

## 3. Smoke & Physical Bitstream Pruning Verification

Run the 120-frame (`1280x720@30fps`, `gop=60`, `cq=36`, `cpu-used=8`) encode, decode, RD, and physical IVF branch-pruning bit-exact isolation suite:

```bash
python scripts/01_smoke_dag_codec.py
```

Results are saved to `outputs/smoke/smoke_report.json`.

## 4. Full Empirical Kill-Test Pipeline

Run the 5-clip (30 fps & 50/60 fps) RD sweep, 100-seed Gilbert-Elliott burst-loss relay pruning simulation, real `libdav1d` + `libvmaf` freeze-hold playback evaluation, 100-viewer fan-out analysis, and kill-gate verdict/plot:

```bash
python scripts/02_prepare_clips.py
python scripts/03_encode_rd_sweep.py
python scripts/04_moq_relay_loss_sim.py
python scripts/05_verdict_and_plot.py
```

Outputs are saved in `outputs/killtest/` (`rd_points.csv`, `bdrate_lossless.csv`, `moq_loss_eval.csv`, `decoded_loss_vmaf.csv`, `fanout_summary.csv`, `kill_verdict.json`, `dag_pareto_summary.png`).
