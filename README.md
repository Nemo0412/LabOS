# LabOS — IMU-guided hand / instrument pipeline

Egocentric FineBio video → **pseudo-IMU (DPVO)** → Fix/Move residual → optical-flow densify → move-region crops → **MobileSAM** (all regions).

## Layout

```
LabOS/
├── README.md
├── requirements.txt
├── imu_hand_pipeline/          # experiment code
│   ├── paths.py                # path / env config
│   ├── pipeline.py             # grid, IMU warp, Fix/Move, flow, bbox, LUT
│   ├── generate_finebio_imu_dpvo.py   # DPVO → imu_dpvo/*.jsonl
│   ├── generate_finebio_imu.py        # legacy ORB pseudo-IMU
│   ├── make_experiment_strips.py      # 10 long-strip figures (+ SAM all regions)
│   ├── profile_7stages.py             # per-stage latency
│   ├── run_staged_export.py
│   ├── dl_instrument_cutout.py
│   ├── bootstrap_lut_from_finebio.py
│   ├── calib_finebio.txt
│   ├── imu_dpvo/               # DPVO pseudo-IMU (used by strips)
│   ├── imu/                    # ORB pseudo-IMU (legacy)
│   └── instrument_lut/
└── imu_hand_pipeline_steps/    # exported step PNGs + experiment_strips/
```

## Pipeline stages (≈85 ms/pair mean, excl. video IO)

| # | Stage | Main compute |
|---|---|---|
| 1 | Side-dense grid | CPU lattice (~1k pts) |
| 2 | IMU predict T+1 | `K R K⁻¹` pure-rotation warp |
| 3 | Fix vs Move | PyrLK + residual vs IMU |
| 4 | Optic-flow densify | 7×7 neighborhood + 2nd PyrLK |
| 5 | Move regions | left/right cluster → bbox |
| 6 | Region crop | ROI copy (all boxes) |
| 7 | SAM | MobileSAM on **every** region |

Pseudo-IMU comes from **DPVO** (NeurIPS’23), not a real IMU. **No depth map** is used; warping is rotation-only. Profiling: `imu_hand_pipeline_steps/experiment_strips/PROFILE_7STAGES.json`.

## External dependencies (not in this repo)

Set these if your machine paths differ:

| Env | Default | What |
|---|---|---|
| `LABOS_HANDTRACK_ROOT` | `/mnt/ssd_ext/lls/handtrack` | FineBio + DPVO install |
| `LABOS_FINEBIO_DATA` | `$HANDTRACK/finebio_assistant` | videos |
| `LABOS_DPVO_ROOT` | `$HANDTRACK/DPVO` | DPVO code |
| `LABOS_DPVO_WEIGHTS` | `$DPVO/dpvo.pth` | DPVO weights |
| `LABOS_MOBILE_SAM` | handtrack / local `mobile_sam.pt` | MobileSAM |

Python env used in our runs: `/mnt/ssd_ext/lls/handtrack/venv`.

## Quick start

```bash
cd imu_hand_pipeline
# optional: regenerate DPVO IMU
python generate_finebio_imu_dpvo.py --ids P08_04_01,P03_04_02,P01_01_01,P22_04_01

# long strips (SAM on all move regions)
python make_experiment_strips.py

# latency table
python profile_7stages.py
```

Outputs land in `imu_hand_pipeline_steps/experiment_strips/`.

## Notes

- Weights (`mobile_sam.pt`, `dpvo.pth`) are gitignored; place them via env paths above.
- Sample strip figures and stage PNGs under `imu_hand_pipeline_steps/` are included for reference.
