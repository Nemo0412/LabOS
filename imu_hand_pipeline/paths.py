"""Central path config for LabOS IMU-hand pipeline.

External FineBio videos + DPVO install stay on the handtrack disk by default.
Override with env vars when moving machines.
"""
from __future__ import annotations

import os
from pathlib import Path

# This repo (LabOS)
REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = Path(__file__).resolve().parent

# External handtrack root: FineBio videos, DPVO source/weights
HANDTRACK_ROOT = Path(
    os.environ.get("LABOS_HANDTRACK_ROOT", "/mnt/ssd_ext/lls/handtrack")
)
FINEBIO_DATA = Path(
    os.environ.get("LABOS_FINEBIO_DATA", str(HANDTRACK_ROOT / "finebio_assistant"))
)
DPVO_ROOT = Path(os.environ.get("LABOS_DPVO_ROOT", str(HANDTRACK_ROOT / "DPVO")))

# In-repo data / outputs
IMU_ORB_DIR = PIPELINE_DIR / "imu"
IMU_DPVO_DIR = PIPELINE_DIR / "imu_dpvo"
LUT_DIR = PIPELINE_DIR / "instrument_lut"
CALIB_FILE = PIPELINE_DIR / "calib_finebio.txt"
STEPS_OUT = REPO_ROOT / "imu_hand_pipeline_steps"
STRIPS_OUT = STEPS_OUT / "experiment_strips"
RUNS_OUT = PIPELINE_DIR / "runs"

# Optional large weights (gitignored). Fall back to handtrack copies.
MOBILE_SAM_WEIGHTS = Path(
    os.environ.get(
        "LABOS_MOBILE_SAM",
        str(
            PIPELINE_DIR / "mobile_sam.pt"
            if (PIPELINE_DIR / "mobile_sam.pt").exists()
            else HANDTRACK_ROOT / "mobile_sam.pt"
        ),
    )
)
DPVO_WEIGHTS = Path(
    os.environ.get("LABOS_DPVO_WEIGHTS", str(DPVO_ROOT / "dpvo.pth"))
)

# Back-compat aliases used by older scripts
ROOT = HANDTRACK_ROOT
DATA = FINEBIO_DATA
IMU_DIR = IMU_DPVO_DIR
OUT_DIR = RUNS_OUT
