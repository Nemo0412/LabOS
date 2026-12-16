"""Paths and clip lists for the classical hand-point method and its offline evaluation.

Environment variables (defaults follow imu_hand_pipeline/paths.py):
  LABOS_HANDTRACK_ROOT     handtrack disk root                      (/mnt/ssd_ext/lls/handtrack)
  LABOS_FINEBIO_DATA       FineBio data, videos in <it>/videos      ($LABOS_HANDTRACK_ROOT/finebio_assistant)
  LABOS_HAND_POINTS_WORK   clip frames + reference labels + outputs ($LABOS_HANDTRACK_ROOT/hand_points)
  LABOS_SAM3               SAM 3 weights (reference only)           ($LABOS_HANDTRACK_ROOT/models/sam3.pt)
  LABOS_MP_HAND            MediaPipe hand_landmarker.task (ref.)    ($LABOS_HANDTRACK_ROOT/models/hand_landmarker.task)
  LABOS_FFMPEG             ffmpeg binary for H.264 videos           (ffmpeg on PATH, else OpenCV's mp4v writer)
"""
from __future__ import annotations

import os
from pathlib import Path

HANDTRACK_ROOT = Path(os.environ.get("LABOS_HANDTRACK_ROOT", "/mnt/ssd_ext/lls/handtrack"))
VIDEOS = Path(os.environ.get("LABOS_FINEBIO_DATA", str(HANDTRACK_ROOT / "finebio_assistant"))) / "videos"
WORK = Path(os.environ.get("LABOS_HAND_POINTS_WORK", str(HANDTRACK_ROOT / "hand_points")))
SAM3_WEIGHTS = Path(os.environ.get("LABOS_SAM3", str(HANDTRACK_ROOT / "models" / "sam3.pt")))
MP_HAND_TASK = Path(os.environ.get("LABOS_MP_HAND", str(HANDTRACK_ROOT / "models" / "hand_landmarker.task")))
FFMPEG = os.environ.get("LABOS_FFMPEG", "ffmpeg")

# 20 s clips from the middle of each video; the method starts cold at the clip start; every 3rd frame has a reference
CLIP_FRAMES, SCORE_EVERY = 600, 3

# A / B: the 10 clips settings were tuned on (two per glove colour, both halves had to agree)
# test : 8 other participants (every 2nd one not in A/B), scored once at the end, never tuned on
SETS = {
    "A": ["P08_01_01", "P01_01_01", "P11_01_01", "P18_01_01", "P05_01_01"],
    "B": ["P02_01_01", "P03_01_01", "P15_01_01", "P18_02_01", "P10_01_01"],
    "test": ["P04_01_01", "P07_01_01", "P12_01_01", "P14_01_01", "P17_01_01", "P20_01_01", "P22_01_01", "P24_01_01"],
}
GLOVE = {"P08": "purple", "P02": "purple", "P01": "white", "P03": "white", "P11": "light blue", "P15": "light blue",
         "P18": "dark blue", "P05": "beige", "P10": "beige"}


def frames_path(vid: str) -> Path:
    return WORK / "frames" / f"{vid}.npy"


def ref_path(vid: str) -> Path:
    return WORK / "ref" / f"{vid}.pkl"


def objref_path(vid: str) -> Path:
    """SAM 3 object masks near the SAM 3 hands (reference_objects.py)."""
    return WORK / "objref" / f"{vid}.pkl"


def carried_path(vid: str) -> Path:
    """Carried-object reference per decided hand (reference_objects.py)."""
    return WORK / "carried" / f"{vid}.pkl"
