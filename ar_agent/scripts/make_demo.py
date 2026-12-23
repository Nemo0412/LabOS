"""Package a folder of synchronized videos + a protocol .docx as an annotation demo.

  python scripts/make_demo.py "/path/ICCV Wet Experiment Video" Exp0 \
      --view "third view=Exp0_thirdview.mp4@8" --view "top-down=Exp0_topdown.mp4@0"

`name=file@offset`: second of that file at which the shared clock starts. The demo
lasts until the first view runs out. Writes $LABAGENT_DEMOS/<id>/demo.json and
symlinks the videos next to it; labels are saved there by the website.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DEMOS = Path(os.environ.get("LABAGENT_DEMOS", ROOT / "demos"))


def docx_paragraphs(path: Path) -> list[str]:
    xml = zipfile.ZipFile(path).read("word/document.xml").decode()
    paras = (re.sub(r"<[^>]+>", "", "".join(re.findall(r"<w:t[^>]*>.*?</w:t>", p, re.S)))
             for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S))
    return [p.strip() for p in paras if p.strip()]


def duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("demo_id")
    ap.add_argument("--view", action="append", required=True, help="name=file@offset_sec")
    ap.add_argument("--protocol", help="protocol .docx (default: the only .docx in the folder)")
    ap.add_argument("--title")
    a = ap.parse_args()

    doc = Path(a.protocol) if a.protocol else next(a.folder.glob("*.docx"))
    lines = docx_paragraphs(doc)
    protocol = {"name": lines[0], "source": doc.name, "steps": lines[1:]}

    out = DEMOS / a.demo_id
    out.mkdir(parents=True, exist_ok=True)
    views = []
    for spec in a.view:
        name, rest = spec.split("=", 1)
        file, off = rest.rsplit("@", 1)
        src = (a.folder / file).resolve()
        link = out / file
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)
        views.append({"name": name, "file": file, "offset": float(off), "length": round(duration(src), 3)})
    dur = min(v["length"] - v["offset"] for v in views)
    meta = {"id": a.demo_id, "title": a.title or f"{a.folder.name} · {a.demo_id}", "protocol": protocol,
            "views": views, "duration": round(dur, 2)}
    (out / "demo.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
