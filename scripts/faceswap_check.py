"""Scope control (README §1, §6.13): the system targets FULLY generated video. What does it say about face-swapped REAL video?

Uses the 4 public sample pairs of UniDataPro/deepfake-videos-dataset (CC BY-NC-ND 4.0): a phone recording and the same recording
with an AI-generated face overlaid. n = 4 pairs is an illustration of scope, not a measurement. The full face-swap datasets
(FaceForensics++, DeeperForensics-1.0, DeepSpeak) need an access request by the dataset owners.

  python scripts/faceswap_check.py   -> runs/faceswap_check.json
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from deepfake.agent.graph import Agent
from deepfake.tools.suite2 import Suite2

if __name__ == "__main__":
    root = Path("data/raw/faceswap/unidatapro"); pairs = pd.read_csv(root / "DeepFake Videos Dataset.csv")
    ag = Agent(Suite2(), "run_all", use_cm=False, all_windows=True); rows = []
    on_disk = {str(f.relative_to(root)).lower(): f for f in root.rglob("*") if f.is_file()}
    find = lambda rel: on_disk[rel.lower()]                                       # the CSV lists 5.mov, the file is 5.MOV
    for _, r in pairs.iterrows():
        po, pf = ag.analyze(str(find(r.video)))["p"], ag.analyze(str(find(r.deepfake)))["p"]
        rows.append({"id": int(r.id), "original_p": round(po, 4), "face_swapped_p": round(pf, 4)}); print(rows[-1], flush=True)
    out = {"pairs": rows, "note": "face swaps are out of scope; a low probability on a face-swapped clip is expected and is not proof of authenticity"}
    Path("runs/faceswap_check.json").write_text(json.dumps(out, indent=1))
