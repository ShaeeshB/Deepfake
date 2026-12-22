"""Write models/calibration/reference_system2.json: the deployed model's fused probabilities on the fakes of the four generators it
never saw (Sora 2, Veo 3, Latte, Wan 2; runs/system2_scores_final_seed0.npz is the evaluation of models/system2.joblib).
`deepfake calibrate` uses them to estimate fake recall at a per-domain threshold (deepfake.calibrate.reference_fakes).

  python scripts/make_calibration_reference.py
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd

from deepfake.calibrate import CAL_DIR, model_sha256

MODEL, SCORES = Path("models/system2.joblib"), Path("runs/system2_scores_final_seed0.npz")

if __name__ == "__main__":
    held_out = joblib.load(MODEL)["meta"]["held_out"]
    man = pd.read_csv("data/manifest/synthetic.csv"); z = np.load(SCORES); h = z["held"]
    gen = man.generator.values[h]; fake = man.label.values[h] == 1
    assert set(gen[fake]) == set(held_out), (set(gen[fake]), held_out)       # the scores must be of this model's held-out generators
    p = z["S_fusion_deployed"][fake]; counts = pd.Series(gen[fake]).value_counts().to_dict()
    ref = {"model": str(MODEL), "model_sha256": model_sha256(MODEL), "generators": held_out,
           "description": f"{len(p)} fakes from generators the model never saw ({', '.join(f'{g} {n}' for g, n in counts.items())})",
           "probs": [round(float(x), 5) for x in p]}
    CAL_DIR.mkdir(parents=True, exist_ok=True); out = CAL_DIR / f"reference_{MODEL.stem}.json"
    out.write_text(json.dumps(ref)); print(out, ref["description"], f"recall at 0.5: {np.mean(p >= 0.5):.3f}")
