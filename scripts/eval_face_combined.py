"""The deployed system with the face-manipulation check added (deepfake.cli.analyze: flagged if either check flags; README §6.13).

  false positives  the face check alone, the full-generation check alone (v1.0, runs/system2_scores_final_seed0.npz) and either,
                   per real source, on the system's held-out real clips (features: scripts/extract_faces.py reals) and on the
                   140 FF++ test originals (system scores: runs/ffpp_scores.csv)
  recall           the same three on the FF++ test fakes (5 methods) and on DeeperForensics (11 variants, FF++ test targets)
Face probabilities are recomputed from the stored features with deepfake.tools.face.FaceCheck.prob (test: tests/test_face_check.py).
The face check flags at the model's threshold (deepfake.tools.face). Clips with no face get no face flag. Only clips with a system score count in the "system" and "either" columns.

  [DEEPFAKE_FACE_MODEL=models/...joblib] [OUT=runs/face_combined_X.json] python scripts/eval_face_combined.py   -> runs/face_combined.json
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd

from deepfake.tools.face import DEFAULT_THRESHOLD, FACE_MODEL

R = Path("data/processed/faceswap")
m = joblib.load(FACE_MODEL); T = float(m.get("threshold", DEFAULT_THRESHOLD))


def face_p(f):
    x = np.load(f)[m["feature"]]
    return float(m["platt"].predict_proba([[m["pipe"].decision_function(x.astype(np.float32)).mean()]])[0, 1]) if len(x) else np.nan


def rates(face, sys_):
    face, sys_ = np.asarray(face, float), np.asarray(sys_, float); has = ~np.isnan(sys_); fflag = face >= T    # NaN face -> not flagged
    return dict(n=int(len(face)), n_with_system=int(has.sum()), face_found=float(np.mean(~np.isnan(face))), face=float(fflag.mean()),
                system=float((sys_[has] >= 0.5).mean()) if has.any() else None, either=float((fflag[has] | (sys_[has] >= 0.5)).mean()) if has.any() else None)


if __name__ == "__main__":
    man = pd.read_csv("data/manifest/synthetic.csv"); z = np.load("runs/system2_scores_final_seed0.npz")
    sysp = dict(zip(np.r_[z["held"], z["extra"]], np.r_[z["S_fusion_deployed"], z["E_fusion_deployed"]]))
    rows = man[(man.label == 0) & man.split.isin(["test", "test2"]) & (man.source_dataset != "ffpp")]
    out = {"face_model": FACE_MODEL.name, "face_threshold": T, "real_fpr": {}, "fake_recall": {}}
    allf, alls = [], []
    for s, g in rows.groupby("source_dataset"):
        fp = [face_p(R / "reals" / s / f"{Path(p).stem}.npz") for p in g.path]; sp = [sysp.get(i, np.nan) for i in g.index]
        out["real_fpr"][s] = rates(fp, sp); allf += fp; alls += sp
    out["real_fpr"]["all sources"] = rates(allf, alls)
    test = {i for pr in json.loads(Path("data/raw/FaceForensics++_C23/splits/test.json").read_text()) for i in pr}
    ff, dfs = pd.read_csv("runs/ffpp_scores.csv"), pd.read_csv("runs/deeperforensics_scores.csv")
    def block(ds, variant, scores, keep=lambda c: True):
        fs = sorted(f for f in (R / ds / variant).glob("*.npz") if keep(f.stem)); sc = scores[scores.variant == variant].set_index("clip").p
        return rates([face_p(f) for f in fs], [sc.get(f.stem + ".mp4", np.nan) for f in fs])
    out["real_fpr"]["ffpp test originals"] = block("ffpp", "original", ff, lambda c: c[:3] in test)
    for v in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]:
        out["fake_recall"][f"ffpp/{v}"] = block("ffpp", v, ff, lambda c: c[:3] in test)
    for v in sorted(p.name for p in (R / "df").iterdir()): out["fake_recall"][f"deeperforensics/{v}"] = block("df", v, dfs)
    Path(os.environ.get("OUT", "runs/face_combined.json")).write_text(json.dumps(out, indent=1))
    for part, title in (("real_fpr", "FALSE-POSITIVE RATE on real clips"), ("fake_recall", "RECALL on face-manipulated fakes")):
        print(f"\n{title}   (face check / full-generation check / either)")
        for k, r in out[part].items():
            print(f"  {k:42s} n={r['n']:5d}  face found {r['face_found']:.0%}   {r['face']:.3f} / {r['system'] if r['system'] is None else round(r['system'], 3)} / {r['either'] if r['either'] is None else round(r['either'], 3)}")
