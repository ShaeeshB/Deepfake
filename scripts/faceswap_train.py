"""Face-manipulation probe: can the system's frozen CLIP features, taken on the FACE instead of the whole frame, detect face swaps
and re-enactment? (The deployed detector cannot: runs/ffpp_check.json, AUC 0.52-0.64.)

Features: scripts/extract_faces.py (16 face crops per video). Model: the system's linear-probe recipe (standardise + class-balanced
logistic regression) on frames; a video's logit is the mean of its frame logits, Platt-scaled on the validation split.
Training: FF++ c23 official train split, the originals vs 4 methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures), every 2nd
face crop (8 of 16 per video; memory); C is chosen on the official val split. RECIPE adds training data (scripts/extract_faces.py):
  clean    FF++ only
  aug      + degraded copies of the train and val videos (val then includes them too, so C and Platt see degraded video)
  sbi      + self-blended pseudo-fakes from the train originals, half degraded (flawed: only fakes degraded -> "degraded = fake")
  aug+sbi  both
  sbi0, aug+sbi0  the same with undegraded pseudo-fakes (ffpp_sbi_clean)
  <recipe>+reals  + the system's real clips of every other source (extract_faces.py reals; manifest train split for training, val
           for C and Platt): FF++ originals alone are news-style faces, so everyday faces were flagged (27 %, runs/face_combined.json)
Threshold: 0.5, or for +reals recipes the lowest P >= 0.5 that flags at most TARGET_FPR of the validation real clips (no face = not
flagged), stored in the model; rates and recall below are at that threshold.
FaceShifter and DeeperForensics are never trained on in any recipe.
Degraded tests (ffpp_testaug, both classes degraded with the training degradations but other draws): each method against the
degraded test originals, the flag rate on degraded real videos, and DeeperForensics against degraded reals. Comparing distorted
DeeperForensics fakes with CLEAN reals rewards any model that flags degradation itself, so both comparisons are reported. Tests (all against the 140 FF++ test-split originals):
  seen methods       the same 4 methods, test split
  unseen method      FaceShifter (never trained on)
  unseen dataset     DeeperForensics-1.0, 11 variants, fakes built on FF++ test-split videos only (no background seen in training)
  DeepFakeDetection  recall only (its actors' real recordings are not in the download)
  leave-one-method-out over the 5 FF++ methods (train on 4 + originals, test the 5th)
Every test row also carries the deployed system's AUC on the same clips (runs/ffpp_scores.csv, runs/deeperforensics_scores.csv).

  python scripts/faceswap_train.py [ml|final|both] [RECIPE]   -> runs/faceswap_probe[_FEAT][_RECIPE].json, models/...joblib
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deepfake.eval.metrics import bootstrap_ci, summary
from deepfake.tools.fusion_select import balanced_weights

FEAT = sys.argv[1] if len(sys.argv) > 1 else "ml"
RECIPE = sys.argv[2] if len(sys.argv) > 2 else "clean"
assert RECIPE.removesuffix("+reals") in ("clean", "aug", "sbi", "aug+sbi", "sbi0", "aug+sbi0"), RECIPE
SBI_DS, REALS = ("ffpp_sbi_clean" if "sbi0" in RECIPE else "ffpp_sbi"), RECIPE.endswith("+reals")
TARGET_FPR = 0.02
SEEN, UNSEEN, CS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"], "FaceShifter", (0.0003, 0.001, 0.003, 0.01, 0.03)
ROOT, FFPP = Path("data/processed/faceswap"), Path("data/raw/FaceForensics++_C23")


def split_of():
    sp = {s: {i for pr in json.loads((FFPP / "splits" / f"{s}.json").read_text()) for i in pr} for s in ("train", "val", "test")}
    assert not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"])
    return {i: s for s, ids in sp.items() for i in ids}


def load():
    sp, rows, X = split_of(), [], []
    m = pd.read_csv("data/manifest/synthetic.csv"); rsplit = {(s, Path(q).stem): sp_ for s, q, sp_ in zip(m.source_dataset, m.path, m.split)}
    for f in sorted(ROOT.glob("*/*/*.npz")):
        ds, v, c = f.parts[-3], f.parent.name, f.stem; z = np.load(f)
        x = {"ml": z["ml"], "final": z["final"], "both": np.c_[z["ml"], z["final"]]}[FEAT]
        if ds == "reals": split = rsplit[(v, c)]                                   # other real sources: the manifest split
        elif ds == "ffpp" and v == "DeepFakeDetection": split = "dfd"
        else:
            split = sp[c[:3]]
            if ds != "df" and v not in ("original", "sbi"): assert sp[c[4:7]] == split, c       # both videos of a pair share the split
        rows.append(dict(ds=ds, variant=v, clip=c, split=split, label=int(v != "original" and ds != "reals"), n=len(x))); X.append(x)
    return pd.DataFrame(rows), X


def selection(meta, methods, split):
    """Training/validation videos of the recipe: originals + `methods` (+ their degraded copies) (+ self-blended fakes)."""
    ok = meta.variant.isin(methods + ["original"]) & ((meta.ds == "ffpp") | ((meta.ds == "ffpp_aug") & ("aug" in RECIPE)))
    if "sbi" in RECIPE and split == "train": ok |= meta.ds == SBI_DS
    if REALS: ok |= meta.ds == "reals"
    return ok & (meta.split == split)


def fit(meta, X, sel, C):
    idx = np.where(sel & (meta.n > 0))[0]; Xs = [X[i][::2] for i in idx]
    Xf = np.concatenate(Xs).astype(np.float32); yf = np.repeat(meta.label.values[idx], [len(x) for x in Xs]); del Xs
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(Xf, yf)


def logits(pipe, X, idx):
    return np.array([pipe.decision_function(X[i].astype(np.float32)).mean() if len(X[i]) else 0.0 for i in idx])   # no face: neutral


def pick_threshold(p, n_all, target=TARGET_FPR):
    """Lowest threshold >= 0.5 flagging at most target * n_all of the clips whose face probabilities are p."""
    for t in np.unique(np.r_[0.5, p[p >= 0.5]]):
        if (p >= t).sum() <= target * n_all: return float(t)
    return float(np.nextafter(p.max(), 1))


def system_auc(real_clips, fake_clips, fake_csv, fake_variant):
    """The deployed detector's AUC on the same clips (it saw neither dataset)."""
    ff = pd.read_csv("runs/ffpp_scores.csv"); fk = pd.read_csv(fake_csv)
    r = ff[(ff.variant == "original") & ff["clip"].str[:-4].isin(real_clips)].p
    f = fk[(fk.variant == fake_variant) & fk["clip"].str[:-4].isin(fake_clips)].p
    return float(roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f])) if len(r) and len(f) else None


if __name__ == "__main__":
    t0 = time.time(); meta, X = load(); ff = meta.ds == "ffpp"
    print(meta.groupby(["ds", "variant", "split"]).size().unstack(fill_value=0), f"\nno face: {(meta.n == 0).sum()} videos", flush=True)
    val = np.where(selection(meta, SEEN, "val"))[0]; yv = meta.label.values[val]
    print(f"recipe {RECIPE}: {selection(meta, SEEN, 'train').sum()} training videos, {len(val)} validation videos", flush=True)
    best = None
    for C in CS:
        pipe = fit(meta, X, selection(meta, SEEN, "train"), C); a = roc_auc_score(yv, logits(pipe, X, val))
        print(f"C={C}: val AUC {a:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if best is None or a > best[0]: best = (a, C, pipe)
    _, C, pipe = best
    platt = LogisticRegression().fit(logits(pipe, X, val)[:, None], yv, sample_weight=balanced_weights(yv))
    prob = lambda idx: platt.predict_proba(logits(pipe, X, idx)[:, None])[:, 1]
    other = lambda split: np.where((meta.ds == "reals") & meta.split.isin(split))[0]
    flags = lambda idx, t: float(((prob(idx) >= t) & (meta.n.values[idx] > 0)).mean())          # no face: not flagged
    rv = other(["val"]); T = pick_threshold(prob(rv[meta.n.values[rv] > 0]), len(rv)) if REALS else 0.5

    reals = np.where(ff & (meta.variant == "original") & (meta.split == "test"))[0]; pr = prob(reals); rclips = set(meta["clip"].values[reals])
    res = {"feature": FEAT, "recipe": RECIPE, "C": C, "val_auc": best[0], "n_test_reals": len(reals), "threshold": T,
           "real_fpr": float((pr >= T).mean()), "tests": {}}
    for k, sp_ in (("other_reals_val_flagged", ["val"]), ("other_reals_test_flagged", ["test", "test2"])):
        if len(other(sp_)): res[k] = flags(other(sp_), T)
    print(f"threshold {T:.3f}; flagged at it: FF++ test originals {res['real_fpr']:.3f}, other real clips val "
          f"{res.get('other_reals_val_flagged', float('nan')):.3f} test {res.get('other_reals_test_flagged', float('nan')):.3f}", flush=True)

    def test(name, fidx, fake_csv=None, fake_variant=None, ridx=None):
        rp = pr if ridx is None else prob(ridx)
        y = np.r_[np.zeros(len(rp)), np.ones(len(fidx))]; p = np.r_[rp, prob(fidx)]
        s = summary(y, p, T); lo, hi = bootstrap_ci(y, p)
        s.update(auc_ci=[lo, hi], n_fake=len(fidx),
                 system_auc=system_auc(rclips, set(meta["clip"].values[fidx]), fake_csv, fake_variant) if fake_csv and ridx is None else None)
        res["tests"][name] = s
        print(f"{name:38s} n={len(fidx):4d}  AUC {s['auc']:.3f} [{lo:.3f}, {hi:.3f}]  recall {s['tpr']:.3f}  bal.acc {s['bal_acc']:.3f}"
              + (f"  (deployed system AUC {s['system_auc']:.3f})" if s["system_auc"] is not None else ""), flush=True)

    for m in SEEN + [UNSEEN]:
        test(f"ffpp/{m}" + (" (unseen method)" if m == UNSEEN else ""),
             np.where(ff & (meta.variant == m) & (meta.split == "test"))[0], "runs/ffpp_scores.csv", m)
    test("ffpp/seen methods pooled", np.where(ff & meta.variant.isin(SEEN) & (meta.split == "test"))[0])
    for v in sorted(meta.variant[meta.ds == "df"].unique()):
        test(f"deeperforensics/{v}", np.where((meta.ds == "df") & (meta.variant == v))[0], "runs/deeperforensics_scores.csv", v)
    dfd = np.where(ff & (meta.variant == "DeepFakeDetection"))[0]
    res["dfd_recall"] = float((prob(dfd) >= T).mean()); print(f"DeepFakeDetection recall (n={len(dfd)}): {res['dfd_recall']:.3f}", flush=True)

    ta = meta.ds == "ffpp_testaug"; dreals = np.where(ta & (meta.variant == "original"))[0]
    if len(dreals):
        res["degraded_real_fpr"] = float((prob(dreals) >= T).mean()); print(f"degraded real videos flagged: {res['degraded_real_fpr']:.3f}", flush=True)
        for m in SEEN + [UNSEEN]: test(f"degraded/ffpp/{m}", np.where(ta & (meta.variant == m))[0], ridx=dreals)
        for v in sorted(meta.variant[meta.ds == "df"].unique()): test(f"vs degraded reals/deeperforensics/{v}", np.where((meta.ds == "df") & (meta.variant == v))[0], ridx=dreals)

    res["lomo"] = {}                                                        # leave one FF++ method out, same C
    meths = SEEN + [UNSEEN]; e2e = np.where((meta.ds == "df") & (meta.variant == "end_to_end"))[0]
    for m in meths:
        p2 = fit(meta, X, selection(meta, [x for x in meths if x != m], "train"), C)
        held = np.where(ff & (meta.variant == m) & (meta.split == "test"))[0]; lr = logits(p2, X, reals)
        auc = lambda fi: float(roc_auc_score(np.r_[np.zeros(len(reals)), np.ones(len(fi))], np.r_[lr, logits(p2, X, fi)]))
        res["lomo"][m] = {"auc_heldout_method": auc(held), "auc_deeperforensics_end_to_end": auc(e2e) if len(e2e) else None}
        print(f"LOMO without {m:15s} AUC on {m}: {res['lomo'][m]['auc_heldout_method']:.3f}   on DF end_to_end: {res['lomo'][m]['auc_deeperforensics_end_to_end'] or float('nan'):.3f}", flush=True)

    tag = ("" if FEAT == "ml" else f"_{FEAT}") + ("" if RECIPE == "clean" else f"_{RECIPE}")
    Path(f"runs/faceswap_probe{tag}.json").write_text(json.dumps(res, indent=1))
    joblib.dump({"pipe": pipe, "platt": platt, "feature": FEAT, "recipe": RECIPE, "frames": 16, "margin": 1.3, "size": 224, "C": C, "threshold": T}, f"models/faceswap_probe{tag}.joblib")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
