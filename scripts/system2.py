"""Improved system (CLIP + multi-layer CLIP tools, two windows, recompression / noise augmentation, new real sources; env vars in README §7).

  python scripts/system2.py logo     # leave-one-generator-out over all generators (macro average)
  python scripts/system2.py system   # four generators held out together, 3 seeds, deploys models/system2.joblib
Identical protocols to logo_eval.py / train_system.py so results are directly comparable. Nothing is tuned on held-out data.
"""
import itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, numpy as np
from sklearn.linear_model import LogisticRegression

from deepfake.eval.metrics import bootstrap_ci, summary
from deepfake.tools.system2 import ALL, BASE, CANDIDATES, OPTIONAL, V1_TOOLS, Data, Fitted, logit

from deepfake.tools.fusion_select import select_subset as _select

d = Data(); y, gen, sp = d.y, d.gen, d.sp; src = d.df.source_dataset.values
EXCL = [x for x in os.environ.get("EXCLUDE_REAL_SOURCES", "").split(",") if x]   # leave-one-real-source-out: drop these from training
real_test = np.where((y == 0) & (sp == "test"))[0]; real_pool = np.where((y == 0) & (sp == "train") & ~np.isin(src, EXCL))[0]
real_test2 = np.where((y == 0) & (sp == "test2"))[0]          # held-out halves of the non-GenVideo real sources (never trained on)
EXCL_GEN = [x for x in os.environ.get("EXCLUDE_GENERATORS", "").split(",") if x]   # e.g. ModelScope, to measure what it adds
TRAINABLE = (sp != "test") & (sp != "ext_test") & ~np.isin(gen, EXCL_GEN)       # ext_test = external benchmark clips, never trained on
HELD = [x for x in os.environ.get("HOLD_OUT", "Sora2,Veo3,Latte,Wan2").split(",") if x]   # system mode: generators held out together
fake_pool = np.where((y == 1) & TRAINABLE)[0]
ext_fake = np.where((y == 1) & (sp == "ext_test"))[0]          # GenVidBench (cross-dataset) fakes + the ModelScope test half
EXTRA = np.concatenate([real_test2, ext_fake])                  # scored with every model alongside the held-out set
print("windows", d.windows, "aug", d.aug, "train reals by source", dict(zip(*np.unique(src[real_pool], return_counts=True))), "excluded", EXCL, flush=True)


def oof_scores(tr, seed, tools):
    gens = sorted(set(gen[tr][y[tr] == 1])); grp = {g: i % 4 for i, g in enumerate(gens)}
    fold = np.array([grp[gen[i]] if y[i] == 1 else np.random.default_rng(int(i)).integers(0, 4) for i in tr])
    oof = {t: np.zeros(len(tr)) for t in tools}; oof["cm"] = np.zeros(len(tr))
    for k in range(4):
        trk, prk = tr[fold != k], tr[fold == k]
        for t in tools: oof[t][fold == k] = Fitted(d, t, trk, seed).predict(prk)
        oof["cm"][fold == k] = (d.mean_clip[prk] @ d.mean_clip[trk[y[trk] == 1]].T).max(1)      # case-memory similarity, fold-out memory
    oof["fold"] = fold
    return oof


def select_subset(oof, tr):
    """Nested-CV fusion tool selection on the training OOF scores (deepfake.tools.fusion_select)."""
    return _select(oof, y[tr], oof["fold"], BASE, OPTIONAL)


def fit_fusion(oof, tr, tools):
    w = np.where(y[tr] == 1, 0.5 / (y[tr] == 1).mean(), 0.5 / (y[tr] == 0).mean())
    return LogisticRegression(C=1.0, max_iter=1000).fit(np.stack([logit(oof[t]) for t in sorted(tools)], 1), y[tr], sample_weight=w)


def export(models, oof, tr, path=None, deploy_tools=None):
    path = path or os.environ.get("EXPORT", "models/system2.joblib")
    import time, torch
    w = np.where(y[tr] == 1, 0.5 / (y[tr] == 1).mean(), 0.5 / (y[tr] == 0).mean()); fusion = {}
    for r in range(len(OPTIONAL) + 1):
        for opt in itertools.combinations(OPTIONAL, r):
            tools = BASE + opt; F = np.stack([logit(oof[t]) for t in sorted(tools)], 1); k = "+".join(sorted(tools))
            fusion[k] = LogisticRegression(C=1.0, max_iter=1000).fit(F, y[tr], sample_weight=w)
            fusion[k + "|cm"] = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[F, oof["cm"]], y[tr], sample_weight=w)
    tools = {t: (m.b, m.kind, ({k: v.cpu() for k, v in m.m.state_dict().items()} if m.kind == "head" else m.m)) for t, m in models.items()}
    joblib.dump(dict(tools=tools, fusion=fusion, meta=dict(version="synth2-" + time.strftime("%Y%m%d"), held_out=HELD, pool_size=int(len(tr)),
                                                       deploy_tools=list(deploy_tools) if deploy_tools else None),
                     case_memory=d.mean_clip[tr[y[tr] == 1]].astype(np.float32)), path)


def apply(fus, S, tools): return fus.predict_proba(np.stack([logit(S[t]) for t in sorted(tools)], 1))[:, 1]


SUBSETS = {"fusion_all": CANDIDATES, "fusion_v1tools": V1_TOOLS,
           "fusion_clip_ml": V1_TOOLS + ("ml_univfd", "ml_head"), 
           "fusion_deployed": ALL}


def run(tr, held, seed, extra=None):
    """extra: additional rows (new-source test reals) scored by the same models; returned as S["extra"] (dict of arrays)."""
    oof = oof_scores(tr, seed, CANDIDATES); sel, _ = select_subset(oof, tr)
    subsets = {**SUBSETS, "fusion_selected": sel}; fus = {k: fit_fusion(oof, tr, s) for k, s in subsets.items()}
    ix = held if extra is None or not len(extra) else np.concatenate([held, extra])
    models = {t: Fitted(d, t, tr, seed) for t in CANDIDATES}; S = {t: m.predict(ix) for t, m in models.items()}
    for k, s in subsets.items(): S[k] = apply(fus[k], S, s)
    if len(ix) > len(held):
        E = {k: v[len(held):] for k, v in S.items()}; S = {k: v[:len(held)] for k, v in S.items()}; S["extra"] = E
    S["selected_tools"] = sel
    return models, oof, S


def real2_fpr(E, ix):
    """False-positive rate at 0.5 on the held-out halves of the new real sources, per source, for the fusion variants.
    E / ix may also contain the external fakes (EXTRA); only the real rows are used here."""
    r = y[ix] == 0
    return {k: {s: float((E[k][r & (src[ix] == s)] >= 0.5).mean()) for s in np.unique(src[ix][r])} | {"all": float((E[k][r] >= 0.5).mean())}
            for k in list(SUBSETS) + ["fusion_selected"]}


def ext_tpr(E, ix):
    """Recall at 0.5 on the external / cross-dataset fakes, per generator, for the deployed fusion and the best single tool."""
    f = y[ix] == 1
    return {k: {g: float((E[k][f & (gen[ix] == g)] >= 0.5).mean()) for g in np.unique(gen[ix][f])} for k in ("fusion_all", "synth_video")} if f.any() else {}


def save_scores(path, held, S, extra=None, E=None):
    np.savez(path, held=held, **{f"S_{k}": v for k, v in S.items() if isinstance(v, np.ndarray)},
             **({"extra": extra, **{f"E_{k}": v for k, v in E.items()}} if E is not None else {}))


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    print("external test fakes:", dict(zip(*np.unique(gen[ext_fake], return_counts=True))) if len(ext_fake) else "none", "| excluded generators:", EXCL_GEN, flush=True)
    if mode == "logo":
        res = {}; seed = int(os.environ.get("LOGO_SEED", "0")); tag = os.environ.get("TAG", ""); scores = {}
        for g in sorted(set(gen[fake_pool])):                       # generators with training rows (external-only ones are not folds)
            tr = np.concatenate([fake_pool[gen[fake_pool] != g], real_pool]); held = np.concatenate([np.where(gen == g)[0], real_test])
            _, _, S = run(tr, held, seed, EXTRA); yh = y[held]
            E = S.pop("extra", None); sel = S.pop("selected_tools"); res[g] = {k: summary(yh, v) for k, v in S.items()}; res[g]["selected_tools"] = list(sel)
            if E is not None: res[g]["real2_fpr"] = real2_fpr(E, EXTRA); res[g]["ext_tpr"] = ext_tpr(E, EXTRA)
            scores[g] = (held, S["fusion_all"])
            np.savez(f"runs/logo2_scores{tag}_seed{seed}.npz", **{f"held_{k}": v[0] for k, v in scores.items()}, **{f"p_{k}": v[1] for k, v in scores.items()})
            r = res[g]["fusion_all"]
            print(f"{g:13s} fusion_all AUC {r['auc']:.3f} TPR {r['tpr']:.3f} TNR {r['tnr']:.3f} bal {r['bal_acc']:.3f} | v1tools bal {res[g]['fusion_v1tools']['bal_acc']:.3f} | {time.time()-t0:.0f}s", flush=True)
            Path(f"runs/logo2_results{tag}.json" if tag or seed else "runs/logo2_results.json").write_text(json.dumps(res, indent=1))
        print("\nMEAN over generators (macro):")
        for k in list(CANDIDATES) + list(SUBSETS) + ["fusion_selected"]:
            m = {q: np.mean([res[g][k][q] for g in res]) for q in ("auc", "tpr", "tnr", "bal_acc", "ece")}
            print(f"  {k:15s} AUC {m['auc']:.3f}  TPR {m['tpr']:.3f}  TNR {m['tnr']:.3f}  bal.acc {m['bal_acc']:.3f}  ECE {m['ece']:.3f}")
    else:
        # HOLD_OUT="" trains on every generator (the release model): it is then scored on the GenVideo test split (seen generators,
        # unseen clips), and EXTRA still gives the new-source test2 false-positive rate and GenVidBench recall, none of them trained on.
        tr = np.concatenate([np.where((y == 1) & TRAINABLE & ~np.isin(gen, HELD))[0], real_pool])
        held_fake = np.where(np.isin(gen, HELD))[0] if HELD else np.where((y == 1) & (sp == "test"))[0]
        held = np.concatenate([held_fake, real_test]); yh = y[held]; out = {"held_out": HELD, "train_size": int(len(tr))}
        import os
        for seed in [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]:
            models, oof, S = run(tr, held, seed, EXTRA); sel = S.pop("selected_tools"); E = S.pop("extra", None)
            out[seed] = {k: summary(yh, v) for k, v in S.items()}; out[seed]["selected_tools"] = list(sel)
            save_scores(f"runs/system2_scores{os.environ.get('TAG', '')}_seed{seed}.npz", held, S, EXTRA, E)
            if E is not None:
                out[seed]["real2_fpr"] = real2_fpr(E, EXTRA); out[seed]["ext_tpr"] = ext_tpr(E, EXTRA)
                if out[seed]["ext_tpr"]: print("  external fakes recall (fusion): " + "  ".join(f"{g} {v*100:.1f}%" for g, v in out[seed]["ext_tpr"]["fusion_all"].items()), flush=True)
                print(f"  new-source test reals FPR (deployed fusion): " + "  ".join(f"{k} {v*100:.1f}%" for k, v in out[seed]["real2_fpr"]["fusion_deployed"].items()), flush=True)
            for k in list(SUBSETS) + ["fusion_selected"]: out[seed][k]["auc_ci"] = bootstrap_ci(yh, S[k])
            print(f"seed {seed} ({time.time()-t0:.0f}s): " + "  ".join(f"{k} AUC {out[seed][k]['auc']:.3f} bal {out[seed][k]['bal_acc']:.3f} tpr {out[seed][k]['tpr']:.3f}" for k in list(SUBSETS) + ["fusion_selected"]) + f"  selected={'+'.join(sel)}", flush=True)
            if seed == 0:
                # ablations on seed 0: window count and augmentation, per tool, no refitting of fusion
                no_aug = {t: Fitted(d, t, tr, 0, use_aug=False).predict(held) for t in ("clip_univfd", "synth_video", "ml_univfd")}
                out["ablation_noaug"] = {t: summary(yh, p) for t, p in no_aug.items()}
                d_windows = d.windows; d.windows = ["w0"]
                w0 = {t: models[t].predict(held) for t in ("clip_univfd", "synth_video", "ml_univfd")}
                d.windows = d_windows; out["ablation_w0_only"] = {t: summary(yh, p) for t, p in w0.items()}
                for t in no_aug: print(f"  ablation {t}: full AUC {out[0][t]['auc']:.3f} bal {out[0][t]['bal_acc']:.3f} | no-aug AUC {out['ablation_noaug'][t]['auc']:.3f} bal {out['ablation_noaug'][t]['bal_acc']:.3f} | w0-only AUC {out['ablation_w0_only'][t]['auc']:.3f} bal {out['ablation_w0_only'][t]['bal_acc']:.3f}", flush=True)
                np.savez(f"runs/system2_cache{os.environ.get('TAG', '')}.npz", held=held, **{f"S_{k}": v for k, v in S.items()})
                joblib.dump(dict(oof=oof, tr=tr), f"runs/system2_oof{os.environ.get('TAG', '')}.joblib"); export(models, oof, tr, deploy_tools=sel if os.environ.get("DEPLOY_SELECTED") else None)
            Path(os.environ.get("OUT", "runs/system2_eval.json")).write_text(json.dumps(out, indent=1))
        print("\nmean ± std over 3 seeds")
        for k in list(CANDIDATES) + list(SUBSETS) + ["fusion_selected"]:
            seeds = [s for s in out if isinstance(s, int)]
            a = [out[s][k]["auc"] for s in seeds]; b = [out[s][k]["bal_acc"] for s in seeds]
            print(f"  {k:15s} AUC {np.mean(a):.3f}±{np.std(a):.3f}  bal.acc {np.mean(b):.3f}±{np.std(b):.3f}")
