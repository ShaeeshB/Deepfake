"""False-positive rate on real videos from sources that are NOT in GenVideo (README §8, limitation 1).

GenVideo's reals come from Kinetics-400 / Youku-mPLUG (MSR-VTT in its test set), so the new sources avoid all three:
  pexels  open-sora-pexels-subset (stock footage, mostly high resolution)
  hmdb51  divm/hmdb51 (low-resolution film / web clips)
  ssv2    Something-Something v2, 240p (hand-held phone footage)

Every clip goes through the deployed pipeline exactly as in robustness2.py (run-all agent, two windows, no case memory).
Features are extracted once per clip and scored by the augmentation-only model and the pre-augmentation model (neither saw any of these sources).

  python scripts/eval_real2.py prep          # extract / sample clips into data/raw/real2/<source>/clips, write data/manifest/real2.csv
  python scripts/eval_real2.py score [N]     # score up to N clips per source -> runs/real2_scores.csv (resumable)
  python scripts/eval_real2.py summary       # runs/real2_eval.json
"""
import json, subprocess, sys, tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

ROOT = Path("data/raw/real2"); MAN = Path("data/manifest/real2.csv"); OUT = Path("runs/real2_scores.csv")
MODELS = {"aug": "models/system2_aug.joblib", "noaug": "models/system2_noaug.joblib"}   # the two models measured before new reals were added to training
N_SSV2 = 1000


def probe(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    try:
        j = json.loads(p.stdout); s = j["streams"][0]; a, b = s["r_frame_rate"].split("/")
        return int(s["width"]), int(s["height"]), float(a) / float(b), float(j["format"]["duration"])
    except Exception:
        return 0, 0, 0.0, 0.0


def prep():
    rng = np.random.default_rng(7); rows = []
    clips = ROOT / "pexels" / "clips"; clips.mkdir(parents=True, exist_ok=True)
    for t in sorted((ROOT / "pexels" / "videos").glob("*.tar")):
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".mp4") and not (clips / Path(m.name).name).exists():
                    m.name = Path(m.name).name; tf.extract(m, clips)
    rows += [("pexels", p) for p in sorted(clips.glob("*.mp4"))]
    rows += [("hmdb51", p) for p in sorted((ROOT / "hmdb51").rglob("*.mp4"))]
    clips = ROOT / "ssv2" / "clips"; clips.mkdir(parents=True, exist_ok=True)
    tars = sorted((ROOT / "ssv2").glob("*.tar"))
    if tars:
        with tarfile.open(tars[0]) as tf:
            mem = [m for m in tf.getmembers() if m.isfile() and m.name.endswith((".webm", ".mp4"))]
            for i in sorted(rng.choice(len(mem), min(N_SSV2, len(mem)), replace=False)):
                m = mem[i]; m.name = Path(m.name).name
                if not (clips / m.name).exists(): tf.extract(m, clips)
    rows += [("ssv2", p) for p in sorted(clips.glob("*"))]
    df = pd.DataFrame(rows, columns=["source", "path"]); df["path"] = df.path.astype(str)
    df[["width", "height", "fps", "duration"]] = [probe(p) for p in df.path]
    df["order"] = np.random.default_rng(7).permutation(len(df))          # fixed random order for sub-sampling
    df.to_csv(MAN, index=False)
    print(df.groupby("source").agg(n=("path", "size"), w=("width", "median"), h=("height", "median"), fps=("fps", "median"), dur=("duration", "median")))


def score(n_per_source):
    from tqdm import tqdm
    from deepfake.agent.graph import Agent
    from deepfake.tools.suite2 import Suite2, window_features
    df = pd.read_csv(MAN); df = df[df.duration > 0].sort_values("order").groupby("source").head(n_per_source)
    done = set(pd.read_csv(OUT).path) if OUT.exists() else set()
    agents = {k: Agent(Suite2(p), "run_all", use_cm=False, all_windows=True) for k, p in MODELS.items()}
    tools = list(Suite2.ALL)
    with open(OUT, "a") as fh:
        if not done: fh.write("source,path," + ",".join(f"p_{k}" for k in MODELS) + "," + ",".join(f"aug_{t}" for t in tools) + "\n")
        for src, path in tqdm(list(zip(df.source, df.path)), mininterval=30):
            if path in done: continue
            cache = {}
            prov = lambda k, path=path, cache=cache: cache[k] if k in cache else cache.setdefault(k, window_features(path, 2.0 * k))
            try:
                out = {k: a.analyze(path, provider=prov) for k, a in agents.items()}
                per = [np.mean(out["aug"]["scores"].get(t, [np.nan])) for t in tools]
                fh.write(f"{src},{path}," + ",".join(f"{out[k]['p']:.5f}" for k in MODELS) + "," + ",".join(f"{v:.5f}" for v in per) + "\n")
            except Exception as e:
                print("FAIL", path, type(e).__name__, e, flush=True)
            fh.flush()


def summary():
    from deepfake.eval.metrics import summary as summ
    s = pd.read_csv(OUT); c = np.load("runs/system2_cache.npz"); c0 = np.load("runs/system2_cache_noaug.npz")
    man = pd.read_csv("data/manifest/synthetic.csv"); y = man.label.values
    out = {}
    for k, cache in (("aug", c), ("noaug", c0)):
        held = cache["held"]; p = cache["S_fusion_deployed"]; fk = p[y[held] == 1]; gv = p[y[held] == 0]
        out[k] = {"genvideo_test_reals": {"n": int(len(gv)), "fpr": float((gv >= 0.5).mean())}}
        for src, g in list(s.groupby("source")) + [("all_new", s)]:
            pr = g[f"p_{k}"].values; yy = np.r_[np.ones(len(fk)), np.zeros(len(pr))]
            r = summ(yy, np.r_[fk, pr])
            out[k][src] = {"n": int(len(pr)), "fpr": float((pr >= 0.5).mean()), "median_p": float(np.median(pr)),
                           "auc_vs_heldout_fakes": r["auc"], "bal_acc_vs_heldout_fakes": r["bal_acc"]}
        out[k]["per_tool_fpr"] = {src: {t[4:]: float((g[t] >= 0.5).mean()) for t in s.columns if t.startswith("aug_")}
                                  for src, g in s.groupby("source")} if k == "aug" else None
    Path("runs/real2_eval.json").write_text(json.dumps(out, indent=1))
    for k in out:
        print(k, "GenVideo test reals FPR", f"{out[k]['genvideo_test_reals']['fpr']*100:.2f}%")
        for src in [x for x in out[k] if x not in ("genvideo_test_reals", "per_tool_fpr")]:
            o = out[k][src]
            print(f"  {src:8s} n={o['n']:5d}  FPR {o['fpr']*100:5.1f}%  median p {o['median_p']:.3f}  AUC vs held-out fakes {o['auc_vs_heldout_fakes']:.3f}  bal.acc {o['bal_acc_vs_heldout_fakes']*100:.1f}%")


if __name__ == "__main__":
    {"prep": prep, "summary": summary}.get(sys.argv[1], lambda: score(int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9))()
