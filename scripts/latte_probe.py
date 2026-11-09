"""Why is Latte missed? Test whether the detector keys on resampling / encoding history rather than generation.

Latte clips are native 256x256, 8 fps, 2 s, ~1.8 Mbit/s (near-lossless at that size). GenVideo reals are 640x360, 24 fps,
~0.7 Mbit/s, so the normalisation pipeline area-downscales them by 1.4x while Latte frames pass through unscaled.
We swap that history across classes and watch the deployed model's probability move:

  real_native256   test reals re-encoded like Latte          (if FPR jumps: native-256 history looks *fake*)
  fake_native256   held-out Sora 2 / Veo 3 / Wan 2 re-encoded like Latte   (if recall drops: native-256 history looks *real*)
  latte_upscaled   Latte upscaled to 640x640 at 24 fps, ~real bitrate per pixel  (if recall rises: history explains the misses)
  pexels_as_gv     Pexels reals (a non-GenVideo source, 96 % flagged fake) re-encoded like GenVideo reals: 640x360, 24 fps,
                   CRF 28 (if FPR collapses: encoding / resolution history, not content, drives the false alarms)
  plus the unmodified controls. Only the four generators held out from the deployed model are used.

  python scripts/latte_probe.py [N]      -> runs/latte_probe.json, runs/latte_probe_scores.csv
"""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.tools.suite2 import Suite2

NATIVE256 = ["-t", "2", "-vf", "fps=8,crop='min(iw,ih)':'min(iw,ih)',scale=256:256:flags=bicubic", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p"]
AS_GV = ["-t", "6", "-vf", "scale=640:360:force_original_aspect_ratio=increase,crop=640:360,fps=24", "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p"]
UPSCALE = ["-vf", "scale=640:640:flags=bicubic,fps=24", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p"]


def run(ag, path, args, td):
    if args is not None:
        dst = Path(td) / "v.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-an", *args, str(dst)], check=True); path = str(dst)
    return ag.analyze(path)["p"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    df = pd.read_csv("data/manifest/synthetic.csv"); rng = np.random.default_rng(11)
    pick = lambda m, k: rng.choice(np.where(m)[0], k, replace=False)
    reals = pick((df.label == 0) & (df.split == "test"), n)
    fakes = np.concatenate([pick(df.generator == g, n // 3) for g in ("Sora2", "Veo3", "Wan2")])
    latte = pick(df.generator == "Latte", n)
    plan = {"real": (reals, None), "real_native256": (reals, NATIVE256), "fake": (fakes, None), "fake_native256": (fakes, NATIVE256),
            "latte": (latte, None), "latte_upscaled": (latte, UPSCALE)}
    px = pd.read_csv("data/manifest/real2.csv").query("source == 'pexels'").sort_values("order").head(n)
    df = pd.concat([df, pd.DataFrame({"video_id": "pexels/" + px.path.str.split("/").str[-1], "path": px.path, "generator": "pexels_real", "label": 0})],
                   ignore_index=True)
    pix = np.arange(len(df) - len(px), len(df)); plan.update(pexels=(pix, None), pexels_as_gv=(pix, AS_GV))
    ag = Agent(Suite2(), "run_all", use_cm=False, all_windows=True); rows, out = [], {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        for name, (idx, args) in plan.items():
            P = []
            for i in idx:
                try: P.append(run(ag, df.path.iloc[i], args, td))
                except Exception as e: print("FAIL", name, df.path.iloc[i], e, flush=True); P.append(np.nan)
            P = np.array(P); rows += [(name, df.video_id.iloc[i], df.generator.iloc[i], p) for i, p in zip(idx, P)]
            out[name] = {"n": int(np.isfinite(P).sum()), "flagged_fake": float(np.nanmean(P >= 0.5)), "median_p": float(np.nanmedian(P)),
                         "mean_logit": float(np.nanmean(np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4)))))}
            print(f"{name:15s} n={out[name]['n']}  flagged fake {out[name]['flagged_fake']*100:5.1f}%  median p {out[name]['median_p']:.3f}  mean logit {out[name]['mean_logit']:+.2f}", flush=True)
    pd.DataFrame(rows, columns=["condition", "video_id", "generator", "p"]).to_csv("runs/latte_probe_scores.csv", index=False)
    Path("runs/latte_probe.json").write_text(json.dumps(out, indent=1))
