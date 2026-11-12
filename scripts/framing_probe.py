"""Framing probe (README §8, scope): how do vertical video, letterboxing, pillarboxing, social-media "blurred background" framing and
very low resolution change the verdict? None of these framings was measured before.

The same clips are re-framed with ffmpeg and scored by the deployed pipeline (run-all agent, two windows, no case memory), so every
difference is the framing alone. Clips: held-out generators (Sora 2, Veo 3, Wan 2, Latte; never trained on by the v1.0 model),
GenVideo test reals and held-out halves of the new real sources (test2).

  vertical_crop   9:16 portrait cut from the centre of a landscape clip, at 1080x1920 (how a phone app reframes landscape video)
  vertical_blur   the whole landscape clip centred in a 1080x1920 frame over a blurred, enlarged copy of itself (social-media style)
  letterbox       scaled into a 2.39:1 cinema frame with black bars top and bottom, 1920x1080
  pillarbox       centre 4:3 cut placed in a 16:9 frame with black side bars, 1920x1080
  lowres_144p     downscaled to 144 lines (256x144 for 16:9), CRF 28
  lowres_96p      downscaled to 96 lines, CRF 28

  python scripts/framing_probe.py [N] [TAG]   -> runs/framing_probe[TAG].json, runs/framing_probe_scores[TAG].csv
  (DEEPFAKE_MODEL=path scores a model other than models/system2.joblib)
"""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.tools.suite2 import Suite2

ENC = ["-t", "6", "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
LOW = lambda h: ["-t", "6", "-an", "-vf", f"scale=-2:{h}:flags=area", "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p"]
FRAMINGS = {
    "native": None,
    "vertical_crop": ["-vf", "crop='min(iw,ih*9/16)':ih,scale=1080:1920:flags=bicubic,setsar=1", *ENC],
    "vertical_blur": ["-filter_complex", "[0:v]split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:2[bg];"
                      "[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1", *ENC],
    "letterbox": ["-vf", "scale=1920:804:force_original_aspect_ratio=increase,crop=1920:804,pad=1920:1080:0:138:black,setsar=1", *ENC],
    "pillarbox": ["-vf", "crop='min(iw,ih*4/3)':ih,scale=1440:1080,pad=1920:1080:240:0:black,setsar=1", *ENC],
    "lowres_144p": LOW(144),
    "lowres_96p": LOW(96),
}


def score(ag, path, args, td):
    if args is not None:
        dst = Path(td) / "v.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, *args, str(dst)], check=True); path = str(dst)
    return ag.analyze(path)["p"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
    df = pd.read_csv("data/manifest/synthetic.csv"); rng = np.random.default_rng(13)
    pick = lambda m, k: rng.choice(np.where(m)[0], min(k, int(m.sum())), replace=False)
    groups = {"fake": np.concatenate([pick(df.generator == g, n // 4) for g in ("Sora2", "Veo3", "Wan2", "Latte")]),
              "real_genvideo": pick((df.label == 0) & (df.split == "test"), n // 2),
              "real_new_sources": pick((df.label == 0) & (df.split == "test2"), n // 2)}
    ag = Agent(Suite2(), "run_all", use_cm=False, all_windows=True); rows, out = [], {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        for fname, args in FRAMINGS.items():
            for gname, idx in groups.items():
                P = []
                for i in idx:
                    try: P.append(score(ag, df.path.iloc[i], args, td))
                    except Exception as e: print("FAIL", fname, df.path.iloc[i], str(e)[:120], flush=True); P.append(np.nan)
                P = np.array(P); rows += [(fname, gname, df.video_id.iloc[i], df.generator.iloc[i], p) for i, p in zip(idx, P)]
                out.setdefault(fname, {})[gname] = {"n": int(np.isfinite(P).sum()), "flagged_fake": float(np.nanmean(P >= 0.5)), "median_p": float(np.nanmedian(P))}
                print(f"{fname:14s} {gname:17s} n={out[fname][gname]['n']:3d}  flagged fake {out[fname][gname]['flagged_fake']*100:5.1f}%  median p {out[fname][gname]['median_p']:.3f}", flush=True)
            pd.DataFrame(rows, columns=["framing", "group", "video_id", "generator", "p"]).to_csv(f"runs/framing_probe_scores{TAG}.csv", index=False)
            Path(f"runs/framing_probe{TAG}.json").write_text(json.dumps(out, indent=1))
