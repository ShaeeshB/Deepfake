"""Whole-video scan (README 6.15): does scanning every 2 s window find generated content after the first ~4 s, and at what cost
in false alarms on long real videos?

Test clips (all from held-out data of the deployed model; seed 3):
  real        long real clips (>= 8 s): GenVideo test reals and new-source test2 reals
  fake        long held-out fakes (>= 8 s): Sora 2, Veo 3, Wan 2
  splice      6 s of a held-out real clip, then 6 s of a held-out fake   (generated content starts at 6 s)
  real_real   6 s of one held-out real clip, then 6 s of another         (control: does the cut itself look fake?)
Splices are re-encoded to 640x360, 24 fps, H.264 CRF 18 on both sides of the cut, so the cut is not a format change.

Rules compared (no threshold is tuned on these clips):
  standard    the deployed verdict: mean of the first two windows, fused, >= 0.5 (what `deepfake analyze` reports)
  scan_max    any window >= 0.5
  scan_2      at least two consecutive windows >= 0.5 (persistence rule, fewer one-window false alarms)

  python scripts/eval_scan.py [N_PER_GROUP=60]   -> runs/scan_eval.json, runs/scan_scores.csv
"""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.tools.suite2 import Suite2

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
ENC = ["-vf", "scale=640:360:force_original_aspect_ratio=increase,crop=640:360,fps=24,setsar=1", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]


def duration(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.0


def pick(rng, paths, k, min_s):
    out = []
    for p in rng.permutation(paths):
        if duration(p) >= min_s: out.append(p)
        if len(out) == k: break
    return out


def splice(a, b, dst, td):
    parts = []
    for i, src in enumerate((a, b)):
        part = Path(td) / f"part{i}.mp4"; parts.append(part)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "6", "-i", src, *ENC, str(part)], check=True)
    lst = Path(td) / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst)], check=True)


def rules(ws, standard):
    ps = np.array([w["p"] for w in ws]); hit = ps >= 0.5
    return dict(standard=standard >= 0.5, scan_max=bool(hit.any()), scan_2=bool((hit[1:] & hit[:-1]).any()) if len(hit) > 1 else bool(hit.any()))


if __name__ == "__main__":
    df = pd.read_csv("data/manifest/synthetic.csv"); rng = np.random.default_rng(3)
    reals = pick(rng, df[(df.label == 0) & df.split.isin(["test", "test2"])].path.values, 2 * N, 8.0)          # half for the real group, half for splices
    fakes = pick(rng, df[df.generator.isin(["Sora2", "Veo3", "Wan2"])].path.values, 2 * N, 8.0)
    suite = Suite2(); ag = Agent(suite, "run_all", use_cm=False, max_windows=2, all_windows=True); rows = []
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        jobs = [("real", p, None) for p in reals[:N]] + [("fake", p, None) for p in fakes[:N]] + \
               [("splice", a, b) for a, b in zip(reals[N:2 * N], fakes[N:2 * N])] + [("real_real", a, b) for a, b in zip(reals[N:2 * N], reals[:N][::-1])]
        for k, (kind, a, b) in enumerate(jobs):
            path = a
            if b is not None:
                path = str(Path(td) / f"s{k}.mp4"); splice(a, b, path, td)
            std = ag.analyze(path)["p"]; ws = suite.scan(path)
            rows.append(dict(kind=kind, a=a, b=b, standard_p=std, windows=len(ws), max_p=max(w["p"] for w in ws),
                             first_hit_s=next((w["start"] for w in ws if w["p"] >= 0.5), None), **rules(ws, std)))
            print(k, kind, f"std={std:.3f} max={rows[-1]['max_p']:.3f} n={len(ws)}", flush=True)
    R = pd.DataFrame(rows); R.to_csv("runs/scan_scores.csv", index=False)
    out = {kind: {"n": int(len(g)), "mean_windows": float(g.windows.mean()), **{r: float(g[r].mean()) for r in ("standard", "scan_max", "scan_2")}}
           for kind, g in R.groupby("kind")}
    out["note"] = "rates are the share flagged fake; for real and real_real that is the false-positive rate, for fake and splice the recall"
    Path("runs/scan_eval.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
