"""Tally GenVideo labels and profile resolution / fps / duration per class (shortcut check)."""
import json, subprocess, sys, collections, glob, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path("data/raw/ex")

def probe(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,codec_name:format=duration,bit_rate", "-of", "json", str(p)],
        capture_output=True, text=True).stdout
    try:
        j = json.loads(out); s = j["streams"][0]; n, d = s["r_frame_rate"].split("/")
        return dict(w=s["width"], h=s["height"], fps=round(int(n) / max(int(d), 1), 2), dur=float(j["format"].get("duration", 0)),
                    codec=s["codec_name"], br=int(j["format"].get("bit_rate", 0) or 0))
    except Exception:
        return None

rows = []
for js in sorted(RAW.glob("gv*/*.json")):
    m = json.loads(js.read_text()); rows.append((js.with_suffix(".mp4"), m["label"], m["generator"]))
print("total clips", len(rows), collections.Counter(l for _, l, _ in rows))
print(collections.Counter(g for _, _, g in rows).most_common())
random.seed(0); samp = random.sample(rows, 600)
with ThreadPoolExecutor(12) as ex: res = list(ex.map(lambda r: probe(r[0]), samp))
by = collections.defaultdict(list)
for (p, l, g), r in zip(samp, res):
    if r: by[l].append(r)
for l, rs in by.items():
    print(f"\n[{l}] n={len(rs)}")
    for k in ("w", "h", "fps", "codec"): print(" ", k, collections.Counter(r[k] for r in rs).most_common(5))
    print("  dur mean/min/max", round(sum(r["dur"] for r in rs)/len(rs), 2), min(r["dur"] for r in rs), max(r["dur"] for r in rs))
for g in ("sora2", "veo3", "kling", "wan2", "hunyuan"):
    fs = sorted((RAW / g).glob("*.mp4"))[:40]; rs = [r for r in map(probe, fs) if r]
    print(f"\n[{g}]", collections.Counter((r["w"], r["h"]) for r in rs).most_common(3), collections.Counter(r["fps"] for r in rs).most_common(3),
          "dur", round(sum(r["dur"] for r in rs)/max(len(rs),1), 2))
