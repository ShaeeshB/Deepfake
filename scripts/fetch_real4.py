"""Fourth batch of real clips: more POLISHED stock footage, the kind the detector flags most (README 6.7).

  mixkit   FastVideo/Mixkit-Src: 1,200 more stock videos (one clip each), none of the 600 already used
  pexels   zengxianyu/open-sora-pexels-subset: two more shards (videos/5000_0_shard_0007, 0008.tar)
Clips keep their source names (mixkit, pexels), so they join the same sources; prep writes data/manifest/real4_rows.csv with the same
MD5 train / test2 assignment as before (scripts/extract_real2.new_source_split), for scripts/append_sources.py.

  HF_HUB_DISABLE_XET=1 python scripts/fetch_real4.py          # resumable
  python scripts/fetch_real4.py prep
"""
import subprocess, sys, tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("data/raw/real4"); N_MIXKIT = 1200; PEXELS_SHARDS = [f"videos/5000_0_shard_{i:04d}.tar" for i in (7, 8)]


def fetch():
    files = sorted(f for f in HfApi().list_repo_files("FastVideo/Mixkit-Src", repo_type="dataset") if f.endswith(".mp4"))
    seen = {}; [seen.setdefault(f.split("_clip_")[0], f) for f in files]
    used = {Path(p).name for p in pd.read_csv("data/manifest/real3.csv").query("source == 'mixkit'").path}
    cand = sorted(f for f in seen.values() if f.replace("/", "__") not in used)
    pick = sorted(np.random.default_rng(4).choice(cand, N_MIXKIT, replace=False))
    out = ROOT / "mixkit"; out.mkdir(parents=True, exist_ok=True)
    def get(f):
        dst = out / f.replace("/", "__")
        for attempt in range(4):
            if dst.exists(): return
            try: Path(hf_hub_download("FastVideo/Mixkit-Src", f, repo_type="dataset", local_dir=out / ".hf")).rename(dst)
            except Exception as e: print("retry", f, type(e).__name__, flush=True)
    from concurrent.futures import ThreadPoolExecutor                  # per-file latency dominates: download 8 at a time
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(get, pick)):
            if k % 100 == 0: print("mixkit", k, "/", len(pick), flush=True)
    out = ROOT / "pexels"; (out / "clips").mkdir(parents=True, exist_ok=True)
    for s in PEXELS_SHARDS:
        t = out / Path(s).name
        if not t.exists(): Path(hf_hub_download("zengxianyu/open-sora-pexels-subset", s, repo_type="dataset", local_dir=out / ".hf")).rename(t)
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".mp4") and not (out / "clips" / Path(m.name).name).exists():
                    m.name = Path(m.name).name; tf.extract(m, out / "clips")
        print("pexels", s, flush=True)


def readable(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", p], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() != ""


def prep():
    from scripts.extract_real2 import new_source_split
    have = set(pd.read_csv("data/manifest/synthetic.csv").path)
    paths = [("mixkit", str(p)) for p in sorted((ROOT / "mixkit").glob("*.mp4"))] + [("pexels", str(p)) for p in sorted((ROOT / "pexels" / "clips").glob("*.mp4"))]
    paths = [(s, p) for s, p in paths if p not in have and readable(p)]
    rows = pd.DataFrame(dict(path=[p for _, p in paths], source_dataset=[s for s, _ in paths], label=0, generator="real", split=[new_source_split(p) for _, p in paths]))
    rows.to_csv("data/manifest/real4_rows.csv", index=False); print(rows.groupby(["source_dataset", "split"]).size())


if __name__ == "__main__":
    prep() if sys.argv[1:] == ["prep"] else fetch()
