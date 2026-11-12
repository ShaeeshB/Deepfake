"""Fifth batch of real footage: KINDS of real video never tested before (README §8, limitation 1: "broadcast, screen recordings,
animation, games, drone and phone footage of other kinds are untested").

  game     asgaardlab/GamePhysics               gameplay clips from r/GamePhysics (rendered, not generated)   creativeml-openrail-m
  anime    svjack/Anime_Landscape_Videos        hand-drawn / CG anime landscape footage                        (no licence stated)
  screen   humyn-labs/ScreenRecording-Datasets  phone screen recordings of shopping / booking apps              CC BY 4.0
  cctv     jinmang2/ucf_crime                   UCF-Crime "Normal" surveillance videos                          CC0
  ucf101   sayakpaul/ucf101-subset              UCF101 amateur YouTube clips, 320x240                           Apache-2.0
  vidgen   Fudan-FUXI/VIDGEN-1M                 curated high-aesthetic YouTube clips (HD-VILA)                  Apache-2.0
  shorts   Mutonix/Vript                        vertical YouTube Shorts clips                                   (Vript terms, research)
  drone    huseyincavus/visdrone2019-vid        VisDrone2019-VID UAV sequences (JPEG frames -> 30 fps video)    CC BY-NC 4.0

Long recordings (anime, screen, cctv, drone) are cut into several 6 s clips, re-encoded with libx264 CRF 17 (visually lossless; the
detector's own normalisation re-encodes every clip anyway). All clips of one recording / game / YouTube video share a GROUP, and the
train / test2 assignment is the MD5 of the group (not of the clip), so no recording is split across train and test2.

  HF_HUB_DISABLE_XET=1 python scripts/fetch_real5.py [source ...]   # download + cut (resumable)
  python scripts/fetch_real5.py prep                                 # -> data/manifest/real5_rows.csv for scripts/append_sources.py
"""
import hashlib, io, json, os, re, subprocess, sys, tarfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("data/raw/real5"); SOURCES = ("game", "anime", "screen", "cctv", "ucf101", "vidgen", "shorts", "drone")
CLIP_S = 6.0; RNG = 5
N_GAME, N_SHORTS, N_VIDGEN, N_ANIME = (int(x) for x in os.environ.get("REAL5_N", "120,150,100,10").split(","))   # sized for a slow link


def dl(repo, f, out):
    for attempt in range(5):
        try: return Path(hf_hub_download(repo, f, repo_type="dataset", local_dir=out / ".hf"))
        except Exception as e: print("retry", repo, f, type(e).__name__, flush=True)
    raise RuntimeError(f"download failed: {repo} {f}")


def duration(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.0


def cut(src, dst_dir, group, n_max, skip_s=1.0):
    """Up to n_max non-overlapping 6 s clips spread evenly over the recording -> <group>__cNN.mp4."""
    d = duration(src); dst_dir.mkdir(parents=True, exist_ok=True)
    n = int(min(n_max, max(0, (d - skip_s) // CLIP_S)))
    if n == 0: return 0
    starts = np.linspace(skip_s, d - CLIP_S, n) if n > 1 else [skip_s]
    for k, t in enumerate(starts):
        dst = dst_dir / f"{group}__c{k:02d}.mp4"
        if dst.exists(): continue
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(src), "-t", str(CLIP_S), "-an", "-c:v", "libx264",
                        "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", str(dst)], check=False)
    return n


def safe(s): return re.sub(r"[^A-Za-z0-9_-]+", "_", s)[:80]


def game():
    """Low-bandwidth version: 120 random games among those whose archive is under 4 MB, at most 2 clips each."""
    repo = "asgaardlab/GamePhysics"; out = ROOT / "game"; clips = out / "clips"; clips.mkdir(parents=True, exist_ok=True)
    sib = HfApi().dataset_info(repo, files_metadata=True).siblings
    files = sorted(s.rfilename for s in sib if s.rfilename.startswith("data/") and s.rfilename.endswith(".tar.gz") and (s.size or 0) < 4e6)
    pick = sorted(np.random.default_rng(RNG).choice(files, min(N_GAME, len(files)), replace=False))
    def one(f):
        g = safe(Path(f).name.replace(".tar.gz", ""))
        if list(clips.glob(f"{g}__*")) or (out / f"{g}.empty").exists(): return
        t = dl(repo, f, out)
        with tarfile.open(t) as tf:
            mem = sorted((m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".mp4", ".webm", ".mkv", ".mov"))), key=lambda m: m.name)
            for k in sorted(np.random.default_rng(RNG).choice(len(mem), min(2, len(mem)), replace=False)) if mem else []:
                m = mem[k]; dst = clips / f"{g}__{safe(Path(m.name).stem)}{Path(m.name).suffix.lower()}"
                dst.write_bytes(tf.extractfile(m).read())
            if not mem: (out / f"{g}.empty").touch()
        t.unlink()
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, pick))


def remote_zip_sample(repo, zips, out, n, group_fn, seed=RNG):
    """One clip per group, read from remote zips with HTTP range requests (no full-archive download)."""
    from huggingface_hub import HfFileSystem
    clips = out / "clips"; clips.mkdir(parents=True, exist_ok=True); fs = HfFileSystem(); members = []
    for zname in zips:
        z = zipfile.ZipFile(fs.open(f"datasets/{repo}/{zname}", block_size=64 * 1024))
        members += [(zname, i) for i in z.infolist() if i.filename.lower().endswith(".mp4")]
    by = {}; [by.setdefault(group_fn(i.filename), []).append((zn, i)) for zn, i in members]
    groups = sorted(by); rng = np.random.default_rng(seed)
    for g in sorted(rng.choice(groups, min(n, len(groups)), replace=False)):
        zn, i = by[g][rng.integers(len(by[g]))]; dst = clips / f"{safe(g)}__{safe(Path(i.filename).stem)}.mp4"
        if dst.exists(): continue
        for attempt in range(5):
            try:
                with zipfile.ZipFile(fs.open(f"datasets/{repo}/{zn}", block_size=256 * 1024)) as z: dst.write_bytes(z.read(i.filename)); break
            except Exception as e: print("retry", g, type(e).__name__, flush=True)
    print(out.name, len(list(clips.glob("*.mp4"))), "clips from", len(groups), "groups available", flush=True)


def anime():
    repo = "svjack/Anime_Landscape_Videos"; out = ROOT / "anime"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".mp4"))
    for i in sorted(np.random.default_rng(RNG).choice(len(files), min(N_ANIME, len(files)), replace=False)):
        f = files[i]; g = f"a{i:03d}"
        if list((out / "clips").glob(f"{g}__*")): continue
        p = dl(repo, f, out); cut(p, out / "clips", g, 10); p.unlink()


def screen():
    repo = "humyn-labs/ScreenRecording-Datasets"; out = ROOT / "screen"
    import pyarrow.parquet as pq
    for f in ["data/train-00000-of-00011.parquet", "data/train-00001-of-00011.parquet", "data/train-00002-of-00011.parquet"]:
        p = dl(repo, f, out); t = pq.read_table(p)
        for row in t.to_pylist():
            g = "s_" + safe(str(row["file_name"]))
            if list((out / "clips").glob(f"{g}__*")): continue
            v = row["video"]; b = v.get("bytes") if isinstance(v, dict) else v
            tmp = out / "tmp.mp4"; tmp.write_bytes(b); cut(tmp, out / "clips", g, 12); tmp.unlink()
        p.unlink()


def cctv():
    repo = "jinmang2/ucf_crime"; out = ROOT / "cctv"; z = dl(repo, "Normal_Videos_for_Event_Recognition.zip", out)
    with zipfile.ZipFile(z) as zf:
        for name in sorted(n for n in zf.namelist() if n.lower().endswith((".mp4", ".avi", ".mkv"))):
            g = "n_" + safe(Path(name).stem)
            if list((out / "clips").glob(f"{g}__*")): continue
            tmp = out / ("tmp" + Path(name).suffix); tmp.write_bytes(zf.read(name)); cut(tmp, out / "clips", g, 10); tmp.unlink()


def ucf101():
    repo = "sayakpaul/ucf101-subset"; out = ROOT / "ucf101"; clips = out / "clips"; clips.mkdir(parents=True, exist_ok=True)
    t = dl(repo, "UCF101_subset.tar.gz", out)
    with tarfile.open(t) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".avi") and not (clips / Path(m.name).name).exists():
                (clips / Path(m.name).name).write_bytes(tf.extractfile(m).read())


def vidgen():
    remote_zip_sample("Fudan-FUXI/VIDGEN-1M", ["VidGen_video_0.zip", "VidGen_video_1.zip"], ROOT / "vidgen", N_VIDGEN,
                      lambda f: Path(f).name.rsplit("-Scene", 1)[0])


def shorts():
    remote_zip_sample("Mutonix/Vript", [f"vript_short_videos_clips/shorts_clips_{k}_of_42.zip" for k in (8, 9, 10)], ROOT / "shorts", N_SHORTS,
                      lambda f: Path(f).parent.name)


def drone():
    repo = "huseyincavus/visdrone2019-vid"; out = ROOT / "drone"; clips = out / "clips"; clips.mkdir(parents=True, exist_ok=True)
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".jpg") and "/sequences/" in f]
    seqs = {}; [seqs.setdefault(f.split("/sequences/")[1].split("/")[0], []).append(f) for f in files]
    for s, fs in sorted(seqs.items()):
        fs = sorted(fs); g = "d_" + s
        for k in range(min(3, len(fs) // 180)):                      # up to three 6 s clips per sequence, 6 s apart (30 fps)
            dst = clips / f"{g}__c{k:02d}.mp4"
            if dst.exists(): continue
            part = fs[k * 360: k * 360 + 180]
            if len(part) < 180: break
            with ThreadPoolExecutor(12) as ex: ps = list(ex.map(lambda f: dl(repo, f, out), part))
            lst = out / "list.txt"; lst.write_text("".join(f"file '{p.resolve()}'\nduration {1/30:.6f}\n" for p in ps))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-r", "30", "-c:v", "libx264", "-crf", "17",
                            "-preset", "fast", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(dst)], check=False)
            for p in ps: p.unlink()
        print("drone", s, flush=True)


def group_of(source, path):
    n = Path(path).name
    if "__" in n: return source + "/" + n.split("__")[0]                    # cut recordings, games, remote-zip groups
    if source == "ucf101": return source + "/" + "_".join(n.split("_")[:3])          # v_<Class>_gNN: UCF's own grouping (same YouTube video)
    if source == "vidgen": return source + "/" + n.rsplit("-", 1)[0].rsplit("_", 1)[0]  # clips of one YouTube video share the id prefix
    return source + "/" + Path(path).stem


def group_split(group):
    return "train" if int(hashlib.md5(group.encode()).hexdigest(), 16) % 2 == 0 else "test2"


def readable(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,nb_read_packets",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    try: w, n = r.stdout.strip().split(",")[:2]; return int(w) > 0 and int(n) >= 17
    except ValueError: return False


def prep():
    have = set(pd.read_csv("data/manifest/synthetic.csv").path); rows = []
    for s in SOURCES:
        for p in sorted((ROOT / s / "clips").glob("*")):
            if p.suffix.lower() in (".mp4", ".avi", ".webm", ".mkv", ".mov") and str(p) not in have: rows.append((s, str(p)))
    with ThreadPoolExecutor(8) as ex: ok = list(ex.map(lambda r: readable(r[1]), rows))
    rows = [r for r, k in zip(rows, ok) if k]
    df = pd.DataFrame(dict(path=[p for _, p in rows], source_dataset=[s for s, _ in rows], label=0, generator="real",
                           group=[group_of(s, p) for s, p in rows]))
    df["split"] = df.group.map(group_split)
    df.drop(columns="group").to_csv("data/manifest/real5_rows.csv", index=False); df.to_csv("data/manifest/real5_groups.csv", index=False)
    print(df.groupby(["source_dataset", "split"]).agg(clips=("path", "size"), groups=("group", "nunique")))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["prep"]: prep()
    else:
        for s in args or SOURCES:
            print("==", s, flush=True)
            try: globals()[s]()
            except Exception as e: print("FAILED", s, type(e).__name__, e, flush=True)
            print("done", s, len(list((ROOT / s / "clips").glob("*"))), flush=True)
