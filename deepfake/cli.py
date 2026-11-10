"""deepfake command-line interface.

  deepfake analyze VIDEO [--model PATH] [--policy scripted|run_all|llm] [--scan] [--purify K] [--vlm] [--calibration NAME] [--no-llm-report] [--out runs/analyze]
  deepfake calibrate --name NAME [--model PATH] [--alpha 0.05] REAL_CLIP [REAL_CLIP ...]      per-domain threshold (deepfake.calibrate)
  deepfake serve [--host 127.0.0.1] [--port 8000]                              FastAPI service with a job queue (deepfake.api)
  deepfake demo                                                                Gradio demo
  deepfake fetch-model [--tag v1.0.0]                                          download models/system2.joblib from the GitHub release

(`python -m deepfake.cli ...` works the same without installing the package.)
"""
import argparse, json, os, subprocess
from pathlib import Path

MODEL = Path("models/system2.joblib"); REPO = "ShaeeshB/Deepfake"


def build(policy, vlm, rag=True, purify=0):
    from deepfake.agent.graph import Agent
    from deepfake.rag.kb import Retriever
    from deepfake.tools.suite2 import Suite2
    return Agent(Suite2(purify=purify), policy=policy, use_cm=True, use_vlm=vlm, retriever=Retriever() if rag else None, max_windows=2, all_windows=(policy == "run_all"))


def scan_summary(ws, thr=0.5):
    """Whole-video scan summary. persistent = at least two consecutive windows >= thr (README 6.15: fewer false alarms than any
    single window; a one-window video counts if its window is flagged)."""
    hit = [w["p"] >= thr for w in ws]
    persistent = any(a and b for a, b in zip(hit, hit[1:])) or (len(ws) == 1 and hit[0])
    return dict(windows=ws, max_probability=max(w["p"] for w in ws), windows_flagged=sum(hit),
                first_flagged_s=next((w["start"] for w, h in zip(ws, hit) if h), None), persistent=bool(persistent),
                note="per-window fused probability over the whole video; the verdict above comes from the first windows only. "
                     "persistent = at least two consecutive windows >= 0.5 (fewer false alarms than any single window)")


def analyze(video, policy="scripted", vlm=False, out="runs/analyze", use_llm_report=True, calibration=None, agent=None, scan=False, purify=0):
    from deepfake.calibrate import load
    from deepfake.report.generator import generate, to_markdown
    agent = agent or build(policy, vlm, purify=purify)
    res = agent.analyze(str(video))
    rep = generate(res, use_llm=use_llm_report, calibration=load(calibration) if isinstance(calibration, str) else calibration)
    rep["model"] = {k: agent.suite.meta.get(k) for k in ("version", "held_out")}
    md = to_markdown(rep)
    if scan:                                    # whole-video timeline: localises suspicious segments; does not change the verdict
        ws = agent.suite.scan(str(video)); rep["scan"] = scan_summary(ws); hits = [w for w in ws if w["p"] >= 0.5]; persistent = rep["scan"]["persistent"]
        md += ("\n## Whole-video scan\n\n" + ("No 2 s window reaches 0.5." if not hits else
               f"{len(hits)} of {len(ws)} windows reach 0.5; the first starts at {hits[0]['start']:.0f} s. "
               + ("At least two consecutive windows reach 0.5: likely generated content in this segment." if persistent else
                  "No two consecutive windows reach 0.5: a single flagged window is a weak signal (cuts and re-encoding can cause it).")) +
               "\n\n| Window | P(fully generated) |\n|---|---|\n"
               + "".join(f"| {w['start']:.0f}–{w['end']:.0f} s | {w['p']:.3f} |\n" for w in ws))
    d = Path(out) / Path(video).stem; d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(rep, indent=1, default=str)); (d / "report.md").write_text(md)
    return rep, d


def calibrate(clips, name, alpha=0.05, policy="run_all"):
    """Score known-real clips from the deployment domain with the agent (no LLM) and store the conformal threshold."""
    from deepfake.calibrate import fit, save
    agent = build(policy, False, rag=False)
    probs = [agent.analyze(str(c))["p"] for c in clips]
    cal = fit(probs, alpha, name); return cal, save(cal)


def fetch_model(tag="v1.0.0", repo=REPO):
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["gh", "release", "download", tag, "-R", repo, "-p", MODEL.name, "-D", str(MODEL.parent), "--clobber"], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"could not download {MODEL.name} from {repo} release {tag} ({e}); the repository is private, so install the "
                         "GitHub CLI and run `gh auth login`, or download the asset from the release page into models/")
    return MODEL


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deepfake", description="Agentic detector of fully AI-generated video")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse one video and write report.json / report.md")
    a.add_argument("video"); a.add_argument("--policy", default="scripted", choices=["scripted", "run_all", "llm"],
                                          help="scripted (default): rule-based, as accurate as the LLM planner and ~100x faster")
    a.add_argument("--scan", action="store_true", help="also score every 2 s window of the whole video and add a timeline to the report")
    a.add_argument("--purify", type=int, default=0, metavar="K", help="average over K randomly purified copies (partial defence against "
                                                                       "adversarial noise; K times slower; see README 6.12)")
    a.add_argument("--vlm", action="store_true"); a.add_argument("--out", default="runs/analyze"); a.add_argument("--no-llm-report", action="store_true")
    a.add_argument("--calibration", help="name (models/calibration/NAME.json) or path of a per-domain calibration")
    model_help = ("model file (default models/system2.joblib, the evaluated v1.0 model; models/system2_full.joblib is trained on all "
                  "generators, README 6.16). A calibration is only valid for the model it was fitted with")
    a.add_argument("--model", help=model_help)
    c = sub.add_parser("calibrate", help="fit a per-domain threshold from known-real clips")
    c.add_argument("clips", nargs="+"); c.add_argument("--name", required=True); c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--model", help=model_help)
    s = sub.add_parser("serve", help="run the HTTP API"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    sub.add_parser("demo", help="Gradio demo")
    f = sub.add_parser("fetch-model", help="download the deployed model from the GitHub release"); f.add_argument("--tag", default="v1.0.0")
    args = ap.parse_args(argv)
    if getattr(args, "model", None):
        if not Path(args.model).is_file(): raise SystemExit(f"no such model: {args.model}")
        os.environ["DEEPFAKE_MODEL"] = args.model                # read by deepfake.tools.suite2.Suite2
    if args.cmd == "analyze":
        if not Path(args.video).is_file(): raise SystemExit(f"no such file: {args.video}")
        try: rep, d = analyze(args.video, args.policy, args.vlm, args.out, not args.no_llm_report, args.calibration, scan=args.scan, purify=args.purify)
        except ValueError as e: raise SystemExit(f"cannot analyse {args.video}: {e}")
        print(f"{rep['verdict']}  p={rep['probability']:.3f}" + (f"  domain-adjusted p={rep['calibration']['domain_adjusted_probability']:.3f}" if rep.get("calibration") else "")
              + f"  ({rep['tool_calls']} tool calls, {rep['wall_s']} s)\nreport: {d}/report.md")
        if rep.get("scan"):
            sc = rep["scan"]; print(f"scan: {sc['windows_flagged']} of {len(sc['windows'])} windows >= 0.5, max p={sc['max_probability']:.3f}"
                                    + (f", first at {sc['first_flagged_s']:.0f} s" if sc["first_flagged_s"] is not None else "")
                                    + (" (persistent)" if sc["persistent"] else ""))
    elif args.cmd == "calibrate":
        cal, p = calibrate(args.clips, args.name, args.alpha)
        print(json.dumps(cal, indent=1)); print("saved", p)
    elif args.cmd == "serve":
        import uvicorn
        from deepfake.api import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.cmd == "fetch-model":
        print("saved", fetch_model(args.tag))
    else:
        from deepfake.ui.demo import main as demo; demo()


if __name__ == "__main__":
    main()
