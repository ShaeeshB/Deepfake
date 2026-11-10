"""deepfake command-line interface.

  deepfake analyze VIDEO [--policy llm|scripted|run_all] [--vlm] [--calibration NAME] [--no-llm-report] [--out runs/analyze]
  deepfake calibrate --name NAME [--alpha 0.05] REAL_CLIP [REAL_CLIP ...]      per-domain threshold (deepfake.calibrate)
  deepfake serve [--host 127.0.0.1] [--port 8000]                              FastAPI service with a job queue (deepfake.api)
  deepfake demo                                                                Gradio demo
  deepfake fetch-model [--tag v1.0.0]                                          download models/system2.joblib from the GitHub release

(`python -m deepfake.cli ...` works the same without installing the package.)
"""
import argparse, json, subprocess
from pathlib import Path

MODEL = Path("models/system2.joblib"); REPO = "ShaeeshB/Deepfake"


def build(policy, vlm, rag=True):
    from deepfake.agent.graph import Agent
    from deepfake.rag.kb import Retriever
    from deepfake.tools.suite2 import Suite2
    return Agent(Suite2(), policy=policy, use_cm=True, use_vlm=vlm, retriever=Retriever() if rag else None, max_windows=2, all_windows=(policy == "run_all"))


def analyze(video, policy="llm", vlm=False, out="runs/analyze", use_llm_report=True, calibration=None, agent=None):
    from deepfake.calibrate import load
    from deepfake.report.generator import generate, to_markdown
    agent = agent or build(policy, vlm)
    res = agent.analyze(str(video))
    rep = generate(res, use_llm=use_llm_report, calibration=load(calibration) if isinstance(calibration, str) else calibration)
    d = Path(out) / Path(video).stem; d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(rep, indent=1, default=str)); (d / "report.md").write_text(to_markdown(rep))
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
    a.add_argument("video"); a.add_argument("--policy", default="llm", choices=["llm", "scripted", "run_all"])
    a.add_argument("--vlm", action="store_true"); a.add_argument("--out", default="runs/analyze"); a.add_argument("--no-llm-report", action="store_true")
    a.add_argument("--calibration", help="name (models/calibration/NAME.json) or path of a per-domain calibration")
    c = sub.add_parser("calibrate", help="fit a per-domain threshold from known-real clips")
    c.add_argument("clips", nargs="+"); c.add_argument("--name", required=True); c.add_argument("--alpha", type=float, default=0.05)
    s = sub.add_parser("serve", help="run the HTTP API"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    sub.add_parser("demo", help="Gradio demo")
    f = sub.add_parser("fetch-model", help="download the deployed model from the GitHub release"); f.add_argument("--tag", default="v1.0.0")
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        if not Path(args.video).is_file(): raise SystemExit(f"no such file: {args.video}")
        try: rep, d = analyze(args.video, args.policy, args.vlm, args.out, not args.no_llm_report, args.calibration)
        except ValueError as e: raise SystemExit(f"cannot analyse {args.video}: {e}")
        print(f"{rep['verdict']}  p={rep['probability']:.3f}" + (f"  domain-adjusted p={rep['calibration']['domain_adjusted_probability']:.3f}" if rep.get("calibration") else "")
              + f"  ({rep['tool_calls']} tool calls, {rep['wall_s']} s)\nreport: {d}/report.md")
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
