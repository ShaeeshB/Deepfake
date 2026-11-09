"""deepfake CLI:  python -m deepfake.cli analyze VIDEO [--policy llm|scripted|run_all] [--vlm] [--out runs/analyze]"""
import argparse, json
from pathlib import Path


def build(policy, vlm, rag=True):
    from deepfake.agent.graph import Agent
    from deepfake.rag.kb import Retriever
    from deepfake.tools.suite2 import Suite2
    return Agent(Suite2(), policy=policy, use_cm=True, use_vlm=vlm, retriever=Retriever() if rag else None, max_windows=2, all_windows=(policy == "run_all"))


def analyze(video, policy="llm", vlm=False, out="runs/analyze", use_llm_report=True):
    from deepfake.report.generator import generate, to_markdown
    agent = build(policy, vlm)
    res = agent.analyze(str(video))
    rep = generate(res, use_llm=use_llm_report)
    d = Path(out) / Path(video).stem; d.mkdir(parents=True, exist_ok=True)
    (d / "report.json").write_text(json.dumps(rep, indent=1, default=str)); (d / "report.md").write_text(to_markdown(rep))
    return rep, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze"); a.add_argument("video"); a.add_argument("--policy", default="llm", choices=["llm", "scripted", "run_all"])
    a.add_argument("--vlm", action="store_true"); a.add_argument("--out", default="runs/analyze"); a.add_argument("--no-llm-report", action="store_true")
    sub.add_parser("demo")
    args = ap.parse_args()
    if args.cmd == "analyze":
        rep, d = analyze(args.video, args.policy, args.vlm, args.out, not args.no_llm_report)
        print(f"{rep['verdict']}  p={rep['probability']:.3f}  ({rep['tool_calls']} tool calls, {rep['wall_s']} s)\nreport: {d}/report.md")
    else:
        from deepfake.ui.demo import main; main()
