"""Gradio demo: upload a video, get the verdict, the cited report and the agent trace."""
import gradio as gr

from deepfake.cli import analyze
from deepfake.report.generator import to_markdown


def run(video, policy, vlm):
    if video is None: return "Upload a video first.", "", ""
    rep, d = analyze(video, policy, vlm)
    return f"{rep['verdict']}  (p = {rep['probability']:.3f})", to_markdown(rep), "\n".join(rep["trace"])


def main():
    with gr.Blocks(title="Agentic AI-generated video detector") as app:
        gr.Markdown("# Agentic detector for fully AI-generated video\nResearch demo. The probability comes from a calibrated fusion of forensic tools, not from the LLM.")
        v = gr.Video(label="Video"); pol = gr.Radio(["scripted", "run_all", "llm"], value="scripted", label="Agent policy"); vlm = gr.Checkbox(label="VLM keyframe inspection (slow, experimental: did not validate)")
        b = gr.Button("Analyse"); out = gr.Textbox(label="Verdict"); rep = gr.Markdown(); tr = gr.Textbox(label="Agent trace", lines=6)
        b.click(run, [v, pol, vlm], [out, rep, tr])
    app.launch()
