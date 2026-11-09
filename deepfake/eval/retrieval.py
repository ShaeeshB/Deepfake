"""Retrieval evaluation. Queries are agent-style findings phrased differently from the chunk text; gold = chunk ids
that a forensic analyst would accept. Authored by the project team, so numbers are optimistic (stated in the paper)."""
import numpy as np

QUERIES = [
    ("optical flow is very low and later frames lose texture while the first frame stays sharp", {"gen-image-to-video", "artifact-motion-smooth"}),
    ("periodic peaks in the averaged Fourier spectrum of the frames", {"artifact-frequency", "gen-latent-diffusion"}),
    ("frame to frame brightness instability on the leaves and water", {"artifact-temporal-flicker"}),
    ("the clip is 256 pixels wide at 8 frames per second", {"gen-low-res-legacy"}),
    ("people or objects change shape between frames and the background elements vanish", {"artifact-identity-drift"}),
    ("fingers look fused and text on a sign is garbled", {"artifact-text-hands"}),
    ("shadow direction does not match the light and a reflection is wrong", {"artifact-lighting-physics"}),
    ("high resolution long coherent clip with plausible physics yet the detector is unsure", {"gen-modern-large", "fail-new-generator"}),
    ("score is borderline after the video was recompressed and downscaled", {"fail-recompression", "policy-uncertain"}),
    ("the detector ranks fakes correctly but many fall below the threshold for a new generator", {"fail-new-generator", "policy-calibration"}),
    ("could the detector simply be recognising colour and scene style rather than artifacts", {"fail-content-bias"}),
    ("all real examples came from one collection so can the result be trusted for other real videos", {"fail-single-real-source"}),
    ("no c2pa manifest and no watermark was found", {"tool-provenance"}),
    ("how much should I trust the optical flow based tool", {"tool-temporal-stats"}),
    ("what does the radial spectrum tool tell me when scores disagree", {"tool-frequency", "artifact-frequency"}),
    ("which tool uses a linear probe on frozen embeddings", {"tool-clip-frame"}),
    ("which tool uses gradient boosting over embedding statistics", {"tool-synth-video"}),
    ("a small transformer over the sequence of frame embeddings", {"tool-temporal-head"}),
    ("tools disagree strongly and the fused probability sits near one half", {"policy-uncertain"}),
    ("does a low probability prove the video is real or cover face swaps", {"policy-scope"}),
    ("is the final probability produced by the language model", {"policy-calibration", "policy-scope"}),
    ("a near duplicate of a previously analysed synthetic video appeared again", {"case-memory"}),
    ("semantic anomalies in keyframes such as hands, shadows and physics", {"vlm-inspector", "artifact-lighting-physics"}),
    ("diffusion decoder upsampling leaves traces", {"gen-latent-diffusion", "artifact-frequency"}),
]


def evaluate(retriever, ks=(1, 3, 5)):
    out = {}
    for mode in ("dense", "bm25", "hybrid"):
        rec = {k: [] for k in ks}; rr = []
        for q, gold in QUERIES:
            ids = [c["id"] for c in retriever.search(q, k=max(ks), mode=mode)]
            for k in ks: rec[k].append(float(bool(gold & set(ids[:k]))))
            rr.append(next((1 / (i + 1) for i, c in enumerate(ids) if c in gold), 0.0))
        out[mode] = {**{f"recall@{k}": float(np.mean(rec[k])) for k in ks}, "mrr": float(np.mean(rr)), "n": len(QUERIES)}
    return out
