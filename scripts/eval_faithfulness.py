"""Semantic faithfulness of report claims (README §6.6, RQ4).

Every claim the LLM wrote (kept and dropped) was labelled by hand against its cited evidence (one annotator):
  development set  the 30 reports of the v1 model in runs/archive_v1/reports2/ (runs/report_faithfulness_annotations.csv); guardrail
                   rules 5-6 were written after reading these, so their numbers on this set are in-sample
  held-out set     30 different clips, deployed model, in runs/reports3/ (runs/report_faithfulness_annotations_reports3.csv);
                   generated and labelled after the rules were frozen; the rules were then revised on its misses (now in-sample)
  third set        30 more clips, deployed model, seed 31, in runs/reports4/ (runs/report_faithfulness_annotations_reports4.csv);
                   generated and labelled with the revised rules frozen (README 6.6)
Labels:
  faithful     every statement follows from the cited evidence
  unsupported  generalises beyond the evidence (e.g. "all frames" when only three frames are listed)
  wrong        misstates the evidence (a value bound to the wrong frame or field)
  overclaim    numerically right, but presents a tool score as a verdict ("confirms", "proves")
The guardrail is replayed on every claim, both the earlier version (rules 1-4) and the current one (rules 1-6), and compared
with the labels: how many unfaithful claims each version lets through, and how many faithful claims it removes.

  python scripts/eval_faithfulness.py                                   -> runs/faithfulness_eval.json (development set)
  python scripts/eval_faithfulness.py runs/reports3 runs/report_faithfulness_annotations_reports3.csv runs/faithfulness_eval_reports3.json
  python scripts/eval_faithfulness.py runs/reports4 runs/report_faithfulness_annotations_reports4.csv runs/faithfulness_eval_reports4.json
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import beta

from deepfake.report import generator as G


def decide(c, ev, rules):
    checks = [("invalid citation", lambda: any(i not in ev for i in c["evidence_ids"])), ("number mismatch", lambda: not G._numbers_ok(c, ev)),
              ("overgeneralisation", lambda: bool(G.UNIVERSAL.search(c["text"]))), ("qualifier mismatch", lambda: not G._qualifier_ok(c, ev)),
              ("binding mismatch", lambda: not G._binding_ok(c, ev)), ("verdict overreach", lambda: G._overreach(c["text"]))][:rules]
    return next((name for name, bad in checks if bad()), None)


def upper95(k, n): return float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0          # Clopper-Pearson upper bound


if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3
    reports, ann_path, out_path = Path(a[0] or "runs/archive_v1/reports2"), a[1] or "runs/report_faithfulness_annotations.csv", a[2] or "runs/faithfulness_eval.json"
    ann = pd.read_csv(ann_path, dtype={"report": str}); rows = []
    for f in sorted(reports.glob("*.json")):
        r = json.loads(f.read_text()); ev = {k: dict(text=v, nums=[float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]) for k, v in r["evidence"].items()}
        for c in r["claims"] + r["dropped_claims"]:
            rows.append(dict(report=f.stem, claim=c["text"], old=decide(c, ev, 4), new=decide(c, ev, 6)))
    df = pd.DataFrame(rows).merge(ann[["report", "claim", "label"]], on=["report", "claim"], how="left", validate="one_to_one")
    assert df.label.notna().all(), "every claim must be annotated"
    bad = df.label != "faithful"; out = {"claims": len(df), "unfaithful": int(bad.sum()), "by_label": df.label.value_counts().to_dict()}
    for v in ("old", "new"):
        kept = df[v].isna()
        out[v] = {"kept": int(kept.sum()), "kept_unfaithful": int((kept & bad).sum()),
                  "kept_unfaithful_rate": float((kept & bad).sum() / kept.sum()), "kept_unfaithful_rate_upper95": upper95(int((kept & bad).sum()), int(kept.sum())),
                  "dropped_faithful": int((~kept & ~bad).sum()), "recall_of_unfaithful": float((~kept & bad).sum() / bad.sum()),
                  "precision_of_drops": float((~kept & bad).sum() / (~kept).sum()), "drops_by_rule": df[v].value_counts().to_dict()}
    Path(out_path).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
