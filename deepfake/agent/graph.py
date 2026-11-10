"""Agent orchestrator: a LangGraph state machine. The agent controls which evidence is gathered; the verdict is always
the calibrated fusion model's output. Policies: run_all | scripted | llm.

   plan -> run_initial -> assess --(confident or budget spent)--> finalize
                            ^---------- act (one action per step) <--- (uncertain)
"""
import time
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from deepfake.tools.suite import Suite, window_features

BAND = (0.25, 0.75)
DISAGREE = 0.5
SCRIPTED_ORDER = ["temporal_head", "dino_head", "second_window", "temporal", "frequency"]


class S(TypedDict, total=False):
    path: str; cached: Any; t0: float; windows: list; scores: dict; results: list; trace: list; calls: int
    cost: int; wall_s: float; provider: Any; windows_exhausted: bool; p: float; cm: Any; done: bool; kb: list; vlm: Any; taken: list; llm_failures: int; uncertain: bool


class Agent:
    def __init__(self, suite, policy="llm", use_cm=True, use_vlm=False, retriever=None, budget=12, time_cap=180.0, max_windows=2, all_windows=False):
        self.max_windows, self.all_windows = max_windows, all_windows
        self.suite, self.policy, self.use_cm, self.use_vlm, self.ret = suite, policy, use_cm, use_vlm, retriever
        self.budget, self.time_cap = budget, time_cap
        g = StateGraph(S)
        for n in ("plan", "run_initial", "assess", "act", "finalize"): g.add_node(n, getattr(self, n))
        g.set_entry_point("plan"); g.add_edge("plan", "run_initial"); g.add_edge("run_initial", "assess")
        g.add_conditional_edges("assess", lambda s: "act" if s["uncertain"] and not s["done"] else "finalize", {"act": "act", "finalize": "finalize"})
        g.add_edge("act", "assess"); g.add_edge("finalize", END)
        self.graph = g.compile()

    # ---- helpers -------------------------------------------------------------------------------------
    def _run(self, s, tool, w):
        if tool in s["scores"] and len(s["scores"][tool]) > w: return
        if hasattr(self.suite, "supports") and not self.suite.supports(tool, s["windows"][w]): return
        r = self.suite.run_tool(tool, s["windows"][w], len(s["results"]) + 1)
        s["results"].append(r); s["scores"].setdefault(tool, []).append(r.score); s["calls"] += 1; s["cost"] += self.suite.COST[tool]

    def _fuse(self, s):
        return self.suite.fuse(s["scores"], s["cm"] if self.use_cm else None)

    def _available(self, s):
        acts = [f"run_tool:{t}" for t in self.suite.OPTIONAL if t not in s["scores"]]
        if len(s["windows"]) < self.max_windows and not s.get("windows_exhausted"): acts.append("second_window")
        if self.ret is not None and "query_kb" not in s["taken"]: acts.append("query_kb")
        if self.use_vlm and s["vlm"] is None: acts.append("vlm_inspect")
        return acts + ["finish"]

    # ---- nodes ---------------------------------------------------------------------------------------
    def plan(self, s):
        s.update(t0=time.time(), scores={}, results=[], trace=[], calls=0, cost=0, done=False, kb=[], vlm=None, taken=[], llm_failures=0)
        s["provider"] = s.get("provider") or (lambda k: self.suite.window_features(s["path"], 2.0 * k))
        s["windows"] = [s["cached"] if s.get("cached") is not None else s["provider"](0)]
        if s["windows"][0] is None: raise ValueError(f"no decodable video frames in {s['path']}")
        s["cm"] = self.suite.case_similarity(s["windows"][0]) if self.use_cm else None
        s["trace"].append(f"plan: policy={self.policy} cm={'on' if self.use_cm else 'off'} vlm={'on' if self.use_vlm else 'off'}")
        return s

    def run_initial(self, s):
        for t in (self.suite.ALL if self.policy == "run_all" else self.suite.BASE): self._run(s, t, 0)
        if self.policy == "run_all" and self.all_windows:                 # score every available window too (no escalation logic)
            for k in range(1, self.max_windows):
                w = s["provider"](k)
                if w is None: break
                s["windows"].append(w)
                for t in list(s["scores"]): self._run(s, t, k)
        s["p"] = self._fuse(s); s["trace"].append(f"initial tools -> p={s['p']:.3f}")
        return s

    def assess(self, s):
        base = [np.mean(s["scores"][t]) for t in s["scores"]]
        s["p"] = self._fuse(s)
        s["uncertain"] = (BAND[0] < s["p"] < BAND[1]) or (max(base) - min(base) > DISAGREE)
        if self.policy == "run_all" or s["calls"] >= self.budget or time.time() - s["t0"] > self.time_cap: s["done"] = True
        return s

    def act(self, s):
        avail = self._available(s)
        action, why = None, ""
        if self.policy == "llm" and s["llm_failures"] < 2:
            try:
                from deepfake.agent.policy import choose
                action, why = choose(s, avail, self.budget)
            except Exception as e:
                s["llm_failures"] += 1; s["trace"].append(f"llm policy error ({type(e).__name__}); fallback")
            if action is not None and action not in avail:
                s["llm_failures"] += 1; s["trace"].append(f"llm chose invalid action {action!r}; fallback"); action = None
        if action is None:                                           # scripted fallback / scripted policy
            order = [a for o in SCRIPTED_ORDER for a in avail if a.replace("run_tool:", "") == o]
            order += [a for a in avail if a.startswith("run_tool:") and a not in order]      # any other optional tool (e.g. ml_head) is still reachable
            action = order[0] if order else "finish"
            why = why or "scripted escalation order"
        s["trace"].append(f"act: {action} ({why})"); s["taken"].append(action)
        if action == "finish": s["done"] = True
        elif action.startswith("run_tool:"): self._run(s, action.split(":")[1], 0)
        elif action == "second_window":
            w = s["provider"](len(s["windows"]))
            if w is None: s["trace"].append("next window unavailable (clip too short)"); s["windows_exhausted"] = True
            else:
                s["windows"].append(w)
                for t in list(s["scores"]): self._run(s, t, 1)
        elif action == "query_kb":
            from deepfake.agent.policy import findings_query
            s["kb"] = self.ret.search(findings_query(s), k=3); s["calls"] += 1
        elif action == "vlm_inspect":
            from deepfake.vlm.inspector import inspect
            frames = s["windows"][0].get("frames")
            if frames is None:
                from deepfake.ingest.normalize import load_frames
                frames, _ = load_frames(s["path"], 0.0)
            s["vlm"] = inspect(frames, len(s["results"]) + 1); s["results"].append(s["vlm"]); s["calls"] += 1
        return s

    def finalize(self, s):
        if self.use_vlm and s["vlm"] is None and self.policy != "llm":
            from deepfake.vlm.inspector import inspect
            frames = s["windows"][0].get("frames")
            if frames is None:
                from deepfake.ingest.normalize import load_frames
                frames, _ = load_frames(s["path"], 0.0)
            s["vlm"] = inspect(frames, len(s["results"]) + 1); s["results"].append(s["vlm"]); s["calls"] += 1
        if self.ret is not None and not s["kb"]:
            from deepfake.agent.policy import findings_query
            s["kb"] = self.ret.search(findings_query(s), k=3)
        s["p"] = self._fuse(s); s["wall_s"] = time.time() - s["t0"]
        s["trace"].append(f"final p={s['p']:.3f} calls={s['calls']} wall={s['wall_s']:.1f}s")
        return s

    def analyze(self, path, cached=None, provider=None):
        out = self.graph.invoke({"path": path, "cached": cached, **({"provider": provider} if provider else {})})
        return out
