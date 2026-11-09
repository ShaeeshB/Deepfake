"""Common tool interface. Every forensic tool returns a ToolResult; reports may cite only result ids."""
from dataclasses import dataclass, field, asdict


@dataclass
class Evidence:
    kind: str                 # "frame_range" | "value" | "heatmap"
    detail: str
    t0: float | None = None
    t1: float | None = None


@dataclass
class ToolResult:
    id: str                   # unique within a run, e.g. "synth_video#1"
    tool: str
    version: str
    score: float | None       # P(synthetic) from this tool alone (uncalibrated), None if not applicable
    confidence: float         # distance of the score from 0.5, in [0, 1]
    evidence: list[Evidence] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    runtime_s: float = 0.0

    def to_dict(self):
        return asdict(self)
