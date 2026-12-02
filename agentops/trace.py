"""极简 span 树：一个任务 = 一棵树，落成 JSON 就能回放。"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Span:
    kind: str  # run | llm | tool | guard
    name: str
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_id: str | None = None
    start_ms: float = 0.0
    end_ms: float | None = None
    status: str = "ok"  # ok | error | timeout | skipped
    attrs: dict[str, Any] = field(default_factory=dict)

    def close(self, status: str = "ok", **attrs: Any) -> "Span":
        self.end_ms = (time.perf_counter() - self._t0) * 1000
        self.status = status
        self.attrs.update({k: v for k, v in attrs.items() if v is not None})
        return self

    _t0: float = 0.0

    @property
    def duration_ms(self) -> float:
        return 0.0 if self.end_ms is None else self.end_ms - self.start_ms

    def to_dict(self) -> dict:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "kind": self.kind,
            "name": self.name,
            "start_ms": round(self.start_ms, 3),
            "end_ms": None if self.end_ms is None else round(self.end_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "attrs": self.attrs,
        }


class Trace:
    def __init__(self, goal: str = "", meta: dict | None = None):
        self.trace_id = uuid.uuid4().hex[:16]
        self.goal = goal
        self.t0 = time.perf_counter()
        self.spans: list[Span] = []
        self.meta = dict(meta or {})
        self.status = "ok"

    def span(self, kind: str, name: str, parent: Span | None = None, **attrs: Any) -> Span:
        s = Span(kind=kind, name=name, parent_id=parent.span_id if parent else None, attrs=dict(attrs))
        s.start_ms = (time.perf_counter() - self.t0) * 1000
        s._t0 = time.perf_counter()
        self.spans.append(s)
        return s

    def finish(self, status: str = "ok") -> None:
        self.status = status

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "goal": self.goal,
            "status": self.status,
            "total_ms": round((time.perf_counter() - self.t0) * 1000, 3),
            "meta": self.meta,
            "spans": [s.to_dict() for s in self.spans],
        }

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{self.trace_id}.json"
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p
