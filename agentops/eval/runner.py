"""评测：跑任务集，算成功率 / 工具准确率 / 步数 / 延迟 / token。

判定规则故意做得"机械"：工具集合要完全对上，关键信息要能在回答里找到。
不请 LLM 当裁判，是为了让这个数字可复现、可被别人跑出来。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol


@dataclass
class Task:
    id: str
    category: str
    question: str
    expected_tools: list[str] = field(default_factory=list)
    expect_any: list[list[str]] = field(default_factory=list)
    max_steps: int | None = None
    note: str = ""


class Runnable(Protocol):
    def run(self, question: str, memory=None) -> Any: ...


def load_tasks(path: Path) -> list[Task]:
    tasks: list[Task] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        tasks.append(
            Task(
                id=row["id"],
                category=row.get("category", "misc"),
                question=row["question"],
                expected_tools=list(row.get("expected_tools", [])),
                expect_any=[list(g) for g in row.get("expect_any", [])],
                max_steps=row.get("max_steps"),
                note=row.get("note", ""),
            )
        )
    return tasks


def _norm(s: str) -> str:
    """归一化：小写、去空白、去千分位逗号（56,768.48 与 56768 视为同一数字）。"""
    t = str(s).lower()
    for ch in (",", "，", "\u3000", " ", "\t", "\n", "\r"):
        t = t.replace(ch, "")
    return t


def judge(task: Task, answer: str, tools_used: Iterable[str]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    used = list(tools_used)
    if sorted(set(used)) != sorted(set(task.expected_tools)):
        reasons.append(f"工具不匹配 期望{sorted(set(task.expected_tools))} 实际{sorted(set(used))}")
    text = _norm(answer)
    for group in task.expect_any:
        if not any(_norm(k) in text for k in group):
            reasons.append(f"缺少关键信息 {group[:3]}")
    return (not reasons), reasons


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    if len(vs) == 1:
        return vs[0]
    k = (len(vs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vs) - 1)
    return vs[lo] + (vs[hi] - vs[lo]) * (k - lo)


def run_eval(
    agent: Runnable,
    tasks: list[Task],
    *,
    planner: str,
    model: str = "",
    limit: int | None = None,
    on_row=None,
) -> dict:
    rows: list[dict] = []
    t_start = time.perf_counter()
    todo = tasks[:limit] if limit else tasks
    for t in todo:
        t0 = time.perf_counter()
        try:
            res = agent.run(t.question)
            answer, tools_used, steps, tokens, stop = res.answer, res.tools_used, res.steps, res.total_tokens, res.stop_reason
            trace_id, error = res.trace.trace_id, None
        except Exception as e:  # 单题崩了不能中断整轮
            answer, tools_used, steps, tokens, stop = "", [], 0, 0, "exception"
            trace_id, error = "", f"{type(e).__name__}: {e}"
        ok, reasons = judge(t, answer, tools_used)
        row = {
            "id": t.id,
            "category": t.category,
            "ok": ok,
            "reasons": reasons,
            "steps": steps,
            "tools": tools_used,
            "tokens": tokens,
            "stop_reason": stop,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "answer": answer[:600],
            "trace_id": trace_id,
            "error": error,
        }
        rows.append(row)
        if on_row:
            on_row(row)

    return _summarize(rows, planner, model, round(time.perf_counter() - t_start, 2))


def _summarize(rows: list[dict], planner: str, model: str | None, wall_seconds: float,
               started_at: str | None = None) -> dict:
    lat = [r["latency_ms"] for r in rows]
    n = len(rows)
    by_cat: dict[str, dict] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"n": 0, "ok": 0, "tokens": 0, "steps": 0})
        c["n"] += 1
        c["ok"] += int(r["ok"])
        c["tokens"] += r["tokens"]
        c["steps"] += r["steps"]
    for c in by_cat.values():
        c["success_rate"] = round(c["ok"] / c["n"], 4) if c["n"] else 0.0
        c["avg_tokens"] = round(c["tokens"] / c["n"], 1) if c["n"] else 0.0
        c["avg_steps"] = round(c["steps"] / c["n"], 2) if c["n"] else 0.0

    summary = {
        "n": n,
        "success": sum(1 for r in rows if r["ok"]),
        "success_rate": round(sum(1 for r in rows if r["ok"]) / n, 4) if n else 0.0,
        "avg_steps": round(sum(r["steps"] for r in rows) / n, 2) if n else 0.0,
        "avg_tokens": round(sum(r["tokens"] for r in rows) / n, 1) if n else 0.0,
        "total_tokens": sum(r["tokens"] for r in rows),
        "latency_p50_ms": round(_pct(lat, 0.5), 2),
        "latency_p95_ms": round(_pct(lat, 0.95), 2),
        "errors": sum(1 for r in rows if r["error"]),
        "wall_seconds": wall_seconds,
        "by_category": by_cat,
    }
    return {
        "planner": planner,
        "model": model,
        "summary": summary,
        "rows": rows,
        "started_at": started_at or time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def render_md(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"# 评测报告（planner={report['planner']}，model={report['model'] or '-'}）",
        "",
        f"- 任务数：{s['n']}，成功 {s['success']}，成功率 **{s['success_rate'] * 100:.1f}%**",
        f"- 平均步数 {s['avg_steps']}，平均 token {s['avg_tokens']}（合计 {s['total_tokens']}）",
        f"- 端到端延迟 p50 {s['latency_p50_ms']} ms / p95 {s['latency_p95_ms']} ms，整轮 {s['wall_seconds'] or '未统计（续跑）'}",
        "",
        "| 类别 | n | 成功 | 成功率 | 平均步数 | 平均 token |",
        "|---|---|---|---|---|---|",
    ]
    for cat, c in sorted(report["summary"]["by_category"].items()):
        lines.append(f"| {cat} | {c['n']} | {c['ok']} | {c['success_rate'] * 100:.1f}% | {c['avg_steps']} | {c['avg_tokens']} |")
    failed = [r for r in report["rows"] if not r["ok"]]
    if failed:
        lines += ["", "## 失败用例", "", "| id | 原因 | 停止原因 | 回答节选 |", "|---|---|---|---|"]
        for r in failed[:20]:
            lines.append(f"| {r['id']} | {'; '.join(r['reasons'])[:120]} | {r['stop_reason']} | {r['answer'][:80].replace('|', '/')} |")
    return "\n".join(lines) + "\n"
