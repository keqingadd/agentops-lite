"""python -m agentops.eval --planner llm|rule [--resume]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..agent.loop import Agent
from ..agent.rule import RuleAgent
from ..config import load_settings
from ..llm import ChatLLM
from ..tools.registry import build_registry
from .runner import _summarize, load_tasks, render_md, run_eval


def _load_progress(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 半行（进程被杀）丢掉
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["llm", "rule"], default="llm")
    ap.add_argument("--tasks", default="data/eval/tasks.jsonl")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="续跑：跳过 .progress_<planner>.jsonl 里已有的题")
    args = ap.parse_args()

    s = load_settings()
    reg = build_registry(s)
    trace_dir = Path("traces")
    if args.planner == "rule":
        agent = RuleAgent(s, reg, trace_dir=trace_dir)
        model = "rule"
    else:
        agent = Agent(s, ChatLLM(s), reg, trace_dir=trace_dir)
        model = s.llm_model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / f".progress_{args.planner}.jsonl"
    rows_done = _load_progress(progress) if args.resume else []
    if not args.resume and progress.exists():
        progress.unlink()

    tasks = load_tasks(Path(args.tasks))
    order = {t.id: i for i, t in enumerate(tasks)}
    done_ids = {r["id"] for r in rows_done}
    todo = [t for t in tasks if t.id not in done_ids]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[eval] planner={args.planner} 已完成 {len(done_ids)}，本次待跑 {len(todo)}", flush=True)

    def on_row(row: dict) -> None:
        with progress.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(("OK  " if row["ok"] else "FAIL"), row["id"], row["stop_reason"], row["tools"],
              f"{row['latency_ms']:.0f}ms", f"{row['tokens']}tok", flush=True)

    if todo:
        fresh = run_eval(agent, todo, planner=args.planner, model=model, on_row=on_row)
        rows_done += fresh["rows"]

    rows_done.sort(key=lambda r: order.get(r["id"], 10**6))
    report = _summarize(rows_done, args.planner, model, wall_seconds=0.0)
    report["note"] = "wall_seconds 是最后一次进程的耗时，续跑时不代表整轮墙钟"
    (out / f"eval_{args.planner}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_md(report)
    (out / f"eval_{args.planner}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
