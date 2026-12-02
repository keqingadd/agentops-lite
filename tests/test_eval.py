from __future__ import annotations

from agentops.eval.runner import Task, _pct, judge, render_md, run_eval


def test_judge_ok():
    t = Task(id="t1", category="policy", question="?", expected_tools=["policy_search"], expect_any=[["5000"], ["国家励志奖学金"]])
    ok, reasons = judge(t, "国家励志奖学金每年 5000 元", ["policy_search"])
    assert ok, reasons


def test_judge_tool_mismatch_and_missing_fact():
    t = Task(id="t2", category="metrics", question="?", expected_tools=["metrics_query"], expect_any=[["75551"]])
    ok, reasons = judge(t, "峰值是 70000", ["metrics_query", "policy_search"])
    assert not ok and len(reasons) == 2


def test_pct():
    assert _pct([1, 2, 3, 4], 0.5) == 2.5
    assert _pct([5], 0.95) == 5


class _FakeAgent:
    def __init__(self, answers):
        self.answers = answers

    def run(self, q, memory=None):
        from agentops.agent.loop import AgentResult
        from agentops.trace import Trace

        a, tools = self.answers[q]
        return AgentResult(answer=a, trace=Trace(goal=q), steps=1, tool_calls=[{"name": t} for t in tools], usage={"total_tokens": 10}, stop_reason="final")


def test_run_eval_aggregates():
    tasks = [
        Task(id="a", category="policy", question="q1", expected_tools=["policy_search"], expect_any=[["5000"]]),
        Task(id="b", category="metrics", question="q2", expected_tools=["metrics_query"], expect_any=[["75551"]]),
    ]
    agent = _FakeAgent({"q1": ("5000 元", ["policy_search"]), "q2": ("不知道", ["metrics_query"])})
    rep = run_eval(agent, tasks, planner="fake")
    assert rep["summary"]["n"] == 2 and rep["summary"]["success"] == 1
    assert rep["summary"]["by_category"]["policy"]["success_rate"] == 1.0
    assert "成功率" in render_md(rep)


def test_judge_ignores_thousand_separators():
    from agentops.eval.runner import judge, Task

    task = Task(id="t", category="metrics", question="q", expected_tools=["metrics_query"], expect_any=[["56768"]])
    ok, reasons = judge(task, "2019 年平均负荷 **56,768.48** 兆瓦", ["metrics_query"])
    assert ok, reasons
