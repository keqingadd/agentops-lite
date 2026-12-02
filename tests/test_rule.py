from __future__ import annotations

from agentops.agent.rule import _plan, _render


def test_policy_routing():
    plan = _plan("国家励志奖学金一年多少钱")
    assert plan[0][0] == "policy_search"


def test_metrics_action_inference():
    assert _plan("2020年负荷峰值是多少")[0][1]["action"] == "peaks"
    assert _plan("2020年每天负荷趋势")[0][1]["action"] == "daily"
    assert _plan("2020年负荷总体统计")[0][1]["action"] == "summary"


def test_metrics_date_range():
    args = _plan("2020-01-01 到 2020-03-31 的负荷统计")[0][1]
    assert args["start"] == "2020-01-01" and args["end"] == "2020-03-31"


def test_web_routing():
    plan = _plan("帮我看下 https://example.com 这个页面")
    assert plan[0][0] == "web_fetch"
    assert plan[0][1]["url"] == "https://example.com"


def test_render_policy_no_hit():
    assert "没有找到" in _render("policy_search", {"hit": False})


def test_multi_tool_plan():
    plan = _plan("2020年的最大负荷是多少？另外告诉我国家助学金平均资助标准。")
    names = [p[0] for p in plan]
    assert names == ["metrics_query", "policy_search"]


def test_chinese_date_and_range():
    args = _plan("2020年7月1日的峰值负荷是多少")[0][1]
    assert args["action"] == "peaks"
    assert args["start"] == "2020-07-01" and args["end"] == "2020-07-01"
    rng = _plan("2020年7月1日到7月7日每天的平均负荷")[0][1]
    assert rng["action"] == "daily"
    assert rng["start"] == "2020-07-01" and rng["end"] == "2020-07-07"


def test_vision_path_forward_slash():
    plan = _plan("检测 D:/data/mvtec/bottle/test/good/000.png 有没有缺陷，类别 bottle")
    assert plan[0][0] == "defect_check"
    assert plan[0][1]["image_path"].endswith("000.png")
    assert plan[0][1]["category"] == "bottle"


def test_paraphrase_without_keywords_gives_no_plan():
    assert _plan("报到的时候钱不够，能先入学吗？") == []
