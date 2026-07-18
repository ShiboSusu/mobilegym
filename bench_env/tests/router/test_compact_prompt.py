"""Tests for the compact prompt builder + append-only rolling summary (pure)."""

from __future__ import annotations

from bench_env.router.compact_prompt import (
    RollingSummary,
    WINDOW,
    terse_action,
    build_compact_prompt,
    build_summarizer_messages,
)


# --- terse_action -----------------------------------------------------------

def test_terse_tap():
    assert terse_action({"action_type": "tap", "x": 232.0, "y": 168.0}) == "tap (232,168)"


def test_terse_scroll_default_down():
    assert terse_action({"action_type": "scroll"}) == "scroll down"
    assert terse_action({"action_type": "scroll", "text": "UP"}) == "scroll up"


def test_terse_type_and_open_app():
    assert terse_action({"action_type": "input_text", "text": "hello"}) == "type 'hello'"
    assert terse_action({"action_type": "open_app", "text": "支付宝"}) == "open_app 支付宝"
    assert terse_action({"action_type": "open_app", "params": {"app_name": "答题卡"}}) == "open_app 答题卡"


def test_terse_nav_and_done():
    assert terse_action({"action_type": "back"}) == "back"
    assert terse_action({"action_type": "done"}) == "done"
    assert terse_action({"action_type": "done", "status": "infeasible"}) == "done (infeasible)"


# --- append-only summary ----------------------------------------------------

def test_collected_facts_append_only():
    s = RollingSummary(collected_facts=("route=22min/6.0km",))
    s2 = s.apply_update({"collected_facts": ["top_transfer=张三/¥5200"]})
    # both retained, order preserved
    assert s2.collected_facts == ("route=22min/6.0km", "top_transfer=张三/¥5200")


def test_collected_facts_dedup():
    s = RollingSummary(collected_facts=("a=1",))
    s2 = s.apply_update({"collected_facts": ["a=1", "b=2"]})
    assert s2.collected_facts == ("a=1", "b=2")


def test_update_never_drops_prior_facts_even_if_omitted():
    s = RollingSummary(collected_facts=("keep=me",))
    s2 = s.apply_update({"current_state": "on settings page"})
    assert "keep=me" in s2.collected_facts
    assert s2.current_state == "on settings page"


def test_done_subgoals_merge_additive():
    s = RollingSummary(done_subgoals=("logged in",))
    s2 = s.apply_update({"done_subgoals": ["opened wallet", "logged in"]})
    assert s2.done_subgoals == ("logged in", "opened wallet")


def test_scalar_fields_overwrite_only_when_nonempty():
    s = RollingSummary(current_state="A", next_focus="X", notes="n")
    s2 = s.apply_update({"current_state": "B", "next_focus": "", "notes": None})
    assert s2.current_state == "B"       # overwritten
    assert s2.next_focus == "X"          # empty -> kept
    assert s2.notes == "n"               # None -> kept


def test_render_contains_all_fields():
    s = RollingSummary(collected_facts=("amt=¥5200",), done_subgoals=("login",),
                       current_state="wallet", next_focus="transfer", notes="edge")
    r = s.render()
    assert "collected_facts: amt=¥5200" in r
    assert "done_subgoals: login" in r
    assert "current_state: wallet" in r
    assert "next_focus: transfer" in r
    assert "notes: edge" in r


def test_render_empty_summary_is_safe():
    r = RollingSummary().render()
    assert "collected_facts: (none yet)" in r
    assert "current_state: (unknown)" in r


# --- compact prompt ---------------------------------------------------------

def test_compact_prompt_single_image_and_window():
    actions = [
        {"action_type": "open_app", "text": "支付宝"},
        {"action_type": "tap", "x": 100, "y": 200},
        {"action_type": "scroll", "text": "down"},
        {"action_type": "tap", "x": 300, "y": 400},
    ]
    msgs = build_compact_prompt("do X", RollingSummary(), actions,
                                "data:image/png;base64,AAAA", policy="POLICY")
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == "POLICY"
    user = msgs[1]
    images = [c for c in user["content"] if c["type"] == "image_url"]
    assert len(images) == 1                      # exactly one screenshot
    text = next(c["text"] for c in user["content"] if c["type"] == "text")
    assert "Goal: do X" in text
    # only last WINDOW steps, oldest of the window dropped (open_app)
    assert "open_app 支付宝" not in text
    assert text.count("- t") == WINDOW
    assert "t-1: tap (300,400)" in text


def test_compact_prompt_no_prior_steps():
    msgs = build_compact_prompt("g", RollingSummary(), [], "data:image/png;base64,AA")
    text = next(c["text"] for c in msgs[0]["content"] if c["type"] == "text")
    assert "(no prior steps)" in text


def test_summarizer_messages_include_prev_and_leaving_step():
    prev = RollingSummary(collected_facts=("x=1",))
    step = {"action": {"action_type": "tap", "x": 10, "y": 20}, "app": "alipay"}
    msgs = build_summarizer_messages(prev, step)
    assert msgs[0]["role"] == "system"
    assert "x=1" in msgs[1]["content"]
    assert "tap (10,20)" in msgs[1]["content"]
    assert "alipay" in msgs[1]["content"]
