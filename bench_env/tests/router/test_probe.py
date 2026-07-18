"""Tests for the Method A probe orchestrator (fakes for all injected seams)."""

from __future__ import annotations

from bench_env.env.base import Action, ActionType
from bench_env.router.probe import probe_trajectory, summarize_labels
from bench_env.router.traj_io import ReferenceTrajectory, ReferenceStep


def _ref(n):
    steps = []
    for i in range(n):
        steps.append(ReferenceStep(
            index=i,
            action={"action_type": "tap", "x": 100 + i, "y": 200 + i},
            screenshot_path=f"/shots/{i}.png",
            app="demo",
        ))
    return ReferenceTrajectory("goal", "mobilegym", tuple(steps))


def _to_mg(action, w, h):
    # trivial normalizer for tap dicts
    return Action(ActionType.CLICK, {"point": [int(action["x"]), int(action["y"])]})


def _loader(path):
    return f"data:image/png;base64,FAKE::{path}"


def _summarize_recorder(calls):
    def fn(messages):
        calls.append(messages)
        return {"current_state": "advanced"}
    return fn


def test_labels_pick_cheapest_can_do_arm():
    ref = _ref(3)
    arms = ["s1_fast", "s1_slow", "s2_fast", "s2_slow"]

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        # s1_fast proposes the exact ref point (matches); others propose far away
        if arm == "s1_fast":
            # recover ref point from the prompt's step index is awkward; just match
            return Proposal(arm, Action(ActionType.CLICK, {"point": [100, 200]}), {"action_type": "tap"})
        return Proposal(arm, Action(ActionType.CLICK, {"point": [900, 900]}), {"action_type": "tap"})

    labels = probe_trajectory(
        ref, arms, propose=propose, summarize=lambda m: {},
        load_screenshot=_loader, to_mobilegym=lambda a, w, h: Action(ActionType.CLICK, {"point": [100, 200]}),
    )
    assert labels[0].target_arm == "s1_fast"
    assert labels[0].forced_fallback is False


def test_forced_fallback_when_no_arm_matches():
    ref = _ref(2)
    arms = ["s1_fast", "s2_fast"]

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        return Proposal(arm, Action(ActionType.BACK, {}), {"action_type": "back"})

    labels = probe_trajectory(
        ref, arms, propose=propose, summarize=lambda m: {},
        load_screenshot=_loader, to_mobilegym=_to_mg,
    )
    assert all(lb.target_arm == "s2_slow" for lb in labels)
    assert all(lb.forced_fallback for lb in labels)


def test_summarizer_called_for_steps_leaving_window():
    ref = _ref(5)                          # WINDOW=3 -> only step 0 leaves at i=4
    arms = ["s1_fast"]
    calls = []

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        return Proposal(arm, Action(ActionType.CLICK, {"point": [100, 200]}), {})

    labels = probe_trajectory(
        ref, arms, propose=propose, summarize=_summarize_recorder(calls),
        load_screenshot=_loader, to_mobilegym=_to_mg,
    )
    assert len(labels) == 5
    assert len(calls) == 1                  # exactly step 0 folded


def test_prompt_text_recorded_for_audit():
    ref = _ref(1)

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        return Proposal(arm, Action(ActionType.CLICK, {"point": [100, 200]}), {})

    labels = probe_trajectory(
        ref, ["s1_fast"], propose=propose, summarize=lambda m: {},
        load_screenshot=_loader, to_mobilegym=_to_mg,
    )
    assert "Goal: goal" in labels[0].prompt_text


def test_summarize_labels_aggregation():
    ref = _ref(3)
    arms = ["s1_fast", "s2_slow"]

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        pt = [100, 200] if arm == "s1_fast" else [900, 900]
        return Proposal(arm, Action(ActionType.CLICK, {"point": pt}), {}, prompt_tokens=10, completion_tokens=5)

    labels = probe_trajectory(
        ref, arms, propose=propose, summarize=lambda m: {},
        load_screenshot=_loader, to_mobilegym=lambda a, w, h: Action(ActionType.CLICK, {"point": [100, 200]}),
    )
    agg = summarize_labels(labels)
    assert agg["n_steps"] == 3
    assert agg["per_arm_probe_calls"]["s1_fast"] == 3
    assert agg["per_arm_can_do"]["s1_fast"] == 3
    assert agg["per_arm_can_do"]["s2_slow"] == 0
    assert agg["target_distribution"]["s1_fast"] == 3
    assert agg["per_arm_probe_tokens"]["s1_fast"] == 45   # 3*(10+5)


def test_propose_error_marks_arm_cannot_do():
    ref = _ref(1)

    def propose(arm, messages):
        from bench_env.router.probe import Proposal
        return Proposal(arm, None, error="timeout")

    labels = probe_trajectory(
        ref, ["s1_fast"], propose=propose, summarize=lambda m: {},
        load_screenshot=_loader, to_mobilegym=_to_mg,
    )
    assert labels[0].target_arm == "s2_slow"      # fallback
    assert labels[0].verdicts[0].error == "timeout"
