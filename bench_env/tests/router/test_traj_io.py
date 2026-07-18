"""Tests for reference-trajectory loading + min-step selection."""

from __future__ import annotations

import json

from bench_env.router.traj_io import (
    ArmOutcome,
    load_trajectory,
    select_reference,
)


def test_min_step_selection_picks_fewest_steps():
    outs = [
        ArmOutcome("s1_fast", True, 12, "a"),
        ArmOutcome("s2_slow", True, 8, "b"),
        ArmOutcome("s2_fast", True, 10, "c"),
    ]
    assert select_reference(outs).arm == "s2_slow"     # 8 steps wins


def test_tie_break_prefers_cheaper_arm():
    outs = [
        ArmOutcome("s2_slow", True, 9, "b"),
        ArmOutcome("s1_fast", True, 9, "a"),           # same steps, cheaper
    ]
    assert select_reference(outs).arm == "s1_fast"


def test_failed_arms_ignored():
    outs = [
        ArmOutcome("s1_fast", False, 3, "a"),          # fewer steps but failed
        ArmOutcome("s2_slow", True, 20, "b"),
    ]
    assert select_reference(outs).arm == "s2_slow"


def test_no_successful_arm_returns_none():
    outs = [ArmOutcome("s1_fast", False, 3, "a"), ArmOutcome("s2_slow", False, 5, "b")]
    assert select_reference(outs) is None


def test_success_without_traj_path_excluded():
    outs = [ArmOutcome("s1_fast", True, 3, None), ArmOutcome("s2_fast", True, 7, "c")]
    assert select_reference(outs).arm == "s2_fast"


def test_load_trajectory_resolves_screenshot_and_fields(tmp_path):
    traj = {
        "instruction": "buy a ticket",
        "platform": "mobilegym",
        "steps": [
            {
                "step": 1, "app": "railway", "phase": "act",
                "action": {"action_type": "tap", "x": 232.0, "y": 168.0},
                "screenshot": "attempt_01/screenshots/001_tap.png",
                "model_output": {"content": "Thought: tap search\nAction: tap", "tool_calls": []},
                "token_usage": {"prompt": 100, "completion": 20, "total": 120},
            },
            {
                "step": 2, "app": "railway", "phase": "act",
                "action": {"action_type": "done", "status": "success"},
                "screenshot": "attempt_01/screenshots/002_done.png",
                "model_output": {"content": "done"},
                "token_usage": {"prompt": 90, "completion": 5, "total": 95},
            },
        ],
    }
    p = tmp_path / "traj.json"
    p.write_text(json.dumps(traj), encoding="utf-8")

    ref = load_trajectory(p, source_arm="s2_slow")
    assert ref.instruction == "buy a ticket"
    assert ref.source_arm == "s2_slow"
    assert len(ref) == 2
    s0 = ref.steps[0]
    assert s0.action_type == "tap"
    assert s0.app == "railway"
    assert s0.token_usage["total"] == 120
    assert "Thought: tap search" in s0.model_output
    # screenshot resolved to absolute under the traj dir
    assert s0.screenshot_path == str((tmp_path / "attempt_01/screenshots/001_tap.png").resolve())
    assert ref.steps[1].action_type == "done"
