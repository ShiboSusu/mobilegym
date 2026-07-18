"""Reference-trajectory loading and min-step reference selection.

A reference for a task instance is the **min-step successful trajectory** among
the four arms on that identical instance (ties broken toward the cheaper arm).
Method A then walks the reference's stored (screenshot, action) states — no sim
replay needed — querying each arm at every state.

Trajectory JSON schema (guiclaw ``TrajectoryRecorder`` output, confirmed
2026-07-19):

    top:  instruction, platform, subtasks, steps, screenshots
    step: step, subtask, attempt, phase, model_output, action, screenshot,
          app, token_usage
      - action:        guiclaw-native dict {action_type, x, y, x2, y2, text,
                       params, ...}
      - screenshot:    path RELATIVE to the traj.json directory, e.g.
                       "attempt_01/screenshots/001_tap.png"
      - model_output:  {content: <raw response incl. any Thought>, tool_calls}
      - token_usage:   {prompt, completion, total}
      - final step:    action_type == "done", status == "success"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench_env.router import arm_cost


@dataclass(frozen=True)
class ReferenceStep:
    """One state on the reference trajectory."""

    index: int
    action: dict[str, Any]              # guiclaw-native action taken at this state
    screenshot_path: str               # absolute path to the current screenshot
    app: str | None = None
    model_output: str = ""             # raw reference response (audit only)
    token_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def action_type(self) -> str:
        return str(self.action.get("action_type", "") or "")


@dataclass(frozen=True)
class ReferenceTrajectory:
    instruction: str
    platform: str
    steps: tuple[ReferenceStep, ...]
    source_arm: str = ""
    source_path: str = ""

    def __len__(self) -> int:
        return len(self.steps)


def load_trajectory(traj_json_path: str | Path, *, source_arm: str = "") -> ReferenceTrajectory:
    """Parse a traj.json into a :class:`ReferenceTrajectory`, resolving each
    step's screenshot path to an absolute path against the traj directory."""
    path = Path(traj_json_path)
    traj_dir = path.parent
    data = json.loads(path.read_text(encoding="utf-8"))

    raw_steps = data.get("steps") or []
    steps: list[ReferenceStep] = []
    for i, s in enumerate(raw_steps):
        shot = s.get("screenshot")
        shot_abs = str((traj_dir / shot).resolve()) if shot else ""
        mo = s.get("model_output") or {}
        content = mo.get("content", "") if isinstance(mo, dict) else str(mo)
        steps.append(
            ReferenceStep(
                index=i,
                action=s.get("action") or {},
                screenshot_path=shot_abs,
                app=s.get("app"),
                model_output=content or "",
                token_usage=s.get("token_usage") or {},
            )
        )

    return ReferenceTrajectory(
        instruction=str(data.get("instruction", "")),
        platform=str(data.get("platform", "")),
        steps=tuple(steps),
        source_arm=source_arm,
        source_path=str(path),
    )


@dataclass(frozen=True)
class ArmOutcome:
    """One arm's result on a single task instance."""

    arm: str
    success: bool
    n_steps: int
    traj_path: str | None = None


def select_reference(outcomes: list[ArmOutcome]) -> ArmOutcome | None:
    """Pick the reference arm for one instance: fewest steps among *successful*
    arms, ties broken toward the cheaper arm. Returns ``None`` if no arm
    succeeded (instance is excluded from router training — no reference).
    """
    winners = [o for o in outcomes if o.success and o.traj_path]
    if not winners:
        return None
    return min(winners, key=lambda o: (o.n_steps, arm_cost(o.arm)))
