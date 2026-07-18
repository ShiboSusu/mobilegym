"""Per-step fast/slow GUI router — data pipeline and probe harness.

This package builds the training data for a **per-step dynamic router** that, at
each step of an episode, dispatches to the *cheapest arm that can complete that
step*. Arm cost order (cheap -> expensive): ``s1_fast < s1_slow < s2_fast <
s2_slow`` (model size, then thinking); ``s2_slow`` is the fallback.

Design is locked in ``ROUTER_DESIGN.md``. Objective is lexicographic:
**SR >- token >- step/time**.

Modules:
* :mod:`bench_env.router.action_match` — tolerance-based action equivalence
  (Method A ``can_do`` predicate), pure and unit-testable.
* :mod:`bench_env.router.compact_prompt` — the compact per-step prompt (goal +
  append-only structured rolling summary + last-3-steps terse + single current
  screenshot), shared by probe AND the eventual router.
* :mod:`bench_env.router.traj_io` — reference-trajectory loading and the
  min-step reference selection.
"""

from __future__ import annotations

# Arm cost order (index = cost rank). Lower is cheaper.
ARM_COST_ORDER: tuple[str, ...] = ("s1_fast", "s1_slow", "s2_fast", "s2_slow")

#: Fallback arm when no cheaper arm can do a step (the strongest / most expensive).
FALLBACK_ARM: str = "s2_slow"


def arm_cost(arm: str) -> int:
    """Cost rank of an arm (lower = cheaper). Unknown arms sort last."""
    try:
        return ARM_COST_ORDER.index(arm)
    except ValueError:
        return len(ARM_COST_ORDER)


def cheapest(arms: list[str]) -> str | None:
    """Cheapest arm among ``arms`` by :data:`ARM_COST_ORDER`; ``None`` if empty."""
    return min(arms, key=arm_cost) if arms else None
