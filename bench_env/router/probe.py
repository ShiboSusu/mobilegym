"""Method A probe orchestrator.

Walks a reference trajectory state-by-state, and at each state asks every arm
(via the shared compact prompt) for its next action, matches each proposal to
the reference action, and labels the step with the **cheapest arm that can do
it** (else the fallback ``s2_slow``). Maintains the append-only rolling summary
incrementally (folding each step as it leaves the last-3 window).

The three external effects are **injected seams** so this orchestrator is pure
and unit-testable; the cluster runner wires the real implementations:

* ``propose(arm, messages) -> Proposal`` — call that arm's endpoint with the
  compact prompt and parse its output into a normalized MobileGym action (on the
  cluster: ``SingleModelProvider.chat`` + ``guiclaw.parse_action`` +
  ``guiclaw_to_mobilegym``).
* ``summarize(messages) -> dict`` — call s1_fast@temp0 for the summary update
  (parsed to a dict of the 5 fields).
* ``load_screenshot(path) -> data_url`` — read a screenshot file into a
  ``data:image/...;base64,...`` URL.
* ``to_mobilegym(action_dict, w, h) -> Action`` — normalize a guiclaw-native
  action dict to MobileGym space (cluster: parse_action + guiclaw_to_mobilegym).

Audit (per ``ROUTER_DESIGN.md``): every step records the full prompt text, each
arm's proposal + tokens + latency, the ``can_do`` verdicts with reasons, and the
chosen target arm.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable

from bench_env.env.base import Action
from bench_env.router import ARM_COST_ORDER, FALLBACK_ARM, cheapest
from bench_env.router.action_match import can_do, DEFAULT_TAU
from bench_env.router.compact_prompt import (
    RollingSummary,
    WINDOW,
    build_compact_prompt,
    build_summarizer_messages,
)
from bench_env.router.traj_io import ReferenceTrajectory, ReferenceStep


@dataclass
class Proposal:
    """One arm's proposed action at a reference state."""

    arm: str
    action: Action | None                 # normalized MobileGym action (None on error)
    raw_action: dict[str, Any] = field(default_factory=dict)   # guiclaw-native (audit)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None


@dataclass
class ArmVerdict:
    arm: str
    can_do: bool
    reason: str
    raw_action: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    error: str | None = None


@dataclass
class StepLabel:
    index: int
    reference_action: dict[str, Any]
    reference_app: str | None
    target_arm: str                       # cheapest can_do arm, else FALLBACK_ARM
    forced_fallback: bool                 # True if no arm could do it
    verdicts: list[ArmVerdict]
    prompt_text: str                      # full compact-prompt text (audit)


ProposeBatchFn = Callable[[list[str], list[dict[str, Any]]], dict[str, "Proposal"]]
SummarizeFn = Callable[[list[dict[str, Any]]], dict[str, Any]]
ScreenshotLoader = Callable[[str], str]
ToMobileGymFn = Callable[[dict[str, Any], int | None, int | None], Action]


def _prompt_text(messages: list[dict[str, Any]]) -> str:
    """Extract the user text block from a compact prompt (image dropped)."""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if part.get("type") == "text":
                    return part["text"]
    return ""


def probe_trajectory(
    ref: ReferenceTrajectory,
    arms: list[str],
    *,
    propose_batch: ProposeBatchFn,
    summarize: SummarizeFn,
    load_screenshot: ScreenshotLoader,
    to_mobilegym: ToMobileGymFn,
    policy: str = "",
    tau: int = DEFAULT_TAU,
    screen_wh: tuple[int | None, int | None] = (None, None),
) -> list[StepLabel]:
    """Produce a per-step router label for every state of ``ref``.

    ``arms`` are the candidate arm names (subset/order of
    :data:`ARM_COST_ORDER`). ``propose_batch(arms, messages)`` queries all arms
    for one state (concurrently in the runner) and returns ``{arm: Proposal}``.
    Coordinates are normalized with ``screen_wh`` when given (guiclaw non-default
    profiles emit absolute pixels).
    """
    sw, sh = screen_wh
    summary = RollingSummary()
    folded_upto = 0                       # steps[0:folded_upto] are in the summary
    labels: list[StepLabel] = []

    for i, step in enumerate(ref.steps):
        # fold any steps that have now scrolled out of the last-3 window
        covered = max(0, i - WINDOW)
        while folded_upto < covered:
            leaving = ref.steps[folded_upto]
            update = summarize(build_summarizer_messages(summary, _step_dict(leaving)))
            summary = summary.apply_update(update or {})
            folded_upto += 1

        window_actions = [ref.steps[j].action for j in range(covered, i)]
        screenshot_url = load_screenshot(step.screenshot_path)
        messages = build_compact_prompt(
            ref.instruction, summary, window_actions, screenshot_url, policy=policy
        )

        ref_mg = _safe_to_mg(to_mobilegym, step.action, sw, sh)
        proposals = propose_batch(arms, messages)

        verdicts: list[ArmVerdict] = []
        for arm in arms:
            p = proposals.get(arm) or Proposal(arm, None, error="no_proposal")
            if p.action is None or ref_mg is None:
                verdicts.append(ArmVerdict(
                    arm, False, p.error or "no action/ref", p.raw_action,
                    p.prompt_tokens, p.completion_tokens, p.latency_s, p.error))
                continue
            m = can_do(ref_mg, p.action, tau=tau)
            verdicts.append(ArmVerdict(
                arm, bool(m), m.reason, p.raw_action,
                p.prompt_tokens, p.completion_tokens, p.latency_s, p.error))

        winners = [v.arm for v in verdicts if v.can_do]
        target = cheapest(winners) if winners else FALLBACK_ARM
        labels.append(StepLabel(
            index=i,
            reference_action=step.action,
            reference_app=step.app,
            target_arm=target,
            forced_fallback=not winners,
            verdicts=verdicts,
            prompt_text=_prompt_text(messages),
        ))

    return labels


def _step_dict(step: ReferenceStep) -> dict[str, Any]:
    return {"action": step.action, "app": step.app}


def _safe_to_mg(fn: ToMobileGymFn, action: dict[str, Any], sw, sh) -> Action | None:
    try:
        return fn(action, sw, sh)
    except Exception:
        return None


# --------------------------------------------------------------------------
# audit aggregation
# --------------------------------------------------------------------------

def summarize_labels(labels: list[StepLabel]) -> dict[str, Any]:
    """Aggregate per-arm call counts, token totals, and target distribution for
    one trajectory — the audit metrics required by ``ROUTER_DESIGN.md``."""
    per_arm_calls = {a: 0 for a in ARM_COST_ORDER}
    per_arm_can_do = {a: 0 for a in ARM_COST_ORDER}
    per_arm_tokens = {a: 0 for a in ARM_COST_ORDER}
    target_dist = {a: 0 for a in ARM_COST_ORDER}
    forced = 0
    for lb in labels:
        target_dist[lb.target_arm] = target_dist.get(lb.target_arm, 0) + 1
        forced += int(lb.forced_fallback)
        for v in lb.verdicts:
            per_arm_calls[v.arm] = per_arm_calls.get(v.arm, 0) + 1
            per_arm_can_do[v.arm] = per_arm_can_do.get(v.arm, 0) + int(v.can_do)
            per_arm_tokens[v.arm] = per_arm_tokens.get(v.arm, 0) + v.prompt_tokens + v.completion_tokens
    return {
        "n_steps": len(labels),
        "target_distribution": target_dist,
        "forced_fallback_steps": forced,
        "per_arm_probe_calls": per_arm_calls,
        "per_arm_can_do": per_arm_can_do,
        "per_arm_probe_tokens": per_arm_tokens,
    }
