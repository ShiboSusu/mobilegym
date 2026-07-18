"""Method A action matching — the ``can_do`` predicate.

For a reference state ``s_t`` with reference action ``a_t`` (taken from the
min-step successful trajectory), an arm "can do" step ``t`` if the action it
proposes ``â`` matches ``a_t`` within tolerance. Actions are compared in the
**MobileGym-normalized space** (``ActionType`` enum + ``[0, 1000]`` coords), so
both the reference action and the arm's proposal must first be passed through
:func:`bench_env.agent.guiclaw_action_map.guiclaw_to_mobilegym`; then ``tau`` is
a screen-independent tolerance in ``[0, 1000]`` units.

Matching rules (from ``ROUTER_DESIGN.md`` §Method A):

* same ``action_type`` (a hard gate);
* tap-like (CLICK / LONG_PRESS / DOUBLE_TAP): the point within ``tau``;
* SWIPE (which scroll maps to): same direction;
* DRAG: both endpoints within ``tau`` (a drag is a precise gesture, e.g.
  reordering, not a coarse fling);
* TYPE (input_text): same text (exact, or normalized with ``text_norm``);
* AWAKE (open_app): same target app;
* keypress / wait (BACK / HOME / ENTER / RECENT / WAIT): type match is enough;
* terminal (COMPLETE / ABORT): type match (the reference terminal is always
  COMPLETE, since references are successful trajectories).

This module is **pure** (no I/O, no model calls) so it is fully unit-testable
and its tolerance ``tau`` can be tuned/validated offline against Method B.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

from bench_env.env.base import Action, ActionType

#: Default coordinate tolerance in the [0, 1000] normalized space (~4% of an
#: axis). Tune and validate against Method B on a sample before locking.
DEFAULT_TAU: int = 40

_POINT_TYPES = {ActionType.CLICK, ActionType.LONG_PRESS, ActionType.DOUBLE_TAP}
_TYPE_ONLY = {ActionType.BACK, ActionType.HOME, ActionType.ENTER, ActionType.RECENT, ActionType.WAIT}
_TERMINAL = {ActionType.COMPLETE, ActionType.ABORT}


@dataclass(frozen=True)
class MatchResult:
    """Outcome of a ``can_do`` comparison, with an auditable reason."""

    matched: bool
    reason: str

    def __bool__(self) -> bool:  # allow ``if can_do(...):``
        return self.matched


def _dist(p: list[int] | None, q: list[int] | None) -> float | None:
    if not p or not q or len(p) < 2 or len(q) < 2:
        return None
    return math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1]))


def _swipe_direction(p1: list[int] | None, p2: list[int] | None) -> str | None:
    """Dominant-axis direction of a swipe vector ``p1 -> p2``.

    Uses screen-content semantics: a finger moving up (p1 below p2) scrolls the
    content down, but here we report the raw *finger* direction so two swipes
    match iff the finger travels the same way. Returns one of
    ``up/down/left/right`` or ``None`` for a degenerate (zero) vector.
    """
    d = _dist(p1, p2)
    if d is None or d == 0:
        return None
    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def _norm_text(s: str) -> str:
    """Normalize for text comparison: NFKC, strip, collapse inner whitespace,
    casefold (ASCII case only matters; CJK is unaffected)."""
    s = unicodedata.normalize("NFKC", s or "").strip()
    s = " ".join(s.split())
    return s.casefold()


def _text_value(a: Action) -> str:
    return str(a.data.get("value", ""))


def can_do(
    reference: Action,
    proposed: Action,
    tau: int = DEFAULT_TAU,
    *,
    text_norm: bool = True,
) -> MatchResult:
    """Whether ``proposed`` matches ``reference`` within tolerance.

    Both actions must already be in MobileGym-normalized space (see module
    docstring). ``tau`` is the point tolerance in ``[0, 1000]`` units.
    """
    rt, pt = reference.action_type, proposed.action_type
    if rt != pt:
        return MatchResult(False, f"type mismatch: ref={rt.value} proposed={pt.value}")

    if rt in _POINT_TYPES:
        d = _dist(reference.data.get("point"), proposed.data.get("point"))
        if d is None:
            return MatchResult(False, f"{rt.value}: missing point coords")
        return MatchResult(d <= tau, f"{rt.value}: point dist={d:.1f} (tau={tau})")

    if rt is ActionType.SWIPE:
        rd = _swipe_direction(reference.data.get("point1"), reference.data.get("point2"))
        pd = _swipe_direction(proposed.data.get("point1"), proposed.data.get("point2"))
        if rd is None or pd is None:
            return MatchResult(False, "swipe: degenerate/missing vector")
        return MatchResult(rd == pd, f"swipe: ref_dir={rd} proposed_dir={pd}")

    if rt is ActionType.DRAG:
        d1 = _dist(reference.data.get("point1"), proposed.data.get("point1"))
        d2 = _dist(reference.data.get("point2"), proposed.data.get("point2"))
        if d1 is None or d2 is None:
            return MatchResult(False, "drag: missing endpoints")
        return MatchResult(d1 <= tau and d2 <= tau, f"drag: d1={d1:.1f} d2={d2:.1f} (tau={tau})")

    if rt is ActionType.TYPE:
        rv, pv = _text_value(reference), _text_value(proposed)
        if text_norm:
            ok = _norm_text(rv) == _norm_text(pv)
        else:
            ok = rv == pv
        return MatchResult(ok, f"type: ref={rv!r} proposed={pv!r}")

    if rt is ActionType.AWAKE:
        rv, pv = _text_value(reference), _text_value(proposed)
        ok = _norm_text(rv) == _norm_text(pv)
        return MatchResult(ok, f"open_app: ref={rv!r} proposed={pv!r}")

    if rt in _TYPE_ONLY or rt in _TERMINAL:
        return MatchResult(True, f"{rt.value}: type-only match")

    # Any other type: conservative — type already matched, accept.
    return MatchResult(True, f"{rt.value}: type match (no coord/text constraint)")
