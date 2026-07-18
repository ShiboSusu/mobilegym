"""Tests for the Method A ``can_do`` action matcher (pure, no I/O)."""

from __future__ import annotations

import pytest

from bench_env.env.base import Action, ActionType
from bench_env.router.action_match import can_do, DEFAULT_TAU


def A(t, **data):
    return Action(t, data)


# --- type gate --------------------------------------------------------------

def test_type_mismatch_never_matches():
    assert not can_do(A(ActionType.CLICK, point=[500, 500]), A(ActionType.SWIPE, point1=[1, 1], point2=[2, 2]))


# --- tap-like ---------------------------------------------------------------

def test_tap_within_tolerance():
    assert can_do(A(ActionType.CLICK, point=[500, 500]), A(ActionType.CLICK, point=[520, 480]), tau=40)


def test_tap_outside_tolerance():
    assert not can_do(A(ActionType.CLICK, point=[500, 500]), A(ActionType.CLICK, point=[600, 600]), tau=40)


def test_tap_boundary_inclusive():
    # exactly tau away on one axis -> inclusive match
    assert can_do(A(ActionType.CLICK, point=[500, 500]), A(ActionType.CLICK, point=[540, 500]), tau=40)


def test_long_press_and_double_tap_use_point():
    assert can_do(A(ActionType.LONG_PRESS, point=[10, 10]), A(ActionType.LONG_PRESS, point=[20, 20]), tau=40)
    assert not can_do(A(ActionType.DOUBLE_TAP, point=[10, 10]), A(ActionType.DOUBLE_TAP, point=[400, 400]), tau=40)


def test_tap_missing_point_fails():
    assert not can_do(A(ActionType.CLICK, point=[500, 500]), A(ActionType.CLICK))


# --- swipe: direction only --------------------------------------------------

def test_swipe_same_direction_matches_regardless_of_magnitude():
    ref = A(ActionType.SWIPE, point1=[500, 700], point2=[500, 300])   # finger up
    prop = A(ActionType.SWIPE, point1=[480, 900], point2=[520, 100])  # finger up, different coords
    assert can_do(ref, prop)


def test_swipe_opposite_direction_fails():
    ref = A(ActionType.SWIPE, point1=[500, 700], point2=[500, 300])   # up
    prop = A(ActionType.SWIPE, point1=[500, 300], point2=[500, 700])  # down
    assert not can_do(ref, prop)


def test_swipe_horizontal_vs_vertical_fails():
    ref = A(ActionType.SWIPE, point1=[700, 500], point2=[300, 500])   # left
    prop = A(ActionType.SWIPE, point1=[500, 700], point2=[500, 300])  # up
    assert not can_do(ref, prop)


def test_swipe_degenerate_vector_fails():
    ref = A(ActionType.SWIPE, point1=[500, 500], point2=[500, 500])
    prop = A(ActionType.SWIPE, point1=[500, 700], point2=[500, 300])
    assert not can_do(ref, prop)


# --- drag: both endpoints ---------------------------------------------------

def test_drag_both_endpoints_close_matches():
    ref = A(ActionType.DRAG, point1=[100, 100], point2=[900, 900])
    prop = A(ActionType.DRAG, point1=[110, 90], point2=[880, 920])
    assert can_do(ref, prop, tau=40)


def test_drag_one_endpoint_far_fails():
    ref = A(ActionType.DRAG, point1=[100, 100], point2=[900, 900])
    prop = A(ActionType.DRAG, point1=[110, 90], point2=[500, 500])
    assert not can_do(ref, prop, tau=40)


# --- type / open_app text ---------------------------------------------------

def test_type_same_text_matches():
    assert can_do(A(ActionType.TYPE, value="Hello World"), A(ActionType.TYPE, value="hello world"))


def test_type_whitespace_and_nfkc_normalized():
    assert can_do(A(ActionType.TYPE, value="  foo   bar "), A(ActionType.TYPE, value="foo bar"))


def test_type_exact_mode_is_strict():
    assert not can_do(A(ActionType.TYPE, value="Hello"), A(ActionType.TYPE, value="hello"), text_norm=False)


def test_type_different_text_fails():
    assert not can_do(A(ActionType.TYPE, value="12345"), A(ActionType.TYPE, value="54321"))


def test_open_app_same_target_matches_cjk():
    assert can_do(A(ActionType.AWAKE, value="支付宝"), A(ActionType.AWAKE, value="支付宝"))


def test_open_app_different_target_fails():
    assert not can_do(A(ActionType.AWAKE, value="支付宝"), A(ActionType.AWAKE, value="微信"))


# --- keypress / terminal ----------------------------------------------------

@pytest.mark.parametrize("t", [ActionType.BACK, ActionType.HOME, ActionType.ENTER, ActionType.RECENT, ActionType.WAIT])
def test_type_only_matches_on_type(t):
    assert can_do(A(t), A(t))


def test_terminal_complete_matches():
    assert can_do(A(ActionType.COMPLETE, return_="42"), A(ActionType.COMPLETE))


def test_default_tau_exposed():
    assert DEFAULT_TAU > 0
