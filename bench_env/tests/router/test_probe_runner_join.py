"""Tests for probe_runner's instruction-slug trajectory join.

Runs on the cluster venv (probe_runner imports guiclaw / PIL / openai at module
load). Verifies the traj-dir slug is derived from the instruction exactly as
guiclaw's recorder names it, and that build_manifest joins results.jsonl to
traj.json through that slug.
"""

from __future__ import annotations

import json

from bench_env.router.probe_runner import (
    _safe_name,
    _instruction_candidates,
    _build_slug_index,
    _match_slug,
    build_manifest,
)


def test_safe_name_matches_recorder_slug():
    # CJK is alnum (kept); punctuation -> underscore; capped at 60
    instr = "先关注UP主（流光视界），再从推荐列表里关注一位不同的UP主。"
    assert _safe_name(instr) == "先关注UP主_流光视界__再从推荐列表里关注一位不同的UP主_"
    assert _safe_name("a b,c") == "a_b_c"
    assert len(_safe_name("字" * 100)) == 60


def test_instruction_candidates_prioritizes_task_name_over_objective():
    # objective is a category token (operate/query) and must be ignored
    assert _instruction_candidates({"task_name": "关注UP主", "objective": "operate"}) == ["关注UP主"]
    assert _instruction_candidates({"objective": "operate"}) == []      # category alone -> no candidate
    assert _instruction_candidates({"instruction": "hi"}) == ["hi"]
    assert _instruction_candidates({"task": {"task_name": "deep"}}) == ["deep"]
    assert _instruction_candidates({"is_success": True}) == []


def _make_traj(tmp_path, arm, slug):
    d = tmp_path / arm / slug
    (d / "attempt_01" / "screenshots").mkdir(parents=True)
    (d / "traj.json").write_text("{}", encoding="utf-8")
    return d / "traj.json"


def test_build_slug_index_and_match(tmp_path):
    instr = "打开设置并开启飞行模式"
    slug = _safe_name(instr)
    tj = _make_traj(tmp_path, "s2_slow", slug)
    idx = _build_slug_index(str(tmp_path), "s2_slow")
    assert slug in idx
    assert _match_slug(idx, [instr]) == str(tj)
    assert _match_slug(idx, ["无关任务"]) is None


def test_match_slug_prefix_tolerates_truncation(tmp_path):
    long_instr = "步骤" * 40                 # 80 CJK chars
    slug = _safe_name(long_instr)            # truncated to 60
    tj = _make_traj(tmp_path, "s1_fast", slug)
    idx = _build_slug_index(str(tmp_path), "s1_fast")
    assert _match_slug(idx, [long_instr]) == str(tj)


def test_build_manifest_joins_results_to_traj(tmp_path):
    instr = "给张三转账100元"
    slug = _safe_name(instr)
    # traj tree
    traj_root = tmp_path / "traj"
    _make_traj(traj_root, "s2_slow", slug)
    # results tree
    results_root = tmp_path / "runs"
    run_dir = results_root / "s2_slow" / "20260719_000000"
    run_dir.mkdir(parents=True)
    row = {"task_id": "alipay.Transfer", "instruction": instr,
           "is_success": True, "execution": {"steps": 7}}
    (run_dir / "results.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = build_manifest(str(results_root), str(traj_root), ["s2_slow"])
    assert "alipay.Transfer" in manifest
    outcome = manifest["alipay.Transfer"][0]
    assert outcome.arm == "s2_slow"
    assert outcome.success is True
    assert outcome.n_steps == 7
    assert outcome.traj_path is not None and outcome.traj_path.endswith("traj.json")


def test_build_manifest_unmatched_leaves_none_traj(tmp_path):
    traj_root = tmp_path / "traj"
    (traj_root / "s2_slow").mkdir(parents=True)
    results_root = tmp_path / "runs"
    run_dir = results_root / "s2_slow" / "r"
    run_dir.mkdir(parents=True)
    row = {"task_id": "x.Y", "instruction": "no matching traj", "is_success": False,
           "execution": {"steps": 3}}
    (run_dir / "results.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = build_manifest(str(results_root), str(traj_root), ["s2_slow"])
    assert manifest["x.Y"][0].traj_path is None
