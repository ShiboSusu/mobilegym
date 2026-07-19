"""Cluster-side runner that wires the Method A probe to real model endpoints.

This is the only router module with heavy dependencies (guiclaw, openai, PIL,
:class:`SingleModelProvider`); it is meant to run on the cluster venv, not
locally. It fills the four injected seams of
:func:`bench_env.router.probe.probe_trajectory`:

* ``propose``       — call an arm endpoint with the compact prompt, parse the
  model's action, normalize it exactly like a real episode.
* ``summarize``     — call s1_fast@temp0 to update the rolling summary.
* ``load_screenshot`` — read a PNG into a base64 data URL.
* ``to_mobilegym``  — ``guiclaw.parse_action`` + ``guiclaw_to_mobilegym`` at the
  screenshot's real pixel dims, so reference and proposal land in the *same*
  normalized space and are comparable.

Comparability rule: both the reference action (stored guiclaw-native in
traj.json) and every arm's proposal go through the identical parse+normalize
path at the same screen dimensions. Matching then only reflects genuine action
differences, not coordinate-space skew.

Usage (per arm endpoints resolved from the same env vars as the bench adapter):

    python -m bench_env.router.probe_runner \
        --results-root runs_arms_v2 --traj-root traj_arms_v2 \
        --split test --out router_labels_test.jsonl [--limit N]

The (task_id -> per-arm traj.json) join is built by :func:`build_manifest`; its
directory-naming assumption is the one thing to confirm against the cluster
layout before a full run (see the function docstring).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import io
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from bench_env.agent.guiclaw_action_map import guiclaw_to_mobilegym
from bench_env.agent.guiclaw_providers import SingleModelProvider
from bench_env.router import ARM_COST_ORDER
from bench_env.router.compact_prompt import RollingSummary
from bench_env.router.probe import Proposal, probe_trajectory, summarize_labels
from bench_env.router.traj_io import ArmOutcome, load_trajectory, select_reference

# arm name -> (actor, think)
ARM_CONFIG = {
    "s1_fast": ("s1", False),
    "s1_slow": ("s1", True),
    "s2_fast": ("s2", False),
    "s2_slow": ("s2", True),
}


# --------------------------------------------------------------------------
# providers
# --------------------------------------------------------------------------

def build_providers(arms: list[str]) -> dict[str, SingleModelProvider]:
    """One :class:`SingleModelProvider` per arm, from the OPENGUI_* env vars
    (same resolution as :meth:`GuiclawAgent._build_provider`)."""
    providers: dict[str, SingleModelProvider] = {}
    for arm in arms:
        actor, think = ARM_CONFIG[arm]
        prefix = "OPENGUI_S2" if actor == "s2" else "OPENGUI_S1"
        providers[arm] = SingleModelProvider(
            base_url=os.environ[f"{prefix}_BASE_URL"],
            model=os.environ[f"{prefix}_MODEL"],
            api_key=os.environ.get("OPENGUI_API_KEY"),
            actor=actor,
            think=think,
            temperature=0.0,
        )
    return providers


# --------------------------------------------------------------------------
# seams
# --------------------------------------------------------------------------

def load_screenshot_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def screenshot_dims(path: str) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def make_to_mobilegym():
    """Return a ``to_mobilegym(action_dict, w, h)`` for the REFERENCE action
    (already guiclaw-native vocab) using guiclaw's own parser, so reference +
    proposals normalize identically to a real episode."""
    from guiclaw.action import parse_action

    def to_mg(action_dict: dict[str, Any], w: int | None, h: int | None):
        gc = parse_action(action_dict)
        return guiclaw_to_mobilegym(gc, screen_width=w, screen_height=h)

    return to_mg


# --- guiclaw general_e2e prompt + response parsing (match the real episode) ---

def e2e_scale_factor(model_name: str, sw: int, sh: int):
    """The coordinate scale guiclaw's general_e2e uses for this model (qwen ->
    1000 normalized; claude -> image size). Must match what generated the
    reference so proposals live in the same coordinate space."""
    try:
        from guiclaw.agents.profiles import general_e2e_scale_factor
        return general_e2e_scale_factor(model_name, sw, sh)
    except Exception:
        try:
            from guiclaw.agent import general_e2e_scale_factor
            return general_e2e_scale_factor(model_name, sw, sh)
        except Exception:
            return 1000


def build_e2e_system_prompt(scale_factor) -> str:
    """Render guiclaw's general_e2e system prompt (the action framework +
    Thought/Action output contract) so probed arms emit coordinate actions
    exactly as when the reference was generated. Only the *history* is replaced
    by our compact summary; this action-space section is reused verbatim."""
    from guiclaw.agents.implementations.general_e2e_agent import GENERAL_E2E_PROMPT_TEMPLATE
    return GENERAL_E2E_PROMPT_TEMPLATE.render(tools="", scale_factor=scale_factor)


# general_e2e JSONAction vocab -> guiclaw.action vocab (what the reference uses)
_E2E_TO_GC = {
    "click": "tap", "tap": "tap", "double_tap": "double_tap", "long_press": "long_press",
    "drag": "drag", "scroll": "scroll", "input_text": "input_text", "type": "input_text",
    "navigate_back": "back", "navigate_home": "home", "keyboard_enter": "enter",
    "wait": "wait", "open_app": "open_app", "answer": "done", "status": "done",
    "ask_user": "request_intervention", "app_switch": "app_switch",
}


def _e2e_dict_to_gc_dict(e2e: dict[str, Any]) -> dict[str, Any]:
    """Translate a general_e2e action dict (absolute coords from
    parse_response_to_action) into a guiclaw.action-vocab dict."""
    at = str(e2e.get("action_type", "")).lower()
    gc_at = _E2E_TO_GC.get(at, at)
    d: dict[str, Any] = {"action_type": gc_at}
    if gc_at in ("tap", "double_tap", "long_press"):
        d["x"], d["y"] = e2e.get("x"), e2e.get("y")
    elif gc_at == "drag":
        d["x"], d["y"] = e2e.get("start_x", e2e.get("x")), e2e.get("start_y", e2e.get("y"))
        d["x2"], d["y2"] = e2e.get("end_x", e2e.get("x2")), e2e.get("end_y", e2e.get("y2"))
    elif gc_at == "scroll":
        d["text"] = e2e.get("direction") or e2e.get("text")
    elif gc_at == "input_text":
        d["text"] = e2e.get("text", "")
    elif gc_at == "open_app":
        d["text"] = e2e.get("text") or (e2e.get("params") or {}).get("app_name")
    elif gc_at == "done":
        gs = str(e2e.get("goal_status") or e2e.get("status") or "").lower()
        if at == "answer":
            d["text"] = e2e.get("text", "")
        elif gs in ("infeasible", "impossible", "fail", "failed"):
            d["status"] = "infeasible"
        # else complete -> bare done
    elif gc_at == "request_intervention":
        d["text"] = e2e.get("text", "")
    return d


def make_parse_proposal(sw: int, sh: int, scale_factor):
    """Return ``parse(content) -> (Action, gc_dict)`` mapping a model's
    Thought/Action response to a normalized MobileGym action, via guiclaw's own
    general_e2e parser + coordinate scaling, then guiclaw_to_mobilegym."""
    from guiclaw.agents.implementations.general_e2e_agent import (
        parse_action as e2e_parse_action,
        parse_response_to_action,
    )
    from guiclaw.action import parse_action as gc_parse_action

    def parse(content: str):
        _thought, action_str = e2e_parse_action(content)        # split Thought/Action
        e2e = parse_response_to_action(action_str, sw, sh, scale_factor)  # -> absolute coords
        gc_dict = _e2e_dict_to_gc_dict(e2e)
        gc = gc_parse_action(gc_dict)
        return guiclaw_to_mobilegym(gc, screen_width=sw, screen_height=sh), gc_dict

    return parse


def make_propose_batch(providers: dict[str, SingleModelProvider], loop, sw: int, sh: int,
                       timeout: float, scale_factor, verbose: bool = True):
    """Build a ``propose_batch(arms, messages) -> {arm: Proposal}`` seam that
    queries all arms **concurrently** with a per-request timeout, so one slow
    (think) arm can't stall the others and each step costs ~max(arm latency)
    instead of the sum. Responses are parsed via guiclaw's general_e2e parser at
    the real screen dims so proposals share the reference coordinate space."""
    parse = make_parse_proposal(sw, sh, scale_factor)

    async def _one(arm: str, messages: list[dict[str, Any]]) -> Proposal:
        provider = providers[arm]
        try:
            resp = await asyncio.wait_for(provider.chat(messages), timeout)
        except asyncio.TimeoutError:
            return Proposal(arm, None, error=f"timeout>{timeout:.0f}s", latency_s=timeout)
        except Exception as exc:
            return Proposal(arm, None, error=f"chat_error: {exc}")
        usage = resp.usage or {}
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        try:
            action, gc_dict = parse(resp.content or "")
        except Exception as exc:
            return Proposal(arm, None, raw_action={"content": (resp.content or "")[:200]},
                            prompt_tokens=pt, completion_tokens=ct,
                            latency_s=resp.latency_s, error=f"parse_error: {exc}")
        return Proposal(arm, action, raw_action=gc_dict, prompt_tokens=pt,
                        completion_tokens=ct, latency_s=resp.latency_s)

    def propose_batch(arms: list[str], messages: list[dict[str, Any]]) -> dict[str, Proposal]:
        async def gather_all():
            return await asyncio.gather(*[_one(a, messages) for a in arms])
        results: list[Proposal] = loop.run_until_complete(gather_all())
        if verbose:
            parts = []
            for p in results:
                tag = (p.action.action_type.value if p.action is not None else (p.error or "err"))
                parts.append(f"{p.arm}:{tag}/{p.latency_s:.0f}s")
            print("    " + " | ".join(parts), flush=True)
        return {p.arm: p for p in results}

    return propose_batch


def make_summarize(provider: SingleModelProvider, loop, timeout: float):
    """Summary-update seam via s1_fast@temp0 (with a per-request timeout),
    parsing the JSON reply to a dict."""
    import json_repair

    def summarize(messages: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            resp = loop.run_until_complete(asyncio.wait_for(provider.chat(messages), timeout))
        except Exception:
            return {}
        s = resp.content or ""
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json_repair.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        return {}

    return summarize


# --------------------------------------------------------------------------
# manifest: (task_id -> per-arm outcome + traj path)
# --------------------------------------------------------------------------

def _latest(pattern: str) -> str | None:
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def _task_id(row: dict[str, Any]) -> str | None:
    return row.get("task_id") or row.get("id") or row.get("instance_id")


def _safe_name(task: str) -> str:
    """Slug used by guiclaw's TrajectoryRecorder for the run directory — must
    match :func:`bench_env.agent.guiclaw_agent._safe_name` exactly. CJK stays
    (``str.isalnum`` is True for it); every other char becomes ``_``; capped at
    60 chars."""
    return "".join(c if c.isalnum() else "_" for c in (task or ""))[:60] or "task"


def _instruction_candidates(row: dict[str, Any]) -> list[str]:
    """Every plausible instruction string on a results row, most-authoritative
    first. The traj dir slug is derived from the Chinese ``task_name`` (the
    instruction the agent received) — NOT ``objective``, which is a category
    token like ``operate`` / ``query`` and must never be used for the slug."""
    out: list[str] = []
    for k in ("task_name", "instruction", "task_instruction", "task", "goal",
              "prompt", "description", "task_desc"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            out.append(v)
        elif isinstance(v, dict):
            for kk in ("task_name", "instruction", "text", "prompt", "desc"):
                vv = v.get(kk)
                if isinstance(vv, str) and vv.strip():
                    out.append(vv)
    return out


def _build_slug_index(traj_root: str, arm: str) -> dict[str, str]:
    """Map each trajectory dir's slug (its basename) to its traj.json path.

    Layout (confirmed 2026-07-19): ``{traj_root}/{arm}/{instruction-slug}/
    traj.json`` — traj.json at the run-dir root; screenshots under
    ``{run-dir}/attempt_01/screenshots/`` (resolved relative to traj.json)."""
    idx: dict[str, str] = {}
    for d in glob.glob(f"{traj_root}/{arm}/*/"):
        tj = os.path.join(d, "traj.json")
        if os.path.exists(tj):
            idx[os.path.basename(os.path.normpath(d))] = tj
    return idx


def _match_slug(idx: dict[str, str], instructions: list[str]) -> str | None:
    """Find the traj.json whose slug matches any candidate instruction."""
    for ins in instructions:
        slug = _safe_name(ins)
        if slug in idx:
            return idx[slug]
    # tolerate truncation / trailing-char drift with a prefix match
    names = list(idx)
    for ins in instructions:
        slug = _safe_name(ins)
        for n in names:
            if n == slug or n.startswith(slug) or slug.startswith(n):
                return idx[n]
    return None


def build_manifest(
    results_root: str, traj_root: str, arms: list[str], *, debug: bool = False
) -> dict[str, list[ArmOutcome]]:
    """Join each arm's results.jsonl with its trajectory dir via the instruction
    slug (traj dirs are named ``_safe_name(instruction)``, not by ``task_id``)."""
    manifest: dict[str, list[ArmOutcome]] = {}
    for arm in arms:
        rj = _latest(f"{results_root}/{arm}/*/results.jsonl")
        if not rj:
            continue
        slug_index = _build_slug_index(traj_root, arm)
        unmatched = 0
        for line in open(rj, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = _task_id(row)
            if not tid:
                continue
            steps = (row.get("execution") or {}).get("steps") or 0
            instrs = _instruction_candidates(row)
            traj = _match_slug(slug_index, instrs) if instrs else None
            if traj is None:
                unmatched += 1
                if debug and unmatched <= 3:
                    print(f"[join-miss {arm}] task={tid} "
                          f"row_keys={sorted(row)} "
                          f"instr_candidates={instrs[:1]} "
                          f"computed_slug={_safe_name(instrs[0]) if instrs else None!r} "
                          f"sample_dirs={list(slug_index)[:3]}")
            manifest.setdefault(tid, []).append(
                ArmOutcome(arm=arm, success=bool(row.get("is_success")),
                           n_steps=int(steps), traj_path=traj)
            )
        if unmatched:
            print(f"[build_manifest] arm={arm}: {unmatched} rows had no traj.json "
                  f"({len(slug_index)} traj dirs indexed)")
    return manifest


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    arms = list(ARM_COST_ORDER)
    providers = build_providers(arms)
    loop = asyncio.new_event_loop()
    summarizer_provider = providers["s1_fast"]  # cheapest arm generates the summary

    manifest = build_manifest(args.results_root, args.traj_root, arms, debug=args.debug)
    task_ids = sorted(manifest)
    if args.limit:
        task_ids = task_ids[: args.limit]
    if args.num_shards > 1:
        task_ids = task_ids[args.shard :: args.num_shards]
        print(f"[shard {args.shard}/{args.num_shards}] {len(task_ids)} task_ids", flush=True)

    n_ref = n_none = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for tid in task_ids:
            ref_arm = select_reference(manifest[tid])
            if ref_arm is None:
                n_none += 1
                continue
            n_ref += 1
            ref = load_trajectory(ref_arm.traj_path, source_arm=ref_arm.arm)
            if not ref.steps:
                continue
            sw, sh = screenshot_dims(ref.steps[0].screenshot_path)
            sf = e2e_scale_factor(providers["s2_fast"]._model, sw, sh)
            system_prompt = build_e2e_system_prompt(sf)
            propose_batch = make_propose_batch(providers, loop, sw, sh, args.req_timeout, sf)
            summarize = make_summarize(summarizer_provider, loop, args.req_timeout)
            print(f"[{n_ref}] {tid} ref={ref_arm.arm} steps={len(ref)} dims={sw}x{sh} sf={sf} — probing...", flush=True)
            labels = probe_trajectory(
                ref, arms,
                propose_batch=propose_batch, summarize=summarize,
                load_screenshot=load_screenshot_data_url,
                to_mobilegym=make_to_mobilegym(),
                policy=system_prompt, tau=args.tau,
                screen_wh=(sw, sh),
            )
            record = {
                "task_id": tid,
                "reference_arm": ref_arm.arm,
                "reference_steps": len(ref),
                "audit": summarize_labels(labels),
                "steps": [
                    {
                        "index": lb.index,
                        "reference_action": lb.reference_action,
                        "reference_app": lb.reference_app,
                        "target_arm": lb.target_arm,
                        "forced_fallback": lb.forced_fallback,
                        "verdicts": [asdict(v) for v in lb.verdicts],
                        "prompt_text": lb.prompt_text if args.log_prompts else None,
                    }
                    for lb in labels
                ],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n_ref}] {tid} ref={ref_arm.arm}({len(ref)} steps) "
                  f"targets={record['audit']['target_distribution']}")

    for p in providers.values():
        try:
            loop.run_until_complete(p.aclose())
        except Exception:
            pass
    loop.close()
    print(f"DONE refs={n_ref} no_reference(NONE)={n_none} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Method A per-step router label probe")
    ap.add_argument("--results-root", required=True, help="e.g. runs_arms_v2")
    ap.add_argument("--traj-root", required=True, help="e.g. traj_arms_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="this shard index (0-based)")
    ap.add_argument("--num-shards", type=int, default=1, help="total shards (process task_ids[shard::num_shards])")
    ap.add_argument("--req-timeout", type=float, default=180.0,
                    help="per-arm request timeout in seconds (default 180)")
    ap.add_argument("--no-log-prompts", dest="log_prompts", action="store_false",
                    help="do NOT store full prompt text per step (default: store it for audit)")
    ap.add_argument("--quiet", dest="debug", action="store_false",
                    help="suppress join diagnostics (default: print them)")
    ap.set_defaults(log_prompts=True, debug=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
