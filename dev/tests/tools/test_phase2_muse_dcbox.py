"""Unit, FakeFactory, golden-status, and adversarial negative tests for dev/benchmarks/phase2_muse_dcbox.py."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Sequence
from unittest import mock

from dev.benchmarks import phase2_muse_dcbox as p2
from dev.tests import native_peer
from server import protocol as wire
from server import runtime as native_runtime

STOCK_BID = p2.STOCK_9B9C018A_BUILD_ID
CAND_BID = p2.CANDIDATE_PHASE2B_BUILD_ID
DEFAULT_INDEXER_SHA = "b" * 64
REPO_ROOT = Path(__file__).resolve().parents[3]
STATUS_GOLDEN_PATH = REPO_ROOT / "dev" / "tests" / "engine" / "status_golden.json"
NATIVE_ARGS_CPP_PATH = REPO_ROOT / "runtime" / "engine" / "NativeArguments.cpp"
SERVING_RUN_PY_PATH = REPO_ROOT / "dev" / "benchmarks" / "serving" / "run.py"


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


def _write_minimal_gguf_with_byte_vocab(path: Path) -> None:
    """Write a valid GGUF v3 file with a 256-entry byte vocabulary in `tokenizer.ggml.tokens`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = b"tokenizer.ggml.tokens"
    tokens = [
        (chr(b).encode("utf-8") if 32 <= b < 127 else f"<0x{b:02X}>".encode("ascii"))
        for b in range(256)
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 9)  # GGUF_TYPE_ARRAY
    buf += struct.pack("<IQ", 8, len(tokens))  # element_type=STRING(8), count=256
    for tok in tokens:
        buf += struct.pack("<Q", len(tok)) + tok
    path.write_bytes(bytes(buf))


def _real_status_fixture(
    *,
    build_id: str,
    dcbox_active: bool,
    kv_allocated_bytes: int = 512 * (1 << 20),
    block_cache_bytes: int = 320 * (1 << 20),
    staging_bytes: int = 64 * (1 << 20),
    index_runway_bytes: int = 16 * (1 << 20),
    kv_format: str = "int8",
    dcbox_mode: str = "union",
    dcbox_far_boxes: int = 128,
    slot_bytes: int | None = None,
    decode_done_n: int = 1,
    prefill_hs_pages: int = 0,
    prefill_hs_bytes: int = 0,
    prefill_hs_cmds: int = 0,
    active_lanes: int = 1,
    b4_batches: int = 2,
    read_failures: int = 0,
    thermal_state: str = "nominal",
) -> dict[str, Any]:
    """Build a realistic Status.cpp JSON payload derived directly from status_golden.json."""
    base = json.loads(STATUS_GOLDEN_PATH.read_text(encoding="utf-8"))
    base["ready"] = True
    base["thermal_state"] = thermal_state
    base["verify_rows"] = "all"
    base["identity"]["cache"]["build_id"] = build_id
    base["identity"]["kv"]["format"] = kv_format
    base["kv"]["allocated_bytes"] = kv_allocated_bytes
    base["kv"]["active_bytes"] = kv_allocated_bytes // 2
    base["state"]["active_lanes"] = active_lanes
    base["memory_plan"]["budget"]["kv_page_bytes"] = 1_064_960
    base["memory_actual"]["peak_bytes"] = 22 * (1 << 30)
    base["memory_governor"]["accounts"] = [
        {
            "name": "kv",
            "floor_bytes": 131_072,
            "current_bytes": kv_allocated_bytes,
            "cap_bytes": max(kv_allocated_bytes * 2, 1 << 30),
            "unit_bytes": 131_072,
            "grows": 5,
            "shrinks": 0,
        },
        {
            "name": "experts",
            "floor_bytes": 536_870_912,
            "current_bytes": 805_306_368,
            "cap_bytes": 1_073_741_824,
            "unit_bytes": 268_435_456,
            "grows": 1,
            "shrinks": 0,
        },
    ]
    base["scheduler"]["decode_batches_by_width"]["b4"] = b4_batches
    base["metrics"]["decode_gap_ms"]["p99"] = 12.5
    base["metrics"]["decode_cycle_ms"] = 8.0

    resolved_slot = (
        slot_bytes
        if slot_bytes is not None
        else p2.MUSE_SLOT_BYTES_V2.get((kv_format, 16), 240 * 1024)
    )
    if dcbox_active:
        base["memory_plan"]["budget"]["kv_spill"] = {
            "dense_pages": p2.DCBOX_DENSE_PAGES,
            "window_pages": 4,
            "group_pages": 128,
            "slot_bytes": resolved_slot,
            "lane_slots": 8192,
            "hot_floor_bytes": block_cache_bytes,
            "hot_target_bytes": block_cache_bytes,
            "hot_limit_bytes": block_cache_bytes,
            "staging_buffers": 2,
            "staging_bytes": staging_bytes,
            "index_runway_bytes": index_runway_bytes,
            "floor_tokens": 4096,
            "floor_bytes": 64 * (1 << 20),
        }
        base["kv_spill"]["dense_pages"] = p2.DCBOX_DENSE_PAGES
        base["kv_spill"]["dcbox_mode"] = dcbox_mode
        base["kv_spill"]["dcbox_far_boxes"] = dcbox_far_boxes
        base["kv_spill"]["dcbox_mandatory_overflows"] = 0
        base["kv_spill"]["index_runway_bytes"] = index_runway_bytes
        base["kv_spill"]["requests"]["spill"] = decode_done_n
        base["kv_spill"]["requests"]["converted"] = 0
        base["kv_spill"]["pages"]["spilled"] = 256 * max(1, decode_done_n)
        base["kv_spill"]["pages"]["index"] = 256 * max(1, decode_done_n)
        base["kv_spill"]["write_through"]["pages"] = 256 * decode_done_n
        base["kv_spill"]["block_cache"]["bytes"] = block_cache_bytes
        base["kv_spill"]["block_cache"]["read"] = 32 * decode_done_n
        base["kv_spill"]["block_cache"]["read_bytes"] = 32 * 2112 * decode_done_n
        base["kv_spill"]["block_cache"]["hits"] = 64 * decode_done_n
        base["kv_spill"]["block_cache"]["read_failures"] = read_failures
        base["kv_spill"]["history_stream"]["staging_bytes"] = staging_bytes
        base["kv_spill"]["history_stream"]["pages"] = prefill_hs_pages
        base["kv_spill"]["history_stream"]["bytes"] = prefill_hs_bytes
        base["kv_spill"]["history_stream"]["commands"] = prefill_hs_cmds
    else:
        base["memory_plan"]["budget"]["kv_spill"] = None
        base.pop("kv_spill", None)
    return base


def _resident_sample(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    verify_ms: float = 12.0,
    tokens_sha: str = "",
    build_id: str = STOCK_BID,
    kv_format: str = "int8",
    drafted: int = 200,
    accepted: int = 150,
    metal_gib: float = 24.0,
    global_kv_bytes: int = 8 * (1 << 30),
) -> p2.RunSample:
    dec_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p2.compute_pure_decode_tps(completion_tokens, first_emit_tokens, dec_us)
    return p2.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        verify_burst_emit_gap_p99_ms=verify_ms,
        verify_emit_burst_count=50,
        server_decode_gap_p99_ms=verify_ms,
        prefill_micros=500_000,
        decode_micros=dec_us,
        wall_micros=500_000 + dec_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        drafted_tokens=drafted,
        accepted_draft_tokens=accepted,
        draft_cycles=50,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=1_000,
        engine_done_ns=2_000,
        engine_lane=0,
        finish_reason="length",
        bounded=False,
        metal_gib=metal_gib,
        global_kv_physical_bytes=global_kv_bytes,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed=kv_format,
    )


def _dcbox_sample(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    verify_ms: float = 13.0,
    tokens_sha: str = "",
    build_id: str = CAND_BID,
    kv_format: str = "int8",
    mode: str = "union",
    far_boxes: int = 128,
    dcbox_tokens: int = 16,
    drafted: int = 200,
    accepted: int = 149,
    metal_gib: float = 21.0,
    global_kv_bytes: int = 912 * (1 << 20),
    engine_start_ns: int = 1_000,
    engine_done_ns: int = 2_000,
    engine_lane: int = 0,
    b4_batches_delta: int = 2,
) -> p2.RunSample:
    dec_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p2.compute_pure_decode_tps(completion_tokens, first_emit_tokens, dec_us)
    return p2.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        verify_burst_emit_gap_p99_ms=verify_ms,
        verify_emit_burst_count=50,
        server_decode_gap_p99_ms=verify_ms,
        prefill_micros=500_000,
        decode_micros=dec_us,
        wall_micros=500_000 + dec_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        drafted_tokens=drafted,
        accepted_draft_tokens=accepted,
        draft_cycles=50,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=engine_start_ns,
        engine_done_ns=engine_done_ns,
        engine_lane=engine_lane,
        b4_batches_delta=b4_batches_delta,
        finish_reason="length",
        bounded=False,
        spill_read_delta=48,
        spill_read_bytes_delta=101_376,
        spill_hits_delta=128,
        spill_read_failures_delta=0,
        spilled_pages=512,
        index_pages=512,
        write_through_pages_delta=512,
        spill_requests_delta=1,
        converted_requests_delta=0,
        dense_pages_observed=p2.DCBOX_DENSE_PAGES,
        dcbox_mode_observed=mode,
        dcbox_far_boxes_observed=far_boxes,
        dcbox_mandatory_overflows_delta=0,
        metal_gib=metal_gib,
        global_kv_physical_bytes=global_kv_bytes,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed=kv_format,
        slot_bytes_observed=p2.MUSE_SLOT_BYTES_V2[(kv_format, dcbox_tokens)],
    )


def _quiet_env_window(
    *,
    logical_cpus: int = 14,
    raw_ps: float = 4.0,
    n_samples: int = 3,
    thermal_ok: bool = True,
) -> dict[str, Any]:
    samples = [
        p2.EnvironmentSample(
            thermal_ok=thermal_ok,
            thermal_reason="nominal" if thermal_ok else "thermal state serious",
            foreign_cpu_percent=raw_ps,
            cpu_ok=True,
            logical_cpus=logical_cpus,
            machine_cpu_percent=raw_ps / float(logical_cpus),
        )
        for _ in range(n_samples)
    ]
    return p2.summarize_environment_window(
        samples,
        decode_start_index=1,
        sample_timestamps=[float(i) for i in range(n_samples)],
        logical_cpus=logical_cpus,
        require_decode_samples=True,
        min_raw_samples=2,
        min_decode_samples=2,
    )


def _quiet_slot_windows(
    order: str,
    *,
    logical_cpus: int = 14,
    raw_ps: float = 4.0,
    n_samples: int = 3,
    thermal_ok: bool = True,
) -> tuple[dict[str, Any], ...]:
    windows: list[dict[str, Any]] = []
    for slot_idx, arm_letter in enumerate(order):
        summary = _quiet_env_window(
            logical_cpus=logical_cpus,
            raw_ps=raw_ps,
            n_samples=n_samples,
            thermal_ok=thermal_ok,
        )
        summary["slot"] = slot_idx
        summary["arm_letter"] = arm_letter
        windows.append(summary)
    return tuple(windows)


def _make_tetrads_for_cell(
    workloads: list[dict[str, Any]],
    base_tps: float,
    cand_tps: float,
    *,
    cand_arm_id: str = "dcbox_b16_union_int8",
    base_verify_ms: float = 12.0,
    cand_verify_ms: float = 13.0,
    base_accepted: int = 150,
    cand_accepted: int = 149,
    jitter: float = 0.004,
) -> list[p2.TetradResult]:
    cand_cfg = p2.ARM_CONFIGS[cand_arm_id]
    out: list[p2.TetradResult] = []
    for i, w in enumerate(workloads):
        j = 1.0 + ((i % 5) - 2) * jitter
        pt = int(w["prompt_tokens"])
        ot = int(w["max_output_tokens"])
        tsha = str(w["tokens_sha256"])
        b0 = _resident_sample(
            base_tps * j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=base_verify_ms * j,
            tokens_sha=tsha,
            kv_format=cand_cfg.kv_format,
            accepted=base_accepted,
        )
        b1 = _resident_sample(
            base_tps / j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=base_verify_ms / j,
            tokens_sha=tsha,
            kv_format=cand_cfg.kv_format,
            accepted=base_accepted,
        )
        c0 = _dcbox_sample(
            cand_tps * j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=cand_verify_ms * j,
            tokens_sha=tsha,
            kv_format=cand_cfg.kv_format,
            mode=cand_cfg.dcbox_mode or "union",
            far_boxes=cand_cfg.dcbox_far_boxes or 128,
            dcbox_tokens=cand_cfg.dcbox_tokens or 16,
            accepted=cand_accepted,
        )
        c1 = _dcbox_sample(
            cand_tps / j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=cand_verify_ms / j,
            tokens_sha=tsha,
            kv_format=cand_cfg.kv_format,
            mode=cand_cfg.dcbox_mode or "union",
            far_boxes=cand_cfg.dcbox_far_boxes or 128,
            dcbox_tokens=cand_cfg.dcbox_tokens or 16,
            accepted=cand_accepted,
        )
        sw = _quiet_slot_windows(w["order"])
        out.append(
            p2.TetradResult(
                workload_id=w["workload_id"],
                order=w["order"],
                base_runs=(b0, b1),
                cand_runs=(c0, c1),
                repeats=0,
                thermally_inconclusive=False,
                attempts=(
                    p2.TetradAttempt(
                        attempt_index=0,
                        quiet=True,
                        probe_errors=(),
                        base_runs=(b0, b1),
                        cand_runs=(c0, c1),
                        slot_windows=sw,
                    ),
                ),
            )
        )
    return out


def _make_oracle_docs_for_cell(
    workloads: list[dict[str, Any]],
    *,
    mean_kl: float = 0.005,
    doc_p99_kl: float = 0.04,
    mean_dnll: float = 0.001,
    top1: float = 0.99,
    acc_drop_pp: float = 0.5,
    kv_format: str = "int8",
    positions: list[int] | None = None,
) -> list[dict[str, Any]]:
    pos_list = (
        positions
        if positions is not None
        else [
            p2.COLD_SPILL_FIRST_SCORED_POS + k * 8_000
            for k in range(p2.ORACLE_DEFAULT_POSITIONS_PER_DOC)
        ]
    )
    docs: list[dict[str, Any]] = []
    for i, w in enumerate(workloads):
        eps = ((i % 5) - 2) * 0.0002
        docs.append(
            {
                "document_id": w["document_id"],
                "tokens_sha256": w["tokens_sha256"],
                "scored_positions": list(pos_list),
                "tokens": len(pos_list),
                "mean_kl": max(0.0, mean_kl + eps),
                "doc_p99_kl": max(0.0, doc_p99_kl + eps * 2.0),
                "mean_dnll": mean_dnll + eps * 0.5,
                "top1_agreement": min(1.0, top1 + eps * 0.2),
                "base_acceptance_rate": 0.75,
                "cand_acceptance_rate": 0.75 - (acc_drop_pp / 100.0),
                "history_stream_pages_delta": 64,
                "history_stream_bytes_delta": 2_097_152,
                "spill_read_delta": 0,
                "spill_read_bytes_delta": 0,
                "spill_read_failures_delta": 0,
                "dense_pages_observed": p2.DCBOX_DENSE_PAGES,
                "candidate_build_id_observed": CAND_BID,
                "kv_format_observed": kv_format,
            }
        )
    return docs


def _make_full_saturation_records(
    *,
    context_id: str | None = None,
    contexts: Sequence[str] | None = None,
    seed: int = 20260420,
    is_shuffled: bool = False,
    is_winner: bool = True,
) -> list[dict[str, Any]]:
    resolved_ctxs = (
        tuple(contexts)
        if contexts is not None
        else ((context_id,) if context_id is not None else ("128k", "256k"))
    )
    plan = p2.build_multi_context_saturation_plan(contexts=resolved_ctxs, seed=seed)
    out: list[dict[str, Any]] = []
    for item in plan:
        n = int(item["n_facts"])
        kind = str(item["control_kind"])
        if kind == "cold_saturation":
            tp = (n // 5) if is_shuffled else (n if is_winner else max(1, (n * 4) // 5))
            fn = n - tp
        elif kind in ("hot_positive_control", "dense_resident_control"):
            tp = n
            fn = 0
        else:
            tp = 0
            fn = 0
        out.append(
            {
                "case_id": item["case_id"],
                "context_id": item["context_id"],
                "control_kind": kind,
                "placement": item["placement"],
                "n_facts": n,
                "tp": tp,
                "fp": 0,
                "fn": fn,
                "ok": True,
            }
        )
    return out


def _make_holdout_asset_pins_schema() -> dict[str, Any]:
    """Build a valid 4-block confirmatory holdout_assets pin schema for manifest fixtures."""
    return {
        "coding_tasks": {
            "path": "coding_tasks.json",
            "sha256": hashlib.sha256(b"pinned-coding-tasks-v1").hexdigest(),
            "task_count": p2.CODING_TASKS_COUNT,
        },
        "capacity_1m": {
            "path": "capacity_1m.json",
            "sha256": hashlib.sha256(b"pinned-capacity-1m-v1").hexdigest(),
            "prompt_tokens": 1_046_528,
        },
        "capacity_4x256k": {
            "path": "capacity_4x256k.json",
            "sha256": hashlib.sha256(b"pinned-capacity-4x256k-v1").hexdigest(),
            "lanes": p2.CAPACITY_4X256K_LANES,
        },
        "serving_tree": {
            "root": ".",
            "files_sha256": {
                "dev/benchmarks/serving/run.py": hashlib.sha256(
                    b"serving-run-py-v1"
                ).hexdigest(),
                "dev/benchmarks/serving/check.py": hashlib.sha256(
                    b"serving-check-py-v1"
                ).hexdigest(),
                "dev/benchmarks/serving/clients.py": hashlib.sha256(
                    b"serving-clients-py-v1"
                ).hexdigest(),
            },
        },
    }


def _make_needle_docs(
    prefix: str,
    n_docs: int = 52,
    *,
    manifest_sha256: str = "",
    arm_id: str = "dcbox_b16_union_int8",
    cand_build_id: str = CAND_BID,
    base_build_id: str = STOCK_BID,
    kv_format: str = "int8",
) -> list[dict[str, Any]]:
    return [
        {
            "document_id": f"{prefix}_n_{i:03d}",
            "prompt_sha256": hashlib.sha256(
                f"{prefix}:needle:{i}".encode()
            ).hexdigest(),
            "manifest_sha256": manifest_sha256,
            "arm_id": arm_id,
            "cand_build_id": cand_build_id,
            "base_build_id": base_build_id,
            "kv_format": kv_format,
            "base_engine_succeeded": True,
            "cand_engine_succeeded": True,
            "queries": [
                {
                    "query_id": f"{prefix}_n_{i:03d}_q{q}",
                    "base_correct": True,
                    "cand_correct": True,
                    "base_engine_succeeded": True,
                    "cand_engine_succeeded": True,
                }
                for q in range(4)
            ],
        }
        for i in range(n_docs)
    ]


def _make_coding_receipts(
    n_tasks: int = 24,
    *,
    manifest_sha256: str = "",
    arm_id: str = "dcbox_b16_union_int8",
    cand_build_id: str = CAND_BID,
    base_build_id: str = STOCK_BID,
    kv_format: str = "int8",
) -> list[dict[str, Any]]:
    return [
        {
            "task_id": f"code_task_{i:02d}",
            "prompt_sha256": hashlib.sha256(f"coding:{i}".encode()).hexdigest(),
            "manifest_sha256": manifest_sha256,
            "arm_id": arm_id,
            "engine_succeeded": True,
            "base_engine_succeeded": True,
            "verifier_timeout": False,
            "cand_crash": False,
            "cand_timeout": False,
            "base_crash": False,
            "base_pass": i < 18,
            "cand_pass": i < 18,
            "candidate_build_id_observed": cand_build_id,
            "base_build_id_observed": base_build_id,
            "kv_format_observed": kv_format,
            "base_verifier": {
                "exit_code": 0 if i < 18 else 1,
                "timed_out": False,
                "stdout_sha256": hashlib.sha256(f"b_out:{i}".encode()).hexdigest(),
                "wall_s": 1.25,
            },
            "cand_verifier": {
                "exit_code": 0 if i < 18 else 1,
                "timed_out": False,
                "stdout_sha256": hashlib.sha256(f"c_out:{i}".encode()).hexdigest(),
                "wall_s": 1.30,
            },
        }
        for i in range(n_tasks)
    ]


def _make_holdout_ledger_receipts(
    cells: Sequence[str],
    *,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    arm_id: str = "dcbox_b16_union_int8",
    timing_tetrads_by_cell: dict[str, Sequence[Any]] | None = None,
    oracle_docs_by_cell: dict[str, Sequence[dict[str, Any]]] | None = None,
    needle_docs_by_cell: dict[str, Sequence[dict[str, Any]]] | None = None,
    saturation_records: Sequence[dict[str, Any]] | None = None,
    coding_task_receipts: Sequence[dict[str, Any]] | None = None,
    capacity_receipts: dict[str, dict[str, Any]] | None = None,
    serving_raw_receipts: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cell_idx, ck in enumerate(cells):
        mac, _ = p2.parse_cell_key(ck)
        entries: list[dict[str, Any]] = [
            {
                "kind": "holdout_reservation",
                "reservation_id": p2.holdout_reservation_id(
                    holdout_manifest_sha256=holdout_manifest_sha256,
                    dev_lock_sha256=dev_lock_sha256,
                    machine_id=mac,
                    cell_id=ck,
                ),
                "holdout_manifest_sha256": holdout_manifest_sha256,
                "dev_lock_sha256": dev_lock_sha256,
                "machine_id": mac,
                "cell_id": ck,
                "arm_id": arm_id,
            }
        ]

        def _record_item(stage: str, item_id: str, obj: Any) -> None:
            entries.append(
                {
                    "kind": "item_start",
                    "stage": stage,
                    "item_id": item_id,
                    "attempt_idx": 0,
                }
            )
            entries.append(
                {
                    "kind": "item_done",
                    "stage": stage,
                    "item_id": item_id,
                    "attempt_idx": 0,
                    "receipt_sha256": p2.canonical_receipt_sha256(obj),
                }
            )

        if timing_tetrads_by_cell and ck in timing_tetrads_by_cell:
            for t in timing_tetrads_by_cell[ck]:
                wid = (
                    t.workload_id
                    if isinstance(t, p2.TetradResult)
                    else str(t.get("workload_id", ""))
                )
                _record_item(f"{ck}:timing", wid, t)
        if oracle_docs_by_cell and ck in oracle_docs_by_cell:
            for o in oracle_docs_by_cell[ck]:
                _record_item(f"{ck}:oracle", str(o.get("document_id", "")), o)
        if needle_docs_by_cell and ck in needle_docs_by_cell:
            for n in needle_docs_by_cell[ck]:
                _record_item(f"{ck}:needle", str(n.get("document_id", "")), n)

        if cell_idx == 0:
            if saturation_records is not None:
                for s in saturation_records:
                    _record_item("saturation", str(s.get("case_id", "")), s)
            if coding_task_receipts is not None:
                for c in coding_task_receipts:
                    _record_item("coding", str(c.get("task_id", "")), c)
            if isinstance(capacity_receipts, dict):
                for cap_k, cap_r in capacity_receipts.items():
                    _record_item(f"capacity_{cap_k}", cap_k, cap_r)
            if isinstance(serving_raw_receipts, dict):
                for scen in p2.REQUIRED_SERVING_SCENARIOS:
                    if scen in serving_raw_receipts:
                        _record_item(
                            f"serving:{scen}", scen, serving_raw_receipts[scen]
                        )

        if len(entries) == 1:
            entries.append(
                {
                    "kind": "tetrad_attempt",
                    "workload_id": f"w_{ck}_000",
                    "attempt_index": 0,
                }
            )
        out[ck] = {
            "holdout_manifest_sha256": holdout_manifest_sha256,
            "dev_lock_sha256": dev_lock_sha256,
            "machine_id": mac,
            "cell_id": ck,
            "arm_id": arm_id,
            "ledger_entries": entries,
            "ledger_sha256": p2.canonical_ledger_entries_sha256(entries),
            "attempt_count": len(entries) - 1,
        }
    return out


def _make_serving_raw_receipts(
    *,
    arm_id: str = "dcbox_b16_union_int8",
    build_id: str = CAND_BID,
    wrapped_clients_shape: bool = True,
) -> dict[str, Any]:
    cfg = p2.ARM_CONFIGS[arm_id]
    snap = _real_status_fixture(
        build_id=build_id,
        dcbox_active=(cfg.kind == "dcbox"),
        kv_format=cfg.kv_format,
        dcbox_mode=cfg.dcbox_mode or "union",
        dcbox_far_boxes=cfg.dcbox_far_boxes or 128,
        slot_bytes=p2.MUSE_SLOT_BYTES_V2.get(
            (cfg.kv_format, cfg.dcbox_tokens or 16), 240 * 1024
        ),
        decode_done_n=4,
    )
    snap_entry = (
        {"t": 1.25, "status": copy.deepcopy(snap)}
        if wrapped_clients_shape
        else copy.deepcopy(snap)
    )
    out: dict[str, Any] = {}
    for scen in p2.REQUIRED_SERVING_SCENARIOS:
        if scen == "load":
            parts = [
                {"label": "dcbox_load-n1"},
                {"label": "dcbox_load-n2"},
                {"label": "dcbox_load-n4"},
            ]
            by_part = {p["label"]: [copy.deepcopy(snap_entry)] for p in parts}
            flat = [copy.deepcopy(snap_entry) for _ in parts]
            meta: dict[str, Any] = {
                "scenario": scen,
                "label": f"dcbox_{scen}",
                "parts": parts,
            }
        else:
            label = f"dcbox_{scen}"
            by_part = {label: [copy.deepcopy(snap_entry)]}
            flat = [copy.deepcopy(snap_entry)]
            meta = {"scenario": scen, "label": label}
        out[scen] = {
            "meta": meta,
            "out_text": "step 1 ok\nstep 2 ok\nDONE\n",
            "check_exit_code": 0,
            "check_stdout": f"scenario={scen}\ncheck: PASS\n",
            "status_snapshots_by_part": by_part,
            "status_snapshots": flat,
            "parsed_metrics": {
                "max_client_gap_s": 1.2,
                "p99_client_gap_s": 0.9,
                "restarts": 0,
                "failed_requests": 0,
                "unanswered_requests": 0,
                "metal_failures": 0,
                "max_tick_ms": 120.0,
                "clean_stop": True,
                "owed_bytes_end": 0,
                "account_sum_mismatches": 0,
            },
        }
    return out


def _make_capacity_receipts(
    *, arm_id: str = "dcbox_b16_union_int8"
) -> dict[str, dict[str, Any]]:
    cfg = p2.ARM_CONFIGS[arm_id]
    slot_b = p2.MUSE_SLOT_BYTES_V2[(cfg.kv_format, cfg.dcbox_tokens or 16)]
    cand_1m_status = _real_status_fixture(
        build_id=CAND_BID,
        dcbox_active=True,
        kv_format=cfg.kv_format,
        dcbox_mode=cfg.dcbox_mode or "union",
        dcbox_far_boxes=cfg.dcbox_far_boxes or 128,
        slot_bytes=slot_b,
        kv_allocated_bytes=512 * (1 << 20),
        block_cache_bytes=320 * (1 << 20),
        staging_bytes=64 * (1 << 20),
        index_runway_bytes=16 * (1 << 20),
    )
    cand_4x_in_overlap = _real_status_fixture(
        build_id=CAND_BID,
        dcbox_active=True,
        kv_format=cfg.kv_format,
        dcbox_mode=cfg.dcbox_mode or "union",
        dcbox_far_boxes=cfg.dcbox_far_boxes or 128,
        slot_bytes=slot_b,
        kv_allocated_bytes=1 * (1 << 30),
        block_cache_bytes=1 * (1 << 30),
        staging_bytes=128 * (1 << 20),
        index_runway_bytes=32 * (1 << 20),
        active_lanes=4,
        b4_batches=16,
    )
    res_4x_in_overlap = _real_status_fixture(
        build_id=STOCK_BID,
        dcbox_active=False,
        kv_format=cfg.kv_format,
        kv_allocated_bytes=12 * (1 << 30),
        active_lanes=4,
    )
    return {
        "1m": {
            "arm_id": arm_id,
            "runs": [
                p2.dataclasses.asdict(
                    _dcbox_sample(
                        90.0,
                        prompt_tokens=1_046_528,
                        completion_tokens=2_048,
                        kv_format=cfg.kv_format,
                        mode=cfg.dcbox_mode or "union",
                        far_boxes=cfg.dcbox_far_boxes or 128,
                        dcbox_tokens=cfg.dcbox_tokens or 16,
                        global_kv_bytes=912 * (1 << 20),
                    )
                )
            ],
            "candidate_status_snapshot": cand_1m_status,
            "environment_window": _quiet_env_window(),
        },
        "4x256k": {
            "arm_id": arm_id,
            "runs": [
                p2.dataclasses.asdict(
                    _dcbox_sample(
                        85.0,
                        prompt_tokens=241_664,
                        completion_tokens=20_480,
                        kv_format=cfg.kv_format,
                        mode=cfg.dcbox_mode or "union",
                        far_boxes=cfg.dcbox_far_boxes or 128,
                        dcbox_tokens=cfg.dcbox_tokens or 16,
                        engine_start_ns=1_000 + i * 10,
                        engine_done_ns=5_000 + i * 10,
                        engine_lane=i,
                        b4_batches_delta=8,
                        global_kv_bytes=2_315_255_808,
                    )
                )
                for i in range(4)
            ],
            "in_overlap_status_snapshot": cand_4x_in_overlap,
            "in_overlap_finished_lanes": 0,
            "resident_in_overlap_status_snapshot": res_4x_in_overlap,
            "environment_window": _quiet_env_window(),
        },
    }


def _make_oracle_admission_probe(
    *, admitted_512k: bool, refusal_verified: bool = True
) -> dict[str, Any]:
    return {
        "Mac17,6": {
            "32k": {"admitted": True, "vm_swapusage_bytes": 0},
            "128k": {"admitted": True, "vm_swapusage_bytes": 0},
            "256k": {"admitted": True, "vm_swapusage_bytes": 0},
            "512k": {
                "admitted": admitted_512k,
                "vm_swapusage_bytes": 0,
                "memory_governor_refusal_verified": refusal_verified,
            },
            "1m": {
                "admitted": False,
                "vm_swapusage_bytes": 0,
                "memory_governor_refusal_verified": True,
            },
        }
    }


def _make_fake_artifacts(
    tmp: Path, machine_id: str = "Mac17,16", *, include_gguf_vocab: bool = True
) -> tuple[Path, Path, Path, dict[str, dict[str, Any]]]:
    model_root = tmp / "muse_model"
    (model_root / "target").mkdir(parents=True)
    (model_root / "draft").mkdir(parents=True)
    (model_root / "tokenizer").mkdir(parents=True)
    if include_gguf_vocab:
        _write_minimal_gguf_with_byte_vocab(model_root / "target" / "m.gguf")
    else:
        (model_root / "target" / "m.gguf").write_bytes(b"muse-target-gguf")
    (model_root / "draft" / "d.safetensors").write_bytes(b"dflash2-draft")
    (model_root / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_root / "config.json").write_text(
        '{"model_type":"muse_glimmer_text"}', encoding="utf-8"
    )
    (model_root / "model.json").write_text(
        json.dumps(
            {
                "family": "Muse-Glimmer-1.5-30B",
                "files": {
                    "target/m.gguf": {
                        "bytes": (model_root / "target" / "m.gguf").stat().st_size,
                        "digest": "abc123",
                        "path": "/opt/host/m.gguf",
                        "mtime_ns": 100,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    stock_dir = tmp / "stock_bin"
    cand_dir = tmp / "cand_bin"
    stock_dir.mkdir()
    cand_dir.mkdir()
    stock_bin = stock_dir / "splash"
    cand_bin = cand_dir / "splash"
    stock_bin.write_bytes(b"MH64" + STOCK_BID.encode("ascii") + b"\0")
    (stock_dir / "splash.metallib").write_bytes(b"MTLB-STOCK")
    cand_bin.write_bytes(b"MH64" + CAND_BID.encode("ascii") + b"\0")
    (cand_dir / "splash.metallib").write_bytes(b"MTLB-CAND")
    (cand_dir / "tests").mkdir(exist_ok=True)
    idx_bin = cand_dir / "tests" / "dcbox-indexer"
    idx_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(idx_bin, 0o700)

    stock_dig = p2.compute_arm_artifact_digests(
        stock_bin, model_root, machine_id=machine_id
    )
    cand_dig = p2.compute_arm_artifact_digests(
        cand_bin, model_root, machine_id=machine_id
    )
    arm_artifacts = {
        aid: dict(stock_dig if cfg.is_stock else cand_dig)
        for aid, cfg in p2.ARM_CONFIGS.items()
    }
    return stock_bin, cand_bin, model_root, arm_artifacts


def _make_corpus_docs(
    prefix: str, context_id: str, count: int, prompt_len: int, offset: int
) -> list[p2.RealCorpusDocument]:
    docs: list[p2.RealCorpusDocument] = []
    for i in range(count):
        base_tok = offset + i * 37
        toks = tuple(((base_tok + j * 11) % 20_000) + 10 for j in range(prompt_len))
        docs.append(
            p2.RealCorpusDocument(
                document_id=f"{prefix}_{context_id}_{i:03d}",
                context_id=context_id,
                tokens=toks,
                tokens_sha256="",
                prompt_text_sha256=p2.normalized_text_sha256(
                    f"Unique prompt body {prefix} {context_id} {i} {offset}"
                ),
            )
        )
    return docs


def _make_raw_dev_receipts_passing(
    dev_manifest: dict[str, Any],
    *,
    selected_arm: str = "dcbox_b16_union_int8",
    arms_to_include: Sequence[str] | None = None,
    machine_id: str = "Mac17,16",
) -> dict[str, Any]:
    """Build complete raw-receipt dev_receipts.json with full saturation grid and pinned metallib SHA-256."""
    target_cells = sorted(
        ck for ck in dev_manifest["cells"] if p2.parse_cell_key(ck)[0] == machine_id
    )
    if arms_to_include is not None:
        arms_list = list(arms_to_include)
    else:
        planned_cands = [
            aid
            for aid in (dev_manifest.get("planned_arms") or [])
            if aid in p2.ARM_CONFIGS and p2.ARM_CONFIGS[aid].is_screenable_candidate
        ]
        if selected_arm not in planned_cands:
            planned_cands.append(selected_arm)
        planned_shufs = [
            aid
            for aid in (dev_manifest.get("planned_arms") or [])
            if aid in p2.SHUFFLED_CONTROL_ARMS
        ]
        if not planned_shufs:
            planned_shufs = ["dcbox_shuffled_b16_int8"]
        arms_list = list(dict.fromkeys([*planned_cands, *planned_shufs]))
    cand_pin = (dev_manifest.get("arm_artifacts") or {}).get(selected_arm, {})
    metallib_sha = str(cand_pin.get("metallib_sha256") or ("c" * 64))

    arms_out: dict[str, Any] = {}
    for arm_id in arms_list:
        cfg = p2.ARM_CONFIGS[arm_id]
        is_shuf = cfg.dcbox_mode == "shuffled"
        is_win = arm_id == selected_arm
        cell_map: dict[str, Any] = {}
        for ck in target_cells:
            wls = dev_manifest["cells"][ck]["workloads"]
            tets = _make_tetrads_for_cell(
                wls,
                100.0,
                96.0 if is_win else 92.0,
                cand_arm_id=arm_id,
                cand_accepted=149 if not is_shuf else 120,
            )
            ora = _make_oracle_docs_for_cell(
                wls,
                mean_kl=0.45 if is_shuf else (0.004 if is_win else 0.009),
                doc_p99_kl=0.80 if is_shuf else 0.04,
                mean_dnll=0.15 if is_shuf else 0.001,
                top1=0.72 if is_shuf else 0.992,
                acc_drop_pp=10.0 if is_shuf else 0.4,
                kv_format=cfg.kv_format,
            )
            cell_map[ck] = {
                "timing_tetrads": [p2.dataclasses.asdict(t) for t in tets],
                "oracle_docs": ora,
            }
        sat_grid = dev_manifest.get("saturation_grid") or {}
        sat_ctxs = tuple(sat_grid.get("contexts") or ("128k", "256k"))
        sat_recs = _make_full_saturation_records(
            contexts=sat_ctxs,
            seed=int(dev_manifest["seed"]),
            is_shuffled=is_shuf,
            is_winner=is_win,
        )
        arms_out[arm_id] = {
            "arm_status": "COMPLETE",
            "blocking_fault": False,
            "cells": cell_map,
            "saturation_records": sat_recs,
        }

    idx_sha = str(dev_manifest.get("dcbox_indexer_binary_sha256") or ("b" * 64))
    return {
        "schema_version": 3,
        "dev_manifest_sha256": dev_manifest["manifest_sha256"],
        "machine_id": machine_id,
        "dcbox_score_gqa": {
            "exit_code": 0,
            "b16_ms": 0.412,
            "b32_ms": 0.231,
            "indexer_binary_sha256": idx_sha,
            "metallib_sha256": metallib_sha,
            "stdout_sha256": hashlib.sha256(b"dcbox_indexer_test: PASS").hexdigest(),
        },
        "arms": arms_out,
    }


class _LiveProcessRegistry:
    """Tracks live `_PipeFakeProcess` instances so tests can assert strict single-engine execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.live_pids: set[int] = set()
        self.max_concurrent = 0
        self.launch_count = 0
        self._next_pid = 990_000

    def register(self) -> int:
        with self._lock:
            self._next_pid += 1
            pid = self._next_pid
            self.live_pids.add(pid)
            self.launch_count += 1
            if len(self.live_pids) > self.max_concurrent:
                self.max_concurrent = len(self.live_pids)
            return pid

    def unregister(self, pid: int) -> None:
        with self._lock:
            self.live_pids.discard(pid)

    def as_process_table(self) -> list[tuple[int, str, str]]:
        with self._lock:
            rows: list[tuple[int, str, str]] = [
                (1, "/sbin/launchd", "/sbin/launchd"),
            ]
            rows.extend(
                (
                    pid,
                    "/opt/bin/splash",
                    "/opt/bin/splash serve-native /opt/muse 131072 auto",
                )
                for pid in sorted(self.live_pids)
            )
            return rows


class _PipeFakeProcess:
    """In-process POSIX pipe peer modeling real Splash v21 protocol, history_stream vs block_cache, and input reading."""

    def __init__(
        self,
        *,
        build_id: str,
        dcbox_active: bool = True,
        dcbox_mode: str = "union",
        dcbox_far_boxes: int = 128,
        kv_format: str = "int8",
        slot_bytes: int | None = None,
        start_failed_event: wire.StartFailedEvent | None = None,
        emit_delay_s: float = 0.002,
        vocab_size: int = p2.MUSE_VOCAB_SIZE,
        max_concurrency: int = 4,
        hold_concurrent_lanes: int = 0,
        verify_bursts: int = 4,
        logit_offset: float = 0.0,
        allow_short_prefill_history: bool = False,
        codec: p2.DeterministicReversibleCodec | None = None,
        fail_generation_error: bytes | None = None,
        registry: _LiveProcessRegistry | None = None,
        thermal_state: str = "nominal",
        status_mutator: Callable[[dict[str, Any], int], None] | None = None,
    ) -> None:
        self._registry = registry
        self.pid = registry.register() if registry is not None else 999_001
        self._build_id = build_id
        self._dcbox_active = dcbox_active
        self._dcbox_mode = dcbox_mode
        self._dcbox_far_boxes = dcbox_far_boxes
        self._kv_format = kv_format
        self._slot_bytes = slot_bytes
        self._start_failed = start_failed_event
        self._emit_delay_s = emit_delay_s
        self._vocab_size = vocab_size
        self._max_concurrency = max_concurrency
        self._verify_bursts = verify_bursts
        self._logit_offset = logit_offset
        self._allow_short_prefill_history = allow_short_prefill_history
        self._codec = codec or p2.DeterministicReversibleCodec(vocab_size=vocab_size)
        self._fail_generation_error = fail_generation_error
        self._thermal_state = thermal_state
        self._status_mutator = status_mutator
        self._barrier = (
            threading.Barrier(hold_concurrent_lanes, timeout=5.0)
            if hold_concurrent_lanes > 1
            else None
        )
        self._counter_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._decode_done = 0
        self._hs_pages = 0
        self._hs_bytes = 0
        self._hs_cmds = 0
        self._active_lanes = 0
        self._b4_batches = 0
        self._closed = False
        self._returncode: int | None = None

        c_read, p_write = os.pipe()
        p_read, c_write = os.pipe()
        self.stdin = os.fdopen(p_write, "wb", buffering=0)
        self.stdout = os.fdopen(p_read, "rb", buffering=0)
        self.stderr = None
        self._peer_in = os.fdopen(c_read, "rb", buffering=0)
        self._peer_out = os.fdopen(c_write, "wb", buffering=0)
        self._worker_threads: list[threading.Thread] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _send(self, event: wire.EngineEvent) -> None:
        raw = native_peer.serialize_event(event)
        with self._write_lock:
            if not self._closed:
                self._peer_out.write(raw)
                self._peer_out.flush()

    def _status_doc(self) -> dict[str, Any]:
        with self._counter_lock:
            dec_n = self._decode_done
            hs_p = self._hs_pages
            hs_b = self._hs_bytes
            hs_c = self._hs_cmds
            b4 = self._b4_batches
            act = self._active_lanes
        doc = _real_status_fixture(
            build_id=self._build_id,
            dcbox_active=self._dcbox_active,
            dcbox_mode=self._dcbox_mode,
            dcbox_far_boxes=self._dcbox_far_boxes,
            kv_format=self._kv_format,
            slot_bytes=self._slot_bytes,
            decode_done_n=dec_n,
            prefill_hs_pages=hs_p,
            prefill_hs_bytes=hs_b,
            prefill_hs_cmds=hs_c,
            active_lanes=act,
            b4_batches=b4,
            thermal_state=self._thermal_state,
        )
        if self._status_mutator is not None:
            self._status_mutator(doc, dec_n)
        return doc

    def _handle_request(self, frame: wire.RequestFrame, lane_idx: int) -> None:
        if frame.score_tokens:
            self._send(
                wire.StartEvent(
                    request_id=frame.request_id,
                    lane=lane_idx,
                    matched_prompt_tokens=0,
                )
            )
            if self._dcbox_active and (
                len(frame.prompt_tokens) > p2.COLD_SPILL_MIN_TOKEN_POS
                or self._allow_short_prefill_history
            ):
                with self._counter_lock:
                    self._hs_pages += 32
                    self._hs_bytes += 32 * 32_768
                    self._hs_cmds += 1
            logits = tuple(
                float(tok % 17) * 0.25
                - 2.0
                + (self._logit_offset if tok % 3 == 0 else 0.0)
                for tok in frame.score_tokens
            )
            self._send(
                wire.DoneEvent(
                    request_id=frame.request_id,
                    reason=wire.FinishReason.STOP,
                    prompt_tokens=len(frame.prompt_tokens),
                    completion_tokens=0,
                    prefill_micros=1_000,
                    decode_micros=0,
                    wall_micros=1_000,
                    option_logits=logits,
                )
            )
            return

        if self._fail_generation_error is not None:
            self._send(
                wire.ErrorEvent(
                    failure_class=wire.FailureClass.REQUEST_ERROR,
                    request_id=frame.request_id,
                    retryable=False,
                    code=self._fail_generation_error,
                    message=b"simulated engine generation error",
                    capacity_limit=wire.CapacityLimit.NONE,
                )
            )
            return

        with self._counter_lock:
            self._active_lanes += 1
        try:
            self._send(
                wire.StartEvent(
                    request_id=frame.request_id,
                    lane=lane_idx,
                    matched_prompt_tokens=0,
                )
            )
            decoded_prompt = self._codec.decode(frame.prompt_tokens)
            planted = p2.parse_emitted_fact_nonces(decoded_prompt)
            if planted and self._dcbox_mode == "shuffled":
                keys = sorted(planted)
                keep = set(keys[: max(1, len(keys) // 5)])
                planted = {k: v for k, v in planted.items() if k in keep}

            if planted:
                ans_text = "\n".join(
                    f"FACT_{int(k.split('_')[1])}:{v}"
                    for k, v in sorted(planted.items())
                )
                planned_out = self._codec.encode(ans_text)[
                    : frame.logical_max_output_tokens
                ]
            else:
                planned_out = [
                    100 + (i % 50) for i in range(frame.logical_max_output_tokens)
                ]

            total = len(planned_out)
            first_batch = min(2, max(1, total - 1))
            self._send(
                wire.TokensEvent(
                    request_id=frame.request_id,
                    sequence_offset=0,
                    tokens=tuple(planned_out[:first_batch]),
                )
            )
            if self._barrier is not None:
                self._barrier.wait()
                with self._counter_lock:
                    self._b4_batches += 1
                time.sleep(0.08)

            rem = total - first_batch
            offset = first_batch
            n_bursts = max(1, min(self._verify_bursts, rem))
            burst_idx = 0
            while rem > 0:
                time.sleep(self._emit_delay_s)
                left_bursts = max(1, n_bursts - burst_idx)
                step = max(1, rem // left_bursts) if left_bursts > 1 else rem
                step = min(step, 512)
                self._send(
                    wire.TokensEvent(
                        request_id=frame.request_id,
                        sequence_offset=offset,
                        tokens=tuple(planned_out[offset : offset + step]),
                    )
                )
                offset += step
                rem -= step
                burst_idx += 1

            with self._counter_lock:
                self._decode_done += 1
            self._send(
                wire.DoneEvent(
                    request_id=frame.request_id,
                    reason=(
                        wire.FinishReason.STOP
                        if (planted and total < frame.logical_max_output_tokens)
                        else wire.FinishReason.LENGTH
                    ),
                    prompt_tokens=len(frame.prompt_tokens),
                    completion_tokens=total,
                    prefill_micros=50_000,
                    decode_micros=400_000,
                    wall_micros=450_000,
                    option_logits=(),
                    drafted_tokens=200,
                    accepted_draft_tokens=150,
                    draft_cycles=burst_idx,
                    bounded=False,
                )
            )
        finally:
            with self._counter_lock:
                self._active_lanes = max(0, self._active_lanes - 1)

    def _serve(self) -> None:
        try:
            if self._start_failed is not None:
                self._send(self._start_failed)
                return
            stops = (
                min(200_001, self._vocab_size - 2),
                min(200_008, self._vocab_size - 1),
            )
            self._send(
                wire.ReadyEvent(
                    max_concurrent_requests=self._max_concurrency,
                    max_context_tokens=p2.MAX_LOGICAL_TOKENS,
                    vision=False,
                    vocabulary_size=self._vocab_size,
                    mask_rows=9,
                    stop_token_ids=stops,
                )
            )
            reader = native_peer.ClientFrameReader()
            next_lane = 0
            while not self._closed:
                chunk = os.read(self._peer_in.fileno(), 65536)
                if not chunk:
                    break
                for frame, _raw in reader.feed(chunk):
                    if isinstance(frame, wire.StatusRequestFrame):
                        payload = json.dumps(
                            self._status_doc(), separators=(",", ":")
                        ).encode()
                        self._send(wire.StatusJsonEvent(frame.correlation_id, payload))
                    elif isinstance(frame, wire.RequestFrame):
                        lane = next_lane % self._max_concurrency
                        next_lane += 1
                        t = threading.Thread(
                            target=self._handle_request,
                            args=(frame, lane),
                            daemon=True,
                        )
                        t.start()
                        self._worker_threads.append(t)
                    elif isinstance(frame, wire.StopFrame):
                        self._closed = True
                        break
        except (OSError, ValueError):
            pass
        finally:
            for t in self._worker_threads:
                t.join(timeout=2.0)
            self._returncode = 0
            if self._registry is not None:
                self._registry.unregister(self.pid)
            for handle in (self._peer_in, self._peer_out):
                try:
                    handle.close()
                except OSError:
                    pass

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self._thread.join(timeout=timeout)
        return 0 if self._returncode is None else self._returncode

    def terminate(self) -> None:
        self._closed = True
        try:
            self._peer_in.close()
        except OSError:
            pass

    def kill(self) -> None:
        self.terminate()


class TestPhase2MuseDcBox(unittest.TestCase):
    def test_prefill_history_stream_vs_decode_block_cache_and_baseline_reuse(
        self,
    ) -> None:
        """Prefill oracle passes on history_stream-only delta at pos > 4096 and reuses matched baseline logits."""
        arm = p2.ARM_CONFIGS["dcbox_b16_union_int8"]
        before = _real_status_fixture(
            build_id=CAND_BID,
            dcbox_active=True,
            decode_done_n=0,
            prefill_hs_pages=0,
            prefill_hs_bytes=0,
            prefill_hs_cmds=0,
        )
        after_prefill = _real_status_fixture(
            build_id=CAND_BID,
            dcbox_active=True,
            decode_done_n=0,
            prefill_hs_pages=64,
            prefill_hs_bytes=2_097_152,
            prefill_hs_cmds=1,
        )
        ok_prefill = p2.verify_dcbox_status_delta(
            before,
            after_prefill,
            arm=arm,
            expected_build_id=CAND_BID,
            require_spill_activity=True,
            activity_mode="prefill",
        )
        self.assertTrue(ok_prefill["valid"], ok_prefill["reason"])
        self.assertEqual(ok_prefill["read_delta"], 0)
        self.assertEqual(ok_prefill["history_stream_pages_delta"], 64)

        bad_decode = p2.verify_dcbox_status_delta(
            before,
            after_prefill,
            arm=arm,
            expected_build_id=CAND_BID,
            require_spill_activity=True,
            activity_mode="decode",
        )
        self.assertFalse(bad_decode["valid"])

        def _factory(
            _cmd: Sequence[str], _env: dict[str, str]
        ) -> native_runtime.MultiplexedRuntime:
            return native_runtime.MultiplexedRuntime(
                process_factory=lambda: _PipeFakeProcess(
                    build_id=CAND_BID,
                    dcbox_active=True,
                    vocab_size=300,
                    allow_short_prefill_history=False,
                ),
                startup_timeout=10.0,
            )

        scratch = p2.create_owned_scratch_root()
        try:
            cmd = p2.build_native_command(
                "/opt/splash", "/opt/muse", "dcbox_b16_union_int8", max_context=16_384
            )
            with p2.NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=_factory,
                expected_build_id=CAND_BID,
                skip_process_preflight=True,
            ) as sess:
                with self.assertRaises(ValueError):
                    sess.score_full_vocab_position(
                        [10] * 4_096,
                        arm=arm,
                        vocab_size=300,
                        require_spill_activity=True,
                    )
                vec, delta = sess.score_full_vocab_position(
                    [10] * p2.COLD_SPILL_FIRST_SCORED_POS,
                    arm=arm,
                    vocab_size=300,
                    require_spill_activity=True,
                )
                self.assertEqual(vec.shape, (300,))
                self.assertGreater(delta["history_stream_pages_delta"], 0)
                self.assertEqual(delta["read_delta"], 0)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

        # Verify matched baseline oracle cache reuse across two same-format arms.
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=7,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            w0 = dev_m["cells"]["Mac17,16:128k"]["workloads"][0]
            toks = [10 + (j % 200) for j in range(9_000)]
            w0["prompt_tokens"] = 9_000
            w0["max_output_tokens"] = 16
            w0["tokens_sha256"] = p2.tokens_sha256(toks)
            dev_m["manifest_sha256"] = p2.canonical_manifest_sha256(dev_m)

            base_launches = 0

            def _counting_factory(
                cmd_args: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal base_launches
                is_dcbox = "--kv-dcbox" in cmd_args
                dcbox_b = (
                    int(cmd_args[cmd_args.index("--kv-dcbox") + 1]) if is_dcbox else 16
                )
                far_boxes = (
                    int(cmd_args[cmd_args.index("--kv-dcbox-far-boxes") + 1])
                    if "--kv-dcbox-far-boxes" in cmd_args
                    else 128
                )
                if not is_dcbox:
                    base_launches += 1
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_far_boxes=far_boxes,
                        slot_bytes=p2.MUSE_SLOT_BYTES_V2[("int8", dcbox_b)],
                        vocab_size=300,
                        allow_short_prefill_history=False,
                    ),
                    startup_timeout=10.0,
                )

            cache_dir = tmp / "base_cache"
            for aid in ("dcbox_b16_union_int8", "dcbox_b32_union_int8"):
                ora = p2.run_oracle_cell_live(
                    cell_name="Mac17,16:128k",
                    workloads=[w0],
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    base_arm_id="stock_resident_int8",
                    cand_arm_id=aid,
                    manifest=dev_m,
                    corpus_tokens_by_doc={w0["document_id"]: toks},
                    positions_per_doc=8,
                    vocab_size=300,
                    runtime_factory=_counting_factory,
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                    baseline_cache_dir=cache_dir,
                )
                self.assertEqual(
                    ora[0]["scored_positions"][0], p2.COLD_SPILL_FIRST_SCORED_POS
                )
                self.assertGreater(ora[0]["history_stream_pages_delta"], 0)
            self.assertEqual(base_launches, 1)

        bad_pos_doc = _make_oracle_docs_for_cell(
            [{"document_id": "d0", "tokens_sha256": "h0"}],
            positions=[100, 200, 300, 400, 500, 600, 700, 800],
        )
        self.assertEqual(
            p2.evaluate_oracle_quality(
                bad_pos_doc, alpha_adj=0.0125, min_docs=1, draws=100
            )["status"],
            "FAIL",
        )
        bad_hs_doc = _make_oracle_docs_for_cell(
            [{"document_id": "d0", "tokens_sha256": "h0"}]
        )
        bad_hs_doc[0]["history_stream_pages_delta"] = 0
        self.assertEqual(
            p2.evaluate_oracle_quality(
                bad_hs_doc, alpha_adj=0.0125, min_docs=1, draws=100
            )["status"],
            "FAIL",
        )

    def test_saturation_cold_span_clustering_and_n768_recall(self) -> None:
        """Clustered vs dispersed cold facts stay inside [8192, L-2048), span N pages, and hit 100% recall at N=768."""
        codec = p2.DeterministicReversibleCodec(token_offset=1000, vocab_size=4096)
        for ctx_id in ("128k", "256k"):
            pt = p2.CONTEXT_BUDGETS[ctx_id][0]
            plan = p2.build_saturation_plan(context_id=ctx_id, seed=42)
            by_key = {
                (it["placement"], int(it["n_facts"])): it
                for it in plan
                if it["control_kind"] == "cold_saturation"
            }
            for n_cold in p2.SATURATION_N_COLD:
                out_len = p2.saturation_output_budget(n_cold, diagnostic=False)
                target_pt = min(pt, p2.MAX_LOGICAL_TOKENS - out_len)
                _, _, disp_meta = p2.build_saturation_prompt_tokens(
                    by_key[("dispersed", n_cold)],
                    tokenizer=codec,
                    target_prompt_tokens=target_pt,
                    diagnostic=False,
                )
                _, _, clus_meta = p2.build_saturation_prompt_tokens(
                    by_key[("clustered", n_cold)],
                    tokenizer=codec,
                    target_prompt_tokens=target_pt,
                    diagnostic=False,
                )
                for meta in (disp_meta, clus_meta):
                    self.assertEqual(len(meta["actual_fact_offsets"]), n_cold)
                    self.assertEqual(meta["distinct_pages"], n_cold)
                    self.assertGreaterEqual(
                        min(meta["actual_fact_offsets"]), p2.COLD_SPILL_FIRST_SCORED_POS
                    )
                    self.assertLess(max(meta["actual_fact_offsets"]), meta["cold_hi"])
                ratio = clus_meta["actual_span_tokens"] / float(
                    max(1, disp_meta["actual_span_tokens"])
                )
                if n_cold <= 512 or ctx_id == "256k":
                    self.assertLess(
                        ratio,
                        0.35,
                        f"{ctx_id} N={n_cold}: clustered/dispersed span ratio={ratio:.3f}",
                    )
                else:
                    self.assertLess(
                        ratio,
                        0.50,
                        f"{ctx_id} N={n_cold}: clustered/dispersed span ratio={ratio:.3f}",
                    )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )

            def _factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        emit_delay_s=0.0,
                        verify_bursts=2,
                        vocab_size=4096,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            recs = p2.run_saturation_cell_live(
                arm_id="dcbox_b16_union_int8",
                binary=cand_bin,
                model_root=model_root,
                context_id="128k",
                seed=77,
                manifest=dev_m,
                expected_build_id=CAND_BID,
                runtime_factory=_factory,
                tokenizer=codec,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                n_cold_values=(768,),
                n_hot_values=(),
                vocab_size=4096,
            )
            by_kind = {r["case_id"]: r for r in recs}
            c768 = by_kind["sat_128k_cold_dispersed_n768"]
            self.assertTrue(c768["ok"])
            self.assertEqual(c768["tp"], 768)
            self.assertEqual(c768["fn"], 0)
            self.assertEqual(c768["fp"], 0)
            self.assertEqual(c768["distinct_pages"], 768)
            self.assertEqual(c768["max_output_tokens"], 12_288)
            self.assertEqual(by_kind["sat_128k_negative_absent"]["tp"], 0)
            self.assertEqual(by_kind["sat_128k_no_context"]["tp"], 0)

            # Partial grid returns HOLD_INCOMPLETE when require_complete_grid=True.
            partial_ev = p2.evaluate_saturation_curve(
                recs,
                k_far_boxes=128,
                expected_case_ids=dev_m["saturation_grid"]["case_ids"],
                require_complete_grid=True,
                draws=100,
            )
            self.assertEqual(partial_ev["status"], "HOLD_INCOMPLETE")

            # Errored request yields FAIL.
            def _err_factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        vocab_size=4096,
                        codec=codec,
                        fail_generation_error=b"internal_error",
                    ),
                    startup_timeout=10.0,
                )

            err_recs = p2.run_saturation_cell_live(
                arm_id="dcbox_b16_union_int8",
                binary=cand_bin,
                model_root=model_root,
                context_id="128k",
                seed=77,
                manifest=dev_m,
                expected_build_id=CAND_BID,
                runtime_factory=_err_factory,
                tokenizer=codec,
                verify_artifacts=True,
                diagnostic=True,
                skip_process_preflight=True,
                n_cold_values=(8,),
                n_hot_values=(),
                max_items=1,
                vocab_size=4096,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
            )
            self.assertFalse(err_recs[0]["ok"])
            self.assertEqual(
                p2.evaluate_saturation_curve(err_recs, k_far_boxes=128, draws=100)[
                    "status"
                ],
                "FAIL",
            )

    def test_bf16_baseline_pinning_cross_split_prefix_and_preflight(self) -> None:
        """BF16 candidates auto-pin stock_resident_bf16; cross-split prefix collision and wrong machine fail upfront."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            incomplete_pins = dict(arm_artifacts)
            incomplete_pins.pop("stock_resident_bf16")
            dev_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.build_frozen_split_manifest(
                    split="dev",
                    machines=("Mac17,16",),
                    contexts=("128k",),
                    seed=1,
                    workload_source="real_corpus",
                    corpus_by_context={"128k": dev_docs},
                    arm_artifacts=incomplete_pins,
                    planned_arms=("dcbox_b16_union_bf16",),
                    dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
                )

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
                planned_arms=("dcbox_b16_union_bf16", "dcbox_shuffled_b16_int8"),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            self.assertIn("stock_resident_bf16", dev_m["planned_arms"])

            # Cross-split first-page prefix collision (same first 32 tokens between Dev and Holdout) rejected!
            hold_docs = _make_corpus_docs("hold", "128k", 24, 129_024, offset=4000)
            hold_docs[0] = p2.RealCorpusDocument(
                document_id="hold_prefix_dup_0",
                context_id="128k",
                tokens=dev_docs[0].tokens[:32] + hold_docs[0].tokens[32:],
                tokens_sha256="",
                prompt_text_sha256="unique_hold_body_0",
            )
            hold_m_dup = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=2,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_docs},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
            )
            disjoint_errs = p2.validate_disjoint_manifests(dev_m, hold_m_dup)
            self.assertTrue(
                any("first_page_sha256" in e for e in disjoint_errs), disjoint_errs
            )

            launches = 0

            def _counting_factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal launches
                launches += 1
                raise AssertionError(
                    "runtime_factory must never be invoked on preflight failure"
                )

            with self.assertRaises(RuntimeError):
                p2.run_dev_suite(
                    dev_manifest=dev_m,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "out",
                    target_machine_id="Mac17,6",
                    corpus_tokens_by_doc={d.document_id: d.tokens for d in dev_docs},
                    arms=("dcbox_b16_union_bf16",),
                    runtime_factory=_counting_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    skip_process_preflight=True,
                )
            self.assertEqual(launches, 0)

    def test_dev_screening_strict_raw_eval_and_losing_arm_isolation(self) -> None:
        """Dev screening enforces complete saturation grid, binary/metallib pins, required controls, and tolerates a losing arm failure."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=900)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(dev_m, good_r, draws=200)
            self.assertEqual(lock["selected_arm_id"], "dcbox_b16_union_int8")
            self.assertEqual(lock["selected_kv_format"], "int8")
            self.assertEqual(lock["baseline_arm_id"], "stock_resident_int8")

            # Demonstrated candidate-only infeasibility (baseline succeeded, quiet, thermally valid)
            # allows a passing rival arm to lock without blocking Dev screening.
            with_failed_loser = copy.deepcopy(good_r)
            with_failed_loser["arms"]["dcbox_b32_union_int8"] = {
                "arm_status": "CANDIDATE_INFEASIBLE",
                "blocking_fault": False,
                "base_engine_succeeded": True,
                "quiet": True,
                "thermal_ok": True,
                "failure_reasons": ["simulated candidate OOM on losing arm"],
            }
            lock_ok = p2.evaluate_dev_screening(dev_m, with_failed_loser, draws=200)
            self.assertEqual(lock_ok["selected_arm_id"], "dcbox_b16_union_int8")
            by_arm = {c["arm_id"]: c for c in lock_ok["candidates"]}
            self.assertEqual(
                by_arm["dcbox_b32_union_int8"]["arm_status"], "CANDIDATE_INFEASIBLE"
            )

            # Missing or failed Shuffled control ALWAYS fails closed (MISSING_REQUIRED_CONTROLS).
            no_shuf = copy.deepcopy(good_r)
            no_shuf["arms"].pop("dcbox_shuffled_b16_int8")
            with self.assertRaisesRegex(ValueError, "MISSING_REQUIRED_CONTROLS"):
                p2.evaluate_dev_screening(dev_m, no_shuf, draws=200)

            bad_all = copy.deepcopy(good_r)
            bad_all["arms"]["dcbox_all_b16_int8"] = {
                "mean_kl": 0.25,
                "top1_agreement": 0.80,
            }
            with self.assertRaisesRegex(ValueError, "HOLD_POSITIVE_CONTROL_FAILED"):
                p2.evaluate_dev_screening(dev_m, bad_all, draws=200)

            # Partial saturation grid on B16 is a blocking incomplete-evidence fault (never silently selects B32).
            partial_sat = copy.deepcopy(good_r)
            partial_sat["arms"]["dcbox_b16_union_int8"]["saturation_records"] = (
                partial_sat["arms"]["dcbox_b16_union_int8"]["saturation_records"][:2]
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, partial_sat, draws=200)

            # Thermally inconclusive 256K across all candidate arms blocks lock emission.
            hot_256 = copy.deepcopy(good_r)
            for aid in ("dcbox_b16_union_int8", "dcbox_b32_union_int8"):
                hot_256["arms"][aid]["cells"]["Mac17,16:256k"]["timing_tetrads"][0][
                    "thermally_inconclusive"
                ] = True
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, hot_256, draws=200)

            # Missing acceptance_drop_pp on all candidate arms fails closed.
            no_acc = copy.deepcopy(good_r)
            for aid in ("dcbox_b16_union_int8", "dcbox_b32_union_int8"):
                for tet in no_acc["arms"][aid]["cells"]["Mac17,16:128k"][
                    "timing_tetrads"
                ]:
                    tet["cand_runs"][0]["drafted_tokens"] = 0
                    tet["cand_runs"][0]["accepted_draft_tokens"] = 0
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, no_acc, draws=200)

            # Diagnostic manifest, bad machine_id, missing/tampered dcbox_score_gqa metallib rejected.
            diag_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(diag_m, good_r, draws=100)

            bad_lib = copy.deepcopy(good_r)
            bad_lib["dcbox_score_gqa"]["metallib_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, bad_lib, draws=200)

            # Verify dcbox_score_gqa probe parses real stdout AND hashes binary + metallib.
            fake_idx = tmp / "dcbox-indexer"
            fake_lib = tmp / "splash.metallib"
            fake_lib.write_bytes(b"MTLB")
            fake_idx.write_text(
                "#!/bin/sh\n"
                "echo 'dcbox_score_gqa 1M (13 layers, 32Q/2KV, D=128): B=16 0.425 ms, B=32 0.241 ms'\n"
                "echo 'dcbox_indexer_test: PASS'\n",
                encoding="utf-8",
            )
            os.chmod(fake_idx, 0o700)
            gqa = p2.run_dcbox_score_gqa_probe(fake_idx, fake_lib)
            self.assertAlmostEqual(gqa["b16_ms"], 0.425, places=3)
            self.assertAlmostEqual(gqa["b32_ms"], 0.241, places=3)
            self.assertEqual(gqa["indexer_binary_sha256"], p2.sha256_file(fake_idx))
            self.assertEqual(gqa["metallib_sha256"], p2.sha256_file(fake_lib))

    def test_sequential_single_engine_needle_and_coding_guardrails(self) -> None:
        """Needle & coding runners never overlap baseline+candidate engines and honor active conflict preflight."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=19,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)
            registry = _LiveProcessRegistry()

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        codec=codec,
                        registry=registry,
                    ),
                    startup_timeout=10.0,
                )

            # Patch collect_macos_process_table so ACTIVE conflict preflight runs on every NativeSession.__enter__!
            with mock.patch.object(
                p2,
                "collect_macos_process_table",
                side_effect=lambda **_kw: registry.as_process_table(),
            ):
                base_ndl_cache = tmp / "base_needle.json"
                ndl_docs = p2.run_needle_cell_live(
                    cell_name="Mac17,16:128k",
                    context_id="128k",
                    seed=101,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    base_arm_id="stock_resident_int8",
                    cand_arm_id="dcbox_b16_union_int8",
                    manifest=hold_m,
                    runtime_factory=_factory,
                    tokenizer=codec,
                    n_docs=2,
                    queries_per_doc=4,
                    vocab_size=300,
                    verify_artifacts=True,
                    diagnostic=True,
                    skip_process_preflight=False,
                    baseline_cache_path=base_ndl_cache,
                )
                self.assertEqual(registry.max_concurrent, 1)
                self.assertEqual(registry.launch_count, 2)
                self.assertTrue(base_ndl_cache.is_file())
                self.assertEqual(
                    ndl_docs[0]["manifest_sha256"], hold_m["manifest_sha256"]
                )
                self.assertEqual(ndl_docs[0]["arm_id"], "dcbox_b16_union_int8")
                self.assertTrue(ndl_docs[0]["base_engine_succeeded"])

                # Second needle run reuses cached baseline -> only 1 engine launch (candidate)!
                prev_launches = registry.launch_count
                p2.run_needle_cell_live(
                    cell_name="Mac17,16:128k",
                    context_id="128k",
                    seed=101,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    base_arm_id="stock_resident_int8",
                    cand_arm_id="dcbox_b16_union_int8",
                    manifest=hold_m,
                    runtime_factory=_factory,
                    tokenizer=codec,
                    n_docs=2,
                    queries_per_doc=4,
                    vocab_size=300,
                    verify_artifacts=True,
                    diagnostic=True,
                    skip_process_preflight=False,
                    baseline_cache_path=base_ndl_cache,
                )
                self.assertEqual(registry.launch_count, prev_launches + 1)
                self.assertEqual(registry.max_concurrent, 1)

                # Coding guardrail also runs strictly 1 engine at a time AND catches verifier timeout!
                base_code_cache = tmp / "base_code.json"
                code_recs = p2.run_coding_guardrail_live(
                    tasks=[
                        {
                            "task_id": "t_timeout",
                            "prompt_text": "sleep test",
                            "max_output_tokens": 8,
                            "verifier_cmd": [
                                sys.executable,
                                "-c",
                                "import time; time.sleep(1.0)",
                            ],
                            "verifier_timeout_s": 0.05,
                        }
                    ],
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    base_arm_id="stock_resident_int8",
                    cand_arm_id="dcbox_b16_union_int8",
                    manifest=hold_m,
                    runtime_factory=_factory,
                    tokenizer=codec,
                    vocab_size=300,
                    verify_artifacts=True,
                    diagnostic=True,
                    skip_process_preflight=False,
                    baseline_cache_path=base_code_cache,
                )
                self.assertEqual(registry.max_concurrent, 1)
                self.assertTrue(code_recs[0]["verifier_timeout"])
                self.assertTrue(code_recs[0]["base_engine_succeeded"])
                self.assertEqual(
                    p2.evaluate_coding_guardrail(
                        code_recs,
                        required_tasks=1,
                        expected_manifest_sha256=hold_m["manifest_sha256"],
                        expected_arm_id="dcbox_b16_union_int8",
                        expected_cand_build_id=CAND_BID,
                        expected_base_build_id=STOCK_BID,
                        expected_kv_format="int8",
                    )["status"],
                    "HOLD_NO_GO",
                )

            # Baseline engine failure -> HOLD_BASELINE_FAILURE (never scored as baseline wrong answer).
            bad_ndl = _make_needle_docs(
                "c",
                manifest_sha256=hold_m["manifest_sha256"],
                arm_id="dcbox_b16_union_int8",
            )
            bad_ndl[0]["base_engine_succeeded"] = False
            self.assertEqual(
                p2.evaluate_multi_needle_clustered(
                    bad_ndl,
                    alpha_adj=0.0125,
                    draws=100,
                    expected_manifest_sha256=hold_m["manifest_sha256"],
                    expected_arm_id="dcbox_b16_union_int8",
                    expected_cand_build_id=CAND_BID,
                    expected_base_build_id=STOCK_BID,
                    expected_kv_format="int8",
                )["status"],
                "HOLD_BASELINE_FAILURE",
            )
            bad_code = _make_coding_receipts(
                24,
                manifest_sha256=hold_m["manifest_sha256"],
                arm_id="dcbox_b16_union_int8",
            )
            bad_code[0]["base_engine_succeeded"] = False
            self.assertEqual(
                p2.evaluate_coding_guardrail(
                    bad_code,
                    expected_manifest_sha256=hold_m["manifest_sha256"],
                    expected_arm_id="dcbox_b16_union_int8",
                    expected_cand_build_id=CAND_BID,
                    expected_base_build_id=STOCK_BID,
                    expected_kv_format="int8",
                )["status"],
                "HOLD_BASELINE_FAILURE",
            )

    def test_serving_wrapper_native_arguments_grammar_and_clients_jsonl(self) -> None:
        """Exact NativeArguments.cpp grammar validation for every arm + serving wrapper + serving machine labels + clients.py unwrapping."""
        # Extract all `--option` strings directly from runtime/engine/NativeArguments.cpp.
        cpp_text = NATIVE_ARGS_CPP_PATH.read_text(encoding="utf-8")
        cpp_flags = set(re.findall(r'option\s*==\s*"(--[a-z0-9-]+)"', cpp_text))
        self.assertEqual(cpp_flags, set(p2.NATIVE_ARGUMENTS_OPTIONS))

        # Validate EVERY arm command built by build_native_command against NativeArguments.cpp grammar.
        for arm_id, cfg in p2.ARM_CONFIGS.items():
            ctx = min(32_768, cfg.max_context_limit)
            cmd = p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                arm_id,
                max_context=ctx,
                max_cache_disk_bytes=0 if cfg.kind == "resident" else 32 * (1 << 30),
                max_concurrent_requests=1,
            )
            self.assertEqual(
                p2.validate_native_arguments_grammar(cmd),
                [],
                f"invalid NativeArguments grammar for arm {arm_id}: {cmd}",
            )

        # Verify serving machine labels match dev/benchmarks/serving/run.py MACHINES tuple.
        run_py = SERVING_RUN_PY_PATH.read_text(encoding="utf-8")
        m_mach = re.search(r"MACHINES\s*=\s*\(([^)]+)\)", run_py)
        self.assertIsNotNone(m_mach)
        assert m_mach is not None
        allowed_machines = set(re.findall(r'"([a-z0-9_-]+)"', m_mach.group(1)))
        self.assertEqual(p2.serving_machine_label("Mac17,16"), "mini")
        self.assertEqual(p2.serving_machine_label("Mac17,6"), "m5")
        self.assertIn(p2.serving_machine_label("Mac17,16"), allowed_machines)
        self.assertIn(p2.serving_machine_label("Mac17,6"), allowed_machines)

        # Execute create_dcbox_serving_binary_wrapper with realistic server/server.py argv (including space in model_root!).
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            echo_bin = tmp / "fake_splash_echo.sh"
            echo_bin.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            os.chmod(echo_bin, 0o700)
            disk_quota = 32 * (1 << 30)
            wrapper = p2.create_dcbox_serving_binary_wrapper(
                tmp / "wrap",
                candidate_binary=echo_bin,
                arm=p2.ARM_CONFIGS["dcbox_b16_union_bf16"],
                max_cache_disk_bytes=disk_quota,
            )
            out_lines = subprocess.check_output(
                [
                    str(wrapper),
                    "serve-native",
                    "/opt/My Models/muse",
                    "262144",
                    "auto",
                    "1073741824",
                    "--kv-format",
                    "int8",
                    "--kv-spill",
                    "always",
                    "--persistent-cache",
                    "on",
                    "--max-concurrent-requests",
                    "4",
                ],
                text=True,
            ).splitlines()
            full_argv = [str(echo_bin), *out_lines]
            self.assertEqual(p2.validate_native_arguments_grammar(full_argv), [])
            self.assertEqual(out_lines[0], "serve-native")
            self.assertEqual(out_lines[1], "/opt/My Models/muse")
            self.assertEqual(out_lines[2], "262144")
            self.assertEqual(out_lines[3], "auto")
            self.assertEqual(out_lines[4], str(disk_quota))
            self.assertNotIn("--max-cache-disk", out_lines)
            self.assertNotIn("--kv-spill-always", out_lines)
            self.assertEqual(out_lines[out_lines.index("--kv-format") + 1], "bf16")
            self.assertEqual(out_lines[out_lines.index("--kv-spill") + 1], "always")
            self.assertEqual(out_lines[out_lines.index("--kv-dcbox") + 1], "16")
            self.assertEqual(out_lines[out_lines.index("--kv-dcbox-mode") + 1], "union")
            self.assertEqual(
                out_lines[out_lines.index("--kv-dcbox-far-boxes") + 1], "128"
            )
            self.assertEqual(out_lines[out_lines.index("--verify-rows") + 1], "all")

        # Serving gates unwrap clients.py {"t": ..., "status": {...}} lines and reject mode mismatch.
        good_srv = _make_serving_raw_receipts(
            arm_id="dcbox_b16_union_int8", wrapped_clients_shape=True
        )
        self.assertEqual(
            p2.evaluate_serving_gates(
                good_srv,
                locked_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                expected_cand_build_id=CAND_BID,
            )["status"],
            "PASS",
        )
        bad_srv = copy.deepcopy(good_srv)
        bad_srv["churn"]["status_snapshots"][0]["status"]["kv_spill"]["dcbox_mode"] = (
            "all"
        )
        self.assertEqual(
            p2.evaluate_serving_gates(
                bad_srv,
                locked_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                expected_cand_build_id=CAND_BID,
            )["status"],
            "FAIL",
        )

    def test_capacity_4x256k_in_overlap_env_and_kv_only_accounting(self) -> None:
        """4x256K slices EnvMonitor over [overlap_start_ts, overlap_end_ts] and rejects whole-engine refusal without KV-only bytes."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=7,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )

            def _factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        emit_delay_s=0.002,
                        max_concurrency=4,
                        hold_concurrent_lanes=4,
                    ),
                    startup_timeout=10.0,
                )

            cap_live = p2.run_concurrent_4x256k_live(
                binary=cand_bin,
                model_root=model_root,
                arm_id="dcbox_b16_union_int8",
                prompt_vectors=[[10 + i + j for j in range(32)] for i in range(4)],
                max_output_tokens=16,
                manifest=dev_diag,
                expected_build_id=CAND_BID,
                runtime_factory=_factory,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                poll_interval_s=0.02,
                verify_artifacts=True,
                diagnostic=True,
                skip_process_preflight=True,
            )
            self.assertIsNotNone(cap_live["in_overlap_status_snapshot"])
            self.assertEqual(
                cap_live["in_overlap_status_snapshot"]["state"]["active_lanes"], 4
            )
            self.assertEqual(cap_live["in_overlap_finished_lanes"], 0)
            self.assertGreaterEqual(cap_live["overlap_env_samples_count"], 2)
            self.assertIsNotNone(cap_live["overlap_start_ts"])
            self.assertIsNotNone(cap_live["overlap_end_ts"])
            self.assertGreaterEqual(
                cap_live["overlap_end_ts"], cap_live["overlap_start_ts"]
            )

            # Whole-engine refusal without verified KV-only bytes -> HOLD_UNVERIFIED_KV_MEMORY!
            refusal_unverified = copy.deepcopy(cap_live)
            refusal_unverified["resident_memory_governor_refusal"] = True
            refusal_unverified["resident_whole_engine_required_bytes"] = 60 * (1 << 30)
            refusal_unverified["resident_kv_only_verified"] = False
            refusal_unverified["resident_build_id_observed"] = STOCK_BID
            ev_unv = p2.evaluate_capacity_cell(
                refusal_unverified,
                cell_kind="4x256k",
                expected_arm_id="dcbox_b16_union_int8",
                expected_cand_build_id=CAND_BID,
                expected_base_build_id=STOCK_BID,
                expected_kv_format="int8",
                diagnostic=True,
            )
            self.assertEqual(ev_unv["status"], "HOLD_UNVERIFIED_KV_MEMORY")
            self.assertFalse(ev_unv["kv_ram_reduction_verified"])

            # Verified KV-only resident bytes OR comparable in-overlap resident snapshot -> PASS!
            refusal_verified = copy.deepcopy(refusal_unverified)
            refusal_verified["resident_kv_only_verified"] = True
            refusal_verified["resident_kv_only_bytes"] = 12 * (1 << 30)
            ev_ver = p2.evaluate_capacity_cell(
                refusal_verified,
                cell_kind="4x256k",
                expected_arm_id="dcbox_b16_union_int8",
                expected_cand_build_id=CAND_BID,
                expected_base_build_id=STOCK_BID,
                expected_kv_format="int8",
                diagnostic=True,
            )
            self.assertEqual(ev_ver["status"], "PASS", ev_ver.get("failures"))
            self.assertTrue(ev_ver["kv_ram_reduction_verified"])

            # Post-completion snapshot (finished_lanes > 0) rejected.
            post_only = copy.deepcopy(cap_live)
            post_only["in_overlap_finished_lanes"] = 2
            self.assertEqual(
                p2.evaluate_capacity_cell(
                    post_only, cell_kind="4x256k", diagnostic=True
                )["status"],
                "FAIL",
            )

    def test_real_tokenizer_requirement_and_gguf_vocab_loading(self) -> None:
        """AssemblyTextTokenizer forbids silent fallback by default and loads GGUF tokenizer.ggml.tokens cleanly."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            empty_root = tmp / "empty_model"
            empty_root.mkdir()
            with self.assertRaises(RuntimeError):
                p2.AssemblyTextTokenizer(empty_root, allow_synthetic_tokenizer=False)

            # Synthetic opt-in works only when explicitly requested.
            syn_tok = p2.AssemblyTextTokenizer(
                empty_root, vocab_size=4096, allow_synthetic_tokenizer=True
            )
            self.assertEqual(syn_tok.source, "synthetic_reversible_codec")

            # Real GGUF header with tokenizer.ggml.tokens loads without synthetic fallback!
            gguf_root = tmp / "gguf_model"
            _write_minimal_gguf_with_byte_vocab(gguf_root / "target" / "muse.gguf")
            real_tok = p2.AssemblyTextTokenizer(
                gguf_root, allow_synthetic_tokenizer=False
            )
            self.assertTrue(real_tok.source.startswith("gguf_vocab:"))
            sample = " [FACT_0001: deadbeef] "
            self.assertEqual(real_tok.decode(real_tok.encode(sample)), sample)

            # Preflight fails closed before launching engines if real tokenizer is missing.
            stock_bin, cand_bin, bad_model_root, arm_artifacts = _make_fake_artifacts(
                tmp / "bad", include_gguf_vocab=False
            )
            dev_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
                dcbox_indexer_binary_sha256=p2.sha256_file(
                    cand_bin.parent / "tests" / "dcbox-indexer"
                ),
            )
            with self.assertRaises(RuntimeError):
                p2.preflight_validate_run(
                    manifest=dev_m,
                    arms=("dcbox_b16_union_int8",),
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=bad_model_root,
                    corpus_tokens_by_doc={d.document_id: d.tokens for d in dev_docs},
                    hardware_model_provider=lambda: "Mac17,16",
                    allow_synthetic_tokenizer=False,
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                )

    def test_holdout_reservation_preflight_canonical_lock_and_resume(self) -> None:
        """Mid-run failure checkpoints holdout_results.json; unstarted-only --resume-reservation finishes without re-running completed items."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                w0 = m_diag["cells"]["Mac17,16:128k"]["workloads"][0]
                toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(32)]
                diag_corpus[str(w0["document_id"])] = toks
                w0["prompt_tokens"] = 32
                w0["max_output_tokens"] = 12
                w0["tokens_sha256"] = p2.tokens_sha256(toks)
                w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)

            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)
            launch_log: list[str] = []

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                launch_log.append(f"{'dcbox' if is_dcbox else 'stock'}:{mode}")
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_r = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": "b" * 64,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )
            canon_dir = tmp / "canonical_locks"
            ledger_a = tmp / "ledger_a"
            ledger_b = tmp / "ledger_b"

            # Preflight failure MUST NOT burn canonical lock.
            with self.assertRaises(RuntimeError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "hold_fail",
                    ledger_dir=ledger_a,
                    target_machine_id="Mac17,6",
                    corpus_tokens_by_doc=diag_corpus,
                    canonical_lock_root=canon_dir,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    skip_process_preflight=True,
                )
            self.assertFalse(canon_dir.exists() and any(canon_dir.iterdir()))

            # Simulate mid-run interruption on coding task t0 after timing+oracle+needle+saturation finished!
            hold_out = tmp / "hold_resume"

            def _crash_verifier(t: dict[str, Any], _txt: str) -> dict[str, Any]:
                if t["task_id"] == "t0":
                    raise RuntimeError("simulated mid-run interruption during coding")
                return {
                    "exit_code": 0,
                    "timed_out": False,
                    "stdout_sha256": "b" * 64,
                    "wall_s": 0.1,
                }

            two_coding_tasks = [
                {"task_id": "t0", "prompt_text": "fix bug 0", "max_output_tokens": 8},
                {"task_id": "t1", "prompt_text": "fix bug 1", "max_output_tokens": 8},
            ]
            with self.assertRaisesRegex(RuntimeError, "simulated mid-run interruption"):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=hold_out,
                    ledger_dir=ledger_a,
                    corpus_tokens_by_doc=diag_corpus,
                    coding_tasks=two_coding_tasks,
                    verifier_runner=_crash_verifier,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )

            # Atomic holdout_results.json persisted with completed stages & failure entry in ledger!
            ckpt = p2.load_strict_json(hold_out / "holdout_results.json")
            self.assertIn("Mac17,16:128k:timing", ckpt["completed_stages"])
            self.assertIn("saturation", ckpt["completed_stages"])
            self.assertIsNotNone(ckpt["failed_error"])
            run_res_id = ckpt["run_reservation_id"]
            ledger_entries = ckpt["holdout_ledger_receipts"]["Mac17,16:128k"][
                "ledger_entries"
            ]
            self.assertTrue(
                any(e.get("kind") == "stage_failure" for e in ledger_entries)
            )
            self.assertTrue(
                any(
                    e.get("kind") == "item_failure"
                    and e.get("stage") == "coding"
                    and e.get("item_id") == "t0"
                    for e in ledger_entries
                )
            )

            # Fresh un-resumed replay (even with fresh --ledger-dir) STILL raises HoldoutAlreadyConsumedError!
            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "hold_replay",
                    ledger_dir=ledger_b,
                    corpus_tokens_by_doc=diag_corpus,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                )

            # Resume after permanent stage_failure/item_failure MUST refuse relaunch with 0 engine launches!
            launch_log.clear()
            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=hold_out,
                    ledger_dir=ledger_a,
                    corpus_tokens_by_doc=diag_corpus,
                    coding_tasks=two_coding_tasks,
                    verifier_runner=lambda _t, _txt: {
                        "exit_code": 0,
                        "timed_out": False,
                        "stdout_sha256": "b" * 64,
                        "wall_s": 0.1,
                    },
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    resume_reservation_id=run_res_id,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            self.assertEqual(len(launch_log), 0, launch_log)
            self.assertEqual(
                p2.verify_holdout_ledger_receipts(
                    ckpt["holdout_ledger_receipts"],
                    expected_cells=["Mac17,16:128k"],
                    holdout_manifest_sha256=hold_diag["manifest_sha256"],
                    dev_lock_sha256=lock["lock_sha256"],
                ),
                [],
            )

    def test_holdout_ledger_integrity_and_false_promote_blocks(self) -> None:
        """Missing/zero/tampered ledger, off-manifest cells, 24/30 workloads, noisy windows, exit -9, wrong-build cap, and BF16-vs-INT8 all fail."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 30, 129_024, offset=2000)
            hold_256 = _make_corpus_docs("hold", "256k", 24, 260_096, offset=5000)

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_bf16",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            hold_m_30 = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                workloads_per_cell=30,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            dev_r = _make_raw_dev_receipts_passing(
                dev_m, selected_arm="dcbox_b16_union_bf16"
            )
            lock_bf16 = p2.evaluate_dev_screening(
                dev_m,
                dev_r,
                holdout_manifest_sha256=hold_m_30["manifest_sha256"],
                draws=200,
            )
            self.assertEqual(lock_bf16["selected_arm_id"], "dcbox_b16_union_bf16")

            tets_30 = _make_tetrads_for_cell(
                hold_m_30["cells"]["Mac17,16:128k"]["workloads"],
                100.0,
                96.0,
                cand_arm_id="dcbox_b16_union_bf16",
            )
            ora_30 = _make_oracle_docs_for_cell(
                hold_m_30["cells"]["Mac17,16:128k"]["workloads"], kv_format="bf16"
            )
            ndl_30 = _make_needle_docs(
                "Mac17,16:128k",
                manifest_sha256=hold_m_30["manifest_sha256"],
                arm_id="dcbox_b16_union_bf16",
                kv_format="bf16",
            )

            # 1) Missing holdout_ledger_receipts -> FAIL_LEDGER_INTEGRITY!
            no_ledger = p2.evaluate_track2_holdout(
                manifest=hold_m_30,
                timing_tetrads_by_cell={"Mac17,16:128k": tets_30},
                oracle_docs_by_cell={"Mac17,16:128k": ora_30},
                needle_docs_by_cell={"Mac17,16:128k": ndl_30},
                holdout_ledger_receipts=None,
                dev_lock=lock_bf16,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=100,
            )
            self.assertEqual(no_ledger["verdict"], "FAIL_LEDGER_INTEGRITY")

            # 2) All-zero ledger_sha256 and tampered ledger_entries -> FAIL_LEDGER_INTEGRITY!
            good_ledger = _make_holdout_ledger_receipts(
                ["Mac17,16:128k"],
                holdout_manifest_sha256=hold_m_30["manifest_sha256"],
                dev_lock_sha256=lock_bf16["lock_sha256"],
                arm_id="dcbox_b16_union_bf16",
            )
            zero_ledger = copy.deepcopy(good_ledger)
            zero_ledger["Mac17,16:128k"]["ledger_sha256"] = "0" * 64
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_m_30,
                    timing_tetrads_by_cell={"Mac17,16:128k": tets_30},
                    oracle_docs_by_cell={"Mac17,16:128k": ora_30},
                    needle_docs_by_cell={"Mac17,16:128k": ndl_30},
                    holdout_ledger_receipts=zero_ledger,
                    dev_lock=lock_bf16,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    draws=100,
                )["verdict"],
                "FAIL_LEDGER_INTEGRITY",
            )
            tampered_ledger = copy.deepcopy(good_ledger)
            tampered_ledger["Mac17,16:128k"]["ledger_entries"].append(
                {"kind": "injected"}
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_m_30,
                    timing_tetrads_by_cell={"Mac17,16:128k": tets_30},
                    oracle_docs_by_cell={"Mac17,16:128k": ora_30},
                    needle_docs_by_cell={"Mac17,16:128k": ndl_30},
                    holdout_ledger_receipts=tampered_ledger,
                    dev_lock=lock_bf16,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    draws=100,
                )["verdict"],
                "FAIL_LEDGER_INTEGRITY",
            )

            # 3) BF16 winner vs stock_resident_int8 & off-manifest cell -> FAIL_MANIFEST_CONTAMINATION!
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_m_30,
                    timing_tetrads_by_cell={},
                    oracle_docs_by_cell={},
                    needle_docs_by_cell={},
                    dev_lock=lock_bf16,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    base_arm_id="stock_resident_int8",
                    draws=100,
                )["verdict"],
                "FAIL_MANIFEST_CONTAMINATION",
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_m_30,
                    timing_tetrads_by_cell={"Mac17,6:128k": []},
                    oracle_docs_by_cell={},
                    needle_docs_by_cell={},
                    dev_lock=lock_bf16,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    draws=100,
                )["verdict"],
                "FAIL_MANIFEST_CONTAMINATION",
            )

            # 4) 24 of 30 workloads -> HOLD_INCOMPLETE; noisy attempt -> THERMALLY_INCONCLUSIVE!
            ev_24_30 = p2.evaluate_timing_cell(
                tets_30[:24],
                base_arm=p2.ARM_CONFIGS["stock_resident_bf16"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_bf16"],
                alpha_adj=0.0125,
                workloads_by_id={
                    w["workload_id"]: w
                    for w in hold_m_30["cells"]["Mac17,16:128k"]["workloads"]
                },
                draws=100,
            )
            self.assertEqual(ev_24_30["status"], "HOLD_INCOMPLETE")

            noisy_tets = list(tets_30)
            noisy_att = p2.TetradAttempt(
                attempt_index=0,
                quiet=False,
                probe_errors=(),
                base_runs=noisy_tets[0].base_runs,
                cand_runs=noisy_tets[0].cand_runs,
                slot_windows=_quiet_slot_windows(noisy_tets[0].order, thermal_ok=False),
            )
            noisy_tets[0] = p2.TetradResult(
                workload_id=noisy_tets[0].workload_id,
                order=noisy_tets[0].order,
                base_runs=noisy_tets[0].base_runs,
                cand_runs=noisy_tets[0].cand_runs,
                thermally_inconclusive=False,
                attempts=(noisy_att,),
            )
            self.assertEqual(
                p2.evaluate_timing_cell(
                    noisy_tets,
                    base_arm=p2.ARM_CONFIGS["stock_resident_bf16"],
                    cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_bf16"],
                    alpha_adj=0.0125,
                    draws=100,
                )["status"],
                "THERMALLY_INCONCLUSIVE",
            )

            # 5) Coding exit_code = -9 (SIGKILL) and missing explicit crash field rejected!
            code_sig = _make_coding_receipts(
                24,
                manifest_sha256=hold_m_30["manifest_sha256"],
                arm_id="dcbox_b16_union_bf16",
                kv_format="bf16",
            )
            code_sig[0]["cand_verifier"]["exit_code"] = -9
            code_sig[0]["cand_pass"] = False
            self.assertEqual(
                p2.evaluate_coding_guardrail(code_sig)["status"], "HOLD_NO_GO"
            )
            code_missing = _make_coding_receipts(
                24,
                manifest_sha256=hold_m_30["manifest_sha256"],
                arm_id="dcbox_b16_union_bf16",
                kv_format="bf16",
            )
            code_missing[0].pop("cand_crash")
            self.assertEqual(
                p2.evaluate_coding_guardrail(code_missing)["status"], "FAIL"
            )

            # 6) Wrong-build resident capacity snapshot rejected & cross-context prefix sharing detected!
            cap_bad = _make_capacity_receipts(arm_id="dcbox_b16_union_bf16")
            cap_bad["4x256k"]["resident_in_overlap_status_snapshot"]["identity"][
                "cache"
            ]["build_id"] = CAND_BID
            self.assertEqual(
                p2.evaluate_capacity_cell(
                    cap_bad["4x256k"],
                    cell_kind="4x256k",
                    expected_arm_id="dcbox_b16_union_bf16",
                    expected_cand_build_id=CAND_BID,
                    expected_base_build_id=STOCK_BID,
                    expected_kv_format="bf16",
                )["status"],
                "FAIL",
            )

            shared_256 = list(hold_256)
            shared_256[0] = p2.RealCorpusDocument(
                document_id="shared_prefix_256",
                context_id="256k",
                tokens=hold_128[0].tokens[:32] + hold_256[0].tokens[32:],
                tokens_sha256="",
                prompt_text_sha256="unique_text_hash_256",
            )
            hold_shared = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=33,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128[:24], "256k": shared_256},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
            )
            self.assertTrue(
                len(p2.validate_no_cross_cell_prefix_sharing(hold_shared)) > 0
            )

    def test_end_to_end_2mac_promote_m5_m4_and_cli_pinned_holdout_assets(self) -> None:
        """Complete raw-receipt Holdout (with canonical ledger & full saturation) promotes 2-Mac M_2=5 & M_2=4; CLI pins Holdout assets."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=2000)
            hold_256 = _make_corpus_docs("hold", "256k", 24, 260_096, offset=5000)
            hold_512 = _make_corpus_docs("hold", "512k", 24, 522_240, offset=9000)

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16", "Mac17,6"),
                contexts=("128k", "256k"),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={
                    "128k": hold_128,
                    "256k": hold_256,
                    "512k": hold_512,
                },
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                include_512k_oracle=True,
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            dev_r = _make_raw_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(
                dev_m,
                dev_r,
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                draws=200,
            )

            mini_cells = ("Mac17,16:128k", "Mac17,16:256k")
            t_mini = {
                ck: _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 100.0, 96.0
                )
                for ck in mini_cells
            }
            o_mini = {
                ck: _make_oracle_docs_for_cell(hold_m["cells"][ck]["workloads"])
                for ck in mini_cells
            }
            n_mini = {
                ck: _make_needle_docs(ck, manifest_sha256=hold_m["manifest_sha256"])
                for ck in mini_cells
            }
            coding_ok = _make_coding_receipts(manifest_sha256=hold_m["manifest_sha256"])
            cap_ok = _make_capacity_receipts()
            srv_ok = _make_serving_raw_receipts()
            full_sat = _make_full_saturation_records(
                contexts=hold_m["saturation_grid"]["contexts"],
                seed=22,
                is_shuffled=False,
                is_winner=True,
            )
            mini_ledgers_no_sat = _make_holdout_ledger_receipts(
                mini_cells,
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                dev_lock_sha256=lock["lock_sha256"],
                timing_tetrads_by_cell=t_mini,
                oracle_docs_by_cell=o_mini,
                needle_docs_by_cell=n_mini,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
            )
            mini_ledgers = _make_holdout_ledger_receipts(
                mini_cells,
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                dev_lock_sha256=lock["lock_sha256"],
                timing_tetrads_by_cell=t_mini,
                oracle_docs_by_cell=o_mini,
                needle_docs_by_cell=n_mini,
                saturation_records=full_sat,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
            )

            # Missing Holdout saturation grid -> HOLD_INCOMPLETE.
            no_sat = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_mini,
                oracle_docs_by_cell=o_mini,
                needle_docs_by_cell=n_mini,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
                saturation_records=None,
                holdout_ledger_receipts=mini_ledgers_no_sat,
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(no_sat["verdict"], "HOLD_INCOMPLETE")

            # With full 4-context saturation + reconciled ledgers on Mac17,16 -> INCOMPLETE_PENDING_MAC17_6.
            mini_only = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_mini,
                oracle_docs_by_cell=o_mini,
                needle_docs_by_cell=n_mini,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
                saturation_records=full_sat,
                holdout_ledger_receipts=mini_ledgers,
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(mini_only["verdict"], "INCOMPLETE_PENDING_MAC17_6")

            # 2-Mac M_2 = 5 -> PROMOTE.
            max_5 = ("Mac17,6:128k", "Mac17,6:256k", "Mac17,6:512k")
            t_all = dict(t_mini)
            o_all = dict(o_mini)
            n_all = dict(n_mini)
            for ck in max_5:
                t_all[ck] = _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 120.0, 115.0
                )
                o_all[ck] = _make_oracle_docs_for_cell(hold_m["cells"][ck]["workloads"])
                n_all[ck] = _make_needle_docs(
                    ck, manifest_sha256=hold_m["manifest_sha256"]
                )
            all_ledgers_5 = _make_holdout_ledger_receipts(
                (*mini_cells, *max_5),
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                dev_lock_sha256=lock["lock_sha256"],
                timing_tetrads_by_cell=t_all,
                oracle_docs_by_cell=o_all,
                needle_docs_by_cell=n_all,
                saturation_records=full_sat,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
            )
            prom_5 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_all,
                oracle_docs_by_cell=o_all,
                needle_docs_by_cell=n_all,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
                saturation_records=full_sat,
                oracle_admission_probe=_make_oracle_admission_probe(admitted_512k=True),
                holdout_ledger_receipts=all_ledgers_5,
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(prom_5["verdict"], "PROMOTE", prom_5)
            self.assertEqual(prom_5["m_hypotheses"], 5)

            # 2-Mac M_2 = 4 (verified Mac17,6:512k refusal) -> PROMOTE.
            t_4 = {k: v for k, v in t_all.items() if k != "Mac17,6:512k"}
            o_4 = {k: v for k, v in o_all.items() if k != "Mac17,6:512k"}
            n_4 = {k: v for k, v in n_all.items() if k != "Mac17,6:512k"}
            all_ledgers_4 = {
                k: v for k, v in all_ledgers_5.items() if k != "Mac17,6:512k"
            }
            prom_4 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_4,
                oracle_docs_by_cell=o_4,
                needle_docs_by_cell=n_4,
                coding_task_receipts=coding_ok,
                capacity_receipts=cap_ok,
                serving_raw_receipts=srv_ok,
                saturation_records=full_sat,
                oracle_admission_probe=_make_oracle_admission_probe(
                    admitted_512k=False, refusal_verified=True
                ),
                holdout_ledger_receipts=all_ledgers_4,
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(prom_4["verdict"], "PROMOTE", prom_4)
            self.assertEqual(prom_4["m_hypotheses"], 4)

            # CLI `plan` pins coding_tasks, capacity_1m, capacity_4x256k, and serving_tree SHA-256s; tampering fails closed!
            coding_json = tmp / "coding_tasks.json"
            cap1m_json = tmp / "cap1m.json"
            cap4x_json = tmp / "cap4x.json"
            coding_json.write_text(
                json.dumps(
                    [{"task_id": "c0", "prompt_text": "hello", "max_output_tokens": 16}]
                ),
                encoding="utf-8",
            )
            cap1m_json.write_text(json.dumps([15] * 64), encoding="utf-8")
            cap4x_json.write_text(
                json.dumps([[15 + i] * 64 for i in range(4)]), encoding="utf-8"
            )
            planned_out = tmp / "planned_holdout.json"
            rc = p2.main(
                [
                    "plan",
                    "--split",
                    "holdout",
                    "--machines",
                    "Mac17,16",
                    "--contexts",
                    "128k",
                    "--workloads-per-cell",
                    "1",
                    "--stock-binary",
                    str(stock_bin),
                    "--candidate-binary",
                    str(cand_bin),
                    "--model-root",
                    str(model_root),
                    "--machine-id",
                    "Mac17,16",
                    "--coding-tasks",
                    str(coding_json),
                    "--capacity-1m",
                    str(cap1m_json),
                    "--capacity-4x256k",
                    str(cap4x_json),
                    "--serving-tree",
                    str(REPO_ROOT),
                    "--diagnostic",
                    "--out",
                    str(planned_out),
                ]
            )
            self.assertEqual(rc, 0)
            planned_m = p2.load_strict_json(planned_out)
            loaded_assets = p2.load_pinned_holdout_assets(planned_m)
            self.assertEqual(len(loaded_assets["coding_tasks"]), 1)
            self.assertIsInstance(
                loaded_assets["coding_tasks"][0].get("prompt_tokens"), list
            )
            self.assertGreater(
                len(loaded_assets["coding_tasks"][0]["prompt_tokens"]), 0
            )
            self.assertEqual(len(loaded_assets["capacity_1m_tokens"]), 64)
            self.assertEqual(len(loaded_assets["capacity_4x256k_vectors"]), 4)
            self.assertEqual(loaded_assets["serving_tree_root"], REPO_ROOT.resolve())

            # Mutating the pinned frozen coding_tasks asset after planning fails SHA-256 check!
            pinned_ct_path = Path(planned_m["holdout_assets"]["coding_tasks"]["path"])
            pinned_ct_path.write_text(
                json.dumps([{"task_id": "tampered"}]), encoding="utf-8"
            )
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.load_pinned_holdout_assets(planned_m)

    def test_real_status_golden_kv_mixed_admission_and_full_holdout_producers(
        self,
    ) -> None:
        """Golden status KV accounting, mixed-admission veto, and all run_holdout_suite producers."""
        golden = json.loads(STATUS_GOLDEN_PATH.read_text(encoding="utf-8"))
        res_kv = p2.extract_physical_global_kv_bytes(
            golden, arm=p2.ARM_CONFIGS["stock_resident_int8"]
        )
        self.assertEqual(res_kv["total_global_kv_bytes"], 524_288)
        dc_kv = p2.extract_physical_global_kv_bytes(
            golden, arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"]
        )
        self.assertEqual(
            dc_kv["total_global_kv_bytes"], 524_288 + 408_944_640 + 1_056_440_320
        )

        wls = [
            {
                "workload_id": f"w{i:02d}",
                "order": "ABBA",
                "prompt_tokens": 522_240,
                "max_output_tokens": 2_048,
                "tokens_sha256": f"h{i:02d}",
            }
            for i in range(24)
        ]
        tets_mixed = _make_tetrads_for_cell(wls, 100.0, 50.0)
        refused = p2.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="memory_capacity_admission",
            memory_capacity_receipt_verified=True,
            embedded_build_id_observed=STOCK_BID,
            runtime_build_id_observed=STOCK_BID,
        )
        t0 = tets_mixed[0]
        tets_mixed[0] = p2.TetradResult(
            workload_id=t0.workload_id,
            order=t0.order,
            base_runs=(t0.base_runs[0], refused),
            cand_runs=t0.cand_runs,
            attempts=(
                p2.TetradAttempt(
                    attempt_index=0,
                    quiet=True,
                    probe_errors=(),
                    base_runs=(t0.base_runs[0], refused),
                    cand_runs=t0.cand_runs,
                    slot_windows=t0.attempts[0].slot_windows,
                ),
            ),
        )
        self.assertEqual(
            p2.evaluate_timing_cell(
                tets_mixed,
                base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                alpha_adj=0.0125,
                allow_capacity_rescue=True,
                draws=100,
            )["status"],
            "BLOCKED_MIXED_BASELINE_ADMISSION",
        )
        self.assertEqual(
            p2.evaluate_timing_cell(
                tets_mixed,
                base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                alpha_adj=0.0125,
                allow_capacity_rescue=False,
                draws=100,
            )["status"],
            "BLOCKED_BASELINE_FAULT",
        )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                w0 = m_diag["cells"]["Mac17,16:128k"]["workloads"][0]
                toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(32)]
                diag_corpus[str(w0["document_id"])] = toks
                w0["prompt_tokens"] = 32
                w0["max_output_tokens"] = 12
                w0["tokens_sha256"] = p2.tokens_sha256(toks)
                w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                mc = (
                    int(cmd[cmd.index("--max-concurrent-requests") + 1])
                    if "--max-concurrent-requests" in cmd
                    else 1
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        max_concurrency=max(1, mc),
                        hold_concurrent_lanes=4 if mc == 4 else 0,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_r = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": "b" * 64,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )
            srv_receipts = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")
            bundle = p2.run_holdout_suite(
                holdout_manifest=hold_diag,
                dev_manifest=dev_diag,
                dev_receipts=dev_r,
                dev_lock=lock,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "hold_all",
                ledger_dir=tmp / "ledgers",
                corpus_tokens_by_doc=diag_corpus,
                coding_tasks=[
                    {"task_id": "t0", "prompt_text": "fix bug", "max_output_tokens": 12}
                ],
                capacity_1m_tokens=[15] * 32,
                capacity_4x256k_vectors=[[15 + i] * 32 for i in range(4)],
                serving_runner=lambda scen, _wrap, _od: srv_receipts[scen],
                verifier_runner=lambda _t, _txt: {
                    "exit_code": 0,
                    "timed_out": False,
                    "stdout_sha256": "b" * 64,
                    "wall_s": 0.1,
                },
                swap_bytes_provider=lambda: 0,
                tokenizer=codec,
                canonical_lock_root=tmp / "canon_all",
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            self.assertIn("Mac17,16:128k", bundle["timing_tetrads_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["oracle_docs_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["needle_docs_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["holdout_ledger_receipts"])
            self.assertTrue((tmp / "hold_all" / "holdout_results.json").is_file())
            self.assertTrue(len(bundle["saturation_records"]) > 0)
            self.assertEqual(len(bundle["coding_task_receipts"]), 1)
            self.assertIn("1m", bundle["capacity_receipts"])
            self.assertIn("4x256k", bundle["capacity_receipts"])
            self.assertEqual(
                bundle["capacity_receipts"]["4x256k"]["in_overlap_finished_lanes"], 0
            )
            self.assertEqual(
                set(bundle["serving_raw_receipts"]),
                set(p2.REQUIRED_SERVING_SCENARIOS),
            )
            self.assertIn("Mac17,16", bundle["oracle_admission_probe"])

    def test_command_invariants_verify_step_correspondence_and_preflight_fences(
        self,
    ) -> None:
        """Verify CLI flag invariants, 1-to-1 TokensEvent verify steps, build ID, conflict guard, and cleanup fence."""
        cmd = p2.build_native_command(
            "/opt/bin/splash",
            "/opt/models/muse",
            "dcbox_b16_union_int8",
            max_context=131_072,
        )
        self.assertEqual(cmd[cmd.index("--kv-dcbox") + 1], "16")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-mode") + 1], "union")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-far-boxes") + 1], "128")
        self.assertEqual(cmd[cmd.index("--verify-rows") + 1], "all")
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_b16_union_int8",
                kv_format_override="q4_gs32_zpf16",
            )
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_all_b16_int8",
                max_context=65_536,
            )
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_b16_union_int8",
                max_concurrent_requests=8,
            )

        if p2.git_commit_exists(REPO_ROOT, p2.CANDIDATE_PHASE2B_COMMIT):
            self.assertEqual(
                p2.compute_git_commit_build_id(REPO_ROOT, p2.CANDIDATE_PHASE2B_COMMIT),
                p2.CANDIDATE_PHASE2B_BUILD_ID,
            )

        processes = [
            (
                101,
                "/Library/Frameworks/Python.framework/Python",
                "/opt/home/My Repo - Dev/.venv/bin/python -mserver.server --port 8001",
            ),
            (
                102,
                "/opt/home/My Splash - Build/splash",
                "/opt/home/My Splash - Build/splash serve-native /m 1024 auto",
            ),
            (
                103,
                "/Library/Frameworks/Python.framework/Python",
                "/opt/home/My Repo/.venv/bin/ruff check .",
            ),
        ]
        self.assertEqual(
            len(p2.check_no_conflicting_splash_process_table(processes, {999})), 2
        )

        scratch = p2.create_owned_scratch_root()
        try:
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path("/tmp"), scratch)
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path.home(), scratch)

            def _factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        emit_delay_s=0.002,
                        verify_bursts=6,
                    ),
                    startup_timeout=10.0,
                )

            with p2.NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=_factory,
                expected_build_id=CAND_BID,
                skip_process_preflight=True,
            ) as sess:
                sample = sess.run_generation(
                    [10, 20, 30, 40],
                    20,
                    arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                    cache_salt="test-verify-steps",
                    expected_build_id=CAND_BID,
                )
                self.assertTrue(sample.ok)
                self.assertEqual(sample.verify_emit_burst_count, 6)
                self.assertIsNotNone(sample.verify_burst_emit_gap_p99_ms)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

    def test_dev_blocking_faults_vs_candidate_infeasibility_and_reforecast(
        self,
    ) -> None:
        """Blocking Dev faults across all 5 classes veto locking even with a passing rival; genuine infeasibility allows rival lock; non-candidate timing is skipped and reforecast is persisted."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            fake_idx = tmp / "dcbox-indexer"
            fake_idx.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            os.chmod(fake_idx, 0o700)
            idx_sha = p2.sha256_file(fake_idx)

            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=900)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)

            # 1) All 5 blocking fault classes on dcbox_b16_union_int8 MUST raise HOLD_INCOMPLETE_DEV_EVIDENCE
            #    even though dcbox_b32_union_int8 passed cleanly!
            for fault_class in (
                "conflict",
                "monitor",
                "artifact",
                "baseline",
                "thermal",
            ):
                bad_r = copy.deepcopy(good_r)
                if fault_class == "thermal":
                    bad_r["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:256k"][
                        "timing_tetrads"
                    ][0]["thermally_inconclusive"] = True
                elif fault_class == "baseline":
                    bad_r["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                        "timing_tetrads"
                    ][0]["base_runs"][0]["ok"] = False
                    bad_r["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                        "timing_tetrads"
                    ][0]["attempts"][0]["base_runs"][0]["ok"] = False
                else:
                    bad_r["arms"]["dcbox_b16_union_int8"] = {
                        "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                        "blocking_fault": True,
                        "fault_class": fault_class,
                        "failure_reasons": [f"injected {fault_class} fault"],
                    }
                with self.assertRaisesRegex(
                    ValueError,
                    "HOLD_INCOMPLETE_DEV_EVIDENCE",
                    msg=f"fault_class={fault_class} must block lock emission",
                ):
                    p2.evaluate_dev_screening(dev_m, bad_r, draws=200)

            # 2) Genuine candidate quality miss on B16 OR demonstrated candidate-only infeasibility
            #    (base_engine_succeeded=True, quiet=True, thermal_ok=True) lets B32 lock cleanly!
            qual_miss = copy.deepcopy(good_r)
            for doc in qual_miss["arms"]["dcbox_b16_union_int8"]["cells"][
                "Mac17,16:128k"
            ]["oracle_docs"]:
                doc["mean_kl"] = 0.25
                doc["top1_agreement"] = 0.70
            lock_q = p2.evaluate_dev_screening(dev_m, qual_miss, draws=200)
            self.assertEqual(lock_q["selected_arm_id"], "dcbox_b32_union_int8")

            cand_oom = copy.deepcopy(good_r)
            cand_oom["arms"]["dcbox_b16_union_int8"] = {
                "arm_status": "CANDIDATE_INFEASIBLE",
                "blocking_fault": False,
                "base_engine_succeeded": True,
                "quiet": True,
                "thermal_ok": True,
                "failure_reasons": ["candidate OOM under quiet baseline-healthy cell"],
            }
            lock_oom = p2.evaluate_dev_screening(dev_m, cand_oom, draws=200)
            self.assertEqual(lock_oom["selected_arm_id"], "dcbox_b32_union_int8")

            # 3) dcbox_indexer_binary_sha256 mismatch fails BOTH preflight_validate_run and evaluate_dev_screening!
            bad_idx_bin = tmp / "wrong_indexer"
            bad_idx_bin.write_text("#!/bin/sh\necho tampered\n", encoding="utf-8")
            os.chmod(bad_idx_bin, 0o700)
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.preflight_validate_run(
                    manifest=dev_m,
                    arms=("dcbox_b16_union_int8",),
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    corpus_tokens_by_doc={
                        d.document_id: d.tokens for d in (*dev_128, *dev_256)
                    },
                    hardware_model_provider=lambda: "Mac17,16",
                    indexer_binary=bad_idx_bin,
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                )
            bad_idx_r = copy.deepcopy(good_r)
            bad_idx_r["dcbox_score_gqa"]["indexer_binary_sha256"] = "1" * 64
            with self.assertRaisesRegex(ValueError, "indexer_binary_sha256"):
                p2.evaluate_dev_screening(dev_m, bad_idx_r, draws=200)

            # 4) run_dev_suite skips timing tetrads on non-candidate controls, persists timing_reforecast
            #    into both dev_receipts.json & dev_results.json, and NEVER swallows ConflictPreflightError!
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            w0 = dev_diag["cells"]["Mac17,16:128k"]["workloads"][0]
            toks = [10 + (j * 3) % 200 for j in range(32)]
            w0["prompt_tokens"] = 32
            w0["max_output_tokens"] = 12
            w0["tokens_sha256"] = p2.tokens_sha256(toks)
            w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_out = tmp / "dev_skip_timing"
            dev_run = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=dev_out,
                corpus_tokens_by_doc={w0["document_id"]: toks},
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": idx_sha,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            shuf_cell = dev_run["arms"]["dcbox_shuffled_b16_int8"]["cells"][
                "Mac17,16:128k"
            ]
            self.assertTrue(shuf_cell["timing_skipped_non_candidate"])
            self.assertEqual(shuf_cell["timing_tetrads"], [])
            cand_cell = dev_run["arms"]["dcbox_b16_union_int8"]["cells"][
                "Mac17,16:128k"
            ]
            self.assertFalse(cand_cell["timing_skipped_non_candidate"])
            self.assertEqual(len(cand_cell["timing_tetrads"]), 1)
            for fname in ("dev_receipts.json", "dev_results.json"):
                persisted = p2.load_strict_json(dev_out / fname)
                self.assertIn("timing_reforecast", persisted)
                self.assertIsNotNone(
                    persisted["timing_reforecast"]["measured_tetrad_sec_128k"]
                )

            # ConflictPreflightError during candidate arm execution MUST propagate (never swallowed)!
            def _conflict_factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                raise p2.ConflictPreflightError("simulated live splash conflict")

            conflict_out = tmp / "dev_conflict"
            with self.assertRaises(p2.ConflictPreflightError):
                p2.run_dev_suite(
                    dev_manifest=dev_diag,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=conflict_out,
                    corpus_tokens_by_doc={w0["document_id"]: toks},
                    arms=("dcbox_b16_union_int8",),
                    runtime_factory=_conflict_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    indexer_probe=lambda: {
                        "exit_code": 0,
                        "b16_ms": 0.4,
                        "b32_ms": 0.2,
                        "indexer_binary_sha256": idx_sha,
                        "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                            "metallib_sha256"
                        ],
                        "stdout_sha256": "a" * 64,
                    },
                    tokenizer=codec,
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                )
            ckpt_conflict = p2.load_strict_json(conflict_out / "dev_receipts.json")
            self.assertTrue(
                ckpt_conflict["arms"]["dcbox_b16_union_int8"]["blocking_fault"]
            )
            self.assertEqual(
                ckpt_conflict["arms"]["dcbox_b16_union_int8"]["fault_class"],
                "conflict",
            )

    def test_serving_load_multipart_status_files_via_meta_parts(self) -> None:
        """Multi-part `load` resolves per-part `<part>.status.jsonl` via `meta['parts']` with no top-level file, and fails closed if any part is missing or wrong-mode."""
        with tempfile.TemporaryDirectory() as tmp_str:
            run_dir = Path(tmp_str)
            arm = p2.ARM_CONFIGS["dcbox_b16_union_int8"]
            good_snap = _real_status_fixture(
                build_id=CAND_BID,
                dcbox_active=True,
                kv_format="int8",
                dcbox_mode="union",
                dcbox_far_boxes=128,
                decode_done_n=3,
            )
            parts = [
                {"label": "dcbox_load-n1"},
                {"label": "dcbox_load-n2"},
                {"label": "dcbox_load-n4"},
            ]
            meta = {"scenario": "load", "label": "dcbox_load", "parts": parts}
            for part in parts:
                p_file = run_dir / f"{part['label']}.status.jsonl"
                p_file.write_text(
                    json.dumps({"t": 1.0, "status": good_snap}) + "\n",
                    encoding="utf-8",
                )
            # Confirm NO top-level dcbox_load.status.jsonl exists!
            self.assertFalse((run_dir / "dcbox_load.status.jsonl").exists())

            by_part, flat = p2.load_serving_scenario_part_snapshots(
                run_dir, "dcbox_load", meta, scenario="load"
            )
            self.assertEqual(
                sorted(by_part.keys()),
                ["dcbox_load-n1", "dcbox_load-n2", "dcbox_load-n4"],
            )
            self.assertEqual(len(flat), 3)

            receipts = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")
            receipts["load"]["meta"] = meta
            receipts["load"]["status_snapshots_by_part"] = by_part
            receipts["load"]["status_snapshots"] = flat
            self.assertEqual(
                p2.evaluate_serving_gates(
                    receipts, locked_arm=arm, expected_cand_build_id=CAND_BID
                )["status"],
                "PASS",
            )

            # Corrupt dcbox_mode in ONLY dcbox_load-n4 -> evaluate_serving_gates fails closed!
            bad_snap = copy.deepcopy(good_snap)
            bad_snap["kv_spill"]["dcbox_mode"] = "all"
            (run_dir / "dcbox_load-n4.status.jsonl").write_text(
                json.dumps({"t": 1.0, "status": bad_snap}) + "\n",
                encoding="utf-8",
            )
            by_part_bad, flat_bad = p2.load_serving_scenario_part_snapshots(
                run_dir, "dcbox_load", meta, scenario="load"
            )
            receipts_bad = copy.deepcopy(receipts)
            receipts_bad["load"]["status_snapshots_by_part"] = by_part_bad
            receipts_bad["load"]["status_snapshots"] = flat_bad
            ev_bad = p2.evaluate_serving_gates(
                receipts_bad, locked_arm=arm, expected_cand_build_id=CAND_BID
            )
            self.assertEqual(ev_bad["status"], "FAIL")

            # Missing part file -> loader returns empty list for that part AND evaluator fails closed!
            (run_dir / "dcbox_load-n4.status.jsonl").unlink()
            by_part_missing, flat_missing = p2.load_serving_scenario_part_snapshots(
                run_dir, "dcbox_load", meta, scenario="load"
            )
            self.assertEqual(by_part_missing["dcbox_load-n4"], [])
            receipts_missing = copy.deepcopy(receipts)
            receipts_missing["load"]["status_snapshots_by_part"] = by_part_missing
            receipts_missing["load"]["status_snapshots"] = flat_missing
            self.assertEqual(
                p2.evaluate_serving_gates(
                    receipts_missing, locked_arm=arm, expected_cand_build_id=CAND_BID
                )["status"],
                "FAIL",
            )

    def test_canonical_lock_bound_output_dir_and_receipt_resume_verification(
        self,
    ) -> None:
        """Resume against a fresh output dir OR tampered completed receipt fails with HoldoutRecoveryMismatchError and 0 engine launches."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                w0 = m_diag["cells"]["Mac17,16:128k"]["workloads"][0]
                toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(32)]
                diag_corpus[str(w0["document_id"])] = toks
                w0["prompt_tokens"] = 32
                w0["max_output_tokens"] = 12
                w0["tokens_sha256"] = p2.tokens_sha256(toks)
                w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)
            launch_count = 0

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal launch_count
                launch_count += 1
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_r = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": "b" * 64,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )
            canon_dir = tmp / "canon"
            bound_out = tmp / "bound_out"
            with self.assertRaises(RuntimeError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=bound_out,
                    ledger_dir=tmp / "ledger_orig",
                    corpus_tokens_by_doc=diag_corpus,
                    coding_tasks=[
                        {"task_id": "t0", "prompt_text": "fix", "max_output_tokens": 8}
                    ],
                    verifier_runner=lambda _t, _txt: (_ for _ in ()).throw(
                        RuntimeError("crash in coding")
                    ),
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            ckpt = p2.load_strict_json(bound_out / "holdout_results.json")
            run_res_id = ckpt["run_reservation_id"]

            # 1) Passing --resume-reservation with a fresh --out-dir & fresh --ledger-dir MUST raise
            #    HoldoutRecoveryMismatchError with ZERO engine launches!
            launch_count = 0
            with self.assertRaises(p2.HoldoutRecoveryMismatchError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "fresh_out_dir",
                    ledger_dir=tmp / "fresh_ledger_dir",
                    corpus_tokens_by_doc=diag_corpus,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    resume_reservation_id=run_res_id,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                )
            self.assertEqual(launch_count, 0)

            # 2) Tampering with a completed timing receipt inside the bound out_dir MUST raise
            #    HoldoutRecoveryMismatchError with ZERO engine launches!
            timing_file = bound_out / "Mac17,16_128k_timing.json"
            t_data = p2.load_strict_json(timing_file)
            t_data["tetrads"][0]["repeats"] = 99
            p2.atomic_write_json(timing_file, t_data)
            launch_count = 0
            with self.assertRaises(p2.HoldoutRecoveryMismatchError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=bound_out,
                    ledger_dir=tmp / "ledger_orig",
                    corpus_tokens_by_doc=diag_corpus,
                    tokenizer=codec,
                    canonical_lock_root=canon_dir,
                    resume_reservation_id=run_res_id,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                )
            self.assertEqual(launch_count, 0)

    def test_holdout_per_item_ledger_interruption_serving_checkpoint_and_reconciliation(
        self,
    ) -> None:
        """Mid-tetrad crash skips interrupted workload on resume, per-scenario serving never re-runs finished scenarios, and evaluator rejects unreconciled/failed ledgers."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=2,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                for w_i, w in enumerate(m_diag["cells"]["Mac17,16:128k"]["workloads"]):
                    toks = [
                        10 + ((m_idx * 50 + w_i * 19 + j * 3) % 200) for j in range(32)
                    ]
                    diag_corpus[str(w["document_id"])] = toks
                    w["prompt_tokens"] = 32
                    w["max_output_tokens"] = 12
                    w["tokens_sha256"] = p2.tokens_sha256(toks)
                    w["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            def _base_factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_r = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_base_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": "b" * 64,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )

            # (a) Mid-tetrad crash on workload 0 -> resume skips workload 0, executes ONLY workload 1, preserves failed_error!
            canon_tet = tmp / "canon_tet"
            out_tet = tmp / "out_tet"
            tet_calls = 0

            def _crash_first_tetrad(
                cmd: Sequence[str], env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal tet_calls
                tet_calls += 1
                if tet_calls == 2:
                    raise p2.MonitorDrainError(
                        "simulated mid-tetrad crash on workload 0"
                    )
                return _base_factory(cmd, env)

            with self.assertRaisesRegex(
                p2.MonitorDrainError, "simulated mid-tetrad crash"
            ):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_tet,
                    ledger_dir=tmp / "ledger_tet",
                    corpus_tokens_by_doc=diag_corpus,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_tet,
                    runtime_factory=_crash_first_tetrad,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            ckpt_tet = p2.load_strict_json(out_tet / "holdout_results.json")
            self.assertIsNotNone(ckpt_tet["failed_error"])
            tet_resume_launches = 0

            def _counting_tet_resume(
                cmd: Sequence[str], env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal tet_resume_launches
                tet_resume_launches += 1
                return _base_factory(cmd, env)

            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_tet,
                    ledger_dir=tmp / "ledger_tet",
                    corpus_tokens_by_doc=diag_corpus,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_tet,
                    resume_reservation_id=ckpt_tet["run_reservation_id"],
                    runtime_factory=_counting_tet_resume,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            self.assertEqual(tet_resume_launches, 0)

            # (b) Mid-serving failure: churn succeeds & checkpoints, agent fails -> resume refuses relaunch (0 runs)!
            canon_srv = tmp / "canon_srv"
            out_srv = tmp / "out_srv"
            srv_receipts = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")
            seen_scenarios_run1: list[str] = []
            seen_scenarios_run2: list[str] = []

            def _srv_fail_agent(scen: str, _wrap: Path, _od: Path) -> dict[str, Any]:
                seen_scenarios_run1.append(scen)
                if scen == "agent":
                    raise RuntimeError("simulated serving agent crash")
                return copy.deepcopy(srv_receipts[scen])

            with self.assertRaisesRegex(RuntimeError, "simulated serving agent crash"):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_srv,
                    ledger_dir=tmp / "ledger_srv",
                    corpus_tokens_by_doc=diag_corpus,
                    serving_runner=_srv_fail_agent,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_srv,
                    runtime_factory=_base_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            self.assertEqual(seen_scenarios_run1, ["churn", "agent"])
            ckpt_srv = p2.load_strict_json(out_srv / "holdout_results.json")
            self.assertIn("churn", ckpt_srv["serving_raw_receipts"])
            self.assertNotIn("agent", ckpt_srv["serving_raw_receipts"])
            self.assertIsNotNone(ckpt_srv["failed_error"])

            def _srv_resume(scen: str, _wrap: Path, _od: Path) -> dict[str, Any]:
                seen_scenarios_run2.append(scen)
                return copy.deepcopy(srv_receipts[scen])

            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_srv,
                    ledger_dir=tmp / "ledger_srv",
                    corpus_tokens_by_doc=diag_corpus,
                    serving_runner=_srv_resume,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_srv,
                    resume_reservation_id=ckpt_srv["run_reservation_id"],
                    runtime_factory=_base_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            self.assertEqual(seen_scenarios_run2, [])

            # (c) Strict evaluator reconciliation: missing item_done, mismatched receipt_sha256,
            #     and stage_failure entries ALL return FAIL_LEDGER_RECONCILIATION!
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=2000)
            dev_c = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            hold_c = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_c["manifest_sha256"],
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            dev_rc = _make_raw_dev_receipts_passing(dev_c)
            lock_c = p2.evaluate_dev_screening(
                dev_c,
                dev_rc,
                holdout_manifest_sha256=hold_c["manifest_sha256"],
                draws=100,
            )
            t_c = {
                "Mac17,16:128k": _make_tetrads_for_cell(
                    hold_c["cells"]["Mac17,16:128k"]["workloads"], 100.0, 96.0
                )
            }
            o_c = {
                "Mac17,16:128k": _make_oracle_docs_for_cell(
                    hold_c["cells"]["Mac17,16:128k"]["workloads"]
                )
            }
            n_c = {
                "Mac17,16:128k": _make_needle_docs(
                    "Mac17,16:128k", manifest_sha256=hold_c["manifest_sha256"]
                )
            }
            sat_c = _make_full_saturation_records(
                contexts=hold_c["saturation_grid"]["contexts"], seed=22
            )
            base_led = _make_holdout_ledger_receipts(
                ["Mac17,16:128k"],
                holdout_manifest_sha256=hold_c["manifest_sha256"],
                dev_lock_sha256=lock_c["lock_sha256"],
                timing_tetrads_by_cell=t_c,
                oracle_docs_by_cell=o_c,
                needle_docs_by_cell=n_c,
                saturation_records=sat_c,
            )

            # Mutate receipt_sha256 on first item_done (and recompute ledger_sha256) -> FAIL_LEDGER_RECONCILIATION.
            bad_sha_led = copy.deepcopy(base_led)
            for e in bad_sha_led["Mac17,16:128k"]["ledger_entries"]:
                if e.get("kind") == "item_done":
                    e["receipt_sha256"] = "f" * 64
                    break
            bad_sha_led["Mac17,16:128k"]["ledger_sha256"] = (
                p2.canonical_ledger_entries_sha256(
                    bad_sha_led["Mac17,16:128k"]["ledger_entries"]
                )
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_c,
                    timing_tetrads_by_cell=t_c,
                    oracle_docs_by_cell=o_c,
                    needle_docs_by_cell=n_c,
                    saturation_records=sat_c,
                    holdout_ledger_receipts=bad_sha_led,
                    dev_lock=lock_c,
                    dev_manifest=dev_c,
                    dev_receipts=dev_rc,
                    draws=100,
                )["verdict"],
                "FAIL_LEDGER_RECONCILIATION",
            )

            # Append stage_failure entry (and recompute ledger_sha256) -> FAIL_LEDGER_RECONCILIATION.
            stage_fail_led = copy.deepcopy(base_led)
            stage_fail_led["Mac17,16:128k"]["ledger_entries"].append(
                {"kind": "stage_failure", "stage": "coding", "error": "boom"}
            )
            stage_fail_led["Mac17,16:128k"]["attempt_count"] += 1
            stage_fail_led["Mac17,16:128k"]["ledger_sha256"] = (
                p2.canonical_ledger_entries_sha256(
                    stage_fail_led["Mac17,16:128k"]["ledger_entries"]
                )
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_c,
                    timing_tetrads_by_cell=t_c,
                    oracle_docs_by_cell=o_c,
                    needle_docs_by_cell=n_c,
                    saturation_records=sat_c,
                    holdout_ledger_receipts=stage_fail_led,
                    dev_lock=lock_c,
                    dev_manifest=dev_c,
                    dev_receipts=dev_rc,
                    draws=100,
                )["verdict"],
                "FAIL_LEDGER_RECONCILIATION",
            )

            # Orphaned item_start (abrupt kill mid-item without item_done/item_failure) -> FAIL_LEDGER_RECONCILIATION.
            orphan_led = copy.deepcopy(base_led)
            orphan_led["Mac17,16:128k"]["ledger_entries"].append(
                {
                    "kind": "item_start",
                    "stage": "coding",
                    "item_id": "code_orphan_00",
                    "attempt_idx": 0,
                }
            )
            orphan_led["Mac17,16:128k"]["attempt_count"] += 1
            orphan_led["Mac17,16:128k"]["ledger_sha256"] = (
                p2.canonical_ledger_entries_sha256(
                    orphan_led["Mac17,16:128k"]["ledger_entries"]
                )
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=hold_c,
                    timing_tetrads_by_cell=t_c,
                    oracle_docs_by_cell=o_c,
                    needle_docs_by_cell=n_c,
                    saturation_records=sat_c,
                    holdout_ledger_receipts=orphan_led,
                    dev_lock=lock_c,
                    dev_manifest=dev_c,
                    dev_receipts=dev_rc,
                    draws=100,
                )["verdict"],
                "FAIL_LEDGER_RECONCILIATION",
            )

    def test_confirmatory_holdout_mandatory_asset_pins_and_unpinned_override_rejection(
        self,
    ) -> None:
        """Confirmatory Holdout rejects missing holdout_assets pins, malformed asset payloads, and unpinned CLI overrides before reserving locks."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=2000)

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            # 1) Confirmatory Holdout manifest with NO holdout_assets fails preflight AND evaluate_track2_holdout!
            unpinned_hold = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                holdout_assets=None,
            )
            dev_r = _make_raw_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(
                dev_m,
                dev_r,
                holdout_manifest_sha256=unpinned_hold["manifest_sha256"],
                draws=100,
            )
            self.assertEqual(
                p2.evaluate_track2_holdout(
                    manifest=unpinned_hold,
                    timing_tetrads_by_cell={},
                    oracle_docs_by_cell={},
                    needle_docs_by_cell={},
                    dev_lock=lock,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    draws=100,
                )["verdict"],
                "FAIL_MANIFEST_CONTAMINATION",
            )
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.preflight_validate_run(
                    manifest=unpinned_hold,
                    arms=("dcbox_b16_union_int8",),
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    corpus_tokens_by_doc={d.document_id: d.tokens for d in hold_128},
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                )

            # 2) Payload validators enforce exact schemas and disjointness.
            self.assertTrue(
                len(p2.validate_coding_tasks_payload([], diagnostic=False)) > 0
            )
            bad_24_short = [
                {
                    "task_id": f"c_{i:02d}",
                    "prompt_tokens": 100,
                    "max_output_tokens": 2048,
                    "expected_substring": "ok",
                }
                for i in range(24)
            ]
            self.assertTrue(
                any(
                    "prompt_tokens" in e
                    for e in p2.validate_coding_tasks_payload(
                        bad_24_short, diagnostic=False
                    )
                )
            )
            good_24 = [
                {
                    "task_id": f"c_{i:02d}",
                    "prompt_tokens": [100 + i + (j % 50) for j in range(65_536)],
                    "max_output_tokens": 2048,
                    "verifier_cmd": [sys.executable, "-c", "print('ok')"],
                }
                for i in range(24)
            ]
            self.assertEqual(
                p2.validate_coding_tasks_payload(good_24, diagnostic=False), []
            )
            dup_24 = copy.deepcopy(good_24)
            dup_24[1]["task_id"] = dup_24[0]["task_id"]
            self.assertTrue(
                len(p2.validate_coding_tasks_payload(dup_24, diagnostic=False)) > 0
            )

            # Capacity asset validators & disjoint generator (diagnostic mode for fast unit test).
            forbidden = {
                w["first_page_sha256"]
                for w in dev_m["cells"]["Mac17,16:128k"]["workloads"]
            }
            p1m, p4x = p2.generate_pinned_capacity_assets(
                tmp / "cap_assets",
                seed=99,
                forbidden_first_pages=forbidden,
                diagnostic=True,
            )
            self.assertEqual(
                p2.validate_capacity_1m_payload(
                    p2.load_strict_json(p1m), diagnostic=True
                ),
                [],
            )
            self.assertEqual(
                p2.validate_capacity_4x256k_payload(
                    p2.load_strict_json(p4x),
                    forbidden_first_pages=forbidden,
                    diagnostic=True,
                ),
                [],
            )
            self.assertTrue(
                len(p2.validate_capacity_1m_payload([10] * 100, diagnostic=False)) > 0
            )
            colliding_4x = [list(dev_128[0].tokens[:64]) for _ in range(4)]
            self.assertTrue(
                len(
                    p2.validate_capacity_4x256k_payload(
                        colliding_4x,
                        forbidden_first_pages=forbidden,
                        diagnostic=True,
                    )
                )
                > 0
            )

            # 3) Unpinned / mismatched CLI override path on a pinned manifest fails verify_holdout_asset_pins!
            coding_ok_path = tmp / "coding_pinned.json"
            coding_other_path = tmp / "coding_override.json"
            coding_ok_path.write_text(json.dumps(good_24), encoding="utf-8")
            coding_other_path.write_text(
                json.dumps(
                    [
                        {**t, "verifier_cmd": [sys.executable, "-c", "print('other')"]}
                        for t in good_24
                    ]
                ),
                encoding="utf-8",
            )
            pinned_assets = _make_holdout_asset_pins_schema()
            pinned_assets["coding_tasks"] = {
                "path": str(coding_ok_path),
                "sha256": p2.sha256_file(coding_ok_path),
                "task_count": 24,
            }
            pinned_hold = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                holdout_assets=pinned_assets,
            )
            errs = p2.verify_holdout_asset_pins(
                pinned_hold,
                coding_tasks_path=coding_other_path,
                require_complete=False,
            )
            self.assertTrue(any("sha256 mismatch" in e.lower() for e in errs), errs)

    def test_four_context_saturation_dense_resident_placement_and_positive_control_floor(
        self,
    ) -> None:
        """Dev pins {128k,256k} and Holdout pins {128k,256k,512k,1m}; dense_resident plants facts inside [64,2048); degenerate 0.0 fails closed; 512k/1m rescue supported."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=2000)

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=7,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=8,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            self.assertEqual(
                tuple(dev_m["saturation_grid"]["contexts"]), ("128k", "256k")
            )
            self.assertEqual(
                tuple(hold_m["saturation_grid"]["contexts"]),
                ("128k", "256k", "512k", "1m"),
            )

            # Verify 1m N=768 fits strictly within MAX_LOGICAL_TOKENS = 1,048,576!
            plan_1m = p2.build_saturation_plan(context_id="1m", seed=12)
            case_1m_768 = next(
                it
                for it in plan_1m
                if it["control_kind"] == "cold_saturation"
                and it["placement"] == "dispersed"
                and int(it["n_facts"]) == 768
            )
            out_768 = p2.saturation_output_budget(768, diagnostic=False)
            pt_1m_768 = min(
                p2.CONTEXT_BUDGETS["1m"][0], p2.MAX_LOGICAL_TOKENS - out_768
            )
            self.assertEqual(pt_1m_768, 1_036_288)
            self.assertLessEqual(pt_1m_768 + out_768, p2.MAX_LOGICAL_TOKENS)
            self.assertLess(
                max(int(f["offset"]) for f in case_1m_768["facts"]),
                pt_1m_768 - 2_048,
            )

            # Verify dense_resident_control plants ALL N_dense in (8, 32) facts strictly inside [64, 2048)
            # while padding the prompt to the full 128K context length!
            codec = p2.DeterministicReversibleCodec(token_offset=1000, vocab_size=4096)
            plan_128 = p2.build_saturation_plan(context_id="128k", seed=12)
            dense_items = [
                it for it in plan_128 if it["control_kind"] == "dense_resident_control"
            ]
            self.assertEqual(sorted(int(it["n_facts"]) for it in dense_items), [8, 32])
            for dit in dense_items:
                toks, emap, meta = p2.build_saturation_prompt_tokens(
                    dit,
                    tokenizer=codec,
                    target_prompt_tokens=p2.CONTEXT_BUDGETS["128k"][0],
                    diagnostic=False,
                )
                self.assertEqual(len(toks), p2.CONTEXT_BUDGETS["128k"][0])
                self.assertEqual(len(emap), int(dit["n_facts"]))
                self.assertEqual(len(meta["actual_fact_offsets"]), int(dit["n_facts"]))
                self.assertGreaterEqual(min(meta["actual_fact_offsets"]), 64)
                self.assertLess(max(meta["actual_fact_offsets"]), 2_048)

            # Degenerate positive controls -> FAIL_DEGENERATE_POSITIVE_CONTROL!
            good_sat = _make_full_saturation_records(
                contexts=("128k", "256k", "512k", "1m"), seed=8
            )
            ev_good = p2.evaluate_saturation_curve(
                good_sat,
                k_far_boxes=128,
                expected_case_ids=hold_m["saturation_grid"]["case_ids"],
                require_complete_grid=True,
                stock_admission_by_context={
                    "512k": {
                        "admitted": False,
                        "memory_governor_refusal_verified": True,
                    },
                    "1m": {
                        "admitted": False,
                        "memory_governor_refusal_verified": True,
                    },
                },
                draws=100,
            )
            self.assertEqual(ev_good["status"], "COMPLETE")
            self.assertEqual(ev_good["capacity_rescue_contexts"], ["1m", "512k"])

            # Fail when dense_resident_control drops below 0.75.
            bad_dense = copy.deepcopy(good_sat)
            for rec in bad_dense:
                if rec["control_kind"] == "dense_resident_control":
                    rec["tp"] = 0
                    rec["fn"] = rec["n_facts"]
            self.assertEqual(
                p2.evaluate_saturation_curve(bad_dense, k_far_boxes=128, draws=100)[
                    "status"
                ],
                "FAIL_DEGENERATE_POSITIVE_CONTROL",
            )

            # Fail when hot_positive_control drops below 0.75.
            bad_hot = copy.deepcopy(good_sat)
            for rec in bad_hot:
                if rec["control_kind"] == "hot_positive_control":
                    rec["tp"] = 0
                    rec["fn"] = rec["n_facts"]
            self.assertEqual(
                p2.evaluate_saturation_curve(bad_hot, k_far_boxes=128, draws=100)[
                    "status"
                ],
                "FAIL_DEGENERATE_POSITIVE_CONTROL",
            )

            # Fail when N_cold == 8 recall is 0.0 (degenerate harness).
            bad_n8 = copy.deepcopy(good_sat)
            for rec in bad_n8:
                if rec["control_kind"] == "cold_saturation" and rec["n_facts"] == 8:
                    rec["tp"] = 0
                    rec["fn"] = 8
            self.assertEqual(
                p2.evaluate_saturation_curve(bad_n8, k_far_boxes=128, draws=100)[
                    "status"
                ],
                "FAIL_DEGENERATE_POSITIVE_CONTROL",
            )

    def test_dev_screening_planned_completeness_precedence_and_saturation_faults(
        self,
    ) -> None:
        """Hot/noisy candidate timeout, infra probe faults, missing planned candidate, saturation infra/thermal faults, and missing indexer SHA all veto locking even with a passing rival."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            idx_sha = p2.sha256_file(cand_bin.parent / "tests" / "dcbox-indexer")
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=900)

            # 0) Confirmatory Dev manifest without dcbox_indexer_binary_sha256 fails upfront!
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.build_frozen_split_manifest(
                    split="dev",
                    machines=("Mac17,16",),
                    contexts=("128k", "256k"),
                    seed=5,
                    workload_source="real_corpus",
                    corpus_by_context={"128k": dev_128, "256k": dev_256},
                    arm_artifacts=arm_artifacts,
                    planned_arms=(
                        "dcbox_b16_union_int8",
                        "dcbox_b32_union_int8",
                        "dcbox_shuffled_b16_int8",
                    ),
                    dcbox_indexer_binary_sha256=None,
                )

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)

            # Tampering manifest to remove dcbox_indexer_binary_sha256 (even if re-hashed)
            # MUST fail BOTH preflight_validate_run AND evaluate_dev_screening!
            m_no_idx = copy.deepcopy(dev_m)
            m_no_idx["dcbox_indexer_binary_sha256"] = ""
            m_no_idx["manifest_sha256"] = p2.canonical_manifest_sha256(m_no_idx)
            r_no_idx = copy.deepcopy(good_r)
            r_no_idx["dev_manifest_sha256"] = m_no_idx["manifest_sha256"]
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.preflight_validate_run(
                    manifest=m_no_idx,
                    arms=("dcbox_b16_union_int8",),
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    corpus_tokens_by_doc={
                        d.document_id: d.tokens for d in (*dev_128, *dev_256)
                    },
                    hardware_model_provider=lambda: "Mac17,16",
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(m_no_idx, r_no_idx, draws=100)

            # 1) Hot/noisy candidate timeout on B16 (while B32 passes cleanly) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            hot_timeout = copy.deepcopy(good_r)
            tet0 = hot_timeout["arms"]["dcbox_b16_union_int8"]["cells"][
                "Mac17,16:128k"
            ]["timing_tetrads"][0]
            tet0["cand_runs"][0]["ok"] = False
            tet0["cand_runs"][0]["failure_kind"] = "timeout"
            tet0["attempts"][0]["cand_runs"][0]["ok"] = False
            tet0["attempts"][0]["cand_runs"][0]["failure_kind"] = "timeout"
            tet0["attempts"][0]["quiet"] = False
            tet0["attempts"][0]["slot_windows"][1]["thermal_ok"] = False
            tet0["attempts"][0]["slot_windows"][1]["quiet"] = False
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, hot_timeout, draws=100)

            # 2) status_timeout_before on B16 (while B32 passes cleanly) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            status_to = copy.deepcopy(good_r)
            tet_s = status_to["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ][0]
            tet_s["cand_runs"][0]["ok"] = False
            tet_s["cand_runs"][0]["failure_kind"] = "status_timeout_before"
            tet_s["attempts"][0]["cand_runs"][0]["ok"] = False
            tet_s["attempts"][0]["cand_runs"][0]["failure_kind"] = (
                "status_timeout_before"
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, status_to, draws=100)

            # 3) engine_restarted_before_request on B16 (while B32 passes cleanly) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            eng_rst = copy.deepcopy(good_r)
            tet_r = eng_rst["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ][0]
            tet_r["cand_runs"][0]["ok"] = False
            tet_r["cand_runs"][0]["failure_kind"] = "engine_restarted_before_request"
            tet_r["attempts"][0]["cand_runs"][0]["ok"] = False
            tet_r["attempts"][0]["cand_runs"][0]["failure_kind"] = (
                "engine_restarted_before_request"
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, eng_rst, draws=100)

            # 4) Missing planned candidate arm B16 from dev_results (while B32 passes) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            missing_b16 = copy.deepcopy(good_r)
            missing_b16["arms"].pop("dcbox_b16_union_int8")
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, missing_b16, draws=100)

            # 5) Saturation infra_fault and noisy saturation timeout on B16 -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            sat_infra = copy.deepcopy(good_r)
            sat_infra["arms"]["dcbox_b16_union_int8"]["saturation_records"][0].update(
                {
                    "ok": False,
                    "failure_kind": "status_timeout_before",
                    "infra_fault": "status_timeout_before",
                    "quiet": True,
                    "thermal_ok": True,
                }
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, sat_infra, draws=100)

            sat_noisy = copy.deepcopy(good_r)
            sat_noisy["arms"]["dcbox_b16_union_int8"]["saturation_records"][0].update(
                {
                    "ok": False,
                    "failure_kind": "timeout",
                    "infra_fault": None,
                    "quiet": False,
                    "thermal_ok": False,
                }
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, sat_noisy, draws=100)

            # 6) Genuine measured quiet, thermally valid, infra-free saturation candidate failure lets B32 lock!
            sat_cand_fail = copy.deepcopy(good_r)
            sat_cand_fail["arms"]["dcbox_b16_union_int8"]["saturation_records"][
                0
            ].update(
                {
                    "ok": False,
                    "failure_kind": "candidate_oom",
                    "infra_fault": None,
                    "quiet": True,
                    "thermal_ok": True,
                    "env_summary": {
                        "sample_count": 2,
                        "probe_error_count": 0,
                        "quiet": True,
                        "thermal_ok": True,
                    },
                    "base_engine_succeeded": True,
                }
            )
            lock_b32 = p2.evaluate_dev_screening(dev_m, sat_cand_fail, draws=100)
            self.assertEqual(lock_b32["selected_arm_id"], "dcbox_b32_union_int8")

    def test_non_candidate_controls_without_acceptance_and_sensitivity_gates(
        self,
    ) -> None:
        """Shuffled control without timing/acceptance_drop_pp and low KL (0.012) never triggers MISSING_REQUIRED_CONTROLS; passes when cold sat fails and raises HOLD_NEGATIVE_CONTROL_PASSED if both pass."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=900)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            r_low_kl = _make_raw_dev_receipts_passing(dev_m)
            # Remove timing_tetrads and acceptance rates from Shuffled AND give it low KL = 0.012!
            shuf = r_low_kl["arms"]["dcbox_shuffled_b16_int8"]
            for ck, cdata in shuf["cells"].items():
                cdata["timing_tetrads"] = []
                cdata["timing_skipped_non_candidate"] = True
                for doc in cdata["oracle_docs"]:
                    doc.pop("base_acceptance_rate", None)
                    doc.pop("cand_acceptance_rate", None)
                    doc["mean_kl"] = 0.012
                    doc["doc_p99_kl"] = 0.05
                    doc["mean_dnll"] = 0.002
                    doc["top1_agreement"] = 0.985

            # Shuffled still fails cold saturation (~0.20 recall), so negative control check succeeds
            # WITHOUT raising MISSING_REQUIRED_CONTROLS, and B16 locks cleanly!
            lock_ok = p2.evaluate_dev_screening(dev_m, r_low_kl, draws=100)
            self.assertEqual(lock_ok["selected_arm_id"], "dcbox_b16_union_int8")

            # If Shuffled ALSO passes cold saturation (1.0 recall) AND low-KL oracle -> HOLD_NEGATIVE_CONTROL_PASSED!
            r_bad_neg = copy.deepcopy(r_low_kl)
            for srec in r_bad_neg["arms"]["dcbox_shuffled_b16_int8"][
                "saturation_records"
            ]:
                if srec["control_kind"] == "cold_saturation":
                    srec["tp"] = srec["n_facts"]
                    srec["fn"] = 0
            with self.assertRaisesRegex(ValueError, "HOLD_NEGATIVE_CONTROL_PASSED"):
                p2.evaluate_dev_screening(dev_m, r_bad_neg, draws=100)

            # Raw All-Selected positive control without timing/acceptance passes when KL <= 1e-3, top1 >= 0.999
            # and raises HOLD_POSITIVE_CONTROL_FAILED when KL degrades.
            r_all_ok = copy.deepcopy(r_low_kl)
            all_ctrl = copy.deepcopy(r_low_kl["arms"]["dcbox_b16_union_int8"])
            for cdata in all_ctrl["cells"].values():
                cdata["timing_tetrads"] = []
                for doc in cdata["oracle_docs"]:
                    doc.pop("base_acceptance_rate", None)
                    doc.pop("cand_acceptance_rate", None)
                    doc["mean_kl"] = 0.0002
                    doc["top1_agreement"] = 0.9995
            r_all_ok["arms"]["dcbox_all_b16_int8"] = all_ctrl
            self.assertEqual(
                p2.evaluate_dev_screening(dev_m, r_all_ok, draws=100)[
                    "selected_arm_id"
                ],
                "dcbox_b16_union_int8",
            )

    def test_coding_tasks_real_tokens_verifier_whitelist_baseline_floor_and_4x256k_bounds(
        self,
    ) -> None:
        """Rejects fake prompt_token_count, duplicate coding prompts, verifier_module, 0/24 baseline coding pass, 205K 4x256k lanes, and 250K+1K 4x256k lanes."""
        self.assertEqual(p2.CODING_DEFAULT_MAX_OUTPUT_TOKENS, 2_048)

        base_good_24 = [
            {
                "task_id": f"task_{i:02d}",
                "prompt_tokens": [500 + i * 7 + (j % 97) for j in range(65_536)],
                "prompt_token_count": 65_536,
                "max_output_tokens": 2_048,
                "verifier_cmd": [sys.executable, "-c", "print('pass')"],
            }
            for i in range(24)
        ]
        self.assertEqual(
            p2.validate_coding_tasks_payload(base_good_24, diagnostic=False), []
        )

        # 1) 20-token prompt claiming prompt_token_count=100_000 MUST be rejected!
        fake_len = copy.deepcopy(base_good_24)
        fake_len[0]["prompt_tokens"] = list(range(10, 30))
        fake_len[0]["prompt_token_count"] = 100_000
        errs_fake = p2.validate_coding_tasks_payload(fake_len, diagnostic=False)
        self.assertTrue(any("prompt_token_count" in e for e in errs_fake), errs_fake)

        # 2) Duplicate coding prompts (same prompt_tokens / first_page_sha256) MUST be rejected!
        dup_prompt = copy.deepcopy(base_good_24)
        dup_prompt[1]["prompt_tokens"] = list(dup_prompt[0]["prompt_tokens"])
        errs_dup = p2.validate_coding_tasks_payload(dup_prompt, diagnostic=False)
        self.assertTrue(any("duplicates" in e for e in errs_dup), errs_dup)

        # 3) Unsupported verifier_module field MUST be rejected!
        bad_ver = copy.deepcopy(base_good_24)
        bad_ver[0].pop("verifier_cmd")
        bad_ver[0]["verifier_module"] = "some.ignored.module"
        errs_ver = p2.validate_coding_tasks_payload(bad_ver, diagnostic=False)
        self.assertTrue(
            any("unsupported verifier field" in e for e in errs_ver), errs_ver
        )

        # 4) Degenerate 0/24 vs 0/24 coding baseline pass -> HOLD_DEGENERATE_CODING_BASELINE!
        zero_coding = _make_coding_receipts(24)
        for rec in zero_coding:
            rec["base_pass"] = False
            rec["cand_pass"] = False
            rec["base_verifier"]["exit_code"] = 1
            rec["cand_verifier"]["exit_code"] = 1
        ev_zero = p2.evaluate_coding_guardrail(zero_coding)
        self.assertEqual(ev_zero["status"], "HOLD_DEGENERATE_CODING_BASELINE")
        self.assertFalse(ev_zero["pass"])

        # 5) 205,000-token 4x256k lane rejected (< 240,000)!
        lanes_205k = [
            [100 + lane * 13 + (j % 41) for j in range(205_000)] for lane in range(4)
        ]
        errs_205 = p2.validate_capacity_4x256k_payload(
            {"vectors": lanes_205k, "max_output_tokens": 20_480}, diagnostic=False
        )
        self.assertTrue(any("240000" in e for e in errs_205), errs_205)

        # 6) 250,000-token + 1,000 declared max_output_tokens 4x256k lane rejected!
        lanes_250k = [
            [200 + lane * 17 + (j % 43) for j in range(250_000)] for lane in range(4)
        ]
        errs_250 = p2.validate_capacity_4x256k_payload(
            {"vectors": lanes_250k, "max_output_tokens": 1_000}, diagnostic=False
        )
        self.assertTrue(
            any("max_output_tokens" in e for e in errs_250)
            and any("241664" in e for e in errs_250),
            errs_250,
        )

        # Valid 241,664-token + 20,480 output 4x256k payload passes!
        lanes_ok = [
            [300 + lane * 19 + (j % 47) for j in range(241_664)] for lane in range(4)
        ]
        self.assertEqual(
            p2.validate_capacity_4x256k_payload(
                {"vectors": lanes_ok, "max_output_tokens": 20_480}, diagnostic=False
            ),
            [],
        )

    def test_timing_reforecast_four_slot_priors_resumed_subtraction_and_initial_checkpoint_pause(
        self,
    ) -> None:
        """Verifies 328/540s tetrad priors, resumed tetrad subtraction, immediate reservation checkpoint, and clean between-item pause vs mid-item failure."""
        self.assertEqual(p2.CONSERVATIVE_TETRAD_SEC_128K, 328.0)
        self.assertEqual(p2.CONSERVATIVE_TETRAD_SEC_256K, 540.0)

        # Verify exact 4-slot timing projections (4 cands x 12, 8 cands x 12, 1 Holdout arm x 24).
        f_4 = p2.compute_timing_reforecast({}, {"128k": 48, "256k": 48})
        self.assertAlmostEqual(
            f_4["projected_remaining_timing_hours"],
            (48 * 328.0 + 48 * 540.0) / 3600.0,
            places=3,
        )
        f_8 = p2.compute_timing_reforecast({}, {"128k": 96, "256k": 96})
        self.assertAlmostEqual(
            f_8["projected_remaining_timing_hours"],
            (96 * 328.0 + 96 * 540.0) / 3600.0,
            places=3,
        )
        f_h = p2.compute_timing_reforecast({}, {"128k": 24, "256k": 24})
        self.assertAlmostEqual(
            f_h["projected_remaining_timing_hours"],
            (24 * 328.0 + 24 * 540.0) / 3600.0,
            places=3,
        )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)

            # 1) Immediate initial checkpoint creation inside _reserve_or_resume_holdout_cell!
            out_init = tmp / "hold_init"
            canon_init = tmp / "canon_init"
            p2._reserve_or_resume_holdout_cell(
                tmp / "ledger_init",
                out_dir=out_init,
                holdout_manifest_sha256="a" * 64,
                dev_lock_sha256="b" * 64,
                machine_id="Mac17,16",
                cell_id="Mac17,16:128k",
                arm_id="dcbox_b16_union_int8",
                canonical_lock_root=canon_init,
                resume_reservation_id=None,
                has_existing_run_reservation=False,
            )
            ckpt_init_path = out_init / "holdout_results.json"
            self.assertTrue(ckpt_init_path.is_file())
            ckpt_init = p2.load_strict_json(ckpt_init_path)
            self.assertEqual(ckpt_init["stage"], "reserved")
            self.assertIsNone(ckpt_init["failed_error"])

            # 2) Resumed tetrad subtraction in run_dev_suite(..., resume=True) + clean between-item Holdout pause!
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=2,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                for w_i, w in enumerate(m_diag["cells"]["Mac17,16:128k"]["workloads"]):
                    toks = [
                        10 + ((m_idx * 50 + w_i * 19 + j * 3) % 200) for j in range(32)
                    ]
                    diag_corpus[str(w["document_id"])] = toks
                    w["prompt_tokens"] = 32
                    w["max_output_tokens"] = 12
                    w["tokens_sha256"] = p2.tokens_sha256(toks)
                    w["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            dev_out = tmp / "dev_resume_test"
            dev_r1 = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=dev_out,
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": DEFAULT_INDEXER_SHA,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            self.assertEqual(dev_r1["timing_reforecast"]["remaining_tetrads_128k"], 0)
            # Resuming with all tetrads already completed MUST still subtract resumed tetrads -> remaining == 0!
            dev_r2 = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=dev_out,
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": DEFAULT_INDEXER_SHA,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                resume=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            self.assertEqual(dev_r2["timing_reforecast"]["remaining_tetrads_128k"], 0)

            # 3) Clean between-item pause in Holdout logs stage_paused_clean (NOT stage_failure),
            #    keeps failed_error=None, resumes remaining items cleanly, and passes ledger reconciliation!
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r1,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )
            canon_pause = tmp / "canon_pause"
            out_pause = tmp / "out_pause"
            srv_receipts = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")

            # Interrupt strictly BEFORE 'serving' starts any item by patching run_serving_gates_live to raise before item_start.
            with (
                mock.patch.object(
                    p2,
                    "run_serving_gates_live",
                    side_effect=KeyboardInterrupt("clean pause before serving"),
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r1,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_pause,
                    ledger_dir=tmp / "ledger_pause",
                    corpus_tokens_by_doc=diag_corpus,
                    serving_runner=lambda scen, _w, _o: copy.deepcopy(
                        srv_receipts[scen]
                    ),
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_pause,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p2.EnvironmentSample(
                        thermal_ok=True,
                        thermal_reason="nominal",
                        foreign_cpu_percent=4.0,
                        cpu_ok=True,
                        logical_cpus=14,
                        machine_cpu_percent=4.0 / 14.0,
                    ),
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            ckpt_pause = p2.load_strict_json(out_pause / "holdout_results.json")
            self.assertIsNone(ckpt_pause["failed_error"])
            entries_pause = ckpt_pause["holdout_ledger_receipts"]["Mac17,16:128k"][
                "ledger_entries"
            ]
            self.assertTrue(
                any(e.get("kind") == "stage_paused_clean" for e in entries_pause)
            )
            self.assertFalse(
                any(e.get("kind") == "stage_failure" for e in entries_pause)
            )

            # Resume completes serving cleanly with ZERO reconciliation errors!
            resumed_clean = p2.run_holdout_suite(
                holdout_manifest=hold_diag,
                dev_manifest=dev_diag,
                dev_receipts=dev_r1,
                dev_lock=lock,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=out_pause,
                ledger_dir=tmp / "ledger_pause",
                corpus_tokens_by_doc=diag_corpus,
                serving_runner=lambda scen, _w, _o: copy.deepcopy(srv_receipts[scen]),
                swap_bytes_provider=lambda: 0,
                tokenizer=codec,
                canonical_lock_root=canon_pause,
                resume_reservation_id=ckpt_pause["run_reservation_id"],
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=4.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=4.0 / 14.0,
                ),
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            self.assertIsNone(resumed_clean["failed_error"])
            self.assertEqual(resumed_clean["stage"], "complete")
            self.assertEqual(
                p2.reconcile_holdout_ledger_with_receipts(
                    resumed_clean["holdout_ledger_receipts"],
                    present_cells=["Mac17,16:128k"],
                    timing_tetrads_by_cell=resumed_clean["timing_tetrads_by_cell"],
                    oracle_docs_by_cell=resumed_clean["oracle_docs_by_cell"],
                    needle_docs_by_cell=resumed_clean["needle_docs_by_cell"],
                    saturation_records=resumed_clean["saturation_records"],
                    serving_raw_receipts=resumed_clean["serving_raw_receipts"],
                ),
                [],
            )

    def test_default_macos_env_probe_unmeasured_saturation_and_restart_build_mismatch_blocks(
        self,
    ) -> None:
        """Default CLI/suite path invokes real macOS probe_env on saturation, never defaults quiet/thermal_ok to True, blocks unmeasured saturation failures, and blocks status restarts & build_id mismatches."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            idx_sha = p2.sha256_file(cand_bin.parent / "tests" / "dcbox-indexer")

            # 1) Default run_dev_suite with NO probe_env injected calls probe_macos_environment across saturation!
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            w0 = dev_diag["cells"]["Mac17,16:128k"]["workloads"][0]
            toks = [10 + (j * 3) % 200 for j in range(32)]
            w0["prompt_tokens"] = 32
            w0["max_output_tokens"] = 12
            w0["tokens_sha256"] = p2.tokens_sha256(toks)
            w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            probe_calls = 0

            def _failing_probe(*_args: Any, **_kwargs: Any) -> p2.EnvironmentSample:
                nonlocal probe_calls
                probe_calls += 1
                return p2.EnvironmentSample(
                    thermal_ok=False,
                    thermal_reason="probe_error",
                    foreign_cpu_percent=None,
                    cpu_ok=False,
                    probe_error="pmset unavailable",
                    logical_cpus=14,
                )

            def _err_sat_factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        allow_short_prefill_history=True,
                        codec=codec,
                        fail_generation_error=b"internal_error",
                    ),
                    startup_timeout=10.0,
                )

            with mock.patch.object(
                p2, "probe_macos_environment", side_effect=_failing_probe
            ):
                sat_recs_unm = p2.run_saturation_cell_live(
                    arm_id="dcbox_b16_union_int8",
                    binary=cand_bin,
                    model_root=model_root,
                    context_id="128k",
                    seed=77,
                    manifest=dev_diag,
                    expected_build_id=CAND_BID,
                    runtime_factory=_err_sat_factory,
                    tokenizer=codec,
                    verify_artifacts=True,
                    diagnostic=True,
                    skip_process_preflight=True,
                    n_cold_values=(8,),
                    n_hot_values=(),
                    max_items=1,
                    vocab_size=300,
                )
            self.assertGreaterEqual(probe_calls, 2)
            self.assertFalse(sat_recs_unm[0]["ok"])
            self.assertIsNone(sat_recs_unm[0]["quiet"])
            self.assertIsNone(sat_recs_unm[0]["thermal_ok"])
            self.assertEqual(
                p2.evaluate_saturation_curve(sat_recs_unm, k_far_boxes=128, draws=100)[
                    "status"
                ],
                "FAIL_ENVIRONMENT_INVALID",
            )

            # 2) Unmeasured failure (missing env_summary / None quiet) on B16 with passing B32 -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=900)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)

            unmeasured_sat = copy.deepcopy(good_r)
            unmeasured_sat["arms"]["dcbox_b16_union_int8"]["saturation_records"][
                0
            ].update(
                {
                    "ok": False,
                    "failure_kind": "timeout",
                    "quiet": None,
                    "thermal_ok": None,
                    "env_summary": None,
                    "infra_fault": None,
                }
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, unmeasured_sat, draws=100)

            # 3) verify_dcbox_status_delta detects status-reported engine restarts (restarts_delta > 0)!
            st_b = _real_status_fixture(build_id=CAND_BID, dcbox_active=True)
            st_a = _real_status_fixture(
                build_id=CAND_BID, dcbox_active=True, decode_done_n=2
            )
            st_b["restarts"] = 0
            st_a["restarts"] = 1
            delta_rst = p2.verify_dcbox_status_delta(
                st_b,
                st_a,
                arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                expected_build_id=CAND_BID,
            )
            self.assertFalse(delta_rst["valid"])
            self.assertEqual(delta_rst["restarts_delta"], 1)
            self.assertIn("engine_restarted", delta_rst["reason"])

            # 4) Status-reported restarts_delta > 0 on B16 timing OR saturation (with passing B32) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            timing_rst = copy.deepcopy(good_r)
            t0 = timing_rst["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ][0]
            t0["cand_runs"][0]["restarts_delta"] = 1
            t0["attempts"][0]["cand_runs"][0]["restarts_delta"] = 1
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, timing_rst, draws=100)

            sat_rst = copy.deepcopy(good_r)
            sat_rst["arms"]["dcbox_b16_union_int8"]["saturation_records"][0][
                "restarts_delta"
            ] = 1
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, sat_rst, draws=100)

            # 5) build_id mismatch on B16 timing OR oracle (with passing B32) -> HOLD_INCOMPLETE_DEV_EVIDENCE!
            timing_bid = copy.deepcopy(good_r)
            tb = timing_bid["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ][0]
            tb["cand_runs"][0]["runtime_build_id_observed"] = STOCK_BID
            tb["attempts"][0]["cand_runs"][0]["runtime_build_id_observed"] = STOCK_BID
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, timing_bid, draws=100)

            oracle_bid = copy.deepcopy(good_r)
            oracle_bid["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "oracle_docs"
            ][0]["candidate_build_id_observed"] = STOCK_BID
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(dev_m, oracle_bid, draws=100)

    def test_holdout_startup_failure_blocks_relaunch_and_clean_pause_whitelist_validation(
        self,
    ) -> None:
        """EngineUnhealthy during saturation startup writes stage_failure & blocks resume (0 launches); invalid stage_paused_clean fails reconciliation; KeyboardInterrupt & pre-launch ConflictPreflightError cleanly resume."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=11,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                w0 = m_diag["cells"]["Mac17,16:128k"]["workloads"][0]
                toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(32)]
                diag_corpus[str(w0["document_id"])] = toks
                w0["prompt_tokens"] = 32
                w0["max_output_tokens"] = 12
                w0["tokens_sha256"] = p2.tokens_sha256(toks)
                w0["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)

            def _base_factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.008,
                        vocab_size=300,
                        logit_offset=1.5 if mode == "shuffled" else 0.0,
                        allow_short_prefill_history=True,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            quiet_probe = lambda: p2.EnvironmentSample(  # noqa: E731
                thermal_ok=True,
                thermal_reason="nominal",
                foreign_cpu_percent=4.0,
                cpu_ok=True,
                logical_cpus=14,
                machine_cpu_percent=4.0 / 14.0,
            )
            dev_r = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_base_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=quiet_probe,
                indexer_probe=lambda: {
                    "exit_code": 0,
                    "b16_ms": 0.4,
                    "b32_ms": 0.2,
                    "indexer_binary_sha256": DEFAULT_INDEXER_SHA,
                    "metallib_sha256": arm_artifacts["dcbox_b16_union_int8"][
                        "metallib_sha256"
                    ],
                    "stdout_sha256": "a" * 64,
                },
                tokenizer=codec,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            lock = p2.evaluate_dev_screening(
                dev_diag,
                dev_r,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=True,
                draws=100,
            )

            # 1) EngineUnhealthy OOM refusal during saturation engine startup writes stage_failure (NOT stage_paused_clean),
            #    sets failed_error, and CANNOT relaunch on --resume-reservation (0 launches on resume)!
            canon_oom = tmp / "canon_oom"
            out_oom = tmp / "out_oom"

            class EngineUnhealthy(RuntimeError):
                pass

            in_saturation = [False]
            real_run_sat = p2.run_saturation_cell_live

            def _tracked_run_sat(*args: Any, **kwargs: Any) -> Any:
                in_saturation[0] = True
                try:
                    return real_run_sat(*args, **kwargs)
                finally:
                    in_saturation[0] = False

            def _oom_on_sat_startup(
                cmd: Sequence[str], env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                if in_saturation[0]:
                    raise EngineUnhealthy(
                        "simulated OOM refusal during saturation engine startup"
                    )
                return _base_factory(cmd, env)

            with (
                mock.patch.object(
                    p2, "run_saturation_cell_live", side_effect=_tracked_run_sat
                ),
                self.assertRaises(EngineUnhealthy),
            ):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_oom,
                    ledger_dir=tmp / "ledger_oom",
                    corpus_tokens_by_doc=diag_corpus,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_oom,
                    runtime_factory=_oom_on_sat_startup,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=quiet_probe,
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            ckpt_oom = p2.load_strict_json(out_oom / "holdout_results.json")
            self.assertIsNotNone(ckpt_oom["failed_error"])
            self.assertIn("EngineUnhealthy", ckpt_oom["failed_error"])
            oom_entries = ckpt_oom["holdout_ledger_receipts"]["Mac17,16:128k"][
                "ledger_entries"
            ]
            self.assertTrue(any(e.get("kind") == "stage_failure" for e in oom_entries))
            self.assertTrue(
                any(
                    e.get("kind") == "item_failure" and e.get("stage") == "saturation"
                    for e in oom_entries
                )
            )
            self.assertFalse(
                any(e.get("kind") == "stage_paused_clean" for e in oom_entries)
            )

            resume_launches = 0

            def _counting_resume_factory(
                cmd: Sequence[str], env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal resume_launches
                resume_launches += 1
                return _base_factory(cmd, env)

            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_oom,
                    ledger_dir=tmp / "ledger_oom",
                    corpus_tokens_by_doc=diag_corpus,
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_oom,
                    resume_reservation_id=ckpt_oom["run_reservation_id"],
                    runtime_factory=_counting_resume_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=quiet_probe,
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            self.assertEqual(resume_launches, 0)
            self.assertTrue(
                len(
                    p2.reconcile_holdout_ledger_with_receipts(
                        ckpt_oom["holdout_ledger_receipts"],
                        present_cells=["Mac17,16:128k"],
                        timing_tetrads_by_cell=ckpt_oom["timing_tetrads_by_cell"],
                        oracle_docs_by_cell=ckpt_oom["oracle_docs_by_cell"],
                        needle_docs_by_cell=ckpt_oom["needle_docs_by_cell"],
                    )
                )
                > 0
            )

            # 2) Evaluator rejects stage_paused_clean with unwhitelisted pause_reason="EngineUnhealthy" or missing pause_reason!
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=500)
            hold_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=2000)
            dev_c = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=DEFAULT_INDEXER_SHA,
            )
            hold_c = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_c["manifest_sha256"],
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            dev_rc = _make_raw_dev_receipts_passing(dev_c)
            lock_c = p2.evaluate_dev_screening(
                dev_c,
                dev_rc,
                holdout_manifest_sha256=hold_c["manifest_sha256"],
                draws=100,
            )
            t_c = {
                "Mac17,16:128k": _make_tetrads_for_cell(
                    hold_c["cells"]["Mac17,16:128k"]["workloads"], 100.0, 96.0
                )
            }
            o_c = {
                "Mac17,16:128k": _make_oracle_docs_for_cell(
                    hold_c["cells"]["Mac17,16:128k"]["workloads"]
                )
            }
            n_c = {
                "Mac17,16:128k": _make_needle_docs(
                    "Mac17,16:128k", manifest_sha256=hold_c["manifest_sha256"]
                )
            }
            sat_c = _make_full_saturation_records(
                contexts=hold_c["saturation_grid"]["contexts"], seed=22
            )
            base_led = _make_holdout_ledger_receipts(
                ["Mac17,16:128k"],
                holdout_manifest_sha256=hold_c["manifest_sha256"],
                dev_lock_sha256=lock_c["lock_sha256"],
                timing_tetrads_by_cell=t_c,
                oracle_docs_by_cell=o_c,
                needle_docs_by_cell=n_c,
                saturation_records=sat_c,
            )

            for bad_pause in (
                {
                    "kind": "stage_paused_clean",
                    "stage": "saturation",
                    "pause_reason": "EngineUnhealthy",
                    "exception_type": "EngineUnhealthy",
                },
                {"kind": "stage_paused_clean", "stage": "saturation"},
            ):
                tampered = copy.deepcopy(base_led)
                tampered["Mac17,16:128k"]["ledger_entries"].append(bad_pause)
                tampered["Mac17,16:128k"]["attempt_count"] += 1
                tampered["Mac17,16:128k"]["ledger_sha256"] = (
                    p2.canonical_ledger_entries_sha256(
                        tampered["Mac17,16:128k"]["ledger_entries"]
                    )
                )
                self.assertEqual(
                    p2.evaluate_track2_holdout(
                        manifest=hold_c,
                        timing_tetrads_by_cell=t_c,
                        oracle_docs_by_cell=o_c,
                        needle_docs_by_cell=n_c,
                        saturation_records=sat_c,
                        holdout_ledger_receipts=tampered,
                        dev_lock=lock_c,
                        dev_manifest=dev_c,
                        dev_receipts=dev_rc,
                        draws=100,
                    )["verdict"],
                    "FAIL_LEDGER_RECONCILIATION",
                )

            # 3) Pre-launch ConflictPreflightError between items logs valid stage_paused_clean
            #    (pause_reason="prelaunch_process_conflict") and cleanly resumes remaining unstarted items!
            canon_cf = tmp / "canon_cf"
            out_cf = tmp / "out_cf"
            srv_receipts = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")
            with (
                mock.patch.object(
                    p2,
                    "run_serving_gates_live",
                    side_effect=p2.ConflictPreflightError(
                        "foreign splash process detected before serving"
                    ),
                ),
                self.assertRaises(p2.ConflictPreflightError),
            ):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_r,
                    dev_lock=lock,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=out_cf,
                    ledger_dir=tmp / "ledger_cf",
                    corpus_tokens_by_doc=diag_corpus,
                    serving_runner=lambda scen, _w, _o: copy.deepcopy(
                        srv_receipts[scen]
                    ),
                    swap_bytes_provider=lambda: 0,
                    tokenizer=codec,
                    canonical_lock_root=canon_cf,
                    runtime_factory=_base_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=quiet_probe,
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=300,
                    poll_interval_s=0.005,
                )
            ckpt_cf = p2.load_strict_json(out_cf / "holdout_results.json")
            self.assertIsNone(ckpt_cf["failed_error"])
            cf_entries = ckpt_cf["holdout_ledger_receipts"]["Mac17,16:128k"][
                "ledger_entries"
            ]
            self.assertTrue(
                any(
                    e.get("kind") == "stage_paused_clean"
                    and e.get("pause_reason") == "prelaunch_process_conflict"
                    and e.get("exception_type") == "ConflictPreflightError"
                    for e in cf_entries
                )
            )
            resumed_cf = p2.run_holdout_suite(
                holdout_manifest=hold_diag,
                dev_manifest=dev_diag,
                dev_receipts=dev_r,
                dev_lock=lock,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=out_cf,
                ledger_dir=tmp / "ledger_cf",
                corpus_tokens_by_doc=diag_corpus,
                serving_runner=lambda scen, _w, _o: copy.deepcopy(srv_receipts[scen]),
                swap_bytes_provider=lambda: 0,
                tokenizer=codec,
                canonical_lock_root=canon_cf,
                resume_reservation_id=ckpt_cf["run_reservation_id"],
                runtime_factory=_base_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=quiet_probe,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=300,
                poll_interval_s=0.005,
            )
            self.assertEqual(resumed_cf["stage"], "complete")
            self.assertIsNone(resumed_cf["failed_error"])
            self.assertEqual(
                p2.reconcile_holdout_ledger_with_receipts(
                    resumed_cf["holdout_ledger_receipts"],
                    present_cells=["Mac17,16:128k"],
                    timing_tetrads_by_cell=resumed_cf["timing_tetrads_by_cell"],
                    oracle_docs_by_cell=resumed_cf["oracle_docs_by_cell"],
                    needle_docs_by_cell=resumed_cf["needle_docs_by_cell"],
                    saturation_records=resumed_cf["saturation_records"],
                    serving_raw_receipts=resumed_cf["serving_raw_receipts"],
                ),
                [],
            )

    def test_cli_main_run_dev_and_holdout_session_bound_env_probe_pid_exclusion_and_thermal(
        self,
    ) -> None:
        """main(['run-dev']) and main(['run-holdout']) use session-bound macOS probes (excluding own 900% engine PID and reading /status thermal)."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(
                tmp, include_gguf_vocab=False
            )
            idx_bin = tmp / "dcbox-indexer"
            idx_bin.write_text(
                "#!/bin/sh\n"
                "echo 'dcbox_score_gqa 1M (13 layers, 32Q/2KV, D=128): B=16 0.425 ms, B=32 0.241 ms'\n"
                "echo 'dcbox_indexer_test: PASS'\n",
                encoding="utf-8",
            )
            os.chmod(idx_bin, 0o700)
            idx_sha = p2.sha256_file(idx_bin)

            codec = p2.DeterministicReversibleCodec(token_offset=10, vocab_size=300)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=701,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                planned_arms=(
                    "stock_resident_int8",
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                ),
                arm_artifacts=arm_artifacts,
                dcbox_indexer_binary_sha256=idx_sha,
                diagnostic=True,
            )
            cap_1m_p, cap_4x_p = p2.generate_pinned_capacity_assets(
                tmp / "diag_assets", seed=702, diagnostic=True
            )
            diag_pins = p2.compute_holdout_asset_pins(
                capacity_1m_path=cap_1m_p,
                capacity_4x256k_path=cap_4x_p,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=703,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                planned_arms=("stock_resident_int8", "dcbox_b16_union_int8"),
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                holdout_assets=diag_pins,
                diagnostic=True,
            )
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_obj in enumerate((dev_diag, hold_diag)):
                for cell in m_obj["cells"].values():
                    for w in cell["workloads"]:
                        toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(64)]
                        diag_corpus[str(w["document_id"])] = toks
                        w["prompt_tokens"] = 64
                        w["max_output_tokens"] = 16
                        w["tokens_sha256"] = p2.tokens_sha256(toks)
                        w["first_page_sha256"] = p2.tokens_sha256(toks[:32])
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)
            dev_m_path = tmp / "dev_diag.json"
            hold_m_path = tmp / "hold_diag.json"
            p2.atomic_write_json(dev_m_path, dev_diag)
            p2.atomic_write_json(hold_m_path, hold_diag)
            corpus_jsonl = tmp / "diag_corpus.jsonl"
            with corpus_jsonl.open("w", encoding="utf-8") as fh:
                for did, toks in diag_corpus.items():
                    fh.write(json.dumps({"document_id": did, "tokens": toks}) + "\n")

            real_subproc_run = subprocess.run
            registry = _LiveProcessRegistry()
            ps_cpu_hits = {"engine_900_seen": 0}
            spawn_cfg: dict[str, Any] = {
                "thermal_for_cmd": lambda _cmd: "nominal",
                "fail_for_cmd": lambda _cmd: None,
                "hold_4x": False,
            }

            def _mock_subproc_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
                cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
                if cmd_list[:3] == ["pmset", "-g", "therm"]:
                    return subprocess.CompletedProcess(
                        cmd_list,
                        0,
                        stdout="Note: No thermal warning level has been recorded\nCPU_Speed_Limit = 100\n",
                        stderr="",
                    )
                if cmd_list[:3] == ["ps", "-axo", "pid=,%cpu="]:
                    lines = ["1 0.5", "4242 1.0"]
                    with registry._lock:
                        live_now = sorted(registry.live_pids)
                    for ep in live_now:
                        lines.append(f"{ep} 900.0")
                        ps_cpu_hits["engine_900_seen"] += 1
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="\n".join(lines) + "\n", stderr=""
                    )
                if cmd_list[:3] == ["ps", "-axo", "pid=,comm="]:
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="1 /sbin/launchd\n", stderr=""
                    )
                if cmd_list[:3] == ["ps", "-axo", "pid=,args="]:
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="1 /sbin/launchd\n", stderr=""
                    )
                if cmd_list[:3] == ["sysctl", "-n", "hw.model"]:
                    return subprocess.CompletedProcess(
                        cmd_list, 0, stdout="Mac17,16\n", stderr=""
                    )
                if cmd_list[:2] == ["sysctl", "vm.swapusage"]:
                    return subprocess.CompletedProcess(
                        cmd_list,
                        0,
                        stdout="vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M\n",
                        stderr="",
                    )
                return real_subproc_run(cmd, *args, **kwargs)

            def _fake_spawn(sess_self: p2.NativeSession, _env: dict[str, str]) -> Any:
                cmd = sess_self.command
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                is_shuf = mode == "shuffled"
                is_4x = "--max-concurrent-requests" in cmd and "4" in cmd
                dc_toks = int(cmd[cmd.index("--kv-dcbox") + 1]) if is_dcbox else 16
                far_boxes = (
                    int(cmd[cmd.index("--kv-dcbox-far-boxes") + 1])
                    if "--kv-dcbox-far-boxes" in cmd
                    else (64 if dc_toks == 32 else 128)
                )
                kv_fmt = (
                    cmd[cmd.index("--kv-format") + 1]
                    if "--kv-format" in cmd
                    else "int8"
                )
                slot_b = p2.MUSE_SLOT_BYTES_V2[(kv_fmt, dc_toks)]
                proc = _PipeFakeProcess(
                    build_id=CAND_BID if is_dcbox else STOCK_BID,
                    dcbox_active=is_dcbox,
                    dcbox_mode=mode,
                    dcbox_far_boxes=far_boxes,
                    kv_format=kv_fmt,
                    slot_bytes=slot_b,
                    emit_delay_s=0.004 if is_4x else 0.002,
                    vocab_size=300,
                    max_concurrency=4 if is_4x else 1,
                    hold_concurrent_lanes=4 if (is_4x and spawn_cfg["hold_4x"]) else 0,
                    allow_short_prefill_history=True,
                    logit_offset=1.5 if is_shuf else 0.0,
                    codec=codec,
                    registry=registry,
                    thermal_state=spawn_cfg["thermal_for_cmd"](cmd),
                    fail_generation_error=spawn_cfg["fail_for_cmd"](cmd),
                )
                with sess_self._proc_lock:
                    sess_self._proc = proc
                sess_self._register_pid(proc.pid)
                return proc

            real_run_dev = p2.run_dev_suite
            real_run_holdout = p2.run_holdout_suite
            spy_probe_env_calls: list[tuple[str, Any]] = []

            def _spy_run_dev(*args: Any, **kwargs: Any) -> dict[str, Any]:
                spy_probe_env_calls.append(("run-dev", kwargs.get("probe_env")))
                kwargs.setdefault("tokenizer", codec)
                kwargs.setdefault("vocab_size", 300)
                kwargs.setdefault("poll_interval_s", 0.005)
                return real_run_dev(*args, **kwargs)

            def _spy_run_holdout(*args: Any, **kwargs: Any) -> dict[str, Any]:
                spy_probe_env_calls.append(("run-holdout", kwargs.get("probe_env")))
                kwargs.setdefault("tokenizer", codec)
                kwargs.setdefault("vocab_size", 300)
                kwargs.setdefault("poll_interval_s", 0.005)
                kwargs.setdefault(
                    "serving_runner", lambda s, _w, _o: _make_serving_raw_receipts()[s]
                )
                return real_run_holdout(*args, **kwargs)

            # 1) Busy benchmark engine PID (900% CPU on 18 cores) excluded in BOTH
            #    main(['run-dev', ...]) AND main(['run-holdout', ...]) (timing, saturation, 4x256k, 1m)!
            out_dev_busy = tmp / "out_dev_busy"
            out_hold_busy = tmp / "out_hold_busy"
            canon_busy = tmp / "canon_busy"
            with (
                mock.patch.object(p2.subprocess, "run", side_effect=_mock_subproc_run),
                mock.patch.object(
                    p2,
                    "collect_macos_process_table",
                    return_value=[(1, "/sbin/launchd", "/sbin/launchd")],
                ),
                mock.patch.object(p2.os, "cpu_count", return_value=18),
                mock.patch.object(p2.NativeSession, "_spawn_process", _fake_spawn),
                mock.patch.object(p2, "CANONICAL_LOCK_DIR_DEFAULT", canon_busy),
                mock.patch.object(p2, "run_dev_suite", side_effect=_spy_run_dev),
                mock.patch.object(
                    p2, "run_holdout_suite", side_effect=_spy_run_holdout
                ),
            ):
                rc_dev = p2.main(
                    [
                        "run-dev",
                        "--dev-manifest",
                        str(dev_m_path),
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_root),
                        "--indexer-binary",
                        str(idx_bin),
                        "--corpus-jsonl",
                        str(corpus_jsonl),
                        "--arms",
                        "dcbox_b16_union_int8",
                        "dcbox_shuffled_b16_int8",
                        "--out-dir",
                        str(out_dev_busy),
                        "--diagnostic",
                    ]
                )
                self.assertEqual(rc_dev, 0)
                self.assertEqual(spy_probe_env_calls[-1], ("run-dev", None))
                dev_busy_r = p2.load_strict_json(out_dev_busy / "dev_results.json")
                self.assertGreater(ps_cpu_hits["engine_900_seen"], 0)
                b16_dev = dev_busy_r["arms"]["dcbox_b16_union_int8"]
                for tet in b16_dev["cells"]["Mac17,16:128k"]["timing_tetrads"]:
                    self.assertFalse(tet["thermally_inconclusive"])
                    self.assertTrue(all(att["quiet"] for att in tet["attempts"]))
                for srec in b16_dev["saturation_records"]:
                    self.assertTrue(srec["quiet"])
                    self.assertTrue(srec["thermal_ok"])
                    self.assertLess(
                        float(srec["env_summary"]["max_machine_cpu_pct"]), 1.0
                    )

                # Create dev_lock for single-arm run-dev subset and run main(['run-holdout', ...])
                dev_single = p2.build_frozen_split_manifest(
                    split="dev",
                    machines=("Mac17,16",),
                    contexts=("128k",),
                    seed=704,
                    workload_source="synthetic_seed",
                    workloads_per_cell=1,
                    planned_arms=(
                        "stock_resident_int8",
                        "dcbox_b16_union_int8",
                        "dcbox_shuffled_b16_int8",
                    ),
                    arm_artifacts=arm_artifacts,
                    dcbox_indexer_binary_sha256=idx_sha,
                    diagnostic=True,
                )
                dev_single_p = tmp / "dev_single.json"
                p2.atomic_write_json(dev_single_p, dev_single)
                hold_single = p2.build_frozen_split_manifest(
                    split="holdout",
                    machines=("Mac17,16",),
                    contexts=("128k",),
                    seed=705,
                    workload_source="synthetic_seed",
                    workloads_per_cell=1,
                    planned_arms=("stock_resident_int8", "dcbox_b16_union_int8"),
                    arm_artifacts=arm_artifacts,
                    dev_manifest_sha256=dev_single["manifest_sha256"],
                    holdout_assets=diag_pins,
                    diagnostic=True,
                )
                hold_single_p = tmp / "hold_single.json"
                p2.atomic_write_json(hold_single_p, hold_single)
                diag_corpus_s: dict[str, list[int]] = {}
                for m_idx, m_obj in enumerate((dev_single, hold_single)):
                    for cell in m_obj["cells"].values():
                        for w in cell["workloads"]:
                            toks = [
                                10 + (((m_idx + 2) * 50 + j * 3) % 200)
                                for j in range(64)
                            ]
                            diag_corpus_s[str(w["document_id"])] = toks
                            w["prompt_tokens"] = 64
                            w["max_output_tokens"] = 16
                            w["tokens_sha256"] = p2.tokens_sha256(toks)
                            w["first_page_sha256"] = p2.tokens_sha256(toks[:32])
                dev_single["manifest_sha256"] = p2.canonical_manifest_sha256(dev_single)
                hold_single["dev_manifest_sha256"] = dev_single["manifest_sha256"]
                hold_single["manifest_sha256"] = p2.canonical_manifest_sha256(
                    hold_single
                )
                p2.atomic_write_json(dev_single_p, dev_single)
                p2.atomic_write_json(hold_single_p, hold_single)
                corpus_single_jsonl = tmp / "diag_corpus_single.jsonl"
                with corpus_single_jsonl.open("w", encoding="utf-8") as fh:
                    for did, toks in diag_corpus_s.items():
                        fh.write(
                            json.dumps({"document_id": did, "tokens": toks}) + "\n"
                        )
                out_dev_s = tmp / "out_dev_s"
                self.assertEqual(
                    p2.main(
                        [
                            "run-dev",
                            "--dev-manifest",
                            str(dev_single_p),
                            "--stock-binary",
                            str(stock_bin),
                            "--candidate-binary",
                            str(cand_bin),
                            "--model-root",
                            str(model_root),
                            "--indexer-binary",
                            str(idx_bin),
                            "--corpus-jsonl",
                            str(corpus_single_jsonl),
                            "--arms",
                            "dcbox_b16_union_int8",
                            "dcbox_shuffled_b16_int8",
                            "--out-dir",
                            str(out_dev_s),
                            "--diagnostic",
                        ]
                    ),
                    0,
                )
                dev_s_r = p2.load_strict_json(out_dev_s / "dev_results.json")
                lock_s = p2.evaluate_dev_screening(
                    dev_single,
                    dev_s_r,
                    holdout_manifest_sha256=hold_single["manifest_sha256"],
                    machine_id="Mac17,16",
                    allow_diagnostic=True,
                    draws=100,
                )
                self.assertEqual(lock_s["selected_arm_id"], "dcbox_b16_union_int8")
                lock_s_p = tmp / "lock_s.json"
                p2.atomic_write_json(lock_s_p, lock_s)

                spawn_cfg["hold_4x"] = True
                ps_before_hold = ps_cpu_hits["engine_900_seen"]
                rc_hold = p2.main(
                    [
                        "run-holdout",
                        "--holdout-manifest",
                        str(hold_single_p),
                        "--dev-manifest",
                        str(dev_single_p),
                        "--dev-receipts",
                        str(out_dev_s / "dev_results.json"),
                        "--dev-lock",
                        str(lock_s_p),
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_root),
                        "--corpus-jsonl",
                        str(corpus_single_jsonl),
                        "--capacity-1m",
                        str(cap_1m_p),
                        "--capacity-4x256k",
                        str(cap_4x_p),
                        "--out-dir",
                        str(out_hold_busy),
                        "--ledger-dir",
                        str(tmp / "ledger_hold_busy"),
                        "--diagnostic",
                    ]
                )
                self.assertEqual(rc_hold, 0)
                self.assertEqual(spy_probe_env_calls[-1], ("run-holdout", None))
                self.assertGreater(ps_cpu_hits["engine_900_seen"], ps_before_hold)
                hold_busy_r = p2.load_strict_json(
                    out_hold_busy / "holdout_results.json"
                )
                for tet in hold_busy_r["timing_tetrads_by_cell"]["Mac17,16:128k"]:
                    self.assertFalse(tet["thermally_inconclusive"])
                    self.assertTrue(all(att["quiet"] for att in tet["attempts"]))
                for srec in hold_busy_r["saturation_records"]:
                    self.assertTrue(srec["quiet"])
                    self.assertTrue(srec["thermal_ok"])
                self.assertTrue(
                    hold_busy_r["capacity_receipts"]["4x256k"]["environment_window"][
                        "quiet"
                    ]
                )
                self.assertTrue(
                    hold_busy_r["capacity_receipts"]["1m"]["environment_window"][
                        "quiet"
                    ]
                )

                # 2a) Critical engine /status thermal state detected even when pmset -g therm is nominal:
                #     main(['run-dev']) exhausts 12 slots (3 attempts x 4 slots) and marks timing THERMALLY_INCONCLUSIVE!
                spawn_cfg["hold_4x"] = False
                spawn_cfg["thermal_for_cmd"] = lambda _cmd: "critical"
                spawn_cfg["fail_for_cmd"] = lambda _cmd: None
                out_dev_hot = tmp / "out_dev_hot"
                self.assertEqual(
                    p2.main(
                        [
                            "run-dev",
                            "--dev-manifest",
                            str(dev_single_p),
                            "--stock-binary",
                            str(stock_bin),
                            "--candidate-binary",
                            str(cand_bin),
                            "--model-root",
                            str(model_root),
                            "--indexer-binary",
                            str(idx_bin),
                            "--corpus-jsonl",
                            str(corpus_single_jsonl),
                            "--arms",
                            "dcbox_b16_union_int8",
                            "--out-dir",
                            str(out_dev_hot),
                            "--diagnostic",
                        ]
                    ),
                    0,
                )
                self.assertEqual(spy_probe_env_calls[-1], ("run-dev", None))
                dev_hot_r = p2.load_strict_json(out_dev_hot / "dev_results.json")
                hot_tets = dev_hot_r["arms"]["dcbox_b16_union_int8"]["cells"][
                    "Mac17,16:128k"
                ]["timing_tetrads"]
                self.assertEqual(len(hot_tets), 1)
                self.assertEqual(len(hot_tets[0]["attempts"]), 3)
                total_slots = sum(
                    len(att["base_runs"]) + len(att["cand_runs"])
                    for att in hot_tets[0]["attempts"]
                )
                self.assertEqual(total_slots, 12)
                self.assertTrue(hot_tets[0]["thermally_inconclusive"])
                self.assertTrue(
                    all(not att["quiet"] for att in hot_tets[0]["attempts"])
                )
                self.assertEqual(
                    p2.evaluate_timing_cell(
                        hot_tets,
                        base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
                        cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                        alpha_adj=0.05,
                        min_tetrads=1,
                        min_raw_samples=1,
                        min_decode_samples=1,
                        diagnostic=True,
                        draws=100,
                    )["status"],
                    "THERMALLY_INCONCLUSIVE",
                )

                # 2b) B16 saturation timeout under critical engine /status (with nominal pmset) blocks
                #     evaluate_dev_screening (HOLD_INCOMPLETE_DEV_EVIDENCE) instead of locking B32!
                in_sat_now = [False]
                real_run_sat = p2.run_saturation_cell_live

                def _tracked_sat(*args: Any, **kwargs: Any) -> Any:
                    in_sat_now[0] = True
                    try:
                        return real_run_sat(*args, **kwargs)
                    finally:
                        in_sat_now[0] = False

                def _is_b16_sat(cmd: Sequence[str]) -> bool:
                    return (
                        in_sat_now[0]
                        and "--kv-dcbox" in cmd
                        and cmd[cmd.index("--kv-dcbox") + 1] == "16"
                        and "shuffled" not in cmd
                    )

                spawn_cfg["thermal_for_cmd"] = lambda cmd: (
                    "critical" if _is_b16_sat(cmd) else "nominal"
                )
                spawn_cfg["fail_for_cmd"] = lambda cmd: (
                    b"request timed out" if _is_b16_sat(cmd) else None
                )
                out_dev_sat_hot = tmp / "out_dev_sat_hot"
                with mock.patch.object(
                    p2, "run_saturation_cell_live", side_effect=_tracked_sat
                ):
                    self.assertEqual(
                        p2.main(
                            [
                                "run-dev",
                                "--dev-manifest",
                                str(dev_m_path),
                                "--stock-binary",
                                str(stock_bin),
                                "--candidate-binary",
                                str(cand_bin),
                                "--model-root",
                                str(model_root),
                                "--indexer-binary",
                                str(idx_bin),
                                "--corpus-jsonl",
                                str(corpus_jsonl),
                                "--arms",
                                "dcbox_b16_union_int8",
                                "dcbox_b32_union_int8",
                                "dcbox_shuffled_b16_int8",
                                "--out-dir",
                                str(out_dev_sat_hot),
                                "--diagnostic",
                            ]
                        ),
                        0,
                    )
                self.assertEqual(spy_probe_env_calls[-1], ("run-dev", None))
                dev_sat_hot_r = p2.load_strict_json(
                    out_dev_sat_hot / "dev_results.json"
                )
                b16_sat_recs = dev_sat_hot_r["arms"]["dcbox_b16_union_int8"][
                    "saturation_records"
                ]
                self.assertTrue(
                    any(
                        rec.get("ok") is False and rec.get("thermal_ok") is False
                        for rec in b16_sat_recs
                    )
                )
                with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                    p2.evaluate_dev_screening(
                        dev_diag,
                        dev_sat_hot_r,
                        holdout_manifest_sha256=hold_diag["manifest_sha256"],
                        machine_id="Mac17,16",
                        allow_diagnostic=True,
                        draws=100,
                    )

    def test_clean_pause_pair_mismatch_rejected_and_resumed_holdout_end_to_end_verdict(
        self,
    ) -> None:
        """Mismatched (pause_reason, exception_type) pair fails reconciliation; clean KeyboardInterrupt + --resume-reservation yields INCOMPLETE_PENDING_MAC17_6 on 1 Mac and PROMOTE on 2 Macs."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts_m5 = _make_fake_artifacts(
                tmp, machine_id="Mac17,16"
            )
            idx_bin = tmp / "dcbox-indexer"
            idx_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            os.chmod(idx_bin, 0o700)
            idx_sha = p2.sha256_file(idx_bin)

            dev_128 = _make_corpus_docs("dev_r8", "128k", 12, 129_024, offset=1010)
            dev_256 = _make_corpus_docs("dev_r8", "256k", 12, 260_096, offset=1500)
            hold_128 = _make_corpus_docs("hold_r8", "128k", 24, 129_024, offset=3000)
            hold_256 = _make_corpus_docs("hold_r8", "256k", 24, 260_096, offset=6000)

            # Build real confirmatory 2-Mac manifests (Mac17,16 + Mac17,6) with pinned real assets.
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=801,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                planned_arms=(
                    "stock_resident_int8",
                    "dcbox_b16_union_int8",
                    "dcbox_shuffled_b16_int8",
                ),
                arm_artifacts=arm_artifacts_m5,
                dcbox_indexer_binary_sha256=idx_sha,
                diagnostic=False,
            )
            # Pinned real assets (coding_tasks, capacity_1m, capacity_4x256k, serving_tree)
            asset_dir = tmp / "conf_assets"
            asset_dir.mkdir(parents=True)
            coding_tasks_list = [
                {
                    "task_id": f"code_task_{i:02d}",
                    "prompt_tokens": p2.synthetic_prompt_tokens(65_536, 8800 + i),
                    "prompt_token_count": 65_536,
                    "verifier_cmd": ["python3", "-c", "print('ok')"],
                }
                for i in range(p2.CODING_TASKS_COUNT)
            ]
            coding_p = asset_dir / "coding_tasks.json"
            p2.atomic_write_json(coding_p, {"tasks": coding_tasks_list})
            cap1m_p = asset_dir / "capacity_1m.json"
            cap4x_p = asset_dir / "capacity_4x256k.json"
            p2.atomic_write_json(
                cap1m_p,
                {
                    "tokens": p2.synthetic_prompt_tokens(1_046_528, 8901),
                    "max_output_tokens": 2_048,
                },
            )
            p2.atomic_write_json(
                cap4x_p,
                {
                    "vectors": [
                        p2.synthetic_prompt_tokens(241_664, 8910 + lane)
                        for lane in range(4)
                    ],
                    "max_output_tokens": 20_480,
                },
            )
            srv_root = Path(__file__).resolve().parents[3]
            hold_pins = p2.compute_holdout_asset_pins(
                coding_tasks_path=coding_p,
                capacity_1m_path=cap1m_p,
                capacity_4x256k_path=cap4x_p,
                serving_tree_root=srv_root,
                forbidden_first_pages=p2._collect_manifest_first_pages(dev_m),
                diagnostic=False,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16", "Mac17,6"),
                contexts=("128k", "256k"),
                seed=802,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_128, "256k": hold_256},
                planned_arms=("stock_resident_int8", "dcbox_b16_union_int8"),
                arm_artifacts=arm_artifacts_m5,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                holdout_assets=hold_pins,
                diagnostic=False,
            )
            dev_r = _make_raw_dev_receipts_passing(dev_m)
            dev_lock = p2.evaluate_dev_screening(
                dev_m,
                dev_r,
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                machine_id="Mac17,16",
                allow_diagnostic=False,
                draws=200,
            )
            self.assertEqual(dev_lock["selected_arm_id"], "dcbox_b16_union_int8")

            # Build full 2-Mac passing receipts for pair-mismatch test + fast confirmatory runner fakes.
            tets_dc_by_cell = {
                ck: _make_tetrads_for_cell(cell["workloads"], 100.0, 96.0)
                for ck, cell in hold_m["cells"].items()
            }
            tets_by_cell = {
                ck: [p2.dataclasses.asdict(t) for t in tlist]
                for ck, tlist in tets_dc_by_cell.items()
            }
            oracles_by_cell = {
                ck: _make_oracle_docs_for_cell(cell["workloads"])
                for ck, cell in hold_m["cells"].items()
            }
            needles_by_cell = {
                ck: _make_needle_docs(
                    ck.replace(":", "_"),
                    n_docs=p2.NEEDLE_DOCS_PER_CELL,
                    manifest_sha256=hold_m["manifest_sha256"],
                )
                for ck in hold_m["cells"]
            }
            coding_recs = _make_coding_receipts(
                n_tasks=p2.CODING_TASKS_COUNT,
                manifest_sha256=hold_m["manifest_sha256"],
            )
            cap_recs = _make_capacity_receipts()
            srv_recs = _make_serving_raw_receipts()
            sat_recs = _make_full_saturation_records(
                contexts=hold_m["saturation_grid"]["contexts"],
                seed=hold_m["seed"],
                is_shuffled=False,
                is_winner=True,
            )
            adm_probe = _make_oracle_admission_probe(admitted_512k=False)

            # 1) Mismatched (pause_reason, exception_type) pairs MUST fail reconciliation & Holdout evaluation!
            for bad_pair in (
                ("operator_interrupt", "ConflictPreflightError"),
                ("prelaunch_process_conflict", "KeyboardInterrupt"),
            ):
                ledgers_bad = _make_holdout_ledger_receipts(
                    sorted(hold_m["cells"].keys()),
                    holdout_manifest_sha256=hold_m["manifest_sha256"],
                    dev_lock_sha256=dev_lock["lock_sha256"],
                    timing_tetrads_by_cell=tets_by_cell,
                    oracle_docs_by_cell=oracles_by_cell,
                    needle_docs_by_cell=needles_by_cell,
                    coding_task_receipts=coding_recs,
                    capacity_receipts=cap_recs,
                    saturation_records=sat_recs,
                    serving_raw_receipts=srv_recs,
                )
                ledgers_bad["Mac17,16:128k"]["ledger_entries"].append(
                    {
                        "kind": "stage_paused_clean",
                        "stage": "Mac17,16:128k:oracle",
                        "pause_reason": bad_pair[0],
                        "exception_type": bad_pair[1],
                        "ts_unix_s": 1.0,
                    }
                )
                ledgers_bad["Mac17,16:128k"]["ledger_sha256"] = (
                    p2.canonical_ledger_entries_sha256(
                        ledgers_bad["Mac17,16:128k"]["ledger_entries"]
                    )
                )
                ledgers_bad["Mac17,16:128k"]["attempt_count"] = (
                    len(ledgers_bad["Mac17,16:128k"]["ledger_entries"]) - 1
                )
                errs_pair = p2.reconcile_holdout_ledger_with_receipts(
                    ledgers_bad,
                    present_cells=sorted(hold_m["cells"].keys()),
                    timing_tetrads_by_cell=tets_by_cell,
                    oracle_docs_by_cell=oracles_by_cell,
                    needle_docs_by_cell=needles_by_cell,
                    coding_task_receipts=coding_recs,
                    saturation_records=sat_recs,
                    serving_raw_receipts=srv_recs,
                )
                self.assertTrue(errs_pair, f"expected pair rejection for {bad_pair}")
                res_pair = p2.evaluate_track2_holdout(
                    manifest=hold_m,
                    timing_tetrads_by_cell=tets_by_cell,
                    oracle_docs_by_cell=oracles_by_cell,
                    needle_docs_by_cell=needles_by_cell,
                    coding_task_receipts=coding_recs,
                    capacity_receipts=cap_recs,
                    serving_raw_receipts=srv_recs,
                    saturation_records=sat_recs,
                    oracle_admission_probe=adm_probe,
                    holdout_ledger_receipts=ledgers_bad,
                    dev_lock=dev_lock,
                    dev_manifest=dev_m,
                    dev_receipts=dev_r,
                    draws=200,
                )
                self.assertEqual(res_pair["verdict"], "FAIL_LEDGER_RECONCILIATION")

            # 2) Real main(['run-holdout', ...]) interrupted cleanly between items via KeyboardInterrupt,
            #    resumed via --resume-reservation <id>, and evaluated end-to-end via evaluate_track2_holdout ->
            #    INCOMPLETE_PENDING_MAC17_6 on 1 Mac (Mac17,16) and PROMOTE on 2 Macs (Mac17,16 + Mac17,6)!
            dev_m_p = tmp / "conf_dev_m.json"
            dev_r_p = tmp / "conf_dev_r.json"
            dev_lock_p = tmp / "conf_dev_lock.json"
            hold_m_p = tmp / "conf_hold_m.json"
            p2.atomic_write_json(dev_m_p, dev_m)
            p2.atomic_write_json(dev_r_p, dev_r)
            p2.atomic_write_json(dev_lock_p, dev_lock)
            p2.atomic_write_json(hold_m_p, hold_m)

            out_res = tmp / "out_conf_resumed"
            ledger_res = tmp / "ledger_conf_resumed"
            canon_res = tmp / "canon_conf_resumed"
            oracle_interrupt_once = [True]

            def _fast_timing(**kw: Any) -> tuple[list[p2.TetradResult], dict[str, Any]]:
                ck = kw["cell_name"]
                tets_dc = copy.deepcopy(tets_dc_by_cell[ck])
                tets_dicts = [p2.dataclasses.asdict(t) for t in tets_dc]
                dual = kw.get("reserved_holdout_ledger")
                existing = kw.get("existing_tetrads") or []
                done_wids = {str(t["workload_id"]) for t in existing}
                for t in tets_dicts:
                    wid = str(t["workload_id"])
                    if wid in done_wids:
                        continue
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": f"{ck}:timing",
                                "item_id": wid,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": f"{ck}:timing",
                                "item_id": wid,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(t),
                                "ts_unix_s": 2.0,
                            }
                        )
                if kw.get("ledger_path") is not None:
                    p2.atomic_write_json(
                        kw["ledger_path"],
                        {
                            "manifest_sha256": hold_m["manifest_sha256"],
                            "cand_arm_id": "dcbox_b16_union_int8",
                            "tetrads": tets_dicts,
                        },
                    )
                return tets_dc, {"tetrad_wall_secs": [10.0] * len(tets_dc)}

            def _fast_oracle(**kw: Any) -> list[dict[str, Any]]:
                ck = kw["cell_name"]
                if ck == "Mac17,16:128k" and oracle_interrupt_once[0]:
                    oracle_interrupt_once[0] = False
                    raise KeyboardInterrupt("clean operator pause before oracle")
                docs = copy.deepcopy(oracles_by_cell[ck])
                dual = kw.get("dual_ledger")
                existing = kw.get("existing_records_by_doc") or {}
                inc_p = kw.get("incremental_jsonl_path")
                for d in docs:
                    did = str(d["document_id"])
                    if did in existing:
                        continue
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": f"{ck}:oracle",
                                "item_id": did,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                    if inc_p is not None:
                        p2.append_fsync_jsonl(inc_p, d)
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": f"{ck}:oracle",
                                "item_id": did,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(d),
                                "ts_unix_s": 2.0,
                            }
                        )
                return docs

            def _fast_needle(**kw: Any) -> list[dict[str, Any]]:
                ck = kw["cell_name"]
                docs = copy.deepcopy(needles_by_cell[ck])
                dual = kw.get("dual_ledger")
                existing = kw.get("existing_docs_by_id") or {}
                inc_p = kw.get("incremental_jsonl_path")
                for d in docs:
                    did = str(d["document_id"])
                    if did in existing:
                        continue
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": f"{ck}:needle",
                                "item_id": did,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                    if inc_p is not None:
                        p2.append_fsync_jsonl(inc_p, d)
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": f"{ck}:needle",
                                "item_id": did,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(d),
                                "ts_unix_s": 2.0,
                            }
                        )
                return docs

            def _fast_sat(**kw: Any) -> list[dict[str, Any]]:
                recs = copy.deepcopy(sat_recs)
                dual = kw.get("dual_ledger")
                existing = kw.get("existing_records_by_case") or {}
                inc_p = kw.get("incremental_jsonl_path")
                for r in recs:
                    cid = str(r["case_id"])
                    if cid in existing:
                        continue
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": "saturation",
                                "item_id": cid,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                    if inc_p is not None:
                        p2.append_fsync_jsonl(inc_p, r)
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": "saturation",
                                "item_id": cid,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(r),
                                "ts_unix_s": 2.0,
                            }
                        )
                return recs

            def _fast_coding(**kw: Any) -> list[dict[str, Any]]:
                recs = copy.deepcopy(coding_recs)
                dual = kw.get("dual_ledger")
                existing = kw.get("existing_tasks_by_id") or {}
                inc_p = kw.get("incremental_jsonl_path")
                for r in recs:
                    tid = str(r["task_id"])
                    if tid in existing:
                        continue
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": "coding",
                                "item_id": tid,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                    if inc_p is not None:
                        p2.append_fsync_jsonl(inc_p, r)
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": "coding",
                                "item_id": tid,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(r),
                                "ts_unix_s": 2.0,
                            }
                        )
                return recs

            def _fast_serving(**kw: Any) -> dict[str, dict[str, Any]]:
                dual = kw.get("dual_ledger")
                out_s: dict[str, dict[str, Any]] = {}
                for scen, rec in srv_recs.items():
                    rec_c = copy.deepcopy(rec)
                    if dual is not None:
                        dual.append(
                            {
                                "kind": "item_start",
                                "stage": f"serving:{scen}",
                                "item_id": scen,
                                "attempt_idx": 0,
                                "ts_unix_s": 1.0,
                            }
                        )
                        dual.append(
                            {
                                "kind": "item_done",
                                "stage": f"serving:{scen}",
                                "item_id": scen,
                                "attempt_idx": 0,
                                "receipt_sha256": p2.canonical_json_sha256(rec_c),
                                "ts_unix_s": 2.0,
                            }
                        )
                    out_s[scen] = rec_c
                return out_s

            hold_cli_base = [
                "run-holdout",
                "--holdout-manifest",
                str(hold_m_p),
                "--dev-manifest",
                str(dev_m_p),
                "--dev-receipts",
                str(dev_r_p),
                "--dev-lock",
                str(dev_lock_p),
                "--stock-binary",
                str(stock_bin),
                "--candidate-binary",
                str(cand_bin),
                "--model-root",
                str(model_root),
                "--machine-id",
                "Mac17,16",
                "--coding-tasks",
                str(coding_p),
                "--capacity-1m",
                str(cap1m_p),
                "--capacity-4x256k",
                str(cap4x_p),
                "--serving-tree",
                str(srv_root),
                "--out-dir",
                str(out_res),
                "--ledger-dir",
                str(ledger_res),
            ]
            with (
                mock.patch.object(p2, "CANONICAL_LOCK_DIR_DEFAULT", canon_res),
                mock.patch.object(p2, "detect_hardware_model", return_value="Mac17,16"),
                mock.patch.object(
                    p2,
                    "collect_macos_process_table",
                    return_value=[(1, "/sbin/launchd", "/sbin/launchd")],
                ),
                mock.patch.object(
                    p2,
                    "preflight_validate_run",
                    return_value=("Mac17,16", ["Mac17,16:128k", "Mac17,16:256k"]),
                ),
                mock.patch.object(p2, "run_timing_cell_live", side_effect=_fast_timing),
                mock.patch.object(p2, "run_oracle_cell_live", side_effect=_fast_oracle),
                mock.patch.object(p2, "run_needle_cell_live", side_effect=_fast_needle),
                mock.patch.object(
                    p2, "run_saturation_cell_live", side_effect=_fast_sat
                ),
                mock.patch.object(
                    p2, "run_coding_guardrail_live", side_effect=_fast_coding
                ),
                mock.patch.object(
                    p2,
                    "run_capacity_1m_live",
                    side_effect=lambda **_k: copy.deepcopy(cap_recs["1m"]),
                ),
                mock.patch.object(
                    p2,
                    "run_concurrent_4x256k_live",
                    side_effect=lambda **kw: (
                        {
                            "in_overlap_status_snapshot": copy.deepcopy(
                                cap_recs["4x256k"][
                                    "resident_in_overlap_status_snapshot"
                                ]
                            )
                        }
                        if kw.get("arm_id") == "stock_resident_int8"
                        else copy.deepcopy(cap_recs["4x256k"])
                    ),
                ),
                mock.patch.object(
                    p2,
                    "run_oracle_admission_probe_live",
                    side_effect=lambda **_k: copy.deepcopy(adm_probe["Mac17,6"]),
                ),
                mock.patch.object(
                    p2, "run_serving_gates_live", side_effect=_fast_serving
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    p2.main(hold_cli_base)

                ckpt_mid = p2.load_strict_json(out_res / "holdout_results.json")
                self.assertIsNone(ckpt_mid["failed_error"])
                res_id = ckpt_mid["run_reservation_id"]
                self.assertTrue(
                    any(
                        e.get("kind") == "stage_paused_clean"
                        and e.get("pause_reason") == "operator_interrupt"
                        and e.get("exception_type") == "KeyboardInterrupt"
                        for e in ckpt_mid["holdout_ledger_receipts"]["Mac17,16:128k"][
                            "ledger_entries"
                        ]
                    )
                )

                # Resume via CLI --resume-reservation <id> to completion!
                rc_res = p2.main(hold_cli_base + ["--resume-reservation", res_id])
                self.assertEqual(rc_res, 0)

            resumed_1mac = p2.load_strict_json(out_res / "holdout_results.json")
            self.assertEqual(resumed_1mac["stage"], "complete")
            self.assertIsNone(resumed_1mac["failed_error"])
            self.assertTrue(
                any(
                    e.get("kind") == "stage_paused_clean"
                    and e.get("pause_reason") == "operator_interrupt"
                    and e.get("exception_type") == "KeyboardInterrupt"
                    for e in resumed_1mac["holdout_ledger_receipts"]["Mac17,16:128k"][
                        "ledger_entries"
                    ]
                )
            )

            # End-to-end evaluation on 1 Mac (Mac17,16 resumed) -> INCOMPLETE_PENDING_MAC17_6!
            ev_1mac = p2.evaluate_track2_holdout(
                manifest=resumed_1mac["manifest"],
                timing_tetrads_by_cell=resumed_1mac["timing_tetrads_by_cell"],
                oracle_docs_by_cell=resumed_1mac["oracle_docs_by_cell"],
                needle_docs_by_cell=resumed_1mac["needle_docs_by_cell"],
                coding_task_receipts=resumed_1mac["coding_task_receipts"],
                capacity_receipts=resumed_1mac["capacity_receipts"],
                serving_raw_receipts=resumed_1mac["serving_raw_receipts"],
                saturation_records=resumed_1mac["saturation_records"],
                oracle_admission_probe=adm_probe,
                holdout_ledger_receipts=resumed_1mac["holdout_ledger_receipts"],
                dev_lock=dev_lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(
                ev_1mac["verdict"],
                "INCOMPLETE_PENDING_MAC17_6",
                msg=json.dumps(
                    {
                        k: v.get("status") if isinstance(v, dict) else v
                        for k, v in ev_1mac.items()
                        if k != "cells"
                    },
                    default=str,
                ),
            )

            # Merge matching Mac17,6 Holdout cells while preserving the real resumed Mac17,16 ledger -> PROMOTE!
            m4_ledgers = _make_holdout_ledger_receipts(
                ["Mac17,6:128k", "Mac17,6:256k"],
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                dev_lock_sha256=dev_lock["lock_sha256"],
                timing_tetrads_by_cell={
                    k: tets_by_cell[k] for k in ("Mac17,6:128k", "Mac17,6:256k")
                },
                oracle_docs_by_cell={
                    k: oracles_by_cell[k] for k in ("Mac17,6:128k", "Mac17,6:256k")
                },
                needle_docs_by_cell={
                    k: needles_by_cell[k] for k in ("Mac17,6:128k", "Mac17,6:256k")
                },
            )
            combined_2mac = copy.deepcopy(resumed_1mac)
            for ck in ("Mac17,6:128k", "Mac17,6:256k"):
                combined_2mac["timing_tetrads_by_cell"][ck] = tets_by_cell[ck]
                combined_2mac["oracle_docs_by_cell"][ck] = oracles_by_cell[ck]
                combined_2mac["needle_docs_by_cell"][ck] = needles_by_cell[ck]
                combined_2mac["holdout_ledger_receipts"][ck] = m4_ledgers[ck]
            combined_2mac["oracle_admission_probe"] = adm_probe

            ev_2mac = p2.evaluate_track2_holdout(
                manifest=combined_2mac["manifest"],
                timing_tetrads_by_cell=combined_2mac["timing_tetrads_by_cell"],
                oracle_docs_by_cell=combined_2mac["oracle_docs_by_cell"],
                needle_docs_by_cell=combined_2mac["needle_docs_by_cell"],
                coding_task_receipts=combined_2mac["coding_task_receipts"],
                capacity_receipts=combined_2mac["capacity_receipts"],
                serving_raw_receipts=combined_2mac["serving_raw_receipts"],
                saturation_records=combined_2mac["saturation_records"],
                oracle_admission_probe=combined_2mac["oracle_admission_probe"],
                holdout_ledger_receipts=combined_2mac["holdout_ledger_receipts"],
                dev_lock=dev_lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(ev_2mac["verdict"], "PROMOTE")

            # Also verify evaluate-holdout CLI returns 0 (PROMOTE) on the combined resumed 2-Mac bundle!
            bundle_p = tmp / "combined_2mac_bundle.json"
            verdict_out_p = tmp / "verdict_2mac.json"
            p2.atomic_write_json(bundle_p, combined_2mac)
            self.assertEqual(
                p2.main(
                    [
                        "evaluate-holdout",
                        "--bundle",
                        str(bundle_p),
                        "--dev-manifest",
                        str(dev_m_p),
                        "--dev-receipts",
                        str(dev_r_p),
                        "--dev-lock",
                        str(dev_lock_p),
                        "--out",
                        str(verdict_out_p),
                    ]
                ),
                0,
            )
            self.assertEqual(p2.load_strict_json(verdict_out_p)["verdict"], "PROMOTE")

    def test_explicit_four_arm_dev_without_all_selected_and_matched_shuffled_controls(
        self,
    ) -> None:
        """Explicit 4-arm Dev (B16/B32 union + matched B16/B32 Shuffled, no 32K-capped All-Selected) locks cleanly and enforces per-block-size Shuffled controls."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            fake_idx = tmp / "dcbox-indexer"
            fake_idx.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            os.chmod(fake_idx, 0o700)
            idx_sha = p2.sha256_file(fake_idx)

            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=50)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=950)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=20261228,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b16_union_int8",
                    "dcbox_b32_union_int8",
                    "dcbox_shuffled_b16_int8",
                    "dcbox_shuffled_b32_int8",
                ),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)
            # Duplicate passing Shuffled control into matched B32 slot and verify NO dcbox_all_* is present.
            good_r["arms"]["dcbox_shuffled_b32_int8"] = copy.deepcopy(
                good_r["arms"]["dcbox_shuffled_b16_int8"]
            )
            self.assertNotIn("dcbox_all_b16_int8", good_r["arms"])
            self.assertNotIn("dcbox_all_b32_int8", good_r["arms"])

            lock = p2.evaluate_dev_screening(dev_m, good_r, draws=200)
            self.assertEqual(lock["selected_arm_id"], "dcbox_b16_union_int8")
            self.assertEqual(
                sorted(lock["screened_arms"]),
                ["dcbox_b16_union_int8", "dcbox_b32_union_int8"],
            )

            # Dropping a planned Shuffled control fails closed with MISSING_REQUIRED_CONTROLS.
            missing_shuf = copy.deepcopy(good_r)
            del missing_shuf["arms"]["dcbox_shuffled_b32_int8"]
            with self.assertRaisesRegex(ValueError, "MISSING_REQUIRED_CONTROLS"):
                p2.evaluate_dev_screening(dev_m, missing_shuf, draws=200)

            # Matched block-size Shuffled check: if B16's oracle KL is no better than dcbox_shuffled_b16_int8
            # (even while still better than dcbox_shuffled_b32_int8), B16 must fail beats_shuffled and B32 locks!
            shuf_tie = copy.deepcopy(good_r)
            for ck in ("Mac17,16:128k", "Mac17,16:256k"):
                for doc in shuf_tie["arms"]["dcbox_shuffled_b16_int8"]["cells"][ck][
                    "oracle_docs"
                ]:
                    doc["mean_kl"] = 0.004
                for doc in shuf_tie["arms"]["dcbox_shuffled_b32_int8"]["cells"][ck][
                    "oracle_docs"
                ]:
                    doc["mean_kl"] = 0.40
                for doc in shuf_tie["arms"]["dcbox_b16_union_int8"]["cells"][ck][
                    "oracle_docs"
                ]:
                    doc["mean_kl"] = 0.005
                for doc in shuf_tie["arms"]["dcbox_b32_union_int8"]["cells"][ck][
                    "oracle_docs"
                ]:
                    doc["mean_kl"] = 0.006
            lock_matched = p2.evaluate_dev_screening(dev_m, shuf_tie, draws=200)
            self.assertEqual(lock_matched["selected_arm_id"], "dcbox_b32_union_int8")

    def test_saturation_persistent_block_cache_hits_and_resident_controls(
        self,
    ) -> None:
        """Persistent-session KvBlockCache RAM hits (hits>0, read=0) pass cold_saturation, resident/empty controls are exempt from cold SSD reads, and disabled/zero-activity DC-Box still fails closed."""
        arm = p2.ARM_CONFIGS["dcbox_b32_union_int8"]
        slot_b = p2.MUSE_SLOT_BYTES_V2[("int8", 32)]
        # 1) Direct verify_dcbox_status_delta unit checks for allow_block_cache_hits.
        before = _real_status_fixture(
            build_id=CAND_BID,
            dcbox_active=True,
            dcbox_mode="union",
            dcbox_far_boxes=64,
            slot_bytes=slot_b,
            decode_done_n=1,
        )
        after_ram_hit = copy.deepcopy(before)
        after_ram_hit["kv_spill"]["requests"]["spill"] += 1
        after_ram_hit["kv_spill"]["block_cache"]["hits"] += 128
        # read & read_bytes intentionally stay unchanged (100% RAM cache hit).

        # Default (strict single-slot timing/needle/coding): MUST still fail closed on read_delta == 0!
        strict_delta = p2.verify_dcbox_status_delta(
            before, after_ram_hit, arm=arm, expected_build_id=CAND_BID
        )
        self.assertFalse(strict_delta["valid"])
        self.assertIn("zero cold block_cache.read", strict_delta["reason"])

        # Persistent-session cold_saturation (allow_block_cache_hits=True): PASSES on hits_delta > 0!
        hit_delta = p2.verify_dcbox_status_delta(
            before,
            after_ram_hit,
            arm=arm,
            expected_build_id=CAND_BID,
            require_spill_activity=True,
            allow_block_cache_hits=True,
        )
        self.assertTrue(hit_delta["valid"], msg=hit_delta["reason"])
        self.assertEqual(hit_delta["hits_delta"], 128)
        self.assertEqual(hit_delta["read_delta"], 0)

        # Zero hits AND zero reads on cold_saturation MUST still fail closed!
        after_zero = copy.deepcopy(before)
        after_zero["kv_spill"]["requests"]["spill"] += 1
        zero_delta = p2.verify_dcbox_status_delta(
            before,
            after_zero,
            arm=arm,
            expected_build_id=CAND_BID,
            require_spill_activity=True,
            allow_block_cache_hits=True,
        )
        self.assertFalse(zero_delta["valid"])

        # Zero spilled/index pages (bypassed spilling) MUST still fail closed!
        after_unspilled = copy.deepcopy(after_ram_hit)
        after_unspilled["kv_spill"]["pages"]["spilled"] = 0
        after_unspilled["kv_spill"]["pages"]["index"] = 0
        self.assertFalse(
            p2.verify_dcbox_status_delta(
                before,
                after_unspilled,
                arm=arm,
                expected_build_id=CAND_BID,
                require_spill_activity=True,
                allow_block_cache_hits=True,
            )["valid"]
        )

        # Resident/empty control (require_spill_activity=False) passes with zero hits/reads
        # BUT STILL fails closed if dcbox_mode or read_failures is corrupted!
        self.assertTrue(
            p2.verify_dcbox_status_delta(
                before,
                after_zero,
                arm=arm,
                expected_build_id=CAND_BID,
                require_spill_activity=False,
            )["valid"]
        )
        after_bad_mode = copy.deepcopy(after_zero)
        after_bad_mode["kv_spill"]["dcbox_mode"] = "shuffled"
        self.assertFalse(
            p2.verify_dcbox_status_delta(
                before,
                after_bad_mode,
                arm=arm,
                expected_build_id=CAND_BID,
                require_spill_activity=False,
            )["valid"]
        )

        # 2) Live run_saturation_cell_live reproduction of persistent-cache sequence:
        #    case 1 (cold dispersed): SSD miss (read>0, hits>0)
        #    case 2 (cold clustered): KvBlockCache RAM hit (read=0, read_bytes=0, hits>0)
        #    cases 3..5 (hot_positive, dense_resident, negative_absent): read=0, hits=0
        #    case 6 (no_context): read=0, hits=0
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            codec = p2.DeterministicReversibleCodec(vocab_size=300)

            def _warm_cache_mutator(doc: dict[str, Any], dec_n: int) -> None:
                if "kv_spill" not in doc:
                    return
                if dec_n == 0:
                    doc["kv_spill"]["block_cache"]["read"] = 0
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 0
                    doc["kv_spill"]["block_cache"]["hits"] = 0
                elif dec_n == 1:
                    # First cold dispersed case misses SSD and warms KvBlockCache.
                    doc["kv_spill"]["block_cache"]["read"] = 32
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 32 * 2112
                    doc["kv_spill"]["block_cache"]["hits"] = 64
                elif dec_n == 2:
                    # Second cold clustered case hits warm KvBlockCache in RAM (read delta == 0!).
                    doc["kv_spill"]["block_cache"]["read"] = 32
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 32 * 2112
                    doc["kv_spill"]["block_cache"]["hits"] = 192
                else:
                    # Resident hot/dense/negative_absent/no_context: zero cold reads AND zero cold hits.
                    doc["kv_spill"]["block_cache"]["read"] = 32
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 32 * 2112
                    doc["kv_spill"]["block_cache"]["hits"] = 192

            def _factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        dcbox_mode="union",
                        dcbox_far_boxes=64,
                        slot_bytes=slot_b,
                        vocab_size=300,
                        codec=codec,
                        status_mutator=_warm_cache_mutator,
                    ),
                    startup_timeout=10.0,
                )

            recs = p2.run_saturation_cell_live(
                arm_id="dcbox_b32_union_int8",
                binary=cand_bin,
                model_root=model_root,
                contexts=("256k",),
                seed=20261228,
                expected_build_id=CAND_BID,
                runtime_factory=_factory,
                tokenizer=codec,
                verify_artifacts=False,
                diagnostic=True,
                skip_process_preflight=True,
                n_cold_values=(8,),
                n_hot_values=(8,),
                n_dense_values=(8,),
                vocab_size=300,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=0.5,
                    cpu_ok=True,
                ),
            )
            self.assertEqual(len(recs), 6)
            by_cid = {r["case_id"]: r for r in recs}
            for cid, r in by_cid.items():
                self.assertTrue(r["ok"], msg=f"{cid} failed: {r.get('failure_kind')}")
            self.assertGreater(
                by_cid["sat_256k_cold_dispersed_n8"]["spill_read_delta"], 0
            )
            self.assertEqual(
                by_cid["sat_256k_cold_clustered_n8"]["spill_read_delta"], 0
            )
            self.assertGreater(
                by_cid["sat_256k_cold_clustered_n8"]["spill_hits_delta"], 0
            )
            self.assertEqual(by_cid["sat_256k_hot_positive_n8"]["tp"], 8)
            self.assertEqual(by_cid["sat_256k_dense_resident_n8"]["tp"], 8)
            self.assertTrue(by_cid["sat_256k_negative_absent"]["ok"])

            # Negative control: cold_saturation with zero hits AND zero reads MUST fail closed!
            def _dead_cold_mutator(doc: dict[str, Any], _dec_n: int) -> None:
                if "kv_spill" in doc:
                    doc["kv_spill"]["block_cache"]["read"] = 0
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 0
                    doc["kv_spill"]["block_cache"]["hits"] = 0

            def _dead_factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        dcbox_mode="union",
                        dcbox_far_boxes=64,
                        slot_bytes=slot_b,
                        vocab_size=300,
                        codec=codec,
                        status_mutator=_dead_cold_mutator,
                    ),
                    startup_timeout=10.0,
                )

            bad_recs = p2.run_saturation_cell_live(
                arm_id="dcbox_b32_union_int8",
                binary=cand_bin,
                model_root=model_root,
                contexts=("256k",),
                seed=20261228,
                expected_build_id=CAND_BID,
                runtime_factory=_dead_factory,
                tokenizer=codec,
                verify_artifacts=False,
                diagnostic=True,
                skip_process_preflight=True,
                max_items=1,
                n_cold_values=(8,),
                n_hot_values=(),
                n_dense_values=(),
                vocab_size=300,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=0.5,
                    cpu_ok=True,
                ),
            )
            self.assertFalse(bad_recs[0]["ok"])
            self.assertIn("zero cold block_cache", bad_recs[0]["failure_kind"])

            # Resident/empty prefix controls (hot_positive_control, dense_resident_control,
            # negative_absent) STILL require positive spill/index residency & request conversion
            # (only `no_context` is exempt from spill residency/conversion!).
            def _no_spill_residency_mutator(doc: dict[str, Any], _dec_n: int) -> None:
                if "kv_spill" in doc:
                    doc["kv_spill"]["pages"]["spilled"] = 0
                    doc["kv_spill"]["pages"]["index"] = 0
                    doc["kv_spill"]["requests"]["spill"] = 0
                    doc["kv_spill"]["requests"]["converted"] = 0
                    doc["kv_spill"]["block_cache"]["read"] = 0
                    doc["kv_spill"]["block_cache"]["read_bytes"] = 0
                    doc["kv_spill"]["block_cache"]["hits"] = 0

            def _no_spill_factory(
                _cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        dcbox_mode="union",
                        dcbox_far_boxes=64,
                        slot_bytes=slot_b,
                        vocab_size=300,
                        codec=codec,
                        status_mutator=_no_spill_residency_mutator,
                    ),
                    startup_timeout=10.0,
                )

            no_spill_recs = p2.run_saturation_cell_live(
                arm_id="dcbox_b32_union_int8",
                binary=cand_bin,
                model_root=model_root,
                contexts=("256k",),
                seed=20261228,
                expected_build_id=CAND_BID,
                runtime_factory=_no_spill_factory,
                tokenizer=codec,
                verify_artifacts=False,
                diagnostic=True,
                skip_process_preflight=True,
                n_cold_values=(),
                n_hot_values=(8,),
                n_dense_values=(8,),
                vocab_size=300,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=0.5,
                    cpu_ok=True,
                ),
            )
            ns_by_cid = {r["case_id"]: r for r in no_spill_recs}
            for must_fail_cid in (
                "sat_256k_hot_positive_n8",
                "sat_256k_dense_resident_n8",
                "sat_256k_negative_absent",
            ):
                self.assertFalse(ns_by_cid[must_fail_cid]["ok"])
                self.assertIn(
                    "zero spilled/index pages",
                    str(ns_by_cid[must_fail_cid]["failure_kind"]),
                )
            # Only `no_context` (short 31-token prompt) passes with 0 spilled/index pages!
            self.assertTrue(ns_by_cid["sat_256k_no_context"]["ok"])

    def test_kfar_scaled_arms_cross_manifest_baseline_cache_and_zero_waste_dev_reuse(
        self,
    ) -> None:
        """Context-scaled and explicit K_far arms emit exact native flags, enforce exact (B, K_far) Shuffled controls, verify strict prior-manifest pins on reuse and baseline cache, and validate saturation/coding/serving K_far."""
        # 1) Verify CLI flag emission for fixed and context-scaled K_far arms (including scaled Shuffled controls).
        for arm_id, ctx, exp_kfar in (
            ("dcbox_b32_k192_union_int8", 131_072, "192"),
            ("dcbox_b32_k192_union_int8", 262_144, "192"),
            ("dcbox_b32_k256_union_int8", 262_144, "256"),
            ("dcbox_b16_k256_union_int8", 262_144, "256"),
            ("dcbox_b32_kscale192_union_int8", 131_072, "64"),
            ("dcbox_b32_kscale192_union_int8", 262_144, "192"),
            ("dcbox_b32_kscale192_union_int8", 1_048_576, "192"),
            ("dcbox_b32_kscale256_union_int8", 131_072, "64"),
            ("dcbox_b32_kscale256_union_int8", 262_144, "256"),
            ("dcbox_shuffled_b32_k192_int8", 262_144, "192"),
            ("dcbox_shuffled_b32_k256_int8", 262_144, "256"),
            ("dcbox_shuffled_b16_k256_int8", 262_144, "256"),
            ("dcbox_shuffled_b32_kscale192_int8", 131_072, "64"),
            ("dcbox_shuffled_b32_kscale192_int8", 262_144, "192"),
            ("dcbox_shuffled_b32_kscale256_int8", 131_072, "64"),
            ("dcbox_shuffled_b32_kscale256_int8", 262_144, "256"),
        ):
            cmd = p2.build_native_command(
                "/opt/bin/splash", "/opt/models/muse", arm_id, max_context=ctx
            )
            self.assertEqual(cmd[cmd.index("--kv-dcbox-far-boxes") + 1], exp_kfar)

        # Shared saturation case-context helper agrees on 128K boundary (N<=128 -> K=64; N>=256 -> K=192).
        kscale192_arm = p2.ARM_CONFIGS["dcbox_b32_kscale192_union_int8"]
        for n_low in (0, 8, 32, 64, 128):
            self.assertEqual(
                p2.saturation_case_effective_far_boxes(
                    kscale192_arm, context_id="128k", n_facts=n_low
                ),
                64,
            )
        for n_hi in (256, 512, 768):
            self.assertEqual(
                p2.saturation_case_effective_far_boxes(
                    kscale192_arm, context_id="128k", n_facts=n_hi
                ),
                192,
            )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            fake_idx = tmp / "dcbox-indexer"
            fake_idx.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            os.chmod(fake_idx, 0o700)
            idx_sha = p2.sha256_file(fake_idx)
            codec = p2.DeterministicReversibleCodec(vocab_size=300)

            # 2) Build initial and updated Dev manifests & verify exact (B, effective_K) Shuffled enforcement.
            dev_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=200)
            dev_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=1200)
            dev_256[0] = dataclasses.replace(
                dev_256[0],
                tokens=tuple(((200 + j * 11) % 280) + 10 for j in range(260_096)),
            )
            m_r1 = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=20261228,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=("dcbox_b32_union_int8", "dcbox_shuffled_b32_int8"),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            # Loose same-B fallback (only dcbox_shuffled_b32_int8 at K=64 for kscale192) MUST fail at plan!
            with self.assertRaisesRegex(ValueError, "MISSING_REQUIRED_CONTROLS"):
                p2.build_frozen_split_manifest(
                    split="dev",
                    machines=("Mac17,16",),
                    contexts=("128k", "256k"),
                    seed=20261228,
                    workload_source="real_corpus",
                    corpus_by_context={"128k": dev_128, "256k": dev_256},
                    arm_artifacts=arm_artifacts,
                    planned_arms=(
                        "dcbox_b32_kscale192_union_int8",
                        "dcbox_shuffled_b32_int8",
                    ),
                    dcbox_indexer_binary_sha256=idx_sha,
                )

            m_r2 = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=20261228,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_128, "256k": dev_256},
                arm_artifacts=arm_artifacts,
                planned_arms=(
                    "dcbox_b32_kscale192_union_int8",
                    "dcbox_b32_k192_union_int8",
                    "dcbox_shuffled_b32_kscale192_int8",
                    "dcbox_shuffled_b32_k192_int8",
                ),
                dcbox_indexer_binary_sha256=idx_sha,
            )
            self.assertNotEqual(m_r1["manifest_sha256"], m_r2["manifest_sha256"])

            # 3) Verify run_saturation_cell_live splits context-scaled arm into 2 per-K_far sessions (64 & 192).
            seen_sat_kfars: list[int] = []

            def _sat_scale_factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                kfar_val = int(cmd[cmd.index("--kv-dcbox-far-boxes") + 1])
                seen_sat_kfars.append(kfar_val)
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda kf=kfar_val: _PipeFakeProcess(
                        build_id=CAND_BID,
                        dcbox_active=True,
                        dcbox_mode="union",
                        dcbox_far_boxes=kf,
                        slot_bytes=p2.MUSE_SLOT_BYTES_V2[("int8", 32)],
                        vocab_size=300,
                        codec=codec,
                    ),
                    startup_timeout=10.0,
                )

            scale_sat = p2.run_saturation_cell_live(
                arm_id="dcbox_b32_kscale192_union_int8",
                binary=cand_bin,
                model_root=model_root,
                contexts=("128k", "256k"),
                seed=20261228,
                manifest=m_r2,
                expected_build_id=CAND_BID,
                runtime_factory=_sat_scale_factory,
                tokenizer=codec,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                n_cold_values=(8,),
                n_hot_values=(),
                n_dense_values=(),
                vocab_size=300,
                probe_env=lambda: p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=0.5,
                    cpu_ok=True,
                ),
            )
            self.assertEqual(seen_sat_kfars, [64, 192])
            self.assertEqual(
                {r["context_id"]: r["dcbox_far_boxes_observed"] for r in scale_sat},
                {"128k": 64, "256k": 192},
            )

            # 4) Verify cross-manifest _baseline_oracle_cache pins, tamper rejection, and legacy pin binding.
            shared_ora_cache = tmp / "shared_baseline_oracle_cache"
            stock_ora_launches = 0

            def _ora_factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                nonlocal stock_ora_launches
                is_dc = "--kv-dcbox" in cmd
                if not is_dc:
                    stock_ora_launches += 1
                kf = (
                    int(cmd[cmd.index("--kv-dcbox-far-boxes") + 1])
                    if "--kv-dcbox-far-boxes" in cmd
                    else 128
                )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda dc=is_dc, kfv=kf: _PipeFakeProcess(
                        build_id=(CAND_BID if dc else STOCK_BID),
                        dcbox_active=dc,
                        dcbox_mode="union",
                        dcbox_far_boxes=kfv,
                        slot_bytes=p2.MUSE_SLOT_BYTES_V2[("int8", 32)],
                        vocab_size=300,
                        logit_offset=(0.01 if dc else 0.0),
                    ),
                    startup_timeout=10.0,
                )

            w256 = m_r1["cells"]["Mac17,16:256k"]["workloads"][0]
            corpus_256 = {d.document_id: d.tokens for d in dev_256}
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_union_int8",
                manifest=m_r1,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
            )
            self.assertEqual(stock_ora_launches, 1)

            # Verify saved cache metadata writes real `model_sha256` & full Stock artifact pins.
            _, meta_p = p2._baseline_oracle_cache_paths(
                shared_ora_cache,
                cell_name="Mac17,16:256k",
                kv_format="int8",
                doc_id=w256["document_id"],
            )
            saved_meta = p2.load_strict_json(meta_p)
            self.assertEqual(
                saved_meta["model_sha256"],
                arm_artifacts["stock_resident_int8"]["model_sha256"],
            )
            self.assertNotIn("model_manifest_sha256", saved_meta)
            for ck, pk in p2.ORACLE_CACHE_REQUIRED_PIN_PAIRS:
                self.assertEqual(
                    saved_meta[ck], arm_artifacts["stock_resident_int8"][pk]
                )

            # Different updated Dev manifest SHA with identical Stock pins -> STILL 0 extra Stock launches!
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
            )
            self.assertEqual(stock_ora_launches, 1)

            # Strip inline pins to simulate a legacy cache entry: MUST miss WITHOUT reuse_dev_manifest!
            legacy_meta = {
                k: v
                for k, v in saved_meta.items()
                if k not in {ck for ck, _ in p2.ORACLE_CACHE_REQUIRED_PIN_PAIRS}
                and k not in {ck for ck, _ in p2.ORACLE_CACHE_OPTIONAL_PIN_PAIRS}
            }
            p2.atomic_write_json(meta_p, legacy_meta)
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
            )
            self.assertEqual(stock_ora_launches, 2)

            # Legacy cache entry WITH cryptographically bound `reuse_dev_manifest=m_r1` -> CACHE HIT (0 extra launches),
            # even when mtime_ns/path-only `local_model_json_sha256` differs (while `portable_config_sha256` matches)!
            p2.atomic_write_json(meta_p, legacy_meta)
            m_r2_local_mtime = copy.deepcopy(m_r2)
            for pin_entry in m_r2_local_mtime["arm_artifacts"].values():
                pin_entry["local_model_json_sha256"] = "e" * 64
            m_r2_local_mtime["manifest_sha256"] = p2.canonical_manifest_sha256(
                m_r2_local_mtime
            )
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2_local_mtime,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
                reuse_dev_manifest=m_r1,
            )
            self.assertEqual(stock_ora_launches, 2)

            # Mixed-metadata regression: missing newer pin (`metallib_sha256`) with non-conflicting
            # present pins + verified `reuse_dev_manifest=m_r1` + changed `local_model_json_sha256` -> CACHE HIT!
            partial_valid_meta = dict(saved_meta)
            partial_valid_meta.pop("metallib_sha256", None)
            partial_valid_meta["local_model_json_sha256"] = "d" * 64
            p2.atomic_write_json(meta_p, partial_valid_meta)
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2_local_mtime,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
                reuse_dev_manifest=m_r1,
            )
            self.assertEqual(stock_ora_launches, 2)

            # Mixed-metadata regression: missing `metallib_sha256` combined with ANY conflicting present
            # content pin MUST fail closed (CACHE MISS) even when `reuse_dev_manifest=m_r1` is supplied!
            expected_launches = 2
            for conflict_key, bad_val in (
                ("portable_config_sha256", "0" * 64),
                ("stock_binary_sha256", "0" * 64),
                ("binary_sha256", "0" * 64),
                ("model_sha256", "0" * 64),
                ("draft_sha256", "0" * 64),
                ("tokenizer_sha256", "0" * 64),
                ("assistant_model_sha256", "0" * 64),
                ("assistant_config_sha256", "0" * 64),
                ("expected_build_id", "src-" + ("7" * 64)),
            ):
                mixed_conflict = dict(partial_valid_meta)
                mixed_conflict[conflict_key] = bad_val
                p2.atomic_write_json(meta_p, mixed_conflict)
                p2.run_oracle_cell_live(
                    cell_name="Mac17,16:256k",
                    workloads=[w256],
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    base_arm_id="stock_resident_int8",
                    cand_arm_id="dcbox_b32_kscale192_union_int8",
                    manifest=m_r2_local_mtime,
                    corpus_tokens_by_doc=corpus_256,
                    positions_per_doc=8,
                    vocab_size=300,
                    runtime_factory=_ora_factory,
                    verify_artifacts=True,
                    diagnostic=False,
                    skip_process_preflight=True,
                    baseline_cache_dir=shared_ora_cache,
                    reuse_dev_manifest=m_r1,
                )
                expected_launches += 1
                self.assertEqual(
                    stock_ora_launches,
                    expected_launches,
                    msg=f"mixed legacy metadata with conflicting {conflict_key} must miss cache",
                )

            # Changed `model_sha256` or `portable_config_sha256` on inline-pinned cache entry -> CACHE MISS!
            meta_bad_model = dict(saved_meta)
            meta_bad_model["model_sha256"] = "0" * 64
            p2.atomic_write_json(meta_p, meta_bad_model)
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
            )
            expected_launches += 1
            self.assertEqual(stock_ora_launches, expected_launches)

            meta_bad_cfg = dict(saved_meta)
            meta_bad_cfg["portable_config_sha256"] = "0" * 64
            p2.atomic_write_json(meta_p, meta_bad_cfg)
            p2.run_oracle_cell_live(
                cell_name="Mac17,16:256k",
                workloads=[w256],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                base_arm_id="stock_resident_int8",
                cand_arm_id="dcbox_b32_kscale192_union_int8",
                manifest=m_r2,
                corpus_tokens_by_doc=corpus_256,
                positions_per_doc=8,
                vocab_size=300,
                runtime_factory=_ora_factory,
                verify_artifacts=True,
                diagnostic=False,
                skip_process_preflight=True,
                baseline_cache_dir=shared_ora_cache,
            )
            expected_launches += 1
            self.assertEqual(stock_ora_launches, expected_launches)

            # 5) Verify _extract_reusable_dev_receipts strict prior_manifest binding, exact 14-case 128K
            #    saturation reuse on kscale192, scaled Shuffled reuse, and fail-closed rejection on any pin drift.
            r1_receipts = _make_raw_dev_receipts_passing(
                m_r1, selected_arm="dcbox_b32_union_int8"
            )
            r1_receipts["arms"]["dcbox_b32_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ][5]["thermally_inconclusive"] = True
            for aid_r1 in ("dcbox_b32_union_int8", "dcbox_shuffled_b32_int8"):
                for srec in r1_receipts["arms"][aid_r1]["saturation_records"]:
                    srec["quiet"] = True
                    srec["thermal_ok"] = True
                    srec["restarts_delta"] = 0
                    srec["infra_fault"] = None
            r1_receipts["arms"]["dcbox_b32_union_int8"]["saturation_records"][0][
                "ok"
            ] = False

            tets_ks, ora_ks, sat_ks, prov_ks = p2._extract_reusable_dev_receipts(
                r1_receipts,
                dev_manifest=m_r2,
                prior_manifest=m_r1,
                machine_id="Mac17,16",
                target_arm_id="dcbox_b32_kscale192_union_int8",
                target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                sat_ctxs=("128k", "256k"),
                diagnostic=False,
            )
            # kscale192 matches dcbox_b32_union_int8 at 128K (K_far=64) ONLY where case total_ctx <= 131,072!
            # Of 21 128K cases: 6 have N in {256,512,768} (pt+ot > 131,072 -> K=192, NOT reused) and 1 is ok=False -> 14 reused!
            self.assertEqual(list(tets_ks.keys()), ["Mac17,16:128k"])
            self.assertEqual(len(tets_ks["Mac17,16:128k"]), 11)
            self.assertEqual(len(ora_ks["Mac17,16:128k"]), 12)
            self.assertNotIn("Mac17,16:256k", ora_ks)
            self.assertEqual(len(sat_ks), 14)
            self.assertTrue(all(r["context_id"] == "128k" for r in sat_ks.values()))
            self.assertTrue(
                all(r["dcbox_far_boxes_observed"] == 64 for r in sat_ks.values())
            )
            self.assertEqual(len(prov_ks["timing_cells"]["Mac17,16:128k"]), 11)

            # Matched scaled Shuffled control reuses 12/12 128K oracle docs & 15/21 K=64 128K sat cases!
            _, ora_shuf_ks, sat_shuf_ks, _ = p2._extract_reusable_dev_receipts(
                r1_receipts,
                dev_manifest=m_r2,
                prior_manifest=m_r1,
                machine_id="Mac17,16",
                target_arm_id="dcbox_shuffled_b32_kscale192_int8",
                target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                sat_ctxs=("128k", "256k"),
                diagnostic=False,
            )
            self.assertEqual(len(ora_shuf_ks["Mac17,16:128k"]), 12)
            self.assertNotIn("Mac17,16:256k", ora_shuf_ks)
            self.assertEqual(len(sat_shuf_ks), 15)

            # Synthetic mismatched dcbox_far_boxes_observed=7 MUST be excluded from reuse!
            r1_k7 = copy.deepcopy(r1_receipts)
            r1_k7["arms"]["dcbox_b32_union_int8"]["saturation_records"][1][
                "dcbox_far_boxes_observed"
            ] = 7
            _, _, sat_k7, _ = p2._extract_reusable_dev_receipts(
                r1_k7,
                dev_manifest=m_r2,
                prior_manifest=m_r1,
                machine_id="Mac17,16",
                target_arm_id="dcbox_b32_kscale192_union_int8",
                target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                sat_ctxs=("128k", "256k"),
                diagnostic=False,
            )
            self.assertEqual(len(sat_k7), 13)

            # Fixed dcbox_b32_k192_union_int8 (K_far=192 at BOTH 128K & 256K) reuses ZERO from K_far=64!
            tets_fix, ora_fix, sat_fix, _ = p2._extract_reusable_dev_receipts(
                r1_receipts,
                dev_manifest=m_r2,
                prior_manifest=m_r1,
                machine_id="Mac17,16",
                target_arm_id="dcbox_b32_k192_union_int8",
                target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                sat_ctxs=("128k", "256k"),
                diagnostic=False,
            )
            self.assertEqual(tets_fix, {})
            self.assertEqual(ora_fix, {})
            self.assertEqual(sat_fix, {})

            # mtime_ns/path-only `local_model_json_sha256` drift (with identical `portable_config_sha256`
            # and all other cryptographic pins) STILL reuses cleanly!
            t_mt, o_mt, s_mt, _ = p2._extract_reusable_dev_receipts(
                r1_receipts,
                dev_manifest=m_r2_local_mtime,
                prior_manifest=m_r1,
                machine_id="Mac17,16",
                target_arm_id="dcbox_b32_kscale192_union_int8",
                target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                sat_ctxs=("128k", "256k"),
                diagnostic=False,
            )
            self.assertEqual(len(t_mt["Mac17,16:128k"]), 11)
            self.assertEqual(len(o_mt["Mac17,16:128k"]), 12)
            self.assertEqual(len(s_mt), 14)

            # Missing prior_manifest OR ANY portable content pin drift (weights, portable_config,
            # metallib, stock_build_id, candidate_build_id, seed) MUST fail-closed with ZERO reused items!
            pin_drift_cases: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
                ("missing_prior_manifest", m_r2, None),
            ]
            for label, mut in (
                (
                    "changed_model_sha256",
                    lambda m: m["arm_artifacts"][
                        "dcbox_b32_kscale192_union_int8"
                    ].__setitem__("model_sha256", "0" * 64),
                ),
                (
                    "changed_portable_config_sha256",
                    lambda m: m["arm_artifacts"][
                        "dcbox_b32_kscale192_union_int8"
                    ].__setitem__("portable_config_sha256", "0" * 64),
                ),
                (
                    "changed_stock_metallib",
                    lambda m: m["arm_artifacts"]["stock_resident_int8"].__setitem__(
                        "metallib_sha256", "0" * 64
                    ),
                ),
                (
                    "changed_stock_build_id",
                    lambda m: m.__setitem__("stock_build_id", "src-" + ("8" * 64)),
                ),
                (
                    "changed_candidate_build_id",
                    lambda m: m.__setitem__("candidate_build_id", "src-" + ("9" * 64)),
                ),
                ("changed_seed", lambda m: m.__setitem__("seed", 999_999)),
            ):
                m_mut = copy.deepcopy(m_r2)
                mut(m_mut)
                pin_drift_cases.append((label, m_mut, m_r1))

            for label, m_test, pm_test in pin_drift_cases:
                t_b, o_b, s_b, _ = p2._extract_reusable_dev_receipts(
                    r1_receipts,
                    dev_manifest=m_test,
                    prior_manifest=pm_test,
                    machine_id="Mac17,16",
                    target_arm_id="dcbox_b32_kscale192_union_int8",
                    target_cells=("Mac17,16:128k", "Mac17,16:256k"),
                    sat_ctxs=("128k", "256k"),
                    diagnostic=False,
                )
                self.assertEqual(t_b, {}, msg=label)
                self.assertEqual(o_b, {}, msg=label)
                self.assertEqual(s_b, {}, msg=label)

            # run_dev_suite refuses reuse_dev_receipts without reuse_dev_manifest!
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.run_dev_suite(
                    dev_manifest=m_r2,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "dev_no_pm",
                    reuse_dev_receipts=r1_receipts,
                    reuse_dev_manifest=None,
                )

            # 6) End-to-end evaluate_dev_screening + synthetic observed K=7 rejection + Holdout pin enforcement.
            r2_passing = _make_raw_dev_receipts_passing(
                m_r2,
                selected_arm="dcbox_b32_kscale192_union_int8",
                arms_to_include=m_r2["planned_arms"],
            )
            for tet in r2_passing["arms"]["dcbox_b32_kscale192_union_int8"]["cells"][
                "Mac17,16:128k"
            ]["timing_tetrads"]:
                for cr in tet["cand_runs"]:
                    cr["dcbox_far_boxes_observed"] = 64
                for att in tet["attempts"]:
                    for cr in att["cand_runs"]:
                        cr["dcbox_far_boxes_observed"] = 64
            lock_r2 = p2.evaluate_dev_screening(m_r2, r2_passing, draws=200)
            self.assertEqual(
                lock_r2["selected_arm_id"], "dcbox_b32_kscale192_union_int8"
            )

            # Synthetic dcbox_far_boxes_observed=7 on a saturation record MUST fail evaluate_dev_screening!
            r2_bad_k7 = copy.deepcopy(r2_passing)
            r2_bad_k7["arms"]["dcbox_b32_kscale192_union_int8"]["saturation_records"][
                0
            ]["dcbox_far_boxes_observed"] = 7
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(m_r2, r2_bad_k7, draws=200)

            # evaluate_dev_screening with holdout_manifest missing winner pins MUST fail closed!
            hold_docs = _make_corpus_docs("hold", "128k", 24, 129_024, offset=8000)
            hold_m_missing_pin = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=20261229,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_docs},
                arm_artifacts=arm_artifacts,
                planned_arms=("dcbox_b16_union_int8",),
                dev_manifest_sha256=m_r2["manifest_sha256"],
                holdout_assets=_make_holdout_asset_pins_schema(),
            )
            with self.assertRaisesRegex(ValueError, "HOLD_INCOMPLETE_DEV_EVIDENCE"):
                p2.evaluate_dev_screening(
                    m_r2,
                    r2_passing,
                    holdout_manifest=hold_m_missing_pin,
                    draws=200,
                )

            # 7) Serving wrapper + evaluate_serving_gates + evaluate_coding_guardrail context-scaled K_far!
            echo_bin = tmp / "fake_splash_echo.sh"
            echo_bin.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            os.chmod(echo_bin, 0o700)
            scaled_wrap = p2.create_dcbox_serving_binary_wrapper(
                tmp / "wrap_kscale",
                candidate_binary=echo_bin,
                arm=kscale192_arm,
            )
            for ctx_arg, exp_k in (("131072", "64"), ("262144", "192")):
                out_argv = subprocess.check_output(
                    [
                        str(scaled_wrap),
                        "serve-native",
                        "/opt/models/muse",
                        ctx_arg,
                        "auto",
                    ],
                    text=True,
                ).splitlines()
                self.assertEqual(
                    out_argv[out_argv.index("--kv-dcbox-far-boxes") + 1], exp_k
                )

            srv_ks = _make_serving_raw_receipts(
                arm_id="dcbox_b32_kscale192_union_int8", wrapped_clients_shape=True
            )
            for srec in srv_ks.values():
                for snap_wrap in srec["status_snapshots"]:
                    snap_wrap["status"]["maximum_context_tokens"] = 131_072
                    snap_wrap["status"]["kv_spill"]["dcbox_far_boxes"] = 64
                for part_snaps in (srec.get("status_snapshots_by_part") or {}).values():
                    for snap_wrap in part_snaps:
                        snap_wrap["status"]["maximum_context_tokens"] = 131_072
                        snap_wrap["status"]["kv_spill"]["dcbox_far_boxes"] = 64
            self.assertEqual(
                p2.evaluate_serving_gates(
                    srv_ks, locked_arm=kscale192_arm, expected_cand_build_id=CAND_BID
                )["status"],
                "PASS",
            )
            srv_ks_bad = copy.deepcopy(srv_ks)
            srv_ks_bad["churn"]["status_snapshots"][0]["status"]["kv_spill"][
                "dcbox_far_boxes"
            ] = 192
            self.assertEqual(
                p2.evaluate_serving_gates(
                    srv_ks_bad,
                    locked_arm=kscale192_arm,
                    expected_cand_build_id=CAND_BID,
                )["status"],
                "FAIL",
            )
            srv_ks_no_ctx = copy.deepcopy(srv_ks)
            srv_ks_no_ctx["churn"]["status_snapshots"][0]["status"].pop(
                "maximum_context_tokens"
            )
            self.assertEqual(
                p2.evaluate_serving_gates(
                    srv_ks_no_ctx,
                    locked_arm=kscale192_arm,
                    expected_cand_build_id=CAND_BID,
                )["status"],
                "FAIL",
            )

            code_ks = _make_coding_receipts(
                24,
                manifest_sha256=hold_m_missing_pin["manifest_sha256"],
                arm_id="dcbox_b32_kscale192_union_int8",
                kv_format="int8",
            )
            for crec in code_ks:
                crec["max_context_tokens"] = 131_072
                crec["dcbox_far_boxes_observed"] = 64
            self.assertEqual(
                p2.evaluate_coding_guardrail(
                    code_ks,
                    expected_manifest_sha256=hold_m_missing_pin["manifest_sha256"],
                    expected_arm_id="dcbox_b32_kscale192_union_int8",
                    expected_arm=kscale192_arm,
                    expected_cand_build_id=CAND_BID,
                    expected_base_build_id=STOCK_BID,
                    expected_kv_format="int8",
                )["status"],
                "PASS",
            )
            code_ks_bad = copy.deepcopy(code_ks)
            code_ks_bad[0]["dcbox_far_boxes_observed"] = 192
            self.assertEqual(
                p2.evaluate_coding_guardrail(
                    code_ks_bad,
                    expected_manifest_sha256=hold_m_missing_pin["manifest_sha256"],
                    expected_arm_id="dcbox_b32_kscale192_union_int8",
                    expected_arm=kscale192_arm,
                    expected_cand_build_id=CAND_BID,
                    expected_base_build_id=STOCK_BID,
                    expected_kv_format="int8",
                )["status"],
                "FAIL",
            )


if __name__ == "__main__":
    unittest.main()
