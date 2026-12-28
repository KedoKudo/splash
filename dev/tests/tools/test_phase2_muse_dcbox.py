"""Unit, FakeFactory, golden-status, and adversarial negative tests for dev/benchmarks/phase2_muse_dcbox.py."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Sequence

from dev.benchmarks import phase2_muse_dcbox as p2
from dev.tests import native_peer
from server import protocol as wire
from server import runtime as native_runtime

STOCK_BID = p2.STOCK_9B9C018A_BUILD_ID
CAND_BID = p2.CANDIDATE_PHASE2B_BUILD_ID
REPO_ROOT = Path(__file__).resolve().parents[3]
STATUS_GOLDEN_PATH = REPO_ROOT / "dev" / "tests" / "engine" / "status_golden.json"


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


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
) -> dict[str, Any]:
    """Build a realistic Status.cpp JSON payload derived directly from status_golden.json."""
    base = json.loads(STATUS_GOLDEN_PATH.read_text(encoding="utf-8"))
    base["ready"] = True
    base["thermal_state"] = "nominal"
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
        else [4_352 + k * 8_000 for k in range(p2.ORACLE_DEFAULT_POSITIONS_PER_DOC)]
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


def _make_needle_docs(prefix: str, n_docs: int = 52) -> list[dict[str, Any]]:
    return [
        {
            "document_id": f"{prefix}_n_{i:03d}",
            "prompt_sha256": hashlib.sha256(
                f"{prefix}:needle:{i}".encode()
            ).hexdigest(),
            "queries": [
                {
                    "query_id": f"{prefix}_n_{i:03d}_q{q}",
                    "base_correct": True,
                    "cand_correct": True,
                }
                for q in range(4)
            ],
        }
        for i in range(n_docs)
    ]


def _make_coding_receipts(
    n_tasks: int = 24, *, kv_format: str = "int8"
) -> list[dict[str, Any]]:
    return [
        {
            "task_id": f"code_task_{i:02d}",
            "prompt_sha256": hashlib.sha256(f"coding:{i}".encode()).hexdigest(),
            "engine_succeeded": True,
            "cand_crash": False,
            "cand_timeout": False,
            "base_crash": False,
            "base_pass": i < 18,
            "cand_pass": i < 18,
            "candidate_build_id_observed": CAND_BID,
            "kv_format_observed": kv_format,
            "base_verifier": {
                "exit_code": 0 if i < 18 else 1,
                "stdout_sha256": hashlib.sha256(f"b_out:{i}".encode()).hexdigest(),
                "wall_s": 1.25,
            },
            "cand_verifier": {
                "exit_code": 0 if i < 18 else 1,
                "stdout_sha256": hashlib.sha256(f"c_out:{i}".encode()).hexdigest(),
                "wall_s": 1.30,
            },
        }
        for i in range(n_tasks)
    ]


def _make_serving_raw_receipts(
    *,
    arm_id: str = "dcbox_b16_union_int8",
    build_id: str = CAND_BID,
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
    out: dict[str, Any] = {}
    for scen in p2.REQUIRED_SERVING_SCENARIOS:
        out[scen] = {
            "meta": {"scenario": scen, "label": f"dcbox_{scen}"},
            "out_text": "step 1 ok\nstep 2 ok\nDONE\n",
            "check_exit_code": 0,
            "check_stdout": f"scenario={scen}\ncheck: PASS\n",
            "status_snapshots": [copy.deepcopy(snap)],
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
    tmp: Path, machine_id: str = "Mac17,16"
) -> tuple[Path, Path, Path, dict[str, dict[str, Any]]]:
    model_root = tmp / "muse_model"
    (model_root / "target").mkdir(parents=True)
    (model_root / "draft").mkdir(parents=True)
    (model_root / "tokenizer").mkdir(parents=True)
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
                        "bytes": 16,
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
        # Distinct first-page 32-token prefixes per context_id and document index.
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
    """Build complete raw-receipt dev_receipts.json matching schema_version 3."""
    target_cells = sorted(
        ck for ck in dev_manifest["cells"] if p2.parse_cell_key(ck)[0] == machine_id
    )
    arms_list = list(
        arms_to_include
        if arms_to_include is not None
        else (selected_arm, "dcbox_b32_union_int8", "dcbox_shuffled_b16_int8")
    )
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
        sat_recs = [
            {
                "case_id": f"sat_128k_cold_dispersed_n{n}",
                "control_kind": "cold_saturation",
                "placement": "dispersed",
                "n_facts": n,
                "tp": (n // 5) if is_shuf else (n if is_win else max(1, (n * 4) // 5)),
                "fp": 0,
                "fn": (
                    n - (n // 5)
                    if is_shuf
                    else (0 if is_win else n - max(1, (n * 4) // 5))
                ),
                "ok": True,
            }
            for n in (8, 32, 64, 128)
        ]
        arms_out[arm_id] = {"cells": cell_map, "saturation_records": sat_recs}

    return {
        "schema_version": 3,
        "dev_manifest_sha256": dev_manifest["manifest_sha256"],
        "machine_id": machine_id,
        "dcbox_score_gqa": {
            "exit_code": 0,
            "b16_ms": 0.412,
            "b32_ms": 0.231,
            "stdout_sha256": hashlib.sha256(b"dcbox_indexer_test: PASS").hexdigest(),
        },
        "arms": arms_out,
    }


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
    ) -> None:
        self.pid = 999_001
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
        return _real_status_fixture(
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
        )

    def _handle_request(self, frame: wire.RequestFrame, lane_idx: int) -> None:
        if frame.score_tokens:
            self._send(
                wire.StartEvent(
                    request_id=frame.request_id,
                    lane=lane_idx,
                    matched_prompt_tokens=0,
                )
            )
            # Faithfully model C++ prefill: history_stream advances ONLY when prefix > 4,096 tokens
            # (or in explicit short diagnostic tests), while block_cache.read stays 0!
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
            # Actually read incoming prompt tokens to see if `[FACT_k: NONCE]` records were planted!
            decoded_prompt = self._codec.decode(frame.prompt_tokens)
            planted = p2.parse_emitted_fact_nonces(decoded_prompt)
            if planted and self._dcbox_mode == "shuffled":
                # Shuffled mode degrades retrieval recall to 20%.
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
                # Hold all 4 concurrent lanes AFTER first emit so overlap sampler sees active_lanes == 4!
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
                # Respect real Splash wire protocol max TokensEvent payload (< 4096 tokens/frame).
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
    def test_p1_1_prefill_history_stream_vs_decode_block_cache_and_4096_boundary(
        self,
    ) -> None:
        """Prefill oracle passes on history_stream-only delta at pos > 4096 and fails at pos <= 4096."""
        arm = p2.ARM_CONFIGS["dcbox_b16_union_int8"]
        before = _real_status_fixture(
            build_id=CAND_BID,
            dcbox_active=True,
            decode_done_n=0,
            prefill_hs_pages=0,
            prefill_hs_bytes=0,
            prefill_hs_cmds=0,
        )
        # Only history_stream advanced (block_cache.read stays 0!) — exact C++ prefill behavior.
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

        # Same history_stream-only pair MUST fail decode mode (which requires block_cache.read > 0).
        bad_decode = p2.verify_dcbox_status_delta(
            before,
            after_prefill,
            arm=arm,
            expected_build_id=CAND_BID,
            require_spill_activity=True,
            activity_mode="decode",
        )
        self.assertFalse(bad_decode["valid"])

        # Live FakeFactory prefill scoring: prefix <= 4096 raises ValueError; prefix > 4096 succeeds via history_stream!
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
                "/opt/splash", "/opt/muse", "dcbox_b16_union_int8", max_context=8192
            )
            with p2.NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=_factory,
                expected_build_id=CAND_BID,
                skip_process_preflight=True,
            ) as sess:
                # pos <= 4096 rejected fail-closed!
                with self.assertRaises(ValueError):
                    sess.score_full_vocab_position(
                        [10] * 4_096,
                        arm=arm,
                        vocab_size=300,
                        require_spill_activity=True,
                    )
                # pos = 4352 (> 4096) passes with history_stream > 0 and block_cache.read == 0!
                vec, delta = sess.score_full_vocab_position(
                    [10] * 4_352,
                    arm=arm,
                    vocab_size=300,
                    require_spill_activity=True,
                )
                self.assertEqual(vec.shape, (300,))
                self.assertGreater(delta["history_stream_pages_delta"], 0)
                self.assertEqual(delta["read_delta"], 0)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

        # evaluate_oracle_quality rejects pos <= 4096 and rejects 0 history_stream delta.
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

    def test_p1_2_input_reading_saturation_n768_controls_and_error_rejection(
        self,
    ) -> None:
        """Input-reading FakeFactory achieves 100% recall at N_cold=768, 0 on absent/no-context, fails on error."""
        codec = p2.DeterministicReversibleCodec(token_offset=1000, vocab_size=4096)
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
            # N_cold = 768 dispersed & clustered achieve 100% recall (768/768 TP, 0 FN, 0 FP)!
            c768 = by_kind["sat_128k_cold_dispersed_n768"]
            self.assertTrue(c768["ok"])
            self.assertEqual(c768["tp"], 768)
            self.assertEqual(c768["fn"], 0)
            self.assertEqual(c768["fp"], 0)
            self.assertEqual(c768["max_output_tokens"], 12_288)
            # Negative absent and no_context controls emit 0 facts.
            self.assertEqual(by_kind["sat_128k_negative_absent"]["tp"], 0)
            self.assertEqual(by_kind["sat_128k_no_context"]["tp"], 0)

            # Failed/errored request MUST yield status="FAIL" (never silent 0% recall).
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
            )
            self.assertFalse(err_recs[0]["ok"])
            ev_err = p2.evaluate_saturation_curve(err_recs, k_far_boxes=128, draws=100)
            self.assertEqual(ev_err["status"], "FAIL")

    def test_p1_3_bf16_baseline_pinning_and_upfront_preflight_blocks_before_launch(
        self,
    ) -> None:
        """BF16 candidates auto-pin stock_resident_bf16; wrong machine or missing pin aborts before 1st launch."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            # Removing stock_resident_bf16 when a BF16 candidate is planned MUST fail fail-closed!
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
                )

            # With complete pins, planned_arms automatically includes stock_resident_bf16.
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
                planned_arms=("dcbox_b16_union_bf16",),
            )
            self.assertIn("stock_resident_bf16", dev_m["planned_arms"])

            # Wrong machine_id fails preflight BEFORE spawning any runtime subprocess (0 launches).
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

    def test_p1_4_strict_raw_dev_eval_thermal_256k_diagnostic_and_gqa_probe(
        self,
    ) -> None:
        """evaluate-dev rejects thermally inconclusive 256K, missing metrics, diagnostic input, and missing Shuffled."""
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
            )
            good_r = _make_raw_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(dev_m, good_r, draws=200)
            self.assertEqual(lock["selected_arm_id"], "dcbox_b16_union_int8")
            self.assertEqual(lock["selected_kv_format"], "int8")
            self.assertEqual(lock["baseline_arm_id"], "stock_resident_int8")

            # 1) Thermally inconclusive 256K Dev cell MUST block dev_lock emission!
            hot_256 = copy.deepcopy(good_r)
            hot_256["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:256k"][
                "timing_tetrads"
            ][0]["thermally_inconclusive"] = True
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, hot_256, draws=200)

            # 2) Missing acceptance_drop_pp (drafted_tokens=0 -> no default fallback!) MUST fail!
            no_acc = copy.deepcopy(good_r)
            for tet in no_acc["arms"]["dcbox_b16_union_int8"]["cells"]["Mac17,16:128k"][
                "timing_tetrads"
            ]:
                tet["cand_runs"][0]["drafted_tokens"] = 0
                tet["cand_runs"][0]["accepted_draft_tokens"] = 0
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, no_acc, draws=200)

            # 3) Diagnostic Dev manifest rejected by default (confirmatory).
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

            # 4) Missing Shuffled negative control rejected.
            no_shuf = copy.deepcopy(good_r)
            no_shuf["arms"].pop("dcbox_shuffled_b16_int8")
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, no_shuf, draws=200)

            # 5) Mismatched machine_id or missing dcbox_score_gqa rejected.
            bad_mac = copy.deepcopy(good_r)
            bad_mac["machine_id"] = "Mac17,6"
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, bad_mac, draws=200)

            no_gqa = copy.deepcopy(good_r)
            no_gqa.pop("dcbox_score_gqa")
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, no_gqa, draws=200)

            # 6) Verify dcbox_score_gqa probe parses real dcbox-indexer stdout format.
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

    def test_p1_5_preflight_does_not_burn_reservation_and_canonical_lock_blocks_fresh_ledger_dir(
        self,
    ) -> None:
        """Preflight failure leaves reservation unburned; replay with fresh --ledger-dir still raises."""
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
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        emit_delay_s=0.001,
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

            # Trigger preflight failure (wrong target_machine_id) -> MUST NOT burn canonical lock!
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

            # First valid run succeeds and consumes canonical reservation.
            p2.run_holdout_suite(
                holdout_manifest=hold_diag,
                dev_manifest=dev_diag,
                dev_receipts=dev_r,
                dev_lock=lock,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "hold_ok",
                ledger_dir=ledger_a,
                corpus_tokens_by_doc=diag_corpus,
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

            # Replay with a BRAND-NEW --ledger-dir (ledger_b) MUST STILL raise HoldoutAlreadyConsumedError!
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

    def test_p1_6_in_overlap_4x256k_sampling_and_dcbox_serving_wrapper_proof(
        self,
    ) -> None:
        """4x256K samples /status strictly during 4-lane overlap; serving wrapper injects & proves dcbox_mode."""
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
                verify_artifacts=True,
                diagnostic=True,
                skip_process_preflight=True,
            )
            self.assertIsNotNone(cap_live["in_overlap_status_snapshot"])
            self.assertEqual(
                cap_live["in_overlap_status_snapshot"]["state"]["active_lanes"], 4
            )
            self.assertEqual(cap_live["in_overlap_finished_lanes"], 0)
            cap_live["resident_in_overlap_status_snapshot"] = _real_status_fixture(
                build_id=STOCK_BID,
                dcbox_active=False,
                kv_allocated_bytes=12 * (1 << 30),
                active_lanes=4,
            )
            ev_ok = p2.evaluate_capacity_cell(
                cap_live,
                cell_kind="4x256k",
                expected_arm_id="dcbox_b16_union_int8",
                expected_cand_build_id=CAND_BID,
                expected_base_build_id=STOCK_BID,
                expected_kv_format="int8",
                diagnostic=True,
            )
            self.assertEqual(ev_ok["status"], "PASS", ev_ok.get("failures"))

            # Reject post-completion snapshot (active_lanes < 4 or finished_lanes > 0).
            post_only = copy.deepcopy(cap_live)
            post_only["in_overlap_finished_lanes"] = 2
            self.assertEqual(
                p2.evaluate_capacity_cell(
                    post_only, cell_kind="4x256k", diagnostic=True
                )["status"],
                "FAIL",
            )

            # Verify serving binary wrapper actually injects exact locked DC-Box flags & strips old kv-format.
            echo_bin = tmp / "fake_splash_echo.sh"
            echo_bin.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            os.chmod(echo_bin, 0o700)
            wrapper = p2.create_dcbox_serving_binary_wrapper(
                tmp / "wrap",
                candidate_binary=echo_bin,
                arm=p2.ARM_CONFIGS["dcbox_b16_union_bf16"],
            )
            out_lines = subprocess.check_output(
                [
                    str(wrapper),
                    "serve-native",
                    "/opt/muse",
                    "--kv-format",
                    "int8",
                    "--max-context",
                    "262144",
                ],
                text=True,
            ).splitlines()
            self.assertEqual(out_lines[0], "serve-native")
            self.assertEqual(out_lines[1], "/opt/muse")
            self.assertEqual(out_lines[out_lines.index("--kv-format") + 1], "bf16")
            self.assertEqual(out_lines[out_lines.index("--kv-dcbox") + 1], "16")
            self.assertEqual(out_lines[out_lines.index("--kv-dcbox-mode") + 1], "union")
            self.assertEqual(
                out_lines[out_lines.index("--kv-dcbox-far-boxes") + 1], "128"
            )
            self.assertEqual(out_lines[out_lines.index("--verify-rows") + 1], "all")

            # Serving gates reject mismatched /status.kv_spill.dcbox_mode!
            bad_srv = _make_serving_raw_receipts(arm_id="dcbox_b16_union_int8")
            bad_srv["churn"]["status_snapshots"][0]["kv_spill"]["dcbox_mode"] = "all"
            ev_srv = p2.evaluate_serving_gates(
                bad_srv,
                locked_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                expected_cand_build_id=CAND_BID,
            )
            self.assertEqual(ev_srv["status"], "FAIL")

    def test_p1_7_all_false_promote_gaps_blocked_and_shared_prefix_hygiene(
        self,
    ) -> None:
        """Off-manifest cells, 24/30 workloads, noisy windows, exit -9, wrong-build cap, BF16-vs-INT8 all fail."""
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
            )
            # Holdout manifest has 30 workloads on Mac17,16:128k and NO Mac17,6 cells.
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

            # 1) BF16 winner evaluated against stock_resident_int8 -> FAIL_MANIFEST_CONTAMINATION!
            bf16_vs_int8 = p2.evaluate_track2_holdout(
                manifest=hold_m_30,
                timing_tetrads_by_cell={},
                oracle_docs_by_cell={},
                needle_docs_by_cell={},
                dev_lock=lock_bf16,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                base_arm_id="stock_resident_int8",
                draws=100,
            )
            self.assertEqual(bf16_vs_int8["verdict"], "FAIL_MANIFEST_CONTAMINATION")

            # 2) Off-manifest Mac17,6 cell rejected -> FAIL_MANIFEST_CONTAMINATION!
            off_m = p2.evaluate_track2_holdout(
                manifest=hold_m_30,
                timing_tetrads_by_cell={"Mac17,6:128k": []},
                oracle_docs_by_cell={},
                needle_docs_by_cell={},
                dev_lock=lock_bf16,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=100,
            )
            self.assertEqual(off_m["verdict"], "FAIL_MANIFEST_CONTAMINATION")

            # 3) Completing only 24 of 30 frozen manifest workloads MUST return HOLD_INCOMPLETE!
            tets_24_of_30 = _make_tetrads_for_cell(
                hold_m_30["cells"]["Mac17,16:128k"]["workloads"][:24],
                100.0,
                96.0,
                cand_arm_id="dcbox_b16_union_bf16",
            )
            ev_24_30 = p2.evaluate_timing_cell(
                tets_24_of_30,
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

            # 4) All-noisy timing attempt (quiet=False) -> THERMALLY_INCONCLUSIVE (never PASS)!
            tets_30 = _make_tetrads_for_cell(
                hold_m_30["cells"]["Mac17,16:128k"]["workloads"],
                100.0,
                96.0,
                cand_arm_id="dcbox_b16_union_bf16",
            )
            noisy_att = p2.TetradAttempt(
                attempt_index=0,
                quiet=False,
                probe_errors=(),
                base_runs=tets_30[0].base_runs,
                cand_runs=tets_30[0].cand_runs,
                slot_windows=_quiet_slot_windows(tets_30[0].order, thermal_ok=False),
            )
            tets_30[0] = p2.TetradResult(
                workload_id=tets_30[0].workload_id,
                order=tets_30[0].order,
                base_runs=tets_30[0].base_runs,
                cand_runs=tets_30[0].cand_runs,
                thermally_inconclusive=False,
                attempts=(noisy_att,),
            )
            ev_noisy = p2.evaluate_timing_cell(
                tets_30,
                base_arm=p2.ARM_CONFIGS["stock_resident_bf16"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_bf16"],
                alpha_adj=0.0125,
                draws=100,
            )
            self.assertEqual(ev_noisy["status"], "THERMALLY_INCONCLUSIVE")

            # 5) Coding exit_code = -9 (SIGKILL) and missing explicit crash fields rejected!
            code_sig = _make_coding_receipts(24, kv_format="bf16")
            code_sig[0]["cand_verifier"]["exit_code"] = -9
            code_sig[0]["cand_pass"] = False
            self.assertEqual(
                p2.evaluate_coding_guardrail(code_sig)["status"], "HOLD_NO_GO"
            )
            code_missing = _make_coding_receipts(24, kv_format="bf16")
            code_missing[0].pop("cand_crash")
            self.assertEqual(
                p2.evaluate_coding_guardrail(code_missing)["status"], "FAIL"
            )

            # 6) Wrong-build resident capacity snapshot rejected!
            cap_bad = _make_capacity_receipts(arm_id="dcbox_b16_union_bf16")
            cap_bad["4x256k"]["resident_in_overlap_status_snapshot"]["identity"][
                "cache"
            ]["build_id"] = CAND_BID
            ev_cap_bad = p2.evaluate_capacity_cell(
                cap_bad["4x256k"],
                cell_kind="4x256k",
                expected_arm_id="dcbox_b16_union_bf16",
                expected_cand_build_id=CAND_BID,
                expected_base_build_id=STOCK_BID,
                expected_kv_format="bf16",
            )
            self.assertEqual(ev_cap_bad["status"], "FAIL")

            # 7) Cross-context first-page 32-token prefix reuse rejected!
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

    def test_end_to_end_2mac_promote_m5_m4_and_1mac_pending(self) -> None:
        """Complete raw-receipt Holdout: Mac17,16-only -> INCOMPLETE_PENDING_MAC17_6; 2-Mac M_2=5 & M_2=4 -> PROMOTE."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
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
            n_mini = {ck: _make_needle_docs(ck) for ck in mini_cells}

            mini_only = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_mini,
                oracle_docs_by_cell=o_mini,
                needle_docs_by_cell=n_mini,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(mini_only["verdict"], "INCOMPLETE_PENDING_MAC17_6")

            # Add Mac17,6 with 512K admitted -> M_2 = 5 -> PROMOTE.
            max_5 = ("Mac17,6:128k", "Mac17,6:256k", "Mac17,6:512k")
            t_all = dict(t_mini)
            o_all = dict(o_mini)
            n_all = dict(n_mini)
            for ck in max_5:
                t_all[ck] = _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 120.0, 115.0
                )
                o_all[ck] = _make_oracle_docs_for_cell(hold_m["cells"][ck]["workloads"])
                n_all[ck] = _make_needle_docs(ck)

            prom_5 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_all,
                oracle_docs_by_cell=o_all,
                needle_docs_by_cell=n_all,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(admitted_512k=True),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(prom_5["verdict"], "PROMOTE")
            self.assertEqual(prom_5["m_hypotheses"], 5)

            # With Mac17,6:512k verified MemoryGovernor refusal -> M_2 = 4 -> PROMOTE.
            t_4 = {k: v for k, v in t_all.items() if k != "Mac17,6:512k"}
            o_4 = {k: v for k, v in o_all.items() if k != "Mac17,6:512k"}
            n_4 = {k: v for k, v in n_all.items() if k != "Mac17,6:512k"}
            prom_4 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_4,
                oracle_docs_by_cell=o_4,
                needle_docs_by_cell=n_4,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(
                    admitted_512k=False, refusal_verified=True
                ),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(prom_4["verdict"], "PROMOTE")
            self.assertEqual(prom_4["m_hypotheses"], 4)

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

        # Mixed baseline admission (47/48 pass at 0.5x + 1/48 refused) -> BLOCKED_MIXED_BASELINE_ADMISSION.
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

        # Verify run_holdout_suite executes ALL producers end-to-end (timing, oracle, needle, sat, coding, 1m, 4x256k, admission, serving).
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
                        emit_delay_s=0.001,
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
            # Confirm EVERY producer populated the Holdout bundle cleanly!
            self.assertIn("Mac17,16:128k", bundle["timing_tetrads_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["oracle_docs_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["needle_docs_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["holdout_ledger_receipts"])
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

        if p2.git_commit_exists(REPO_ROOT, p2.CANDIDATE_PHASE2B_COMMIT):
            self.assertEqual(
                p2.compute_git_commit_build_id(REPO_ROOT, p2.CANDIDATE_PHASE2B_COMMIT),
                p2.CANDIDATE_PHASE2B_BUILD_ID,
            )

        # Space-safe server conflict detection & owned scratch cleanup fence.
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
                    cache_salt="verify-burst-test",
                    expected_build_id=CAND_BID,
                )
                self.assertTrue(sample.ok, sample.failure_kind)
                self.assertEqual(sample.verify_emit_burst_count, 6)
                self.assertEqual(sample.draft_cycles, 6)
                self.assertIsNotNone(sample.verify_burst_emit_gap_p99_ms)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)


if __name__ == "__main__":
    unittest.main()
