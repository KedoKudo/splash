"""Unit, FakeFactory, golden-status, and adversarial negative tests for dev/benchmarks/phase2_muse_dcbox.py."""

from __future__ import annotations

import copy
import hashlib
import json
import os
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
    slot_bytes: int = p2.MUSE_SLOT_BYTES_V2[("int8", 16)],
    done_n: int = 1,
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

    if dcbox_active:
        base["memory_plan"]["budget"]["kv_spill"] = {
            "dense_pages": p2.DCBOX_DENSE_PAGES,
            "window_pages": 4,
            "group_pages": 128,
            "slot_bytes": slot_bytes,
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
        base["kv_spill"]["requests"]["spill"] = done_n
        base["kv_spill"]["requests"]["converted"] = 0
        base["kv_spill"]["pages"]["spilled"] = 256 * max(1, done_n)
        base["kv_spill"]["pages"]["index"] = 256 * max(1, done_n)
        base["kv_spill"]["write_through"]["pages"] = 256 * done_n
        base["kv_spill"]["block_cache"]["bytes"] = block_cache_bytes
        base["kv_spill"]["block_cache"]["read"] = 32 * done_n
        base["kv_spill"]["block_cache"]["read_bytes"] = 32 * 2112 * done_n
        base["kv_spill"]["block_cache"]["hits"] = 64 * done_n
        base["kv_spill"]["block_cache"]["read_failures"] = read_failures
        base["kv_spill"]["history_stream"]["staging_bytes"] = staging_bytes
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
        kv_format_observed="int8",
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
    mode: str = "union",
    far_boxes: int = 128,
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
        kv_format_observed="int8",
        slot_bytes_observed=p2.MUSE_SLOT_BYTES_V2[("int8", 16)],
    )


def _quiet_env_window(
    *, logical_cpus: int = 14, raw_ps: float = 4.0, n_samples: int = 3
) -> dict[str, Any]:
    samples = [
        p2.EnvironmentSample(
            thermal_ok=True,
            thermal_reason="nominal",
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
    order: str, *, logical_cpus: int = 14, raw_ps: float = 4.0, n_samples: int = 3
) -> tuple[dict[str, Any], ...]:
    windows: list[dict[str, Any]] = []
    for slot_idx, arm_letter in enumerate(order):
        summary = _quiet_env_window(
            logical_cpus=logical_cpus, raw_ps=raw_ps, n_samples=n_samples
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
    base_verify_ms: float = 12.0,
    cand_verify_ms: float = 13.0,
    base_accepted: int = 150,
    cand_accepted: int = 149,
    jitter: float = 0.004,
) -> list[p2.TetradResult]:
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
            accepted=base_accepted,
        )
        b1 = _resident_sample(
            base_tps / j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=base_verify_ms / j,
            tokens_sha=tsha,
            accepted=base_accepted,
        )
        c0 = _dcbox_sample(
            cand_tps * j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=cand_verify_ms * j,
            tokens_sha=tsha,
            accepted=cand_accepted,
        )
        c1 = _dcbox_sample(
            cand_tps / j,
            prompt_tokens=pt,
            completion_tokens=ot,
            verify_ms=cand_verify_ms / j,
            tokens_sha=tsha,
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
) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for i, w in enumerate(workloads):
        eps = ((i % 5) - 2) * 0.0002
        docs.append(
            {
                "document_id": w["document_id"],
                "tokens_sha256": w["tokens_sha256"],
                "tokens": 64,
                "mean_kl": max(0.0, mean_kl + eps),
                "doc_p99_kl": max(0.0, doc_p99_kl + eps * 2.0),
                "mean_dnll": mean_dnll + eps * 0.5,
                "top1_agreement": min(1.0, top1 + eps * 0.2),
                "base_acceptance_rate": 0.75,
                "cand_acceptance_rate": 0.75 - (acc_drop_pp / 100.0),
                "spill_read_delta": 32,
                "spill_read_bytes_delta": 65_536,
                "spill_read_failures_delta": 0,
                "dense_pages_observed": p2.DCBOX_DENSE_PAGES,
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


def _make_coding_receipts(n_tasks: int = 24) -> list[dict[str, Any]]:
    return [
        {
            "task_id": f"code_task_{i:02d}",
            "prompt_sha256": hashlib.sha256(f"coding:{i}".encode()).hexdigest(),
            "base_pass": i < 18,
            "cand_pass": i < 18,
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


def _make_serving_raw_receipts() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scen in p2.REQUIRED_SERVING_SCENARIOS:
        out[scen] = {
            "meta": {"scenario": scen, "label": f"dcbox_{scen}"},
            "out_text": "step 1 ok\nstep 2 ok\nDONE\n",
            "check_exit_code": 0,
            "check_stdout": f"scenario={scen}\ncheck: PASS\n",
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


def _make_capacity_receipts() -> dict[str, dict[str, Any]]:
    cand_1m_status = _real_status_fixture(
        build_id=CAND_BID,
        dcbox_active=True,
        kv_allocated_bytes=512 * (1 << 20),
        block_cache_bytes=320 * (1 << 20),
        staging_bytes=64 * (1 << 20),
        index_runway_bytes=16 * (1 << 20),
    )
    cand_4x_status = _real_status_fixture(
        build_id=CAND_BID,
        dcbox_active=True,
        kv_allocated_bytes=1 * (1 << 30),
        block_cache_bytes=1 * (1 << 30),
        staging_bytes=128 * (1 << 20),
        index_runway_bytes=32 * (1 << 20),
        b4_batches=16,
    )
    res_4x_status = _real_status_fixture(
        build_id=STOCK_BID,
        dcbox_active=False,
        kv_allocated_bytes=12 * (1 << 30),
    )
    return {
        "1m": {
            "arm_id": "dcbox_b16_union_int8",
            "runs": [
                p2.dataclasses.asdict(
                    _dcbox_sample(
                        90.0,
                        prompt_tokens=1_046_528,
                        completion_tokens=2_048,
                        global_kv_bytes=912 * (1 << 20),
                    )
                )
            ],
            "candidate_status_snapshot": cand_1m_status,
            "environment_window": _quiet_env_window(),
        },
        "4x256k": {
            "arm_id": "dcbox_b16_union_int8",
            "runs": [
                p2.dataclasses.asdict(
                    _dcbox_sample(
                        85.0,
                        prompt_tokens=241_664,
                        completion_tokens=20_480,
                        engine_start_ns=1_000 + i * 10,
                        engine_done_ns=5_000 + i * 10,
                        engine_lane=i,
                        b4_batches_delta=8,
                        global_kv_bytes=2_315_255_808,
                    )
                )
                for i in range(4)
            ],
            "candidate_status_snapshot": cand_4x_status,
            "resident_status_snapshot": res_4x_status,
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
        base_tok = offset + i * 13
        toks = tuple(((base_tok + j * 7) % 10_000) + 10 for j in range(prompt_len))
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


def _make_dev_receipts_passing(
    dev_manifest: dict[str, Any], *, selected_arm: str = "dcbox_b16_union_int8"
) -> dict[str, Any]:
    arms: dict[str, Any] = {
        "dcbox_shuffled_b16_int8": {
            "workloads_evaluated": 12,
            "mean_kl": 0.45,
            "doc_p99_kl": 0.90,
            "mean_dnll": 0.20,
            "top1_agreement": 0.70,
            "acceptance_drop_pp": 12.0,
            "decode_ratio": 0.92,
            "verify_burst_emit_gap_p99_ratio": 1.05,
            "sigma_d_hat": 0.02,
            "saturation_cold_recall_mean": 0.15,
            "saturation": {"cold_recall_mean": 0.15},
            "oracle": {"mean_kl": 0.45},
        }
    }
    for idx, aid in enumerate(p2.SCREENABLE_DEV_ARMS):
        is_win = aid == selected_arm
        arms[aid] = {
            "workloads_evaluated": 12,
            "mean_kl": 0.004 if is_win else 0.008 + idx * 0.001,
            "doc_p99_kl": 0.04,
            "mean_dnll": 0.001,
            "top1_agreement": 0.992,
            "acceptance_drop_pp": 0.4,
            "decode_ratio": 0.96 if is_win else 0.92,
            "verify_burst_emit_gap_p99_ratio": 1.04,
            "sigma_d_hat": 0.015,
            "sigma_d_by_cell": {"Mac17,16:128k": 0.015},
            "saturation_cold_recall_mean": 0.92 if is_win else 0.85,
            "saturation": {"cold_recall_mean": 0.92 if is_win else 0.85},
            "oracle": {"mean_kl": 0.004 if is_win else 0.008 + idx * 0.001},
        }
    return {
        "schema_version": 2,
        "dev_manifest_sha256": dev_manifest["manifest_sha256"],
        "machine_id": "Mac17,16",
        "arms": arms,
    }


class _PipeFakeProcess:
    """In-process POSIX pipe peer speaking real Splash binary protocol v21 + real Status.cpp schema."""

    def __init__(
        self,
        *,
        build_id: str,
        dcbox_active: bool = True,
        dcbox_mode: str = "union",
        dcbox_far_boxes: int = 128,
        kv_format: str = "int8",
        slot_bytes: int = p2.MUSE_SLOT_BYTES_V2[("int8", 16)],
        start_failed_event: wire.StartFailedEvent | None = None,
        emit_delay_s: float = 0.003,
        vocab_size: int = p2.MUSE_VOCAB_SIZE,
        max_concurrency: int = 4,
        hold_concurrent_lanes: int = 0,
        verify_bursts: int = 4,
        logit_offset: float = 0.0,
        emit_saturation_hits: bool = True,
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
        self._emit_saturation_hits = emit_saturation_hits
        self._barrier = (
            threading.Barrier(hold_concurrent_lanes, timeout=5.0)
            if hold_concurrent_lanes > 1
            else None
        )
        self._counter_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._requests_done = 0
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
            done_n = self._requests_done
            b4 = self._b4_batches
        return _real_status_fixture(
            build_id=self._build_id,
            dcbox_active=self._dcbox_active,
            dcbox_mode=self._dcbox_mode,
            dcbox_far_boxes=self._dcbox_far_boxes,
            kv_format=self._kv_format,
            slot_bytes=self._slot_bytes,
            done_n=done_n,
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
            with self._counter_lock:
                self._requests_done += 1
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

        self._send(
            wire.StartEvent(
                request_id=frame.request_id,
                lane=lane_idx,
                matched_prompt_tokens=0,
            )
        )
        if self._barrier is not None:
            self._barrier.wait()
            with self._counter_lock:
                self._b4_batches += 1

        total = frame.logical_max_output_tokens
        first_batch = min(2, max(1, total - 1))
        self._send(
            wire.TokensEvent(
                request_id=frame.request_id,
                sequence_offset=0,
                tokens=tuple(100 + i for i in range(first_batch)),
            )
        )
        rem = total - first_batch
        offset = first_batch
        # Emit exact 1-to-1 TokensEvent bursts matching draft_cycles.
        n_bursts = max(1, min(self._verify_bursts, rem))
        burst_idx = 0
        while rem > 0:
            time.sleep(self._emit_delay_s)
            left_bursts = max(1, n_bursts - burst_idx)
            step = max(1, rem // left_bursts) if left_bursts > 1 else rem
            if self._emit_saturation_hits:
                toks = tuple(200 + ((offset + i) % 50) for i in range(step))
            else:
                toks = tuple(300 + ((offset + i) % 50) for i in range(step))
            self._send(
                wire.TokensEvent(
                    request_id=frame.request_id,
                    sequence_offset=offset,
                    tokens=toks,
                )
            )
            offset += step
            rem -= step
            burst_idx += 1

        with self._counter_lock:
            self._requests_done += 1
        self._send(
            wire.DoneEvent(
                request_id=frame.request_id,
                reason=wire.FinishReason.LENGTH,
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
    def test_build_native_command_and_invariants(self) -> None:
        cmd = p2.build_native_command(
            "/opt/bin/splash",
            "/opt/models/muse",
            "dcbox_b16_union_int8",
            max_context=131_072,
            max_concurrent_requests=1,
        )
        self.assertIn("--kv-dcbox", cmd)
        self.assertEqual(cmd[cmd.index("--kv-dcbox") + 1], "16")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-mode") + 1], "union")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-far-boxes") + 1], "128")
        self.assertIn("--kv-spill", cmd)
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
                "dcbox_all_b16_int8",
                max_context="auto",
            )

    def test_real_status_golden_schema_and_physical_kv_accounting(self) -> None:
        """Validate physical global-KV extraction directly against dev/tests/engine/status_golden.json."""
        golden = json.loads(STATUS_GOLDEN_PATH.read_text(encoding="utf-8"))
        res_kv = p2.extract_physical_global_kv_bytes(
            golden, arm=p2.ARM_CONFIGS["stock_resident_int8"]
        )
        self.assertEqual(res_kv["kv_allocated_bytes"], 524_288)
        self.assertEqual(res_kv["kv_governor_current_bytes"], 524_288)
        self.assertEqual(res_kv["total_global_kv_bytes"], 524_288)

        dc_kv = p2.extract_physical_global_kv_bytes(
            golden, arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"]
        )
        expected_dc = 524_288 + 408_944_640 + 1_056_440_320 + 0
        self.assertEqual(dc_kv["total_global_kv_bytes"], expected_dc)

    def test_verify_step_tokens_event_correspondence_and_native_session(self) -> None:
        """Verify 1-to-1 TokensEvent per completed DFlash-2 verify step, private HOME, and full-vocab scoring."""
        observed_envs: list[dict[str, str]] = []

        def _factory(
            cmd: Any, env: dict[str, str]
        ) -> native_runtime.MultiplexedRuntime:
            observed_envs.append(dict(env))
            return native_runtime.MultiplexedRuntime(
                process_factory=lambda: _PipeFakeProcess(
                    build_id=CAND_BID,
                    dcbox_active=True,
                    dcbox_mode="union",
                    dcbox_far_boxes=128,
                    emit_delay_s=0.004,
                    vocab_size=511,
                    verify_bursts=6,
                ),
                startup_timeout=10.0,
            )

        scratch = p2.create_owned_scratch_root()
        try:
            cmd = p2.build_native_command(
                "/opt/splash", "/opt/muse", "dcbox_b16_union_int8", max_context=4096
            )
            with p2.NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=_factory,
                expected_build_id=CAND_BID,
                embedded_build_id=CAND_BID,
            ) as sess:
                self.assertEqual(observed_envs[0]["HOME"], str(sess.child_home))
                self.assertNotEqual(observed_envs[0]["HOME"], str(Path.home()))
                self.assertEqual(observed_envs[0]["TMPDIR"], str(sess.child_tmpdir))

                on_first_threads: list[int] = []
                sample = sess.run_generation(
                    [10, 20, 30, 40],
                    20,
                    arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                    cache_salt="salt-1",
                    expected_build_id=CAND_BID,
                    on_first_emit=lambda: on_first_threads.append(
                        threading.get_ident()
                    ),
                )
                self.assertTrue(sample.ok, sample.failure_kind)
                self.assertEqual(sample.verify_emit_burst_count, 6)
                self.assertEqual(sample.draft_cycles, 6)
                self.assertIsNotNone(sample.verify_burst_emit_gap_p99_ms)
                self.assertEqual(sample.server_decode_gap_p99_ms, 12.5)
                self.assertGreater(sample.global_kv_physical_bytes or 0, 0)
                self.assertEqual(len(on_first_threads), 1)
                self.assertNotEqual(on_first_threads[0], threading.get_ident())

                logits, delta = sess.score_full_vocab_position(
                    [10, 20, 30],
                    arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                    vocab_size=511,
                    require_spill_activity=True,
                )
                self.assertEqual(logits.shape, (511,))
                self.assertTrue(delta["valid"])
                self.assertGreater(delta["read_delta"], 0)
                self.assertAlmostEqual(
                    float(logits[510]), float((510 % 17) * 0.25 - 2.0), places=5
                )
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

    def test_portable_digests_commit_build_id_space_safe_preflight_and_cleanup_fence(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            root_a = tmp / "host_a"
            root_b = tmp / "host_b"
            for r, host_path, mtime in (
                (root_a, "/Volumes/A/model.gguf", 111),
                (root_b, "/Volumes/B/model.gguf", 999),
            ):
                (r / "target").mkdir(parents=True)
                (r / "draft").mkdir(parents=True)
                (r / "tokenizer").mkdir(parents=True)
                (r / "target" / "m.gguf").write_bytes(b"gguf-bytes")
                (r / "draft" / "d.safetensors").write_bytes(b"draft-bytes")
                (r / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
                (r / "config.json").write_text(
                    '{"model_type":"muse_glimmer_text"}', encoding="utf-8"
                )
                (r / "model.json").write_text(
                    json.dumps(
                        {
                            "family": "Muse-Glimmer-1.5-30B",
                            "files": {
                                "target/m.gguf": {
                                    "bytes": 10,
                                    "digest": "abc",
                                    "path": host_path,
                                    "mtime_ns": mtime,
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            bin_file = tmp / "splash"
            bin_file.write_bytes(b"MH64" + CAND_BID.encode("ascii") + b"\0")
            (tmp / "splash.metallib").write_bytes(b"MTLB")
            da = p2.compute_arm_artifact_digests(
                bin_file, root_a, machine_id="Mac17,16"
            )
            db = p2.compute_arm_artifact_digests(
                bin_file, root_b, machine_id="Mac17,16"
            )
            for k in p2.REQUIRED_PINNED_ARTIFACT_KEYS:
                self.assertEqual(da[k], db[k])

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
        conflicts = p2.check_no_conflicting_splash_process_table(processes, {999})
        self.assertEqual(len(conflicts), 2)

        scratch = p2.create_owned_scratch_root()
        try:
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path("/tmp"), scratch)
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path.home(), scratch)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

    def test_end_to_end_offline_fake_factory_dev_lock_and_holdout_lifecycle(
        self,
    ) -> None:
        """Full offline end-to-end plan -> run-dev -> evaluate-dev -> run-holdout -> evaluate-holdout."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)

            # 1) Diagnostic FakeFactory live run-dev -> evaluate-dev -> run-holdout (proving live pipe execution).
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=101,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            hold_diag = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=202,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_diag["manifest_sha256"],
                diagnostic=True,
            )
            # Keep diagnostic prompt vectors tiny and within vocab_size=260 for fast FakeFactory execution.
            diag_corpus: dict[str, list[int]] = {}
            for m_idx, m_diag in enumerate((dev_diag, hold_diag)):
                w0 = m_diag["cells"]["Mac17,16:128k"]["workloads"][0]
                toks = [10 + ((m_idx * 50 + j * 3) % 200) for j in range(32)]
                diag_corpus[str(w0["document_id"])] = toks
                w0["prompt_tokens"] = 32
                w0["max_output_tokens"] = 12
                w0["tokens_sha256"] = p2.tokens_sha256(toks)
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)
            hold_diag["dev_manifest_sha256"] = dev_diag["manifest_sha256"]
            hold_diag["manifest_sha256"] = p2.canonical_manifest_sha256(hold_diag)

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                is_dcbox = "--kv-dcbox" in cmd
                mode = (
                    cmd[cmd.index("--kv-dcbox-mode") + 1]
                    if "--kv-dcbox-mode" in cmd
                    else "union"
                )
                far = (
                    int(cmd[cmd.index("--kv-dcbox-far-boxes") + 1])
                    if "--kv-dcbox-far-boxes" in cmd
                    else 128
                )
                is_shuf = mode == "shuffled"
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID if is_dcbox else STOCK_BID,
                        dcbox_active=is_dcbox,
                        dcbox_mode=mode,
                        dcbox_far_boxes=far,
                        emit_delay_s=0.001,
                        vocab_size=260,
                        logit_offset=1.5 if is_shuf else 0.0,
                        emit_saturation_hits=not is_shuf,
                    ),
                    startup_timeout=10.0,
                )

            def _quiet_probe() -> p2.EnvironmentSample:
                return p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=5.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=5.0 / 14.0,
                )

            dev_receipts = p2.run_dev_suite(
                dev_manifest=dev_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "dev_out",
                corpus_tokens_by_doc=diag_corpus,
                arms=("dcbox_b16_union_int8", "dcbox_shuffled_b16_int8"),
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=_quiet_probe,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=260,
                poll_interval_s=0.005,
            )
            lock_diag = p2.evaluate_dev_screening(
                dev_diag,
                dev_receipts,
                holdout_manifest_sha256=hold_diag["manifest_sha256"],
                machine_id="Mac17,16",
            )
            self.assertEqual(lock_diag["selected_arm_id"], "dcbox_b16_union_int8")

            ledger_dir = tmp / "ledgers"
            bundle = p2.run_holdout_suite(
                holdout_manifest=hold_diag,
                dev_manifest=dev_diag,
                dev_receipts=dev_receipts,
                dev_lock=lock_diag,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                out_dir=tmp / "hold_out",
                ledger_dir=ledger_dir,
                corpus_tokens_by_doc=diag_corpus,
                runtime_factory=_factory,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=_quiet_probe,
                verify_artifacts=True,
                skip_process_preflight=True,
                vocab_size=260,
                poll_interval_s=0.005,
            )
            self.assertEqual(bundle["selected_arm_id"], "dcbox_b16_union_int8")
            self.assertIn("Mac17,16:128k", bundle["timing_tetrads_by_cell"])
            self.assertIn("Mac17,16:128k", bundle["oracle_docs_by_cell"])

            # Second invocation on the same Holdout cell MUST raise HoldoutAlreadyConsumedError.
            with self.assertRaises(p2.HoldoutAlreadyConsumedError):
                p2.run_holdout_suite(
                    holdout_manifest=hold_diag,
                    dev_manifest=dev_diag,
                    dev_receipts=dev_receipts,
                    dev_lock=lock_diag,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_root,
                    out_dir=tmp / "hold_out_2",
                    ledger_dir=ledger_dir,
                    corpus_tokens_by_doc=diag_corpus,
                    runtime_factory=_factory,
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=_quiet_probe,
                    verify_artifacts=True,
                    skip_process_preflight=True,
                    vocab_size=260,
                    poll_interval_s=0.005,
                )

            # 2) Full confirmatory raw-receipt Holdout evaluation (Mac17,16-only vs full 2-Mac M_2=5 and M_2=4).
            dev_docs_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=100)
            dev_docs_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=200)
            hold_docs_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=3000)
            hold_docs_256 = _make_corpus_docs("hold", "256k", 24, 260_096, offset=4000)
            hold_docs_512 = _make_corpus_docs("hold", "512k", 24, 522_240, offset=5000)

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=11,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs_128, "256k": dev_docs_256},
                arm_artifacts=arm_artifacts,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16", "Mac17,6"),
                contexts=("128k", "256k"),
                seed=22,
                workload_source="real_corpus",
                corpus_by_context={
                    "128k": hold_docs_128,
                    "256k": hold_docs_256,
                    "512k": hold_docs_512,
                },
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                include_512k_oracle=True,
            )
            dev_r = _make_dev_receipts_passing(dev_m)
            dev_lock = p2.evaluate_dev_screening(
                dev_m,
                dev_r,
                holdout_manifest_sha256=hold_m["manifest_sha256"],
                machine_id="Mac17,16",
            )

            mini_cells = ("Mac17,16:128k", "Mac17,16:256k")
            timing_mini = {
                ck: _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 100.0, 96.0
                )
                for ck in mini_cells
            }
            oracle_mini = {
                ck: _make_oracle_docs_for_cell(hold_m["cells"][ck]["workloads"])
                for ck in mini_cells
            }
            needle_mini = {ck: _make_needle_docs(ck) for ck in mini_cells}

            # Mac17,16-only complete pass MUST return INCOMPLETE_PENDING_MAC17_6.
            mini_only = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=timing_mini,
                oracle_docs_by_cell=oracle_mini,
                needle_docs_by_cell=needle_mini,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                dev_lock=dev_lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=300,
            )
            self.assertEqual(mini_only["verdict"], "INCOMPLETE_PENDING_MAC17_6")

            # Add Mac17,6 cells with 512k admitted (M_2 = 5 -> alpha_adj = 0.01) -> PROMOTE.
            max_cells_5 = ("Mac17,6:128k", "Mac17,6:256k", "Mac17,6:512k")
            timing_all_5 = dict(timing_mini)
            oracle_all_5 = dict(oracle_mini)
            needle_all_5 = dict(needle_mini)
            for ck in max_cells_5:
                timing_all_5[ck] = _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 120.0, 115.0
                )
                oracle_all_5[ck] = _make_oracle_docs_for_cell(
                    hold_m["cells"][ck]["workloads"]
                )
                needle_all_5[ck] = _make_needle_docs(ck)

            promote_m5 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=timing_all_5,
                oracle_docs_by_cell=oracle_all_5,
                needle_docs_by_cell=needle_all_5,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(admitted_512k=True),
                dev_lock=dev_lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=300,
            )
            self.assertEqual(promote_m5["verdict"], "PROMOTE")
            self.assertEqual(promote_m5["m_hypotheses"], 5)
            self.assertAlmostEqual(promote_m5["bonferroni_alpha"], 0.01, places=6)

            # With Mac17,6:512k verified MemoryGovernor refusal -> M_2 = 4 (alpha_adj = 0.0125) -> PROMOTE.
            timing_all_4 = {
                k: v for k, v in timing_all_5.items() if k != "Mac17,6:512k"
            }
            oracle_all_4 = {
                k: v for k, v in oracle_all_5.items() if k != "Mac17,6:512k"
            }
            needle_all_4 = {
                k: v for k, v in needle_all_5.items() if k != "Mac17,6:512k"
            }
            promote_m4 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=timing_all_4,
                oracle_docs_by_cell=oracle_all_4,
                needle_docs_by_cell=needle_all_4,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(
                    admitted_512k=False, refusal_verified=True
                ),
                dev_lock=dev_lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=300,
            )
            self.assertEqual(promote_m4["verdict"], "PROMOTE")
            self.assertEqual(promote_m4["m_hypotheses"], 4)
            self.assertAlmostEqual(promote_m4["bonferroni_alpha"], 0.0125, places=6)

    # -----------------------------------------------------------------------
    # Adversarial negative counterexample suite (all 7 hardening boundaries)
    # -----------------------------------------------------------------------

    def test_negative_1_missing_unverified_artifacts_and_skip_flag_rejected(
        self,
    ) -> None:
        """Missing/tampered arm_artifacts and --skip-artifact-verify outside --diagnostic fail closed."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)

            # Non-diagnostic manifest without arm_artifacts is rejected at plan time.
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.build_frozen_split_manifest(
                    split="dev",
                    machines=("Mac17,16",),
                    contexts=("128k",),
                    seed=1,
                    workload_source="real_corpus",
                    corpus_by_context={"128k": dev_docs},
                    arm_artifacts=None,
                )

            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
            )
            dev_path = tmp / "dev_manifest.json"
            p2.atomic_write_json(dev_path, dev_m)

            # CLI run-dev rejects --skip-artifact-verify on non-diagnostic manifest.
            with self.assertRaises(SystemExit):
                p2.main(
                    [
                        "run-dev",
                        "--dev-manifest",
                        str(dev_path),
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_root),
                        "--out-dir",
                        str(tmp / "out"),
                        "--skip-artifact-verify",
                    ]
                )

            # Tampering on-disk metallib fails verify_on_disk_artifacts.
            (cand_bin.parent / "splash.metallib").write_bytes(b"TAMPERED-METALLIB")
            with self.assertRaises(p2.ArtifactVerificationError):
                p2.verify_on_disk_artifacts(
                    dev_m, "dcbox_b16_union_int8", cand_bin, model_root
                )

    def test_negative_2_dev_screening_and_stage_b_acceptance_drop_enforced(
        self,
    ) -> None:
        """Empty Dev workloads, bad top-1/dNLL, missing Shuffled control, and >2.0 pp acceptance drop fail."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, _, _, arm_artifacts = _make_fake_artifacts(tmp)
            dev_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=5,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
            )

            # Missing Shuffled negative control rejected.
            bad_no_shuf = _make_dev_receipts_passing(dev_m)
            bad_no_shuf["arms"].pop("dcbox_shuffled_b16_int8")
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, bad_no_shuf)

            # Empty Dev workload (0 workloads evaluated) rejected.
            bad_empty = _make_dev_receipts_passing(dev_m)
            bad_empty["arms"]["dcbox_b16_union_int8"]["workloads_evaluated"] = 0
            with self.assertRaises(ValueError):
                p2.evaluate_dev_screening(dev_m, bad_empty)

            # Candidate with top1=0 and mean_dnll=9.9 cannot be selected.
            bad_quality = _make_dev_receipts_passing(dev_m)
            for aid in p2.SCREENABLE_DEV_ARMS:
                bad_quality["arms"][aid]["top1_agreement"] = 0.0
                bad_quality["arms"][aid]["mean_dnll"] = 9.9
            lock_none = p2.evaluate_dev_screening(dev_m, bad_quality)
            self.assertIsNone(lock_none["selected_arm_id"])

            # Stage B timing evaluation MUST FAIL when DFlash-2 acceptance drops > 2.0 pp.
            workloads = [
                {
                    "workload_id": f"w{i:02d}",
                    "order": "ABBA" if i % 2 == 0 else "BAAB",
                    "prompt_tokens": 129_024,
                    "max_output_tokens": 2_048,
                    "tokens_sha256": f"sha_{i:02d}",
                }
                for i in range(24)
            ]
            # Base acceptance 75% (150/200), candidate 71% (142/200) -> +4.0 pp drop -> FAIL.
            tets_drop = _make_tetrads_for_cell(
                workloads, 100.0, 96.0, base_accepted=150, cand_accepted=142
            )
            ev = p2.evaluate_timing_cell(
                tets_drop,
                base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                alpha_adj=0.0125,
                draws=300,
            )
            self.assertEqual(ev["status"], "FAIL")
            self.assertEqual(ev["checks"]["acceptance_drop_pp"], "FAIL")

    def test_negative_3_dedup_bounds_disjointness_env_and_serving_shortcuts_rejected(
        self,
    ) -> None:
        """1-doc oracle, duplicate needle/coding/tetrad, overlap, tiny prompts, missing env, bare serving bools fail."""
        # 1) 1-document oracle -> HOLD_INCOMPLETE.
        one_doc = _make_oracle_docs_for_cell(
            [{"document_id": "d0", "tokens_sha256": "h0"}]
        )
        self.assertEqual(
            p2.evaluate_oracle_quality(one_doc, alpha_adj=0.0125, draws=200)["status"],
            "HOLD_INCOMPLETE",
        )
        # 24 copies of same document_id -> FAIL.
        dup_oracle = [dict(one_doc[0]) for _ in range(24)]
        self.assertEqual(
            p2.evaluate_oracle_quality(dup_oracle, alpha_adj=0.0125, draws=200)[
                "status"
            ],
            "FAIL",
        )

        # 2) Repeated needle doc (duplicate prompt_sha256) -> FAIL.
        needles = _make_needle_docs("c1", 52)
        needles[1]["prompt_sha256"] = needles[0]["prompt_sha256"]
        self.assertEqual(
            p2.evaluate_multi_needle_clustered(needles, alpha_adj=0.0125, draws=200)[
                "status"
            ],
            "FAIL",
        )

        # 3) Repeated coding task or missing execution verifier receipt -> FAIL.
        coding_dup = _make_coding_receipts(24)
        coding_dup[5]["task_id"] = coding_dup[0]["task_id"]
        self.assertEqual(p2.evaluate_coding_guardrail(coding_dup)["status"], "FAIL")

        coding_no_ver = _make_coding_receipts(24)
        coding_no_ver[0].pop("cand_verifier")
        self.assertEqual(p2.evaluate_coding_guardrail(coding_no_ver)["status"], "FAIL")

        # 4) Duplicated tetrad workload_id -> FAIL.
        workloads = [
            {
                "workload_id": f"w{i:02d}",
                "order": "ABBA",
                "prompt_tokens": 129_024,
                "max_output_tokens": 2_048,
                "tokens_sha256": f"h{i:02d}",
            }
            for i in range(24)
        ]
        tets = _make_tetrads_for_cell(workloads, 100.0, 96.0)
        tets[1] = tets[0]
        self.assertEqual(
            p2.evaluate_timing_cell(
                tets,
                base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
                cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                alpha_adj=0.0125,
                draws=200,
            )["status"],
            "FAIL",
        )

        # 5) Dev/Holdout prompt text hash overlap (even with different document_ids and tokens) -> contaminated.
        with tempfile.TemporaryDirectory() as tmp_str:
            _, _, _, arm_artifacts = _make_fake_artifacts(Path(tmp_str))
            d_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            h_docs = _make_corpus_docs("hold", "128k", 24, 129_024, offset=500)
            # Share normalized prompt_text_sha256 between dev[0] and hold[0].
            h_docs[0] = p2.RealCorpusDocument(
                document_id=h_docs[0].document_id,
                context_id="128k",
                tokens=h_docs[0].tokens,
                tokens_sha256="",
                prompt_text_sha256=d_docs[0].prompt_text_sha256,
            )
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": d_docs},
                arm_artifacts=arm_artifacts,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=2,
                workload_source="real_corpus",
                corpus_by_context={"128k": h_docs},
                arm_artifacts=arm_artifacts,
            )
            errs = p2.validate_disjoint_manifests(dev_m, hold_m)
            self.assertTrue(any("prompt_text_sha256" in e for e in errs))

        # 6) Tiny capacity prompt (prompt_tokens=32 on 1m or 4x256k) & missing environment_window -> FAIL.
        cap = _make_capacity_receipts()
        cap["1m"]["runs"][0]["prompt_tokens_actual"] = 32
        self.assertEqual(
            p2.evaluate_capacity_cell(cap["1m"], cell_kind="1m")["status"], "FAIL"
        )
        cap2 = _make_capacity_receipts()
        cap2["4x256k"].pop("environment_window")
        self.assertEqual(
            p2.evaluate_capacity_cell(cap2["4x256k"], cell_kind="4x256k")["status"],
            "FAIL",
        )

        # 7) Bare boolean serving gate -> FAIL.
        bare_serving = {
            "churn": {"g4_pass": True, "g8_pass": True, "g9_pass": True},
            "agent": {"g4_pass": True, "g8_pass": True, "g9_pass": True},
            "load": {"g4_pass": True, "g8_pass": True, "g9_pass": True},
        }
        self.assertEqual(p2.evaluate_serving_gates(bare_serving)["status"], "FAIL")

    def test_negative_4_unscreened_arm_tampered_lock_and_swapped_receipts_rejected(
        self,
    ) -> None:
        """Unscreened arm, tampered dev_lock.json, and swapped dev_receipts fail verification."""
        with tempfile.TemporaryDirectory() as tmp_str:
            _, _, _, arm_artifacts = _make_fake_artifacts(Path(tmp_str))
            dev_docs = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            hold_docs = _make_corpus_docs("hold", "128k", 24, 129_024, offset=500)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs},
                arm_artifacts=arm_artifacts,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=2,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_docs},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
            )
            dev_r = _make_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(
                dev_m, dev_r, holdout_manifest_sha256=hold_m["manifest_sha256"]
            )

            # Tampered selected_arm_id -> rejected.
            tampered_lock = copy.deepcopy(lock)
            tampered_lock["selected_arm_id"] = "dcbox_b32_union_int8"
            with self.assertRaises(p2.DevLockVerificationError):
                p2.verify_dev_lock(tampered_lock, dev_m, dev_r, hold_m)

            # Tampered selected_arm_id even with recomputed lock_sha256 -> disagrees with dev_receipts.
            tampered_lock["lock_sha256"] = p2.canonical_json_sha256(
                tampered_lock, exclude_keys=("lock_sha256",)
            )
            with self.assertRaises(p2.DevLockVerificationError):
                p2.verify_dev_lock(tampered_lock, dev_m, dev_r, hold_m)

            # Swapped dev_receipts -> rejected.
            swapped_r = copy.deepcopy(dev_r)
            swapped_r["arms"]["dcbox_b16_union_int8"]["mean_kl"] = 0.0041
            with self.assertRaises(p2.DevLockVerificationError):
                p2.verify_dev_lock(lock, dev_m, swapped_r, hold_m)

    def test_negative_5_bare_pass_summary_and_missing_512k_or_capacity_rejected(
        self,
    ) -> None:
        """evaluate_track2_holdout rejects bare PASS summaries, missing admitted 512k, and missing capacity."""
        with tempfile.TemporaryDirectory() as tmp_str:
            _, _, _, arm_artifacts = _make_fake_artifacts(Path(tmp_str))
            dev_docs_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_docs_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=20)
            hold_docs_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=500)
            hold_docs_256 = _make_corpus_docs("hold", "256k", 24, 260_096, offset=600)
            hold_docs_512 = _make_corpus_docs("hold", "512k", 24, 522_240, offset=700)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs_128, "256k": dev_docs_256},
                arm_artifacts=arm_artifacts,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16", "Mac17,6"),
                contexts=("128k", "256k"),
                seed=2,
                workload_source="real_corpus",
                corpus_by_context={
                    "128k": hold_docs_128,
                    "256k": hold_docs_256,
                    "512k": hold_docs_512,
                },
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
                include_512k_oracle=True,
            )
            dev_r = _make_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(
                dev_m, dev_r, holdout_manifest_sha256=hold_m["manifest_sha256"]
            )

            # 1) Bare {"status": "PASS"} dicts (instead of raw lists) MUST FAIL (NO_GO).
            bare_res = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell={"Mac17,16:128k": {"status": "PASS"}},  # type: ignore[dict-item]
                oracle_docs_by_cell={"Mac17,16:128k": {"status": "PASS"}},  # type: ignore[dict-item]
                needle_docs_by_cell={"Mac17,16:128k": {"status": "PASS"}},  # type: ignore[dict-item]
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(bare_res["verdict"], "NO_GO")

            # 2) Mac17,6 present with 512k admitted in probe, but 512k cells omitted -> HOLD_INCOMPLETE.
            four_cells = (
                "Mac17,16:128k",
                "Mac17,16:256k",
                "Mac17,6:128k",
                "Mac17,6:256k",
            )
            t_4 = {
                ck: _make_tetrads_for_cell(
                    hold_m["cells"][ck]["workloads"], 100.0, 96.0
                )
                for ck in four_cells
            }
            o_4 = {
                ck: _make_oracle_docs_for_cell(hold_m["cells"][ck]["workloads"])
                for ck in four_cells
            }
            n_4 = {ck: _make_needle_docs(ck) for ck in four_cells}
            missing_512 = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_4,
                oracle_docs_by_cell=o_4,
                needle_docs_by_cell=n_4,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(admitted_512k=True),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(missing_512["verdict"], "HOLD_INCOMPLETE")
            self.assertIn("Mac17,6:512k", missing_512["missing_mac17_6_cells"])

            # 3) Missing 4x256k capacity cell -> HOLD_INCOMPLETE.
            cap_no_4x = {"1m": _make_capacity_receipts()["1m"]}
            missing_cap = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell=t_4,
                oracle_docs_by_cell=o_4,
                needle_docs_by_cell=n_4,
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=cap_no_4x,
                serving_raw_receipts=_make_serving_raw_receipts(),
                oracle_admission_probe=_make_oracle_admission_probe(
                    admitted_512k=False, refusal_verified=True
                ),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(missing_cap["verdict"], "HOLD_INCOMPLETE")
            self.assertIn("4x256k", missing_cap["missing_capacity_cells"])

    def test_negative_6_missing_or_zero_real_status_kv_fields_fail_closed(self) -> None:
        """Missing or zero kv.allocated_bytes, kv_spill.block_cache.bytes, or memory_governor fail closed."""
        golden = json.loads(STATUS_GOLDEN_PATH.read_text(encoding="utf-8"))

        bad_zero_alloc = copy.deepcopy(golden)
        bad_zero_alloc["kv"]["allocated_bytes"] = 0
        with self.assertRaises(ValueError):
            p2.extract_physical_global_kv_bytes(
                bad_zero_alloc, arm=p2.ARM_CONFIGS["stock_resident_int8"]
            )

        bad_zero_bc = copy.deepcopy(golden)
        bad_zero_bc["kv_spill"]["block_cache"]["bytes"] = 0
        with self.assertRaises(ValueError):
            p2.extract_physical_global_kv_bytes(
                bad_zero_bc, arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"]
            )

        bad_no_gov = copy.deepcopy(golden)
        bad_no_gov["memory_governor"]["accounts"] = []
        with self.assertRaises(ValueError):
            p2.extract_physical_global_kv_bytes(
                bad_no_gov, arm=p2.ARM_CONFIGS["stock_resident_int8"]
            )

        # Missing candidate_status_snapshot in 4x256k capacity cell fails closed.
        cap = _make_capacity_receipts()
        cap["4x256k"].pop("candidate_status_snapshot")
        self.assertEqual(
            p2.evaluate_capacity_cell(cap["4x256k"], cell_kind="4x256k")["status"],
            "FAIL",
        )

    def test_negative_7_mixed_baseline_admission_required_fault_and_global_precedence(
        self,
    ) -> None:
        """24 tetrads at 0.5x + 1/48 baseline refusal -> BLOCKED_MIXED_BASELINE_ADMISSION; precedence verified."""
        workloads = [
            {
                "workload_id": f"w{i:02d}",
                "order": "ABBA",
                "prompt_tokens": 522_240,
                "max_output_tokens": 2_048,
                "tokens_sha256": f"h512_{i:02d}",
            }
            for i in range(24)
        ]
        # Candidate is 0.5x speed (catastrophic regression); 47/48 baseline slots pass, 1/48 refuses memory.
        tets_mixed = _make_tetrads_for_cell(workloads, 100.0, 50.0)
        refused_base = p2.RunSample(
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
            base_runs=(t0.base_runs[0], refused_base),
            cand_runs=t0.cand_runs,
            repeats=0,
            thermally_inconclusive=False,
            attempts=(
                p2.TetradAttempt(
                    attempt_index=0,
                    quiet=True,
                    probe_errors=(),
                    base_runs=(t0.base_runs[0], refused_base),
                    cand_runs=t0.cand_runs,
                    slot_windows=t0.attempts[0].slot_windows,
                ),
            ),
        )

        # On optional/capacity cell: MUST be BLOCKED_MIXED_BASELINE_ADMISSION (NEVER CAPACITY_ONLY_RESCUE!).
        ev_mixed = p2.evaluate_timing_cell(
            tets_mixed,
            base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
            cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
            alpha_adj=0.0125,
            allow_capacity_rescue=True,
            draws=200,
        )
        self.assertEqual(ev_mixed["status"], "BLOCKED_MIXED_BASELINE_ADMISSION")
        self.assertFalse(ev_mixed["pass"])

        # On required {128k, 256k} cell: ANY baseline refusal -> BLOCKED_BASELINE_FAULT.
        ev_req = p2.evaluate_timing_cell(
            tets_mixed,
            base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
            cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
            alpha_adj=0.0125,
            allow_capacity_rescue=False,
            draws=200,
        )
        self.assertEqual(ev_req["status"], "BLOCKED_BASELINE_FAULT")
        self.assertFalse(ev_req["pass"])

        # 100% deterministic baseline MemoryGovernor refusal on optional cell -> CAPACITY_ONLY_RESCUE.
        tets_all_refused = [
            p2.TetradResult(
                workload_id=t.workload_id,
                order=t.order,
                base_runs=(refused_base, refused_base),
                cand_runs=t.cand_runs,
                repeats=0,
                thermally_inconclusive=False,
                attempts=(
                    p2.TetradAttempt(
                        attempt_index=0,
                        quiet=True,
                        probe_errors=(),
                        base_runs=(refused_base, refused_base),
                        cand_runs=t.cand_runs,
                        slot_windows=t.attempts[0].slot_windows,
                    ),
                ),
            )
            for t in tets_mixed
        ]
        ev_rescue = p2.evaluate_timing_cell(
            tets_all_refused,
            base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
            cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
            alpha_adj=0.0125,
            allow_capacity_rescue=True,
            draws=200,
        )
        self.assertEqual(ev_rescue["status"], "CAPACITY_ONLY_RESCUE")
        self.assertTrue(ev_rescue["pass"])

        # Global verdict precedence: BLOCKED_BASELINE_FAULT outranks THERMALLY_INCONCLUSIVE & pending Mac17,6.
        with tempfile.TemporaryDirectory() as tmp_str:
            _, _, _, arm_artifacts = _make_fake_artifacts(Path(tmp_str))
            dev_docs_128 = _make_corpus_docs("dev", "128k", 12, 129_024, offset=10)
            dev_docs_256 = _make_corpus_docs("dev", "256k", 12, 260_096, offset=20)
            hold_docs_128 = _make_corpus_docs("hold", "128k", 24, 129_024, offset=500)
            hold_docs_256 = _make_corpus_docs("hold", "256k", 24, 260_096, offset=600)
            dev_m = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k", "256k"),
                seed=1,
                workload_source="real_corpus",
                corpus_by_context={"128k": dev_docs_128, "256k": dev_docs_256},
                arm_artifacts=arm_artifacts,
            )
            hold_m = p2.build_frozen_split_manifest(
                split="holdout",
                machines=("Mac17,16", "Mac17,6"),
                contexts=("128k", "256k"),
                seed=2,
                workload_source="real_corpus",
                corpus_by_context={"128k": hold_docs_128, "256k": hold_docs_256},
                arm_artifacts=arm_artifacts,
                dev_manifest_sha256=dev_m["manifest_sha256"],
            )
            dev_r = _make_dev_receipts_passing(dev_m)
            lock = p2.evaluate_dev_screening(
                dev_m, dev_r, holdout_manifest_sha256=hold_m["manifest_sha256"]
            )

            t128 = _make_tetrads_for_cell(
                hold_m["cells"]["Mac17,16:128k"]["workloads"], 100.0, 96.0
            )
            # Inject baseline refusal on required 128k cell -> BLOCKED_BASELINE_FAULT.
            t128[0] = p2.TetradResult(
                workload_id=t128[0].workload_id,
                order=t128[0].order,
                base_runs=(refused_base, t128[0].base_runs[1]),
                cand_runs=t128[0].cand_runs,
                attempts=t128[0].attempts,
            )
            # Inject THERMALLY_INCONCLUSIVE on 256k cell.
            t256 = _make_tetrads_for_cell(
                hold_m["cells"]["Mac17,16:256k"]["workloads"], 100.0, 96.0
            )
            t256[0] = p2.TetradResult(
                workload_id=t256[0].workload_id,
                order=t256[0].order,
                base_runs=t256[0].base_runs,
                cand_runs=t256[0].cand_runs,
                thermally_inconclusive=True,
                attempts=t256[0].attempts,
            )

            res = p2.evaluate_track2_holdout(
                manifest=hold_m,
                timing_tetrads_by_cell={
                    "Mac17,16:128k": t128,
                    "Mac17,16:256k": t256,
                },
                oracle_docs_by_cell={
                    "Mac17,16:128k": _make_oracle_docs_for_cell(
                        hold_m["cells"]["Mac17,16:128k"]["workloads"]
                    ),
                    "Mac17,16:256k": _make_oracle_docs_for_cell(
                        hold_m["cells"]["Mac17,16:256k"]["workloads"]
                    ),
                },
                needle_docs_by_cell={
                    "Mac17,16:128k": _make_needle_docs("m128"),
                    "Mac17,16:256k": _make_needle_docs("m256"),
                },
                coding_task_receipts=_make_coding_receipts(),
                capacity_receipts=_make_capacity_receipts(),
                serving_raw_receipts=_make_serving_raw_receipts(),
                dev_lock=lock,
                dev_manifest=dev_m,
                dev_receipts=dev_r,
                draws=200,
            )
            self.assertEqual(res["verdict"], "BLOCKED_BASELINE_FAULT")

    def test_start_failed_memory_capacity_refusal_and_thermal_repeat_cap(self) -> None:
        """StartFailedEvent classifies as verified memory capacity refusal; hot probe stops at 2 repeats."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
            dev_diag = p2.build_frozen_split_manifest(
                split="dev",
                machines=("Mac17,16",),
                contexts=("128k",),
                seed=1,
                workload_source="synthetic_seed",
                workloads_per_cell=1,
                arm_artifacts=arm_artifacts,
                diagnostic=True,
            )
            w0 = dev_diag["cells"]["Mac17,16:128k"]["workloads"][0]
            w0["prompt_tokens"] = 32
            w0["max_output_tokens"] = 12
            w0["tokens_sha256"] = p2.tokens_sha256(
                p2.synthetic_prompt_tokens(32, int(w0["seed"]))
            )
            dev_diag["manifest_sha256"] = p2.canonical_manifest_sha256(dev_diag)

            def _factory(
                cmd: Sequence[str], _env: dict[str, str]
            ) -> native_runtime.MultiplexedRuntime:
                if "--kv-dcbox" not in cmd:
                    return native_runtime.MultiplexedRuntime(
                        process_factory=lambda: _PipeFakeProcess(
                            build_id=STOCK_BID,
                            dcbox_active=False,
                            start_failed_event=wire.StartFailedEvent(
                                kind=wire.StartFailureKind.MEMORY_BUDGET,
                                bound=wire.ShortfallBound.DEVICE_MEMORY,
                                required_bytes=120 * (1 << 30),
                                budget_bytes=24 * (1 << 30),
                                plan_context_tokens=262_144,
                                message=b"insufficient device memory",
                            ),
                        ),
                        startup_timeout=5.0,
                    )
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=CAND_BID, dcbox_active=True, emit_delay_s=0.001
                    ),
                    startup_timeout=5.0,
                )

            tetrads, _ = p2.run_timing_cell_live(
                cell_name="Mac17,16:128k",
                workloads=dev_diag["cells"]["Mac17,16:128k"]["workloads"],
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_root,
                manifest=dev_diag,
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
                poll_interval_s=0.005,
                min_raw_samples=1,
                min_decode_samples=1,
                verify_artifacts=True,
                diagnostic=True,
                skip_process_preflight=True,
            )
            self.assertTrue(tetrads[0].base_runs[0].memory_capacity_receipt_verified)
            self.assertTrue(tetrads[0].cand_runs[0].ok)

        # Hot thermal probe repeats capped at MAX_THERMAL_REPEATS (2).
        calls = 0

        def _exec_ok(arm_letter: str, _slot: int) -> p2.RunSample:
            nonlocal calls
            calls += 1
            return _resident_sample(100.0) if arm_letter == "A" else _dcbox_sample(95.0)

        tet = p2.run_tetrad_with_guard(
            "w_hot",
            "ABBA",
            _exec_ok,
            lambda: p2.EnvironmentSample(
                thermal_ok=False,
                thermal_reason="thermal state serious",
                foreign_cpu_percent=5.0,
                cpu_ok=True,
                logical_cpus=14,
                machine_cpu_percent=5.0 / 14.0,
            ),
            base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
            cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
            poll_interval_s=0.001,
            min_raw_samples=1,
            min_decode_samples=1,
        )
        self.assertTrue(tet.thermally_inconclusive)
        self.assertEqual(tet.repeats, p2.MAX_THERMAL_REPEATS)
        self.assertEqual(calls, 12)

    def test_concurrent_4x256k_live_fake_factory_and_cli_roundtrip(self) -> None:
        """Verify live 4-lane concurrent barrier overlap + CLI plan/evaluate-dev/evaluate-holdout."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stock_bin, cand_bin, model_root, arm_artifacts = _make_fake_artifacts(tmp)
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
            cap_live["resident_status_snapshot"] = _real_status_fixture(
                build_id=STOCK_BID,
                dcbox_active=False,
                kv_allocated_bytes=12 * (1 << 30),
            )
            ev_cap = p2.evaluate_capacity_cell(
                cap_live, cell_kind="4x256k", diagnostic=True
            )
            self.assertEqual(ev_cap["status"], "PASS", ev_cap.get("failures"))
            self.assertGreaterEqual(ev_cap["kv_reduction_fraction"], 0.60)

            # CLI roundtrip: plan dev + plan holdout + evaluate-dev -> dev_lock.json + evaluate-holdout.
            dev_corpus_path = tmp / "dev_corpus.jsonl"
            hold_corpus_path = tmp / "hold_corpus.jsonl"
            dev_docs = _make_corpus_docs("cli_dev", "128k", 12, 129_024, offset=100)
            hold_docs = _make_corpus_docs("cli_hold", "128k", 24, 129_024, offset=2000)
            dev_corpus_path.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "document_id": d.document_id,
                            "context_id": d.context_id,
                            "tokens": list(d.tokens),
                            "prompt_text_sha256": d.prompt_text_sha256,
                        }
                    )
                    for d in dev_docs
                )
                + "\n",
                encoding="utf-8",
            )
            hold_corpus_path.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "document_id": d.document_id,
                            "context_id": d.context_id,
                            "tokens": list(d.tokens),
                            "prompt_text_sha256": d.prompt_text_sha256,
                        }
                    )
                    for d in hold_docs
                )
                + "\n",
                encoding="utf-8",
            )
            dev_m_path = tmp / "cli_dev_manifest.json"
            hold_m_path = tmp / "cli_hold_manifest.json"
            self.assertEqual(
                p2.main(
                    [
                        "plan",
                        "--split",
                        "dev",
                        "--machines",
                        "Mac17,16",
                        "--contexts",
                        "128k",
                        "--corpus-jsonl",
                        str(dev_corpus_path),
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_root),
                        "--machine-id",
                        "Mac17,16",
                        "--out",
                        str(dev_m_path),
                    ]
                ),
                0,
            )
            self.assertEqual(
                p2.main(
                    [
                        "plan",
                        "--split",
                        "holdout",
                        "--machines",
                        "Mac17,16",
                        "--contexts",
                        "128k",
                        "--corpus-jsonl",
                        str(hold_corpus_path),
                        "--dev-manifest",
                        str(dev_m_path),
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_root),
                        "--machine-id",
                        "Mac17,16",
                        "--out",
                        str(hold_m_path),
                    ]
                ),
                0,
            )
            dev_m_loaded = p2.load_strict_json(dev_m_path)
            dev_r_path = tmp / "cli_dev_receipts.json"
            p2.atomic_write_json(dev_r_path, _make_dev_receipts_passing(dev_m_loaded))
            lock_path = tmp / "cli_dev_lock.json"
            self.assertEqual(
                p2.main(
                    [
                        "evaluate-dev",
                        "--dev-manifest",
                        str(dev_m_path),
                        "--dev-receipts",
                        str(dev_r_path),
                        "--holdout-manifest",
                        str(hold_m_path),
                        "--out",
                        str(lock_path),
                    ]
                ),
                0,
            )
            lock_loaded = p2.load_strict_json(lock_path)
            self.assertEqual(lock_loaded["selected_arm_id"], "dcbox_b16_union_int8")

            hold_m_loaded = p2.load_strict_json(hold_m_path)
            bundle_path = tmp / "cli_bundle.json"
            p2.atomic_write_json(
                bundle_path,
                {
                    "manifest": hold_m_loaded,
                    "timing_tetrads_by_cell": {
                        "Mac17,16:128k": [
                            p2.dataclasses.asdict(t)
                            for t in _make_tetrads_for_cell(
                                hold_m_loaded["cells"]["Mac17,16:128k"]["workloads"],
                                100.0,
                                96.0,
                            )
                        ]
                    },
                    "oracle_docs_by_cell": {
                        "Mac17,16:128k": _make_oracle_docs_for_cell(
                            hold_m_loaded["cells"]["Mac17,16:128k"]["workloads"]
                        )
                    },
                    "needle_docs_by_cell": {
                        "Mac17,16:128k": _make_needle_docs("cli_m128")
                    },
                    "coding_task_receipts": _make_coding_receipts(),
                    "capacity_receipts": _make_capacity_receipts(),
                    "serving_raw_receipts": _make_serving_raw_receipts(),
                },
            )
            verdict_path = tmp / "cli_verdict.json"
            # Missing Mac17,16:256k -> HOLD_INCOMPLETE -> CLI exit code 1.
            self.assertEqual(
                p2.main(
                    [
                        "evaluate-holdout",
                        "--bundle",
                        str(bundle_path),
                        "--dev-manifest",
                        str(dev_m_path),
                        "--dev-receipts",
                        str(dev_r_path),
                        "--dev-lock",
                        str(lock_path),
                        "--out",
                        str(verdict_path),
                    ]
                ),
                1,
            )
            self.assertEqual(
                p2.load_strict_json(verdict_path)["verdict"], "HOLD_INCOMPLETE"
            )


if __name__ == "__main__":
    unittest.main()
