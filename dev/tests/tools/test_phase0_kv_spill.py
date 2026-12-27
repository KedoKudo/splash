import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from dev.benchmarks import phase0_kv_spill as p0
from dev.tests import server_fixtures as srv_fixtures
from server import protocol as wire
from server import runtime as native_runtime

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
HEX_E = "e" * 64
HEX_F = "f" * 64
CAND_COMMIT_40 = "a1705fe91234567890abcdef1234567890abcdef"
STOCK_BUILD_ID = p0.STOCK_9B9C018A_BUILD_ID
CAND_BUILD_ID = "src-" + ("2" * 64)


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


def _resident_run(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    tokens_sha: str = "",
    build_id: str = STOCK_BUILD_ID,
    emit_gap_p99_ms: float = 10.0,
    mean_draft_cycle_ms: float = 8.0,
    kv_format: str = "int8",
    slot_bytes: int | None = 360_448,
) -> p0.RunSample:
    decode_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p0.compute_pure_decode_tps(
        completion_tokens, first_emit_tokens, decode_us
    )
    return p0.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        emit_gap_p99_ms=emit_gap_p99_ms,
        mean_draft_cycle_ms=mean_draft_cycle_ms,
        verify_p99_ms=None,
        prefill_micros=500_000,
        decode_micros=decode_us,
        wall_micros=500_000 + decode_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=1_000,
        engine_done_ns=2_000,
        engine_lane=0,
        finish_reason="length",
        bounded=False,
        spill_read_delta=0,
        spill_read_bytes_delta=0,
        spill_hits_delta=0,
        spill_read_failures_delta=0,
        spilled_pages=0,
        index_pages=0,
        write_through_pages_delta=0,
        spill_requests_delta=0,
        converted_requests_delta=0,
        disk_read_bytes_delta=0,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed=kv_format,
        slot_bytes_observed=slot_bytes,
    )


def _spill_run(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    tokens_sha: str = "",
    build_id: str = STOCK_BUILD_ID,
    emit_gap_p99_ms: float = 10.5,
    mean_draft_cycle_ms: float = 8.4,
    cold_reads: int = 64,
    cold_read_bytes: int = 262_144,
    disk_read_bytes: int = 327_680,
    warm_hits: int = 512,
    spilled_pages: int = 1024,
    index_pages: int = 1024,
    metal_gib: float = 28.0,
    kv_format: str = "int8",
    slot_bytes: int = 360_448,
) -> p0.RunSample:
    decode_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p0.compute_pure_decode_tps(
        completion_tokens, first_emit_tokens, decode_us
    )
    return p0.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        emit_gap_p99_ms=emit_gap_p99_ms,
        mean_draft_cycle_ms=mean_draft_cycle_ms,
        verify_p99_ms=None,
        prefill_micros=500_000,
        decode_micros=decode_us,
        wall_micros=500_000 + decode_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=1_000,
        engine_done_ns=2_000,
        engine_lane=0,
        finish_reason="length",
        bounded=False,
        spill_read_delta=cold_reads,
        spill_read_bytes_delta=cold_read_bytes,
        spill_hits_delta=warm_hits,
        spill_read_failures_delta=0,
        spilled_pages=spilled_pages,
        index_pages=index_pages,
        write_through_pages_delta=spilled_pages,
        spill_requests_delta=1,
        converted_requests_delta=0,
        disk_read_bytes_delta=disk_read_bytes,
        metal_gib=metal_gib,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed=kv_format,
        slot_bytes_observed=slot_bytes,
    )


def _quiet_slot_windows(
    order: str, *, logical_cpus: int = 18, raw_ps: float = 4.0
) -> tuple[dict[str, Any], ...]:
    windows = []
    for slot_idx, arm_letter in enumerate(order):
        samples = [
            p0.EnvironmentSample(
                True,
                "nominal",
                raw_ps,
                True,
                logical_cpus=logical_cpus,
                machine_cpu_percent=raw_ps / float(logical_cpus),
            )
            for _ in range(2)
        ]
        summary = p0.summarize_environment_window(
            samples,
            decode_start_index=0,
            logical_cpus=logical_cpus,
            require_decode_samples=True,
        )
        summary["slot"] = slot_idx
        summary["arm_letter"] = arm_letter
        windows.append(summary)
    return tuple(windows)


def _make_tetrads_for_manifest(
    workloads: list[dict[str, Any]],
    base_tps: float,
    cand_tps: float,
    *,
    base_spill: bool = False,
    kv_format: str = "int8",
    base_build_id: str = STOCK_BUILD_ID,
    cand_build_id: str = STOCK_BUILD_ID,
    base_slot_bytes: int | None = 360_448,
    cand_slot_bytes: int = 360_448,
    jitter_scale: float = 0.002,
) -> list[p0.TetradResult]:
    result = []
    for idx, item in enumerate(workloads):
        jitter = 1.0 + ((idx % 5) - 2) * jitter_scale
        pt = item["prompt_tokens"]
        ot = item["max_output_tokens"]
        tsha = item["tokens_sha256"]
        if base_spill:
            assert base_slot_bytes is not None
            b0 = _spill_run(
                base_tps * jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                build_id=base_build_id,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
            b1 = _spill_run(
                base_tps / jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                build_id=base_build_id,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
        else:
            b0 = _resident_run(
                base_tps * jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                build_id=base_build_id,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
            b1 = _resident_run(
                base_tps / jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                build_id=base_build_id,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
        c0 = _spill_run(
            cand_tps * jitter,
            prompt_tokens=pt,
            completion_tokens=ot,
            tokens_sha=tsha,
            build_id=cand_build_id,
            kv_format=kv_format,
            slot_bytes=cand_slot_bytes,
        )
        c1 = _spill_run(
            cand_tps / jitter,
            prompt_tokens=pt,
            completion_tokens=ot,
            tokens_sha=tsha,
            build_id=cand_build_id,
            kv_format=kv_format,
            slot_bytes=cand_slot_bytes,
        )
        result.append(
            p0.TetradResult(
                workload_id=item["workload_id"],
                order=item["order"],
                base_runs=(b0, b1),
                cand_runs=(c0, c1),
                repeats=0,
                thermally_inconclusive=False,
                attempts=(
                    p0.TetradAttempt(
                        attempt_index=0,
                        quiet=True,
                        probe_errors=(),
                        base_runs=(b0, b1),
                        cand_runs=(c0, c1),
                        slot_windows=_quiet_slot_windows(item["order"]),
                    ),
                ),
            )
        )
    return result


def _golden_status_fixture(
    *,
    build_id: str = STOCK_BUILD_ID,
    read: int = 10,
    read_bytes: int = 40_960,
    disk_read_bytes: int = 65_536,
    hits: int = 100,
    read_failures: int = 0,
    spilled_pages: int = 128,
    index_pages: int = 128,
    wt_pages: int = 128,
    spill_requests: int = 1,
    converted: int = 0,
    verify_rows: str = "all",
    kv_format: str = "int8",
    model_sha: str = HEX_C,
    layout_sha: str = HEX_E,
    slot_bytes: int | None = 360_448,
    kv_spill_plan_null: bool = False,
    thermal_state: str = "nominal",
    hard_budget_bytes: int = 48 << 30,
    peak_bytes: int = 32 << 30,
    decode_gap_p99_ms: float = 10.2,
    active_lanes: int = 1,
    active_requests_count: int | None = None,
    b4_batches: int = 0,
) -> dict[str, Any]:
    spill_plan = None if kv_spill_plan_null else {"slot_bytes": slot_bytes}
    req_count = (
        active_requests_count if active_requests_count is not None else active_lanes
    )
    return {
        "verify_rows": verify_rows,
        "thermal_state": thermal_state,
        "identity": {
            "cache": {
                "build_id": build_id,
                "loaded_model_layout_sha256": layout_sha,
            },
            "kv": {
                "format": kv_format,
                "target_model_sha256": model_sha,
            },
        },
        "kv": {"allocated_bytes": 4 << 30},
        "state": {"active_lanes": active_lanes},
        "scheduler": {
            "decode_batches_by_width": {"b1": 1, "b2": 0, "b3": 0, "b4": b4_batches}
        },
        "active_requests": [{"id": i} for i in range(req_count)],
        "disk": {"read_bytes": disk_read_bytes},
        "memory_governor": {"limit_bytes": hard_budget_bytes},
        "memory_actual": {"peak_bytes": peak_bytes},
        "memory_plan": {
            "budget": {
                "shared_decode_bytes": 256 << 20,
                "shared_prefill_bytes": 256 << 20,
                "kv_spill": spill_plan,
            }
        },
        "metrics": {"decode_gap_ms": {"p99": decode_gap_p99_ms}},
        "kv_spill": {
            "requests": {
                "spill": spill_requests,
                "resident": 0,
                "converted": converted,
            },
            "pages": {
                "index": index_pages,
                "index_bytes": index_pages * 20_480,
                "spilled": spilled_pages,
                "spilled_bytes": spilled_pages * (slot_bytes or 0),
            },
            "write_through": {
                "pages": wt_pages,
                "bytes": wt_pages * (slot_bytes or 0),
            },
            "block_cache": {
                "bytes": 2 << 30,
                "hits": hits,
                "read": read,
                "read_bytes": read_bytes,
                "read_failures": read_failures,
            },
            "history_stream": {"staging_bytes": 256 << 20},
            "index_runway_bytes": 128 << 20,
        },
    }


def _status_event(
    payload: dict[str, Any], correlation_id: int = 1
) -> wire.StatusJsonEvent:
    return wire.StatusJsonEvent(
        correlation_id=correlation_id,
        json=json.dumps(payload).encode("utf-8"),
    )


def _create_production_assembly(
    root: Path,
    *,
    host_tag: str = "hostA",
    mtime_ns: int = 111_000_000,
    draft_source: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Create production-shaped `splash`, `splash.metallib`, and assembly dirs."""
    stock_dir = root / "stock"
    cand_dir = root / "cand"
    model_dir = root / "assembly"
    stock_dir.mkdir(parents=True)
    cand_dir.mkdir(parents=True)
    (model_dir / "target").mkdir(parents=True)
    (model_dir / "draft").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)

    stock_bin = stock_dir / "splash"
    stock_bin.write_bytes(b"ELF-STOCK-" + STOCK_BUILD_ID.encode("ascii") + b"-END")
    (stock_dir / "splash.metallib").write_bytes(b"stock-splash-metallib")

    cand_bin = cand_dir / "splash"
    cand_bin.write_bytes(b"ELF-CAND-" + CAND_BUILD_ID.encode("ascii") + b"-END")
    (cand_dir / "splash.metallib").write_bytes(b"candidate-splash-metallib")

    (model_dir / "config.json").write_text('{"model_type":"qwen4"}', encoding="utf-8")
    model_json: dict[str, Any] = {
        "format": "gguf",
        "vision_format": "none",
        "sources": {
            "target": {"repo": "Qwen/Qwen4-27B", "revision": "rev-target-1"},
            "draft": draft_source
            if draft_source is not None
            else {"repo": f"/Users/{host_tag}/drafts/dflash2", "revision": None},
        },
        "files": {
            "target/model-00001.gguf": {
                "path": f"/Users/{host_tag}/hub/blobs/model-00001.gguf",
                "bytes": 20,
                "mtime_ns": mtime_ns,
                "digest": HEX_C,
            }
        },
    }
    (model_dir / "model.json").write_text(json.dumps(model_json), encoding="utf-8")
    (model_dir / "target" / "model-00001.gguf").write_bytes(b"qwen4-target-weights")
    (model_dir / "draft" / "config.json").write_text(
        '{"draft":"dflash2"}', encoding="utf-8"
    )
    (model_dir / "draft" / "draft.safetensors").write_bytes(b"dflash2-draft-weights")
    (model_dir / "tokenizer" / "config.json").write_text(
        '{"model_type":"qwen4"}', encoding="utf-8"
    )
    (model_dir / "tokenizer" / "tokenizer.json").write_text(
        '{"version":"1.0"}', encoding="utf-8"
    )
    (model_dir / "tokenizer" / "tokenizer_config.json").write_text(
        '{"eos_token":"<|im_end|>"}', encoding="utf-8"
    )
    return stock_bin, cand_bin, model_dir


def _build_real_corpus_contexts(
    *, contexts: dict[str, tuple[int, int]] | None = None, count: int = 24
) -> dict[str, list[dict[str, Any]]]:
    ctx_map = contexts or dict(p0.CONFIRMATORY_CONTEXT_BUDGETS)
    out: dict[str, list[dict[str, Any]]] = {}
    for c_idx, (ctx_id, (pt, ot)) in enumerate(ctx_map.items()):
        docs = []
        for idx in range(count):
            toks = p0.frozen_prompt_tokens(
                pt, prompt_seed=700_000 + c_idx * 1_000 + idx
            )
            docs.append(
                {
                    "document_id": f"corpus-{ctx_id}-doc-{idx:03d}",
                    "prompt_tokens": pt,
                    "max_output_tokens": ot,
                    "tokens_sha256": p0.tokens_sha256(toks),
                }
            )
        out[ctx_id] = docs
    return out


def _observed_artifacts_for(
    manifest: dict[str, Any],
    arm_id: str,
    machine_id: str,
    *,
    runtime_build_id: str | None = "AUTO",
) -> dict[str, Any]:
    spec = manifest["arms"][arm_id]
    resolved_runtime_bid = (
        spec["expected_build_id"] if runtime_build_id == "AUTO" else runtime_build_id
    )
    return {
        "arm_id": arm_id,
        "machine_id": machine_id,
        "embedded_build_id_observed": spec["expected_build_id"],
        "runtime_build_id_observed": resolved_runtime_bid,
        "disk_policy": spec["disk_policy"],
        "local_model_json_sha256": HEX_F,
        **{k: spec[k] for k in p0.ARTIFACT_DIGEST_KEYS},
    }


def _valid_mini_receipt(
    manifest: dict[str, Any],
    *,
    shortfall_bytes: int = 0,
    startup_refusal: bool = False,
    serialized: bool = False,
    hard_budget_bytes: int = 48 << 30,
    hw_memsize_bytes: int = p0.MINI_MEMORY_BYTES,
    active_lanes_peak: int = 4,
    b4_batches: int = 2,
    b4_batches_before: int = 0,
    b4_batches_delta: int | None = None,
    environment_quiet: bool = True,
    probe_errors: list[str] | None = None,
    include_environment_window: bool = True,
) -> dict[str, Any]:
    obs = _observed_artifacts_for(
        manifest,
        "stock_spill",
        "Mac17,16",
        runtime_build_id=None if startup_refusal else "AUTO",
    )
    errs = list(probe_errors or [])
    env_window: dict[str, Any] | None = None
    if include_environment_window:
        env_raw = 4.0 if environment_quiet else 103.6
        env_samples = [
            p0.EnvironmentSample(
                True,
                "nominal",
                env_raw,
                environment_quiet,
                logical_cpus=18,
                machine_cpu_percent=env_raw / 18.0,
            )
            for _ in range(2)
        ]
        env_window = p0.summarize_environment_window(
            env_samples, logical_cpus=18, require_decode_samples=False
        )
    if startup_refusal:
        required_bytes = hard_budget_bytes + shortfall_bytes
        return {
            "manifest_sha256": manifest["manifest_sha256"],
            "synthetic": False,
            "startup_memory_refusal": True,
            "startup_failure_kind": "memory_budget",
            "startup_shortfall_bound": "device_memory",
            "environment_quiet": environment_quiet,
            "probe_errors": errs,
            "environment_window": env_window,
            "machine_id": "Mac17,16",
            "hw_memsize_bytes": hw_memsize_bytes,
            "git_commit": p0.STOCK_BASE_COMMIT,
            "kv_spill_mode": "always",
            "verify_rows": "all",
            "requested_lanes": 4,
            "requested_context_tokens": 262_144,
            "admitted_lanes": 0,
            "engine_active_lanes_peak": 0,
            "engine_b4_decode_batches": 0,
            "engine_b4_decode_batches_before": 0,
            "engine_b4_decode_batches_after": 0,
            "engine_b4_decode_batches_delta": 0,
            "cohort_spill_delta": None,
            "observed_artifacts": obs,
            "lanes": [],
            "memory_ledger": {
                "kv_base_bytes": 0,
                "kv_index_bytes": 0,
                "block_cache_bytes": 0,
                "history_stream_bytes": 0,
                "runway_bytes": 0,
                "speculative_scratch_bytes": 0,
                "hard_budget_bytes": hard_budget_bytes,
                "required_bytes": required_bytes,
                "shortfall_bytes": shortfall_bytes,
            },
        }
    lanes = []
    for idx in range(4):
        start_ns = 1_000_000 + (idx * 2_000_000 if serialized else idx * 10_000)
        done_ns = start_ns + (500_000 if serialized else 5_000_000)
        lanes.append(
            {
                "lane": idx,
                "prompt_tokens": p0.MINI_4X256K_DEFAULT_PROMPT_TOKENS,
                "max_output_tokens": p0.MINI_4X256K_DEFAULT_OUTPUT_TOKENS,
                "cache_salt": f"lane-{idx}-salt",
                "engine_start_ns": start_ns,
                "engine_done_ns": done_ns,
                "engine_lane": idx,
                "outcome": "admitted",
            }
        )
    required_bytes = (
        hard_budget_bytes + shortfall_bytes
        if shortfall_bytes > 0
        else hard_budget_bytes - (4 << 30)
    )
    resolved_b4_delta = (
        b4_batches - b4_batches_before if b4_batches_delta is None else b4_batches_delta
    )
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "synthetic": False,
        "startup_memory_refusal": False,
        "startup_failure_kind": None,
        "startup_shortfall_bound": None,
        "environment_quiet": environment_quiet,
        "probe_errors": errs,
        "environment_window": env_window,
        "machine_id": "Mac17,16",
        "hw_memsize_bytes": hw_memsize_bytes,
        "git_commit": p0.STOCK_BASE_COMMIT,
        "kv_spill_mode": "always",
        "verify_rows": "all",
        "requested_lanes": 4,
        "requested_context_tokens": 262_144,
        "admitted_lanes": 4,
        "engine_active_lanes_peak": active_lanes_peak,
        "engine_b4_decode_batches": b4_batches,
        "engine_b4_decode_batches_before": b4_batches_before,
        "engine_b4_decode_batches_after": b4_batches,
        "engine_b4_decode_batches_delta": resolved_b4_delta,
        "cohort_spill_delta": {
            "valid": True,
            "reason": "",
            "read_delta": 400,
            "logical_read_bytes_delta": 1_638_400,
            "disk_read_bytes_delta": 2_097_152,
            "hits_delta": 800,
            "read_failures_delta": 0,
            "spilled_pages": 1024,
            "index_pages": 1024,
            "write_through_pages_delta": 1024,
            "spill_requests_delta": 4,
            "converted_requests_delta": 0,
        },
        "observed_artifacts": obs,
        "lanes": lanes,
        "memory_ledger": {
            "kv_base_bytes": 4 << 30,
            "kv_index_bytes": 1 << 30,
            "block_cache_bytes": 2 << 30,
            "history_stream_bytes": 256 << 20,
            "runway_bytes": 128 << 20,
            "speculative_scratch_bytes": 512 << 20,
            "hard_budget_bytes": hard_budget_bytes,
            "required_bytes": required_bytes,
            "shortfall_bytes": shortfall_bytes,
        },
    }


def _build_manifest(
    *,
    real_corpus: bool = True,
    include_nvfp4: bool = False,
    include_res_cap: bool = False,
    machines: tuple[str, ...] = p0.DEFAULT_FLEET_MACHINES,
    context_budgets: dict[str, tuple[int, int]] | None = None,
    stock_build_id: str = STOCK_BUILD_ID,
    allow_non_stock_build_id: bool = False,
) -> dict[str, Any]:
    stock_dig = {
        "expected_build_id": stock_build_id,
        "binary_sha256": HEX_A,
        "metallib_sha256": HEX_B,
        "model_sha256": HEX_C,
        "draft_sha256": HEX_D,
        "tokenizer_sha256": HEX_E,
        "portable_config_sha256": HEX_F,
    }
    cand_dig = dict(
        stock_dig,
        expected_build_id=CAND_BUILD_ID,
        binary_sha256=HEX_B,
    )
    corpus = (
        _build_real_corpus_contexts(contexts=context_budgets) if real_corpus else None
    )
    return p0.build_frozen_manifest(
        stock_digests=stock_dig,
        candidate_digests=cand_dig if include_nvfp4 else None,
        stock_commit=p0.STOCK_BASE_COMMIT,
        candidate_commit=CAND_COMMIT_40 if include_nvfp4 else None,
        machines=machines,
        context_budgets=context_budgets,
        real_corpus_contexts=corpus,
        workloads_file_sha256=HEX_E if real_corpus else None,
        workloads_per_cell=24,
        seed=42,
        include_nvfp4=include_nvfp4,
        include_resident_capacity_only=include_res_cap,
        allow_non_stock_build_id=allow_non_stock_build_id,
    )


def _cell_payload(
    manifest: dict[str, Any],
    cell_name: str,
    *,
    base_tps: float = 300.0,
    cand_tps: float = 294.0,
    jitter_scale: float = 0.002,
) -> dict[str, Any]:
    mac, _ = p0.parse_cell_key(cell_name)
    tetrads = _make_tetrads_for_manifest(
        manifest["workloads"][cell_name],
        base_tps,
        cand_tps,
        jitter_scale=jitter_scale,
    )
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "machine_id": mac,
        "base_arm": "stock_resident",
        "cand_arm": "stock_spill",
        "base_mode": "resident",
        "cand_mode": "spill",
        "observed_artifacts": {
            "stock_resident": _observed_artifacts_for(manifest, "stock_resident", mac),
            "stock_spill": _observed_artifacts_for(manifest, "stock_spill", mac),
        },
        "tetrads": [dataclasses.asdict(t) for t in tetrads],
    }


def _build_eval_payload(
    manifest: dict[str, Any],
    *,
    base_tps: float = 300.0,
    cand_tps: float = 294.0,
    mini_shortfall_bytes: int = 0,
    mini_startup_refusal: bool = False,
    jitter_scale: float = 0.002,
) -> dict[str, Any]:
    cells = {
        cell_name: _cell_payload(
            manifest,
            cell_name,
            base_tps=base_tps,
            cand_tps=cand_tps,
            jitter_scale=jitter_scale,
        )
        for cell_name in manifest["required_cells"]
    }
    return {
        "manifest": manifest,
        "mini_4x256k_receipt": _valid_mini_receipt(
            manifest,
            shortfall_bytes=mini_shortfall_bytes,
            startup_refusal=mini_startup_refusal,
        ),
        "cells": cells,
    }


class Phase0KvSpillTests(unittest.TestCase):
    def test_two_column_comm_args_process_guard_all_cases(self) -> None:
        processes = [
            (10, "/bin/zsh", 'zsh -c "echo /build/splash serve"'),
            (11, "/bin/bash", "bash -lc '/opt/splash serve-native /models/qwen4'"),
            (
                20,
                "/opt/venv/bin/Python3",
                "/opt/venv/bin/Python3 -um server.server --port 8001",
            ),
            (
                21,
                "/opt/venv/bin/python3.13",
                "/opt/venv/bin/python3.13 -Pumserver.server --port 8001",
            ),
            (
                22,
                "/Users/x/My Tools/Python3",
                "/Users/x/My Tools/Python3 /Users/x/Application Support/Splash/server/server.py --port 8001",
            ),
            (
                23,
                "/Users/x/My Tools/Python3",
                "/Users/x/My Tools/Python3 -u -- /Users/x/Application Support/Splash/server/server.py --port 8001",
            ),
            (
                24,
                "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python",
                "/Users/x/My Splash/.venv/bin/python -u -P -m server.server --port 8001",
            ),
            (
                30,
                "/Users/x/My Tools/Python3",
                "/Users/x/My Tools/Python3 dev/benchmarks/phase0_kv_spill.py "
                "--stock-binary /Users/x/Application Support/build/splash",
            ),
            (
                31,
                "/usr/bin/python3",
                "python3 /repo/.venv/bin/pytest server/server.py",
            ),
            (
                32,
                "/usr/bin/python3",
                "python3 /repo/.venv/bin/pytest /abs/Splash/server/server.py",
            ),
            (
                33,
                "/usr/bin/python3",
                "python3 /repo/scripts/runner.py server/server.py",
            ),
            (
                34,
                "/usr/bin/python3",
                "python3 /repo/scripts/my_runner server/server.py",
            ),
            (
                35,
                "/usr/bin/python3",
                "python3 /Users/x/My Splash/.venv/bin/pytest ./server/server.py",
            ),
            (
                36,
                "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python",
                "/Users/x/My Splash/.venv/bin/python /Users/x/My Splash/.venv/bin/pytest ./server/server.py",
            ),
            (
                37,
                "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python",
                "/Users/x/My Splash - Dev/.venv/bin/python /Users/x/My Splash - Dev/.venv/bin/pytest ./server/server.py",
            ),
            (
                38,
                "/Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python",
                "/Users/x/My Splash - Dev/.venv/bin/python dev/benchmarks/phase0_kv_spill.py "
                "--stock-binary /Users/x/My Splash - Dev/build/splash --helper /other/.venv/bin/python",
            ),
            (
                40,
                "/Users/x/Application Support/Splash/splash",
                "/Users/x/Application Support/Splash/splash serve-native /models/qwen4 --token secret-abc",
            ),
            (
                41,
                "/Users/x/Application Support/Splash/splash",
                "/Users/x/Application Support/Splash/splash serve-native /models/qwen4",
            ),
        ]
        conflicts = p0.check_no_conflicting_splash_process_table(processes, {41})
        self.assertEqual(
            conflicts,
            [
                "pid=20 (Python3)",
                "pid=21 (python3.13)",
                "pid=22 (Python3)",
                "pid=23 (Python3)",
                "pid=24 (Python)",
                "pid=40 (splash)",
            ],
        )
        for entry in conflicts:
            self.assertNotIn("secret-abc", entry)
            self.assertNotIn("/models/qwen4", entry)

        # Standalone framework-symlinked venv & Homebrew launcher rows (zero splash child rows) MUST refuse launch!
        framework_comm = (
            "/Library/Frameworks/Python.framework/Versions/3.13/"
            "Resources/Python.app/Contents/MacOS/Python"
        )
        for pid, args_line in (
            (
                25,
                "/Users/x/Python Projects/.venv/bin/python -u -P -m server.server --port 8001",
            ),
            (
                26,
                "/Users/x/Python 3.13 Apps/My Python/.venv/bin/python3.13 -u -P -m server.server --port 8001",
            ),
            (
                27,
                "/Users/x/My Splash - Dev/.venv/bin/python -u -P -m server.server --port 8001",
            ),
            (
                28,
                "/opt/homebrew/Cellar/splash/1.9.2/libexec/python/bin/python3 -u -P -m server.server --port 8001",
            ),
        ):
            self.assertEqual(
                p0.check_no_conflicting_splash_process_table(
                    [(pid, framework_comm, args_line)],
                    set(),
                ),
                [f"pid={pid} (Python)"],
            )

        # Two-snapshot race reconciliation: PID 999 spawns between `comm` and `args` snapshots.
        calls: list[list[str]] = []

        def _fake_ps(cmd, **_kwargs):
            calls.append(list(cmd))
            if cmd == ["ps", "-axo", "pid=,comm="]:
                return subprocess.CompletedProcess(cmd, 0, "100 /bin/zsh\n", "")
            if cmd == ["ps", "-axo", "pid=,args="]:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    "100 /bin/zsh\n"
                    "999 /Users/x/Application Support/Splash/splash serve-native /models/qwen4\n",
                    "",
                )
            if cmd == ["ps", "-p", "999", "-o", "pid=,comm="]:
                return subprocess.CompletedProcess(
                    cmd, 0, "999 /Users/x/Application Support/Splash/splash\n", ""
                )
            raise AssertionError(f"unexpected ps call: {cmd}")

        reconciled = p0.collect_macos_process_table(run_cmd=_fake_ps)
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            p0.check_no_conflicting_splash_process_table(reconciled, set()),
            ["pid=999 (splash)"],
        )

        live_table = p0.collect_macos_process_table()
        self.assertTrue(len(live_table) > 0)
        self.assertTrue(any(pid == os.getpid() for pid, _, _ in live_table))

    def test_canonical_9b9c018a_stock_build_id_and_mislabeled_candidate_rejection(
        self,
    ) -> None:
        # 1. Self-contained temporary git repo test for compute_git_commit_build_id (100% shallow-clone CI safe!).
        with tempfile.TemporaryDirectory() as git_tmp:
            repo = Path(git_tmp) / "mini_repo"
            (repo / "dev" / "tools").mkdir(parents=True)
            (repo / "runtime" / "metal" / "kernels").mkdir(parents=True)
            (repo / "dev" / "tools" / "build_identity.py").write_bytes(b"id-tool\n")
            (repo / "runtime" / "engine.cpp").write_bytes(
                b"int engine() { return 0; }\n"
            )
            (repo / "runtime" / "metal" / "kernels" / "k.metal").write_bytes(
                b"kernel void k() {}\n"
            )
            (repo / "README.md").write_bytes(b"ignored non-production file\n")
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
                env=git_env,
                check=True,
            )
            head_sha = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
            self.assertTrue(p0.git_commit_exists(repo, head_sha))
            absent_sha = "0" * 40
            self.assertFalse(p0.git_commit_exists(repo, absent_sha))
            with self.assertRaises(LookupError):
                p0.compute_git_commit_build_id(repo, absent_sha)

            h = hashlib.sha256(p0.BUILD_ID_DOMAIN)

            def _rec(kind: bytes, name: bytes, val: bytes) -> None:
                h.update(kind)
                h.update(len(name).to_bytes(8, "big"))
                h.update(name)
                h.update(len(val).to_bytes(8, "big"))
                h.update(val)

            for k, v in sorted(p0.STOCK_BUILD_ID_CONSTANTS.items()):
                _rec(b"constant\0", k.encode(), v.encode())
            for rel in (
                "dev/tools/build_identity.py",
                "runtime/engine.cpp",
                "runtime/metal/kernels/k.metal",
            ):
                _rec(b"file\0", rel.encode(), (repo / rel).read_bytes())
            self.assertEqual(
                p0.compute_git_commit_build_id(repo, head_sha), "src-" + h.hexdigest()
            )

        # Conditional live-repo cross-check when 9b9c018a is present (no skip in shallow CI clones).
        if p0.git_commit_exists(Path("."), p0.STOCK_BASE_COMMIT):
            self.assertEqual(
                p0.compute_git_commit_build_id(Path("."), p0.STOCK_BASE_COMMIT),
                p0.STOCK_9B9C018A_BUILD_ID,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            s_dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            c_dig = p0.compute_arm_artifact_digests(cand_bin, model_dir)

            # Passing candidate binary as --stock-binary with BOTH --include-nvfp4 AND --stock-build-id omitted fails!
            with self.assertRaises(ValueError):
                p0.main(
                    [
                        "plan",
                        "--stock-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_dir),
                    ]
                )

            # Explicit --diagnostic on otherwise 100% confirmatory canonical-stock + 2-Mac real-corpus fixture
            # MUST persist diagnostic_mode=True and force DIAGNOSTIC_ONLY at 10,000 draws!
            conf_manifest = _build_manifest(
                real_corpus=True, allow_non_stock_build_id=False
            )
            diag_same_manifest = _build_manifest(
                real_corpus=True, allow_non_stock_build_id=True
            )
            self.assertFalse(conf_manifest["diagnostic_mode"])
            self.assertTrue(conf_manifest["confirmatory_eligible"])
            self.assertTrue(diag_same_manifest["diagnostic_mode"])
            self.assertFalse(diag_same_manifest["confirmatory_eligible"])

            # Tampering confirmatory_eligible=True while diagnostic_mode=True fails manifest validation.
            tampered_diag = json.loads(json.dumps(diag_same_manifest))
            tampered_diag["confirmatory_eligible"] = True
            tampered_diag["manifest_sha256"] = p0.canonical_manifest_sha256(
                tampered_diag
            )
            self.assertTrue(p0.validate_frozen_manifest(tampered_diag))

            for label, cand_tps, exp_conf in (
                ("fast", 295.0, "SKIP_TRACK_1B_GO_PHASE_2"),
                ("slow", 250.0, "TRIGGER_TRACK_1B"),
            ):
                p_conf = root / f"conf_{label}.json"
                p_conf.write_text(
                    json.dumps(
                        _build_eval_payload(
                            conf_manifest, base_tps=300.0, cand_tps=cand_tps
                        )
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(
                    p0.evaluate_json_file(p_conf, bootstrap_draws=10_000)[
                        "materiality_gate"
                    ]["verdict"],
                    exp_conf,
                )
                p_diag = root / f"diag_{label}.json"
                p_diag.write_text(
                    json.dumps(
                        _build_eval_payload(
                            diag_same_manifest, base_tps=300.0, cand_tps=cand_tps
                        )
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(
                    p0.evaluate_json_file(p_diag, bootstrap_draws=10_000)[
                        "materiality_gate"
                    ]["verdict"],
                    "DIAGNOSTIC_ONLY",
                )

            # CLI `plan --diagnostic` on canonical stock binary also persists diagnostic_mode=True.
            cli_diag_path = root / "cli_diag_manifest.json"
            self.assertEqual(
                p0.main(
                    [
                        "plan",
                        "--stock-binary",
                        str(stock_bin),
                        "--model-root",
                        str(model_dir),
                        "--diagnostic",
                        "--output",
                        str(cli_diag_path),
                    ]
                ),
                0,
            )
            cli_diag = json.loads(cli_diag_path.read_text("utf-8"))
            self.assertTrue(cli_diag["diagnostic_mode"])
            self.assertFalse(cli_diag["confirmatory_eligible"])

            # 8-char commit prefix, missing candidate_commit, identical binary/build_id, and cross-arm portable drift rejected!
            with self.assertRaises(ValueError):
                p0.build_frozen_manifest(
                    stock_digests=s_dig,
                    stock_commit="9b9c018a",
                    context_budgets={"128k": (128, 32), "256k": (256, 32)},
                )
            with self.assertRaises(ValueError):
                p0.build_frozen_manifest(
                    stock_digests=s_dig,
                    candidate_digests=c_dig,
                    stock_commit=p0.STOCK_BASE_COMMIT,
                    candidate_commit=None,
                    include_nvfp4=True,
                )
            with self.assertRaises(ValueError):
                p0.build_frozen_manifest(
                    stock_digests=s_dig,
                    candidate_digests=s_dig,
                    stock_commit=p0.STOCK_BASE_COMMIT,
                    candidate_commit=CAND_COMMIT_40,
                    include_nvfp4=True,
                )

            nvfp4_manifest = _build_manifest(
                real_corpus=False,
                include_nvfp4=True,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
            )
            self.assertEqual(p0.validate_frozen_manifest(nvfp4_manifest), [])
            bad_portable = json.loads(json.dumps(nvfp4_manifest))
            bad_portable["arms"]["nvfp4_compact"]["tokenizer_sha256"] = HEX_A
            bad_portable["manifest_sha256"] = p0.canonical_manifest_sha256(bad_portable)
            self.assertTrue(p0.validate_frozen_manifest(bad_portable))

    def test_extra_diagnostic_machine_cell_cannot_affect_confirmatory_gate(
        self,
    ) -> None:
        # Include an extra third machine Mac17,99 AND pass fleet machines in reversed order.
        manifest = _build_manifest(
            real_corpus=True,
            machines=("Mac17,6", "Mac17,16", "Mac17,99"),
        )
        self.assertEqual(
            manifest["required_cells"], list(p0.DEFAULT_CONFIRMATORY_CELLS)
        )
        self.assertEqual(
            manifest["diagnostic_cells"], ["Mac17,99:128k", "Mac17,99:256k"]
        )
        self.assertTrue(manifest["confirmatory_eligible"])
        self.assertEqual(p0.validate_frozen_manifest(manifest), [])

        with tempfile.TemporaryDirectory() as tmp:
            # 1. All 4 designated cells pass (295/300 -> lower_95 > 0.95), while extra Mac17,99:256k is slow (240/300)
            #    and Mac17,99:128k has a candidate crash -> MUST still SKIP_TRACK_1B_GO_PHASE_2!
            payload = _build_eval_payload(manifest, base_tps=300.0, cand_tps=295.0)
            payload["cells"]["Mac17,99:256k"] = _cell_payload(
                manifest, "Mac17,99:256k", base_tps=300.0, cand_tps=240.0
            )
            bad_diag = _cell_payload(
                manifest, "Mac17,99:128k", base_tps=300.0, cand_tps=295.0
            )
            for loc in (
                bad_diag["tetrads"][0]["cand_runs"][0],
                bad_diag["tetrads"][0]["attempts"][0]["cand_runs"][0],
            ):
                loc["ok"] = False
                loc["failure_kind"] = "crash"
            payload["cells"]["Mac17,99:128k"] = bad_diag

            p_pass = Path(tmp) / "extra_diag_pass.json"
            p_pass.write_text(json.dumps(payload), encoding="utf-8")
            res_pass = p0.evaluate_json_file(p_pass, bootstrap_draws=10_000)
            self.assertEqual(
                res_pass["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )
            self.assertEqual(
                set(res_pass["cells"].keys()), set(p0.DEFAULT_CONFIRMATORY_CELLS)
            )
            self.assertEqual(
                set(res_pass["diagnostic_cells"].keys()),
                {"Mac17,99:128k", "Mac17,99:256k"},
            )
            self.assertEqual(
                res_pass["diagnostic_cells"]["Mac17,99:128k"]["verdict"],
                "CANDIDATE_FAILED",
            )

            # 2. Broken extra diagnostic machine cell (missing runtime_build_id_observed / bad artifacts)
            #    records into diagnostic_cell_errors ONLY and NEVER forces HOLD_INCOMPLETE on valid 4 cells!
            payload_broken_diag = _build_eval_payload(
                manifest, base_tps=300.0, cand_tps=295.0
            )
            broken_extra = _cell_payload(
                manifest, "Mac17,99:256k", base_tps=300.0, cand_tps=295.0
            )
            broken_extra["observed_artifacts"]["stock_spill"][
                "runtime_build_id_observed"
            ] = None
            payload_broken_diag["cells"]["Mac17,99:256k"] = broken_extra
            p_bdiag = Path(tmp) / "broken_extra_diag.json"
            p_bdiag.write_text(json.dumps(payload_broken_diag), encoding="utf-8")
            res_bdiag = p0.evaluate_json_file(p_bdiag, bootstrap_draws=10_000)
            self.assertEqual(res_bdiag["manifest_errors"], [])
            self.assertTrue(len(res_bdiag["diagnostic_cell_errors"]) >= 1)
            self.assertEqual(
                res_bdiag["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # 2b. Extra diagnostic_cells entry with `"tetrads": null` MUST be caught into diagnostic_cell_errors
            #     without escaping or altering the 4-cell confirmatory verdict!
            payload_null_diag = _build_eval_payload(
                manifest, base_tps=300.0, cand_tps=295.0
            )
            null_extra = _cell_payload(
                manifest, "Mac17,99:256k", base_tps=300.0, cand_tps=295.0
            )
            null_extra["tetrads"] = None
            payload_null_diag["diagnostic_cells"] = {"Mac17,99:256k": null_extra}
            p_null_diag = Path(tmp) / "null_tetrads_diag.json"
            p_null_diag.write_text(json.dumps(payload_null_diag), encoding="utf-8")
            res_null_diag = p0.evaluate_json_file(p_null_diag, bootstrap_draws=10_000)
            self.assertEqual(res_null_diag["manifest_errors"], [])
            self.assertTrue(
                any("tetrads" in err for err in res_null_diag["diagnostic_cell_errors"])
            )
            self.assertEqual(
                res_null_diag["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # 3. Fast Mac17,99:256k cannot rescue a slow designated cell Mac17,6:256k!
            payload_slow = _build_eval_payload(manifest, base_tps=300.0, cand_tps=295.0)
            payload_slow["cells"]["Mac17,6:256k"] = _cell_payload(
                manifest, "Mac17,6:256k", base_tps=300.0, cand_tps=250.0
            )
            payload_slow["cells"]["Mac17,99:256k"] = _cell_payload(
                manifest, "Mac17,99:256k", base_tps=300.0, cand_tps=299.0
            )
            p_slow = Path(tmp) / "extra_diag_slow.json"
            p_slow.write_text(json.dumps(payload_slow), encoding="utf-8")
            res_slow = p0.evaluate_json_file(p_slow, bootstrap_draws=10_000)
            self.assertEqual(
                res_slow["materiality_gate"]["verdict"], "TRIGGER_TRACK_1B"
            )

    def test_mini_cohort_null_on_startup_full_validator_and_startup_memory_budget_bounds(
        self,
    ) -> None:
        manifest = _build_manifest(real_corpus=False)

        # (a) Startup memory refusal: cohort_spill_delta MUST be None AND runtime_build_id_observed MUST be None!
        ok_ref = _valid_mini_receipt(
            manifest, shortfall_bytes=2 << 30, startup_refusal=True
        )
        self.assertTrue(
            p0.validate_mini_4x256k_receipt(ok_ref, manifest=manifest)["valid"]
        )

        ref_nonnull_cohort = json.loads(json.dumps(ok_ref))
        ref_nonnull_cohort["cohort_spill_delta"] = {}
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(ref_nonnull_cohort, manifest=manifest)[
                "valid"
            ]
        )

        ref_nonnull_rt_bid = json.loads(json.dumps(ok_ref))
        ref_nonnull_rt_bid["observed_artifacts"]["runtime_build_id_observed"] = (
            STOCK_BUILD_ID
        )
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(ref_nonnull_rt_bid, manifest=manifest)[
                "valid"
            ]
        )

        # (b) Admitted mini receipt: NEVER trust `valid: true`; every spill counter is independently validated!
        adm_zero_reqs = _valid_mini_receipt(manifest, shortfall_bytes=0)
        adm_zero_reqs["cohort_spill_delta"]["valid"] = True
        adm_zero_reqs["cohort_spill_delta"]["spill_requests_delta"] = 0
        adm_zero_reqs["cohort_spill_delta"]["converted_requests_delta"] = 0
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(adm_zero_reqs, manifest=manifest)["valid"]
        )

        adm_read_fail = _valid_mini_receipt(manifest, shortfall_bytes=0)
        adm_read_fail["cohort_spill_delta"]["valid"] = True
        adm_read_fail["cohort_spill_delta"]["read_failures_delta"] = 1
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(adm_read_fail, manifest=manifest)["valid"]
        )

        adm_missing_key = _valid_mini_receipt(manifest, shortfall_bytes=0)
        del adm_missing_key["cohort_spill_delta"]["disk_read_bytes_delta"]
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(adm_missing_key, manifest=manifest)["valid"]
        )

        # Wrong 64 GiB hw_memsize_bytes and contradictory quiet + probe_errors still fail closed.
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                _valid_mini_receipt(manifest, hw_memsize_bytes=128 * (1 << 30)),
                manifest=manifest,
            )["valid"]
        )
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                _valid_mini_receipt(
                    manifest, environment_quiet=True, probe_errors=["pmset failed"]
                ),
                manifest=manifest,
            )["valid"]
        )

        # (c) Startup StartFailureKind.MEMORY_BUDGET (`memory_budget_admission`): required > budget > 0 vs 0/0!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
                include_resident_capacity_only=True,
            )

            # Live run_mini_4x256k_live rejects non-64 GiB host.
            with self.assertRaises(RuntimeError):
                p0.run_mini_4x256k_live(
                    stock_bin,
                    model_dir,
                    p0.STOCK_BASE_COMMIT,
                    manifest=m,
                    hardware_model_provider=lambda: "Mac17,16",
                    hardware_memsize_provider=lambda: 128 * (1 << 30),
                )

            def _make_mem_budget_rt(req_b: int, bud_b: int):
                class MemRT:
                    def __init__(self, command, env):
                        self._is_base = "--kv-spill" not in command
                        self.restart_count = 0
                        self._calls = 0

                    def start(self):
                        pass

                    def wait_ready(self, timeout=5.0):
                        if self._is_base:
                            raise native_runtime.EngineStartFailed(
                                wire.StartFailedEvent(
                                    kind=wire.StartFailureKind.MEMORY_BUDGET,
                                    bound=wire.ShortfallBound.DEVICE_MEMORY,
                                    required_bytes=req_b,
                                    budget_bytes=bud_b,
                                    plan_context_tokens=0,
                                    message=b"memory budget exceeded",
                                )
                            )
                        return True

                    def status(self, timeout=5.0, *, fail_unanswered=False):
                        self._calls += 1
                        after = self._calls >= 3
                        return _status_event(
                            _golden_status_fixture(
                                build_id=STOCK_BUILD_ID,
                                read=40 if after else 0,
                                read_bytes=163_840 if after else 0,
                                disk_read_bytes=200_000 if after else 0,
                                hits=100 if after else 0,
                                spilled_pages=64 if after else 0,
                                index_pages=64 if after else 0,
                                wt_pages=64 if after else 0,
                                spill_requests=1 if after else 0,
                            ),
                            correlation_id=self._calls,
                        )

                    def submit(self, req, *, on_event=None):
                        class Call:
                            def result(self, timeout=None):
                                if on_event is not None:
                                    on_event(
                                        self,
                                        wire.StartEvent(
                                            request_id=1,
                                            lane=0,
                                            matched_prompt_tokens=0,
                                        ),
                                    )
                                    on_event(
                                        self,
                                        wire.TokensEvent(
                                            request_id=1,
                                            sequence_offset=0,
                                            tokens=(1, 2, 3, 4),
                                        ),
                                    )
                                return wire.DoneEvent(
                                    request_id=1,
                                    reason=wire.FinishReason.LENGTH,
                                    prompt_tokens=len(req.frame.prompt_tokens),
                                    completion_tokens=req.frame.logical_max_output_tokens,
                                    prefill_micros=100_000,
                                    decode_micros=100_000,
                                    wall_micros=200_000,
                                    option_logits=(),
                                    deduplicated_tokens=0,
                                    drafted_tokens=20,
                                    accepted_draft_tokens=16,
                                    draft_cycles=4,
                                    bounded=False,
                                )

                            def cancel(self):
                                return True

                        return Call()

                    def close(self):
                        pass

                return MemRT

            w1 = m["workloads"]["Mac17,16:256k_cap_probe"][:1]
            t_valid, meta_valid = p0.run_cell_live(
                cell_name="Mac17,16:256k_cap_probe",
                workloads=w1,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="resident_capacity_only",
                cand_arm="stock_spill",
                base_expected_slot_bytes=None,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_mem_budget_rt(52 << 30, 48 << 30),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            base_s = t_valid[0].base_runs[0]
            self.assertEqual(base_s.failure_kind, "memory_budget_admission")
            self.assertTrue(base_s.memory_capacity_receipt_verified)
            self.assertEqual(base_s.startup_required_bytes, 52 << 30)
            self.assertEqual(base_s.startup_budget_bytes, 48 << 30)
            self.assertEqual(base_s.embedded_build_id_observed, STOCK_BUILD_ID)
            self.assertIsNone(base_s.runtime_build_id_observed)
            self.assertIsNone(
                meta_valid["observed_artifacts"]["resident_capacity_only"][
                    "runtime_build_id_observed"
                ]
            )
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe",
                    t_valid,
                    min_tetrads=1,
                    base_arm_spec=m["arms"]["resident_capacity_only"],
                    cand_arm_spec=m["arms"]["stock_spill"],
                    workload_specs={w1[0]["workload_id"]: w1[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "CAPACITY_RESCUE_PASS",
            )

            # Invalid required=0, budget=0 AND positive equal-byte 48GiB==48GiB -> BLOCKED_BASELINE_FAULT!
            for bad_req, bad_bud in ((0, 0), (48 << 30, 48 << 30)):
                t_bad_mem, _ = p0.run_cell_live(
                    cell_name="Mac17,16:256k_cap_probe",
                    workloads=w1,
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_dir,
                    manifest=m,
                    manifest_sha256=m["manifest_sha256"],
                    base_arm="resident_capacity_only",
                    cand_arm="stock_spill",
                    base_expected_slot_bytes=None,
                    cand_expected_slot_bytes=360_448,
                    runtime_factory=_make_mem_budget_rt(bad_req, bad_bud),
                    hardware_model_provider=lambda: "Mac17,16",
                    probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                    poll_interval_s=0.05,
                    verify_artifacts=True,
                )
                self.assertFalse(
                    t_bad_mem[0].base_runs[0].memory_capacity_receipt_verified
                )
                self.assertEqual(
                    p0.evaluate_cell(
                        "Mac17,16:256k_cap_probe",
                        t_bad_mem,
                        min_tetrads=1,
                        base_arm_spec=m["arms"]["resident_capacity_only"],
                        cand_arm_spec=m["arms"]["stock_spill"],
                        workload_specs={w1[0]["workload_id"]: w1[0]},
                        bootstrap_draws=100,
                    )["verdict"],
                    "BLOCKED_BASELINE_FAULT",
                )

            # End-to-end stock_resident pre-Ready MEMORY_BUDGET refusal round-trip: run_cell_live -> evaluate_json_file!
            w_all = m["workloads"]["Mac17,16:256k"]
            t_res_ref, meta_res_ref = p0.run_cell_live(
                cell_name="Mac17,16:256k",
                workloads=w_all,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="stock_resident",
                cand_arm="stock_spill",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_mem_budget_rt(52 << 30, 48 << 30),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertIsNone(
                meta_res_ref["observed_artifacts"]["stock_resident"][
                    "runtime_build_id_observed"
                ]
            )
            self.assertEqual(
                meta_res_ref["observed_artifacts"]["stock_spill"][
                    "runtime_build_id_observed"
                ],
                STOCK_BUILD_ID,
            )
            rt_payload = _build_eval_payload(m)
            rt_payload["cells"]["Mac17,16:256k"] = {
                "manifest_sha256": m["manifest_sha256"],
                **meta_res_ref,
                "tetrads": [dataclasses.asdict(t) for t in t_res_ref],
            }
            rt_path = root / "stock_res_pre_ready.json"
            rt_path.write_text(json.dumps(rt_payload), encoding="utf-8")
            rt_eval = p0.evaluate_json_file(rt_path, bootstrap_draws=500)
            self.assertEqual(rt_eval["manifest_errors"], [])
            self.assertEqual(
                rt_eval["cells"]["Mac17,16:256k"]["verdict"], "CAPACITY_RESCUE_PASS"
            )
            # Required cell lacking Stage B timing still holds materiality gate at HOLD_INCOMPLETE.
            self.assertEqual(rt_eval["materiality_gate"]["verdict"], "HOLD_INCOMPLETE")

            # Forging non-null arm runtime_build_id_observed on an all-pre-Ready arm fails manifest_errors!
            forged_arm_rt = json.loads(json.dumps(rt_payload))
            forged_arm_rt["cells"]["Mac17,16:256k"]["observed_artifacts"][
                "stock_resident"
            ]["runtime_build_id_observed"] = STOCK_BUILD_ID
            forged_path = root / "forged_arm_rt.json"
            forged_path.write_text(json.dumps(forged_arm_rt), encoding="utf-8")
            self.assertTrue(
                p0.evaluate_json_file(forged_path, bootstrap_draws=500)[
                    "manifest_errors"
                ]
            )

            # Per-sample build-ID mutations (both final and last attempt, with valid arm metadata):
            # 1) Wrong embedded_build_id_observed on ok=True sample (even with matching runtime_build_id_observed) -> fail!
            bad_emb = _build_eval_payload(m)
            for loc in (
                bad_emb["cells"]["Mac17,16:128k"]["tetrads"][0]["base_runs"][0],
                bad_emb["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][-1][
                    "base_runs"
                ][0],
            ):
                loc["embedded_build_id_observed"] = CAND_BUILD_ID
            bad_emb_p = root / "bad_emb.json"
            bad_emb_p.write_text(json.dumps(bad_emb), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(bad_emb_p, bootstrap_draws=500)["cells"][
                    "Mac17,16:128k"
                ]["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

            # 2) Non-null runtime_build_id_observed on pre-Ready memory_budget_admission sample -> BLOCKED_BASELINE_FAULT!
            bad_pre_rt = json.loads(json.dumps(rt_payload))
            for loc in (
                bad_pre_rt["cells"]["Mac17,16:256k"]["tetrads"][0]["base_runs"][0],
                bad_pre_rt["cells"]["Mac17,16:256k"]["tetrads"][0]["attempts"][-1][
                    "base_runs"
                ][0],
            ):
                loc["runtime_build_id_observed"] = STOCK_BUILD_ID
            bad_pre_p = root / "bad_pre_rt.json"
            bad_pre_p.write_text(json.dumps(bad_pre_rt), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(bad_pre_p, bootstrap_draws=500)["cells"][
                    "Mac17,16:256k"
                ]["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

            # 3) In-flight memory_capacity_admission requires runtime_build_id_observed == expected_build_id!
            w_cap = m["workloads"]["Mac17,16:256k"][0]
            good_sp = _spill_run(
                290.0,
                prompt_tokens=256,
                completion_tokens=32,
                tokens_sha=w_cap["tokens_sha256"],
            )
            inflight_ok = p0.RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="memory_capacity_admission",
                memory_capacity_receipt_verified=True,
                workload_tokens_sha256=w_cap["tokens_sha256"],
                embedded_build_id_observed=STOCK_BUILD_ID,
                runtime_build_id_observed=STOCK_BUILD_ID,
            )
            inflight_bad = dataclasses.replace(
                inflight_ok, runtime_build_id_observed=None
            )
            legacy_oom_bad = dataclasses.replace(
                inflight_ok,
                failure_kind="oom",
                runtime_build_id_observed=CAND_BUILD_ID,
            )
            for sample_variant, expected_verdict in (
                (inflight_ok, "CAPACITY_RESCUE_PASS"),
                (inflight_bad, "BLOCKED_BASELINE_FAULT"),
                (legacy_oom_bad, "BLOCKED_BASELINE_FAULT"),
            ):
                tet_inf = p0.TetradResult(
                    workload_id=w_cap["workload_id"],
                    order=w_cap["order"],
                    base_runs=(sample_variant, sample_variant),
                    cand_runs=(good_sp, good_sp),
                    repeats=0,
                    thermally_inconclusive=False,
                    attempts=(
                        p0.TetradAttempt(
                            attempt_index=0,
                            quiet=True,
                            probe_errors=(),
                            base_runs=(sample_variant, sample_variant),
                            cand_runs=(good_sp, good_sp),
                        ),
                    ),
                )
                self.assertEqual(
                    p0.evaluate_cell(
                        "Mac17,16:256k",
                        [tet_inf],
                        min_tetrads=1,
                        base_arm_spec=m["arms"]["stock_resident"],
                        cand_arm_spec=m["arms"]["stock_spill"],
                        workload_specs={w_cap["workload_id"]: w_cap},
                        bootstrap_draws=100,
                    )["verdict"],
                    expected_verdict,
                )

    def test_shared_document_id_composite_corpus_lookup_both_orders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)

            docs_128 = [
                {
                    "document_id": f"doc-shared-{i:03d}",
                    "prompt_token_ids": list(
                        p0.frozen_prompt_tokens(64, prompt_seed=1_000 + i)
                    ),
                    "max_output_tokens": 16,
                }
                for i in range(24)
            ]
            docs_256 = [
                {
                    "document_id": f"doc-shared-{i:03d}",
                    "prompt_token_ids": list(
                        p0.frozen_prompt_tokens(96, prompt_seed=2_000 + i)
                    ),
                    "max_output_tokens": 16,
                }
                for i in range(24)
            ]

            # Duplicate canonical corpus context keys ("256k" + "256k_nvfp4" -> both "256k") MUST raise ValueError!
            dup_wf = root / "dup_canonical_ctx.json"
            dup_wf.write_text(
                json.dumps(
                    {
                        "workload_source": "real_corpus",
                        "contexts": {"256k": docs_256, "256k_nvfp4": docs_128},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                p0.load_real_corpus_workloads(dup_wf)

            for order_tag, ctx_dict in (
                ("128_first", {"128k": docs_128, "256k": docs_256}),
                ("256_first", {"256k": docs_256, "128k": docs_128}),
            ):
                wf = root / f"corpus_{order_tag}.json"
                wf.write_text(
                    json.dumps(
                        {"workload_source": "real_corpus", "contexts": ctx_dict}
                    ),
                    encoding="utf-8",
                )
                m_out = root / f"manifest_{order_tag}.json"
                self.assertEqual(
                    p0.main(
                        [
                            "plan",
                            "--stock-binary",
                            str(stock_bin),
                            "--model-root",
                            str(model_dir),
                            "--workloads-file",
                            str(wf),
                            "--context-spec",
                            "128k:64:16",
                            "--context-spec",
                            "256k:96:16",
                            "--output",
                            str(m_out),
                        ]
                    ),
                    0,
                )
                manifest = json.loads(m_out.read_text("utf-8"))
                self.assertEqual(p0.validate_frozen_manifest(manifest), [])
                corpus_idx = p0.load_real_corpus_workloads(wf)

                for cell_name, exp_len, exp_docs in (
                    ("Mac17,16:128k", 64, docs_128),
                    ("Mac17,16:256k", 96, docs_256),
                ):
                    seen_prompts: list[tuple[int, ...]] = []

                    class RecorderRT:
                        def __init__(self, command, env):
                            self._is_spill = "--kv-spill" in command
                            self.restart_count = 0
                            self._calls = 0

                        def start(self):
                            pass

                        def wait_ready(self, timeout=5.0):
                            return True

                        def status(self, timeout=5.0, *, fail_unanswered=False):
                            self._calls += 1
                            after = self._calls >= 3
                            return _status_event(
                                _golden_status_fixture(
                                    build_id=STOCK_BUILD_ID,
                                    read=32 if (self._is_spill and after) else 0,
                                    read_bytes=(
                                        131_072 if (self._is_spill and after) else 0
                                    ),
                                    disk_read_bytes=(
                                        163_840 if (self._is_spill and after) else 0
                                    ),
                                    hits=64 if (self._is_spill and after) else 0,
                                    spilled_pages=(
                                        64 if (self._is_spill and after) else 0
                                    ),
                                    index_pages=(
                                        64 if (self._is_spill and after) else 0
                                    ),
                                    wt_pages=64 if (self._is_spill and after) else 0,
                                    spill_requests=(
                                        1 if (self._is_spill and after) else 0
                                    ),
                                ),
                                correlation_id=self._calls,
                            )

                        def submit(self, req, *, on_event=None):
                            seen_prompts.append(tuple(req.frame.prompt_tokens))

                            class Call:
                                def result(self, timeout=None):
                                    if on_event is not None:
                                        on_event(
                                            self,
                                            wire.StartEvent(
                                                request_id=1,
                                                lane=0,
                                                matched_prompt_tokens=0,
                                            ),
                                        )
                                        on_event(
                                            self,
                                            wire.TokensEvent(
                                                request_id=1,
                                                sequence_offset=0,
                                                tokens=(1, 2, 3, 4),
                                            ),
                                        )
                                    return wire.DoneEvent(
                                        request_id=1,
                                        reason=wire.FinishReason.LENGTH,
                                        prompt_tokens=len(req.frame.prompt_tokens),
                                        completion_tokens=req.frame.logical_max_output_tokens,
                                        prefill_micros=50_000,
                                        decode_micros=100_000,
                                        wall_micros=150_000,
                                        option_logits=(),
                                        deduplicated_tokens=0,
                                        drafted_tokens=16,
                                        accepted_draft_tokens=12,
                                        draft_cycles=4,
                                        bounded=False,
                                    )

                                def cancel(self):
                                    return True

                            return Call()

                        def close(self):
                            pass

                    w0 = manifest["workloads"][cell_name][:1]
                    tetrads, _ = p0.run_cell_live(
                        cell_name=cell_name,
                        workloads=w0,
                        stock_binary=stock_bin,
                        candidate_binary=cand_bin,
                        model_root=model_dir,
                        manifest=manifest,
                        manifest_sha256=manifest["manifest_sha256"],
                        base_arm="stock_resident",
                        cand_arm="stock_spill",
                        base_expected_slot_bytes=360_448,
                        cand_expected_slot_bytes=360_448,
                        real_corpus_index=corpus_idx,
                        runtime_factory=RecorderRT,
                        hardware_model_provider=lambda: "Mac17,16",
                        probe_env=lambda: p0.EnvironmentSample(
                            True, "nominal", 2.0, True
                        ),
                        poll_interval_s=0.05,
                        verify_artifacts=True,
                    )
                    self.assertEqual(len(seen_prompts), 4)
                    expected_vec = tuple(exp_docs[0]["prompt_token_ids"])
                    for vec in seen_prompts:
                        self.assertEqual(len(vec), exp_len)
                        self.assertEqual(vec, expected_vec)
                    self.assertEqual(
                        p0.evaluate_cell(
                            cell_name,
                            tetrads,
                            min_tetrads=1,
                            base_arm_spec=manifest["arms"]["stock_resident"],
                            cand_arm_spec=manifest["arms"]["stock_spill"],
                            workload_specs={w0[0]["workload_id"]: w0[0]},
                            bootstrap_draws=100,
                        )["verdict"],
                        "COMPLETE",
                    )

    def test_portable_local_draft_path_normalization_and_shard_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_a, _, asm_a = _create_production_assembly(
                root / "mac_a",
                host_tag="m5max",
                mtime_ns=111_111_111,
                draft_source={"repo": "/Users/m5max/drafts/dflash2", "revision": None},
            )
            stock_b, _, asm_b = _create_production_assembly(
                root / "mac_b",
                host_tag="macmini",
                mtime_ns=999_999_999,
                draft_source={
                    "repo": "/Users/macmini/alt/dflash2",
                    "revision": None,
                },
            )
            dig_a = p0.compute_arm_artifact_digests(stock_a, asm_a)
            dig_b = p0.compute_arm_artifact_digests(stock_b, asm_b)

            # Host-local model.json differs (paths, mtimes, local draft path), yet ALL portable digests match!
            self.assertNotEqual(
                dig_a["local_model_json_sha256"], dig_b["local_model_json_sha256"]
            )
            for key in p0.ARTIFACT_DIGEST_KEYS:
                self.assertEqual(dig_a[key], dig_b[key], f"portable mismatch on {key}")

            manifest = p0.build_frozen_manifest(
                stock_digests=dig_a,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )
            obs_b = p0.verify_on_disk_artifacts(
                manifest,
                "stock_resident",
                stock_b,
                asm_b,
                hardware_model_provider=lambda: "Mac17,16",
            )
            self.assertEqual(obs_b["embedded_build_id_observed"], STOCK_BUILD_ID)
            self.assertIsNone(obs_b["runtime_build_id_observed"])

            # Remote Hub draft source with non-null revision is NOT erased!
            _, _, asm_hub1 = _create_production_assembly(
                root / "hub1",
                draft_source={"repo": "Qwen/dflash2", "revision": "rev-1"},
            )
            _, _, asm_hub2 = _create_production_assembly(
                root / "hub2",
                draft_source={"repo": "Qwen/dflash2", "revision": "rev-2"},
            )
            self.assertNotEqual(
                p0.compute_arm_artifact_digests(stock_a, asm_hub1)[
                    "portable_config_sha256"
                ],
                p0.compute_arm_artifact_digests(stock_a, asm_hub2)[
                    "portable_config_sha256"
                ],
            )

            # Mutating ANY weight/config/metallib shard fails verification!
            for path, bad_bytes in (
                (asm_b / "target" / "model-00001.gguf", b"corrupt-target"),
                (asm_b / "draft" / "draft.safetensors", b"corrupt-draft"),
                (asm_b / "tokenizer" / "tokenizer.json", b'{"version":"corrupt"}'),
                (asm_b / "config.json", b'{"model_type":"corrupt"}'),
                (stock_b.parent / "splash.metallib", b"corrupt-metallib"),
            ):
                orig = path.read_bytes()
                path.write_bytes(bad_bytes)
                try:
                    with self.assertRaises(ValueError):
                        p0.verify_on_disk_artifacts(
                            manifest,
                            "stock_resident",
                            stock_b,
                            asm_b,
                            hardware_model_provider=lambda: "Mac17,16",
                        )
                finally:
                    path.write_bytes(orig)

    def test_context_budget_policy_enforcement_explicit_bounded_and_noisy_retry(
        self,
    ) -> None:
        manifest = _build_manifest(
            real_corpus=False,
            include_res_cap=True,
            context_budgets={"128k": (128, 32), "256k": (256, 32)},
        )

        # (a) Imported `context_budget_admission` on `matched_disk` cell -> BLOCKED_BASELINE_FAULT!
        w_matched = manifest["workloads"]["Mac17,16:256k"][0]
        ref_sample = p0.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="context_budget_admission",
            memory_capacity_receipt_verified=True,
            plan_context_tokens=128,
            requested_context_tokens=288,
            workload_tokens_sha256=w_matched["tokens_sha256"],
            embedded_build_id_observed=STOCK_BUILD_ID,
            runtime_build_id_observed=None,
        )
        good_spill = _spill_run(
            290.0,
            prompt_tokens=256,
            completion_tokens=32,
            tokens_sha=w_matched["tokens_sha256"],
        )
        tet_ctx = p0.TetradResult(
            workload_id=w_matched["workload_id"],
            order=w_matched["order"],
            base_runs=(ref_sample, ref_sample),
            cand_runs=(good_spill, good_spill),
            repeats=0,
            thermally_inconclusive=False,
            attempts=(
                p0.TetradAttempt(
                    attempt_index=0,
                    quiet=True,
                    probe_errors=(),
                    base_runs=(ref_sample, ref_sample),
                    cand_runs=(good_spill, good_spill),
                ),
            ),
        )
        self.assertEqual(
            p0.evaluate_cell(
                "Mac17,16:256k",
                [tet_ctx],
                min_tetrads=1,
                base_arm_spec=manifest["arms"]["stock_resident"],
                cand_arm_spec=manifest["arms"]["stock_spill"],
                workload_specs={w_matched["workload_id"]: w_matched},
                bootstrap_draws=100,
            )["verdict"],
            "BLOCKED_BASELINE_FAULT",
        )
        # Same refusal on `resident_capacity_only` IS accepted as CAPACITY_RESCUE_PASS!
        self.assertEqual(
            p0.evaluate_cell(
                "Mac17,16:256k_cap_probe",
                [tet_ctx],
                min_tetrads=1,
                base_arm_spec=manifest["arms"]["resident_capacity_only"],
                cand_arm_spec=manifest["arms"]["stock_spill"],
                workload_specs={w_matched["workload_id"]: w_matched},
                bootstrap_draws=100,
            )["verdict"],
            "CAPACITY_RESCUE_PASS",
        )

        # (b) Omitting explicit `bounded` bool on ok=True sample -> HOLD_INCOMPLETE!
        payload = _build_eval_payload(manifest)
        del payload["cells"]["Mac17,16:128k"]["tetrads"][0]["cand_runs"][0]["bounded"]
        with tempfile.TemporaryDirectory() as tmp:
            p_missing = Path(tmp) / "missing_bounded.json"
            p_missing.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_missing, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

        # (c) Live noisy retry on valid 0 < 128 < 288 vs immediate BLOCKED_BASELINE_FAULT on 288 >= 288!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            live_m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
                include_resident_capacity_only=True,
            )

            def _make_cap_rt(plan_ctx: int):
                class CapRT:
                    def __init__(self, command, env):
                        self._is_zero_disk = command[5] == "0"
                        self.restart_count = 0
                        self._calls = 0

                    def start(self):
                        pass

                    def wait_ready(self, timeout=5.0):
                        if self._is_zero_disk:
                            raise native_runtime.EngineStartFailed(
                                wire.StartFailedEvent(
                                    kind=wire.StartFailureKind.CONTEXT_BUDGET,
                                    bound=wire.ShortfallBound.DEVICE_MEMORY,
                                    required_bytes=0,
                                    budget_bytes=0,
                                    plan_context_tokens=plan_ctx,
                                    message=b"context exceeds resident plan",
                                )
                            )
                        return True

                    def status(self, timeout=5.0, *, fail_unanswered=False):
                        self._calls += 1
                        after = self._calls >= 3
                        return _status_event(
                            _golden_status_fixture(
                                build_id=STOCK_BUILD_ID,
                                read=40 if after else 0,
                                read_bytes=163_840 if after else 0,
                                disk_read_bytes=200_000 if after else 0,
                                hits=100 if after else 0,
                                spilled_pages=64 if after else 0,
                                index_pages=64 if after else 0,
                                wt_pages=64 if after else 0,
                                spill_requests=1 if after else 0,
                            ),
                            correlation_id=self._calls,
                        )

                    def submit(self, req, *, on_event=None):
                        class Call:
                            def result(self, timeout=None):
                                if on_event is not None:
                                    on_event(
                                        self,
                                        wire.StartEvent(
                                            request_id=1,
                                            lane=0,
                                            matched_prompt_tokens=0,
                                        ),
                                    )
                                    on_event(
                                        self,
                                        wire.TokensEvent(
                                            request_id=1,
                                            sequence_offset=0,
                                            tokens=(1, 2, 3, 4),
                                        ),
                                    )
                                return wire.DoneEvent(
                                    request_id=1,
                                    reason=wire.FinishReason.LENGTH,
                                    prompt_tokens=len(req.frame.prompt_tokens),
                                    completion_tokens=req.frame.logical_max_output_tokens,
                                    prefill_micros=100_000,
                                    decode_micros=100_000,
                                    wall_micros=200_000,
                                    option_logits=(),
                                    deduplicated_tokens=0,
                                    drafted_tokens=20,
                                    accepted_draft_tokens=16,
                                    draft_cycles=4,
                                    bounded=False,
                                )

                            def cancel(self):
                                return True

                        return Call()

                    def close(self):
                        pass

                return CapRT

            w1 = live_m["workloads"]["Mac17,16:256k_cap_probe"][:1]
            probe_n = {"n": 0}

            def _noisy_once() -> p0.EnvironmentSample:
                probe_n["n"] += 1
                if probe_n["n"] == 1:
                    return p0.EnvironmentSample(
                        True,
                        "nominal",
                        103.6,
                        False,
                        logical_cpus=18,
                        machine_cpu_percent=103.6 / 18.0,
                    )
                return p0.EnvironmentSample(
                    True,
                    "nominal",
                    2.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=2.0 / 18.0,
                )

            t_ok, _ = p0.run_cell_live(
                cell_name="Mac17,16:256k_cap_probe",
                workloads=w1,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=live_m,
                manifest_sha256=live_m["manifest_sha256"],
                base_arm="resident_capacity_only",
                cand_arm="stock_spill",
                base_expected_slot_bytes=None,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_cap_rt(128),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=_noisy_once,
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertEqual(len(t_ok[0].attempts), 2)
            self.assertTrue(t_ok[0].attempts[-1].quiet)
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe",
                    t_ok,
                    min_tetrads=1,
                    base_arm_spec=live_m["arms"]["resident_capacity_only"],
                    cand_arm_spec=live_m["arms"]["stock_spill"],
                    workload_specs={w1[0]["workload_id"]: w1[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "CAPACITY_RESCUE_PASS",
            )

            t_bad, _ = p0.run_cell_live(
                cell_name="Mac17,16:256k_cap_probe",
                workloads=w1,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=live_m,
                manifest_sha256=live_m["manifest_sha256"],
                base_arm="resident_capacity_only",
                cand_arm="stock_spill",
                base_expected_slot_bytes=None,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_cap_rt(288),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(
                    True,
                    "nominal",
                    103.6,
                    False,
                    logical_cpus=18,
                    machine_cpu_percent=103.6 / 18.0,
                ),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertEqual(len(t_bad[0].attempts), 1)
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe",
                    t_bad,
                    min_tetrads=1,
                    base_arm_spec=live_m["arms"]["resident_capacity_only"],
                    cand_arm_spec=live_m["arms"]["stock_spill"],
                    workload_specs={w1[0]["workload_id"]: w1[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

    def test_first_emit_subtraction_and_ignore_eos_wire_flag(self) -> None:
        self.assertAlmostEqual(
            p0.compute_pure_decode_tps(2_048, 4, 1_000_000), 2_044.0, places=9
        )
        with self.assertRaises(ValueError):
            p0.compute_pure_decode_tps(2_048, 0, 1_000_000)
        with self.assertRaises(ValueError):
            p0.compute_pure_decode_tps(2_048, 2_048, 1_000_000)

        captured_flags: list[int] = []
        captured_salts: list[int] = []

        class WireInspectRT:
            def __init__(self, command, env):
                self.restart_count = 0
                self._calls = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                self._calls += 1
                after = self._calls >= 3
                return _status_event(
                    _golden_status_fixture(
                        build_id=STOCK_BUILD_ID,
                        read=16 if after else 0,
                        read_bytes=65_536 if after else 0,
                        disk_read_bytes=98_304 if after else 0,
                        hits=32 if after else 0,
                        spilled_pages=32 if after else 0,
                        index_pages=32 if after else 0,
                        wt_pages=32 if after else 0,
                        spill_requests=1 if after else 0,
                        decode_gap_p99_ms=11.75,
                    ),
                    correlation_id=self._calls,
                )

            def submit(self, req, *, on_event=None):
                captured_flags.append(req.frame.flags)
                captured_salts.append(req.frame.cache_salt)

                class Call:
                    def result(self, timeout=None):
                        if on_event is not None:
                            on_event(
                                self,
                                wire.StartEvent(
                                    request_id=7, lane=2, matched_prompt_tokens=0
                                ),
                            )
                            on_event(
                                self,
                                wire.TokensEvent(
                                    request_id=7,
                                    sequence_offset=0,
                                    tokens=(11, 12, 13, 14, 15, 16),
                                ),
                            )
                        return wire.DoneEvent(
                            request_id=7,
                            reason=wire.FinishReason.LENGTH,
                            prompt_tokens=len(req.frame.prompt_tokens),
                            completion_tokens=2_048,
                            prefill_micros=250_000,
                            decode_micros=2_000_000,
                            wall_micros=2_250_000,
                            option_logits=(),
                            deduplicated_tokens=0,
                            drafted_tokens=200,
                            accepted_draft_tokens=150,
                            draft_cycles=50,
                            bounded=False,
                        )

                    def cancel(self):
                        return True

                return Call()

            def close(self):
                pass

        scratch = p0.create_owned_scratch_root()
        try:
            sess = p0.NativeSession(
                ["/fake/splash", "serve-native", "/fake/model", "1048576", "auto"],
                owned_scratch_root=scratch,
                runtime_factory=WireInspectRT,
                skip_process_preflight=True,
                expected_build_id=STOCK_BUILD_ID,
                embedded_build_id=STOCK_BUILD_ID,
            )
            with sess:
                sample = sess.run_generation(
                    (101, 102, 103, 104),
                    2_048,
                    mode="spill",
                    cache_salt="salt-eos-check",
                    expected_kv_format="int8",
                    expected_build_id=STOCK_BUILD_ID,
                    expected_slot_bytes=360_448,
                )
            self.assertTrue(sample.ok)
            self.assertEqual(len(captured_flags), 1)
            self.assertTrue(
                bool(captured_flags[0] & int(wire.RequestFlag.IGNORE_END_OF_SEQUENCE))
            )
            expected_salt_128 = int.from_bytes(
                hashlib.sha256(b"salt-eos-check").digest()[:16], "little"
            )
            self.assertEqual(captured_salts[0], expected_salt_128)
            # (2048 - 6) / 2.0s == 1021.0 tok/s exact!
            self.assertEqual(sample.first_emit_tokens, 6)
            self.assertAlmostEqual(sample.tokens_per_second, 1_021.0, places=9)
            self.assertAlmostEqual(sample.emit_gap_p99_ms or 0.0, 11.75, places=6)
            self.assertAlmostEqual(sample.mean_draft_cycle_ms or 0.0, 40.0, places=6)
            self.assertIsNone(sample.verify_p99_ms)
            self.assertEqual(sample.embedded_build_id_observed, STOCK_BUILD_ID)
            self.assertEqual(sample.runtime_build_id_observed, STOCK_BUILD_ID)
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

    def test_one_sided_q95_threshold_boundaries(self) -> None:
        manifest = _build_manifest(real_corpus=True)
        mini = _valid_mini_receipt(manifest, shortfall_bytes=0)

        def _cell_with_bounds(cell: str, lo: float, hi: float) -> dict[str, Any]:
            return {
                "cell": cell,
                "verdict": "COMPLETE",
                "n_attempted": 24,
                "n_complete": 24,
                "actual_bootstrap_draws": 10_000,
                "has_complete_environment_windows": True,
                "stage_a": {"classification": "baseline_feasible"},
                "stage_b": {
                    "tokens_per_second_ratio": {
                        "geom_mean_ratio": 0.5 * (lo + hi),
                        "lower_ci": lo - 0.005,
                        "upper_ci": hi + 0.005,
                        "lower_95_one_sided": lo,
                        "upper_95_one_sided": hi,
                        "draws": 10_000.0,
                    }
                },
            }

        # 1. upper_95 = 0.949 < 0.95 on one cell -> TRIGGER_TRACK_1B!
        trig = {c: _cell_with_bounds(c, 0.96, 0.99) for c in manifest["required_cells"]}
        trig["Mac17,6:256k"] = _cell_with_bounds("Mac17,6:256k", 0.92, 0.949)
        res_trig = p0.evaluate_materiality_gate(
            trig,
            mini_4x256k_receipt=mini,
            manifest=manifest,
            actual_bootstrap_draws=10_000,
        )
        self.assertEqual(res_trig["verdict"], "TRIGGER_TRACK_1B")
        self.assertTrue(res_trig["trigger_track_1b"])

        # 2. lower_95 = 0.951 >= 0.95 on all 4 cells -> SKIP_TRACK_1B_GO_PHASE_2!
        skip = {
            c: _cell_with_bounds(c, 0.951, 0.985) for c in manifest["required_cells"]
        }
        res_skip = p0.evaluate_materiality_gate(
            skip,
            mini_4x256k_receipt=mini,
            manifest=manifest,
            actual_bootstrap_draws=10_000,
        )
        self.assertEqual(res_skip["verdict"], "SKIP_TRACK_1B_GO_PHASE_2")
        self.assertFalse(res_skip["trigger_track_1b"])

        # 3. [0.93, 0.97] spanning 0.95 -> INCONCLUSIVE!
        inc = {c: _cell_with_bounds(c, 0.96, 0.99) for c in manifest["required_cells"]}
        inc["Mac17,16:256k"] = _cell_with_bounds("Mac17,16:256k", 0.93, 0.97)
        res_inc = p0.evaluate_materiality_gate(
            inc,
            mini_4x256k_receipt=mini,
            manifest=manifest,
            actual_bootstrap_draws=10_000,
        )
        self.assertEqual(res_inc["verdict"], "INCONCLUSIVE")
        self.assertFalse(res_inc["trigger_track_1b"])

    def test_exact_1gib_mini_shortfall_boundary(self) -> None:
        manifest = _build_manifest(real_corpus=True)
        with tempfile.TemporaryDirectory() as tmp:
            exact_1gib = Path(tmp) / "exact_1gib.json"
            exact_1gib.write_text(
                json.dumps(
                    _build_eval_payload(
                        manifest,
                        base_tps=300.0,
                        cand_tps=296.0,
                        mini_shortfall_bytes=(1 << 30),
                        mini_startup_refusal=True,
                    )
                ),
                encoding="utf-8",
            )
            res_exact = p0.evaluate_json_file(exact_1gib, bootstrap_draws=10_000)
            self.assertEqual(
                res_exact["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )
            self.assertFalse(res_exact["materiality_gate"]["trigger_track_1b"])

            over_1gib = Path(tmp) / "over_1gib.json"
            over_1gib.write_text(
                json.dumps(
                    _build_eval_payload(
                        manifest,
                        base_tps=300.0,
                        cand_tps=296.0,
                        mini_shortfall_bytes=(1 << 30) + 1,
                        mini_startup_refusal=True,
                    )
                ),
                encoding="utf-8",
            )
            res_over = p0.evaluate_json_file(over_1gib, bootstrap_draws=10_000)
            self.assertEqual(
                res_over["materiality_gate"]["verdict"], "TRIGGER_TRACK_1B"
            )
            self.assertTrue(res_over["materiality_gate"]["trigger_track_1b"])

    def test_private_home_isolation_and_300kib_stderr_subprocess(self) -> None:
        scratch = p0.create_owned_scratch_root()
        with tempfile.TemporaryDirectory() as parent_tmp:
            fake_parent_home = Path(parent_tmp) / "real-user-home"
            stale_dir = (
                fake_parent_home / "Library" / "Caches" / "Splash" / "prefix-cache"
            )
            stale_dir.mkdir(parents=True)
            stale_file = stale_dir / "old_cache.slot"
            stale_file.write_bytes(b"precious-user-cache")
            old_ts = time.time() - 30 * 86400
            os.utime(stale_file, (old_ts, old_ts))

            old_home_env = os.environ.get("HOME")
            os.environ["HOME"] = str(fake_parent_home)
            try:
                child_script = (
                    "import os, pathlib, sys; "
                    "h = pathlib.Path(os.environ['HOME']); "
                    "p = h / 'Library/Caches/Splash/prefix-cache'; "
                    "p.mkdir(parents=True, exist_ok=True); "
                    "(p / 'child.slot').write_bytes(b'isolated'); "
                    "sys.stderr.write('E' * 300000); sys.stderr.flush()"
                )
                sess = p0.NativeSession(
                    [sys.executable, "-c", child_script],
                    owned_scratch_root=scratch,
                    skip_process_preflight=True,
                )
                self.assertEqual(sess.child_home.stat().st_mode & 0o777, 0o700)
                self.assertEqual(sess._child_env()["HOME"], str(sess.child_home))
                proc = sess._spawn_process(sess._child_env())
                try:
                    self.assertEqual(proc.wait(timeout=10.0), 0)
                    self.assertGreaterEqual(
                        sess.stderr_log_path.stat().st_size, 300_000
                    )
                finally:
                    sess.close()
                self.assertTrue(stale_file.is_file())
                self.assertEqual(stale_file.read_bytes(), b"precious-user-cache")
                self.assertTrue(
                    (
                        sess.child_home
                        / "Library/Caches/Splash/prefix-cache/child.slot"
                    ).is_file()
                )
            finally:
                if old_home_env is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home_env
                p0.safe_cleanup_owned_path(scratch, scratch)

    def test_real_corpus_vs_synthetic_and_actual_bootstrap_draws_1_500_10000(
        self,
    ) -> None:
        synth_manifest = _build_manifest(real_corpus=False)
        self.assertFalse(synth_manifest["confirmatory_eligible"])
        real_manifest = _build_manifest(real_corpus=True)
        self.assertTrue(real_manifest["confirmatory_eligible"])

        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "synth.json"
            sp.write_text(
                json.dumps(_build_eval_payload(synth_manifest)), encoding="utf-8"
            )
            self.assertEqual(
                p0.evaluate_json_file(sp, bootstrap_draws=10_000)["materiality_gate"][
                    "verdict"
                ],
                "DIAGNOSTIC_ONLY",
            )

            rp = Path(tmp) / "real.json"
            rp.write_text(
                json.dumps(_build_eval_payload(real_manifest)), encoding="utf-8"
            )
            self.assertEqual(
                p0.evaluate_json_file(rp, bootstrap_draws=1)["materiality_gate"][
                    "verdict"
                ],
                "DIAGNOSTIC_ONLY",
            )
            self.assertEqual(
                p0.evaluate_json_file(rp, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "DIAGNOSTIC_ONLY",
            )
            self.assertEqual(
                p0.evaluate_json_file(rp, bootstrap_draws=10_000)["materiality_gate"][
                    "verdict"
                ],
                "SKIP_TRACK_1B_GO_PHASE_2",
            )

    def test_zero_omitted_counter_defaults_unified_spill_and_cross_cell_precedence(
        self,
    ) -> None:
        manifest = _build_manifest(
            real_corpus=False,
            context_budgets={"128k": (128, 32), "256k": (256, 32)},
        )

        def _eval_case(mutator) -> dict[str, Any]:
            payload = _build_eval_payload(manifest)
            mutator(payload)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "c.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                return p0.evaluate_json_file(p, bootstrap_draws=500)

        for field in (
            "spill_read_failures_delta",
            "spill_requests_delta",
            "disk_read_bytes_delta",
            "embedded_build_id_observed",
            "runtime_build_id_observed",
        ):

            def _drop_final(d, f=field):
                del d["cells"]["Mac17,16:128k"]["tetrads"][0]["cand_runs"][0][f]

            self.assertEqual(
                _eval_case(_drop_final)["materiality_gate"]["verdict"],
                "HOLD_INCOMPLETE",
                f"omitted final field {field} must fail",
            )

            def _drop_attempt(d, f=field):
                del d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][-1][
                    "cand_runs"
                ][0][f]

            self.assertEqual(
                _eval_case(_drop_attempt)["materiality_gate"]["verdict"],
                "HOLD_INCOMPLETE",
                f"omitted attempt field {field} must fail",
            )

        # Unified spill predicate: spill_requests_delta == 0 & converted_requests_delta == 0 -> CANDIDATE_FAILED!
        def _zero_spill_reqs(d):
            for loc in (
                d["cells"]["Mac17,16:128k"]["tetrads"][0]["cand_runs"][0],
                d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0]["cand_runs"][
                    0
                ],
            ):
                loc["spill_requests_delta"] = 0
                loc["converted_requests_delta"] = 0

        self.assertEqual(
            _eval_case(_zero_spill_reqs)["materiality_gate"]["verdict"],
            "CANDIDATE_FAILED",
        )

        # Cross-cell fault precedence is order-independent (CANDIDATE_FAILED > THERMALLY_INCONCLUSIVE).
        conf_manifest = _build_manifest(real_corpus=True)
        ok_rep = {
            "cell": "ok",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "actual_bootstrap_draws": 10_000,
            "has_complete_environment_windows": True,
            "stage_a": {"classification": "baseline_feasible"},
            "stage_b": {
                "tokens_per_second_ratio": {
                    "geom_mean_ratio": 0.99,
                    "lower_ci": 0.98,
                    "upper_ci": 1.00,
                    "lower_95_one_sided": 0.982,
                    "upper_95_one_sided": 0.998,
                    "draws": 10_000.0,
                }
            },
        }
        thermal_rep = {
            "cell": "Mac17,16:128k",
            "verdict": "THERMALLY_INCONCLUSIVE",
            "n_attempted": 24,
            "n_complete": 0,
            "actual_bootstrap_draws": 10_000,
            "stage_a": {"reason": "thermal"},
            "stage_b": None,
        }
        crash_rep = {
            "cell": "Mac17,16:256k",
            "verdict": "CANDIDATE_FAILED",
            "n_attempted": 24,
            "n_complete": 0,
            "actual_bootstrap_draws": 10_000,
            "stage_a": {"cand_failures": ["w00#a0:crash"]},
            "stage_b": None,
        }
        for ordered in (
            {
                "Mac17,16:128k": thermal_rep,
                "Mac17,16:256k": crash_rep,
                "Mac17,6:128k": ok_rep,
                "Mac17,6:256k": ok_rep,
            },
            {
                "Mac17,16:256k": crash_rep,
                "Mac17,16:128k": thermal_rep,
                "Mac17,6:256k": ok_rep,
                "Mac17,6:128k": ok_rep,
            },
        ):
            self.assertEqual(
                p0.evaluate_materiality_gate(
                    ordered, manifest=conf_manifest, actual_bootstrap_draws=10_000
                )["verdict"],
                "CANDIDATE_FAILED",
            )

    def test_core_normalized_measured_window_quietness_gate_and_4x256k_split(
        self,
    ) -> None:
        # 1. Idle 18-core host with a 0.5s (2 of 60 samples) 85% single-core daemon blip -> quiet=True!
        idle_with_blip = [
            p0.EnvironmentSample(
                True,
                "nominal",
                4.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=4.0 / 18.0,
            )
            for _ in range(58)
        ] + [
            p0.EnvironmentSample(
                True,
                "nominal",
                85.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=85.0 / 18.0,
            )
            for _ in range(2)
        ]
        s_blip = p0.summarize_environment_window(idle_with_blip)
        self.assertTrue(s_blip["quiet"])
        self.assertEqual(s_blip["logical_cpus"], 18)
        self.assertEqual(len(s_blip["raw_samples"]), 60)
        self.assertLessEqual(s_blip["mean_machine_cpu_pct"], 5.0)
        self.assertLessEqual(s_blip["p95_machine_cpu_pct"], 10.0)
        self.assertAlmostEqual(s_blip["max_machine_cpu_pct"], 85.0 / 18.0, places=6)

        # 2. Sustained 99.6% single-core runaway process + 4% background on 18-core host (103.6 / 18 = 5.76% > 5.0%) -> quiet=False!
        runaway = [
            p0.EnvironmentSample(
                True,
                "nominal",
                103.6,
                True,
                logical_cpus=18,
                machine_cpu_percent=103.6 / 18.0,
            )
            for _ in range(60)
        ]
        s_runaway = p0.summarize_environment_window(runaway)
        self.assertFalse(s_runaway["quiet"])
        self.assertGreater(s_runaway["mean_machine_cpu_pct"], 5.0)

        # 3. Linearly interpolated p95 > 10.0% fails even when mean <= 5.0%!
        p95_breach = [
            p0.EnvironmentSample(
                True, "nominal", 0.0, True, logical_cpus=18, machine_cpu_percent=0.0
            )
            for _ in range(18)
        ] + [
            p0.EnvironmentSample(
                True,
                "nominal",
                216.0,
                False,
                logical_cpus=18,
                machine_cpu_percent=12.0,
            )
            for _ in range(2)
        ]
        s_p95 = p0.summarize_environment_window(p95_breach)
        self.assertLessEqual(s_p95["mean_machine_cpu_pct"], 5.0)
        self.assertGreater(s_p95["p95_machine_cpu_pct"], 10.0)
        self.assertFalse(s_p95["quiet"])

        # 4. Thermal fault always fails quiet=False even at 0% CPU.
        s_therm = p0.summarize_environment_window(
            [
                p0.EnvironmentSample(
                    False,
                    "thermal state serious",
                    0.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=0.0,
                )
            ]
        )
        self.assertFalse(s_therm["quiet"])

        # 5. Live run_cell_live & run_mini_4x256k_live MUST NOT probe foreign CPU during child spawn/wait_ready!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )

            startup_active = {"flag": False}
            startup_probe_hits = {"count": 0}
            probe_calls = {"count": 0}

            def _strict_window_probe() -> p0.EnvironmentSample:
                probe_calls["count"] += 1
                if startup_active["flag"]:
                    startup_probe_hits["count"] += 1
                    return p0.EnvironmentSample(
                        True,
                        "nominal",
                        900.0,
                        False,
                        logical_cpus=18,
                        machine_cpu_percent=50.0,
                    )
                return p0.EnvironmentSample(
                    True,
                    "nominal",
                    4.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=4.0 / 18.0,
                )

            class StartupWindowRT:
                def __init__(self, command, env):
                    self._is_spill = "--kv-spill" in command
                    self.restart_count = 0
                    self._calls = 0

                def start(self):
                    startup_active["flag"] = True

                def wait_ready(self, timeout=5.0):
                    # Simulate Gatekeeper/launchd startup burst window before Ready.
                    time.sleep(0.06)
                    startup_active["flag"] = False
                    return True

                def status(self, timeout=5.0, *, fail_unanswered=False):
                    self._calls += 1
                    after = self._calls >= 3
                    return _status_event(
                        _golden_status_fixture(
                            build_id=STOCK_BUILD_ID,
                            read=40 if (self._is_spill and after) else 0,
                            read_bytes=163_840 if (self._is_spill and after) else 0,
                            disk_read_bytes=200_000
                            if (self._is_spill and after)
                            else 0,
                            hits=100 if (self._is_spill and after) else 0,
                            spilled_pages=64 if (self._is_spill and after) else 0,
                            index_pages=64 if (self._is_spill and after) else 0,
                            wt_pages=64 if (self._is_spill and after) else 0,
                            spill_requests=1 if (self._is_spill and after) else 0,
                            active_lanes=4 if after else 1,
                            b4_batches=2 if after else 0,
                        ),
                        correlation_id=self._calls,
                    )

                def submit(self, req, *, on_event=None):
                    class Call:
                        def result(self, timeout=None):
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.StartEvent(
                                        request_id=1, lane=0, matched_prompt_tokens=0
                                    ),
                                )
                                on_event(
                                    self,
                                    wire.TokensEvent(
                                        request_id=1,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    ),
                                )
                            time.sleep(0.02)
                            return wire.DoneEvent(
                                request_id=1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=50_000,
                                decode_micros=100_000,
                                wall_micros=150_000,
                                option_logits=(),
                                deduplicated_tokens=0,
                                drafted_tokens=16,
                                accepted_draft_tokens=12,
                                draft_cycles=4,
                                bounded=False,
                            )

                        def cancel(self):
                            return True

                    return Call()

                def close(self):
                    pass

            w0 = m["workloads"]["Mac17,16:128k"][:1]
            tetrads, _ = p0.run_cell_live(
                cell_name="Mac17,16:128k",
                workloads=w0,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="stock_resident",
                cand_arm="stock_spill",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=360_448,
                runtime_factory=StartupWindowRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=_strict_window_probe,
                poll_interval_s=0.01,
                verify_artifacts=True,
            )
            self.assertEqual(startup_probe_hits["count"], 0)
            self.assertGreater(probe_calls["count"], 0)
            att0 = tetrads[0].attempts[0]
            self.assertTrue(att0.quiet)
            assert att0.slot_windows is not None
            self.assertEqual(len(att0.slot_windows), 4)
            for slot_idx, sw in enumerate(att0.slot_windows):
                self.assertEqual(sw["slot"], slot_idx)
                self.assertEqual(sw["logical_cpus"], 18)
                self.assertLessEqual(sw["mean_machine_cpu_pct"], 5.0)
                self.assertLessEqual(sw["p95_machine_cpu_pct"], 10.0)
                self.assertLess(sw["max_machine_cpu_pct"], 24.0)
                self.assertGreaterEqual(sw["sample_count"], 2)
                self.assertGreaterEqual(sw["decode_sample_count"], 1)

            # Tampering one slot window to exceed 5.0% mean while claiming quiet=True fails closed!
            bad_slot_wins = [dict(sw) for sw in att0.slot_windows]
            bad_slot_wins[0] = {
                **bad_slot_wins[0],
                "logical_cpus": 18,
                "sample_count": 2,
                "raw_samples": [103.6, 103.6],
                "mean_machine_cpu_pct": 103.6 / 18.0,
                "p95_machine_cpu_pct": 103.6 / 18.0,
                "max_machine_cpu_pct": 103.6 / 18.0,
                "decode_sample_count": 2,
                "decode_raw_samples": [103.6, 103.6],
                "decode_mean_machine_cpu_pct": 103.6 / 18.0,
                "decode_p95_machine_cpu_pct": 103.6 / 18.0,
                "decode_max_machine_cpu_pct": 103.6 / 18.0,
                "quiet": True,
            }
            bad_att = dataclasses.replace(att0, slot_windows=tuple(bad_slot_wins))
            bad_tet = dataclasses.replace(tetrads[0], attempts=(bad_att,))
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:128k",
                    [bad_tet],
                    min_tetrads=1,
                    base_arm_spec=m["arms"]["stock_resident"],
                    cand_arm_spec=m["arms"]["stock_spill"],
                    workload_specs={w0[0]["workload_id"]: w0[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "HOLD_INCOMPLETE",
            )

            # 6. Live run_mini_4x256k_live with default 241,664 + 20,480 = 262,144 split:
            #    NEVER probes during child spawn/wait_ready, records environment_window and b4 delta, and passes validator!
            lane_counter = {"idx": 0}
            lane_lock = p0.threading.Lock()

            class Mini4xRT(StartupWindowRT):
                def submit(self, req, *, on_event=None):
                    with lane_lock:
                        my_lane = lane_counter["idx"]
                        lane_counter["idx"] += 1

                    class Call:
                        def result(self, timeout=None):
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.StartEvent(
                                        request_id=my_lane + 1,
                                        lane=my_lane,
                                        matched_prompt_tokens=0,
                                    ),
                                )
                                on_event(
                                    self,
                                    wire.TokensEvent(
                                        request_id=my_lane + 1,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    ),
                                )
                            time.sleep(0.05)
                            return wire.DoneEvent(
                                request_id=my_lane + 1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=50_000,
                                decode_micros=100_000,
                                wall_micros=150_000,
                                option_logits=(),
                                deduplicated_tokens=0,
                                drafted_tokens=16,
                                accepted_draft_tokens=12,
                                draft_cycles=4,
                                bounded=False,
                            )

                        def cancel(self):
                            return True

                    return Call()

            startup_probe_hits["count"] = 0
            probe_calls["count"] = 0
            live_mini_rec = p0.run_mini_4x256k_live(
                stock_bin,
                model_dir,
                p0.STOCK_BASE_COMMIT,
                manifest=m,
                runtime_factory=Mini4xRT,
                hardware_model_provider=lambda: "Mac17,16",
                hardware_memsize_provider=lambda: p0.MINI_MEMORY_BYTES,
                probe_env=_strict_window_probe,
                poll_interval_s=0.01,
            )
            self.assertEqual(startup_probe_hits["count"], 0)
            self.assertGreater(probe_calls["count"], 0)
            self.assertTrue(live_mini_rec["environment_quiet"])
            self.assertEqual(live_mini_rec["environment_window"]["logical_cpus"], 18)
            self.assertEqual(live_mini_rec["engine_b4_decode_batches_before"], 0)
            self.assertEqual(live_mini_rec["engine_b4_decode_batches_after"], 2)
            self.assertEqual(live_mini_rec["engine_b4_decode_batches_delta"], 2)
            self.assertEqual(
                live_mini_rec["lanes"][0]["prompt_tokens"],
                p0.MINI_4X256K_DEFAULT_PROMPT_TOKENS,
            )
            self.assertEqual(
                live_mini_rec["lanes"][0]["max_output_tokens"],
                p0.MINI_4X256K_DEFAULT_OUTPUT_TOKENS,
            )
            self.assertTrue(
                p0.validate_mini_4x256k_receipt(
                    live_mini_rec, manifest=m, require_environment_window=True
                )["valid"]
            )

            # Invalid split (< 2048 decode or sum != 262144) or tampered runaway environment_window rejected!
            rec_short_dec = json.loads(json.dumps(live_mini_rec))
            for lane in rec_short_dec["lanes"]:
                lane["prompt_tokens"] = 261_000
                lane["max_output_tokens"] = 1_144
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(rec_short_dec, manifest=m)["valid"]
            )
            rec_bad_env = json.loads(json.dumps(live_mini_rec))
            rec_bad_env["environment_window"] = {
                "logical_cpus": 18,
                "sample_count": 2,
                "thermal_ok": True,
                "mean_machine_cpu_pct": 103.6 / 18.0,
                "p95_machine_cpu_pct": 103.6 / 18.0,
                "max_machine_cpu_pct": 103.6 / 18.0,
                "raw_samples": [103.6, 103.6],
                "decode_raw_samples": [],
                "decode_sample_count": 0,
                "probe_error_count": 0,
                "probe_errors": [],
                "quiet": True,
            }
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(rec_bad_env, manifest=m)["valid"]
            )

    def test_per_slot_decode_subwindow_max_veto_and_manifest_policy_pinning(
        self,
    ) -> None:
        # 1. Single-sample hard veto max_machine_cpu_pct >= 24.0% fails quiet=False even when mean <= 5% and p95 <= 10%!
        hard_veto_samples = [
            p0.EnvironmentSample(
                True,
                "nominal",
                4.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=4.0 / 18.0,
            )
            for _ in range(99)
        ] + [
            p0.EnvironmentSample(
                True,
                "nominal",
                432.0,
                False,
                logical_cpus=18,
                machine_cpu_percent=24.0,
            )
        ]
        s_veto = p0.summarize_environment_window(hard_veto_samples, logical_cpus=18)
        self.assertLessEqual(s_veto["mean_machine_cpu_pct"], 5.0)
        self.assertLessEqual(s_veto["p95_machine_cpu_pct"], 10.0)
        self.assertAlmostEqual(s_veto["max_machine_cpu_pct"], 24.0, places=6)
        self.assertFalse(s_veto["quiet"])

        # 2. Decode-phase-only CPU burst fails quiet=False even when full-request mean <= 5% and p95 <= 10%!
        prefill_quiet = [
            p0.EnvironmentSample(
                True,
                "nominal",
                4.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=4.0 / 18.0,
            )
            for _ in range(40)
        ]
        decode_burst = [
            p0.EnvironmentSample(
                True,
                "nominal",
                103.6,
                True,
                logical_cpus=18,
                machine_cpu_percent=103.6 / 18.0,
            )
            for _ in range(10)
        ]
        s_dec_burst = p0.summarize_environment_window(
            prefill_quiet + decode_burst,
            decode_start_index=40,
            logical_cpus=18,
            require_decode_samples=True,
        )
        self.assertLessEqual(s_dec_burst["mean_machine_cpu_pct"], 5.0)
        self.assertLessEqual(s_dec_burst["p95_machine_cpu_pct"], 10.0)
        self.assertLess(s_dec_burst["max_machine_cpu_pct"], 24.0)
        self.assertGreater(s_dec_burst["decode_mean_machine_cpu_pct"], 5.0)
        self.assertFalse(s_dec_burst["quiet"])

        # 3. 1 noisy arm + 3 quiet arms inside one tetrad MUST NOT be pooled away -> quiet=False & repeats whole tetrad!
        attempt_slot_seen: list[tuple[int, int]] = []
        current_slot = {"idx": 0, "attempt": 0}

        def _exec_one_noisy_arm(arm_letter: str, slot_idx: int) -> p0.RunSample:
            current_slot["idx"] = slot_idx
            attempt_slot_seen.append((current_slot["attempt"], slot_idx))
            if slot_idx == 3:
                current_slot["attempt"] += 1
            return _resident_run(300.0) if arm_letter == "A" else _spill_run(295.0)

        def _probe_slot0_noisy_on_attempt0() -> p0.EnvironmentSample:
            if current_slot["attempt"] == 0 and current_slot["idx"] == 0:
                return p0.EnvironmentSample(
                    True,
                    "nominal",
                    103.6,
                    False,
                    logical_cpus=18,
                    machine_cpu_percent=103.6 / 18.0,
                )
            return p0.EnvironmentSample(
                True,
                "nominal",
                4.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=4.0 / 18.0,
            )

        tet_noisy_arm = p0.run_tetrad_with_guard(
            "w_noisy_arm",
            "ABBA",
            _exec_one_noisy_arm,
            _probe_slot0_noisy_on_attempt0,
            poll_interval_s=0.01,
        )
        self.assertEqual(len(tet_noisy_arm.attempts), 2)
        self.assertFalse(tet_noisy_arm.attempts[0].quiet)
        assert tet_noisy_arm.attempts[0].slot_windows is not None
        self.assertFalse(tet_noisy_arm.attempts[0].slot_windows[0]["quiet"])
        self.assertTrue(tet_noisy_arm.attempts[0].slot_windows[1]["quiet"])
        self.assertTrue(tet_noisy_arm.attempts[0].slot_windows[2]["quiet"])
        self.assertTrue(tet_noisy_arm.attempts[0].slot_windows[3]["quiet"])
        self.assertTrue(tet_noisy_arm.attempts[1].quiet)

        # 4. Legacy/unversioned manifest missing quietness_policy_version or mini_4x256k_protocol forces DIAGNOSTIC_ONLY!
        manifest = _build_manifest(real_corpus=True)
        self.assertEqual(
            manifest["quietness_policy_version"], p0.QUIETNESS_POLICY_VERSION
        )
        self.assertEqual(manifest["mini_4x256k_protocol"], p0.MINI_4X256K_PROTOCOL)
        with tempfile.TemporaryDirectory() as tmp:
            for missing_key in ("quietness_policy_version", "mini_4x256k_protocol"):
                legacy_m = json.loads(json.dumps(manifest))
                del legacy_m[missing_key]
                legacy_m["manifest_sha256"] = p0.canonical_manifest_sha256(legacy_m)
                p = Path(tmp) / f"legacy_{missing_key}.json"
                p.write_text(
                    json.dumps(_build_eval_payload(legacy_m)), encoding="utf-8"
                )
                res = p0.evaluate_json_file(p, bootstrap_draws=10_000)
                self.assertEqual(res["materiality_gate"]["verdict"], "DIAGNOSTIC_ONLY")

    def test_mandatory_windows_bidirectional_quiet_and_sample_count_validation(
        self,
    ) -> None:
        manifest = _build_manifest(real_corpus=True)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Omitting slot_windows on a timing attempt forces DIAGNOSTIC_ONLY in confirmatory evaluation!
            omit_slot_payload = _build_eval_payload(manifest)
            omit_slot_payload["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0][
                "slot_windows"
            ] = None
            p_omit_slot = Path(tmp) / "omit_slot_windows.json"
            p_omit_slot.write_text(json.dumps(omit_slot_payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_omit_slot, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "DIAGNOSTIC_ONLY",
            )

            # 2. Omitting environment_window on mini_4x256k_receipt forces DIAGNOSTIC_ONLY & fails require_environment_window!
            omit_mini_rec = _valid_mini_receipt(
                manifest, include_environment_window=False
            )
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(
                    omit_mini_rec, manifest=manifest, require_environment_window=True
                )["valid"]
            )
            omit_mini_payload = _build_eval_payload(manifest)
            omit_mini_payload["mini_4x256k_receipt"] = omit_mini_rec
            p_omit_mini = Path(tmp) / "omit_mini_env.json"
            p_omit_mini.write_text(json.dumps(omit_mini_payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_omit_mini, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "DIAGNOSTIC_ONLY",
            )

            # 3. sample_count != len(raw_samples) rejected (HOLD_INCOMPLETE)!
            bad_cnt_payload = _build_eval_payload(manifest)
            bad_cnt_payload["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0][
                "slot_windows"
            ][0]["sample_count"] = 99
            p_bad_cnt = Path(tmp) / "bad_sample_count.json"
            p_bad_cnt.write_text(json.dumps(bad_cnt_payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_bad_cnt, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

            # 4. Bidirectional quiet recomputation rejects BOTH:
            #    (a) selective-retry relabeling (expected=True, recorded=False)
            #    (b) noisy masking (expected=False, recorded=True)
            relabel_payload = _build_eval_payload(manifest)
            tet0 = relabel_payload["cells"]["Mac17,16:128k"]["tetrads"][0]
            clean_att = json.loads(json.dumps(tet0["attempts"][0]))
            fake_noisy_att = json.loads(json.dumps(tet0["attempts"][0]))
            fake_noisy_att["quiet"] = False
            fake_noisy_att["slot_windows"][0]["quiet"] = False
            clean_att["attempt_index"] = 1
            tet0["repeats"] = 1
            tet0["attempts"] = [fake_noisy_att, clean_att]
            p_relabel = Path(tmp) / "selective_retry_relabel.json"
            p_relabel.write_text(json.dumps(relabel_payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_relabel, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

            mask_payload = _build_eval_payload(manifest)
            sw0 = mask_payload["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0][
                "slot_windows"
            ][0]
            sw0["raw_samples"] = [103.6, 103.6]
            sw0["mean_machine_cpu_pct"] = 103.6 / 18.0
            sw0["p95_machine_cpu_pct"] = 103.6 / 18.0
            sw0["max_machine_cpu_pct"] = 103.6 / 18.0
            sw0["quiet"] = True
            p_mask = Path(tmp) / "noisy_masking.json"
            p_mask.write_text(json.dumps(mask_payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_mask, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

    def test_json_safe_probe_failures_retry_and_stage_a_precedence(self) -> None:
        # 1. Failed ps / pmset probe produces None (ZERO Infinity/NaN) and strict RFC 8259 JSON roundtrip passes!
        def _fake_run_fail_ps(cmd, **_kwargs):
            if cmd[0] == "pmset":
                return subprocess.CompletedProcess(
                    cmd, 0, "No thermal warning level has been recorded\n", ""
                )
            return subprocess.CompletedProcess(cmd, 1, "", "ps error")

        orig_run = subprocess.run
        subprocess.run = _fake_run_fail_ps  # type: ignore[assignment]
        try:
            err_sample = p0.probe_macos_environment(logical_cpus=18)
        finally:
            subprocess.run = orig_run  # type: ignore[assignment]

        self.assertIsNone(err_sample.foreign_cpu_percent)
        self.assertIsNone(err_sample.machine_cpu_percent)
        self.assertIsNotNone(err_sample.probe_error)
        err_win = p0.summarize_environment_window(
            [err_sample], logical_cpus=18, require_decode_samples=True
        )
        self.assertEqual(err_win["sample_count"], 0)
        self.assertEqual(err_win["probe_error_count"], 1)
        self.assertIsNone(err_win["mean_machine_cpu_pct"])
        self.assertIsNone(err_win["p95_machine_cpu_pct"])
        self.assertIsNone(err_win["max_machine_cpu_pct"])
        self.assertFalse(err_win["quiet"])
        serialized = json.dumps(err_win, allow_nan=False)
        parsed = json.loads(serialized, parse_constant=p0._reject_json_constant)
        self.assertEqual(parsed, err_win)

        # Literal Infinity in JSON file is rejected by evaluate_json_file!
        with tempfile.TemporaryDirectory() as tmp:
            inf_path = Path(tmp) / "literal_inf.json"
            inf_path.write_text('{"manifest": {"x": Infinity}}', encoding="utf-8")
            res_inf = p0.evaluate_json_file(inf_path, bootstrap_draws=100)
            self.assertEqual(res_inf["materiality_gate"]["verdict"], "HOLD_INCOMPLETE")
            self.assertTrue(any("Infinity" in e for e in res_inf["manifest_errors"]))

        # 2. Attempt 0 probe failure followed by Attempt 1 clean passes evaluate_cell as COMPLETE!
        manifest = _build_manifest(
            real_corpus=False,
            context_budgets={"128k": (128, 32), "256k": (256, 32)},
        )
        w0 = manifest["workloads"]["Mac17,16:128k"][0]
        b0 = _resident_run(
            300.0,
            prompt_tokens=128,
            completion_tokens=32,
            tokens_sha=w0["tokens_sha256"],
        )
        c0 = _spill_run(
            295.0,
            prompt_tokens=128,
            completion_tokens=32,
            tokens_sha=w0["tokens_sha256"],
        )
        err_slots = []
        for idx, arm_letter in enumerate(w0["order"]):
            sw = dict(err_win)
            sw["slot"] = idx
            sw["arm_letter"] = arm_letter
            err_slots.append(sw)
        att_fail_probe = p0.TetradAttempt(
            attempt_index=0,
            quiet=False,
            probe_errors=tuple(e for sw in err_slots for e in sw["probe_errors"]),
            base_runs=(b0, b0),
            cand_runs=(c0, c0),
            slot_windows=tuple(err_slots),
        )
        att_clean = p0.TetradAttempt(
            attempt_index=1,
            quiet=True,
            probe_errors=(),
            base_runs=(b0, b0),
            cand_runs=(c0, c0),
            slot_windows=_quiet_slot_windows(w0["order"]),
        )
        tet_recovered = p0.TetradResult(
            workload_id=w0["workload_id"],
            order=w0["order"],
            base_runs=(b0, b0),
            cand_runs=(c0, c0),
            repeats=1,
            thermally_inconclusive=False,
            attempts=(att_fail_probe, att_clean),
        )
        self.assertEqual(
            p0.evaluate_cell(
                "Mac17,16:128k",
                [tet_recovered],
                min_tetrads=1,
                base_arm_spec=manifest["arms"]["stock_resident"],
                cand_arm_spec=manifest["arms"]["stock_spill"],
                workload_specs={w0["workload_id"]: w0},
                bootstrap_draws=100,
            )["verdict"],
            "COMPLETE",
        )

        # 3. 3 consecutive probe-failed attempts classify as THERMALLY_INCONCLUSIVE!
        three_failed_atts = tuple(
            dataclasses.replace(att_fail_probe, attempt_index=i) for i in range(3)
        )
        tet_three_fail = p0.TetradResult(
            workload_id=w0["workload_id"],
            order=w0["order"],
            base_runs=(b0, b0),
            cand_runs=(c0, c0),
            repeats=2,
            thermally_inconclusive=True,
            attempts=three_failed_atts,
        )
        self.assertEqual(
            p0.evaluate_cell(
                "Mac17,16:128k",
                [tet_three_fail],
                min_tetrads=1,
                base_arm_spec=manifest["arms"]["stock_resident"],
                cand_arm_spec=manifest["arms"]["stock_spill"],
                workload_specs={w0["workload_id"]: w0},
                bootstrap_draws=100,
            )["verdict"],
            "THERMALLY_INCONCLUSIVE",
        )

        # 4. Stage-A fault precedence preserved even when probes also fail!
        c_crash = p0.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="crash",
            workload_tokens_sha256=w0["tokens_sha256"],
            embedded_build_id_observed=STOCK_BUILD_ID,
            runtime_build_id_observed=STOCK_BUILD_ID,
        )
        att_probe_and_crash = dataclasses.replace(
            att_fail_probe, cand_runs=(c_crash, c0)
        )
        tet_crash = p0.TetradResult(
            workload_id=w0["workload_id"],
            order=w0["order"],
            base_runs=(b0, b0),
            cand_runs=(c_crash, c0),
            repeats=0,
            thermally_inconclusive=False,
            attempts=(att_probe_and_crash,),
        )
        self.assertEqual(
            p0.evaluate_cell(
                "Mac17,16:128k",
                [tet_crash],
                min_tetrads=1,
                base_arm_spec=manifest["arms"]["stock_resident"],
                cand_arm_spec=manifest["arms"]["stock_spill"],
                workload_specs={w0["workload_id"]: w0},
                bootstrap_draws=100,
            )["verdict"],
            "CANDIDATE_FAILED",
        )

    def test_ordinary_runtime_error_persists_partial_attempt_while_conflict_aborts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )
            w0 = m["workloads"]["Mac17,16:128k"][:1]
            # Find which arm runs in slot 1 so we know exact expected verdict.
            slot1_arm = w0[0]["order"][1]
            expected_verdict = (
                "BLOCKED_BASELINE_FAULT" if slot1_arm == "A" else "CANDIDATE_FAILED"
            )
            spawn_count = {"n": 0}

            class Slot1FailRT:
                def __init__(self, command, env):
                    self._slot = spawn_count["n"]
                    spawn_count["n"] += 1
                    self._is_spill = "--kv-spill" in command
                    self.restart_count = 0
                    self._calls = 0

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    if self._slot == 1:
                        return False  # Raises ordinary RuntimeError in NativeSession.start()!
                    return True

                def status(self, timeout=5.0, *, fail_unanswered=False):
                    self._calls += 1
                    after = self._calls >= 3
                    return _status_event(
                        _golden_status_fixture(
                            build_id=STOCK_BUILD_ID,
                            read=32 if (self._is_spill and after) else 0,
                            read_bytes=131_072 if (self._is_spill and after) else 0,
                            disk_read_bytes=163_840
                            if (self._is_spill and after)
                            else 0,
                            hits=64 if (self._is_spill and after) else 0,
                            spilled_pages=64 if (self._is_spill and after) else 0,
                            index_pages=64 if (self._is_spill and after) else 0,
                            wt_pages=64 if (self._is_spill and after) else 0,
                            spill_requests=1 if (self._is_spill and after) else 0,
                        ),
                        correlation_id=self._calls,
                    )

                def submit(self, req, *, on_event=None):
                    class Call:
                        def result(self, timeout=None):
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.StartEvent(
                                        request_id=1, lane=0, matched_prompt_tokens=0
                                    ),
                                )
                                on_event(
                                    self,
                                    wire.TokensEvent(
                                        request_id=1,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    ),
                                )
                            return wire.DoneEvent(
                                request_id=1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=50_000,
                                decode_micros=100_000,
                                wall_micros=150_000,
                                option_logits=(),
                                deduplicated_tokens=0,
                                drafted_tokens=16,
                                accepted_draft_tokens=12,
                                draft_cycles=4,
                                bounded=False,
                            )

                        def cancel(self):
                            return True

                    return Call()

                def close(self):
                    pass

            ledger_file = root / "partial_ledger.json"
            tetrads, _ = p0.run_cell_live(
                cell_name="Mac17,16:128k",
                workloads=w0,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="stock_resident",
                cand_arm="stock_spill",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=360_448,
                runtime_factory=Slot1FailRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(
                    True,
                    "nominal",
                    4.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=4.0 / 18.0,
                ),
                poll_interval_s=0.05,
                ledger_path=ledger_file,
                verify_artifacts=True,
            )
            self.assertEqual(len(tetrads[0].attempts), 1)
            ledger_data = json.loads(ledger_file.read_text("utf-8"))
            persisted = ledger_data["attempts_by_workload"][w0[0]["workload_id"]]
            self.assertEqual(len(persisted), 1)
            # Slot 0 succeeded AND slot 1 failure was persisted in the on-disk ledger!
            slot_runs = p0._slot_runs_in_order(
                w0[0]["order"], tetrads[0].base_runs, tetrads[0].cand_runs
            )
            self.assertTrue(slot_runs[0][2].ok)
            self.assertFalse(slot_runs[1][2].ok)
            self.assertTrue(
                (slot_runs[1][2].failure_kind or "").startswith(
                    "exception:RuntimeError:"
                )
            )
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:128k",
                    tetrads,
                    min_tetrads=1,
                    base_arm_spec=m["arms"]["stock_resident"],
                    cand_arm_spec=m["arms"]["stock_spill"],
                    workload_specs={w0[0]["workload_id"]: w0[0]},
                    bootstrap_draws=100,
                )["verdict"],
                expected_verdict,
            )

            # ConflictPreflightError MUST still abort immediately instead of being swallowed into a failed sample!
            def _raise_conflict(arm_letter: str, slot_idx: int) -> p0.RunSample:
                raise p0.ConflictPreflightError("live server running")

            with self.assertRaises(p0.ConflictPreflightError):
                p0.run_tetrad_with_guard(
                    "w_conflict",
                    "ABBA",
                    _raise_conflict,
                    lambda: p0.EnvironmentSample(
                        True,
                        "nominal",
                        4.0,
                        True,
                        logical_cpus=18,
                        machine_cpu_percent=4.0 / 18.0,
                    ),
                )

            # Ordinary RuntimeError raised inside runtime.submit() on slot 1 ALSO persists slot 0 + failed slot 1!
            submit_slot = {"n": 0}

            class SubmitFailRT(Slot1FailRT):
                def __init__(self, command, env):
                    self._slot = submit_slot["n"]
                    submit_slot["n"] += 1
                    self._is_spill = "--kv-spill" in command
                    self.restart_count = 0
                    self._calls = 0

                def wait_ready(self, timeout=5.0):
                    return True

                def submit(self, req, *, on_event=None):
                    if self._slot == 1:
                        raise RuntimeError("transient submit transport error")
                    return super().submit(req, on_event=on_event)

            submit_ledger = root / "submit_partial_ledger.json"
            tetrads_sub, _ = p0.run_cell_live(
                cell_name="Mac17,16:128k",
                workloads=w0,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="stock_resident",
                cand_arm="stock_spill",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=360_448,
                runtime_factory=SubmitFailRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(
                    True,
                    "nominal",
                    4.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=4.0 / 18.0,
                ),
                poll_interval_s=0.05,
                ledger_path=submit_ledger,
                verify_artifacts=True,
            )
            sub_runs = p0._slot_runs_in_order(
                w0[0]["order"], tetrads_sub[0].base_runs, tetrads_sub[0].cand_runs
            )
            self.assertTrue(sub_runs[0][2].ok)
            self.assertFalse(sub_runs[1][2].ok)
            self.assertEqual(sub_runs[1][2].failure_kind, "RuntimeError")
            self.assertEqual(
                len(
                    json.loads(submit_ledger.read_text("utf-8"))[
                        "attempts_by_workload"
                    ][w0[0]["workload_id"]]
                ),
                1,
            )

            # Live decode-phase-only burst via on_first_emit fails slot 0 quietness and repeats entire tetrad!
            decode_phase = {"active": False, "attempt": 0, "slot": 0}

            class DecodeBurstRT:
                def __init__(self, command, env):
                    self._is_spill = "--kv-spill" in command
                    self.restart_count = 0
                    self._calls = 0

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    return True

                def status(self, timeout=5.0, *, fail_unanswered=False):
                    self._calls += 1
                    after = self._calls >= 3
                    return _status_event(
                        _golden_status_fixture(
                            build_id=STOCK_BUILD_ID,
                            read=32 if (self._is_spill and after) else 0,
                            read_bytes=131_072 if (self._is_spill and after) else 0,
                            disk_read_bytes=163_840
                            if (self._is_spill and after)
                            else 0,
                            hits=64 if (self._is_spill and after) else 0,
                            spilled_pages=64 if (self._is_spill and after) else 0,
                            index_pages=64 if (self._is_spill and after) else 0,
                            wt_pages=64 if (self._is_spill and after) else 0,
                            spill_requests=1 if (self._is_spill and after) else 0,
                        ),
                        correlation_id=self._calls,
                    )

                def submit(self, req, *, on_event=None):
                    class Call:
                        def result(self, timeout=None):
                            decode_phase["active"] = False
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.StartEvent(
                                        request_id=1, lane=0, matched_prompt_tokens=0
                                    ),
                                )
                            time.sleep(0.08)
                            decode_phase["active"] = True
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.TokensEvent(
                                        request_id=1,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    ),
                                )
                            time.sleep(0.025)
                            return wire.DoneEvent(
                                request_id=1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=50_000,
                                decode_micros=100_000,
                                wall_micros=150_000,
                                option_logits=(),
                                deduplicated_tokens=0,
                                drafted_tokens=16,
                                accepted_draft_tokens=12,
                                draft_cycles=4,
                                bounded=False,
                            )

                        def cancel(self):
                            return True

                    return Call()

                def close(self):
                    decode_phase["active"] = False
                    decode_phase["slot"] += 1
                    if decode_phase["slot"] == 4:
                        decode_phase["slot"] = 0
                        decode_phase["attempt"] += 1

            def _decode_only_probe() -> p0.EnvironmentSample:
                raw_cpu = (
                    126.0
                    if (
                        decode_phase["attempt"] == 0
                        and decode_phase["slot"] == 0
                        and decode_phase["active"]
                    )
                    else 4.0
                )
                return p0.EnvironmentSample(
                    True,
                    "nominal",
                    raw_cpu,
                    raw_cpu < 90.0,
                    logical_cpus=18,
                    machine_cpu_percent=raw_cpu / 18.0,
                )

            t_dec, _ = p0.run_cell_live(
                cell_name="Mac17,16:128k",
                workloads=w0,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=m,
                manifest_sha256=m["manifest_sha256"],
                base_arm="stock_resident",
                cand_arm="stock_spill",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=360_448,
                runtime_factory=DecodeBurstRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=_decode_only_probe,
                poll_interval_s=0.005,
                verify_artifacts=True,
            )
            self.assertEqual(len(t_dec[0].attempts), 2)
            self.assertFalse(t_dec[0].attempts[0].quiet)
            assert t_dec[0].attempts[0].slot_windows is not None
            sw0 = t_dec[0].attempts[0].slot_windows[0]
            self.assertLessEqual(sw0["mean_machine_cpu_pct"], 5.0)
            self.assertGreater(sw0["decode_mean_machine_cpu_pct"], 5.0)
            self.assertFalse(sw0["quiet"])
            self.assertTrue(t_dec[0].attempts[1].quiet)

    def test_mini_4x256k_requires_both_peak4_and_b4_delta_and_uniform_lane_splits(
        self,
    ) -> None:
        manifest = _build_manifest(real_corpus=True)

        # 1. peak == 4 with b4_delta == 0 MUST BE REJECTED!
        rec_no_b4 = _valid_mini_receipt(
            manifest, active_lanes_peak=4, b4_batches=0, b4_batches_delta=0
        )
        res_no_b4 = p0.validate_mini_4x256k_receipt(
            rec_no_b4, manifest=manifest, require_environment_window=True
        )
        self.assertFalse(res_no_b4["valid"])
        self.assertIn("engine_b4_decode_batches_delta", res_no_b4["reason"])

        # 2. b4_delta > 0 with peak < 4 MUST BE REJECTED!
        rec_low_peak = _valid_mini_receipt(
            manifest, active_lanes_peak=3, b4_batches=2, b4_batches_delta=2
        )
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                rec_low_peak, manifest=manifest, require_environment_window=True
            )["valid"]
        )

        # 3. Both peak >= 4 AND b4_delta > 0 PASSES!
        rec_both = _valid_mini_receipt(
            manifest, active_lanes_peak=4, b4_batches=2, b4_batches_delta=2
        )
        self.assertTrue(
            p0.validate_mini_4x256k_receipt(
                rec_both, manifest=manifest, require_environment_window=True
            )["valid"]
        )

        # 4. Uniform off-protocol split (4 x 260096+2048 against a 241664+20480 manifest) MUST BE REJECTED!
        rec_off_proto = json.loads(json.dumps(rec_both))
        for lane in rec_off_proto["lanes"]:
            lane["prompt_tokens"] = 260_096
            lane["max_output_tokens"] = 2_048
        res_off_proto = p0.validate_mini_4x256k_receipt(
            rec_off_proto, manifest=manifest, require_environment_window=True
        )
        self.assertFalse(res_off_proto["valid"])
        self.assertIn(
            "diverges from manifest mini_4x256k_protocol", res_off_proto["reason"]
        )

        # 5. Mixed equal-total splits across the 4 lanes MUST BE REJECTED even without manifest protocol!
        rec_mixed = json.loads(json.dumps(rec_both))
        rec_mixed["lanes"][0]["prompt_tokens"] = 260_096
        rec_mixed["lanes"][0]["max_output_tokens"] = 2_048
        rec_mixed["lanes"][1]["prompt_tokens"] = 260_096
        rec_mixed["lanes"][1]["max_output_tokens"] = 2_048
        rec_mixed["lanes"][2]["prompt_tokens"] = 241_664
        rec_mixed["lanes"][2]["max_output_tokens"] = 20_480
        rec_mixed["lanes"][3]["prompt_tokens"] = 241_664
        rec_mixed["lanes"][3]["max_output_tokens"] = 20_480
        res_mixed = p0.validate_mini_4x256k_receipt(
            rec_mixed, manifest=None, require_environment_window=True
        )
        self.assertFalse(res_mixed["valid"])
        self.assertIn("disagrees with lane 0", res_mixed["reason"])

        # 6. Deleted/missing before or after b4 endpoints, regressing final b4 count, and peak-vs-final mismatch MUST BE REJECTED!
        for missing_key in (
            "engine_b4_decode_batches_before",
            "engine_b4_decode_batches_after",
        ):
            rec_missing = json.loads(json.dumps(rec_both))
            del rec_missing[missing_key]
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(
                    rec_missing, manifest=manifest, require_environment_window=True
                )["valid"]
            )
            rec_none = json.loads(json.dumps(rec_both))
            rec_none[missing_key] = None
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(
                    rec_none, manifest=manifest, require_environment_window=True
                )["valid"]
            )

        rec_regress = json.loads(json.dumps(rec_both))
        rec_regress["engine_b4_decode_batches_before"] = 5
        rec_regress["engine_b4_decode_batches_after"] = 4
        rec_regress["engine_b4_decode_batches"] = 4
        rec_regress["engine_b4_decode_batches_delta"] = 0
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                rec_regress, manifest=manifest, require_environment_window=True
            )["valid"]
        )

        rec_peak_misreport = json.loads(json.dumps(rec_both))
        rec_peak_misreport["engine_b4_decode_batches"] = 4
        rec_peak_misreport["engine_b4_decode_batches_before"] = 0
        rec_peak_misreport["engine_b4_decode_batches_after"] = 2
        rec_peak_misreport["engine_b4_decode_batches_delta"] = 2
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                rec_peak_misreport, manifest=manifest, require_environment_window=True
            )["valid"]
        )

        # 7. Launch-time protocol enforcement: run_mini_4x256k_live rejects off-protocol split unless allow_protocol_override=True!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, _, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )
            with self.assertRaises(ValueError):
                p0.run_mini_4x256k_live(
                    stock_bin,
                    model_dir,
                    p0.STOCK_BASE_COMMIT,
                    manifest=m,
                    prompt_tokens=260_096,
                    max_output_tokens=2_048,
                    hardware_model_provider=lambda: "Mac17,16",
                    hardware_memsize_provider=lambda: p0.MINI_MEMORY_BYTES,
                )

    def test_real_multiplexed_runtime_off_reader_first_emit_no_deadlock(self) -> None:
        # Real MultiplexedRuntime + FakeProcess integration test exercising default probe_macos_environment -> session.status()!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )
            w0 = m["workloads"]["Mac17,16:128k"][:1]

            for label, decode_delay_s in (
                ("normal_decode", 0.03),
                ("instant_decode", 0.0),
            ):
                status_calls = {"count": 0}
                status_lock = threading.Lock()

                def _make_runtime(command, env):
                    is_spill = "--kv-spill" in command
                    state = {"done": False}

                    def _handler(proc, message):
                        if isinstance(message, wire.StatusRequestFrame):
                            with status_lock:
                                status_calls["count"] += 1
                            after = state["done"]
                            payload = _golden_status_fixture(
                                build_id=STOCK_BUILD_ID,
                                read=32 if (is_spill and after) else 0,
                                read_bytes=131_072 if (is_spill and after) else 0,
                                disk_read_bytes=163_840 if (is_spill and after) else 0,
                                hits=64 if (is_spill and after) else 0,
                                spilled_pages=64 if (is_spill and after) else 0,
                                index_pages=64 if (is_spill and after) else 0,
                                wt_pages=64 if (is_spill and after) else 0,
                                spill_requests=1 if (is_spill and after) else 0,
                            )
                            proc.send(
                                _status_event(
                                    payload, correlation_id=message.correlation_id
                                )
                            )
                        elif isinstance(message, wire.RequestFrame):

                            def _serve_req() -> None:
                                proc.send(
                                    wire.StartEvent(
                                        request_id=message.request_id,
                                        lane=0,
                                        matched_prompt_tokens=0,
                                    )
                                )
                                time.sleep(0.025)
                                proc.send(
                                    wire.TokensEvent(
                                        request_id=message.request_id,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    )
                                )
                                if decode_delay_s > 0.0:
                                    time.sleep(decode_delay_s)
                                rest_count = message.logical_max_output_tokens - 4
                                if rest_count > 0:
                                    proc.send(
                                        wire.TokensEvent(
                                            request_id=message.request_id,
                                            sequence_offset=4,
                                            tokens=tuple(range(5, 5 + rest_count)),
                                        )
                                    )
                                state["done"] = True
                                proc.send(
                                    wire.DoneEvent(
                                        request_id=message.request_id,
                                        reason=wire.FinishReason.LENGTH,
                                        prompt_tokens=len(message.prompt_tokens),
                                        completion_tokens=message.logical_max_output_tokens,
                                        prefill_micros=50_000,
                                        decode_micros=100_000,
                                        wall_micros=150_000,
                                        option_logits=(),
                                        deduplicated_tokens=0,
                                        drafted_tokens=16,
                                        accepted_draft_tokens=12,
                                        draft_cycles=4,
                                        bounded=False,
                                    )
                                )

                            threading.Thread(target=_serve_req, daemon=True).start()

                    factory = srv_fixtures.FakeFactory(handler=_handler)
                    return native_runtime.MultiplexedRuntime(
                        process_factory=factory,
                        startup_timeout=5.0,
                    )

                def _fake_subprocess_run(cmd, **_kwargs):
                    if cmd[0] == "pmset":
                        return subprocess.CompletedProcess(
                            cmd, 0, "No thermal warning level has been recorded\n", ""
                        )
                    if cmd[0] == "ps":
                        return subprocess.CompletedProcess(
                            cmd, 0, f"{os.getpid()} 12.0\n999999 4.0\n", ""
                        )
                    raise AssertionError(f"unexpected subprocess.run: {cmd}")

                orig_run = subprocess.run
                subprocess.run = _fake_subprocess_run  # type: ignore[assignment]
                t_start = time.monotonic()
                try:
                    tetrads, _ = p0.run_cell_live(
                        cell_name="Mac17,16:128k",
                        workloads=w0,
                        stock_binary=stock_bin,
                        candidate_binary=cand_bin,
                        model_root=model_dir,
                        manifest=m,
                        manifest_sha256=m["manifest_sha256"],
                        base_arm="stock_resident",
                        cand_arm="stock_spill",
                        base_expected_slot_bytes=360_448,
                        cand_expected_slot_bytes=360_448,
                        runtime_factory=_make_runtime,
                        hardware_model_provider=lambda: "Mac17,16",
                        probe_env=None,  # Exercises REAL default probe_macos_environment -> session.status()!
                        poll_interval_s=0.01,
                        probe_timeout_s=1.0,
                        verify_artifacts=True,
                    )
                finally:
                    subprocess.run = orig_run  # type: ignore[assignment]
                elapsed_s = time.monotonic() - t_start

                self.assertLess(elapsed_s, 3.0, f"{label} stalled on reader thread")
                self.assertEqual(len(tetrads[0].attempts), 1, label)
                att = tetrads[0].attempts[0]
                self.assertTrue(att.quiet, label)
                self.assertEqual(att.probe_errors, (), label)
                assert att.slot_windows is not None
                self.assertEqual(len(att.slot_windows), 4, label)
                for sw in att.slot_windows:
                    self.assertEqual(sw["probe_error_count"], 0, label)
                    self.assertTrue(sw["quiet"], label)
                    dec_idx = sw["decode_start_index"]
                    self.assertIsInstance(dec_idx, int, label)
                    self.assertNotIsInstance(dec_idx, bool, label)
                    self.assertGreaterEqual(dec_idx, 0, label)
                    self.assertLess(dec_idx, sw["sample_count"], label)
                    self.assertEqual(
                        sw["decode_raw_samples"], sw["raw_samples"][dec_idx:], label
                    )
                    self.assertGreaterEqual(sw["decode_sample_count"], 1, label)
                self.assertGreaterEqual(status_calls["count"], 12, label)
                self.assertEqual(
                    p0.evaluate_cell(
                        "Mac17,16:128k",
                        tetrads,
                        min_tetrads=1,
                        base_arm_spec=m["arms"]["stock_resident"],
                        cand_arm_spec=m["arms"]["stock_spill"],
                        workload_specs={w0[0]["workload_id"]: w0[0]},
                        bootstrap_draws=100,
                    )["verdict"],
                    "COMPLETE",
                    label,
                )

    def test_decode_start_index_slice_tampering_monitor_drain_chaining_and_null_manifest(
        self,
    ) -> None:
        manifest = _build_manifest(real_corpus=True)
        mini = _valid_mini_receipt(manifest, shortfall_bytes=0)

        # 1. Tampered decode_raw_samples=[4.0]*10 against raw_samples=[4.0]*40+[103.6]*10 MUST FAIL validation!
        forged_raw = [4.0] * 40 + [103.6] * 10
        full_mean, full_p95, full_max = p0._stats_from_raw_ps(forged_raw, 18)
        forged_window = {
            "slot": 0,
            "arm_letter": "A",
            "logical_cpus": 18,
            "raw_samples": forged_raw,
            "sample_count": 50,
            "mean_machine_cpu_pct": full_mean,
            "p95_machine_cpu_pct": full_p95,
            "max_machine_cpu_pct": full_max,
            "decode_start_index": 40,
            "decode_raw_samples": [4.0] * 10,
            "decode_sample_count": 10,
            "decode_mean_machine_cpu_pct": 4.0 / 18.0,
            "decode_p95_machine_cpu_pct": 4.0 / 18.0,
            "decode_max_machine_cpu_pct": 4.0 / 18.0,
            "probe_error_count": 0,
            "probe_errors": [],
            "thermal_ok": True,
            "quiet": True,
        }
        err = p0._validate_environment_window(
            forged_window, claimed_quiet=True, require_decode_samples=True
        )
        self.assertIsNotNone(err)
        assert err is not None
        self.assertIn("raw_samples[decode_start_index:]", err)

        # Out-of-bounds, bool, or missing decode_start_index on ok=True error-free slot rejected!
        base_ok_win = dict(_quiet_slot_windows("ABBA")[0])
        for bad_idx in (-1, 2, True, None):
            bad_w = dict(base_ok_win, decode_start_index=bad_idx)
            self.assertIsNotNone(
                p0._validate_environment_window(
                    bad_w, claimed_quiet=True, require_decode_samples=True
                )
            )
        missing_idx_w = dict(base_ok_win)
        del missing_idx_w["decode_start_index"]
        self.assertIsNotNone(
            p0._validate_environment_window(
                missing_idx_w, claimed_quiet=True, require_decode_samples=True
            )
        )

        # 2. Stalled monitor poller + simultaneous arm RuntimeError raises MonitorDrainError chaining __cause__!
        poller_entered = threading.Event()
        release_poller = threading.Event()
        probe_calls = {"n": 0}

        def _stalling_probe() -> p0.EnvironmentSample:
            probe_calls["n"] += 1
            if probe_calls["n"] == 1:
                return p0.EnvironmentSample(
                    True,
                    "nominal",
                    4.0,
                    True,
                    logical_cpus=18,
                    machine_cpu_percent=4.0 / 18.0,
                )
            poller_entered.set()
            release_poller.wait(timeout=5.0)
            return p0.EnvironmentSample(
                True,
                "nominal",
                4.0,
                True,
                logical_cpus=18,
                machine_cpu_percent=4.0 / 18.0,
            )

        arm_err = RuntimeError("simultaneous arm boom")

        def _failing_arm(_arm_letter: str, _slot_idx: int) -> p0.RunSample:
            self.assertTrue(poller_entered.wait(timeout=2.0))
            raise arm_err

        try:
            with self.assertRaises(p0.MonitorDrainError) as ctx:
                p0.run_tetrad_with_guard(
                    "w_drain_chain",
                    "ABBA",
                    _failing_arm,
                    _stalling_probe,
                    poll_interval_s=0.01,
                    probe_timeout_s=-2.8,  # join_timeout_s = max(0.2, 0.06) = 0.2s fast test drain
                )
            self.assertIs(ctx.exception.__cause__, arm_err)
        finally:
            release_poller.set()

        # 3. Direct evaluate_materiality_gate(..., manifest=None) unconditionally returns DIAGNOSTIC_ONLY!
        passing_cells = {
            c: {
                "cell": c,
                "verdict": "COMPLETE",
                "n_attempted": 24,
                "n_complete": 24,
                "actual_bootstrap_draws": 10_000,
                "has_complete_environment_windows": True,
                "stage_a": {"classification": "baseline_feasible"},
                "stage_b": {
                    "tokens_per_second_ratio": {
                        "geom_mean_ratio": 0.99,
                        "lower_ci": 0.98,
                        "upper_ci": 1.00,
                        "lower_95_one_sided": 0.982,
                        "upper_95_one_sided": 0.998,
                        "draws": 10_000.0,
                    }
                },
            }
            for c in p0.DEFAULT_CONFIRMATORY_CELLS
        }
        res_null_manifest = p0.evaluate_materiality_gate(
            passing_cells,
            mini_4x256k_receipt=mini,
            manifest=None,
            actual_bootstrap_draws=10_000,
        )
        self.assertEqual(res_null_manifest["verdict"], "DIAGNOSTIC_ONLY")
        self.assertFalse(res_null_manifest["confirmatory_eligible"])


if __name__ == "__main__":
    unittest.main()
