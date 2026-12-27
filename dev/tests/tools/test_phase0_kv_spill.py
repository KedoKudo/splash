import dataclasses
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from dev.benchmarks import phase0_kv_spill as p0
from server import protocol as wire
from server import runtime as native_runtime

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
HEX_E = "e" * 64
HEX_F = "f" * 64
CAND_COMMIT_40 = "a1705fe91234567890abcdef1234567890abcdef"
STOCK_BUILD_ID = "src-" + ("1" * 64)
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
        build_id_observed=build_id,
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
        build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed=kv_format,
        slot_bytes_observed=slot_bytes,
    )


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
    root: Path, *, host_tag: str = "hostA", mtime_ns: int = 111_000_000
) -> tuple[Path, Path, Path]:
    """Create production-shaped `splash` (with embedded build_id), `splash.metallib`, and assembly dirs."""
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
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "format": "gguf",
                "vision_format": "none",
                "files": {
                    "target/model-00001.gguf": {
                        "path": f"/Users/{host_tag}/hub/blobs/model-00001.gguf",
                        "bytes": 20,
                        "mtime_ns": mtime_ns,
                        "digest": HEX_C,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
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
    """Build deterministic real-corpus document entries with distinct verified `tokens_sha256`."""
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
    manifest: dict[str, Any], arm_id: str, machine_id: str
) -> dict[str, Any]:
    spec = manifest["arms"][arm_id]
    return {
        "arm_id": arm_id,
        "machine_id": machine_id,
        "embedded_build_id": spec["expected_build_id"],
        "observed_build_id": spec["expected_build_id"],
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
    environment_quiet: bool = True,
    probe_errors: list[str] | None = None,
) -> dict[str, Any]:
    obs = _observed_artifacts_for(manifest, "stock_spill", "Mac17,16")
    errs = list(probe_errors or [])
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
                "prompt_tokens": 260_096,
                "max_output_tokens": 2_048,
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
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "synthetic": False,
        "startup_memory_refusal": False,
        "startup_failure_kind": None,
        "startup_shortfall_bound": None,
        "environment_quiet": environment_quiet,
        "probe_errors": errs,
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
        "cohort_spill_delta": {
            "valid": True,
            "reason": "",
            "read_delta": 400,
            "logical_read_bytes_delta": 1_638_400,
            "read_failures_delta": 0,
            "spilled_pages": 1024,
            "index_pages": 1024,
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
) -> dict[str, Any]:
    stock_dig = {
        "expected_build_id": STOCK_BUILD_ID,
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
    )


def _build_eval_payload(
    manifest: dict[str, Any], *, base_tps: float = 300.0, cand_tps: float = 294.0
) -> dict[str, Any]:
    msha = manifest["manifest_sha256"]
    cells: dict[str, Any] = {}
    for cell_name in manifest["required_cells"]:
        mac, _ = p0.parse_cell_key(cell_name)
        tetrads = _make_tetrads_for_manifest(
            manifest["workloads"][cell_name], base_tps, cand_tps
        )
        cells[cell_name] = {
            "manifest_sha256": msha,
            "machine_id": mac,
            "base_arm": "stock_resident",
            "cand_arm": "stock_spill",
            "base_mode": "resident",
            "cand_mode": "spill",
            "observed_artifacts": {
                "stock_resident": _observed_artifacts_for(
                    manifest, "stock_resident", mac
                ),
                "stock_spill": _observed_artifacts_for(manifest, "stock_spill", mac),
            },
            "tetrads": [dataclasses.asdict(t) for t in tetrads],
        }
    return {
        "manifest": manifest,
        "mini_4x256k_receipt": _valid_mini_receipt(manifest, shortfall_bytes=0),
        "cells": cells,
    }


class Phase0KvSpillTests(unittest.TestCase):
    def test_private_home_isolation_and_space_safe_conflict_detection(self) -> None:
        # 1. Real subprocess test: synthetic parent HOME/Library/Caches/Splash/prefix-cache
        #    with old mtime file MUST stay 100% untouched because child gets private HOME!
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
                # Parent HOME cache is 100% intact; child wrote strictly into private child_home!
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

        # 2. Space-safe, capitalized Python, and glued `-mserver.server` process conflict detection!
        ps_lines = (
            "100 /Users/x/My Tools/Python3 dev/benchmarks/phase0_kv_spill.py "
            "--stock-binary /Users/x/Application Support/build/splash\n"
            "200 /Users/x/Application Support/Splash/splash serve-native /models/qwen4\n"
            "300 /Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python -m server.server\n"
            "301 /opt/venv/bin/python3.13 -mserver.server --port 8001\n"
        )
        conflicts = p0.check_no_conflicting_splash_processes(ps_lines, set())
        self.assertEqual(
            conflicts,
            ["pid=200 (splash)", "pid=300 (Python)", "pid=301 (python3.13)"],
        )

    def test_portable_cross_mac_assembly_digest_and_mutation_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_a, _, asm_a = _create_production_assembly(
                root / "mac_a", host_tag="m5max", mtime_ns=111_111_111
            )
            stock_b, _, asm_b = _create_production_assembly(
                root / "mac_b", host_tag="macmini", mtime_ns=999_999_999
            )
            dig_a = p0.compute_arm_artifact_digests(stock_a, asm_a)
            dig_b = p0.compute_arm_artifact_digests(stock_b, asm_b)

            # Host-local model.json differs, yet ALL portable digests match identically across Macs!
            self.assertNotEqual(
                dig_a["local_model_json_sha256"], dig_b["local_model_json_sha256"]
            )
            for key in p0.ARTIFACT_DIGEST_KEYS:
                self.assertEqual(dig_a[key], dig_b[key], f"portable mismatch on {key}")
            self.assertEqual(dig_a["expected_build_id"], STOCK_BUILD_ID)

            manifest = p0.build_frozen_manifest(
                stock_digests=dig_a,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )
            # Host B verifies cleanly against manifest built on Host A!
            obs_b = p0.verify_on_disk_artifacts(
                manifest,
                "stock_resident",
                stock_b,
                asm_b,
                hardware_model_provider=lambda: "Mac17,16",
            )
            self.assertEqual(obs_b["embedded_build_id"], STOCK_BUILD_ID)

            # Mutating ANY of target shard, draft shard, tokenizer, config.json, or splash.metallib FAILS!
            mutation_targets = [
                (asm_b / "target" / "model-00001.gguf", b"corrupt-target"),
                (asm_b / "draft" / "draft.safetensors", b"corrupt-draft"),
                (asm_b / "tokenizer" / "tokenizer.json", b'{"version":"corrupt"}'),
                (asm_b / "config.json", b'{"model_type":"corrupt"}'),
                (stock_b.parent / "splash.metallib", b"corrupt-metallib"),
            ]
            for path, bad_bytes in mutation_targets:
                orig = path.read_bytes()
                path.write_bytes(bad_bytes)
                try:
                    with self.assertRaises(
                        ValueError, msg=f"mutation not caught: {path}"
                    ):
                        p0.verify_on_disk_artifacts(
                            manifest,
                            "stock_resident",
                            stock_b,
                            asm_b,
                            hardware_model_provider=lambda: "Mac17,16",
                        )
                finally:
                    path.write_bytes(orig)

            # Real compiled build/splash + build/splash.metallib verification.
            repo_bin = Path("build/splash")
            repo_meta = Path("build/splash.metallib")
            if repo_bin.is_file() and repo_meta.is_file():
                real_dig = p0.compute_arm_artifact_digests(repo_bin, asm_a)
                self.assertRegex(real_dig["expected_build_id"], r"^src-[0-9a-f]{64}$")

    def test_real_corpus_and_actual_bootstrap_draws_bound_to_confirmatory_gate(
        self,
    ) -> None:
        # 1. Synthetic seeded PRNG manifest even at full 2-Mac x 128k/256k x 10,000 draws -> DIAGNOSTIC_ONLY!
        synth_manifest = _build_manifest(real_corpus=False)
        self.assertFalse(synth_manifest["confirmatory_eligible"])
        self.assertEqual(synth_manifest["workload_source"], "synthetic_seed")
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "synth.json"
            sp.write_text(
                json.dumps(_build_eval_payload(synth_manifest)), encoding="utf-8"
            )
            synth_res = p0.evaluate_json_file(sp, bootstrap_draws=p0.BOOTSTRAP_DRAWS)
            self.assertEqual(
                synth_res["materiality_gate"]["verdict"], "DIAGNOSTIC_ONLY"
            )

            # 2. Full real-corpus confirmatory manifest:
            #    --bootstrap-draws 1 & 500 -> DIAGNOSTIC_ONLY; --bootstrap-draws 10000 -> SKIP_TRACK_1B_GO_PHASE_2!
            real_manifest = _build_manifest(real_corpus=True)
            self.assertTrue(real_manifest["confirmatory_eligible"])
            self.assertEqual(real_manifest["workload_source"], "real_corpus")
            rp = Path(tmp) / "real.json"
            rp.write_text(
                json.dumps(_build_eval_payload(real_manifest)), encoding="utf-8"
            )

            res_1 = p0.evaluate_json_file(rp, bootstrap_draws=1)
            self.assertEqual(res_1["actual_bootstrap_draws"], 1)
            self.assertEqual(res_1["materiality_gate"]["verdict"], "DIAGNOSTIC_ONLY")

            res_500 = p0.evaluate_json_file(rp, bootstrap_draws=500)
            self.assertEqual(res_500["actual_bootstrap_draws"], 500)
            self.assertEqual(res_500["materiality_gate"]["verdict"], "DIAGNOSTIC_ONLY")

            res_10k = p0.evaluate_json_file(rp, bootstrap_draws=10_000)
            self.assertEqual(res_10k["actual_bootstrap_draws"], 10_000)
            self.assertEqual(
                res_10k["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # Also verify `plan --workloads-file` CLI loads and pins real-corpus token vectors!
            stock_bin, _, model_dir = _create_production_assembly(Path(tmp) / "cli")
            wf = Path(tmp) / "corpus.json"
            wf.write_text(
                json.dumps(
                    {
                        "workload_source": "real_corpus",
                        "contexts": {
                            "128k": [
                                {
                                    "document_id": f"doc128-{i:02d}",
                                    "prompt_token_ids": list(
                                        p0.frozen_prompt_tokens(64, prompt_seed=100 + i)
                                    ),
                                    "max_output_tokens": 16,
                                }
                                for i in range(24)
                            ],
                            "256k": [
                                {
                                    "document_id": f"doc256-{i:02d}",
                                    "prompt_token_ids": list(
                                        p0.frozen_prompt_tokens(96, prompt_seed=200 + i)
                                    ),
                                    "max_output_tokens": 16,
                                }
                                for i in range(24)
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            planned_out = Path(tmp) / "planned_corpus_manifest.json"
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
                        str(planned_out),
                    ]
                ),
                0,
            )
            planned = json.loads(planned_out.read_text("utf-8"))
            self.assertEqual(planned["workload_source"], "real_corpus")
            self.assertEqual(planned["workloads_file_sha256"], p0.sha256_file(wf))
            self.assertEqual(p0.validate_frozen_manifest(planned), [])

            # Same for slow cell: 500 draws -> DIAGNOSTIC_ONLY; 10,000 draws -> TRIGGER_TRACK_1B!
            slow_p = Path(tmp) / "real_slow.json"
            slow_p.write_text(
                json.dumps(
                    _build_eval_payload(real_manifest, base_tps=300.0, cand_tps=250.0)
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                p0.evaluate_json_file(slow_p, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "DIAGNOSTIC_ONLY",
            )
            self.assertEqual(
                p0.evaluate_json_file(slow_p, bootstrap_draws=10_000)[
                    "materiality_gate"
                ]["verdict"],
                "TRIGGER_TRACK_1B",
            )

    def test_true_build_id_40hex_commit_distinct_nvfp4_and_optional_cell_validation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            s_dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            c_dig = p0.compute_arm_artifact_digests(cand_bin, model_dir)

            # 1. 8-char commit prefix MUST be rejected (full 40-hex required)!
            with self.assertRaises(ValueError):
                p0.build_frozen_manifest(
                    stock_digests=s_dig,
                    stock_commit="9b9c018a",
                    context_budgets={"128k": (128, 32), "256k": (256, 32)},
                )

            # 2. --include-nvfp4 without explicit candidate_commit OR with identical binary/build_id rejected!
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

            # 3. Passing candidate binary as --stock-binary with --stock-build-id pin rejected at plan time!
            with self.assertRaises(ValueError):
                p0.main(
                    [
                        "plan",
                        "--stock-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_dir),
                        "--stock-build-id",
                        STOCK_BUILD_ID,
                    ]
                )

            # 4. Optional nvfp4_cells validated in validate_frozen_manifest & portable digests must match across arms!
            manifest = _build_manifest(
                real_corpus=False,
                include_nvfp4=True,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
            )
            self.assertEqual(p0.validate_frozen_manifest(manifest), [])

            bad_opt = json.loads(json.dumps(manifest))
            bad_opt["workloads"]["Mac17,6:256k_nvfp4"] = bad_opt["workloads"][
                "Mac17,6:256k_nvfp4"
            ][:5]
            bad_opt["manifest_sha256"] = p0.canonical_manifest_sha256(bad_opt)
            self.assertTrue(p0.validate_frozen_manifest(bad_opt))

            bad_portable = json.loads(json.dumps(manifest))
            bad_portable["arms"]["nvfp4_compact"]["tokenizer_sha256"] = HEX_A
            bad_portable["manifest_sha256"] = p0.canonical_manifest_sha256(bad_portable)
            self.assertTrue(p0.validate_frozen_manifest(bad_portable))

            # 5. Mismatched runtime observed_build_id rejected in evaluate!
            payload = _build_eval_payload(manifest)
            payload["cells"]["Mac17,16:128k"]["observed_artifacts"]["stock_spill"][
                "observed_build_id"
            ] = CAND_BUILD_ID
            p_path = root / "bad_bid.json"
            p_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_path, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "HOLD_INCOMPLETE",
            )

    def test_zero_omitted_counter_defaults_and_unified_spill_predicate(self) -> None:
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

        # 1. Omitting required counters from top-level final OR from attempts[-1] fails closed!
        for field in (
            "spill_read_failures_delta",
            "spill_requests_delta",
            "disk_read_bytes_delta",
            "build_id_observed",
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

        # 2. Unified spill predicate: spill_requests_delta == 0 & converted_requests_delta == 0 -> CANDIDATE_FAILED!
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

    def test_mini_4x256k_64gib_memsize_and_mutually_exclusive_receipt_invariants(
        self,
    ) -> None:
        manifest = _build_manifest(real_corpus=False)

        # 1. Wrong hw_memsize_bytes (e.g. 128 GiB) rejected!
        wrong_ram = _valid_mini_receipt(manifest, hw_memsize_bytes=128 * (1 << 30))
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(wrong_ram, manifest=manifest)["valid"]
        )

        # 2. environment_quiet=True with non-empty probe_errors rejected!
        bad_quiet = _valid_mini_receipt(
            manifest, environment_quiet=True, probe_errors=["pmset failed"]
        )
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(bad_quiet, manifest=manifest)["valid"]
        )

        # 3. Startup refusal with nonzero active_lanes / b4_batches / cohort_spill_delta rejected!
        ref_bad_lanes = _valid_mini_receipt(
            manifest, shortfall_bytes=2 << 30, startup_refusal=True
        )
        ref_bad_lanes["engine_active_lanes_peak"] = 1
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(ref_bad_lanes, manifest=manifest)["valid"]
        )

        ref_bad_spill = _valid_mini_receipt(
            manifest, shortfall_bytes=2 << 30, startup_refusal=True
        )
        ref_bad_spill["cohort_spill_delta"] = {"read_delta": 5}
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(ref_bad_spill, manifest=manifest)["valid"]
        )

        # 4. Admitted receipt with non-null startup_failure_kind OR wrong lane split (260095+2049) rejected!
        adm_bad_kind = _valid_mini_receipt(manifest, shortfall_bytes=0)
        adm_bad_kind["startup_failure_kind"] = "memory_budget"
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(adm_bad_kind, manifest=manifest)["valid"]
        )

        adm_bad_split = _valid_mini_receipt(manifest, shortfall_bytes=0)
        adm_bad_split["lanes"][0]["prompt_tokens"] = 260_095
        adm_bad_split["lanes"][0]["max_output_tokens"] = 2_049
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(adm_bad_split, manifest=manifest)["valid"]
        )

        # 5. Live run_mini_4x256k_live rejects non-64GiB host before launching!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, _, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            m = p0.build_frozen_manifest(stock_digests=dig)
            with self.assertRaises(RuntimeError):
                p0.run_mini_4x256k_live(
                    stock_bin,
                    model_dir,
                    p0.STOCK_BASE_COMMIT,
                    manifest=m,
                    hardware_model_provider=lambda: "Mac17,16",
                    hardware_memsize_provider=lambda: 128 * (1 << 30),
                )

    def test_context_budget_plan_bounds_and_noisy_retry_on_resident_capacity_only(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            manifest = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
                include_resident_capacity_only=True,
            )

            def _make_cap_rt(plan_ctx: int, bound: wire.ShortfallBound):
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
                                    bound=bound,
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

            w1 = manifest["workloads"]["Mac17,16:256k_cap_probe"][:1]
            # 1. Valid 0 < 128 < 288 on noisy attempt 0 -> RETRIES and gets quiet CAPACITY_RESCUE_PASS on attempt 1!
            probe_n = {"n": 0}

            def _noisy_once() -> p0.EnvironmentSample:
                probe_n["n"] += 1
                if probe_n["n"] == 1:
                    return p0.EnvironmentSample(True, "nominal", 45.0, False)
                return p0.EnvironmentSample(True, "nominal", 2.0, True)

            t_ok, _ = p0.run_cell_live(
                cell_name="Mac17,16:256k_cap_probe",
                workloads=w1,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=manifest,
                manifest_sha256=manifest["manifest_sha256"],
                base_arm="resident_capacity_only",
                cand_arm="stock_spill",
                base_expected_slot_bytes=None,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_cap_rt(128, wire.ShortfallBound.DEVICE_MEMORY),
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
                    workload_specs={w1[0]["workload_id"]: w1[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "CAPACITY_RESCUE_PASS",
            )

            # 2. Invalid plan_context_tokens >= requested (288 >= 288) -> BLOCKED_BASELINE_FAULT (no retry)!
            t_bad_bound, _ = p0.run_cell_live(
                cell_name="Mac17,16:256k_cap_probe",
                workloads=w1,
                stock_binary=stock_bin,
                candidate_binary=cand_bin,
                model_root=model_dir,
                manifest=manifest,
                manifest_sha256=manifest["manifest_sha256"],
                base_arm="resident_capacity_only",
                cand_arm="stock_spill",
                base_expected_slot_bytes=None,
                cand_expected_slot_bytes=360_448,
                runtime_factory=_make_cap_rt(288, wire.ShortfallBound.DEVICE_MEMORY),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 45.0, False),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertEqual(len(t_bad_bound[0].attempts), 1)
            self.assertFalse(
                t_bad_bound[0].base_runs[0].memory_capacity_receipt_verified
            )
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe",
                    t_bad_bound,
                    min_tetrads=1,
                    workload_specs={w1[0]["workload_id"]: w1[0]},
                    bootstrap_draws=100,
                )["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

    def test_cross_cell_fault_precedence_and_first_batch_rate_invariants(self) -> None:
        manifest = _build_manifest(real_corpus=True)
        ok_rep = {
            "cell": "ok",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "actual_bootstrap_draws": 10_000,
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
                    ordered, manifest=manifest, actual_bootstrap_draws=10_000
                )["verdict"],
                "CANDIDATE_FAILED",
            )


if __name__ == "__main__":
    unittest.main()
