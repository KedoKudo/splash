import dataclasses
import json
import os
import sys
import tempfile
import threading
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


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


def _resident_run(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    tokens_sha: str = "",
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
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
            b1 = _spill_run(
                base_tps / jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
        else:
            b0 = _resident_run(
                base_tps * jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
            b1 = _resident_run(
                base_tps / jitter,
                prompt_tokens=pt,
                completion_tokens=ot,
                tokens_sha=tsha,
                kv_format=kv_format,
                slot_bytes=base_slot_bytes,
            )
        c0 = _spill_run(
            cand_tps * jitter,
            prompt_tokens=pt,
            completion_tokens=ot,
            tokens_sha=tsha,
            kv_format=kv_format,
            slot_bytes=cand_slot_bytes,
        )
        c1 = _spill_run(
            cand_tps / jitter,
            prompt_tokens=pt,
            completion_tokens=ot,
            tokens_sha=tsha,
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
    build_id: str = "test-build",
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
    """Build a /status JSON object matching dev/tests/engine/status_golden.json paths."""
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


def _create_production_assembly(root: Path) -> tuple[Path, Path, Path]:
    """Create production-shaped `splash`, `splash.metallib`, and assembly dirs per install/assembly.py."""
    stock_dir = root / "stock"
    cand_dir = root / "cand"
    model_dir = root / "assembly"
    stock_dir.mkdir(parents=True)
    cand_dir.mkdir(parents=True)
    (model_dir / "target").mkdir(parents=True)
    (model_dir / "draft").mkdir(parents=True)
    (model_dir / "tokenizer").mkdir(parents=True)

    stock_bin = stock_dir / "splash"
    stock_bin.write_bytes(b"stock-binary-v192")
    (stock_dir / "splash.metallib").write_bytes(b"stock-splash-metallib")

    cand_bin = cand_dir / "splash"
    cand_bin.write_bytes(b"candidate-binary-nvfp4-v2")
    (cand_dir / "splash.metallib").write_bytes(b"candidate-splash-metallib")

    (model_dir / "config.json").write_text('{"model_type":"qwen4"}', encoding="utf-8")
    (model_dir / "model.json").write_text('{"schema":1}', encoding="utf-8")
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


def _observed_artifacts_for(
    manifest: dict[str, Any], arm_id: str, machine_id: str
) -> dict[str, Any]:
    spec = manifest["arms"][arm_id]
    return {
        "arm_id": arm_id,
        "machine_id": machine_id,
        "git_commit": spec["git_commit"],
        "disk_policy": spec["disk_policy"],
        **{k: spec[k] for k in p0.ARTIFACT_DIGEST_KEYS},
    }


def _valid_mini_receipt(
    manifest: dict[str, Any],
    *,
    shortfall_bytes: int = 0,
    startup_refusal: bool = False,
    serialized: bool = False,
    hard_budget_bytes: int = 48 << 30,
    active_lanes_peak: int = 4,
    b4_batches: int = 2,
    environment_quiet: bool = True,
) -> dict[str, Any]:
    obs = _observed_artifacts_for(manifest, "stock_spill", "Mac17,16")
    if startup_refusal:
        required_bytes = hard_budget_bytes + shortfall_bytes
        return {
            "manifest_sha256": manifest["manifest_sha256"],
            "synthetic": False,
            "startup_memory_refusal": True,
            "startup_failure_kind": "memory_budget",
            "startup_shortfall_bound": "device_memory",
            "environment_quiet": environment_quiet,
            "probe_errors": [],
            "machine_id": "Mac17,16",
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
        "probe_errors": [],
        "machine_id": "Mac17,16",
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


def _build_confirmatory_manifest(
    *,
    include_nvfp4: bool = False,
    include_res_cap: bool = False,
    machines: tuple[str, ...] = p0.DEFAULT_FLEET_MACHINES,
    context_budgets: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    stock_dig = {
        "binary_sha256": HEX_A,
        "metallib_sha256": HEX_B,
        "model_sha256": HEX_C,
        "draft_sha256": HEX_D,
        "tokenizer_sha256": HEX_E,
        "assembly_config_sha256": HEX_F,
    }
    cand_dig = dict(stock_dig, binary_sha256=HEX_B)
    return p0.build_frozen_manifest(
        stock_digests=stock_dig,
        candidate_digests=cand_dig,
        stock_commit=p0.STOCK_BASE_COMMIT,
        candidate_commit="9d3bb26faaaa",
        machines=machines,
        context_budgets=context_budgets,
        workloads_per_cell=24,
        seed=42,
        include_nvfp4=include_nvfp4,
        include_resident_capacity_only=include_res_cap,
    )


def _build_confirmatory_eval_payload(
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
    def test_real_splash_metallib_and_production_assembly_pin_invalidation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_production_assembly(root)
            out1 = root / "m1.json"
            out2 = root / "m2.json"

            # Plan is 100% deterministic and uses splash.metallib + tokenizer/ + config.json!
            self.assertEqual(
                p0.main(
                    [
                        "plan",
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_dir),
                        "--candidate-commit",
                        "9d3bb26faaaa",
                        "--context-spec",
                        "128k:128:32",
                        "--context-spec",
                        "256k:256:32",
                        "--output",
                        str(out1),
                    ]
                ),
                0,
            )
            self.assertEqual(
                p0.main(
                    [
                        "plan",
                        "--stock-binary",
                        str(stock_bin),
                        "--candidate-binary",
                        str(cand_bin),
                        "--model-root",
                        str(model_dir),
                        "--candidate-commit",
                        "9d3bb26faaaa",
                        "--context-spec",
                        "128k:128:32",
                        "--context-spec",
                        "256k:256:32",
                        "--output",
                        str(out2),
                    ]
                ),
                0,
            )
            self.assertEqual(out1.read_text("utf-8"), out2.read_text("utf-8"))
            manifest = json.loads(out1.read_text("utf-8"))
            self.assertEqual(p0.validate_frozen_manifest(manifest), [])

            # Mutating splash.metallib MUST invalidate the pin!
            meta = stock_bin.parent / "splash.metallib"
            orig_meta = meta.read_bytes()
            meta.write_bytes(b"tampered-metallib")
            with self.assertRaises(ValueError):
                p0.verify_on_disk_artifacts(
                    manifest,
                    "stock_resident",
                    stock_bin,
                    model_dir,
                    hardware_model_provider=lambda: "Mac17,6",
                )
            meta.write_bytes(orig_meta)

            # Mutating tokenizer/tokenizer.json MUST invalidate the pin!
            tok = model_dir / "tokenizer" / "tokenizer.json"
            orig_tok = tok.read_text("utf-8")
            tok.write_text('{"version":"tampered"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                p0.verify_on_disk_artifacts(
                    manifest,
                    "stock_resident",
                    stock_bin,
                    model_dir,
                    hardware_model_provider=lambda: "Mac17,6",
                )
            tok.write_text(orig_tok, encoding="utf-8")

            # Mutating assembly config.json MUST invalidate the pin!
            cfg = model_dir / "config.json"
            orig_cfg = cfg.read_text("utf-8")
            cfg.write_text('{"model_type":"tampered"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                p0.verify_on_disk_artifacts(
                    manifest,
                    "stock_resident",
                    stock_bin,
                    model_dir,
                    hardware_model_provider=lambda: "Mac17,6",
                )
            cfg.write_text(orig_cfg, encoding="utf-8")

            # Verify against real compiled build/splash + build/splash.metallib when present!
            repo_bin = Path("build/splash")
            repo_meta = Path("build/splash.metallib")
            if repo_bin.is_file() and repo_meta.is_file():
                real_dig = p0.compute_arm_artifact_digests(repo_bin, model_dir)
                self.assertEqual(real_dig["binary_sha256"], p0.sha256_file(repo_bin))
                self.assertEqual(real_dig["metallib_sha256"], p0.sha256_file(repo_meta))

    def test_composite_2mac_2context_confirmatory_vs_diagnostic_only(self) -> None:
        # 1. Full 2-Mac x 2-context (129024+2048 & 260096+2048) x 24-tetrad confirmatory matrix -> SKIP_TRACK_1B_GO_PHASE_2!
        conf_manifest = _build_confirmatory_manifest()
        self.assertEqual(
            conf_manifest["required_cells"],
            ["Mac17,16:128k", "Mac17,16:256k", "Mac17,6:128k", "Mac17,6:256k"],
        )
        self.assertEqual(
            conf_manifest["workloads"]["Mac17,16:128k"][0]["prompt_tokens"], 129_024
        )
        self.assertEqual(
            conf_manifest["workloads"]["Mac17,16:128k"][0]["max_output_tokens"], 2_048
        )
        self.assertEqual(
            conf_manifest["workloads"]["Mac17,6:256k"][0]["prompt_tokens"], 260_096
        )
        self.assertEqual(
            conf_manifest["workloads"]["Mac17,6:256k"][0]["max_output_tokens"], 2_048
        )

        with tempfile.TemporaryDirectory() as tmp:
            full_path = Path(tmp) / "confirmatory.json"
            full_path.write_text(
                json.dumps(_build_confirmatory_eval_payload(conf_manifest)),
                encoding="utf-8",
            )
            res = p0.evaluate_json_file(full_path, bootstrap_draws=p0.BOOTSTRAP_DRAWS)
            self.assertEqual(
                res["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # 2. Reduced-budget diagnostic run MUST return DIAGNOSTIC_ONLY (never SKIP_TRACK_1B_GO_PHASE_2)!
            diag_manifest = _build_confirmatory_manifest(
                context_budgets={"128k": (128, 32), "256k": (256, 32)}
            )
            diag_path = Path(tmp) / "diagnostic.json"
            diag_path.write_text(
                json.dumps(_build_confirmatory_eval_payload(diag_manifest)),
                encoding="utf-8",
            )
            diag_res = p0.evaluate_json_file(
                diag_path, bootstrap_draws=p0.BOOTSTRAP_DRAWS
            )
            self.assertEqual(diag_res["materiality_gate"]["verdict"], "DIAGNOSTIC_ONLY")

            # 3. Single-Mac matrix MUST return DIAGNOSTIC_ONLY!
            single_mac = _build_confirmatory_manifest(machines=("Mac17,6",))
            single_path = Path(tmp) / "single_mac.json"
            single_path.write_text(
                json.dumps(_build_confirmatory_eval_payload(single_mac)),
                encoding="utf-8",
            )
            self.assertEqual(
                p0.evaluate_json_file(single_path, bootstrap_draws=p0.BOOTSTRAP_DRAWS)[
                    "materiality_gate"
                ]["verdict"],
                "DIAGNOSTIC_ONLY",
            )

    def test_strict_observed_fields_pinned_arm_pairs_and_negative_cases(self) -> None:
        manifest = _build_confirmatory_manifest(
            context_budgets={"128k": (128, 32), "256k": (256, 32)}
        )

        def _eval_mutated(mutator) -> dict[str, Any]:
            payload = _build_confirmatory_eval_payload(manifest)
            mutator(payload)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "case.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                return p0.evaluate_json_file(p, bootstrap_draws=500)

        # 1. Missing verify_rows_observed / kv_format_observed on ok=True fails closed (no permissive defaults!).
        def _drop_verify_rows(d):
            del d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0]["cand_runs"][
                0
            ]["verify_rows_observed"]

        self.assertEqual(
            _eval_mutated(_drop_verify_rows)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        def _drop_kv_fmt(d):
            del d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0]["cand_runs"][
                0
            ]["kv_format_observed"]

        self.assertEqual(
            _eval_mutated(_drop_kv_fmt)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 2. Unknown mode rejected!
        def _unknown_mode(d):
            d["cells"]["Mac17,16:128k"]["cand_mode"] = "bogus_mode"

        self.assertEqual(
            _eval_mutated(_unknown_mode)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 3. resident-vs-resident same-arm comparison rejected!
        def _same_arm(d):
            d["cells"]["Mac17,16:128k"]["cand_arm"] = "stock_resident"
            d["cells"]["Mac17,16:128k"]["cand_mode"] = "resident"

        self.assertEqual(
            _eval_mutated(_same_arm)["materiality_gate"]["verdict"], "HOLD_INCOMPLETE"
        )

        # 4. Swapped stock/candidate artifacts in observed_artifacts rejected!
        def _swapped_artifact(d):
            d["cells"]["Mac17,16:128k"]["observed_artifacts"]["stock_spill"][
                "binary_sha256"
            ] = HEX_B

        self.assertEqual(
            _eval_mutated(_swapped_artifact)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 5. Missing Mac cell / mismatched machine_id rejected!
        def _missing_mac(d):
            del d["cells"]["Mac17,6:256k"]

        self.assertEqual(
            _eval_mutated(_missing_mac)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        def _wrong_machine_id(d):
            d["cells"]["Mac17,6:256k"]["machine_id"] = "Mac17,16"

        self.assertEqual(
            _eval_mutated(_wrong_machine_id)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 6. Undeclared nvfp4_cells & undeclared capacity_probe_cells rejected!
        def _undeclared_nvfp4(d):
            d["nvfp4_cells"] = {
                "Mac17,6:256k_nvfp4": d["cells"]["Mac17,6:256k"],
            }

        self.assertEqual(
            _eval_mutated(_undeclared_nvfp4)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        def _undeclared_cap(d):
            d["capacity_probe_cells"] = {
                "Mac17,16:256k_cap_probe": d["cells"]["Mac17,16:256k"],
            }

        self.assertEqual(
            _eval_mutated(_undeclared_cap)["materiality_gate"]["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 7. Strict JSON types ("false", empty attempts, tampered rate) rejected!
        def _str_bool(d):
            d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0]["quiet"] = "false"

        self.assertEqual(
            _eval_mutated(_str_bool)["materiality_gate"]["verdict"], "HOLD_INCOMPLETE"
        )

        def _tampered_rate(d):
            d["cells"]["Mac17,16:128k"]["tetrads"][0]["cand_runs"][0][
                "tokens_per_second"
            ] += 9.0
            d["cells"]["Mac17,16:128k"]["tetrads"][0]["attempts"][0]["cand_runs"][0][
                "tokens_per_second"
            ] += 9.0

        self.assertEqual(
            _eval_mutated(_tampered_rate)["materiality_gate"]["verdict"],
            "CANDIDATE_FAILED",
        )

    def test_mini_4x256k_manifest_binding_prestartup_probe_and_active_lanes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, _, model_dir = _create_production_assembly(root)
            dig = p0.compute_arm_artifact_digests(stock_bin, model_dir)
            manifest = p0.build_frozen_manifest(
                stock_digests=dig,
                stock_commit=p0.STOCK_BASE_COMMIT,
                context_budgets={"128k": (128, 32), "256k": (256, 32)},
                workloads_per_cell=24,
            )

            # 1. Wrong manifest_sha256 or tampered observed_artifacts rejected!
            bad_m = _valid_mini_receipt(manifest, shortfall_bytes=0)
            bad_m["manifest_sha256"] = HEX_A
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(bad_m, manifest=manifest)["valid"]
            )
            bad_art = _valid_mini_receipt(manifest, shortfall_bytes=0)
            bad_art["observed_artifacts"]["metallib_sha256"] = HEX_F
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(bad_art, manifest=manifest)["valid"]
            )

            # 2. active_requests >= 4 WITHOUT active_lanes >= 4 or b4 > 0 MUST be rejected!
            queued_only = _valid_mini_receipt(
                manifest, active_lanes_peak=1, b4_batches=0
            )
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(queued_only, manifest=manifest)["valid"]
            )
            # active_lanes == 1 with b4 > 0 passes!
            b4_ok = _valid_mini_receipt(manifest, active_lanes_peak=1, b4_batches=1)
            self.assertTrue(
                p0.validate_mini_4x256k_receipt(b4_ok, manifest=manifest)["valid"]
            )

            # 3. Post-start refusal (peak - limit) -> HOLD_INCOMPLETE (never TRIGGER_TRACK_1B)!
            post_start_fail = _valid_mini_receipt(manifest, shortfall_bytes=2 << 30)
            post_start_fail["lanes"][3]["outcome"] = "memory_capacity_admission"
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(post_start_fail, manifest=manifest)[
                    "valid"
                ]
            )

            # 4. Pre-startup thermal probe runs BEFORE launching engine; noisy pre-startup probe
            #    sets environment_quiet=False even on StartFailedEvent(MEMORY_BUDGET)!
            class MemStartupRefusalRT:
                def __init__(self, command, env):
                    self.restart_count = 0

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    raise native_runtime.EngineStartFailed(
                        wire.StartFailedEvent(
                            kind=wire.StartFailureKind.MEMORY_BUDGET,
                            bound=wire.ShortfallBound.DEVICE_MEMORY,
                            required_bytes=52 << 30,
                            budget_bytes=48 << 30,
                            plan_context_tokens=262_144,
                            message=b"memory budget exceeded",
                        )
                    )

                def close(self):
                    pass

            hot_refusal = p0.run_mini_4x256k_live(
                stock_bin,
                model_dir,
                p0.STOCK_BASE_COMMIT,
                manifest=manifest,
                runtime_factory=MemStartupRefusalRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(
                    False, "thermal state serious", 10.0, True
                ),
            )
            self.assertFalse(hot_refusal["environment_quiet"])
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(hot_refusal, manifest=manifest)["valid"]
            )

            # Quiet pre-startup refusal passes cleanly and enforces exact 1 GiB trigger boundary!
            quiet_refusal = p0.run_mini_4x256k_live(
                stock_bin,
                model_dir,
                p0.STOCK_BASE_COMMIT,
                manifest=manifest,
                runtime_factory=MemStartupRefusalRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
            )
            q_check = p0.validate_mini_4x256k_receipt(quiet_refusal, manifest=manifest)
            self.assertTrue(q_check["valid"], q_check["reason"])
            self.assertEqual(q_check["verified_shortfall_bytes"], 4 << 30)

            # Startup refusal with conflicting non-empty lanes rejected!
            conflicting_ref = json.loads(json.dumps(quiet_refusal))
            conflicting_ref["lanes"] = [{"lane": 0}]
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(conflicting_ref, manifest=manifest)[
                    "valid"
                ]
            )

            # 5. Live 4-lane simultaneous run validates cohort-scope spill + active_lanes >= 4!
            class Simultaneous4LaneRT:
                def __init__(self, command, env):
                    self.restart_count = 0
                    self._lock = threading.Lock()
                    self._calls = 0
                    self._next_lane = 0
                    self._active = 0
                    self._completed = 0
                    self._barrier = threading.Barrier(4)

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    return True

                def status(self, timeout=5.0, *, fail_unanswered=False):
                    with self._lock:
                        self._calls += 1
                        cid = self._calls
                        n = self._completed
                        act = max(self._active, 1)
                        b4 = 1 if self._active == 4 or n >= 4 else 0
                    return _status_event(
                        _golden_status_fixture(
                            read=n * 100,
                            read_bytes=n * 409_600,
                            disk_read_bytes=n * 524_288,
                            hits=n * 500,
                            spilled_pages=n * 256,
                            index_pages=n * 256,
                            wt_pages=n * 256,
                            spill_requests=n,
                            hard_budget_bytes=48 << 30,
                            peak_bytes=40 << 30,
                            active_lanes=act,
                            active_requests_count=4,
                            b4_batches=b4,
                        ),
                        correlation_id=cid,
                    )

                def submit(self, req, *, on_event=None):
                    rt = self
                    with rt._lock:
                        lid = rt._next_lane
                        rt._next_lane += 1

                    class Call:
                        def result(self, timeout=None):
                            with rt._lock:
                                rt._active += 1
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.StartEvent(
                                        request_id=lid + 1,
                                        lane=lid,
                                        matched_prompt_tokens=0,
                                    ),
                                )
                            rt._barrier.wait(timeout=5.0)
                            if on_event is not None:
                                on_event(
                                    self,
                                    wire.TokensEvent(
                                        request_id=lid + 1,
                                        sequence_offset=0,
                                        tokens=(1, 2, 3, 4),
                                    ),
                                )
                            time.sleep(0.03)
                            with rt._lock:
                                rt._completed += 1
                                rt._active -= 1
                            return wire.DoneEvent(
                                request_id=lid + 1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=500_000,
                                decode_micros=200_000,
                                wall_micros=700_000,
                                option_logits=(),
                                deduplicated_tokens=0,
                                drafted_tokens=0,
                                accepted_draft_tokens=0,
                                draft_cycles=0,
                                bounded=False,
                            )

                        def cancel(self):
                            return True

                    return Call()

                def close(self):
                    pass

            ledger = root / "mini.ledger.json"
            live_r = p0.run_mini_4x256k_live(
                stock_bin,
                model_dir,
                p0.STOCK_BASE_COMMIT,
                manifest=manifest,
                runtime_factory=Simultaneous4LaneRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.01,
                ledger_path=ledger,
            )
            chk = p0.validate_mini_4x256k_receipt(live_r, manifest=manifest)
            self.assertTrue(chk["valid"], chk["reason"])
            self.assertTrue(chk["admitted_all_four"])
            self.assertTrue(ledger.is_file())

    def test_cross_cell_candidate_fault_precedence_both_orders_and_quiet_invariants(
        self,
    ) -> None:
        manifest = _build_confirmatory_manifest(
            context_budgets={"128k": (128, 32), "256k": (256, 32)}
        )
        ok_rep = {
            "cell": "ok",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "stage_a": {"classification": "baseline_feasible"},
            "stage_b": {
                "tokens_per_second_ratio": {
                    "geom_mean_ratio": 0.99,
                    "lower_ci": 0.98,
                    "upper_ci": 1.00,
                    "lower_95_one_sided": 0.982,
                    "upper_95_one_sided": 0.998,
                }
            },
        }
        thermal_rep = {
            "cell": "Mac17,16:128k",
            "verdict": "THERMALLY_INCONCLUSIVE",
            "n_attempted": 24,
            "n_complete": 0,
            "stage_a": {"reason": "thermal"},
            "stage_b": None,
        }
        crash_rep = {
            "cell": "Mac17,16:256k",
            "verdict": "CANDIDATE_FAILED",
            "n_attempted": 24,
            "n_complete": 0,
            "stage_a": {"cand_failures": ["w00#a0:crash"]},
            "stage_b": None,
        }

        # Both cell orders MUST return CANDIDATE_FAILED (thermal cell NEVER masks candidate crash!).
        order1 = {
            "Mac17,16:128k": thermal_rep,
            "Mac17,16:256k": crash_rep,
            "Mac17,6:128k": ok_rep,
            "Mac17,6:256k": ok_rep,
        }
        order2 = {
            "Mac17,16:256k": crash_rep,
            "Mac17,16:128k": thermal_rep,
            "Mac17,6:256k": ok_rep,
            "Mac17,6:128k": ok_rep,
        }
        self.assertEqual(
            p0.evaluate_materiality_gate(order1, manifest=manifest)["verdict"],
            "CANDIDATE_FAILED",
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(order2, manifest=manifest)["verdict"],
            "CANDIDATE_FAILED",
        )

        # quiet=True with non-empty probe_errors rejected!
        workloads = manifest["workloads"]["Mac17,16:128k"]
        t_bad_quiet = _make_tetrads_for_manifest(workloads, 300.0, 294.0)
        b_p, c_p = t_bad_quiet[0].base_runs, t_bad_quiet[0].cand_runs
        t_bad_quiet[0] = p0.TetradResult(
            workload_id=workloads[0]["workload_id"],
            order=workloads[0]["order"],
            base_runs=b_p,
            cand_runs=c_p,
            repeats=0,
            thermally_inconclusive=False,
            attempts=(p0.TetradAttempt(0, True, ("pmset failed",), b_p, c_p),),
        )
        self.assertEqual(
            p0.evaluate_cell("Mac17,16:128k", t_bad_quiet, bootstrap_draws=200)[
                "verdict"
            ],
            "HOLD_INCOMPLETE",
        )

        # Retry after an already-quiet attempt rejected!
        t_bad_retry = _make_tetrads_for_manifest(workloads, 300.0, 294.0)
        b_p, c_p = t_bad_retry[0].base_runs, t_bad_retry[0].cand_runs
        t_bad_retry[0] = p0.TetradResult(
            workload_id=workloads[0]["workload_id"],
            order=workloads[0]["order"],
            base_runs=b_p,
            cand_runs=c_p,
            repeats=1,
            thermally_inconclusive=False,
            attempts=(
                p0.TetradAttempt(0, True, (), b_p, c_p),
                p0.TetradAttempt(1, True, (), b_p, c_p),
            ),
        )
        self.assertEqual(
            p0.evaluate_cell("Mac17,16:128k", t_bad_retry, bootstrap_draws=200)[
                "verdict"
            ],
            "HOLD_INCOMPLETE",
        )

    def test_true_executable_and_subcommand_conflict_detection(self) -> None:
        ps_sample = (
            "100 /usr/bin/python3 dev/benchmarks/phase0_kv_spill.py "
            "--stock-binary /Users/secret/build/splash --model-root /private/models\n"
            "101 /Users/secret/build/splash model-check /private/models\n"
            "200 /Users/secret/build/splash serve-native /private/models 262144 auto\n"
            "300 /opt/venv/bin/python3 -m server.server --port 8001\n"
            "301 /opt/venv/bin/python3 /Users/secret/repo/server/server.py --port 8002\n"
        )
        conflicts = p0.check_no_conflicting_splash_processes(ps_sample, set())
        # Wrapper script (100) and non-server `splash model-check` (101) MUST NOT trigger!
        # Real servers (200, 300, 301) MUST trigger with redacted `(pid, comm)` only!
        self.assertEqual(
            conflicts,
            ["pid=200 (splash)", "pid=300 (python3)", "pid=301 (python3)"],
        )
        for item in conflicts:
            self.assertNotIn("secret", item)
            self.assertNotIn("private", item)

    def test_prelaunch_pid_registration_wedged_monitor_ledger_and_noisy_stderr(
        self,
    ) -> None:
        # 1. Pre-launch PID sink registers child PID BEFORE wait_ready() finishes!
        sink: set[int] = {os.getpid()}
        sink_lock = threading.Lock()
        observed_during_start: list[bool] = []

        class DelayedStartRT:
            def __init__(self, command, env):
                self._process = type("P", (), {"pid": 424242, "poll": lambda self: 0})()
                self.restart_count = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                with sink_lock:
                    observed_during_start.append(424242 in sink)
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                return _status_event(_golden_status_fixture())

            def close(self):
                pass

        scratch = p0.create_owned_scratch_root()
        try:
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=DelayedStartRT,
                owned_pids_sink=(sink, sink_lock),
            ):
                with sink_lock:
                    self.assertIn(424242, sink)
            self.assertEqual(observed_during_start, [True])
            with sink_lock:
                self.assertNotIn(424242, sink)

            # 2. Real 300 KiB noisy-stderr subprocess (> 256 KiB) writes without deadlock and reaps cleanly!
            script = "import sys; sys.stderr.write('E' * 300000); sys.stderr.flush()"
            sess = p0.NativeSession(
                [sys.executable, "-c", script],
                owned_scratch_root=scratch,
                skip_process_preflight=True,
                owned_pids_sink=(sink, sink_lock),
            )
            proc = sess._spawn_process(sess._child_env())
            try:
                self.assertIn(proc.pid, sink)
                self.assertEqual(proc.wait(timeout=10.0), 0)
                self.assertGreaterEqual(sess.stderr_log_path.stat().st_size, 300_000)
            finally:
                sess.close()
            self.assertNotIn(proc.pid, sink)

            # 3. Wedged monitor exceeding join deadline persists fatal error to ledger before raising!
            unblock = threading.Event()
            fatal_records: list[tuple[str, int]] = []
            calls = {"n": 0}

            def _wedged_probe() -> p0.EnvironmentSample:
                calls["n"] += 1
                if calls["n"] == 2:
                    unblock.wait(timeout=5.0)
                return p0.EnvironmentSample(True, "nominal", 1.0, True)

            try:
                with self.assertRaises(RuntimeError):
                    p0.run_tetrad_with_guard(
                        "w-wedge",
                        "ABBA",
                        lambda arm, idx: (
                            time.sleep(0.03)
                            or (
                                _resident_run(300.0)
                                if arm == "A"
                                else _spill_run(295.0)
                            )
                        ),
                        _wedged_probe,
                        poll_interval_s=0.01,
                        probe_timeout_s=-2.8,  # join timeout = 0.2s for fast unit test
                        on_fatal_error=lambda reason, att: fatal_records.append(
                            (reason, att)
                        ),
                    )
            finally:
                unblock.set()
            self.assertEqual(len(fatal_records), 1)
            self.assertIn("failed to drain", fatal_records[0][0])
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

    def test_context_budget_vs_memory_budget_vs_disk_startup_refusal(self) -> None:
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

            # 1. On resident_capacity_only (MAX_CACHE_DISK_BYTES=0):
            #    CONTEXT_BUDGET + DEVICE_MEMORY -> verified context_budget_admission (CAPACITY_RESCUE_PASS),
            #    whereas CONTEXT_BUDGET + DISK -> unverified fault (BLOCKED_BASELINE_FAULT)!
            def _make_start_rt(
                base_bound: wire.ShortfallBound,
            ):
                class StartCapRT:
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
                                    bound=base_bound,
                                    required_bytes=0,
                                    budget_bytes=0,
                                    plan_context_tokens=131_072,
                                    message=b"context exceeds resident plan",
                                )
                            )
                        return True

                    def status(self, timeout=5.0, *, fail_unanswered=False):
                        self._calls += 1
                        after = self._calls >= 3
                        return _status_event(
                            _golden_status_fixture(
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

                return StartCapRT

            w1 = manifest["workloads"]["Mac17,16:256k_cap_probe"][:1]
            t_mem, _ = p0.run_cell_live(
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
                runtime_factory=_make_start_rt(wire.ShortfallBound.DEVICE_MEMORY),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertEqual(
                t_mem[0].base_runs[0].failure_kind, "context_budget_admission"
            )
            self.assertTrue(t_mem[0].base_runs[0].memory_capacity_receipt_verified)
            self.assertEqual(t_mem[0].base_runs[0].plan_context_tokens, 131_072)
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe", t_mem, min_tetrads=1, bootstrap_draws=100
                )["verdict"],
                "CAPACITY_RESCUE_PASS",
            )

            t_disk, _ = p0.run_cell_live(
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
                runtime_factory=_make_start_rt(wire.ShortfallBound.DISK),
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.05,
                verify_artifacts=True,
            )
            self.assertFalse(t_disk[0].base_runs[0].memory_capacity_receipt_verified)
            self.assertEqual(
                p0.evaluate_cell(
                    "Mac17,16:256k_cap_probe",
                    t_disk,
                    min_tetrads=1,
                    bootstrap_draws=100,
                )["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

            # 2. On run-mini-4x256k: CONTEXT_BUDGET without byte deficit -> HOLD_INCOMPLETE (never > 1 GiB)!
            class MiniContextBudgetRT:
                def __init__(self, command, env):
                    self.restart_count = 0

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    raise native_runtime.EngineStartFailed(
                        wire.StartFailedEvent(
                            kind=wire.StartFailureKind.CONTEXT_BUDGET,
                            bound=wire.ShortfallBound.DEVICE_MEMORY,
                            required_bytes=0,
                            budget_bytes=0,
                            plan_context_tokens=196_608,
                            message=b"context exceeds plan",
                        )
                    )

                def close(self):
                    pass

            ctx_receipt = p0.run_mini_4x256k_live(
                stock_bin,
                model_dir,
                p0.STOCK_BASE_COMMIT,
                manifest=manifest,
                runtime_factory=MiniContextBudgetRT,
                hardware_model_provider=lambda: "Mac17,16",
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
            )
            self.assertEqual(ctx_receipt["startup_failure_kind"], "context_budget")
            self.assertEqual(ctx_receipt["memory_ledger"]["shortfall_bytes"], 0)
            self.assertFalse(
                p0.validate_mini_4x256k_receipt(ctx_receipt, manifest=manifest)["valid"]
            )

    def test_first_batch_subtraction_ignore_eos_and_one_sided_95th_boundaries(
        self,
    ) -> None:
        seen_flags: list[wire.RequestFlag] = []
        scratch = p0.create_owned_scratch_root()
        try:

            def _make_rt(prefill_us: int, decode_us: int, first_emit: int):
                class WireCall:
                    def __init__(self, on_event, p_len: int, c_len: int):
                        self._on_event = on_event
                        self._p = p_len
                        self._c = c_len

                    def result(self, timeout=None):
                        self._on_event(
                            self,
                            wire.StartEvent(
                                request_id=1, lane=0, matched_prompt_tokens=0
                            ),
                        )
                        self._on_event(
                            self,
                            wire.TokensEvent(
                                request_id=1,
                                sequence_offset=0,
                                tokens=tuple(range(first_emit)),
                            ),
                        )
                        return wire.DoneEvent(
                            request_id=1,
                            reason=wire.FinishReason.LENGTH,
                            prompt_tokens=self._p,
                            completion_tokens=self._c,
                            prefill_micros=prefill_us,
                            decode_micros=decode_us,
                            wall_micros=prefill_us + decode_us,
                            option_logits=(),
                            deduplicated_tokens=0,
                            drafted_tokens=24,
                            accepted_draft_tokens=18,
                            draft_cycles=4,
                            bounded=False,
                        )

                    def cancel(self):
                        return True

                class WireRT:
                    def __init__(self, command, env):
                        self.restart_count = 0
                        self._calls = 0

                    def start(self):
                        pass

                    def wait_ready(self, timeout=5.0):
                        return True

                    def status(self, timeout=5.0, *, fail_unanswered=False):
                        self._calls += 1
                        return _status_event(
                            _golden_status_fixture(
                                read=0,
                                read_bytes=0,
                                disk_read_bytes=0,
                                hits=0,
                                spilled_pages=0,
                                index_pages=0,
                                wt_pages=0,
                                spill_requests=0,
                                decode_gap_p99_ms=14.5,
                            ),
                            correlation_id=self._calls,
                        )

                    def submit(self, req, *, on_event=None):
                        seen_flags.append(req.frame.flags)
                        return WireCall(
                            on_event,
                            len(req.frame.prompt_tokens),
                            req.frame.logical_max_output_tokens,
                        )

                    def close(self):
                        pass

                return WireRT

            tokens = p0.frozen_prompt_tokens(128, prompt_seed=11)
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_rt(100_000, 100_000, first_emit=4),
            ) as s1:
                r1 = s1.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="a",
                    expected_kv_format="int8",
                )
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_rt(1_000_000, 100_000, first_emit=4),
            ) as s2:
                r2 = s2.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="b",
                    expected_kv_format="int8",
                )
            self.assertTrue(r1.ok and r2.ok)
            self.assertAlmostEqual(r1.tokens_per_second, 280.0, places=6)
            self.assertEqual(r1.tokens_per_second, r2.tokens_per_second)
            self.assertEqual(
                seen_flags,
                [
                    wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
                    wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
                ],
            )
            self.assertAlmostEqual(r1.emit_gap_p99_ms or 0.0, 14.5, places=6)
            self.assertAlmostEqual(r1.mean_draft_cycle_ms or 0.0, 25.0, places=6)
            self.assertIsNone(r1.verify_p99_ms)
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

        # Exact one-sided q=0.95 & 1 GiB shortfall boundaries on a confirmatory 4-cell matrix!
        conf = _build_confirmatory_manifest()
        fast = {
            c: p0.evaluate_cell(
                c,
                _make_tetrads_for_manifest(conf["workloads"][c], 300.0, 294.0),
                bootstrap_draws=500,
            )
            for c in conf["required_cells"]
        }
        # Exact 1 GiB startup refusal -> INCONCLUSIVE; 1 GiB + 1 B -> TRIGGER_TRACK_1B!
        self.assertEqual(
            p0.evaluate_materiality_gate(
                fast,
                mini_4x256k_receipt=_valid_mini_receipt(
                    conf, shortfall_bytes=1 << 30, startup_refusal=True
                ),
                manifest=conf,
            )["verdict"],
            "INCONCLUSIVE",
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                fast,
                mini_4x256k_receipt=_valid_mini_receipt(
                    conf, shortfall_bytes=(1 << 30) + 1, startup_refusal=True
                ),
                manifest=conf,
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )
        # upper_95_one_sided == 0.9499 triggers even when two-sided upper_ci == 0.96!
        one_sided = dict(fast)
        one_sided["Mac17,6:256k"] = {
            "cell": "Mac17,6:256k",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "stage_a": {"classification": "baseline_feasible"},
            "stage_b": {
                "tokens_per_second_ratio": {
                    "geom_mean_ratio": 0.94,
                    "lower_ci": 0.91,
                    "upper_ci": 0.96,
                    "lower_95_one_sided": 0.918,
                    "upper_95_one_sided": 0.9499,
                }
            },
        }
        self.assertEqual(
            p0.evaluate_materiality_gate(
                one_sided,
                mini_4x256k_receipt=_valid_mini_receipt(conf, shortfall_bytes=0),
                manifest=conf,
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )


if __name__ == "__main__":
    unittest.main()
