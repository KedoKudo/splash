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


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


def _resident_run(
    tps: float,
    *,
    prompt_tokens: int = 130_048,
    completion_tokens: int = 1_024,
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
    prompt_tokens: int = 130_048,
    completion_tokens: int = 1_024,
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
    b4_batches: int = 0,
) -> dict[str, Any]:
    """Build a /status JSON object matching dev/tests/engine/status_golden.json paths."""
    spill_plan = None if kv_spill_plan_null else {"slot_bytes": slot_bytes}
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
        "active_requests": [{"id": i} for i in range(active_lanes)],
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


def _valid_mini_receipt(
    *,
    shortfall_bytes: int = 0,
    serialized: bool = False,
    hard_budget_bytes: int = 48 << 30,
    peak_concurrency: int = 4,
    environment_quiet: bool = True,
    admitted_with_nonzero_shortfall: bool = False,
) -> dict[str, Any]:
    lanes = []
    for idx in range(4):
        start_ns = 1_000_000 + (idx * 2_000_000 if serialized else idx * 10_000)
        done_ns = start_ns + (500_000 if serialized else 5_000_000)
        outcome = (
            "admitted"
            if (shortfall_bytes == 0 or admitted_with_nonzero_shortfall)
            else "memory_capacity_admission"
        )
        lanes.append(
            {
                "lane": idx,
                "prompt_tokens": 260_096,
                "max_output_tokens": 2_048,
                "cache_salt": f"lane-{idx}-salt",
                "engine_start_ns": start_ns,
                "engine_done_ns": done_ns,
                "engine_lane": idx,
                "spill_read_delta": 50 if outcome == "admitted" else 0,
                "spilled_pages": 128 if outcome == "admitted" else 0,
                "index_pages": 128 if outcome == "admitted" else 0,
                "outcome": outcome,
            }
        )
    required_bytes = (
        hard_budget_bytes + shortfall_bytes
        if shortfall_bytes > 0
        else hard_budget_bytes - (4 << 30)
    )
    return {
        "synthetic": False,
        "startup_memory_refusal": False,
        "environment_quiet": environment_quiet,
        "machine_id": "Mac17,16",
        "git_commit": p0.STOCK_BASE_COMMIT,
        "kv_spill_mode": "always",
        "verify_rows": "all",
        "engine_peak_concurrency": peak_concurrency,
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


def _create_fake_artifacts(root: Path) -> tuple[Path, Path, Path]:
    stock_dir = root / "stock"
    cand_dir = root / "cand"
    model_dir = root / "model"
    (stock_dir).mkdir(parents=True)
    (cand_dir).mkdir(parents=True)
    (model_dir / "target").mkdir(parents=True)
    (model_dir / "draft").mkdir(parents=True)

    stock_bin = stock_dir / "splash"
    stock_bin.write_bytes(b"stock-binary-v192")
    (stock_dir / "default.metallib").write_bytes(b"stock-metallib")

    cand_bin = cand_dir / "splash"
    cand_bin.write_bytes(b"candidate-binary-nvfp4-v2")
    (cand_dir / "default.metallib").write_bytes(b"candidate-metallib")

    (model_dir / "target" / "model-00001.gguf").write_bytes(b"qwen4-target-weights")
    (model_dir / "draft" / "draft-00001.gguf").write_bytes(b"dflash2-draft-weights")
    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return stock_bin, cand_bin, model_dir


def _build_test_manifest(
    *, include_nvfp4: bool = False, include_res_cap: bool = False
) -> dict[str, Any]:
    stock_dig = {
        "binary_sha256": HEX_A,
        "metallib_sha256": HEX_B,
        "model_sha256": HEX_C,
        "draft_sha256": HEX_D,
        "tokenizer_sha256": HEX_E,
    }
    cand_dig = dict(stock_dig, binary_sha256=HEX_B)
    return p0.build_frozen_manifest(
        stock_digests=stock_dig,
        candidate_digests=cand_dig,
        stock_commit=p0.STOCK_BASE_COMMIT,
        candidate_commit="26826925aaaa",
        cell_specs={"128k": (128, 32), "256k": (256, 32)},
        workloads_per_cell=24,
        seed=42,
        include_nvfp4=include_nvfp4,
        include_resident_capacity_only=include_res_cap,
    )


class Phase0KvSpillTests(unittest.TestCase):
    def test_strict_json_types_attempt_ledger_and_rate_recomputation(self) -> None:
        manifest = _build_test_manifest(include_nvfp4=True)
        msha = manifest["manifest_sha256"]
        t128 = _make_tetrads_for_manifest(manifest["workloads"]["128k"], 300.0, 294.0)
        t256 = _make_tetrads_for_manifest(manifest["workloads"]["256k"], 280.0, 275.0)

        def _base_payload() -> dict[str, Any]:
            return {
                "manifest": manifest,
                "mini_4x256k_receipt": _valid_mini_receipt(shortfall_bytes=0),
                "cells": {
                    "128k": {
                        "manifest_sha256": msha,
                        "base_arm": "stock_resident",
                        "cand_arm": "stock_forced_spill",
                        "base_mode": "resident",
                        "cand_mode": "spill",
                        "tetrads": [dataclasses.asdict(t) for t in t128],
                    },
                    "256k": {
                        "manifest_sha256": msha,
                        "base_arm": "stock_resident",
                        "cand_arm": "stock_forced_spill",
                        "base_mode": "resident",
                        "cand_mode": "spill",
                        "tetrads": [dataclasses.asdict(t) for t in t256],
                    },
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Valid payload passes completely.
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(_base_payload()), encoding="utf-8")
            res = p0.evaluate_json_file(good, bootstrap_draws=500)
            self.assertEqual(
                res["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # 2. String boolean "false" rejected strictly!
            bad_bool = _base_payload()
            bad_bool["cells"]["128k"]["tetrads"][0]["attempts"][0]["quiet"] = "false"
            p_bool = Path(tmp) / "bad_bool.json"
            p_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_bool, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "HOLD_INCOMPLETE",
            )

            # 3. Bool-as-int / NaN float rejected strictly!
            bad_int = _base_payload()
            bad_int["cells"]["128k"]["tetrads"][0]["attempts"][0]["base_runs"][0][
                "decode_micros"
            ] = True
            p_int = Path(tmp) / "bad_int.json"
            p_int.write_text(json.dumps(bad_int), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_int, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "HOLD_INCOMPLETE",
            )

            # 4. Empty attempts list rejected (no fallback to unverified top-level fields!).
            empty_att = _base_payload()
            empty_att["cells"]["128k"]["tetrads"][0]["attempts"] = []
            p_empty = Path(tmp) / "empty_att.json"
            p_empty.write_text(json.dumps(empty_att), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_empty, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "HOLD_INCOMPLETE",
            )

            # 5. Non-contiguous attempt indices rejected!
            gap_att = _base_payload()
            gap_att["cells"]["128k"]["tetrads"][0]["attempts"][0]["attempt_index"] = 2
            p_gap = Path(tmp) / "gap_att.json"
            p_gap.write_text(json.dumps(gap_att), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_gap, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "HOLD_INCOMPLETE",
            )

            # 6. Prompt length mismatch (128 in 256-token cell) rejected!
            bad_prompt = _base_payload()
            bad_prompt["cells"]["256k"]["tetrads"][0]["cand_runs"][0][
                "prompt_tokens_actual"
            ] = 128
            bad_prompt["cells"]["256k"]["tetrads"][0]["attempts"][0]["cand_runs"][0][
                "prompt_tokens_actual"
            ] = 128
            p_prompt = Path(tmp) / "bad_prompt.json"
            p_prompt.write_text(json.dumps(bad_prompt), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_prompt, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "CANDIDATE_FAILED",
            )

            # 7. Wrong kv_format (nvfp4 sample inside int8 cell) rejected!
            bad_fmt = _base_payload()
            bad_fmt["cells"]["128k"]["tetrads"][0]["cand_runs"][0][
                "kv_format_observed"
            ] = "nvfp4"
            bad_fmt["cells"]["128k"]["tetrads"][0]["attempts"][0]["cand_runs"][0][
                "kv_format_observed"
            ] = "nvfp4"
            p_fmt = Path(tmp) / "bad_fmt.json"
            p_fmt.write_text(json.dumps(bad_fmt), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_fmt, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "CANDIDATE_FAILED",
            )

            # 8. Stored tokens_per_second disagreeing with raw (completion - first_emit)/decode_s rejected!
            bad_rate = _base_payload()
            bad_rate["cells"]["128k"]["tetrads"][0]["cand_runs"][0][
                "tokens_per_second"
            ] += 5.0
            bad_rate["cells"]["128k"]["tetrads"][0]["attempts"][0]["cand_runs"][0][
                "tokens_per_second"
            ] += 5.0
            p_rate = Path(tmp) / "bad_rate.json"
            p_rate.write_text(json.dumps(bad_rate), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(p_rate, bootstrap_draws=500)["materiality_gate"][
                    "verdict"
                ],
                "CANDIDATE_FAILED",
            )

    def test_stage_a_candidate_fault_precedes_thermally_inconclusive(self) -> None:
        manifest = _build_test_manifest()
        workloads = manifest["workloads"]["128k"]

        # 1. Normal cell: candidate crashes on a noisy attempt (quiet=False, thermally_inconclusive=True)
        #    MUST return CANDIDATE_FAILED, NEVER THERMALLY_INCONCLUSIVE!
        tetrads = _make_tetrads_for_manifest(workloads, 300.0, 294.0)
        crash_cand = p0.RunSample(ok=False, tokens_per_second=0.0, failure_kind="crash")
        b_pair = tetrads[0].base_runs
        c_pair = (crash_cand, tetrads[0].cand_runs[1])
        tetrads[0] = p0.TetradResult(
            workload_id=workloads[0]["workload_id"],
            order=workloads[0]["order"],
            base_runs=b_pair,
            cand_runs=c_pair,
            repeats=0,
            thermally_inconclusive=True,
            attempts=(
                p0.TetradAttempt(0, False, ("thermal serious",), b_pair, c_pair),
            ),
        )
        rep = p0.evaluate_cell("128k", tetrads, bootstrap_draws=200)
        self.assertEqual(rep["verdict"], "CANDIDATE_FAILED")

        # 2. Capacity-Only Rescue cell: baseline has verified memory capacity refusal AND candidate
        #    crashes on a noisy attempt -> MUST return CAPACITY_RESCUE_FAIL, NEVER THERMALLY_INCONCLUSIVE!
        cap_tetrads = _make_tetrads_for_manifest(workloads, 300.0, 294.0)
        mem_refusal = p0.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="memory_capacity_admission",
            memory_capacity_receipt_verified=True,
        )
        cap_b = (mem_refusal, mem_refusal)
        cap_c = (crash_cand, cap_tetrads[0].cand_runs[1])
        cap_tetrads[0] = p0.TetradResult(
            workload_id=workloads[0]["workload_id"],
            order=workloads[0]["order"],
            base_runs=cap_b,
            cand_runs=cap_c,
            repeats=0,
            thermally_inconclusive=True,
            attempts=(p0.TetradAttempt(0, False, ("foreign cpu",), cap_b, cap_c),),
        )
        cap_rep = p0.evaluate_cell("512k", cap_tetrads, bootstrap_draws=200)
        self.assertEqual(cap_rep["verdict"], "CAPACITY_RESCUE_FAIL")

    def test_first_batch_subtraction_ignore_eos_and_honest_latency_names(self) -> None:
        seen_flags: list[wire.RequestFlag] = []
        scratch = p0.create_owned_scratch_root()
        try:

            def _make_wire_rt(prefill_us: int, decode_us: int, first_emit: int):
                class WireCall:
                    def __init__(self, on_event, prompt_len: int, completion: int):
                        self._on_event = on_event
                        self._p = prompt_len
                        self._c = completion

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
                runtime_factory=_make_wire_rt(100_000, 100_000, first_emit=4),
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
                runtime_factory=_make_wire_rt(1_000_000, 100_000, first_emit=4),
            ) as s2:
                r2 = s2.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="b",
                    expected_kv_format="int8",
                )

            self.assertTrue(r1.ok and r2.ok)
            # Exact first-batch subtraction: (32 - 4) / 0.1s = 280.0 tok/s (invariant to 10x prefill!).
            self.assertAlmostEqual(r1.tokens_per_second, 280.0, places=6)
            self.assertEqual(r1.tokens_per_second, r2.tokens_per_second)
            self.assertEqual(r1.first_emit_tokens, 4)
            # IGNORE_END_OF_SEQUENCE set identically on both runs.
            self.assertEqual(
                seen_flags,
                [
                    wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
                    wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
                ],
            )
            # Honest latency naming: emit_gap_p99_ms & mean_draft_cycle_ms populated, verify_p99_ms=None.
            self.assertAlmostEqual(r1.emit_gap_p99_ms or 0.0, 14.5, places=6)
            self.assertAlmostEqual(r1.mean_draft_cycle_ms or 0.0, 25.0, places=6)
            self.assertIsNone(r1.verify_p99_ms)
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

    def test_noisy_stderr_over_256kib_and_failed_startup_early_reap(self) -> None:
        # 1. Real subprocess writing 300 KiB (> 256 KiB pipe buffer) to stderr MUST NOT deadlock,
        #    and stderr lands in session.stderr_log_path while PID is captured immediately.
        scratch = p0.create_owned_scratch_root()
        try:
            script = (
                "import sys; "
                "sys.stderr.write('E' * 300000); sys.stderr.flush(); "
                "sys.exit(0)"
            )
            sess = p0.NativeSession(
                [sys.executable, "-c", script],
                owned_scratch_root=scratch,
                skip_process_preflight=True,
            )
            proc = sess._spawn_process(sess._child_env())
            try:
                self.assertIn(proc.pid, sess.own_pids())
                rc = proc.wait(timeout=10.0)
                self.assertEqual(rc, 0)
                self.assertGreaterEqual(sess.stderr_log_path.stat().st_size, 300_000)
            finally:
                sess.close()

            # 2. Failed-startup real subprocess (hangs without ReadyEvent) MUST be killed and reaped
            #    cleanly by NativeSession.__enter__ with zero leaked processes!
            hang_sess = p0.NativeSession(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                owned_scratch_root=scratch,
                startup_timeout_s=0.4,
                skip_process_preflight=True,
            )
            captured_proc: list[Any] = []
            orig_spawn = hang_sess._spawn_process

            def _record_spawn(env: dict[str, str]):
                p = orig_spawn(env)
                captured_proc.append(p)
                return p

            hang_sess._spawn_process = _record_spawn  # type: ignore[method-assign]
            with self.assertRaises(Exception):
                with hang_sess:
                    pass
            self.assertEqual(len(captured_proc), 1)
            self.assertIsNotNone(captured_proc[0].poll())
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

    def test_monitor_join_timeout_fail_unanswered_false_and_failed_attempt_ledger(
        self,
    ) -> None:
        # 1. check_no_conflicting_splash_processes reports (pid, comm) only (no full argv!).
        conflicts = p0.check_no_conflicting_splash_processes(
            "100 /usr/bin/python3 foo.py\n"
            "200 /Users/secretuser/bin/splash serve-native /private/secret-model-path --token abc\n",
            {100},
        )
        self.assertEqual(conflicts, ["pid=200 (splash)"])
        self.assertNotIn("secret", conflicts[0])

        # 2. Mid-run status timeout uses fail_unanswered=False and records status_timeout cleanly.
        seen_fail_unanswered: list[bool] = []

        class TimeoutStatusRT:
            def __init__(self, command, env):
                self.restart_count = 0
                self._calls = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                self._calls += 1
                seen_fail_unanswered.append(fail_unanswered)
                if self._calls == 1:
                    return _status_event(_golden_status_fixture(), correlation_id=1)
                raise TimeoutError("telemetry stall")

            def close(self):
                pass

        scratch = p0.create_owned_scratch_root()
        try:
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=TimeoutStatusRT,
            ) as sess:
                sample = sess.run_generation(
                    p0.frozen_prompt_tokens(64, prompt_seed=3),
                    16,
                    mode="resident",
                    cache_salt="st",
                    expected_kv_format="int8",
                )
            self.assertFalse(sample.ok)
            self.assertEqual(sample.failure_kind, "status_timeout_before")
            self.assertEqual(seen_fail_unanswered, [True, False])
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

        # 3. Exception inside execute_arm is recorded as a failed attempt and persisted atomically!
        persisted: list[p0.TetradAttempt] = []

        def _exploding_arm(arm: str, idx: int) -> p0.RunSample:
            if arm == "B" and idx == 1:
                raise RuntimeError("boom during submit")
            return _resident_run(300.0) if arm == "A" else _spill_run(295.0)

        res = p0.run_tetrad_with_guard(
            "w-exc",
            "ABBA",
            _exploding_arm,
            lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
            poll_interval_s=0.05,
            probe_timeout_s=0.2,
            on_attempt_complete=persisted.append,
        )
        self.assertEqual(len(persisted), 1)
        self.assertFalse(res.cand_runs[0].ok)
        self.assertEqual(res.cand_runs[0].failure_kind, "exception:RuntimeError")

    def test_resident_capacity_only_zero_disk_vs_matched_disk(self) -> None:
        # resident_capacity_only passes positional "0" (--max-cache-disk 0) and omits --kv-spill.
        cap_cmd = p0.build_native_command(
            "build/splash", "/models/qwen4", "resident_capacity_only"
        )
        self.assertEqual(cap_cmd[5], "0")
        self.assertNotIn("--kv-spill", cap_cmd)

        # Matched-disk arms refuse max_cache_disk_bytes=0.
        with self.assertRaises(ValueError):
            p0.build_native_command(
                "build/splash",
                "/models/qwen4",
                "stock_resident",
                max_cache_disk_bytes=0,
            )

        # verify_status_delta requires memory_plan.budget.kv_spill == null on resident_capacity_only!
        null_plan_status = _golden_status_fixture(
            read=0,
            read_bytes=0,
            disk_read_bytes=0,
            hits=0,
            spilled_pages=0,
            index_pages=0,
            wt_pages=0,
            spill_requests=0,
            kv_spill_plan_null=True,
        )
        non_null_plan_status = _golden_status_fixture(
            read=0,
            read_bytes=0,
            disk_read_bytes=0,
            hits=0,
            spilled_pages=0,
            index_pages=0,
            wt_pages=0,
            spill_requests=0,
            kv_spill_plan_null=False,
        )
        self.assertTrue(
            p0.verify_status_delta(
                null_plan_status,
                null_plan_status,
                mode="resident",
                disk_policy="resident_capacity_only",
            )["valid"]
        )
        self.assertFalse(
            p0.verify_status_delta(
                non_null_plan_status,
                non_null_plan_status,
                mode="resident",
                disk_policy="resident_capacity_only",
            )["valid"]
        )

        # Manifest validates resident_capacity_only with expected_slot_bytes=None.
        manifest = _build_test_manifest(include_res_cap=True)
        self.assertEqual(p0.validate_frozen_manifest(manifest), [])
        self.assertEqual(
            manifest["arms"]["resident_capacity_only"]["disk_policy"],
            "resident_capacity_only",
        )
        self.assertIsNone(
            manifest["arms"]["resident_capacity_only"]["expected_slot_bytes"]
        )

    def test_mini_4x256k_contradiction_free_simultaneous_residency_and_timeouts(
        self,
    ) -> None:
        # 1. Contradictory receipt (4 admitted lanes + shortfall > 0) MUST be rejected!
        contradictory = _valid_mini_receipt(
            shortfall_bytes=2 << 30, admitted_with_nonzero_shortfall=True
        )
        chk = p0.validate_mini_4x256k_receipt(contradictory)
        self.assertFalse(chk["valid"])
        self.assertIn("contradictory", chk["reason"])

        # 2. Queued/serialized lanes (max(engine_start_ns) >= min(engine_done_ns)) rejected!
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(_valid_mini_receipt(serialized=True))[
                "valid"
            ]
        )

        # 3. Peak engine concurrency < 4 rejected!
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(_valid_mini_receipt(peak_concurrency=2))[
                "valid"
            ]
        )

        # 4. Non-quiet environment rejected!
        self.assertFalse(
            p0.validate_mini_4x256k_receipt(
                _valid_mini_receipt(environment_quiet=False)
            )["valid"]
        )

        # 5. Queue timeout (resource_timeout) returns HOLD_INCOMPLETE (never TRIGGER or SKIP)!
        timed_out = _valid_mini_receipt(shortfall_bytes=0)
        timed_out["lanes"][3]["outcome"] = "resource_timeout"
        self.assertFalse(p0.validate_mini_4x256k_receipt(timed_out)["valid"])

        # 6. Exact 1 GiB boundary: == 1 GiB does NOT trigger; 1 GiB + 1 B triggers!
        manifest = _build_test_manifest()
        c128 = p0.evaluate_cell(
            "128k",
            _make_tetrads_for_manifest(manifest["workloads"]["128k"], 300.0, 294.0),
            bootstrap_draws=500,
        )
        c256 = p0.evaluate_cell(
            "256k",
            _make_tetrads_for_manifest(manifest["workloads"]["256k"], 280.0, 275.0),
            bootstrap_draws=500,
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": c128, "256k": c256}, mini_4x256k_receipt=timed_out
            )["verdict"],
            "HOLD_INCOMPLETE",
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": c128, "256k": c256},
                mini_4x256k_receipt=_valid_mini_receipt(shortfall_bytes=1 << 30),
            )["verdict"],
            "INCONCLUSIVE",
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": c128, "256k": c256},
                mini_4x256k_receipt=_valid_mini_receipt(shortfall_bytes=(1 << 30) + 1),
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )

        # 7. Live run_mini_4x256k_live with genuine simultaneous StartEvents & peak concurrency >= 4!
        class Simultaneous4LaneRuntime:
            def __init__(self, command, env):
                self.restart_count = 0
                self._lock = threading.Lock()
                self._status_calls = 0
                self._next_lane = 0
                self._active = 0
                self._completed_spills = 0
                self._start_barrier = threading.Barrier(4)

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                with self._lock:
                    self._status_calls += 1
                    cid = self._status_calls
                    n = self._completed_spills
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
                        b4_batches=b4,
                    ),
                    correlation_id=cid,
                )

            def submit(self, req, *, on_event=None):
                rt = self
                with rt._lock:
                    lane_id = rt._next_lane
                    rt._next_lane += 1

                class ConcurrentCall:
                    def result(self, timeout=None):
                        with rt._lock:
                            rt._active += 1
                        if on_event is not None:
                            on_event(
                                self,
                                wire.StartEvent(
                                    request_id=lane_id + 1,
                                    lane=lane_id,
                                    matched_prompt_tokens=0,
                                ),
                            )
                        # All 4 lanes emit StartEvent BEFORE any lane emits DoneEvent!
                        rt._start_barrier.wait(timeout=5.0)
                        if on_event is not None:
                            on_event(
                                self,
                                wire.TokensEvent(
                                    request_id=lane_id + 1,
                                    sequence_offset=0,
                                    tokens=(1, 2, 3, 4),
                                ),
                            )
                        time.sleep(0.03)
                        with rt._lock:
                            rt._completed_spills += 1
                            rt._active -= 1
                        return wire.DoneEvent(
                            request_id=lane_id + 1,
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

                return ConcurrentCall()

            def close(self):
                pass

        live_receipt = p0.run_mini_4x256k_live(
            Path("/opt/stock/splash"),
            Path("/models/qwen4"),
            p0.STOCK_BASE_COMMIT,
            runtime_factory=Simultaneous4LaneRuntime,
            hardware_model_provider=lambda: "Mac17,16",
            probe_env=lambda: p0.EnvironmentSample(True, "nominal", 3.0, True),
            poll_interval_s=0.01,
        )
        v = p0.validate_mini_4x256k_receipt(live_receipt)
        self.assertTrue(v["valid"], v["reason"])
        self.assertTrue(v["admitted_all_four"])
        self.assertGreaterEqual(live_receipt["engine_peak_concurrency"], 4)

    def test_plan_run_evaluate_end_to_end_and_missing_timing_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_bin, cand_bin, model_dir = _create_fake_artifacts(root)
            manifest_path = root / "manifest.json"

            # 1. `plan` CLI generates a complete manifest passing validate_frozen_manifest()!
            rc = p0.main(
                [
                    "plan",
                    "--stock-binary",
                    str(stock_bin),
                    "--candidate-binary",
                    str(cand_bin),
                    "--model-root",
                    str(model_dir),
                    "--candidate-commit",
                    "26826925aaaa",
                    "--cell-spec",
                    "128k:128:32",
                    "--cell-spec",
                    "256k:256:32",
                    "--workloads",
                    "24",
                    "--include-nvfp4",
                    "--output",
                    str(manifest_path),
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(p0.validate_frozen_manifest(manifest), [])
            self.assertEqual(manifest["machines"], ["Mac17,16", "Mac17,6"])
            self.assertEqual(manifest["required_cells"], ["128k", "256k"])
            self.assertEqual(manifest["bootstrap_draws"], 10_000)

            # 2. Tampering on-disk binary MUST fail verify_on_disk_artifacts before launch!
            orig_bytes = stock_bin.read_bytes()
            stock_bin.write_bytes(b"tampered-binary")
            with self.assertRaises(ValueError):
                p0.verify_on_disk_artifacts(
                    manifest,
                    "stock_resident",
                    stock_bin,
                    model_dir,
                    hardware_model_provider=lambda: "Mac17,6",
                )
            stock_bin.write_bytes(orig_bytes)

            # 3. Full `plan -> run (mocked wire runtime) -> evaluate` round-trip!
            class MockRoundTripRT:
                def __init__(self, command, env):
                    self._cmd = tuple(command)
                    self.restart_count = 0
                    self._spill = "--kv-spill" in self._cmd
                    self._fmt = self._cmd[self._cmd.index("--kv-format") + 1]
                    self._is_cand = Path(self._cmd[0]).resolve() == cand_bin.resolve()
                    self._slot_bytes = (
                        212_992 if (self._fmt == "nvfp4" and self._is_cand) else 360_448
                    )
                    self._calls = 0

                def start(self):
                    pass

                def wait_ready(self, timeout=5.0):
                    return True

                def status(self, timeout=5.0, *, fail_unanswered=False):
                    self._calls += 1
                    after = self._spill and self._calls >= 3
                    return _status_event(
                        _golden_status_fixture(
                            read=40 if after else 0,
                            read_bytes=163_840 if after else 0,
                            disk_read_bytes=200_000 if after else 0,
                            hits=200 if after else 0,
                            spilled_pages=64 if after else 0,
                            index_pages=64 if after else 0,
                            wt_pages=64 if after else 0,
                            spill_requests=1 if after else 0,
                            kv_format=self._fmt,
                            slot_bytes=self._slot_bytes,
                        ),
                        correlation_id=self._calls,
                    )

                def submit(self, req, *, on_event=None):
                    decode_us = 102_000 if self._spill else 100_000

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
                                        tokens=(10, 11, 12, 13),
                                    ),
                                )
                            return wire.DoneEvent(
                                request_id=1,
                                reason=wire.FinishReason.LENGTH,
                                prompt_tokens=len(req.frame.prompt_tokens),
                                completion_tokens=req.frame.logical_max_output_tokens,
                                prefill_micros=200_000,
                                decode_micros=decode_us,
                                wall_micros=200_000 + decode_us,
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

            cells_payload: dict[str, Any] = {}
            for cell in ("128k", "256k"):
                tetrads, meta = p0.run_cell_live(
                    cell_name=cell,
                    workloads=manifest["workloads"][cell],
                    stock_binary=stock_bin,
                    candidate_binary=cand_bin,
                    model_root=model_dir,
                    manifest=manifest,
                    manifest_sha256=manifest["manifest_sha256"],
                    base_arm="stock_resident",
                    cand_arm="stock_forced_spill",
                    base_expected_slot_bytes=360_448,
                    cand_expected_slot_bytes=360_448,
                    runtime_factory=MockRoundTripRT,
                    hardware_model_provider=lambda: "Mac17,6",
                    probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                    poll_interval_s=0.05,
                    verify_artifacts=True,
                )
                self.assertEqual(meta["machine_id"], "Mac17,6")
                self.assertEqual(
                    meta["observed_artifacts"]["stock_resident"]["binary_sha256"],
                    manifest["arms"]["stock_resident"]["binary_sha256"],
                )
                cells_payload[cell] = {
                    "manifest_sha256": manifest["manifest_sha256"],
                    **meta,
                    "tetrads": [dataclasses.asdict(t) for t in tetrads],
                }

            eval_in = root / "eval_input.json"
            eval_out = root / "eval_summary.json"
            eval_in.write_text(
                json.dumps(
                    {
                        "manifest": manifest,
                        "mini_4x256k_receipt": _valid_mini_receipt(shortfall_bytes=0),
                        "cells": cells_payload,
                    }
                ),
                encoding="utf-8",
            )
            rc_eval = p0.main(
                [
                    "evaluate",
                    "--input",
                    str(eval_in),
                    "--output",
                    str(eval_out),
                    "--bootstrap-draws",
                    str(p0.BOOTSTRAP_DRAWS),
                ]
            )
            self.assertEqual(rc_eval, 0)
            summary = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(
                summary["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )

            # 4. Missing required timing cell precedence: a slow cell (upper_95 < 0.95) PLUS a missing
            #    Stage B timing cell MUST return HOLD_INCOMPLETE (NEVER TRIGGER_TRACK_1B)!
            slow_128 = {
                "cell": "128k",
                "verdict": "COMPLETE",
                "n_attempted": 24,
                "n_complete": 24,
                "stage_a": {"classification": "baseline_feasible"},
                "stage_b": {
                    "tokens_per_second_ratio": {
                        "geom_mean_ratio": 0.80,
                        "lower_ci": 0.78,
                        "upper_ci": 0.82,
                        "lower_95_one_sided": 0.785,
                        "upper_95_one_sided": 0.815,
                    }
                },
            }
            missing_timing_256 = {
                "cell": "256k",
                "verdict": "CAPACITY_RESCUE_PASS",
                "n_attempted": 24,
                "n_complete": 24,
                "stage_a": {"classification": "capacity_only_rescue"},
                "stage_b": None,
            }
            gate_hold = p0.evaluate_materiality_gate(
                {"128k": slow_128, "256k": missing_timing_256},
                mini_4x256k_receipt=_valid_mini_receipt(shortfall_bytes=0),
            )
            self.assertEqual(gate_hold["verdict"], "HOLD_INCOMPLETE")
            self.assertFalse(gate_hold["trigger_track_1b"])

    def test_one_sided_95th_gate_nvfp4_spill_vs_spill_and_startup_refusal(self) -> None:
        manifest = _build_test_manifest(include_nvfp4=True)
        valid_mini = _valid_mini_receipt(shortfall_bytes=0)
        fast_128 = p0.evaluate_cell(
            "128k",
            _make_tetrads_for_manifest(manifest["workloads"]["128k"], 300.0, 294.0),
            bootstrap_draws=500,
        )

        # One-sided q=0.95 governs gate even when two-sided upper_ci > 0.95.
        one_sided_trigger = {
            "cell": "256k",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "stage_a": {"classification": "baseline_feasible"},
            "stage_b": {
                "tokens_per_second_ratio": {
                    "geom_mean_ratio": 0.940,
                    "lower_ci": 0.910,
                    "upper_ci": 0.960,
                    "lower_95_one_sided": 0.918,
                    "upper_95_one_sided": 0.9499,
                }
            },
        }
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": one_sided_trigger},
                mini_4x256k_receipt=valid_mini,
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )
        one_sided_bound = json.loads(json.dumps(one_sided_trigger))
        one_sided_bound["stage_b"]["tokens_per_second_ratio"]["upper_95_one_sided"] = (
            0.95
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": one_sided_bound},
                mini_4x256k_receipt=valid_mini,
            )["verdict"],
            "INCONCLUSIVE",
        )

        # Startup MEMORY_BUDGET / DEVICE_MEMORY refusal produces valid receipt; DISK bound re-raises.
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

        class DiskStartupRefusalRT(MemStartupRefusalRT):
            def wait_ready(self, timeout=5.0):
                raise native_runtime.EngineStartFailed(
                    wire.StartFailedEvent(
                        kind=wire.StartFailureKind.MEMORY_BUDGET,
                        bound=wire.ShortfallBound.DISK,
                        required_bytes=80 << 30,
                        budget_bytes=64 << 30,
                        plan_context_tokens=262_144,
                        message=b"disk bound exceeded",
                    )
                )

        with self.assertRaises(native_runtime.EngineStartFailed):
            p0.run_mini_4x256k_live(
                Path("/opt/stock/splash"),
                Path("/models/qwen4"),
                p0.STOCK_BASE_COMMIT,
                runtime_factory=DiskStartupRefusalRT,
                hardware_model_provider=lambda: "Mac17,16",
            )
        ref_r = p0.run_mini_4x256k_live(
            Path("/opt/stock/splash"),
            Path("/models/qwen4"),
            p0.STOCK_BASE_COMMIT,
            runtime_factory=MemStartupRefusalRT,
            hardware_model_provider=lambda: "Mac17,16",
        )
        self.assertTrue(p0.validate_mini_4x256k_receipt(ref_r)["valid"])
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": fast_128}, mini_4x256k_receipt=ref_r
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )

        # Spilling NVFP4 Padded (360,448) vs Spilling NVFP4 Compact v2 (212,992) stays separate from INT8 gate.
        nv_tetrads = _make_tetrads_for_manifest(
            manifest["workloads"]["256k_nvfp4"],
            260.0,
            270.0,
            base_spill=True,
            kv_format="nvfp4",
            base_slot_bytes=360_448,
            cand_slot_bytes=212_992,
        )
        nv_rep = p0.evaluate_cell(
            "256k_nvfp4",
            nv_tetrads,
            base_mode="spill",
            cand_mode="spill",
            base_arm_spec=manifest["arms"]["nvfp4_padded"],
            cand_arm_spec=manifest["arms"]["nvfp4_compact"],
            workload_specs={
                w["workload_id"]: w for w in manifest["workloads"]["256k_nvfp4"]
            },
            bootstrap_draws=500,
        )
        self.assertEqual(nv_rep["verdict"], "COMPLETE")
        self.assertGreater(
            nv_rep["stage_b"]["tokens_per_second_ratio"]["geom_mean_ratio"], 1.03
        )

    def test_probes_fail_closed_private_cleanup_and_status_swapped_build(self) -> None:
        self.assertFalse(p0.parse_pmset_therm("")[0])
        self.assertFalse(p0.parse_pmset_therm("unexpected output")[0])
        self.assertTrue(
            p0.parse_pmset_therm("No thermal warning level has been recorded")[0]
        )
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("", {1})
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("garbage", {1})

        owned = p0.create_owned_scratch_root()
        try:
            with self.assertRaises(ValueError):
                p0.safe_cleanup_owned_path(Path("/tmp"), owned)
            with self.assertRaises(ValueError):
                p0.safe_cleanup_owned_path(Path.home(), owned)
        finally:
            p0.safe_cleanup_owned_path(owned, owned)

        # Swapped build slot_bytes mismatch rejected by verify_status_delta.
        before = _golden_status_fixture(
            read=0,
            read_bytes=0,
            disk_read_bytes=0,
            hits=0,
            spilled_pages=0,
            index_pages=0,
            wt_pages=0,
            spill_requests=0,
            kv_format="nvfp4",
            slot_bytes=212_992,
        )
        after = _golden_status_fixture(
            read=25,
            read_bytes=102_400,
            disk_read_bytes=196_608,
            hits=340,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
            kv_format="nvfp4",
            slot_bytes=212_992,
        )
        self.assertTrue(
            p0.verify_status_delta(
                before,
                after,
                mode="spill",
                expected_kv_format="nvfp4",
                expected_slot_bytes=212_992,
            )["valid"]
        )
        self.assertFalse(
            p0.verify_status_delta(
                before,
                after,
                mode="spill",
                expected_kv_format="nvfp4",
                expected_slot_bytes=360_448,
            )["valid"]
        )
        self.assertFalse(
            p0.verify_status_delta(before, after, mode="resident")["valid"]
        )

        # Mid-arm load spike repeats whole tetrad; Stage A crash never retried.
        probe_count = {"n": 0}

        def slow_arm(arm: str, idx: int) -> p0.RunSample:
            time.sleep(0.03)
            return _resident_run(300.0) if arm == "A" else _spill_run(295.0)

        def mid_spike() -> p0.EnvironmentSample:
            probe_count["n"] += 1
            if probe_count["n"] == 3:
                return p0.EnvironmentSample(True, "nominal", 45.0, False)
            return p0.EnvironmentSample(True, "nominal", 3.0, True)

        res = p0.run_tetrad_with_guard(
            "w00",
            "ABBA",
            slow_arm,
            mid_spike,
            max_repeats=2,
            poll_interval_s=0.01,
            probe_timeout_s=0.2,
        )
        self.assertFalse(res.thermally_inconclusive)
        self.assertEqual(res.repeats, 1)
        self.assertEqual(len(res.attempts), 2)

        # Verify unused os import check stays clean.
        self.assertGreater(os.getpid(), 0)


if __name__ == "__main__":
    unittest.main()
