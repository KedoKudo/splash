import dataclasses
import json
import math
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


def _resident_run(tps: float, *, verify_p99_ms: float = 10.0) -> p0.RunSample:
    return p0.RunSample(
        ok=True,
        tokens_per_second=tps,
        verify_p99_ms=verify_p99_ms,
        prefill_micros=500_000,
        decode_micros=int(round(1024.0 / tps * 1_000_000.0)),
        wall_micros=500_000 + int(round(1024.0 / tps * 1_000_000.0)),
        prompt_tokens_actual=130_048,
        completion_tokens_actual=1024,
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
        kv_format_observed="int8",
        slot_bytes_observed=360_448,
    )


def _spill_run(
    tps: float,
    *,
    verify_p99_ms: float = 10.5,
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
    return p0.RunSample(
        ok=True,
        tokens_per_second=tps,
        verify_p99_ms=verify_p99_ms,
        prefill_micros=500_000,
        decode_micros=int(round(1024.0 / tps * 1_000_000.0)),
        wall_micros=500_000 + int(round(1024.0 / tps * 1_000_000.0)),
        prompt_tokens_actual=130_048,
        completion_tokens_actual=1024,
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


def _make_tetrads(
    n: int,
    base_tps: float,
    cand_tps: float,
    *,
    cell_prefix: str = "",
    base_spill: bool = False,
    kv_format: str = "int8",
    base_slot_bytes: int = 360_448,
    cand_slot_bytes: int = 360_448,
    jitter_scale: float = 0.002,
) -> list[p0.TetradResult]:
    result = []
    for idx in range(n):
        order = "ABBA" if idx % 2 == 0 else "BAAB"
        jitter = 1.0 + ((idx % 5) - 2) * jitter_scale
        b_fn = (
            (lambda r: _spill_run(r, kv_format=kv_format, slot_bytes=base_slot_bytes))
            if base_spill
            else _resident_run
        )
        base_pair = (b_fn(base_tps * jitter), b_fn(base_tps / jitter))
        cand_pair = (
            _spill_run(
                cand_tps * jitter, kv_format=kv_format, slot_bytes=cand_slot_bytes
            ),
            _spill_run(
                cand_tps / jitter, kv_format=kv_format, slot_bytes=cand_slot_bytes
            ),
        )
        wid = f"{cell_prefix}w{idx:02d}"
        result.append(
            p0.TetradResult(
                workload_id=wid,
                order=order,
                base_runs=base_pair,
                cand_runs=cand_pair,
                repeats=0,
                thermally_inconclusive=False,
                attempts=(
                    p0.TetradAttempt(
                        attempt_index=0,
                        quiet=True,
                        probe_errors=(),
                        base_runs=base_pair,
                        cand_runs=cand_pair,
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
    slot_bytes: int = 360_448,
    thermal_state: str = "nominal",
    hard_budget_bytes: int = 48 << 30,
    peak_bytes: int = 32 << 30,
    decode_gap_p99_ms: float = 10.2,
) -> dict[str, Any]:
    """Build a /status JSON object matching dev/tests/engine/status_golden.json paths."""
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
        "kv": {
            "allocated_bytes": 4 << 30,
        },
        "disk": {
            "read_bytes": disk_read_bytes,
        },
        "memory_governor": {
            "limit_bytes": hard_budget_bytes,
        },
        "memory_actual": {
            "peak_bytes": peak_bytes,
        },
        "memory_plan": {
            "budget": {
                "shared_decode_bytes": 256 << 20,
                "shared_prefill_bytes": 256 << 20,
                "kv_spill": {
                    "slot_bytes": slot_bytes,
                },
            }
        },
        "metrics": {
            "decode_gap_ms": {
                "p99": decode_gap_p99_ms,
            }
        },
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
                "spilled_bytes": spilled_pages * slot_bytes,
            },
            "write_through": {
                "pages": wt_pages,
                "bytes": wt_pages * slot_bytes,
            },
            "block_cache": {
                "bytes": 2 << 30,
                "hits": hits,
                "read": read,
                "read_bytes": read_bytes,
                "read_failures": read_failures,
            },
            "history_stream": {
                "staging_bytes": 256 << 20,
            },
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
) -> dict[str, Any]:
    lanes = []
    for idx in range(4):
        start = 100.0 + (idx * 20.0 if serialized else idx * 0.1)
        end = start + (10.0 if serialized else 50.0)
        lanes.append(
            {
                "lane": idx,
                "prompt_tokens": 260_096,
                "max_output_tokens": 2_048,
                "cache_salt": f"lane-{idx}-salt",
                "start_ts": start,
                "end_ts": end,
                "outcome": (
                    "admitted" if shortfall_bytes == 0 else "memory_capacity_admission"
                ),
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
        "machine_id": "Mac17,16",
        "git_commit": p0.STOCK_BASE_COMMIT,
        "kv_spill_mode": "always",
        "verify_rows": "all",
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


def _valid_manifest(
    cells: tuple[str, ...] = ("128k", "256k"),
    *,
    include_nvfp4: bool = False,
) -> dict[str, Any]:
    arms: dict[str, Any] = {
        "stock_resident": {
            "git_commit": p0.STOCK_BASE_COMMIT,
            "binary_sha256": HEX_A,
            "metallib_sha256": HEX_B,
            "model_sha256": HEX_C,
            "draft_sha256": HEX_D,
            "tokenizer_sha256": HEX_E,
            "kv_format": "int8",
            "expected_slot_pitch": 4160,
            "expected_slot_bytes": 360_448,
        },
        "stock_forced_spill": {
            "git_commit": p0.STOCK_BASE_COMMIT,
            "binary_sha256": HEX_A,
            "metallib_sha256": HEX_B,
            "model_sha256": HEX_C,
            "draft_sha256": HEX_D,
            "tokenizer_sha256": HEX_E,
            "kv_format": "int8",
            "expected_slot_pitch": 4160,
            "expected_slot_bytes": 360_448,
        },
    }
    workloads: dict[str, Any] = {
        cell: [
            {
                "workload_id": f"{cell}-w{i:02d}",
                "prompt_tokens": 130_048 if cell == "128k" else 260_096,
                "max_output_tokens": 1_024,
                "order": "ABBA" if i % 2 == 0 else "BAAB",
            }
            for i in range(24)
        ]
        for cell in cells
    }
    if include_nvfp4:
        arms["nvfp4_padded"] = {
            "git_commit": p0.STOCK_BASE_COMMIT,
            "binary_sha256": HEX_A,
            "metallib_sha256": HEX_B,
            "model_sha256": HEX_C,
            "draft_sha256": HEX_D,
            "tokenizer_sha256": HEX_E,
            "kv_format": "nvfp4",
            "expected_slot_pitch": 4096,
            "expected_slot_bytes": 360_448,
        }
        arms["nvfp4_compact"] = {
            "git_commit": "f568fd441234",
            "binary_sha256": HEX_B,
            "metallib_sha256": HEX_B,
            "model_sha256": HEX_C,
            "draft_sha256": HEX_D,
            "tokenizer_sha256": HEX_E,
            "kv_format": "nvfp4",
            "expected_slot_pitch": 2304,
            "expected_slot_bytes": 212_992,
        }
        workloads["256k_nvfp4"] = [
            {
                "workload_id": f"256k_nvfp4-w{i:02d}",
                "prompt_tokens": 260_096,
                "max_output_tokens": 1_024,
                "order": "ABBA" if i % 2 == 0 else "BAAB",
            }
            for i in range(24)
        ]
    body = {
        "required_cells": list(cells),
        "bootstrap_draws": p0.BOOTSTRAP_DRAWS,
        "arms": arms,
        "workloads": workloads,
    }
    body["manifest_sha256"] = p0.canonical_manifest_sha256(body)
    return body


class Phase0KvSpillTests(unittest.TestCase):
    def test_native_cli_budget_and_private_cleanup(self) -> None:
        res_cmd = p0.build_native_command(
            "build/splash", "/models/qwen4", "stock_resident"
        )
        self.assertEqual(res_cmd[1], "serve-native")
        self.assertNotIn("--kv-spill", res_cmd)
        self.assertEqual(res_cmd[res_cmd.index("--verify-rows") + 1], "all")
        self.assertEqual(res_cmd[res_cmd.index("--kv-format") + 1], "int8")

        spill_cmd = p0.build_native_command(
            "build/splash",
            "/models/qwen4",
            "nvfp4_compact",
            cache_dir="/tmp/splash-phase0-x/cache",
        )
        self.assertEqual(spill_cmd[spill_cmd.index("--kv-spill") + 1], "always")
        self.assertEqual(spill_cmd[spill_cmd.index("--kv-format") + 1], "nvfp4")
        self.assertEqual(spill_cmd[spill_cmd.index("--persistent-cache") + 1], "on")

        with self.assertRaises(ValueError):
            p0.validate_workload_budget(True, 100)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            p0.validate_workload_budget(1_048_576, 1)

        owned = p0.create_owned_scratch_root()
        try:
            child = owned / "run-1"
            child.mkdir()
            (child / "data.bin").write_bytes(b"ok")
            self.assertTrue(p0.safe_cleanup_owned_path(child, owned))
            self.assertFalse(child.exists())
            with self.assertRaises(ValueError):
                p0.safe_cleanup_owned_path(Path("/tmp"), owned)
            with self.assertRaises(ValueError):
                p0.safe_cleanup_owned_path(Path.home(), owned)
        finally:
            p0.safe_cleanup_owned_path(owned, owned)

    def test_real_status_json_event_and_golden_status_paths(self) -> None:
        before_doc = _golden_status_fixture(
            read=10,
            read_bytes=40_960,
            disk_read_bytes=65_536,
            hits=100,
            spilled_pages=0,
            index_pages=0,
            wt_pages=0,
            spill_requests=0,
            slot_bytes=212_992,
            kv_format="nvfp4",
        )
        after_doc = _golden_status_fixture(
            read=25,
            read_bytes=102_400,
            disk_read_bytes=196_608,
            hits=340,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
            slot_bytes=212_992,
            kv_format="nvfp4",
        )

        # Decode real server.protocol.StatusJsonEvent (.json bytes!).
        decoded_before = p0.decode_status_event(_status_event(before_doc))
        decoded_after = p0.decode_status_event(_status_event(after_doc))
        self.assertEqual(decoded_after["identity"]["cache"]["build_id"], "test-build")
        with self.assertRaises(RuntimeError):
            p0.decode_status_event({"not": "a StatusJsonEvent"})

        ok = p0.verify_status_delta(
            decoded_before,
            decoded_after,
            mode="spill",
            before_instance_id="test-build:gen0",
            after_instance_id="test-build:gen0",
            expected_kv_format="nvfp4",
            expected_model_sha256=HEX_C,
            expected_layout_sha256=HEX_E,
            expected_slot_bytes=212_992,
        )
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["read_delta"], 15)
        self.assertEqual(ok["logical_read_bytes_delta"], 61_440)
        self.assertEqual(ok["disk_read_bytes_delta"], 131_072)
        self.assertEqual(ok["hits_delta"], 240)
        self.assertEqual(ok["slot_bytes_observed"], 212_992)

        # Swapped build (expected 212,992 compact vs observed 360,448 padded) MUST fail!
        swapped = p0.verify_status_delta(
            decoded_before,
            decoded_after,
            mode="spill",
            expected_kv_format="nvfp4",
            expected_slot_bytes=360_448,
        )
        self.assertFalse(swapped["valid"])
        self.assertIn("slot_bytes", swapped["reason"])

        # Warm-only hits with read_delta == 0 MUST fail on spill mode.
        warm_only = _golden_status_fixture(
            read=10,
            read_bytes=40_960,
            hits=900,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
            kv_format="nvfp4",
            slot_bytes=212_992,
        )
        self.assertFalse(
            p0.verify_status_delta(decoded_before, warm_only, mode="spill")["valid"]
        )

        # Read failure delta > 0, negative delta, instance restart, and hidden resident spill MUST fail.
        with_err = _golden_status_fixture(
            read=25,
            read_bytes=102_400,
            hits=340,
            read_failures=1,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
            kv_format="nvfp4",
            slot_bytes=212_992,
        )
        self.assertFalse(
            p0.verify_status_delta(decoded_before, with_err, mode="spill")["valid"]
        )
        self.assertFalse(
            p0.verify_status_delta(
                decoded_before,
                decoded_after,
                mode="spill",
                before_instance_id="test-build:gen0",
                after_instance_id="test-build:gen1",
            )["valid"]
        )
        self.assertFalse(
            p0.verify_status_delta(decoded_before, decoded_after, mode="resident")[
                "valid"
            ]
        )
        self.assertTrue(
            p0.verify_status_delta(decoded_before, decoded_before, mode="resident")[
                "valid"
            ]
        )

    def test_pure_decode_micros_frozen_prompts_eos_rejection_and_teardown(self) -> None:
        # 1. Failed readiness in __enter__ MUST close runtime and kill/reap orphan child.
        state = {"closed": False, "killed": False, "waited": False, "tmpdir": ""}

        class OrphanProc:
            pid = 99999

            def poll(self):
                return None if not state["killed"] else -9

            def kill(self):
                state["killed"] = True

            def wait(self, timeout=None):
                state["waited"] = True
                return -9

        class FailingStartRuntime:
            def __init__(self, command, env):
                state["tmpdir"] = env.get("TMPDIR", "")
                self._process = OrphanProc()
                self.restart_count = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return False

            def close(self):
                state["closed"] = True

        scratch = p0.create_owned_scratch_root()
        try:
            with self.assertRaises(RuntimeError):
                with p0.NativeSession(
                    ["/opt/splash", "serve-native"],
                    owned_scratch_root=scratch,
                    runtime_factory=FailingStartRuntime,
                ):
                    pass
            self.assertTrue(state["closed"])
            self.assertTrue(state["killed"])
            self.assertTrue(state["waited"])
            self.assertTrue(Path(state["tmpdir"]).is_relative_to(scratch))

            # 2. Equal decode_micros with 10x unequal prefill_micros MUST produce identical TPS;
            #    premature STOP / EOS, bounded=True, and TimeoutError (with call.cancel()) MUST fail.
            seen_prompts: list[tuple[int, ...]] = []
            seen_salts: list[int] = []
            cancelled = {"called": False}

            def _make_runtime(
                prefill_us: int,
                decode_us: int,
                *,
                reason: wire.FinishReason = wire.FinishReason.LENGTH,
                completion: int = 32,
                bounded: bool = False,
                timeout_call: bool = False,
                request_error: native_runtime.RequestFailed | None = None,
            ):
                class WireCall:
                    def result(self, timeout=None):
                        if timeout_call:
                            raise TimeoutError("stalled")
                        if request_error is not None:
                            raise request_error
                        return wire.DoneEvent(
                            request_id=1,
                            reason=reason,
                            prompt_tokens=128,
                            completion_tokens=completion,
                            prefill_micros=prefill_us,
                            decode_micros=decode_us,
                            wall_micros=prefill_us + decode_us,
                            option_logits=(),
                            deduplicated_tokens=0,
                            drafted_tokens=24,
                            accepted_draft_tokens=18,
                            draft_cycles=4,
                            bounded=bounded,
                        )

                    def cancel(self):
                        cancelled["called"] = True
                        return True

                class WireRuntime:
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
                                kv_format="int8",
                                slot_bytes=360_448,
                            ),
                            correlation_id=self._calls,
                        )

                    def submit(self, req):
                        seen_prompts.append(tuple(req.frame.prompt_tokens))
                        seen_salts.append(req.frame.cache_salt)
                        return WireCall()

                    def close(self):
                        pass

                return WireRuntime

            tokens = p0.frozen_prompt_tokens(128, prompt_seed=77)
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(100_000, 100_000),
            ) as s1:
                r1 = s1.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="s1",
                    expected_kv_format="int8",
                )
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(1_000_000, 100_000),
            ) as s2:
                r2 = s2.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="s2",
                    expected_kv_format="int8",
                )
            self.assertTrue(r1.ok and r2.ok)
            self.assertAlmostEqual(r1.tokens_per_second, 320.0, places=6)
            self.assertEqual(r1.tokens_per_second, r2.tokens_per_second)
            self.assertEqual(seen_prompts[0], seen_prompts[1])
            self.assertNotEqual(seen_salts[0], seen_salts[1])

            # Premature STOP/EOS rejected.
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(
                    100_000, 50_000, reason=wire.FinishReason.STOP, completion=12
                ),
            ) as s_eos:
                r_eos = s_eos.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="eos",
                    expected_kv_format="int8",
                )
            self.assertFalse(r_eos.ok)
            self.assertIn("premature_finish_stop", r_eos.failure_kind or "")

            # Context-clipped bounded=True rejected.
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(100_000, 50_000, bounded=True),
            ) as s_bnd:
                r_bnd = s_bnd.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="bnd",
                    expected_kv_format="int8",
                )
            self.assertFalse(r_bnd.ok)
            self.assertEqual(r_bnd.failure_kind, "context_clipped")

            # TimeoutError triggers explicit call.cancel().
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(100_000, 50_000, timeout_call=True),
            ) as s_to:
                r_to = s_to.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="to",
                    expected_kv_format="int8",
                )
            self.assertFalse(r_to.ok)
            self.assertEqual(r_to.failure_kind, "timeout")
            self.assertTrue(cancelled["called"])

            # CapacityLimit.MEMORY vs CapacityLimit.DISK_QUOTA classification.
            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(
                    0,
                    0,
                    request_error=native_runtime.RequestFailed(
                        1,
                        b"capacity_exhausted",
                        b"memory governor limit",
                        capacity_limit=wire.CapacityLimit.MEMORY,
                    ),
                ),
            ) as s_mem:
                r_mem = s_mem.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="mem",
                    expected_kv_format="int8",
                )
            self.assertFalse(r_mem.ok)
            self.assertEqual(r_mem.failure_kind, "memory_capacity_admission")
            self.assertTrue(r_mem.memory_capacity_receipt_verified)

            with p0.NativeSession(
                ["/opt/splash", "serve-native"],
                owned_scratch_root=scratch,
                runtime_factory=_make_runtime(
                    0,
                    0,
                    request_error=native_runtime.RequestFailed(
                        1,
                        b"capacity_exhausted",
                        b"disk quota exceeded",
                        capacity_limit=wire.CapacityLimit.DISK_QUOTA,
                    ),
                ),
            ) as s_dq:
                r_dq = s_dq.run_generation(
                    tokens,
                    32,
                    mode="resident",
                    cache_salt="dq",
                    expected_kv_format="int8",
                )
            self.assertFalse(r_dq.ok)
            self.assertFalse(r_dq.memory_capacity_receipt_verified)
        finally:
            p0.safe_cleanup_owned_path(scratch, scratch)

    def test_spilling_nvfp4_a_vs_spilling_nvfp4_b_live_and_atomic_ledger(self) -> None:
        recorded_commands: list[tuple[str, ...]] = []
        seen_prompts: list[tuple[int, ...]] = []
        seen_salts: list[int] = []

        class Nvfp4WireCall:
            def __init__(self, prompt_len: int, completion: int, decode_us: int):
                self._p = prompt_len
                self._c = completion
                self._d = decode_us

            def result(self, timeout=None):
                return wire.DoneEvent(
                    request_id=1,
                    reason=wire.FinishReason.LENGTH,
                    prompt_tokens=self._p,
                    completion_tokens=self._c,
                    prefill_micros=400_000,
                    decode_micros=self._d,
                    wall_micros=400_000 + self._d,
                    option_logits=(),
                    deduplicated_tokens=0,
                    drafted_tokens=20,
                    accepted_draft_tokens=16,
                    draft_cycles=4,
                    bounded=False,
                )

            def cancel(self):
                return True

        class Nvfp4WireRuntime:
            def __init__(self, command, env):
                self._command = tuple(command)
                recorded_commands.append(self._command)
                self.restart_count = 0
                self._is_compact = self._command[0] == "/opt/cand/splash"
                self._slot_bytes = 212_992 if self._is_compact else 360_448
                self._calls = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                self._calls += 1
                if self._calls >= 3:
                    return _status_event(
                        _golden_status_fixture(
                            read=42,
                            read_bytes=163_840,
                            disk_read_bytes=212_992 if self._is_compact else 360_448,
                            hits=200,
                            spilled_pages=64,
                            index_pages=64,
                            wt_pages=64,
                            spill_requests=1,
                            kv_format="nvfp4",
                            slot_bytes=self._slot_bytes,
                        ),
                        correlation_id=self._calls,
                    )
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
                        kv_format="nvfp4",
                        slot_bytes=self._slot_bytes,
                    ),
                    correlation_id=self._calls,
                )

            def submit(self, req):
                seen_prompts.append(tuple(req.frame.prompt_tokens))
                seen_salts.append(req.frame.cache_salt)
                decode_us = 100_000 if self._is_compact else 110_000
                return Nvfp4WireCall(
                    len(req.frame.prompt_tokens),
                    req.frame.logical_max_output_tokens,
                    decode_us,
                )

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.json"
            tetrads = p0.run_cell_live(
                cell_name="256k_nvfp4",
                workloads=[
                    {
                        "workload_id": "256k_nvfp4-w00",
                        "prompt_tokens": 128,
                        "max_output_tokens": 32,
                        "order": "ABBA",
                        "prompt_seed": 42,
                    }
                ],
                stock_binary=Path("/opt/stock/splash"),
                candidate_binary=Path("/opt/cand/splash"),
                model_root=Path("/models/qwen4"),
                manifest_sha256=HEX_A,
                base_arm="nvfp4_padded",
                cand_arm="nvfp4_compact",
                base_expected_slot_bytes=360_448,
                cand_expected_slot_bytes=212_992,
                expected_model_sha256=HEX_C,
                runtime_factory=Nvfp4WireRuntime,
                probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
                poll_interval_s=0.05,
                ledger_path=ledger_path,
            )
            self.assertEqual(len(tetrads), 1)
            self.assertEqual(len(recorded_commands), 4)
            # ABBA: slots 0 & 3 stock padded; slots 1 & 2 candidate compact.
            self.assertEqual(recorded_commands[0][0], "/opt/stock/splash")
            self.assertEqual(recorded_commands[1][0], "/opt/cand/splash")
            self.assertEqual(recorded_commands[2][0], "/opt/cand/splash")
            self.assertEqual(recorded_commands[3][0], "/opt/stock/splash")
            # Identical frozen prompts across all 4 runs, 4 distinct cache salts!
            self.assertEqual(len(set(seen_prompts)), 1)
            self.assertEqual(len(set(seen_salts)), 4)
            # Both base (padded) and cand (compact) succeeded with cold spill reads!
            self.assertTrue(tetrads[0].base_runs[0].ok and tetrads[0].cand_runs[0].ok)
            self.assertGreater(tetrads[0].base_runs[0].spill_read_delta, 0)
            self.assertGreater(tetrads[0].cand_runs[0].spill_read_delta, 0)
            # Evaluate spill-vs-spill cell cleanly (never triggers resident_hidden_spill).
            rep = p0.evaluate_cell(
                "256k_nvfp4",
                tetrads,
                min_tetrads=1,
                base_mode="spill",
                cand_mode="spill",
                bootstrap_draws=200,
            )
            self.assertEqual(rep["verdict"], "COMPLETE")
            self.assertGreater(
                rep["stage_b"]["tokens_per_second_ratio"]["geom_mean_ratio"], 1.05
            )
            # Attempt ledger persisted atomically.
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(ledger["manifest_sha256"], HEX_A)
            self.assertEqual(ledger["base_mode"], "spill")
            self.assertEqual(ledger["cand_mode"], "spill")
            self.assertEqual(len(ledger["attempts_by_workload"]["256k_nvfp4-w00"]), 1)

    def test_one_sided_95th_gate_memory_only_rescue_and_exact_1gib_boundary(
        self,
    ) -> None:
        valid_mini = _valid_mini_receipt(shortfall_bytes=0)
        fast_128 = p0.evaluate_cell(
            "128k", _make_tetrads(24, 300.0, 294.0), bootstrap_draws=1000
        )
        fast_256 = p0.evaluate_cell(
            "256k", _make_tetrads(24, 280.0, 275.0), bootstrap_draws=1000
        )

        # 1. Clean pass -> SKIP_TRACK_1B_GO_PHASE_2.
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": fast_256}, mini_4x256k_receipt=valid_mini
            )["verdict"],
            "SKIP_TRACK_1B_GO_PHASE_2",
        )

        # 2. Exact one-sided 95th percentile (q=0.95) governs gate, NOT two-sided upper_ci (q=0.975)!
        #    Here upper_ci = 0.960 > 0.95, yet upper_95_one_sided = 0.9499 < 0.95 -> MUST TRIGGER_TRACK_1B!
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

        # Exact boundary upper_95_one_sided == 0.9500 with lower_95_one_sided < 0.95 -> INCONCLUSIVE.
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

        # 3. Missing Stage B timing on a required cell (e.g. CAPACITY_RESCUE_PASS with stage_b=None)
        #    MUST return HOLD_INCOMPLETE (NEVER SKIP_TRACK_1B_GO_PHASE_2)!
        rescue_256 = {
            "cell": "256k",
            "verdict": "CAPACITY_RESCUE_PASS",
            "n_attempted": 24,
            "n_complete": 24,
            "stage_a": {"classification": "capacity_only_rescue"},
            "stage_b": None,
        }
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": rescue_256}, mini_4x256k_receipt=valid_mini
            )["verdict"],
            "HOLD_INCOMPLETE",
        )

        # 4. Exact 1.0 GiB byte boundary on verified 4x256K mini shortfall:
        #    shortfall == 1 << 30 (exact 1.0 GiB) does NOT trigger; (1 << 30) + 1 TRIGGERS!
        exact_1gib = _valid_mini_receipt(shortfall_bytes=1 << 30)
        res_1gib = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256}, mini_4x256k_receipt=exact_1gib
        )
        self.assertNotEqual(res_1gib["verdict"], "TRIGGER_TRACK_1B")
        self.assertEqual(res_1gib["verdict"], "INCONCLUSIVE")

        over_1gib = _valid_mini_receipt(shortfall_bytes=(1 << 30) + 1)
        res_over = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256}, mini_4x256k_receipt=over_1gib
        )
        self.assertEqual(res_over["verdict"], "TRIGGER_TRACK_1B")
        self.assertTrue(res_over["trigger_track_1b"])

        # 5. Only verified MEMORY capacity failures qualify for Capacity-Only Rescue;
        #    disk quota / write budget / generic errors MUST be BLOCKED_BASELINE_FAULT!
        for fault_kind in ("kv_disk_quota", "kv_write_budget", "capacity_exhausted"):
            bad_t = _make_tetrads(24, 300.0, 280.0)
            b0 = p0.RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind=fault_kind,
                memory_capacity_receipt_verified=False,
            )
            bad_t[0] = p0.TetradResult(
                workload_id="w00",
                order="ABBA",
                base_runs=(b0, _resident_run(300.0)),
                cand_runs=bad_t[0].cand_runs,
                attempts=(
                    p0.TetradAttempt(
                        0, True, (), (b0, _resident_run(300.0)), bad_t[0].cand_runs
                    ),
                ),
            )
            self.assertEqual(
                p0.evaluate_cell("512k", bad_t, bootstrap_draws=200)["verdict"],
                "BLOCKED_BASELINE_FAULT",
            )

        # Verified MEMORY capacity failure -> CAPACITY_RESCUE_PASS without ln(0).
        good_cap = _make_tetrads(24, 300.0, 250.0)
        m0 = p0.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="memory_capacity_admission",
            memory_capacity_receipt_verified=True,
        )
        m1 = p0.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="oom",
            memory_capacity_receipt_verified=True,
        )
        good_cap[0] = p0.TetradResult(
            workload_id="w00",
            order="ABBA",
            base_runs=(m0, m1),
            cand_runs=good_cap[0].cand_runs,
            attempts=(p0.TetradAttempt(0, True, (), (m0, m1), good_cap[0].cand_runs),),
        )
        self.assertEqual(
            p0.evaluate_cell("512k", good_cap, bootstrap_draws=200)["verdict"],
            "CAPACITY_RESCUE_PASS",
        )

    def test_mini_4x256k_live_producer_to_consumer_and_startup_refusal(self) -> None:
        # 1. Normal concurrent 4-lane run produces a real receipt accepted by validate_mini_4x256k_receipt.
        import threading

        class ConcurrentMiniRuntime:
            def __init__(self, command, env):
                self.restart_count = 0
                self._lock = threading.Lock()
                self._status_calls = 0
                self._completed_spills = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                return True

            def status(self, timeout=5.0, *, fail_unanswered=False):
                with self._lock:
                    self._status_calls += 1
                    cid = self._status_calls
                    n = self._completed_spills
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
                    ),
                    correlation_id=cid,
                )

            def submit(self, req):
                runtime_self = self

                class SlowCall:
                    def result(self, timeout=None):
                        time.sleep(0.03)
                        with runtime_self._lock:
                            runtime_self._completed_spills += 1
                        return wire.DoneEvent(
                            request_id=1,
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

                return SlowCall()

            def close(self):
                pass

        receipt = p0.run_mini_4x256k_live(
            Path("/opt/stock/splash"),
            Path("/models/qwen4"),
            p0.STOCK_BASE_COMMIT,
            prompt_tokens=260_096,
            max_output_tokens=2_048,
            runtime_factory=ConcurrentMiniRuntime,
            hardware_model_provider=lambda: "Mac17,16",
        )
        checked = p0.validate_mini_4x256k_receipt(receipt)
        self.assertTrue(checked["valid"], checked["reason"])
        self.assertTrue(checked["admitted_all_four"])
        self.assertEqual(checked["verified_shortfall_bytes"], 0)

        # Non-Mac17,16 hardware MUST fail closed.
        with self.assertRaises(RuntimeError):
            p0.run_mini_4x256k_live(
                Path("/opt/stock/splash"),
                Path("/models/qwen4"),
                p0.STOCK_BASE_COMMIT,
                runtime_factory=ConcurrentMiniRuntime,
                hardware_model_provider=lambda: "Mac17,6",
            )

        # 2. Startup EngineStartFailed MEMORY_BUDGET/DEVICE_MEMORY shortfall (> 1 GiB) produces a
        #    valid startup refusal receipt that triggers Track 1B; DISK bound re-raises instead!
        class StartupRefusalRuntime:
            def __init__(self, command, env):
                self.restart_count = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                evt = wire.StartFailedEvent(
                    kind=wire.StartFailureKind.MEMORY_BUDGET,
                    bound=wire.ShortfallBound.DEVICE_MEMORY,
                    required_bytes=52 << 30,
                    budget_bytes=48 << 30,
                    plan_context_tokens=262_144,
                    message=b"4x256K exceeds Mac mini 64GB memory budget",
                )
                raise native_runtime.EngineStartFailed(evt)

            def close(self):
                pass

        class DiskRefusalRuntime:
            def __init__(self, command, env):
                self.restart_count = 0

            def start(self):
                pass

            def wait_ready(self, timeout=5.0):
                evt = wire.StartFailedEvent(
                    kind=wire.StartFailureKind.MEMORY_BUDGET,
                    bound=wire.ShortfallBound.DISK,
                    required_bytes=80 << 30,
                    budget_bytes=64 << 30,
                    plan_context_tokens=262_144,
                    message=b"disk cache bound exceeded",
                )
                raise native_runtime.EngineStartFailed(evt)

            def close(self):
                pass

        with self.assertRaises(native_runtime.EngineStartFailed):
            p0.run_mini_4x256k_live(
                Path("/opt/stock/splash"),
                Path("/models/qwen4"),
                p0.STOCK_BASE_COMMIT,
                runtime_factory=DiskRefusalRuntime,
                hardware_model_provider=lambda: "Mac17,16",
            )

        refusal_receipt = p0.run_mini_4x256k_live(
            Path("/opt/stock/splash"),
            Path("/models/qwen4"),
            p0.STOCK_BASE_COMMIT,
            runtime_factory=StartupRefusalRuntime,
            hardware_model_provider=lambda: "Mac17,16",
        )
        refusal_check = p0.validate_mini_4x256k_receipt(refusal_receipt)
        self.assertTrue(refusal_check["valid"], refusal_check["reason"])
        self.assertFalse(refusal_check["admitted_all_four"])
        self.assertEqual(refusal_check["verified_shortfall_bytes"], 4 << 30)

        fast_128 = p0.evaluate_cell(
            "128k", _make_tetrads(24, 300.0, 294.0), bootstrap_draws=500
        )
        fast_256 = p0.evaluate_cell(
            "256k", _make_tetrads(24, 280.0, 275.0), bootstrap_draws=500
        )
        gate = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256}, mini_4x256k_receipt=refusal_receipt
        )
        self.assertEqual(gate["verdict"], "TRIGGER_TRACK_1B")

        # Tampered shortfall_bytes != max(0, required_bytes - hard_budget_bytes) rejected.
        tampered_mini = json.loads(json.dumps(receipt))
        tampered_mini["memory_ledger"]["shortfall_bytes"] = 12345
        self.assertFalse(p0.validate_mini_4x256k_receipt(tampered_mini)["valid"])

    def test_cryptographic_manifest_binding_and_ledger_tamper_rejection(self) -> None:
        manifest = _valid_manifest(include_nvfp4=True)
        msha = manifest["manifest_sha256"]

        def _serialize_tetrads(tetrads: list[p0.TetradResult]) -> list[dict[str, Any]]:
            return [dataclasses.asdict(t) for t in tetrads]

        base_payload = {
            "manifest": manifest,
            "mini_4x256k_receipt": _valid_mini_receipt(shortfall_bytes=0),
            "cells": {
                "128k": {
                    "manifest_sha256": msha,
                    "base_mode": "resident",
                    "cand_mode": "spill",
                    "tetrads": _serialize_tetrads(
                        _make_tetrads(24, 300.0, 294.0, cell_prefix="128k-")
                    ),
                },
                "256k": {
                    "manifest_sha256": msha,
                    "base_mode": "resident",
                    "cand_mode": "spill",
                    "tetrads": _serialize_tetrads(
                        _make_tetrads(24, 280.0, 275.0, cell_prefix="256k-")
                    ),
                },
            },
            "nvfp4_cells": {
                "256k_nvfp4": {
                    "manifest_sha256": msha,
                    "base_mode": "spill",
                    "cand_mode": "spill",
                    "tetrads": _serialize_tetrads(
                        _make_tetrads(
                            24,
                            260.0,
                            268.0,
                            cell_prefix="256k_nvfp4-",
                            base_spill=True,
                            kv_format="nvfp4",
                            base_slot_bytes=360_448,
                            cand_slot_bytes=212_992,
                        )
                    ),
                }
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Valid bound payload evaluates cleanly with NVFP4 spill-vs-spill kept separate.
            good_in = Path(tmp) / "good.json"
            good_out = Path(tmp) / "good_out.json"
            good_in.write_text(json.dumps(base_payload), encoding="utf-8")
            rc = p0.main(
                [
                    "evaluate",
                    "--input",
                    str(good_in),
                    "--output",
                    str(good_out),
                    "--bootstrap-draws",
                    str(p0.BOOTSTRAP_DRAWS),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(good_out.read_text(encoding="utf-8"))
            self.assertEqual(
                summary["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )
            self.assertEqual(
                summary["nvfp4_comparison"]["256k_nvfp4"]["verdict"], "COMPLETE"
            )
            self.assertTrue(
                math.isfinite(
                    summary["nvfp4_comparison"]["256k_nvfp4"][
                        "tokens_per_second_ratio"
                    ]["geom_mean_ratio"]
                )
            )

            # 2. Mismatched cell manifest_sha256 -> HOLD_INCOMPLETE.
            bad_sha = json.loads(json.dumps(base_payload))
            bad_sha["cells"]["128k"]["manifest_sha256"] = HEX_D
            bad_sha_path = Path(tmp) / "bad_sha.json"
            bad_sha_path.write_text(json.dumps(bad_sha), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(bad_sha_path, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

            # 3. Reordered / tampered workload order diverging from manifest -> HOLD_INCOMPLETE.
            bad_order = json.loads(json.dumps(base_payload))
            bad_order["cells"]["128k"]["tetrads"][0]["order"] = "BAAB"
            bad_order_path = Path(tmp) / "bad_order.json"
            bad_order_path.write_text(json.dumps(bad_order), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(bad_order_path, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

            # 4. Altered top-level final diverging from attempts[-1] -> HOLD_INCOMPLETE.
            tampered_final = json.loads(json.dumps(base_payload))
            tampered_final["cells"]["256k"]["tetrads"][0]["cand_runs"][0][
                "tokens_per_second"
            ] = 999.0
            tampered_path = Path(tmp) / "tampered.json"
            tampered_path.write_text(json.dumps(tampered_final), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(tampered_path, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "HOLD_INCOMPLETE",
            )

            # 5. Non-quiet final attempt even if thermally_inconclusive=False -> THERMALLY_INCONCLUSIVE.
            noisy_final = json.loads(json.dumps(base_payload))
            noisy_final["cells"]["256k"]["tetrads"][0]["attempts"][-1]["quiet"] = False
            noisy_path = Path(tmp) / "noisy.json"
            noisy_path.write_text(json.dumps(noisy_final), encoding="utf-8")
            self.assertEqual(
                p0.evaluate_json_file(noisy_path, bootstrap_draws=500)[
                    "materiality_gate"
                ]["verdict"],
                "THERMALLY_INCONCLUSIVE",
            )

    def test_probes_fail_closed_and_crash_is_never_masked_by_retry(self) -> None:
        self.assertFalse(p0.parse_pmset_therm("")[0])
        self.assertFalse(p0.parse_pmset_therm("unexpected output")[0])
        self.assertTrue(
            p0.parse_pmset_therm("No thermal warning level has been recorded")[0]
        )
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("", {1})
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("garbage line", {1})

        # Mid-arm load spike triggers whole-tetrad repeat.
        probe_count = {"n": 0}

        def slow_arm(arm: str, idx: int) -> p0.RunSample:
            time.sleep(0.03)
            return _resident_run(300.0) if arm == "A" else _spill_run(295.0)

        def mid_spike_probe() -> p0.EnvironmentSample:
            probe_count["n"] += 1
            if probe_count["n"] == 3:
                return p0.EnvironmentSample(True, "nominal", 45.0, False)
            return p0.EnvironmentSample(True, "nominal", 3.0, True)

        res = p0.run_tetrad_with_guard(
            "w00",
            "ABBA",
            slow_arm,
            mid_spike_probe,
            max_repeats=2,
            poll_interval_s=0.01,
        )
        self.assertFalse(res.thermally_inconclusive)
        self.assertEqual(res.repeats, 1)
        self.assertEqual(len(res.attempts), 2)

        # Stage A crash MUST NOT be retried/masked even when environment is hot.
        calls = {"n": 0}

        def crashing_arm(arm: str, idx: int) -> p0.RunSample:
            calls["n"] += 1
            if arm == "A" and calls["n"] == 1:
                return p0.RunSample(
                    ok=False, tokens_per_second=0.0, failure_kind="crash"
                )
            return _resident_run(300.0) if arm == "A" else _spill_run(295.0)

        crashed = p0.run_tetrad_with_guard(
            "w01",
            "ABBA",
            crashing_arm,
            lambda: p0.EnvironmentSample(False, "serious", 50.0, False),
            max_repeats=2,
            poll_interval_s=0.05,
        )
        self.assertEqual(len(crashed.attempts), 1)
        self.assertEqual(crashed.repeats, 0)
        self.assertFalse(crashed.thermally_inconclusive)


if __name__ == "__main__":
    unittest.main()
