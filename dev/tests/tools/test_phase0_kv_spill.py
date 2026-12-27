import json
import math
import tempfile
import time
import unittest
from pathlib import Path

from dev.benchmarks import phase0_kv_spill as p0

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64


def _resident_run(tps: float, *, verify_p99_ms: float = 10.0) -> p0.RunSample:
    return p0.RunSample(
        ok=True,
        tokens_per_second=tps,
        verify_p99_ms=verify_p99_ms,
        spill_read_delta=0,
        spill_read_bytes_delta=0,
        spill_hits_delta=0,
        spill_read_failures_delta=0,
        spilled_pages=0,
        index_pages=0,
        write_through_pages_delta=0,
        spill_requests_delta=0,
        converted_requests_delta=0,
        verify_rows_observed="all",
        kv_format_observed="int8",
    )


def _spill_run(
    tps: float,
    *,
    verify_p99_ms: float = 10.5,
    cold_reads: int = 64,
    cold_read_bytes: int = 262_144,
    syscall_read_bytes: int = 327_680,
    warm_hits: int = 512,
    spilled_pages: int = 1024,
    index_pages: int = 1024,
    metal_gib: float = 28.0,
) -> p0.RunSample:
    return p0.RunSample(
        ok=True,
        tokens_per_second=tps,
        verify_p99_ms=verify_p99_ms,
        spill_read_delta=cold_reads,
        spill_read_bytes_delta=cold_read_bytes,
        spill_hits_delta=warm_hits,
        spill_read_failures_delta=0,
        spilled_pages=spilled_pages,
        index_pages=index_pages,
        write_through_pages_delta=spilled_pages,
        spill_requests_delta=1,
        converted_requests_delta=0,
        syscall_read_bytes_delta=syscall_read_bytes,
        metal_gib=metal_gib,
        verify_rows_observed="all",
        kv_format_observed="int8",
    )


def _make_tetrads(
    n: int,
    base_tps: float,
    cand_tps: float,
    *,
    jitter_scale: float = 0.002,
) -> list[p0.TetradResult]:
    orders = p0.plan_tetrad_orders(n, seed=7)
    result = []
    for idx, order in enumerate(orders):
        jitter = 1.0 + ((idx % 5) - 2) * jitter_scale
        result.append(
            p0.TetradResult(
                workload_id=f"w{idx:02d}",
                order=order,
                base_runs=(
                    _resident_run(base_tps * jitter),
                    _resident_run(base_tps / jitter),
                ),
                cand_runs=(
                    _spill_run(cand_tps * jitter),
                    _spill_run(cand_tps / jitter),
                ),
            )
        )
    return result


def _status_fixture(
    *,
    read: int = 10,
    read_bytes: int = 40_960,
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
    thermal_state: str = "nominal",
) -> dict:
    return {
        "verify_rows": verify_rows,
        "thermal_state": thermal_state,
        "identity": {
            "build_id": "test-build",
            "kv_format": kv_format,
            "target_model_sha256": model_sha,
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
                "spilled_bytes": spilled_pages * 353_280,
            },
            "write_through": {
                "pages": wt_pages,
                "bytes": wt_pages * 353_280,
            },
            "block_cache": {
                "hits": hits,
                "read": read,
                "read_bytes": read_bytes,
                "read_failures": read_failures,
            },
        },
    }


def _valid_mini_receipt(*, shortfall_bytes: int = 0, serialized: bool = False) -> dict:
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
                "outcome": "admitted" if shortfall_bytes == 0 else "capacity_exhausted",
            }
        )
    return {
        "synthetic": False,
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
            "hard_budget_bytes": 48 << 30,
            "shortfall_bytes": shortfall_bytes,
        },
    }


def _valid_manifest(cells: tuple[str, ...] = ("128k", "256k")) -> dict:
    body = {
        "required_cells": list(cells),
        "bootstrap_draws": p0.BOOTSTRAP_DRAWS,
        "arms": {
            "stock_resident": {
                "git_commit": p0.STOCK_BASE_COMMIT,
                "binary_sha256": HEX_A,
                "metallib_sha256": HEX_B,
                "model_sha256": HEX_C,
                "draft_sha256": HEX_D,
                "kv_format": "int8",
                "expected_slot_pitch": 4160,
                "expected_slot_bytes": 360448,
            },
            "stock_forced_spill": {
                "git_commit": p0.STOCK_BASE_COMMIT,
                "binary_sha256": HEX_A,
                "metallib_sha256": HEX_B,
                "model_sha256": HEX_C,
                "draft_sha256": HEX_D,
                "kv_format": "int8",
                "expected_slot_pitch": 4160,
                "expected_slot_bytes": 360448,
            },
        },
        "workloads": {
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
        },
    }
    body["manifest_sha256"] = p0.canonical_manifest_sha256(body)
    return body


class Phase0KvSpillTests(unittest.TestCase):
    def test_native_cli_matches_serve_native_contract(self) -> None:
        # Resident arm MUST omit --kv-spill (never --kv-spill off).
        res_cmd = p0.build_native_command(
            "build/splash", "/models/qwen4", "stock_resident"
        )
        self.assertEqual(res_cmd[1], "serve-native")
        self.assertNotIn("--kv-spill", res_cmd)
        self.assertEqual(res_cmd[res_cmd.index("--verify-rows") + 1], "all")

        # Forced spill arm passes --kv-spill always and persistent cache dir when requested.
        spill_cmd = p0.build_native_command(
            "build/splash",
            "/models/qwen4",
            "stock_forced_spill",
            cache_dir="/tmp/splash-phase0-x/cache",
        )
        self.assertEqual(spill_cmd[spill_cmd.index("--kv-spill") + 1], "always")
        self.assertEqual(spill_cmd[spill_cmd.index("--persistent-cache") + 1], "on")
        self.assertEqual(
            spill_cmd[spill_cmd.index("--cache-dir") + 1], "/tmp/splash-phase0-x/cache"
        )

        # Reject bool-as-int and out-of-range budgets.
        with self.assertRaises(ValueError):
            p0.validate_workload_budget(True, 100)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            p0.validate_workload_budget(1_048_576, 1)

    def test_scoped_scratch_cleanup_refuses_unsafe_paths(self) -> None:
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
            with self.assertRaises(ValueError):
                p0.safe_cleanup_owned_path(Path("/tmp/not-owned"), Path("/tmp"))
        finally:
            p0.safe_cleanup_owned_path(owned, owned)

    def test_status_delta_checks_plural_hits_singular_read_and_hidden_spill(
        self,
    ) -> None:
        before = _status_fixture(
            read=10,
            read_bytes=40_960,
            hits=100,
            spilled_pages=0,
            index_pages=0,
            wt_pages=0,
            spill_requests=0,
        )
        after_spill = _status_fixture(
            read=25,
            read_bytes=102_400,
            hits=340,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
        )
        ok = p0.verify_status_delta(
            before,
            after_spill,
            mode="spill",
            before_instance_id="b1:gen0",
            after_instance_id="b1:gen0",
            expected_kv_format="int8",
            expected_model_sha256=HEX_C,
            syscall_read_bytes_delta=131_072,
        )
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["read_delta"], 15)
        self.assertEqual(ok["logical_read_bytes_delta"], 61_440)
        self.assertEqual(ok["syscall_read_bytes_delta"], 131_072)
        self.assertEqual(ok["hits_delta"], 240)

        # Warm-only hits with read_delta == 0 MUST fail on spill mode.
        warm_only = _status_fixture(
            read=10,
            read_bytes=40_960,
            hits=900,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
        )
        self.assertFalse(
            p0.verify_status_delta(before, warm_only, mode="spill")["valid"]
        )

        # Read failure delta > 0 MUST fail.
        with_err = _status_fixture(
            read=25,
            read_bytes=102_400,
            hits=340,
            read_failures=1,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
        )
        self.assertFalse(
            p0.verify_status_delta(before, with_err, mode="spill")["valid"]
        )

        # Status reset (negative delta) MUST fail.
        reset_after = _status_fixture(
            read=2,
            read_bytes=8_192,
            hits=10,
            spilled_pages=512,
            index_pages=512,
            wt_pages=512,
            spill_requests=1,
        )
        self.assertFalse(
            p0.verify_status_delta(before, reset_after, mode="spill")["valid"]
        )

        # Instance change across restart MUST fail.
        self.assertFalse(
            p0.verify_status_delta(
                before,
                after_spill,
                mode="spill",
                before_instance_id="b1:gen0",
                after_instance_id="b1:gen1",
            )["valid"]
        )

        # Resident hidden spill MUST fail closed.
        self.assertFalse(
            p0.verify_status_delta(before, after_spill, mode="resident")["valid"]
        )
        # Clean resident passes.
        self.assertTrue(
            p0.verify_status_delta(before, before, mode="resident")["valid"]
        )

    def test_probes_fail_closed_and_crash_is_never_masked_by_retry(self) -> None:
        # Empty / unparseable thermal or ps probes MUST fail closed.
        ok_empty, _ = p0.parse_pmset_therm("")
        self.assertFalse(ok_empty)
        ok_junk, _ = p0.parse_pmset_therm("unexpected output")
        self.assertFalse(ok_junk)
        ok_nominal, _ = p0.parse_pmset_therm(
            "No thermal warning level has been recorded"
        )
        self.assertTrue(ok_nominal)
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("", {1})
        with self.assertRaises(ValueError):
            p0.parse_foreign_cpu_percent("garbage line", {1})

        # Conflicting splash process detection.
        conflicts = p0.check_no_conflicting_splash_processes(
            "100 /usr/bin/python3 foo.py\n200 /path/to/splash serve-native /models/q\n",
            {100},
        )
        self.assertEqual(len(conflicts), 1)

        # Mid-arm load spike caught during arm execution triggers whole-tetrad repeat.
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

        # Stage A crash MUST NOT be retried/masked even when environment is noisy.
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

    def test_frozen_manifest_and_concurrent_4x256k_receipt_validation(self) -> None:
        manifest = _valid_manifest()
        self.assertEqual(p0.validate_frozen_manifest(manifest), [])

        # Empty required_cells rejected.
        bad_empty = dict(manifest, required_cells=[])
        bad_empty["manifest_sha256"] = p0.canonical_manifest_sha256(bad_empty)
        self.assertTrue(p0.validate_frozen_manifest(bad_empty))

        # Wrong stock commit rejected.
        bad_commit = json.loads(json.dumps(manifest))
        bad_commit["arms"]["stock_forced_spill"]["git_commit"] = "deadbeef"
        bad_commit["manifest_sha256"] = p0.canonical_manifest_sha256(bad_commit)
        self.assertTrue(p0.validate_frozen_manifest(bad_commit))

        # Valid concurrent 4x256K receipt passes; serialized & synthetic rejected.
        valid_r = p0.validate_mini_4x256k_receipt(
            _valid_mini_receipt(shortfall_bytes=0)
        )
        self.assertTrue(valid_r["valid"] and valid_r["admitted_all_four"])

        serialized_r = p0.validate_mini_4x256k_receipt(
            _valid_mini_receipt(shortfall_bytes=0, serialized=True)
        )
        self.assertFalse(serialized_r["valid"])

        synth = dict(_valid_mini_receipt(shortfall_bytes=0), synthetic=True)
        self.assertFalse(p0.validate_mini_4x256k_receipt(synth)["valid"])

    def test_materiality_gate_inconclusive_ci_and_boundaries(self) -> None:
        valid_mini = _valid_mini_receipt(shortfall_bytes=0)

        # 1. Clean pass: lower_95 >= 0.95 across all cells + verified mini 4x256K admitted -> SKIP_TRACK_1B_GO_PHASE_2.
        fast_128 = p0.evaluate_cell(
            "128k", _make_tetrads(24, 300.0, 294.0), bootstrap_draws=1000
        )
        fast_256 = p0.evaluate_cell(
            "256k", _make_tetrads(24, 280.0, 275.0), bootstrap_draws=1000
        )
        skip = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256}, mini_4x256k_receipt=valid_mini
        )
        self.assertEqual(skip["verdict"], "SKIP_TRACK_1B_GO_PHASE_2")
        self.assertFalse(skip["trigger_track_1b"])

        # 2. Spanning CI [0.90, 0.99] (lower_95 < 0.95 <= upper_95) MUST be INCONCLUSIVE, never SKIP_TRACK_1B!
        spanning_cell = {
            "cell": "256k",
            "verdict": "COMPLETE",
            "n_attempted": 24,
            "n_complete": 24,
            "stage_a": {"classification": "baseline_feasible"},
            "stage_b": {
                "tokens_per_second_ratio": {
                    "geom_mean_ratio": 0.945,
                    "lower_ci": 0.90,
                    "upper_ci": 0.99,
                    "lower_95_one_sided": 0.91,
                    "upper_95_one_sided": 0.98,
                }
            },
        }
        inc = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": spanning_cell}, mini_4x256k_receipt=valid_mini
        )
        self.assertEqual(inc["verdict"], "INCONCLUSIVE")
        self.assertFalse(inc["trigger_track_1b"])

        # 3. Exact boundary upper_ci == 0.95 with lower_ci < 0.95 -> INCONCLUSIVE; upper_ci == 0.9499 -> TRIGGER_TRACK_1B.
        at_bound = json.loads(json.dumps(spanning_cell))
        at_bound["stage_b"]["tokens_per_second_ratio"]["upper_ci"] = 0.95
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": at_bound}, mini_4x256k_receipt=valid_mini
            )["verdict"],
            "INCONCLUSIVE",
        )
        below_bound = json.loads(json.dumps(spanning_cell))
        below_bound["stage_b"]["tokens_per_second_ratio"]["upper_ci"] = 0.9499
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128, "256k": below_bound}, mini_4x256k_receipt=valid_mini
            )["verdict"],
            "TRIGGER_TRACK_1B",
        )

        # 4. Spanning timing CI + verified 4x256K mini shortfall > 1.0 GiB -> TRIGGER_TRACK_1B.
        shortfall_mini = _valid_mini_receipt(shortfall_bytes=2 * (1 << 30))
        mem_trigger = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": spanning_cell},
            mini_4x256k_receipt=shortfall_mini,
        )
        self.assertEqual(mem_trigger["verdict"], "TRIGGER_TRACK_1B")
        self.assertTrue(mem_trigger["trigger_track_1b"])

        # 5. Unverified capacity failure on baseline -> BLOCKED_BASELINE_FAULT (never Capacity-Only Rescue).
        unverified = _make_tetrads(24, 300.0, 290.0)
        unverified[0] = p0.TetradResult(
            workload_id="w00",
            order="ABBA",
            base_runs=(
                p0.RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind="capacity_admission",
                    capacity_receipt_verified=False,
                ),
                _resident_run(300.0),
            ),
            cand_runs=(_spill_run(290.0), _spill_run(290.0)),
        )
        self.assertEqual(
            p0.evaluate_cell("256k", unverified, bootstrap_draws=500)["verdict"],
            "BLOCKED_BASELINE_FAULT",
        )

        # 6. Verified MemoryGovernor capacity failure -> CAPACITY_RESCUE_PASS without ln(0).
        verified_cap = _make_tetrads(24, 300.0, 250.0)
        verified_cap[0] = p0.TetradResult(
            workload_id="w00",
            order="ABBA",
            base_runs=(
                p0.RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind="capacity_admission",
                    capacity_receipt_verified=True,
                ),
                p0.RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind="oom",
                    capacity_receipt_verified=True,
                ),
            ),
            cand_runs=(_spill_run(250.0), _spill_run(252.0)),
        )
        self.assertEqual(
            p0.evaluate_cell("512k", verified_cap, bootstrap_draws=500)["verdict"],
            "CAPACITY_RESCUE_PASS",
        )

        # 7. Missing mini receipt -> HOLD_INCOMPLETE; empty required_cells -> HOLD_INCOMPLETE.
        self.assertEqual(
            p0.evaluate_materiality_gate({"128k": fast_128, "256k": fast_256})[
                "verdict"
            ],
            "HOLD_INCOMPLETE",
        )
        self.assertEqual(
            p0.evaluate_materiality_gate(
                {"128k": fast_128}, mini_4x256k_receipt=valid_mini, required_cells=()
            )["verdict"],
            "HOLD_INCOMPLETE",
        )

    def test_end_to_end_json_evaluate_keeps_nvfp4_separate(self) -> None:
        manifest = _valid_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "phase0.json"
            out_path = Path(tmp) / "summary.json"
            payload = {
                "manifest": manifest,
                "mini_4x256k_receipt": _valid_mini_receipt(shortfall_bytes=0),
                "cells": {
                    "128k": {
                        "cand_mode": "spill",
                        "tetrads": [
                            {
                                "workload_id": t.workload_id,
                                "order": t.order,
                                "base_runs": [
                                    t.base_runs[0].__dict__,
                                    t.base_runs[1].__dict__,
                                ],
                                "cand_runs": [
                                    t.cand_runs[0].__dict__,
                                    t.cand_runs[1].__dict__,
                                ],
                            }
                            for t in _make_tetrads(24, 300.0, 294.0)
                        ],
                    },
                    "256k": {
                        "cand_mode": "spill",
                        "tetrads": [
                            {
                                "workload_id": t.workload_id,
                                "order": t.order,
                                "base_runs": [
                                    t.base_runs[0].__dict__,
                                    t.base_runs[1].__dict__,
                                ],
                                "cand_runs": [
                                    t.cand_runs[0].__dict__,
                                    t.cand_runs[1].__dict__,
                                ],
                            }
                            for t in _make_tetrads(24, 280.0, 275.0)
                        ],
                    },
                },
                "nvfp4_cells": {
                    "256k_nvfp4": {
                        "tetrads": [
                            {
                                "workload_id": t.workload_id,
                                "order": t.order,
                                "base_runs": [
                                    t.base_runs[0].__dict__,
                                    t.base_runs[1].__dict__,
                                ],
                                "cand_runs": [
                                    t.cand_runs[0].__dict__,
                                    t.cand_runs[1].__dict__,
                                ],
                            }
                            for t in _make_tetrads(24, 260.0, 265.0)
                        ],
                    }
                },
            }
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            rc = p0.main(
                [
                    "evaluate",
                    "--input",
                    str(in_path),
                    "--output",
                    str(out_path),
                    "--bootstrap-draws",
                    str(p0.BOOTSTRAP_DRAWS),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(
                summary["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2"
            )
            self.assertIn("256k_nvfp4", summary["nvfp4_comparison"])
        self.assertTrue(
            math.isfinite(
                summary["nvfp4_comparison"]["256k_nvfp4"]["tokens_per_second_ratio"][
                    "geom_mean_ratio"
                ]
            )
        )

    def test_two_build_live_driver_dispatches_stock_and_candidate_via_framed_runtime(
        self,
    ) -> None:
        recorded_commands: list[tuple[str, ...]] = []

        class FakeCall:
            def __init__(self, tokens: int) -> None:
                self._tokens = tokens

            def result(self):
                return type("Done", (), {"completion_tokens": self._tokens})()

        class FakeRuntime:
            def __init__(self, command: tuple[str, ...]) -> None:
                self._command = tuple(command)
                recorded_commands.append(self._command)
                self.restart_count = 0
                self._spill = "--kv-spill" in self._command
                self._fmt = self._command[self._command.index("--kv-format") + 1]
                self._calls = 0

            def start(self) -> None:
                pass

            def wait_ready(self, timeout: float = 5.0) -> bool:
                return True

            def status(self, timeout: float = 5.0, *, fail_unanswered: bool = False):
                self._calls += 1
                if self._spill and self._calls >= 3:
                    return _status_fixture(
                        read=42,
                        read_bytes=163_840,
                        hits=200,
                        spilled_pages=64,
                        index_pages=64,
                        wt_pages=64,
                        spill_requests=1,
                        kv_format=self._fmt,
                    )
                return _status_fixture(
                    read=0,
                    read_bytes=0,
                    hits=0,
                    spilled_pages=0,
                    index_pages=0,
                    wt_pages=0,
                    spill_requests=0,
                    kv_format=self._fmt,
                )

            def submit(self, request):
                assert request.frame.cache_salt != 0
                return FakeCall(request.frame.logical_max_output_tokens)

            def close(self) -> None:
                pass

        tetrads = p0.run_cell_live(
            cell_name="256k_nvfp4",
            workloads=[
                {
                    "workload_id": "w00",
                    "prompt_tokens": 128,
                    "max_output_tokens": 32,
                    "order": "ABBA",
                }
            ],
            stock_binary=Path("/opt/stock/splash"),
            candidate_binary=Path("/opt/cand/splash"),
            model_root=Path("/models/qwen4"),
            base_arm="nvfp4_padded",
            cand_arm="nvfp4_compact",
            runtime_factory=FakeRuntime,
            probe_env=lambda: p0.EnvironmentSample(True, "nominal", 2.0, True),
            poll_interval_s=0.05,
        )
        self.assertEqual(len(tetrads), 1)
        self.assertEqual(len(recorded_commands), 4)
        # ABBA: slots 0 & 3 use stock binary; slots 1 & 2 use candidate binary; all pass --kv-spill always & --verify-rows all.
        self.assertEqual(recorded_commands[0][0], "/opt/stock/splash")
        self.assertEqual(recorded_commands[1][0], "/opt/cand/splash")
        self.assertEqual(recorded_commands[2][0], "/opt/cand/splash")
        self.assertEqual(recorded_commands[3][0], "/opt/stock/splash")
        self.assertTrue(tetrads[0].base_runs[0].ok and tetrads[0].cand_runs[0].ok)
        self.assertGreater(tetrads[0].cand_runs[0].spill_read_delta, 0)


if __name__ == "__main__":
    unittest.main()
