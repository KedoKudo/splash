import json
import tempfile
import unittest
from pathlib import Path

from dev.benchmarks import phase0_kv_spill as p0


def _good_run(
    tps: float,
    *,
    verify_p99_ms: float = 12.0,
    cold_reads: int = 64,
    cold_read_bytes: int = 262_144,
    warm_hits: int = 512,
    metal_gib: float = 28.0,
) -> p0.RunSample:
    return p0.RunSample(
        ok=True,
        tokens_per_second=tps,
        verify_p99_ms=verify_p99_ms,
        spill_read_delta=cold_reads,
        spill_read_bytes_delta=cold_read_bytes,
        spill_hit_delta=warm_hits,
        metal_gib=metal_gib,
    )


def _make_tetrads(
    n: int,
    base_tps: float,
    cand_tps: float,
    *,
    base_verify_ms: float = 10.0,
    cand_verify_ms: float = 10.5,
) -> list[p0.TetradResult]:
    orders = p0.plan_tetrad_orders(n, seed=7)
    result = []
    for idx, order in enumerate(orders):
        jitter = 1.0 + ((idx % 5) - 2) * 0.002
        result.append(
            p0.TetradResult(
                workload_id=f"w{idx:02d}",
                order=order,
                base_runs=(
                    _good_run(base_tps * jitter, verify_p99_ms=base_verify_ms, cold_reads=0, cold_read_bytes=0),
                    _good_run(base_tps / jitter, verify_p99_ms=base_verify_ms, cold_reads=0, cold_read_bytes=0),
                ),
                cand_runs=(
                    _good_run(cand_tps * jitter, verify_p99_ms=cand_verify_ms),
                    _good_run(cand_tps / jitter, verify_p99_ms=cand_verify_ms),
                ),
            )
        )
    return result


class Phase0KvSpillTests(unittest.TestCase):
    def test_logical_context_budget_ceiling_and_verify_rows_all(self) -> None:
        p0.validate_workload_budget(1_046_528, 2_048)
        with self.assertRaises(ValueError):
            p0.validate_workload_budget(1_048_576, 1)
        with self.assertRaises(ValueError):
            p0.validate_workload_budget(0, 128)
        cmd = p0.build_server_command("build/splash", "/models/qwen4", "stock_forced_spill", 8099)
        self.assertIn("--verify-rows", cmd)
        self.assertEqual(cmd[cmd.index("--verify-rows") + 1], "all")
        self.assertIn("--kv-spill", cmd)
        self.assertEqual(cmd[cmd.index("--kv-spill") + 1], "always")

    def test_tetrad_orders_are_balanced_and_flush_clears_cache(self) -> None:
        orders = p0.plan_tetrad_orders(24, seed=99)
        self.assertEqual(len(orders), 24)
        self.assertEqual(orders.count("ABBA"), 12)
        self.assertEqual(orders.count("BAAB"), 12)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            (cache / "slots.bin").write_bytes(b"abc")
            temp_slot = root / "splash-cache-123456"
            temp_slot.write_bytes(b"xyz")
            removed = p0.flush_between_runs(cache_dir=cache, temp_dir=root)
            self.assertTrue(cache.exists())
            self.assertEqual(list(cache.iterdir()), [])
            self.assertFalse(temp_slot.exists())
            self.assertEqual(len(removed), 2)

    def test_status_spill_delta_requires_singular_read_and_positive_bytes(self) -> None:
        before = {"kv_spill": {"block_cache": {"read": 10, "read_bytes": 40_960, "hit": 100}}}
        after = {"kv_spill": {"block_cache": {"read": 22, "read_bytes": 90_112, "hit": 240}}}
        ok = p0.verify_spill_status_delta(before, after, require_cold_reads=True)
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["read_delta"], 12)
        self.assertEqual(ok["read_bytes_delta"], 49_152)
        self.assertEqual(ok["hit_delta"], 140)

        zero_delta = p0.verify_spill_status_delta(before, before, require_cold_reads=True)
        self.assertFalse(zero_delta["valid"])

        # Plural key ("reads") must fail because /status reports singular "read".
        wrong_key = {"kv_spill": {"block_cache": {"reads": 22, "read_bytes": 90_112}}}
        missing = p0.verify_spill_status_delta(before, wrong_key, require_cold_reads=True)
        self.assertFalse(missing["valid"])

    def test_thermal_and_foreign_cpu_guard_enforces_repeat_cap(self) -> None:
        ok_therm, _ = p0.parse_pmset_therm("CPU_Speed_Limit = 100\nThermal_Level = 0\n")
        self.assertTrue(ok_therm)
        hot_therm, reason = p0.parse_pmset_therm("Thermal state: serious\nCPU_Speed_Limit = 100\n")
        self.assertFalse(hot_therm)
        self.assertIn("serious", reason)
        throttled, _ = p0.parse_pmset_therm("CPU_Speed_Limit = 85\n")
        self.assertFalse(throttled)

        ps_text = "  100  12.5\n  200  15.0\n  300  10.0\n"
        self.assertAlmostEqual(p0.parse_foreign_cpu_percent(ps_text, {100}), 25.0)
        self.assertAlmostEqual(p0.parse_foreign_cpu_percent(ps_text, {100, 200}), 10.0)

        # Quiet on second repeat (attempt index 2 == max_repeats=2) succeeds.
        calls = {"n": 0}

        def probe_passes_on_third_tetrad() -> p0.EnvironmentSample:
            calls["n"] += 1
            # 8 probes per tetrad (before + after for 4 runs).
            if calls["n"] <= 16:
                return p0.EnvironmentSample(False, "serious", 5.0, True)
            return p0.EnvironmentSample(True, "nominal", 5.0, True)

        res = p0.run_tetrad_with_guard(
            "w00",
            "ABBA",
            lambda arm, idx: _good_run(300.0 if arm == "A" else 290.0),
            probe_passes_on_third_tetrad,
            max_repeats=2,
        )
        self.assertFalse(res.thermally_inconclusive)
        self.assertEqual(res.repeats, 2)

        # Still noisy after 2 repeats => thermally inconclusive.
        noisy = p0.run_tetrad_with_guard(
            "w01",
            "BAAB",
            lambda arm, idx: _good_run(300.0),
            lambda: p0.EnvironmentSample(True, "nominal", 30.0, False),
            max_repeats=2,
        )
        self.assertTrue(noisy.thermally_inconclusive)
        self.assertEqual(noisy.repeats, 2)

    def test_stage_a_baseline_fault_vs_capacity_rescue_and_no_ln0(self) -> None:
        # 1. Non-capacity baseline crash -> BLOCKED_BASELINE_FAULT (never capacity rescue).
        tetrads = _make_tetrads(24, 300.0, 295.0)
        tetrads[0] = p0.TetradResult(
            workload_id="w00",
            order="ABBA",
            base_runs=(
                p0.RunSample(ok=False, tokens_per_second=0.0, failure_kind="crash"),
                _good_run(300.0, cold_reads=0, cold_read_bytes=0),
            ),
            cand_runs=(_good_run(295.0), _good_run(295.0)),
        )
        blocked = p0.evaluate_cell("256k", tetrads, bootstrap_draws=500)
        self.assertEqual(blocked["verdict"], "BLOCKED_BASELINE_FAULT")
        self.assertIsNone(blocked["stage_b"])

        # 2. Baseline capacity_admission failure + 100% candidate completion -> CAPACITY_RESCUE_PASS without ln(B/0).
        rescue_tetrads = _make_tetrads(24, 300.0, 240.0)
        rescue_tetrads[0] = p0.TetradResult(
            workload_id="w00",
            order="ABBA",
            base_runs=(
                p0.RunSample(ok=False, tokens_per_second=0.0, failure_kind="capacity_admission"),
                p0.RunSample(ok=False, tokens_per_second=0.0, failure_kind="oom"),
            ),
            cand_runs=(_good_run(240.0, metal_gib=31.5), _good_run(242.0, metal_gib=31.2)),
        )
        rescue = p0.evaluate_cell("512k", rescue_tetrads, bootstrap_draws=500)
        self.assertEqual(rescue["verdict"], "CAPACITY_RESCUE_PASS")
        self.assertIsNone(rescue["stage_b"])
        self.assertEqual(rescue["stage_a"]["classification"], "capacity_only_rescue")
        self.assertAlmostEqual(rescue["stage_a"]["cand_completion_rate"], 1.0)

        # 3. Candidate zero / nonpositive throughput -> Stage A fail without ln(0).
        zero_cand = _make_tetrads(24, 300.0, 290.0)
        zero_cand[3] = p0.TetradResult(
            workload_id="w03",
            order="BAAB",
            base_runs=(
                _good_run(300.0, cold_reads=0, cold_read_bytes=0),
                _good_run(300.0, cold_reads=0, cold_read_bytes=0),
            ),
            cand_runs=(
                p0.RunSample(ok=True, tokens_per_second=0.0, spill_read_delta=10, spill_read_bytes_delta=40960),
                _good_run(290.0),
            ),
        )
        stage_a_fail = p0.evaluate_cell("128k", zero_cand, bootstrap_draws=500)
        self.assertEqual(stage_a_fail["verdict"], "STAGE_A_CANDIDATE_FAIL")
        self.assertIsNone(stage_a_fail["stage_b"])

        # 4. Candidate missing spill cold reads on spill arm -> Stage A fail.
        no_spill = _make_tetrads(24, 300.0, 290.0)
        no_spill[5] = p0.TetradResult(
            workload_id="w05",
            order="ABBA",
            base_runs=(
                _good_run(300.0, cold_reads=0, cold_read_bytes=0),
                _good_run(300.0, cold_reads=0, cold_read_bytes=0),
            ),
            cand_runs=(
                _good_run(290.0, cold_reads=0, cold_read_bytes=0),
                _good_run(290.0),
            ),
        )
        missing_spill = p0.evaluate_cell("128k", no_spill, require_cand_cold_reads=True, bootstrap_draws=500)
        self.assertEqual(missing_spill["verdict"], "STAGE_A_CANDIDATE_FAIL")

    def test_materiality_gate_boundaries_and_json_cli(self) -> None:
        # Fast spill (0.98x resident) + no mini shortfall -> SKIP_TRACK_1B_GO_PHASE_2.
        fast_128 = p0.evaluate_cell("128k", _make_tetrads(24, 300.0, 294.0), bootstrap_draws=1000)
        fast_256 = p0.evaluate_cell("256k", _make_tetrads(24, 280.0, 275.0), bootstrap_draws=1000)
        skip_gate = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256},
            mini_4x256k_shortfall_gib=0.5,
        )
        self.assertEqual(skip_gate["verdict"], "SKIP_TRACK_1B_GO_PHASE_2")
        self.assertFalse(skip_gate["trigger_track_1b"])

        # Slow spill (0.90x resident -> upper_95 < 0.95) -> TRIGGER_TRACK_1B.
        slow_256 = p0.evaluate_cell("256k", _make_tetrads(24, 280.0, 252.0), bootstrap_draws=1000)
        speed_gate = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": slow_256},
            mini_4x256k_shortfall_gib=0.0,
        )
        self.assertEqual(speed_gate["verdict"], "TRIGGER_TRACK_1B")
        self.assertTrue(speed_gate["trigger_track_1b"])

        # Fast spill but 4x256K Mac mini shortfall > 1.0 GiB -> TRIGGER_TRACK_1B.
        mini_check = p0.evaluate_mini_4x256k_admission(
            available_budget_gib=48.0,
            model_weights_gib=22.0,
            drafter_weights_gib=3.0,
            linear_states_per_lane_gib=1.0,
            kv_per_lane_gib=4.0,
            block_cache_gib=5.0,
            scratch_gib=0.5,
        )
        self.assertAlmostEqual(mini_check["shortfall_gib"], 2.5)
        self.assertTrue(mini_check["exceeds_materiality_threshold"])
        mem_gate = p0.evaluate_materiality_gate(
            {"128k": fast_128, "256k": fast_256},
            mini_4x256k_shortfall_gib=mini_check["shortfall_gib"],
        )
        self.assertEqual(mem_gate["verdict"], "TRIGGER_TRACK_1B")
        self.assertTrue(mem_gate["trigger_track_1b"])

        # Missing required cell -> HOLD_INCOMPLETE.
        incomplete = p0.evaluate_materiality_gate({"128k": fast_128})
        self.assertEqual(incomplete["verdict"], "HOLD_INCOMPLETE")

        # End-to-end JSON evaluation via CLI entry point.
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "phase0.json"
            out_path = Path(tmp) / "summary.json"
            payload = {
                "required_cells": ["128k", "256k"],
                "mini_4x256k_shortfall_gib": 0.0,
                "cells": {
                    "128k": {
                        "require_cand_cold_reads": True,
                        "tetrads": [
                            {
                                "workload_id": t.workload_id,
                                "order": t.order,
                                "base_runs": [t.base_runs[0].__dict__, t.base_runs[1].__dict__],
                                "cand_runs": [t.cand_runs[0].__dict__, t.cand_runs[1].__dict__],
                            }
                            for t in _make_tetrads(24, 300.0, 294.0)
                        ],
                    },
                    "256k": {
                        "require_cand_cold_reads": True,
                        "tetrads": [
                            {
                                "workload_id": t.workload_id,
                                "order": t.order,
                                "base_runs": [t.base_runs[0].__dict__, t.base_runs[1].__dict__],
                                "cand_runs": [t.cand_runs[0].__dict__, t.cand_runs[1].__dict__],
                            }
                            for t in _make_tetrads(24, 280.0, 275.0)
                        ],
                    },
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
                    "1000",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["materiality_gate"]["verdict"], "SKIP_TRACK_1B_GO_PHASE_2")


if __name__ == "__main__":
    unittest.main()
