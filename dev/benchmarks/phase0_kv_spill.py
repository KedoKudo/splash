#!/usr/bin/env python3
"""Phase 0 Qwen4 KV-spill benchmark harness and Materiality Gate evaluator.

Evaluates stock Splash Resident vs Forced Spill (--kv-spill always), compact vs
padded NVFP4 slot formats, and 4 x 256K Mac mini memory admission using
randomized ABBA/BAAB tetrads, two-stage completion/ratio statistics without
ln(0), live /status cold-read delta checks, and thermal/CPU noise guards.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

MAX_LOGICAL_TOKENS = 1_048_576
DEFAULT_MIN_TETRADS = 24
MAX_THERMAL_REPEATS = 2
FOREIGN_CPU_LIMIT_PERCENT = 24.0
BOOTSTRAP_DRAWS = 10_000
MATERIALITY_RATIO_THRESHOLD = 0.95
MINI_SHORTFALL_GIB_THRESHOLD = 1.0
HOT_THERMAL_STATES = ("serious", "critical")
CAPACITY_FAILURE_KINDS = frozenset({"capacity_admission", "oom"})


@dataclasses.dataclass(frozen=True)
class WorkloadSpec:
    workload_id: str
    prompt_tokens: int
    max_output_tokens: int
    cell: str

    def __post_init__(self) -> None:
        validate_workload_budget(self.prompt_tokens, self.max_output_tokens)


@dataclasses.dataclass(frozen=True)
class RunSample:
    ok: bool
    tokens_per_second: float
    verify_p99_ms: float | None = None
    failure_kind: str | None = None
    spill_read_delta: int = 0
    spill_read_bytes_delta: int = 0
    spill_hit_delta: int = 0
    metal_gib: float | None = None


@dataclasses.dataclass(frozen=True)
class TetradResult:
    workload_id: str
    order: str
    base_runs: tuple[RunSample, RunSample]
    cand_runs: tuple[RunSample, RunSample]
    repeats: int = 0
    thermally_inconclusive: bool = False


@dataclasses.dataclass(frozen=True)
class EnvironmentSample:
    thermal_ok: bool
    thermal_reason: str
    foreign_cpu_percent: float
    cpu_ok: bool

    @property
    def quiet(self) -> bool:
        return self.thermal_ok and self.cpu_ok


def validate_workload_budget(prompt_tokens: int, max_output_tokens: int) -> None:
    """Enforce the 1,048,576-token logical context ceiling."""
    if prompt_tokens <= 0 or max_output_tokens <= 0:
        raise ValueError(
            f"prompt_tokens ({prompt_tokens}) and max_output_tokens "
            f"({max_output_tokens}) must be positive"
        )
    total = prompt_tokens + max_output_tokens
    if total > MAX_LOGICAL_TOKENS:
        raise ValueError(
            f"prompt_tokens + max_output_tokens = {total} exceeds "
            f"logical ceiling {MAX_LOGICAL_TOKENS}"
        )


def plan_tetrad_orders(n_workloads: int, seed: int = 42) -> list[str]:
    """Return balanced randomized ABBA/BAAB orders for n_workloads tetrads."""
    if n_workloads <= 0:
        raise ValueError("n_workloads must be positive")
    rng = random.Random(seed)
    half = n_workloads // 2
    orders = ["ABBA"] * half + ["BAAB"] * (n_workloads - half)
    rng.shuffle(orders)
    return orders


def build_server_command(
    binary: str | Path,
    model_root: str | Path,
    arm: str,
    port: int,
    cache_dir: str | Path | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build reproducible Splash server CLI arguments with --verify-rows all."""
    cmd = [
        str(binary),
        "--model-root",
        str(model_root),
        "--port",
        str(port),
        "--verify-rows",
        "all",
    ]
    if arm == "stock_resident":
        cmd += ["--kv-spill", "off"]
    elif arm == "stock_forced_spill":
        cmd += ["--kv-spill", "always"]
    elif arm in ("nvfp4_compact", "nvfp4_padded"):
        cmd += ["--kv-spill", "always", "--kv-format", "nvfp4"]
    else:
        raise ValueError(f"unknown Phase 0 benchmark arm: {arm!r}")
    if cache_dir is not None:
        cmd += ["--persistent-cache", "--cache-dir", str(cache_dir)]
    cmd.extend(extra_args)
    return cmd


def flush_between_runs(
    cache_dir: Path | None = None,
    temp_dir: Path | None = None,
    keep_persistent_cache: bool = False,
) -> list[str]:
    """Clear cache directories and temporary slot files between benchmark runs."""
    removed: list[str] = []
    if cache_dir is not None and not keep_persistent_cache and cache_dir.exists():
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        removed.append(str(cache_dir))
    if temp_dir is not None and temp_dir.exists():
        for entry in sorted(temp_dir.glob("splash-cache-*")):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
            removed.append(str(entry))
    return removed


def dig(document: dict[str, Any], path: str) -> Any:
    """Traverse a dotted key path in a /status JSON dictionary."""
    current: Any = document
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def verify_spill_status_delta(
    before_status: dict[str, Any],
    after_status: dict[str, Any],
    *,
    require_cold_reads: bool = True,
) -> dict[str, Any]:
    """Verify positive /status kv_spill.block_cache.read (singular) and read_bytes deltas."""
    read_before = dig(before_status, "kv_spill.block_cache.read")
    read_after = dig(after_status, "kv_spill.block_cache.read")
    bytes_before = dig(before_status, "kv_spill.block_cache.read_bytes")
    bytes_after = dig(after_status, "kv_spill.block_cache.read_bytes")
    hit_before = dig(before_status, "kv_spill.block_cache.hit")
    hit_after = dig(after_status, "kv_spill.block_cache.hit")

    if any(
        v is None or isinstance(v, bool) or not isinstance(v, int)
        for v in (read_before, read_after, bytes_before, bytes_after)
    ):
        return {
            "valid": False,
            "reason": "missing kv_spill.block_cache.read or kv_spill.block_cache.read_bytes",
            "read_delta": 0,
            "read_bytes_delta": 0,
            "hit_delta": 0,
        }

    read_delta = read_after - read_before
    read_bytes_delta = bytes_after - bytes_before
    hit_delta = (
        hit_after - hit_before
        if isinstance(hit_before, int)
        and not isinstance(hit_before, bool)
        and isinstance(hit_after, int)
        and not isinstance(hit_after, bool)
        else 0
    )

    if read_delta < 0 or read_bytes_delta < 0:
        return {
            "valid": False,
            "reason": "negative kv_spill.block_cache delta",
            "read_delta": read_delta,
            "read_bytes_delta": read_bytes_delta,
            "hit_delta": hit_delta,
        }

    if require_cold_reads and (read_delta <= 0 or read_bytes_delta <= 0):
        return {
            "valid": False,
            "reason": "spill arm recorded zero cold block_cache reads or read_bytes",
            "read_delta": read_delta,
            "read_bytes_delta": read_bytes_delta,
            "hit_delta": hit_delta,
        }

    return {
        "valid": True,
        "reason": "",
        "read_delta": read_delta,
        "read_bytes_delta": read_bytes_delta,
        "hit_delta": hit_delta,
    }


def parse_pmset_therm(output: str) -> tuple[bool, str]:
    """Parse `pmset -g therm` output and reject throttled or hot thermal states."""
    lower = output.lower()
    for state in HOT_THERMAL_STATES:
        if re.search(rf"\b{state}\b", lower):
            return False, f"thermal state {state}"
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", output)
    if match is not None and int(match.group(1)) < 100:
        return False, f"CPU_Speed_Limit={match.group(1)}"
    level_match = re.search(r"Thermal_Level\s*=\s*(\d+)", output)
    if level_match is not None and int(level_match.group(1)) > 0:
        return False, f"Thermal_Level={level_match.group(1)}"
    return True, "nominal"


def parse_foreign_cpu_percent(ps_output: str, own_pids: set[int]) -> float:
    """Sum CPU percentage of processes outside own_pids from `ps -axo pid=,%cpu=`."""
    total = 0.0
    for line in ps_output.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            cpu = float(parts[1])
        except ValueError:
            continue
        if pid not in own_pids and math.isfinite(cpu) and cpu > 0.0:
            total += cpu
    return total


def probe_macos_environment(own_pids: set[int] | None = None) -> EnvironmentSample:
    """Inspect local macOS thermal state and foreign CPU load."""
    pids = set(own_pids or set())
    pids.add(os.getpid())
    therm = subprocess.run(
        ["pmset", "-g", "therm"],
        capture_output=True,
        text=True,
        check=False,
    )
    thermal_ok, thermal_reason = parse_pmset_therm(therm.stdout + "\n" + therm.stderr)
    ps = subprocess.run(
        ["ps", "-axo", "pid=,%cpu="],
        capture_output=True,
        text=True,
        check=False,
    )
    foreign_cpu = parse_foreign_cpu_percent(ps.stdout, pids)
    cpu_ok = foreign_cpu < FOREIGN_CPU_LIMIT_PERCENT
    return EnvironmentSample(
        thermal_ok=thermal_ok,
        thermal_reason=thermal_reason,
        foreign_cpu_percent=foreign_cpu,
        cpu_ok=cpu_ok,
    )


def run_tetrad_with_guard(
    workload_id: str,
    order: str,
    execute_arm: Callable[[str, int], RunSample],
    probe_env: Callable[[], EnvironmentSample],
    *,
    max_repeats: int = MAX_THERMAL_REPEATS,
) -> TetradResult:
    """Run one symmetric ABBA/BAAB tetrad, repeating the whole tetrad up to max_repeats on noise."""
    if order not in ("ABBA", "BAAB"):
        raise ValueError(f"invalid tetrad order: {order!r}")
    if max_repeats < 0:
        raise ValueError("max_repeats must be non-negative")

    last_base: list[RunSample] = []
    last_cand: list[RunSample] = []
    for attempt in range(max_repeats + 1):
        base_samples: list[RunSample] = []
        cand_samples: list[RunSample] = []
        quiet = True
        for slot_idx, arm_letter in enumerate(order):
            before_env = probe_env()
            sample = execute_arm(arm_letter, slot_idx)
            after_env = probe_env()
            if not (before_env.quiet and after_env.quiet):
                quiet = False
            if arm_letter == "A":
                base_samples.append(sample)
            else:
                cand_samples.append(sample)
        last_base = base_samples
        last_cand = cand_samples
        if quiet:
            return TetradResult(
                workload_id=workload_id,
                order=order,
                base_runs=(base_samples[0], base_samples[1]),
                cand_runs=(cand_samples[0], cand_samples[1]),
                repeats=attempt,
                thermally_inconclusive=False,
            )

    return TetradResult(
        workload_id=workload_id,
        order=order,
        base_runs=(last_base[0], last_base[1]),
        cand_runs=(last_cand[0], last_cand[1]),
        repeats=max_repeats,
        thermally_inconclusive=True,
    )


def _valid_positive_rate(sample: RunSample) -> bool:
    return (
        sample.ok
        and isinstance(sample.tokens_per_second, (int, float))
        and not isinstance(sample.tokens_per_second, bool)
        and math.isfinite(sample.tokens_per_second)
        and sample.tokens_per_second > 0.0
    )


def _sample_failure_reason(sample: RunSample, *, require_cold_reads: bool) -> str | None:
    if not sample.ok:
        return sample.failure_kind or "run_failed"
    if not _valid_positive_rate(sample):
        return "nonpositive_rate"
    if require_cold_reads and (
        sample.spill_read_delta <= 0 or sample.spill_read_bytes_delta <= 0
    ):
        return "missing_spill_delta"
    return None


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def exact_two_sided_sign_test_p(diffs: Sequence[float]) -> float:
    """Exact two-sided binomial sign test p-value (zeros excluded)."""
    pos = sum(1 for d in diffs if d > 0.0)
    neg = sum(1 for d in diffs if d < 0.0)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def bootstrap_log_ratio_ci(
    log_diffs: Sequence[float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    alpha: float = 0.05,
    seed: int = 20260420,
) -> dict[str, float]:
    """Compute geometric mean ratio and deterministic tetrad bootstrap CIs."""
    n = len(log_diffs)
    if n == 0:
        raise ValueError("log_diffs must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    mean_d = sum(log_diffs) / n
    rng = random.Random(seed)
    boot_means = []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            total += log_diffs[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()
    lower_two_sided = math.exp(_percentile(boot_means, alpha / 2.0))
    upper_two_sided = math.exp(_percentile(boot_means, 1.0 - alpha / 2.0))
    upper_95 = math.exp(_percentile(boot_means, 0.95))
    lower_95 = math.exp(_percentile(boot_means, 0.05))
    return {
        "geom_mean_ratio": math.exp(mean_d),
        "lower_ci": lower_two_sided,
        "upper_ci": upper_two_sided,
        "lower_95_one_sided": lower_95,
        "upper_95_one_sided": upper_95,
        "sign_test_p": exact_two_sided_sign_test_p(log_diffs),
        "draws": float(draws),
    }


def evaluate_cell(
    cell_name: str,
    tetrads: Sequence[TetradResult],
    *,
    min_tetrads: int = DEFAULT_MIN_TETRADS,
    require_cand_cold_reads: bool = True,
    alpha: float = 0.05,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260420,
) -> dict[str, Any]:
    """Run two-stage Stage A (feasibility/validity) and Stage B (tetrad log-ratio) evaluation."""
    if not tetrads:
        return {
            "cell": cell_name,
            "verdict": "HOLD_INCOMPLETE",
            "n_attempted": 0,
            "n_complete": 0,
            "stage_a": {"reason": "no tetrads recorded"},
            "stage_b": None,
        }

    thermally_inconclusive = [t.workload_id for t in tetrads if t.thermally_inconclusive]
    if thermally_inconclusive:
        return {
            "cell": cell_name,
            "verdict": "THERMALLY_INCONCLUSIVE",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "stage_a": {
                "reason": "thermal or foreign-CPU repeat cap exceeded",
                "failed_workloads": thermally_inconclusive,
            },
            "stage_b": None,
        }

    base_capacity_failures = 0
    base_non_capacity_failures: list[str] = []
    cand_failures: list[str] = []
    cand_rates: list[float] = []
    cand_metal_gibs: list[float] = []
    cand_verify_p99s: list[float] = []
    total_cold_reads = 0
    total_cold_read_bytes = 0
    total_warm_hits = 0

    for tetrad in tetrads:
        for run in tetrad.base_runs:
            reason = _sample_failure_reason(run, require_cold_reads=False)
            if reason is not None:
                if reason in CAPACITY_FAILURE_KINDS:
                    base_capacity_failures += 1
                else:
                    base_non_capacity_failures.append(f"{tetrad.workload_id}:{reason}")
        for run in tetrad.cand_runs:
            reason = _sample_failure_reason(run, require_cold_reads=require_cand_cold_reads)
            if reason is not None:
                cand_failures.append(f"{tetrad.workload_id}:{reason}")
            else:
                cand_rates.append(run.tokens_per_second)
                total_cold_reads += run.spill_read_delta
                total_cold_read_bytes += run.spill_read_bytes_delta
                total_warm_hits += run.spill_hit_delta
                if run.metal_gib is not None and math.isfinite(run.metal_gib):
                    cand_metal_gibs.append(run.metal_gib)
                if run.verify_p99_ms is not None and math.isfinite(run.verify_p99_ms):
                    cand_verify_p99s.append(run.verify_p99_ms)

    # Non-capacity baseline fault halts promotion; never reclassify as capacity rescue.
    if base_non_capacity_failures:
        return {
            "cell": cell_name,
            "verdict": "BLOCKED_BASELINE_FAULT",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "stage_a": {
                "reason": "non-capacity baseline failure",
                "baseline_faults": base_non_capacity_failures,
            },
            "stage_b": None,
        }

    # Baseline failed capacity admission / OOM => Capacity-Only Rescue cell (no ln(B/0)).
    if base_capacity_failures > 0:
        cand_ok = len(cand_failures) == 0 and len(tetrads) >= min_tetrads
        sorted_rates = sorted(cand_rates)
        iqr_tps = (
            _percentile(sorted_rates, 0.75) - _percentile(sorted_rates, 0.25)
            if sorted_rates
            else 0.0
        )
        return {
            "cell": cell_name,
            "verdict": "CAPACITY_RESCUE_PASS" if cand_ok else "CAPACITY_RESCUE_FAIL",
            "n_attempted": len(tetrads),
            "n_complete": len(tetrads) if not cand_failures else 0,
            "stage_a": {
                "classification": "capacity_only_rescue",
                "base_capacity_failures": base_capacity_failures,
                "cand_failures": cand_failures,
                "cand_completion_rate": (
                    1.0 - len(cand_failures) / (2.0 * len(tetrads))
                ),
                "cand_median_tps": statistics.median(sorted_rates) if sorted_rates else 0.0,
                "cand_iqr_tps": iqr_tps,
                "cand_max_metal_gib": max(cand_metal_gibs) if cand_metal_gibs else None,
                "cand_p99_verify_ms": max(cand_verify_p99s) if cand_verify_p99s else None,
                "spill_cold_reads": total_cold_reads,
                "spill_cold_read_bytes": total_cold_read_bytes,
                "spill_warm_hits": total_warm_hits,
            },
            "stage_b": None,
        }

    if len(tetrads) < min_tetrads:
        return {
            "cell": cell_name,
            "verdict": "HOLD_INCOMPLETE",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "stage_a": {
                "reason": f"only {len(tetrads)} tetrads recorded, need at least {min_tetrads}",
            },
            "stage_b": None,
        }

    if cand_failures:
        return {
            "cell": cell_name,
            "verdict": "STAGE_A_CANDIDATE_FAIL",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "stage_a": {
                "classification": "baseline_feasible",
                "cand_failures": cand_failures,
            },
            "stage_b": None,
        }

    # Stage B: all pairs positive and valid, safe to compute per-tetrad log-ratios.
    log_diffs: list[float] = []
    verify_log_diffs: list[float] = []
    for tetrad in tetrads:
        b1, b2 = tetrad.cand_runs[0].tokens_per_second, tetrad.cand_runs[1].tokens_per_second
        a1, a2 = tetrad.base_runs[0].tokens_per_second, tetrad.base_runs[1].tokens_per_second
        log_diffs.append(0.5 * (math.log(b1 / a1) + math.log(b2 / a2)))
        if (
            tetrad.base_runs[0].verify_p99_ms
            and tetrad.base_runs[1].verify_p99_ms
            and tetrad.cand_runs[0].verify_p99_ms
            and tetrad.cand_runs[1].verify_p99_ms
            and tetrad.base_runs[0].verify_p99_ms > 0
            and tetrad.base_runs[1].verify_p99_ms > 0
            and tetrad.cand_runs[0].verify_p99_ms > 0
            and tetrad.cand_runs[1].verify_p99_ms > 0
        ):
            vb1, vb2 = tetrad.cand_runs[0].verify_p99_ms, tetrad.cand_runs[1].verify_p99_ms
            va1, va2 = tetrad.base_runs[0].verify_p99_ms, tetrad.base_runs[1].verify_p99_ms
            verify_log_diffs.append(0.5 * (math.log(vb1 / va1) + math.log(vb2 / va2)))

    tps_stats = bootstrap_log_ratio_ci(
        log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed
    )
    verify_stats = (
        bootstrap_log_ratio_ci(
            verify_log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed + 1
        )
        if len(verify_log_diffs) == len(tetrads)
        else None
    )

    return {
        "cell": cell_name,
        "verdict": "COMPLETE",
        "n_attempted": len(tetrads),
        "n_complete": len(tetrads),
        "stage_a": {
            "classification": "baseline_feasible",
            "base_failures": 0,
            "cand_failures": 0,
            "spill_cold_reads": total_cold_reads,
            "spill_cold_read_bytes": total_cold_read_bytes,
            "spill_warm_hits": total_warm_hits,
        },
        "stage_b": {
            "tokens_per_second_ratio": tps_stats,
            "verify_p99_ms_ratio": verify_stats,
        },
    }


def evaluate_mini_4x256k_admission(
    *,
    available_budget_gib: float,
    model_weights_gib: float,
    drafter_weights_gib: float,
    linear_states_per_lane_gib: float,
    kv_per_lane_gib: float,
    block_cache_gib: float,
    scratch_gib: float = 0.5,
    lanes: int = 4,
) -> dict[str, Any]:
    """Compute exact 4 x 256K Mac mini memory admission headroom or shortfall."""
    if lanes <= 0:
        raise ValueError("lanes must be positive")
    required_gib = (
        model_weights_gib
        + drafter_weights_gib
        + lanes * (linear_states_per_lane_gib + kv_per_lane_gib)
        + block_cache_gib
        + scratch_gib
    )
    shortfall_gib = max(0.0, required_gib - available_budget_gib)
    return {
        "lanes": lanes,
        "available_budget_gib": available_budget_gib,
        "required_gib": required_gib,
        "shortfall_gib": shortfall_gib,
        "admitted": shortfall_gib == 0.0,
        "exceeds_materiality_threshold": shortfall_gib > MINI_SHORTFALL_GIB_THRESHOLD,
    }


def evaluate_materiality_gate(
    cell_reports: dict[str, dict[str, Any]],
    *,
    mini_4x256k_shortfall_gib: float = 0.0,
    required_cells: Sequence[str] = ("128k", "256k"),
) -> dict[str, Any]:
    """Decide whether Phase 0 triggers Track 1B or proceeds directly to Phase 2."""
    missing = [cell for cell in required_cells if cell not in cell_reports]
    if missing:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "reasons": [f"missing required cell(s): {', '.join(missing)}"],
        }

    for cell in required_cells:
        verdict = cell_reports[cell]["verdict"]
        if verdict == "BLOCKED_BASELINE_FAULT":
            return {
                "verdict": "BLOCKED_BASELINE_FAULT",
                "trigger_track_1b": False,
                "reasons": [f"cell {cell} blocked by non-capacity baseline fault"],
            }
        if verdict == "THERMALLY_INCONCLUSIVE":
            return {
                "verdict": "THERMALLY_INCONCLUSIVE",
                "trigger_track_1b": False,
                "reasons": [f"cell {cell} exceeded thermal/CPU repeat cap"],
            }
        if verdict in ("HOLD_INCOMPLETE", "STAGE_A_CANDIDATE_FAIL", "CAPACITY_RESCUE_FAIL"):
            return {
                "verdict": verdict,
                "trigger_track_1b": False,
                "reasons": [f"cell {cell} failed Stage A ({verdict})"],
            }

    trigger_reasons: list[str] = []
    for cell in required_cells:
        report = cell_reports[cell]
        stage_b = report.get("stage_b")
        if stage_b is not None:
            upper_95 = stage_b["tokens_per_second_ratio"]["upper_95_one_sided"]
            if upper_95 < MATERIALITY_RATIO_THRESHOLD:
                trigger_reasons.append(
                    f"cell {cell} upper_95(Spill/Resident)={upper_95:.4f} < "
                    f"{MATERIALITY_RATIO_THRESHOLD:.2f}"
                )

    if mini_4x256k_shortfall_gib > MINI_SHORTFALL_GIB_THRESHOLD:
        trigger_reasons.append(
            f"4x256K Mac mini shortfall={mini_4x256k_shortfall_gib:.3f} GiB > "
            f"{MINI_SHORTFALL_GIB_THRESHOLD:.1f} GiB"
        )

    if trigger_reasons:
        return {
            "verdict": "TRIGGER_TRACK_1B",
            "trigger_track_1b": True,
            "reasons": trigger_reasons,
        }
    return {
        "verdict": "SKIP_TRACK_1B_GO_PHASE_2",
        "trigger_track_1b": False,
        "reasons": [
            "stock forced spill stays within 5% of resident and 4x256K mini shortfall <= 1.0 GiB"
        ],
    }


def fetch_status(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    """Fetch /status JSON from a running Splash server."""
    url = base_url.rstrip("/") + "/status"
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def _tetrad_from_dict(raw: dict[str, Any]) -> TetradResult:
    def _sample(item: dict[str, Any]) -> RunSample:
        return RunSample(
            ok=bool(item["ok"]),
            tokens_per_second=float(item["tokens_per_second"]),
            verify_p99_ms=(
                float(item["verify_p99_ms"])
                if item.get("verify_p99_ms") is not None
                else None
            ),
            failure_kind=item.get("failure_kind"),
            spill_read_delta=int(item.get("spill_read_delta", 0)),
            spill_read_bytes_delta=int(item.get("spill_read_bytes_delta", 0)),
            spill_hit_delta=int(item.get("spill_hit_delta", 0)),
            metal_gib=(
                float(item["metal_gib"]) if item.get("metal_gib") is not None else None
            ),
        )

    base = tuple(_sample(x) for x in raw["base_runs"])
    cand = tuple(_sample(x) for x in raw["cand_runs"])
    if len(base) != 2 or len(cand) != 2:
        raise ValueError("each tetrad requires exactly 2 base_runs and 2 cand_runs")
    return TetradResult(
        workload_id=str(raw["workload_id"]),
        order=str(raw["order"]),
        base_runs=(base[0], base[1]),
        cand_runs=(cand[0], cand[1]),
        repeats=int(raw.get("repeats", 0)),
        thermally_inconclusive=bool(raw.get("thermally_inconclusive", False)),
    )


def evaluate_json_file(
    input_path: Path,
    *,
    min_tetrads: int = DEFAULT_MIN_TETRADS,
    mini_shortfall_gib: float | None = None,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Load recorded Phase 0 tetrad JSON and produce full cell + Materiality Gate report."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    raw_cells = payload.get("cells", {})
    reports: dict[str, dict[str, Any]] = {}
    for cell_name, cell_data in raw_cells.items():
        tetrads = [_tetrad_from_dict(t) for t in cell_data.get("tetrads", [])]
        require_cold = bool(cell_data.get("require_cand_cold_reads", True))
        reports[cell_name] = evaluate_cell(
            cell_name,
            tetrads,
            min_tetrads=min_tetrads,
            require_cand_cold_reads=require_cold,
            bootstrap_draws=bootstrap_draws,
        )
    shortfall = (
        mini_shortfall_gib
        if mini_shortfall_gib is not None
        else float(payload.get("mini_4x256k_shortfall_gib", 0.0))
    )
    required = tuple(payload.get("required_cells", ("128k", "256k")))
    gate = evaluate_materiality_gate(
        reports,
        mini_4x256k_shortfall_gib=shortfall,
        required_cells=required,
    )
    return {"cells": reports, "materiality_gate": gate}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 0 Qwen4 KV-spill benchmark planner and Materiality Gate evaluator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser("plan", help="Generate a validated ABBA/BAAB tetrad schedule.")
    plan_cmd.add_argument("--cell", required=True)
    plan_cmd.add_argument("--prompt-tokens", type=int, required=True)
    plan_cmd.add_argument("--max-output-tokens", type=int, required=True)
    plan_cmd.add_argument("--workloads", type=int, default=DEFAULT_MIN_TETRADS)
    plan_cmd.add_argument("--seed", type=int, default=42)

    eval_cmd = sub.add_parser("evaluate", help="Evaluate recorded Phase 0 tetrad results JSON.")
    eval_cmd.add_argument("--input", type=Path, required=True)
    eval_cmd.add_argument("--output", type=Path, default=None)
    eval_cmd.add_argument("--min-tetrads", type=int, default=DEFAULT_MIN_TETRADS)
    eval_cmd.add_argument("--mini-shortfall-gib", type=float, default=None)
    eval_cmd.add_argument("--bootstrap-draws", type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.command == "plan":
        validate_workload_budget(args.prompt_tokens, args.max_output_tokens)
        orders = plan_tetrad_orders(args.workloads, seed=args.seed)
        schedule = [
            {
                "workload_id": f"{args.cell}-w{idx:02d}",
                "cell": args.cell,
                "prompt_tokens": args.prompt_tokens,
                "max_output_tokens": args.max_output_tokens,
                "order": order,
            }
            for idx, order in enumerate(orders)
        ]
        print(json.dumps({"cell": args.cell, "tetrads": schedule}, indent=2))
        return 0

    report = evaluate_json_file(
        args.input,
        min_tetrads=args.min_tetrads,
        mini_shortfall_gib=args.mini_shortfall_gib,
        bootstrap_draws=args.bootstrap_draws,
    )
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
