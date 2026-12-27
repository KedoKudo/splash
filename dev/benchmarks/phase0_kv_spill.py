#!/usr/bin/env python3
"""Phase 0 Qwen4 KV-spill live runner, manifest validator, and Materiality Gate evaluator.

Drives dedicated `splash serve-native` processes across two builds (stock 1.9.2
at 9b9c018a vs candidate branch), decodes real wire `StatusJsonEvent` and
`DoneEvent` payloads, computes pure decode throughput from `DoneEvent.decode_micros`,
validates real `/status` golden JSON paths and concurrent 4 x 256K Mac mini
memory-admission receipts, enforces continuous mid-arm thermal/CPU monitoring,
and evaluates two-stage completion/ratio statistics without ln(0).
"""

from __future__ import annotations

import argparse
import array
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

STOCK_BASE_COMMIT = "9b9c018a3c98277a1c245917b24a96858ec18f5a"
MAX_LOGICAL_TOKENS = 1_048_576
MINI_4X256K_TOKENS_PER_LANE = 262_144
MINI_4X256K_LANES = 4
MINI_MACHINE_ID = "Mac17,16"
DEFAULT_MIN_TETRADS = 24
MAX_THERMAL_REPEATS = 2
FOREIGN_CPU_LIMIT_PERCENT = 24.0
BOOTSTRAP_DRAWS = 10_000
MATERIALITY_RATIO_THRESHOLD = 0.95
MINI_SHORTFALL_BYTES_THRESHOLD = 1 << 30
HOT_THERMAL_STATES = ("serious", "critical")
MEMORY_CAPACITY_FAILURE_KINDS = frozenset({"memory_capacity_admission", "oom"})
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
STOCK_ARMS = frozenset({"stock_resident", "stock_forced_spill", "nvfp4_padded"})
SPILL_ARMS = frozenset({"stock_forced_spill", "nvfp4_padded", "nvfp4_compact"})
RESIDENT_ARMS = frozenset({"stock_resident", "candidate_flags_off"})
ALL_ARMS = STOCK_ARMS | SPILL_ARMS | RESIDENT_ARMS
REQUIRED_MINI_LEDGER_KEYS = (
    "kv_base_bytes",
    "kv_index_bytes",
    "block_cache_bytes",
    "history_stream_bytes",
    "runway_bytes",
    "speculative_scratch_bytes",
    "hard_budget_bytes",
    "required_bytes",
    "shortfall_bytes",
)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _commit_matches(actual: str, expected: str) -> bool:
    if not isinstance(actual, str) or len(actual) < 8:
        return False
    return expected.startswith(actual.lower()) or actual.lower().startswith(
        expected[:8].lower()
    )


@dataclasses.dataclass(frozen=True)
class RunSample:
    ok: bool
    tokens_per_second: float
    verify_p99_ms: float | None = None
    failure_kind: str | None = None
    memory_capacity_receipt_verified: bool = False
    prefill_micros: int = 0
    decode_micros: int = 0
    wall_micros: int = 0
    prompt_tokens_actual: int = 0
    completion_tokens_actual: int = 0
    finish_reason: str = "length"
    bounded: bool = False
    spill_read_delta: int = 0
    spill_read_bytes_delta: int = 0
    spill_hits_delta: int = 0
    spill_read_failures_delta: int = 0
    spilled_pages: int = 0
    index_pages: int = 0
    write_through_pages_delta: int = 0
    spill_requests_delta: int = 0
    converted_requests_delta: int = 0
    disk_read_bytes_delta: int | None = None
    metal_gib: float | None = None
    verify_rows_observed: str = "all"
    kv_format_observed: str = "int8"
    slot_bytes_observed: int | None = None
    cache_salt: str = ""


@dataclasses.dataclass(frozen=True)
class TetradAttempt:
    attempt_index: int
    quiet: bool
    probe_errors: tuple[str, ...]
    base_runs: tuple[RunSample, RunSample]
    cand_runs: tuple[RunSample, RunSample]


@dataclasses.dataclass(frozen=True)
class TetradResult:
    workload_id: str
    order: str
    base_runs: tuple[RunSample, RunSample]
    cand_runs: tuple[RunSample, RunSample]
    repeats: int = 0
    thermally_inconclusive: bool = False
    attempts: tuple[TetradAttempt, ...] = ()


@dataclasses.dataclass(frozen=True)
class EnvironmentSample:
    thermal_ok: bool
    thermal_reason: str
    foreign_cpu_percent: float
    cpu_ok: bool
    runtime_thermal_ok: bool = True
    runtime_thermal_state: str = "nominal"
    probe_error: str = ""

    @property
    def quiet(self) -> bool:
        return (
            not self.probe_error
            and self.thermal_ok
            and self.cpu_ok
            and self.runtime_thermal_ok
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_manifest_sha256(manifest: dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Persist JSON atomically via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def redact_command(command: Sequence[str]) -> list[str]:
    """Redact user-specific paths or long argument values before logging."""
    redacted: list[str] = []
    home = str(Path.home())
    for arg in command:
        cleaned = arg.replace(home, "~") if home else arg
        if len(cleaned) > 120:
            cleaned = cleaned[:56] + "..." + cleaned[-40:]
        redacted.append(cleaned)
    return redacted


def validate_workload_budget(prompt_tokens: int, max_output_tokens: int) -> None:
    """Enforce strict integer positive token counts within the 1,048,576-token ceiling."""
    if not _is_strict_int(prompt_tokens) or not _is_strict_int(max_output_tokens):
        raise ValueError("prompt_tokens and max_output_tokens must be strict integers")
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


def frozen_prompt_tokens(
    prompt_tokens: int, *, prompt_seed: int, token_ids: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Return identical frozen prompt token IDs for all 4 runs of a tetrad (arm/time independent)."""
    if token_ids is not None:
        if len(token_ids) != prompt_tokens or not all(
            _is_strict_int(t) and t >= 0 for t in token_ids
        ):
            raise ValueError(
                "frozen token_ids must have exact length prompt_tokens of nonnegative ints"
            )
        return tuple(token_ids)
    rng = random.Random(prompt_seed)
    return tuple(rng.randrange(1000, 31_000) for _ in range(prompt_tokens))


def plan_tetrad_orders(n_workloads: int, seed: int = 42) -> list[str]:
    """Return balanced randomized ABBA/BAAB orders for n_workloads tetrads."""
    if not _is_strict_int(n_workloads) or n_workloads <= 0:
        raise ValueError("n_workloads must be a positive integer")
    rng = random.Random(seed)
    half = n_workloads // 2
    orders = ["ABBA"] * half + ["BAAB"] * (n_workloads - half)
    rng.shuffle(orders)
    return orders


def build_native_command(
    binary: str | Path,
    model_root: str | Path,
    arm: str,
    *,
    max_context: int | str = MAX_LOGICAL_TOKENS,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int | None = 32 * (1 << 30),
    cache_dir: str | Path | None = None,
    max_concurrent_requests: int = 1,
    kv_format: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build exact `splash serve-native` CLI arguments matching NativeArguments.cpp."""
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown Phase 0 benchmark arm: {arm!r}")
    if max_context != "auto":
        if (
            not _is_strict_int(max_context)
            or max_context <= 0
            or max_context > MAX_LOGICAL_TOKENS
        ):
            raise ValueError(f"invalid max_context: {max_context!r}")
    if not _is_strict_int(max_concurrent_requests) or not (
        1 <= max_concurrent_requests <= 16
    ):
        raise ValueError("max_concurrent_requests must be an integer in [1, 16]")

    resolved_format = kv_format
    if resolved_format is None:
        resolved_format = (
            "nvfp4" if arm in ("nvfp4_padded", "nvfp4_compact") else "int8"
        )
    if resolved_format not in ("int8", "bf16", "nvfp4", "q4_gs32_zpf16"):
        raise ValueError(f"unsupported kv_format: {resolved_format!r}")

    cmd = [
        str(binary),
        "serve-native",
        str(model_root),
        str(max_context),
        str(max_memory_bytes),
    ]
    if max_cache_disk_bytes is not None:
        if not _is_strict_int(max_cache_disk_bytes) or max_cache_disk_bytes < 0:
            raise ValueError("max_cache_disk_bytes must be a nonnegative integer")
        cmd.append(str(max_cache_disk_bytes))

    cmd += [
        "--kv-format",
        resolved_format,
        "--verify-rows",
        "all",
        "--max-concurrent-requests",
        str(max_concurrent_requests),
    ]
    if arm in SPILL_ARMS:
        cmd += ["--kv-spill", "always"]
    if cache_dir is not None:
        cmd += ["--persistent-cache", "on", "--cache-dir", str(cache_dir)]
    cmd.extend(extra_args)
    return cmd


def _forbidden_roots() -> tuple[Path, ...]:
    roots = [
        Path("/").resolve(),
        Path("/tmp").resolve(),
        Path("/var/tmp").resolve(),
        Path.home().resolve(),
        (Path.home() / ".cache").resolve(),
        (Path.home() / "Library" / "Caches").resolve(),
    ]
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        roots.append(Path(tmpdir).resolve())
    return tuple(roots)


def create_owned_scratch_root(prefix: str = "splash-phase0-") -> Path:
    """Create a fresh benchmark-owned private scratch directory."""
    return Path(tempfile.mkdtemp(prefix=prefix)).resolve()


def safe_cleanup_owned_path(target: Path, owned_root: Path) -> bool:
    """Delete target ONLY if owned_root is private and target resolves strictly inside it."""
    resolved_root = owned_root.resolve()
    resolved_target = target.resolve()
    for forbidden in _forbidden_roots():
        if resolved_root == forbidden or resolved_target == forbidden:
            raise ValueError(
                f"refusing cleanup of shared or protected path: {resolved_target}"
            )
    if not resolved_root.name.startswith("splash-phase0-"):
        raise ValueError(
            f"refusing cleanup outside a splash-phase0-* scratch root: {resolved_root}"
        )
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(
            f"refusing cleanup of {resolved_target}: outside owned root {resolved_root}"
        )
    if not resolved_target.exists():
        return False
    if resolved_target.is_dir():
        shutil.rmtree(resolved_target)
    else:
        resolved_target.unlink()
    return True


def check_no_conflicting_splash_processes(
    ps_output: str, own_pids: set[int]
) -> list[str]:
    """Return any conflicting splash / serve-native processes outside own_pids."""
    if not ps_output or not ps_output.strip():
        raise RuntimeError("empty process listing while checking for running Splash")
    conflicts: list[str] = []
    for line in ps_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in own_pids:
            continue
        command = parts[1]
        if "serve-native" in command or re.search(r"(?:^|/|\s)splash(?:\s|$)", command):
            conflicts.append(f"pid={pid}: {command}")
    return conflicts


def dig(document: dict[str, Any], path: str) -> Any:
    """Traverse a dotted key path in a /status JSON dictionary."""
    current: Any = document
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _strict_int_field(document: dict[str, Any], path: str) -> int | None:
    value = dig(document, path)
    return value if _is_strict_int(value) else None


def decode_status_event(event: Any) -> dict[str, Any]:
    """Decode a real `server.protocol.StatusJsonEvent` carrying `.json` bytes."""
    raw = getattr(event, "json", None)
    if isinstance(raw, (bytes, bytearray)):
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("StatusJsonEvent.json did not decode to a JSON object")
        return parsed
    raise RuntimeError(
        f"expected StatusJsonEvent with .json bytes, got {type(event).__name__}"
    )


def verify_status_delta(
    before_status: dict[str, Any],
    after_status: dict[str, Any],
    *,
    mode: str,
    before_instance_id: str | None = None,
    after_instance_id: str | None = None,
    expected_kv_format: str | None = None,
    expected_model_sha256: str | None = None,
    expected_layout_sha256: str | None = None,
    expected_slot_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify real golden /status paths (Status.cpp:360-408 & MemoryPlan.cpp:65-130).

    Checks `identity.cache.build_id`, `identity.kv.format`, `identity.kv.target_model_sha256`,
    `memory_plan.budget.kv_spill.slot_bytes`, plural `block_cache.hits`, singular
    `block_cache.read`, `read_failures == 0`, logical vs `disk.read_bytes`, cold-spill
    residency on spill runs, and zero hidden spill on resident runs.
    """
    if mode not in ("spill", "resident"):
        raise ValueError(f"mode must be 'spill' or 'resident', got {mode!r}")

    def _fail(reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "valid": False,
            "reason": reason,
            "read_delta": 0,
            "logical_read_bytes_delta": 0,
            "disk_read_bytes_delta": None,
            "hits_delta": 0,
            "read_failures_delta": 0,
            "spilled_pages": 0,
            "index_pages": 0,
            "write_through_pages_delta": 0,
            "spill_requests_delta": 0,
            "converted_requests_delta": 0,
            "slot_bytes_observed": None,
            "build_id": None,
            "kv_format": None,
        }
        if extra:
            payload.update(extra)
        return payload

    if (
        before_instance_id is not None
        and after_instance_id is not None
        and before_instance_id != after_instance_id
    ):
        return _fail("engine instance/generation changed between status snapshots")

    build_id = dig(after_status, "identity.cache.build_id")
    if not isinstance(build_id, str) or not build_id:
        return _fail("missing identity.cache.build_id in /status")

    if after_status.get("verify_rows") != "all":
        return _fail(
            f"expected status verify_rows='all', observed {after_status.get('verify_rows')!r}"
        )

    observed_fmt = dig(after_status, "identity.kv.format")
    if not isinstance(observed_fmt, str) or not observed_fmt:
        return _fail("missing identity.kv.format in /status")
    if expected_kv_format is not None and observed_fmt != expected_kv_format:
        return _fail(
            f"identity.kv.format mismatch: expected {expected_kv_format!r}, observed {observed_fmt!r}"
        )

    observed_model_sha = dig(after_status, "identity.kv.target_model_sha256")
    if (
        expected_model_sha256 is not None
        and observed_model_sha != expected_model_sha256
    ):
        return _fail(
            f"identity.kv.target_model_sha256 mismatch: expected {expected_model_sha256!r}, "
            f"observed {observed_model_sha!r}"
        )

    observed_layout_sha = dig(after_status, "identity.cache.loaded_model_layout_sha256")
    if (
        expected_layout_sha256 is not None
        and observed_layout_sha != expected_layout_sha256
    ):
        return _fail(
            f"identity.cache.loaded_model_layout_sha256 mismatch: expected {expected_layout_sha256!r}, "
            f"observed {observed_layout_sha!r}"
        )

    slot_bytes_observed = _strict_int_field(
        after_status, "memory_plan.budget.kv_spill.slot_bytes"
    )
    if expected_slot_bytes is not None:
        if slot_bytes_observed != expected_slot_bytes:
            return _fail(
                f"memory_plan.budget.kv_spill.slot_bytes mismatch (possible swapped build): "
                f"expected {expected_slot_bytes}, observed {slot_bytes_observed}"
            )

    disk_read_b = _strict_int_field(before_status, "disk.read_bytes")
    disk_read_a = _strict_int_field(after_status, "disk.read_bytes")
    disk_read_delta = (
        disk_read_a - disk_read_b
        if disk_read_b is not None and disk_read_a is not None
        else None
    )
    if disk_read_delta is not None and disk_read_delta < 0:
        return _fail("negative disk.read_bytes delta (status reset between snapshots)")

    has_before_spill = isinstance(before_status.get("kv_spill"), dict)
    has_after_spill = isinstance(after_status.get("kv_spill"), dict)
    if mode == "resident" and not has_before_spill and not has_after_spill:
        return {
            "valid": True,
            "reason": "",
            "read_delta": 0,
            "logical_read_bytes_delta": 0,
            "disk_read_bytes_delta": disk_read_delta,
            "hits_delta": 0,
            "read_failures_delta": 0,
            "spilled_pages": 0,
            "index_pages": 0,
            "write_through_pages_delta": 0,
            "spill_requests_delta": 0,
            "converted_requests_delta": 0,
            "slot_bytes_observed": slot_bytes_observed,
            "build_id": build_id,
            "kv_format": observed_fmt,
        }

    if not (has_before_spill and has_after_spill):
        return _fail("missing kv_spill section in before or after /status")

    read_b = _strict_int_field(before_status, "kv_spill.block_cache.read")
    read_a = _strict_int_field(after_status, "kv_spill.block_cache.read")
    bytes_b = _strict_int_field(before_status, "kv_spill.block_cache.read_bytes")
    bytes_a = _strict_int_field(after_status, "kv_spill.block_cache.read_bytes")
    hits_b = _strict_int_field(before_status, "kv_spill.block_cache.hits")
    hits_a = _strict_int_field(after_status, "kv_spill.block_cache.hits")
    fail_b = _strict_int_field(before_status, "kv_spill.block_cache.read_failures")
    fail_a = _strict_int_field(after_status, "kv_spill.block_cache.read_failures")
    wt_b = _strict_int_field(before_status, "kv_spill.write_through.pages")
    wt_a = _strict_int_field(after_status, "kv_spill.write_through.pages")
    sp_req_b = _strict_int_field(before_status, "kv_spill.requests.spill")
    sp_req_a = _strict_int_field(after_status, "kv_spill.requests.spill")
    conv_b = _strict_int_field(before_status, "kv_spill.requests.converted")
    conv_a = _strict_int_field(after_status, "kv_spill.requests.converted")
    spilled_b = _strict_int_field(before_status, "kv_spill.pages.spilled")
    spilled_a = _strict_int_field(after_status, "kv_spill.pages.spilled")
    index_a = _strict_int_field(after_status, "kv_spill.pages.index")

    required_fields = (
        read_b,
        read_a,
        bytes_b,
        bytes_a,
        hits_b,
        hits_a,
        fail_b,
        fail_a,
        wt_b,
        wt_a,
        sp_req_b,
        sp_req_a,
        conv_b,
        conv_a,
        spilled_b,
        spilled_a,
        index_a,
    )
    if any(v is None for v in required_fields):
        return _fail(
            "missing required kv_spill / block_cache fields (plural hits, singular read)"
        )

    assert read_b is not None and read_a is not None
    assert bytes_b is not None and bytes_a is not None
    assert hits_b is not None and hits_a is not None
    assert fail_b is not None and fail_a is not None
    assert wt_b is not None and wt_a is not None
    assert sp_req_b is not None and sp_req_a is not None
    assert conv_b is not None and conv_a is not None
    assert spilled_b is not None and spilled_a is not None
    assert index_a is not None

    read_delta = read_a - read_b
    bytes_delta = bytes_a - bytes_b
    hits_delta = hits_a - hits_b
    fail_delta = fail_a - fail_b
    wt_delta = wt_a - wt_b
    sp_req_delta = sp_req_a - sp_req_b
    conv_delta = conv_a - conv_b

    metrics = {
        "read_delta": read_delta,
        "logical_read_bytes_delta": bytes_delta,
        "disk_read_bytes_delta": disk_read_delta,
        "hits_delta": hits_delta,
        "read_failures_delta": fail_delta,
        "spilled_pages": spilled_a,
        "index_pages": index_a,
        "write_through_pages_delta": wt_delta,
        "spill_requests_delta": sp_req_delta,
        "converted_requests_delta": conv_delta,
        "slot_bytes_observed": slot_bytes_observed,
        "build_id": build_id,
        "kv_format": observed_fmt,
    }

    if any(
        d < 0
        for d in (
            read_delta,
            bytes_delta,
            hits_delta,
            fail_delta,
            wt_delta,
            sp_req_delta,
            conv_delta,
        )
    ):
        return _fail(
            "negative kv_spill counter delta (status reset between snapshots)", metrics
        )

    if fail_delta > 0:
        return _fail(
            f"kv_spill block_cache recorded {fail_delta} read failure(s)", metrics
        )

    if mode == "spill":
        if read_delta <= 0 or bytes_delta <= 0:
            return _fail(
                "spill arm recorded zero cold block_cache.read or read_bytes (warm-only hits rejected)",
                metrics,
            )
        if spilled_a <= 0 and index_a <= 0:
            return _fail(
                "spill arm reported zero spilled/index pages in kv_spill.pages", metrics
            )
        if sp_req_delta <= 0 and conv_delta <= 0:
            return _fail(
                "spill arm recorded zero spill or converted requests in kv_spill.requests",
                metrics,
            )
    else:
        if (
            read_delta > 0
            or bytes_delta > 0
            or wt_delta > 0
            or sp_req_delta > 0
            or conv_delta > 0
            or spilled_a > spilled_b
        ):
            return _fail("resident arm exhibited hidden KV spill activity", metrics)

    return {"valid": True, "reason": "", **metrics}


def parse_pmset_therm(output: str) -> tuple[bool, str]:
    """Fail-closed parser for `pmset -g therm` output."""
    if not output or not output.strip():
        return False, "probe_error: empty pmset -g therm output"
    lower = output.lower()
    for state in HOT_THERMAL_STATES:
        if re.search(rf"\b{state}\b", lower):
            return False, f"thermal state {state}"
    speed_match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", output)
    level_match = re.search(r"Thermal_Level\s*=\s*(\d+)", output)
    no_warning = "no thermal warning level has been recorded" in lower
    if speed_match is None and level_match is None and not no_warning:
        return False, "probe_error: unparseable pmset -g therm output"
    if speed_match is not None and int(speed_match.group(1)) < 100:
        return False, f"CPU_Speed_Limit={speed_match.group(1)}"
    if level_match is not None and int(level_match.group(1)) > 0:
        return False, f"Thermal_Level={level_match.group(1)}"
    return True, "nominal"


def parse_foreign_cpu_percent(ps_output: str, own_pids: set[int]) -> float:
    """Fail-closed parser summing %CPU of processes outside own_pids from `ps -axo pid=,%cpu=`."""
    if not ps_output or not ps_output.strip():
        raise ValueError("empty ps output")
    total = 0.0
    parsed_rows = 0
    for line in ps_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            cpu = float(parts[1])
        except ValueError:
            continue
        if not math.isfinite(cpu) or cpu < 0.0:
            raise ValueError(f"invalid CPU reading in ps output: {line!r}")
        parsed_rows += 1
        if pid not in own_pids:
            total += cpu
    if parsed_rows == 0:
        raise ValueError("no valid process rows parsed from ps output")
    return total


def probe_macos_environment(
    own_pids_provider: Callable[[], set[int]] | set[int] | None = None,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    *,
    timeout_s: float = 5.0,
) -> EnvironmentSample:
    """Fail-closed macOS thermal, runtime thermal_state, and dynamic foreign-CPU probe."""
    if callable(own_pids_provider):
        pids = set(own_pids_provider())
    else:
        pids = set(own_pids_provider or set())
    pids.add(os.getpid())

    try:
        therm = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason="probe_error",
            foreign_cpu_percent=math.inf,
            cpu_ok=False,
            probe_error=f"pmset failed: {error}",
        )
    if therm.returncode != 0:
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason="probe_error",
            foreign_cpu_percent=math.inf,
            cpu_ok=False,
            probe_error=f"pmset exited {therm.returncode}",
        )
    thermal_ok, thermal_reason = parse_pmset_therm(therm.stdout + "\n" + therm.stderr)
    if thermal_reason.startswith("probe_error:"):
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason=thermal_reason,
            foreign_cpu_percent=math.inf,
            cpu_ok=False,
            probe_error=thermal_reason,
        )

    try:
        ps = subprocess.run(
            ["ps", "-axo", "pid=,%cpu="],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if ps.returncode != 0:
            raise RuntimeError(f"ps exited {ps.returncode}")
        foreign_cpu = parse_foreign_cpu_percent(ps.stdout, pids)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        return EnvironmentSample(
            thermal_ok=thermal_ok,
            thermal_reason=thermal_reason,
            foreign_cpu_percent=math.inf,
            cpu_ok=False,
            probe_error=f"ps probe failed: {error}",
        )

    runtime_thermal_ok = True
    runtime_thermal_state = "nominal"
    if status_provider is not None:
        try:
            st = status_provider()
            state = st.get("thermal_state")
            if not isinstance(state, str) or not state:
                raise ValueError("missing thermal_state in /status")
            runtime_thermal_state = state.lower()
            runtime_thermal_ok = runtime_thermal_state not in HOT_THERMAL_STATES
        except Exception as error:
            return EnvironmentSample(
                thermal_ok=thermal_ok,
                thermal_reason=thermal_reason,
                foreign_cpu_percent=foreign_cpu,
                cpu_ok=foreign_cpu < FOREIGN_CPU_LIMIT_PERCENT,
                runtime_thermal_ok=False,
                runtime_thermal_state="unknown",
                probe_error=f"runtime thermal probe failed: {error}",
            )

    return EnvironmentSample(
        thermal_ok=thermal_ok,
        thermal_reason=thermal_reason,
        foreign_cpu_percent=foreign_cpu,
        cpu_ok=foreign_cpu < FOREIGN_CPU_LIMIT_PERCENT,
        runtime_thermal_ok=runtime_thermal_ok,
        runtime_thermal_state=runtime_thermal_state,
    )


def _valid_positive_rate(sample: RunSample) -> bool:
    return (
        sample.ok
        and _is_finite_number(sample.tokens_per_second)
        and sample.tokens_per_second > 0.0
    )


def _sample_failure_reason(sample: RunSample, *, mode: str) -> str | None:
    if not sample.ok:
        return sample.failure_kind or "run_failed"
    if not _valid_positive_rate(sample):
        return "nonpositive_rate"
    if sample.bounded:
        return "context_clipped"
    if sample.finish_reason != "length":
        return f"premature_finish_{sample.finish_reason}"
    if sample.verify_rows_observed != "all":
        return "verify_rows_mismatch"
    if sample.spill_read_failures_delta > 0:
        return "spill_read_failure"
    if mode == "spill":
        if sample.spill_read_delta <= 0 or sample.spill_read_bytes_delta <= 0:
            return "missing_spill_delta"
        if sample.spilled_pages <= 0 and sample.index_pages <= 0:
            return "missing_spilled_pages"
    elif mode == "resident":
        if (
            sample.spill_read_delta > 0
            or sample.spill_read_bytes_delta > 0
            or sample.write_through_pages_delta > 0
            or sample.spill_requests_delta > 0
            or sample.converted_requests_delta > 0
            or sample.spilled_pages > 0
        ):
            return "resident_hidden_spill"
    return None


def _attempt_has_stage_a_fault(
    base_runs: Sequence[RunSample],
    cand_runs: Sequence[RunSample],
    *,
    base_mode: str,
    cand_mode: str,
) -> bool:
    return any(
        _sample_failure_reason(r, mode=base_mode) is not None for r in base_runs
    ) or any(_sample_failure_reason(r, mode=cand_mode) is not None for r in cand_runs)


def run_tetrad_with_guard(
    workload_id: str,
    order: str,
    execute_arm: Callable[[str, int], RunSample],
    probe_env: Callable[[], EnvironmentSample],
    *,
    max_repeats: int = MAX_THERMAL_REPEATS,
    poll_interval_s: float = 0.25,
    base_mode: str = "resident",
    cand_mode: str = "spill",
    on_attempt_complete: Callable[[TetradAttempt], None] | None = None,
) -> TetradResult:
    """Run one symmetric ABBA/BAAB tetrad with continuous mid-arm thermal/CPU polling.

    Carries explicit `base_mode` and `cand_mode` (supporting spilling NVFP4 A vs
    spilling NVFP4 B), persists every attempt via `on_attempt_complete`, drains
    monitor threads cleanly on any exception, and never masks Stage A faults.
    """
    if order not in ("ABBA", "BAAB"):
        raise ValueError(f"invalid tetrad order: {order!r}")
    if not _is_strict_int(max_repeats) or not (0 <= max_repeats <= MAX_THERMAL_REPEATS):
        raise ValueError(f"max_repeats must be in [0, {MAX_THERMAL_REPEATS}]")

    attempts: list[TetradAttempt] = []
    for attempt_index in range(max_repeats + 1):
        base_samples: list[RunSample] = []
        cand_samples: list[RunSample] = []
        quiet = True
        probe_errors: list[str] = []

        for slot_idx, arm_letter in enumerate(order):
            before_env = probe_env()
            if not before_env.quiet:
                quiet = False
                if before_env.probe_error:
                    probe_errors.append(before_env.probe_error)

            stop_poll = threading.Event()
            mid_lock = threading.Lock()

            def _poll_loop() -> None:
                nonlocal quiet
                while not stop_poll.wait(poll_interval_s):
                    sample_env = probe_env()
                    if not sample_env.quiet:
                        with mid_lock:
                            quiet = False
                            if sample_env.probe_error:
                                probe_errors.append(sample_env.probe_error)

            poller = threading.Thread(target=_poll_loop, daemon=True)
            poller.start()
            try:
                sample = execute_arm(arm_letter, slot_idx)
            finally:
                stop_poll.set()
                poller.join(timeout=max(2.0, poll_interval_s * 6.0))

            after_env = probe_env()
            if not after_env.quiet:
                with mid_lock:
                    quiet = False
                    if after_env.probe_error:
                        probe_errors.append(after_env.probe_error)

            if arm_letter == "A":
                base_samples.append(sample)
            else:
                cand_samples.append(sample)

        attempt = TetradAttempt(
            attempt_index=attempt_index,
            quiet=quiet,
            probe_errors=tuple(probe_errors),
            base_runs=(base_samples[0], base_samples[1]),
            cand_runs=(cand_samples[0], cand_samples[1]),
        )
        attempts.append(attempt)
        if on_attempt_complete is not None:
            on_attempt_complete(attempt)

        if _attempt_has_stage_a_fault(
            attempt.base_runs,
            attempt.cand_runs,
            base_mode=base_mode,
            cand_mode=cand_mode,
        ):
            return TetradResult(
                workload_id=workload_id,
                order=order,
                base_runs=attempt.base_runs,
                cand_runs=attempt.cand_runs,
                repeats=attempt_index,
                thermally_inconclusive=False,
                attempts=tuple(attempts),
            )

        if quiet:
            return TetradResult(
                workload_id=workload_id,
                order=order,
                base_runs=attempt.base_runs,
                cand_runs=attempt.cand_runs,
                repeats=attempt_index,
                thermally_inconclusive=False,
                attempts=tuple(attempts),
            )

    last = attempts[-1]
    return TetradResult(
        workload_id=workload_id,
        order=order,
        base_runs=last.base_runs,
        cand_runs=last.cand_runs,
        repeats=max_repeats,
        thermally_inconclusive=True,
        attempts=tuple(attempts),
    )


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
    """Compute geometric mean ratio, one-sided 95% bounds (q=0.05/0.95), and two-sided CI."""
    n = len(log_diffs)
    if n == 0:
        raise ValueError("log_diffs must be non-empty")
    if not _is_strict_int(draws) or draws <= 0:
        raise ValueError("draws must be a positive integer")
    if not (_is_finite_number(alpha) and 0.0 < alpha < 1.0):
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
    lower_95 = math.exp(_percentile(boot_means, 0.05))
    upper_95 = math.exp(_percentile(boot_means, 0.95))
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
    base_mode: str = "resident",
    cand_mode: str = "spill",
    alpha: float = 0.05,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260420,
) -> dict[str, Any]:
    """Run strict two-stage Stage A (feasibility/validity) and Stage B (ratio) evaluation.

    Supports arbitrary (base_mode, cand_mode) pairs (e.g. resident vs spill, or spill vs spill
    for NVFP4 Padded vs Compact) and derives evaluated finals strictly from the attempt ledger
    when attempts are present (rejecting altered or zeroed finals).
    """
    if not tetrads:
        return {
            "cell": cell_name,
            "verdict": "HOLD_INCOMPLETE",
            "n_attempted": 0,
            "n_complete": 0,
            "stage_a": {"reason": "no tetrads recorded"},
            "stage_b": None,
        }

    seen_ids: set[str] = set()
    derived_finals: list[
        tuple[TetradResult, tuple[RunSample, RunSample], tuple[RunSample, RunSample]]
    ] = []

    for tetrad in tetrads:
        if tetrad.workload_id in seen_ids:
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "stage_a": {"reason": f"duplicate workload_id {tetrad.workload_id!r}"},
                "stage_b": None,
            }
        seen_ids.add(tetrad.workload_id)
        if tetrad.order not in ("ABBA", "BAAB"):
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "stage_a": {"reason": f"invalid tetrad order {tetrad.order!r}"},
                "stage_b": None,
            }
        if not _is_strict_int(tetrad.repeats) or tetrad.repeats < 0:
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "stage_a": {"reason": f"invalid repeats count {tetrad.repeats!r}"},
                "stage_b": None,
            }
        if tetrad.repeats > MAX_THERMAL_REPEATS:
            return {
                "cell": cell_name,
                "verdict": "THERMALLY_INCONCLUSIVE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "stage_a": {
                    "reason": f"workload {tetrad.workload_id} exceeded repeat cap ({tetrad.repeats} > {MAX_THERMAL_REPEATS})"
                },
                "stage_b": None,
            }
        if tetrad.attempts:
            if len(tetrad.attempts) > MAX_THERMAL_REPEATS + 1:
                return {
                    "cell": cell_name,
                    "verdict": "THERMALLY_INCONCLUSIVE",
                    "n_attempted": len(tetrads),
                    "n_complete": 0,
                    "stage_a": {
                        "reason": f"workload {tetrad.workload_id} recorded {len(tetrad.attempts)} attempts (> 3)"
                    },
                    "stage_b": None,
                }
            last_attempt = tetrad.attempts[-1]
            # Reject altered/zeroed top-level finals that diverge from the attempt ledger.
            if (
                tetrad.base_runs != last_attempt.base_runs
                or tetrad.cand_runs != last_attempt.cand_runs
            ):
                return {
                    "cell": cell_name,
                    "verdict": "HOLD_INCOMPLETE",
                    "n_attempted": len(tetrads),
                    "n_complete": 0,
                    "stage_a": {
                        "reason": f"workload {tetrad.workload_id} final runs do not match attempt ledger"
                    },
                    "stage_b": None,
                }
            derived_finals.append(
                (tetrad, last_attempt.base_runs, last_attempt.cand_runs)
            )
        else:
            derived_finals.append((tetrad, tetrad.base_runs, tetrad.cand_runs))

    base_mem_capacity_failures = 0
    base_non_capacity_failures: list[str] = []
    cand_failures: list[str] = []
    cand_rates: list[float] = []
    cand_metal_gibs: list[float] = []
    cand_verify_p99s: list[float] = []
    total_cold_reads = 0
    total_cold_read_bytes = 0
    total_disk_read_bytes = 0
    total_warm_hits = 0

    for tetrad, final_base, final_cand in derived_finals:
        attempt_list = (
            [(a.attempt_index, a.base_runs, a.cand_runs) for a in tetrad.attempts]
            if tetrad.attempts
            else [(0, final_base, final_cand)]
        )
        for att_idx, b_runs, c_runs in attempt_list:
            for run in b_runs:
                reason = _sample_failure_reason(run, mode=base_mode)
                if reason is not None:
                    # ONLY verified MemoryGovernor memory-budget refusal or OOM qualifies as Capacity-Only Rescue.
                    if (
                        reason in MEMORY_CAPACITY_FAILURE_KINDS
                        and run.memory_capacity_receipt_verified
                    ):
                        base_mem_capacity_failures += 1
                    else:
                        base_non_capacity_failures.append(
                            f"{tetrad.workload_id}#a{att_idx}:{reason}"
                        )
            for run in c_runs:
                reason = _sample_failure_reason(run, mode=cand_mode)
                if reason is not None:
                    cand_failures.append(f"{tetrad.workload_id}#a{att_idx}:{reason}")

        for run in final_cand:
            if _sample_failure_reason(run, mode=cand_mode) is None:
                cand_rates.append(run.tokens_per_second)
                total_cold_reads += run.spill_read_delta
                total_cold_read_bytes += run.spill_read_bytes_delta
                total_warm_hits += run.spill_hits_delta
                if run.disk_read_bytes_delta is not None:
                    total_disk_read_bytes += run.disk_read_bytes_delta
                if run.metal_gib is not None and _is_finite_number(run.metal_gib):
                    cand_metal_gibs.append(run.metal_gib)
                if run.verify_p99_ms is not None and _is_finite_number(
                    run.verify_p99_ms
                ):
                    cand_verify_p99s.append(run.verify_p99_ms)

    if base_non_capacity_failures:
        return {
            "cell": cell_name,
            "verdict": "BLOCKED_BASELINE_FAULT",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "stage_a": {
                "reason": "non-memory-capacity or unverified baseline failure",
                "baseline_faults": base_non_capacity_failures,
            },
            "stage_b": None,
        }

    thermally_inconclusive = [
        t.workload_id
        for t in tetrads
        if t.thermally_inconclusive or (t.attempts and not t.attempts[-1].quiet)
    ]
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

    if base_mem_capacity_failures > 0:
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
                "base_memory_capacity_failures": base_mem_capacity_failures,
                "cand_failures": cand_failures,
                "cand_completion_rate": (
                    max(0.0, 1.0 - len(cand_failures) / (2.0 * len(tetrads)))
                ),
                "cand_median_tps": (
                    statistics.median(sorted_rates) if sorted_rates else 0.0
                ),
                "cand_iqr_tps": iqr_tps,
                "cand_max_metal_gib": max(cand_metal_gibs) if cand_metal_gibs else None,
                "cand_p99_verify_ms": (
                    max(cand_verify_p99s) if cand_verify_p99s else None
                ),
                "spill_cold_reads": total_cold_reads,
                "spill_logical_read_bytes": total_cold_read_bytes,
                "disk_read_bytes": total_disk_read_bytes,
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

    # Stage B: all pairs positive, quiet, and valid.
    log_diffs: list[float] = []
    verify_log_diffs: list[float] = []
    for _, final_base, final_cand in derived_finals:
        b1, b2 = final_cand[0].tokens_per_second, final_cand[1].tokens_per_second
        a1, a2 = final_base[0].tokens_per_second, final_base[1].tokens_per_second
        log_diffs.append(0.5 * (math.log(b1 / a1) + math.log(b2 / a2)))
        if (
            final_base[0].verify_p99_ms is not None
            and final_base[1].verify_p99_ms is not None
            and final_cand[0].verify_p99_ms is not None
            and final_cand[1].verify_p99_ms is not None
            and final_base[0].verify_p99_ms > 0
            and final_base[1].verify_p99_ms > 0
            and final_cand[0].verify_p99_ms > 0
            and final_cand[1].verify_p99_ms > 0
        ):
            vb1, vb2 = final_cand[0].verify_p99_ms, final_cand[1].verify_p99_ms
            va1, va2 = final_base[0].verify_p99_ms, final_base[1].verify_p99_ms
            verify_log_diffs.append(0.5 * (math.log(vb1 / va1) + math.log(vb2 / va2)))

    tps_stats = bootstrap_log_ratio_ci(
        log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed
    )
    verify_stats = (
        bootstrap_log_ratio_ci(
            verify_log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed + 1
        )
        if len(verify_log_diffs) == len(derived_finals)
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
            "spill_logical_read_bytes": total_cold_read_bytes,
            "disk_read_bytes": total_disk_read_bytes,
            "spill_warm_hits": total_warm_hits,
        },
        "stage_b": {
            "tokens_per_second_ratio": tps_stats,
            "verify_p99_ms_ratio": verify_stats,
        },
    }


def validate_frozen_manifest(
    manifest: dict[str, Any] | None, *, require_exact_bootstrap_draws: bool = True
) -> list[str]:
    """Validate SHA-256 pinned Phase 0 frozen manifest; returns list of errors."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]

    pin = manifest.get("manifest_sha256")
    if not isinstance(pin, str) or not HEX64_RE.fullmatch(pin):
        errors.append("manifest_sha256 must be a 64-char lowercase hex SHA-256")
    elif pin != canonical_manifest_sha256(manifest):
        errors.append("manifest_sha256 does not match canonical manifest contents")

    required_cells = manifest.get("required_cells")
    if (
        not isinstance(required_cells, list)
        or not required_cells
        or not all(isinstance(c, str) and c for c in required_cells)
    ):
        errors.append("required_cells must be a non-empty list of cell IDs")
    elif len(set(required_cells)) != len(required_cells):
        errors.append("required_cells contains duplicate cell IDs")

    draws = manifest.get("bootstrap_draws")
    if not _is_strict_int(draws) or (
        require_exact_bootstrap_draws and draws != BOOTSTRAP_DRAWS
    ):
        errors.append(f"bootstrap_draws must equal {BOOTSTRAP_DRAWS}")

    arms = manifest.get("arms")
    if not isinstance(arms, dict) or not arms:
        errors.append("arms must be a non-empty object of arm build specs")
    else:
        for arm_id, spec in arms.items():
            if arm_id not in ALL_ARMS:
                errors.append(f"unknown arm_id {arm_id!r}")
                continue
            if not isinstance(spec, dict):
                errors.append(f"arm {arm_id!r} spec must be an object")
                continue
            commit = spec.get("git_commit", "")
            if arm_id in STOCK_ARMS and not _commit_matches(commit, STOCK_BASE_COMMIT):
                errors.append(
                    f"stock arm {arm_id!r} must pin commit {STOCK_BASE_COMMIT[:8]}, got {commit!r}"
                )
            for digest_key in (
                "binary_sha256",
                "metallib_sha256",
                "model_sha256",
                "draft_sha256",
                "tokenizer_sha256",
            ):
                val = spec.get(digest_key)
                if not isinstance(val, str) or not HEX64_RE.fullmatch(val):
                    errors.append(f"arm {arm_id!r} {digest_key} must be 64-char hex")
            for int_key in ("expected_slot_pitch", "expected_slot_bytes"):
                val = spec.get(int_key)
                if not _is_strict_int(val) or val <= 0:
                    errors.append(f"arm {arm_id!r} {int_key} must be a positive int")

    workloads = manifest.get("workloads")
    if not isinstance(workloads, dict) or not workloads:
        errors.append("workloads must be a non-empty map of cell -> workload list")
    elif isinstance(required_cells, list):
        for cell in required_cells:
            items = workloads.get(cell)
            if not isinstance(items, list) or len(items) < DEFAULT_MIN_TETRADS:
                errors.append(
                    f"cell {cell!r} must declare at least {DEFAULT_MIN_TETRADS} distinct workloads"
                )
                continue
            seen: set[str] = set()
            for item in items:
                if not isinstance(item, dict):
                    errors.append(f"cell {cell!r} contains non-object workload")
                    continue
                wid = item.get("workload_id")
                if not isinstance(wid, str) or not wid or wid in seen:
                    errors.append(
                        f"cell {cell!r} has missing or duplicate workload_id {wid!r}"
                    )
                else:
                    seen.add(wid)
                order = item.get("order")
                if order not in ("ABBA", "BAAB"):
                    errors.append(
                        f"workload {wid!r} has invalid tetrad order {order!r}"
                    )
                try:
                    validate_workload_budget(
                        item.get("prompt_tokens"), item.get("max_output_tokens")
                    )
                except ValueError as err:
                    errors.append(f"workload {wid!r}: {err}")

    return errors


def validate_mini_4x256k_receipt(
    receipt: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate a real concurrent 4 x 256K Mac mini stock-9b9c018a spill admission receipt."""
    if not isinstance(receipt, dict):
        return {
            "valid": False,
            "reason": "missing concurrent 4x256K Mac mini admission receipt",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    if receipt.get("synthetic", False):
        return {
            "valid": False,
            "reason": "synthetic 4x256K memory receipt rejected; real concurrent run required",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    if receipt.get("machine_id") != MINI_MACHINE_ID:
        return {
            "valid": False,
            "reason": f"4x256K receipt machine_id must be {MINI_MACHINE_ID!r}, got {receipt.get('machine_id')!r}",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    if not _commit_matches(receipt.get("git_commit", ""), STOCK_BASE_COMMIT):
        return {
            "valid": False,
            "reason": f"4x256K receipt must use stock commit {STOCK_BASE_COMMIT[:8]}",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    if receipt.get("kv_spill_mode") != "always" or receipt.get("verify_rows") != "all":
        return {
            "valid": False,
            "reason": "4x256K receipt must run with --kv-spill always and --verify-rows all",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }

    ledger = receipt.get("memory_ledger")
    if not isinstance(ledger, dict):
        return {
            "valid": False,
            "reason": "4x256K receipt missing physical memory_ledger",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    for key in REQUIRED_MINI_LEDGER_KEYS:
        val = ledger.get(key)
        if not _is_strict_int(val) or val < 0:
            return {
                "valid": False,
                "reason": f"4x256K memory_ledger.{key} must be a nonnegative strict integer",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
    if ledger["hard_budget_bytes"] <= 0:
        return {
            "valid": False,
            "reason": "4x256K memory_ledger.hard_budget_bytes must be positive",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    expected_shortfall = max(0, ledger["required_bytes"] - ledger["hard_budget_bytes"])
    if ledger["shortfall_bytes"] != expected_shortfall:
        return {
            "valid": False,
            "reason": (
                f"4x256K shortfall_bytes ({ledger['shortfall_bytes']}) does not match "
                f"max(0, required_bytes - hard_budget_bytes) ({expected_shortfall})"
            ),
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }

    # Startup MemoryGovernor refusal: attributed startup refusal before lanes start is valid if shortfall > 0.
    startup_refusal = receipt.get("startup_memory_refusal", False)
    if startup_refusal:
        if ledger["shortfall_bytes"] <= 0:
            return {
                "valid": False,
                "reason": "startup_memory_refusal requires positive shortfall_bytes",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
        return {
            "valid": True,
            "reason": "",
            "admitted_all_four": False,
            "verified_shortfall_bytes": ledger["shortfall_bytes"],
            "verified_shortfall_gib": ledger["shortfall_bytes"] / float(1 << 30),
            "admitted_count": 0,
            "refused_capacity_count": MINI_4X256K_LANES,
        }

    lanes = receipt.get("lanes")
    if not isinstance(lanes, list) or len(lanes) != MINI_4X256K_LANES:
        return {
            "valid": False,
            "reason": f"4x256K receipt must contain exactly {MINI_4X256K_LANES} lanes",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }

    salts: set[str] = set()
    starts: list[float] = []
    ends: list[float] = []
    admitted_count = 0
    refused_capacity_count = 0

    for idx, lane in enumerate(lanes):
        if not isinstance(lane, dict):
            return {
                "valid": False,
                "reason": f"lane {idx} entry is not an object",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
        pt = lane.get("prompt_tokens")
        ot = lane.get("max_output_tokens")
        if (
            not _is_strict_int(pt)
            or not _is_strict_int(ot)
            or pt + ot != MINI_4X256K_TOKENS_PER_LANE
        ):
            return {
                "valid": False,
                "reason": f"lane {idx} must total {MINI_4X256K_TOKENS_PER_LANE} tokens (256K)",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
        salt = lane.get("cache_salt")
        if not isinstance(salt, str) or not salt or salt in salts:
            return {
                "valid": False,
                "reason": f"lane {idx} missing unique unshared cache_salt",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
        salts.add(salt)

        st = lane.get("start_ts")
        en = lane.get("end_ts")
        if not (_is_finite_number(st) and _is_finite_number(en) and en > st):
            return {
                "valid": False,
                "reason": f"lane {idx} has invalid start_ts/end_ts timestamps",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }
        starts.append(float(st))
        ends.append(float(en))

        outcome = lane.get("outcome")
        if outcome == "admitted":
            admitted_count += 1
        elif outcome in ("memory_capacity_admission", "oom"):
            refused_capacity_count += 1
        else:
            return {
                "valid": False,
                "reason": f"lane {idx} has unexpected outcome {outcome!r}",
                "admitted_all_four": False,
                "verified_shortfall_bytes": None,
                "verified_shortfall_gib": None,
            }

    if max(starts) >= min(ends):
        return {
            "valid": False,
            "reason": "4x256K lanes did not overlap concurrently (serialized run rejected)",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }

    shortfall_bytes = ledger["shortfall_bytes"]
    admitted_all_four = admitted_count == MINI_4X256K_LANES and shortfall_bytes == 0
    if admitted_count < MINI_4X256K_LANES and refused_capacity_count == 0:
        return {
            "valid": False,
            "reason": "incomplete 4x256K admission without memory capacity refusal",
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }
    return {
        "valid": True,
        "reason": "",
        "admitted_all_four": admitted_all_four,
        "verified_shortfall_bytes": shortfall_bytes,
        "verified_shortfall_gib": shortfall_bytes / float(1 << 30),
        "admitted_count": admitted_count,
        "refused_capacity_count": refused_capacity_count,
    }


def evaluate_materiality_gate(
    cell_reports: dict[str, dict[str, Any]],
    *,
    mini_4x256k_receipt: dict[str, Any] | None = None,
    required_cells: Sequence[str] = ("128k", "256k"),
) -> dict[str, Any]:
    """Decide Phase 0 Materiality Gate for INT8 Track 1B using exact one-sided 95% bounds.

    - Triggers Track 1B iff one-sided `upper_95_one_sided < 0.95` (q = 0.95) on a required
      cell OR verified concurrent 4 x 256K Mac mini shortfall > 1.0 GiB (`> 1 << 30` bytes).
    - Classifies any required cell missing Stage B timing as HOLD_INCOMPLETE (never SKIP_TRACK_1B).
    - Classifies any required cell where `lower_95_one_sided < 0.95 <= upper_95_one_sided`
      as INCONCLUSIVE unless the 4 x 256K memory route already triggered Track 1B.
    - Skips Track 1B ONLY when `lower_95_one_sided >= 0.95` across all required timing cells
      AND verified concurrent 4 x 256K mini admitted all 4 lanes with `shortfall_bytes == 0`.
    """
    if not required_cells:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "reasons": ["required_cells must not be empty"],
        }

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
                "reasons": [
                    f"cell {cell} blocked by non-memory-capacity baseline fault"
                ],
            }
        if verdict == "THERMALLY_INCONCLUSIVE":
            return {
                "verdict": "THERMALLY_INCONCLUSIVE",
                "trigger_track_1b": False,
                "reasons": [f"cell {cell} exceeded thermal/CPU repeat cap"],
            }
        if verdict in (
            "HOLD_INCOMPLETE",
            "STAGE_A_CANDIDATE_FAIL",
            "CAPACITY_RESCUE_FAIL",
        ):
            return {
                "verdict": verdict,
                "trigger_track_1b": False,
                "reasons": [f"cell {cell} failed Stage A ({verdict})"],
            }

    mini_check = validate_mini_4x256k_receipt(mini_4x256k_receipt)
    memory_triggered = (
        mini_check["valid"]
        and mini_check["verified_shortfall_bytes"] is not None
        and mini_check["verified_shortfall_bytes"] > MINI_SHORTFALL_BYTES_THRESHOLD
    )

    trigger_reasons: list[str] = []
    inconclusive_cells: list[str] = []
    missing_timing_cells: list[str] = []

    for cell in required_cells:
        stage_b = cell_reports[cell].get("stage_b")
        if stage_b is None:
            missing_timing_cells.append(cell)
            continue
        ratio = stage_b["tokens_per_second_ratio"]
        lower_95 = ratio["lower_95_one_sided"]
        upper_95 = ratio["upper_95_one_sided"]
        if upper_95 < MATERIALITY_RATIO_THRESHOLD:
            trigger_reasons.append(
                f"cell {cell} upper_95(Spill/Resident)={upper_95:.4f} < "
                f"{MATERIALITY_RATIO_THRESHOLD:.2f}"
            )
        elif lower_95 < MATERIALITY_RATIO_THRESHOLD <= upper_95:
            inconclusive_cells.append(
                f"cell {cell} one-sided 95% bounds [{lower_95:.4f}, {upper_95:.4f}] span "
                f"{MATERIALITY_RATIO_THRESHOLD:.2f}"
            )

    if memory_triggered:
        trigger_reasons.append(
            f"verified concurrent 4x256K Mac mini shortfall="
            f"{mini_check['verified_shortfall_gib']:.6f} GiB > 1.0 GiB"
        )

    if trigger_reasons:
        return {
            "verdict": "TRIGGER_TRACK_1B",
            "trigger_track_1b": True,
            "reasons": trigger_reasons,
            "mini_4x256k": mini_check,
        }

    if missing_timing_cells:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "reasons": [
                f"missing Stage B timing ratios on required cell(s): {', '.join(missing_timing_cells)}"
            ],
            "mini_4x256k": mini_check,
        }

    if not mini_check["valid"]:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "reasons": [mini_check["reason"]],
            "mini_4x256k": mini_check,
        }

    if inconclusive_cells:
        return {
            "verdict": "INCONCLUSIVE",
            "trigger_track_1b": False,
            "reasons": inconclusive_cells,
            "mini_4x256k": mini_check,
        }

    if not mini_check["admitted_all_four"]:
        return {
            "verdict": "INCONCLUSIVE",
            "trigger_track_1b": False,
            "reasons": [
                "4x256K mini did not admit all 4 lanes cleanly despite shortfall <= 1.0 GiB"
            ],
            "mini_4x256k": mini_check,
        }

    return {
        "verdict": "SKIP_TRACK_1B_GO_PHASE_2",
        "trigger_track_1b": False,
        "reasons": [
            "all required cells satisfy lower_95 >= 0.95 and verified concurrent 4x256K mini admitted all 4 lanes"
        ],
        "mini_4x256k": mini_check,
    }


def evaluate_nvfp4_comparison(
    nvfp4_cells: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize NVFP4 Compact v2 vs Stock Padded v1 separately from the INT8 Track-1B gate."""
    summary: dict[str, Any] = {}
    for cell_name, report in nvfp4_cells.items():
        stage_b = report.get("stage_b")
        summary[cell_name] = {
            "verdict": report["verdict"],
            "n_complete": report["n_complete"],
            "tokens_per_second_ratio": (
                stage_b["tokens_per_second_ratio"] if stage_b else None
            ),
            "verify_p99_ms_ratio": (
                stage_b["verify_p99_ms_ratio"] if stage_b else None
            ),
            "spill_cold_reads": report["stage_a"].get("spill_cold_reads", 0),
            "spill_logical_read_bytes": report["stage_a"].get(
                "spill_logical_read_bytes", 0
            ),
            "disk_read_bytes": report["stage_a"].get("disk_read_bytes", 0),
        }
    return summary


def detect_hardware_model() -> str:
    """Query macOS hardware model identifier (e.g. Mac17,16)."""
    res = subprocess.run(
        ["sysctl", "-n", "hw.model"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


class NativeSession:
    """Owned `splash serve-native` driver with private TMPDIR, real wire decoding, and guaranteed teardown."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        owned_scratch_root: Path,
        runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
        startup_timeout_s: float = 300.0,
    ) -> None:
        self.command = tuple(command)
        self.owned_scratch_root = owned_scratch_root.resolve()
        self.child_tmpdir = self.owned_scratch_root / "tmp"
        self.child_tmpdir.mkdir(parents=True, exist_ok=True)
        self._runtime_factory = runtime_factory
        self._startup_timeout_s = startup_timeout_s
        self._runtime: Any = None
        self.instance_id: str = ""

    def __enter__(self) -> NativeSession:
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _child_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["TMPDIR"] = str(self.child_tmpdir)
        env["SPLASH_ENGINE_STOPPED_BY_PARENT"] = "1"
        return env

    def start(self) -> None:
        env = self._child_env()
        if self._runtime_factory is not None:
            self._runtime = self._runtime_factory(self.command, env)
        else:
            ps = subprocess.run(
                ["ps", "-axo", "pid=,command="],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if ps.returncode != 0:
                raise RuntimeError(f"ps preflight check exited {ps.returncode}")
            conflicts = check_no_conflicting_splash_processes(ps.stdout, {os.getpid()})
            if conflicts:
                raise RuntimeError(
                    "refusing to launch benchmark engine while another Splash process runs: "
                    + "; ".join(conflicts)
                )
            from server import runtime as native_runtime

            def _spawn_with_private_tmpdir() -> subprocess.Popen[bytes]:
                return subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    env=env,
                )

            self._runtime = native_runtime.MultiplexedRuntime(
                process_factory=_spawn_with_private_tmpdir,
                startup_timeout=self._startup_timeout_s,
            )

        self._runtime.start()
        if not self._runtime.wait_ready(timeout=self._startup_timeout_s):
            raise RuntimeError(
                f"serve-native failed to reach ready state: {redact_command(self.command)}"
            )
        st = self.status()
        build_id = dig(st, "identity.cache.build_id")
        if not isinstance(build_id, str) or not build_id:
            raise RuntimeError("serve-native status missing identity.cache.build_id")
        self.instance_id = f"{build_id}:gen{getattr(self._runtime, 'restart_count', 0)}"

    def own_pids(self) -> set[int]:
        pids = {os.getpid()}
        proc = getattr(self._runtime, "_process", None)
        if proc is not None and getattr(proc, "pid", None):
            pids.add(int(proc.pid))
        return pids

    def status(self, timeout_s: float = 10.0) -> dict[str, Any]:
        if self._runtime is None:
            raise RuntimeError("NativeSession is not started")
        event = self._runtime.status(timeout=timeout_s, fail_unanswered=True)
        return decode_status_event(event)

    def run_generation(
        self,
        prompt_token_ids: Sequence[int],
        max_output_tokens: int,
        *,
        mode: str,
        cache_salt: str,
        expected_kv_format: str,
        expected_model_sha256: str | None = None,
        expected_layout_sha256: str | None = None,
        expected_slot_bytes: int | None = None,
        request_timeout_s: float = 1800.0,
    ) -> RunSample:
        validate_workload_budget(len(prompt_token_ids), max_output_tokens)
        before = self.status()
        before_id = f"{dig(before, 'identity.cache.build_id') or 'unknown'}:gen{getattr(self._runtime, 'restart_count', 0)}"
        if before_id != self.instance_id:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="engine_restarted_before_request",
                cache_salt=cache_salt,
            )
        from server import protocol as wire
        from server import runtime as native_runtime

        salt_128 = int.from_bytes(
            hashlib.sha256(cache_salt.encode("utf-8")).digest()[:16], "little"
        )
        frame = wire.RequestFrame(
            request_id=0,
            priority=wire.RequestPriority.FOREGROUND,
            absolute_deadline_unix_micros=0,
            remaining_deadline_micros=0,
            logical_max_output_tokens=max_output_tokens,
            prompt_tokens=array.array("I", prompt_token_ids),
            sampling=wire.SamplingParameters(),
            seed=42,
            constraint=wire.ConstraintMode.NONE,
            image_spans=(),
            score_tokens=(),
            generation_prompt_tokens=0,
            flags=wire.RequestFlag(0),
            cache_salt=salt_128,
        )
        req = native_runtime.GenerationRequest(
            frame=frame,
            deadline=time.monotonic() + request_timeout_s,
            mask_provider=None,
            fingerprint=wire.request_fingerprint(frame),
        )
        call = self._runtime.submit(req)
        try:
            done = call.result(timeout=request_timeout_s)
        except TimeoutError:
            try:
                call.cancel()
            except Exception:
                pass
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="timeout",
                cache_salt=cache_salt,
            )
        except native_runtime.RequestFailed as error:
            code = error.code.decode("ascii", errors="replace")
            # ONLY verified MemoryGovernor memory-budget refusal qualifies as memory capacity rescue.
            is_mem_cap = (
                code == "capacity_exhausted"
                and error.capacity_limit == wire.CapacityLimit.MEMORY
            )
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="memory_capacity_admission" if is_mem_cap else code,
                memory_capacity_receipt_verified=is_mem_cap,
                cache_salt=cache_salt,
            )
        except Exception as error:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind=type(error).__name__,
                cache_salt=cache_salt,
            )

        after = self.status(timeout_s=10.0)
        after_id = f"{dig(after, 'identity.cache.build_id') or 'unknown'}:gen{getattr(self._runtime, 'restart_count', 0)}"
        delta = verify_status_delta(
            before,
            after,
            mode=mode,
            before_instance_id=before_id,
            after_instance_id=after_id,
            expected_kv_format=expected_kv_format,
            expected_model_sha256=expected_model_sha256,
            expected_layout_sha256=expected_layout_sha256,
            expected_slot_bytes=expected_slot_bytes,
        )

        # Pure decode throughput strictly from DoneEvent.decode_micros (excludes prefill_micros!).
        finish_reason = (
            done.reason.name.lower()
            if hasattr(done.reason, "name")
            else str(done.reason)
        )
        decode_micros = int(done.decode_micros)
        prefill_micros = int(done.prefill_micros)
        wall_micros = int(done.wall_micros)
        prompt_actual = int(done.prompt_tokens)
        completion_actual = int(done.completion_tokens)
        bounded = bool(done.bounded)

        failure_kind: str | None = None
        if not delta["valid"]:
            failure_kind = delta["reason"]
        elif prompt_actual != len(prompt_token_ids):
            failure_kind = (
                f"prompt_tokens_mismatch({prompt_actual}!={len(prompt_token_ids)})"
            )
        elif bounded:
            failure_kind = "context_clipped"
        elif finish_reason != "length" or completion_actual != max_output_tokens:
            failure_kind = f"premature_finish_{finish_reason}({completion_actual}/{max_output_tokens})"
        elif decode_micros <= 0:
            failure_kind = "nonpositive_decode_micros"

        tps = (
            float(completion_actual) / (float(decode_micros) / 1_000_000.0)
            if failure_kind is None
            else 0.0
        )

        verify_p99_ms: float | None = None
        raw_p99 = dig(after, "metrics.decode_gap_ms.p99")
        if _is_finite_number(raw_p99) and float(raw_p99) > 0.0:
            verify_p99_ms = float(raw_p99)
        elif getattr(done, "draft_cycles", 0) > 0 and decode_micros > 0:
            verify_p99_ms = (float(decode_micros) / float(done.draft_cycles)) / 1000.0

        metal_bytes = dig(after, "memory_actual.peak_bytes")
        return RunSample(
            ok=failure_kind is None,
            tokens_per_second=tps,
            verify_p99_ms=verify_p99_ms,
            failure_kind=failure_kind,
            prefill_micros=prefill_micros,
            decode_micros=decode_micros,
            wall_micros=wall_micros,
            prompt_tokens_actual=prompt_actual,
            completion_tokens_actual=completion_actual,
            finish_reason=finish_reason,
            bounded=bounded,
            spill_read_delta=delta["read_delta"],
            spill_read_bytes_delta=delta["logical_read_bytes_delta"],
            spill_hits_delta=delta["hits_delta"],
            spill_read_failures_delta=delta["read_failures_delta"],
            spilled_pages=delta["spilled_pages"],
            index_pages=delta["index_pages"],
            write_through_pages_delta=delta["write_through_pages_delta"],
            spill_requests_delta=delta["spill_requests_delta"],
            converted_requests_delta=delta["converted_requests_delta"],
            disk_read_bytes_delta=delta["disk_read_bytes_delta"],
            metal_gib=(
                float(metal_bytes) / float(1 << 30)
                if _is_strict_int(metal_bytes)
                else None
            ),
            verify_rows_observed=str(after.get("verify_rows", "")),
            kv_format_observed=str(delta["kv_format"] or expected_kv_format),
            slot_bytes_observed=delta["slot_bytes_observed"],
            cache_salt=cache_salt,
        )

    def close(self) -> None:
        runtime = self._runtime
        self._runtime = None
        if runtime is not None:
            try:
                runtime.close()
            finally:
                proc = getattr(runtime, "_process", None)
                if proc is not None and proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass


def _extract_mini_memory_ledger(status: dict[str, Any]) -> dict[str, int]:
    """Extract physical memory ledger strictly from real golden /status keys (never defaulting missing keys)."""
    kv_base = _strict_int_field(status, "kv.allocated_bytes")
    kv_index = _strict_int_field(status, "kv_spill.pages.index_bytes")
    block_cache = _strict_int_field(status, "kv_spill.block_cache.bytes")
    history_stream = _strict_int_field(status, "kv_spill.history_stream.staging_bytes")
    runway = _strict_int_field(status, "kv_spill.index_runway_bytes")
    shared_decode = _strict_int_field(status, "memory_plan.budget.shared_decode_bytes")
    shared_prefill = _strict_int_field(
        status, "memory_plan.budget.shared_prefill_bytes"
    )
    hard_budget = _strict_int_field(status, "memory_governor.limit_bytes")
    peak_bytes = _strict_int_field(status, "memory_actual.peak_bytes")

    missing = [
        name
        for name, val in (
            ("kv.allocated_bytes", kv_base),
            ("kv_spill.pages.index_bytes", kv_index),
            ("kv_spill.block_cache.bytes", block_cache),
            ("kv_spill.history_stream.staging_bytes", history_stream),
            ("kv_spill.index_runway_bytes", runway),
            ("memory_plan.budget.shared_decode_bytes", shared_decode),
            ("memory_plan.budget.shared_prefill_bytes", shared_prefill),
            ("memory_governor.limit_bytes", hard_budget),
            ("memory_actual.peak_bytes", peak_bytes),
        )
        if val is None
    ]
    if missing:
        raise RuntimeError(
            "cannot build 4x256K memory ledger; missing /status keys: "
            + ", ".join(missing)
        )
    assert (
        kv_base is not None
        and kv_index is not None
        and block_cache is not None
        and history_stream is not None
        and runway is not None
        and shared_decode is not None
        and shared_prefill is not None
        and hard_budget is not None
        and peak_bytes is not None
    )
    return {
        "kv_base_bytes": kv_base,
        "kv_index_bytes": kv_index,
        "block_cache_bytes": block_cache,
        "history_stream_bytes": history_stream,
        "runway_bytes": runway,
        "speculative_scratch_bytes": shared_decode + shared_prefill,
        "hard_budget_bytes": hard_budget,
        "required_bytes": peak_bytes,
        "shortfall_bytes": max(0, peak_bytes - hard_budget),
    }


def run_mini_4x256k_live(
    binary: Path,
    model_root: Path,
    git_commit: str,
    *,
    prompt_tokens: int = 260_096,
    max_output_tokens: int = 2_048,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int = 64 * (1 << 30),
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Execute 4 simultaneous unshared 256K lanes under stock spill and emit a verified receipt."""
    if prompt_tokens + max_output_tokens != MINI_4X256K_TOKENS_PER_LANE:
        raise ValueError(
            f"prompt_tokens + max_output_tokens must equal {MINI_4X256K_TOKENS_PER_LANE}"
        )
    if not _commit_matches(git_commit, STOCK_BASE_COMMIT):
        raise ValueError(
            f"run-mini-4x256k must run stock commit {STOCK_BASE_COMMIT[:8]}"
        )
    machine_id = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    if machine_id != MINI_MACHINE_ID:
        raise RuntimeError(
            f"run-mini-4x256k requires {MINI_MACHINE_ID}, detected {machine_id!r}"
        )

    scratch = create_owned_scratch_root()
    try:
        cmd = build_native_command(
            binary,
            model_root,
            "stock_forced_spill",
            max_context=MINI_4X256K_TOKENS_PER_LANE,
            max_memory_bytes=max_memory_bytes,
            max_cache_disk_bytes=max_cache_disk_bytes,
            max_concurrent_requests=MINI_4X256K_LANES,
            kv_format="int8",
        )
        from server import runtime as native_runtime

        try:
            with NativeSession(
                cmd, owned_scratch_root=scratch, runtime_factory=runtime_factory
            ) as session:
                barrier = threading.Barrier(MINI_4X256K_LANES)

                def _run_lane(lane_idx: int) -> dict[str, Any]:
                    salt = f"mini-4x256k-lane{lane_idx}-{int(time.time() * 1000)}"
                    tokens = frozen_prompt_tokens(
                        prompt_tokens, prompt_seed=9000 + lane_idx
                    )
                    barrier.wait()
                    t0 = time.monotonic()
                    sample = session.run_generation(
                        tokens,
                        max_output_tokens,
                        mode="spill",
                        cache_salt=salt,
                        expected_kv_format="int8",
                    )
                    t1 = time.monotonic()
                    return {
                        "lane": lane_idx,
                        "prompt_tokens": prompt_tokens,
                        "max_output_tokens": max_output_tokens,
                        "cache_salt": salt,
                        "start_ts": t0,
                        "end_ts": t1,
                        "outcome": (
                            "admitted"
                            if sample.ok
                            else (sample.failure_kind or "run_failed")
                        ),
                    }

                with ThreadPoolExecutor(max_workers=MINI_4X256K_LANES) as pool:
                    lanes = list(pool.map(_run_lane, range(MINI_4X256K_LANES)))

                st = session.status()
                ledger = _extract_mini_memory_ledger(st)
                return {
                    "synthetic": False,
                    "startup_memory_refusal": False,
                    "machine_id": machine_id,
                    "git_commit": git_commit,
                    "kv_spill_mode": "always",
                    "verify_rows": str(st.get("verify_rows", "")),
                    "lanes": lanes,
                    "memory_ledger": ledger,
                }
        except native_runtime.EngineStartFailed as start_err:
            from server import protocol as wire

            event = start_err.event
            is_mem_refusal = (
                event.kind == wire.StartFailureKind.MEMORY_BUDGET
                and event.bound
                in (wire.ShortfallBound.DEVICE_MEMORY, wire.ShortfallBound.MAX_MEMORY)
            )
            if not is_mem_refusal:
                raise
            required_b = int(event.required_bytes)
            budget_b = int(event.budget_bytes)
            return {
                "synthetic": False,
                "startup_memory_refusal": True,
                "machine_id": machine_id,
                "git_commit": git_commit,
                "kv_spill_mode": "always",
                "verify_rows": "all",
                "lanes": [],
                "memory_ledger": {
                    "kv_base_bytes": 0,
                    "kv_index_bytes": 0,
                    "block_cache_bytes": 0,
                    "history_stream_bytes": 0,
                    "runway_bytes": 0,
                    "speculative_scratch_bytes": 0,
                    "hard_budget_bytes": budget_b,
                    "required_bytes": required_b,
                    "shortfall_bytes": max(0, required_b - budget_b),
                },
            }
    finally:
        safe_cleanup_owned_path(scratch, scratch)


def run_cell_live(
    *,
    cell_name: str,
    workloads: Sequence[dict[str, Any]],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    manifest_sha256: str = "",
    base_arm: str = "stock_resident",
    cand_arm: str = "stock_forced_spill",
    base_expected_slot_bytes: int | None = None,
    cand_expected_slot_bytes: int | None = None,
    expected_model_sha256: str | None = None,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int = 32 * (1 << 30),
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    poll_interval_s: float = 0.25,
    ledger_path: Path | None = None,
) -> list[TetradResult]:
    """Execute randomized ABBA/BAAB tetrads using identical frozen prompts per workload."""
    if base_arm not in ALL_ARMS or cand_arm not in ALL_ARMS:
        raise ValueError(f"invalid arms: base={base_arm!r}, cand={cand_arm!r}")
    base_binary = stock_binary if base_arm in STOCK_ARMS else candidate_binary
    cand_binary = stock_binary if cand_arm in STOCK_ARMS else candidate_binary
    base_mode = "spill" if base_arm in SPILL_ARMS else "resident"
    cand_mode = "spill" if cand_arm in SPILL_ARMS else "resident"
    base_fmt = "nvfp4" if base_arm in ("nvfp4_padded", "nvfp4_compact") else "int8"
    cand_fmt = "nvfp4" if cand_arm in ("nvfp4_padded", "nvfp4_compact") else "int8"

    results: list[TetradResult] = []
    persisted_attempts: dict[str, list[dict[str, Any]]] = {}

    for idx, item in enumerate(workloads):
        wid = str(item["workload_id"])
        order = str(item["order"])
        pt = int(item["prompt_tokens"])
        ot = int(item["max_output_tokens"])
        validate_workload_budget(pt, ot)
        # Identical frozen tokenized prompt across all 4 runs of this tetrad (varies ONLY 128-bit cache_salt!).
        seed_val = int(item.get("prompt_seed", 10_000 + idx))
        frozen_tokens = frozen_prompt_tokens(
            pt, prompt_seed=seed_val, token_ids=item.get("prompt_token_ids")
        )
        persisted_attempts[wid] = []

        active_session_lock = threading.Lock()
        active_session: list[NativeSession] = []

        def _dynamic_own_pids() -> set[int]:
            pids = {os.getpid()}
            with active_session_lock:
                for sess in active_session:
                    pids.update(sess.own_pids())
            return pids

        def _dynamic_status() -> dict[str, Any]:
            with active_session_lock:
                if active_session:
                    return active_session[-1].status(timeout_s=5.0)
            return {"thermal_state": "nominal"}

        def _exec(arm_letter: str, slot_idx: int) -> RunSample:
            is_base = arm_letter == "A"
            arm = base_arm if is_base else cand_arm
            binary = base_binary if is_base else cand_binary
            mode = base_mode if is_base else cand_mode
            fmt = base_fmt if is_base else cand_fmt
            slot_b = base_expected_slot_bytes if is_base else cand_expected_slot_bytes
            salt = f"{cell_name}-{wid}-slot{slot_idx}-{int(time.time() * 1000)}"
            scratch = create_owned_scratch_root()
            try:
                cmd = build_native_command(
                    binary,
                    model_root,
                    arm,
                    max_context=pt + ot,
                    max_memory_bytes=max_memory_bytes,
                    max_cache_disk_bytes=max_cache_disk_bytes,
                    max_concurrent_requests=1,
                    kv_format=fmt,
                )
                with NativeSession(
                    cmd, owned_scratch_root=scratch, runtime_factory=runtime_factory
                ) as session:
                    with active_session_lock:
                        active_session.append(session)
                    try:
                        return session.run_generation(
                            frozen_tokens,
                            ot,
                            mode=mode,
                            cache_salt=salt,
                            expected_kv_format=fmt,
                            expected_model_sha256=expected_model_sha256,
                            expected_slot_bytes=slot_b,
                        )
                    finally:
                        with active_session_lock:
                            if session in active_session:
                                active_session.remove(session)
            finally:
                safe_cleanup_owned_path(scratch, scratch)

        def _on_attempt(attempt: TetradAttempt) -> None:
            persisted_attempts[wid].append(dataclasses.asdict(attempt))
            if ledger_path is not None:
                atomic_write_json(
                    ledger_path,
                    {
                        "manifest_sha256": manifest_sha256,
                        "cell": cell_name,
                        "base_mode": base_mode,
                        "cand_mode": cand_mode,
                        "attempts_by_workload": persisted_attempts,
                    },
                )

        env_fn = probe_env or (
            lambda: probe_macos_environment(_dynamic_own_pids, _dynamic_status)
        )
        results.append(
            run_tetrad_with_guard(
                wid,
                order,
                _exec,
                env_fn,
                max_repeats=MAX_THERMAL_REPEATS,
                poll_interval_s=poll_interval_s,
                base_mode=base_mode,
                cand_mode=cand_mode,
                on_attempt_complete=_on_attempt,
            )
        )
    return results


def _sample_from_dict(item: dict[str, Any]) -> RunSample:
    return RunSample(
        ok=bool(item["ok"]),
        tokens_per_second=float(item["tokens_per_second"]),
        verify_p99_ms=(
            float(item["verify_p99_ms"])
            if item.get("verify_p99_ms") is not None
            else None
        ),
        failure_kind=item.get("failure_kind"),
        memory_capacity_receipt_verified=bool(
            item.get("memory_capacity_receipt_verified", False)
        ),
        prefill_micros=int(item.get("prefill_micros", 0)),
        decode_micros=int(item.get("decode_micros", 0)),
        wall_micros=int(item.get("wall_micros", 0)),
        prompt_tokens_actual=int(item.get("prompt_tokens_actual", 0)),
        completion_tokens_actual=int(item.get("completion_tokens_actual", 0)),
        finish_reason=str(item.get("finish_reason", "length")),
        bounded=bool(item.get("bounded", False)),
        spill_read_delta=int(item.get("spill_read_delta", 0)),
        spill_read_bytes_delta=int(item.get("spill_read_bytes_delta", 0)),
        spill_hits_delta=int(item.get("spill_hits_delta", 0)),
        spill_read_failures_delta=int(item.get("spill_read_failures_delta", 0)),
        spilled_pages=int(item.get("spilled_pages", 0)),
        index_pages=int(item.get("index_pages", 0)),
        write_through_pages_delta=int(item.get("write_through_pages_delta", 0)),
        spill_requests_delta=int(item.get("spill_requests_delta", 0)),
        converted_requests_delta=int(item.get("converted_requests_delta", 0)),
        disk_read_bytes_delta=(
            int(item["disk_read_bytes_delta"])
            if item.get("disk_read_bytes_delta") is not None
            else None
        ),
        metal_gib=(
            float(item["metal_gib"]) if item.get("metal_gib") is not None else None
        ),
        verify_rows_observed=str(item.get("verify_rows_observed", "all")),
        kv_format_observed=str(item.get("kv_format_observed", "int8")),
        slot_bytes_observed=(
            int(item["slot_bytes_observed"])
            if item.get("slot_bytes_observed") is not None
            else None
        ),
        cache_salt=str(item.get("cache_salt", "")),
    )


def _tetrad_from_dict(raw: dict[str, Any]) -> TetradResult:
    base = tuple(_sample_from_dict(x) for x in raw["base_runs"])
    cand = tuple(_sample_from_dict(x) for x in raw["cand_runs"])
    if len(base) != 2 or len(cand) != 2:
        raise ValueError("each tetrad requires exactly 2 base_runs and 2 cand_runs")
    raw_attempts = raw.get("attempts") or []
    attempts = tuple(
        TetradAttempt(
            attempt_index=int(a["attempt_index"]),
            quiet=bool(a["quiet"]),
            probe_errors=tuple(str(e) for e in a.get("probe_errors", ())),
            base_runs=(
                _sample_from_dict(a["base_runs"][0]),
                _sample_from_dict(a["base_runs"][1]),
            ),
            cand_runs=(
                _sample_from_dict(a["cand_runs"][0]),
                _sample_from_dict(a["cand_runs"][1]),
            ),
        )
        for a in raw_attempts
    )
    return TetradResult(
        workload_id=str(raw["workload_id"]),
        order=str(raw["order"]),
        base_runs=(base[0], base[1]),
        cand_runs=(cand[0], cand[1]),
        repeats=int(raw.get("repeats", 0)),
        thermally_inconclusive=bool(raw.get("thermally_inconclusive", False)),
        attempts=attempts,
    )


def evaluate_json_file(
    input_path: Path,
    *,
    min_tetrads: int = DEFAULT_MIN_TETRADS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    require_manifest: bool = True,
) -> dict[str, Any]:
    """Load recorded Phase 0 manifest + tetrad JSON, enforce cryptographic binding, and evaluate."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    manifest = payload.get("manifest")
    manifest_errors: list[str] = []
    if require_manifest or manifest is not None:
        manifest_errors = validate_frozen_manifest(
            manifest,
            require_exact_bootstrap_draws=(bootstrap_draws == BOOTSTRAP_DRAWS),
        )
        if manifest_errors:
            return {
                "cells": {},
                "nvfp4_comparison": {},
                "manifest_errors": manifest_errors,
                "materiality_gate": {
                    "verdict": "HOLD_INCOMPLETE",
                    "trigger_track_1b": False,
                    "reasons": manifest_errors,
                },
            }

    manifest_sha = manifest["manifest_sha256"] if isinstance(manifest, dict) else None
    manifest_workloads = (
        manifest.get("workloads", {}) if isinstance(manifest, dict) else {}
    )

    raw_cells = payload.get("cells", {})
    reports: dict[str, dict[str, Any]] = {}
    for cell_name, cell_data in raw_cells.items():
        if (
            manifest_sha is not None
            and cell_data.get("manifest_sha256") != manifest_sha
        ):
            manifest_errors.append(
                f"cell {cell_name!r} manifest_sha256 does not match frozen manifest"
            )
            continue
        tetrads = [_tetrad_from_dict(t) for t in cell_data.get("tetrads", [])]
        if cell_name in manifest_workloads:
            expected_pairs = [
                (w["workload_id"], w["order"]) for w in manifest_workloads[cell_name]
            ]
            actual_pairs = [(t.workload_id, t.order) for t in tetrads]
            if actual_pairs != expected_pairs:
                manifest_errors.append(
                    f"cell {cell_name!r} workload IDs/orders diverge from frozen manifest"
                )
                continue
        base_mode = str(cell_data.get("base_mode", "resident"))
        cand_mode = str(cell_data.get("cand_mode", "spill"))
        reports[cell_name] = evaluate_cell(
            cell_name,
            tetrads,
            min_tetrads=min_tetrads,
            base_mode=base_mode,
            cand_mode=cand_mode,
            bootstrap_draws=bootstrap_draws,
        )

    if manifest_errors:
        return {
            "cells": reports,
            "nvfp4_comparison": {},
            "manifest_errors": manifest_errors,
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "reasons": manifest_errors,
            },
        }

    nvfp4_reports: dict[str, dict[str, Any]] = {}
    for cell_name, cell_data in payload.get("nvfp4_cells", {}).items():
        if (
            manifest_sha is not None
            and cell_data.get("manifest_sha256") != manifest_sha
        ):
            manifest_errors.append(
                f"nvfp4 cell {cell_name!r} manifest_sha256 does not match frozen manifest"
            )
            continue
        tetrads = [_tetrad_from_dict(t) for t in cell_data.get("tetrads", [])]
        if cell_name in manifest_workloads:
            expected_pairs = [
                (w["workload_id"], w["order"]) for w in manifest_workloads[cell_name]
            ]
            actual_pairs = [(t.workload_id, t.order) for t in tetrads]
            if actual_pairs != expected_pairs:
                manifest_errors.append(
                    f"nvfp4 cell {cell_name!r} workload IDs/orders diverge from frozen manifest"
                )
                continue
        # Both NVFP4 arms (Stock Padded v1 and Candidate Compact v2) are spilling arms!
        nvfp4_reports[cell_name] = evaluate_cell(
            cell_name,
            tetrads,
            min_tetrads=min_tetrads,
            base_mode=str(cell_data.get("base_mode", "spill")),
            cand_mode=str(cell_data.get("cand_mode", "spill")),
            bootstrap_draws=bootstrap_draws,
        )

    if manifest_errors:
        return {
            "cells": reports,
            "nvfp4_comparison": {},
            "manifest_errors": manifest_errors,
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "reasons": manifest_errors,
            },
        }

    required = tuple(
        (manifest.get("required_cells") if isinstance(manifest, dict) else None)
        or payload.get("required_cells")
        or ("128k", "256k")
    )
    gate = evaluate_materiality_gate(
        reports,
        mini_4x256k_receipt=payload.get("mini_4x256k_receipt"),
        required_cells=required,
    )
    return {
        "cells": reports,
        "nvfp4_comparison": evaluate_nvfp4_comparison(nvfp4_reports),
        "manifest_errors": manifest_errors,
        "materiality_gate": gate,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 0 Qwen4 KV-spill live runner, manifest planner, and Materiality Gate evaluator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser(
        "plan", help="Generate a SHA-256 pinned ABBA/BAAB tetrad schedule."
    )
    plan_cmd.add_argument("--cell", required=True)
    plan_cmd.add_argument("--prompt-tokens", type=int, required=True)
    plan_cmd.add_argument("--max-output-tokens", type=int, required=True)
    plan_cmd.add_argument("--workloads", type=int, default=DEFAULT_MIN_TETRADS)
    plan_cmd.add_argument("--seed", type=int, default=42)

    run_cmd = sub.add_parser(
        "run",
        help="Execute two-build ABBA/BAAB tetrads from a frozen manifest via owned serve-native processes.",
    )
    run_cmd.add_argument("--manifest", type=Path, required=True)
    run_cmd.add_argument("--cell", required=True)
    run_cmd.add_argument("--stock-binary", type=Path, required=True)
    run_cmd.add_argument("--candidate-binary", type=Path, required=True)
    run_cmd.add_argument("--model-root", type=Path, required=True)
    run_cmd.add_argument("--base-arm", default="stock_resident")
    run_cmd.add_argument("--cand-arm", default="stock_forced_spill")
    run_cmd.add_argument("--ledger", type=Path, default=None)
    run_cmd.add_argument("--output", type=Path, required=True)

    mini_cmd = sub.add_parser(
        "run-mini-4x256k",
        help="Run 4 simultaneous unshared 256K lanes under stock spill and emit a verified receipt.",
    )
    mini_cmd.add_argument("--stock-binary", type=Path, required=True)
    mini_cmd.add_argument("--model-root", type=Path, required=True)
    mini_cmd.add_argument("--git-commit", default=STOCK_BASE_COMMIT)
    mini_cmd.add_argument("--output", type=Path, required=True)

    eval_cmd = sub.add_parser(
        "evaluate", help="Evaluate recorded Phase 0 tetrad results JSON."
    )
    eval_cmd.add_argument("--input", type=Path, required=True)
    eval_cmd.add_argument("--output", type=Path, default=None)
    eval_cmd.add_argument("--min-tetrads", type=int, default=DEFAULT_MIN_TETRADS)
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
                "prompt_seed": args.seed * 1000 + idx,
                "order": order,
            }
            for idx, order in enumerate(orders)
        ]
        print(json.dumps({"cell": args.cell, "tetrads": schedule}, indent=2))
        return 0

    if args.command == "run":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        errors = validate_frozen_manifest(manifest)
        if errors:
            raise ValueError("invalid frozen manifest: " + "; ".join(errors))
        workloads = manifest["workloads"][args.cell]
        arms = manifest.get("arms", {})
        base_spec = arms.get(args.base_arm, {})
        cand_spec = arms.get(args.cand_arm, {})
        tetrads = run_cell_live(
            cell_name=args.cell,
            workloads=workloads,
            stock_binary=args.stock_binary,
            candidate_binary=args.candidate_binary,
            model_root=args.model_root,
            manifest_sha256=manifest["manifest_sha256"],
            base_arm=args.base_arm,
            cand_arm=args.cand_arm,
            base_expected_slot_bytes=base_spec.get("expected_slot_bytes"),
            cand_expected_slot_bytes=cand_spec.get("expected_slot_bytes"),
            expected_model_sha256=base_spec.get("model_sha256"),
            ledger_path=args.ledger,
        )
        base_mode = "spill" if args.base_arm in SPILL_ARMS else "resident"
        cand_mode = "spill" if args.cand_arm in SPILL_ARMS else "resident"
        atomic_write_json(
            args.output,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "cell": args.cell,
                "base_mode": base_mode,
                "cand_mode": cand_mode,
                "tetrads": [dataclasses.asdict(t) for t in tetrads],
            },
        )
        return 0

    if args.command == "run-mini-4x256k":
        receipt = run_mini_4x256k_live(
            args.stock_binary, args.model_root, args.git_commit
        )
        atomic_write_json(args.output, receipt)
        return 0

    report = evaluate_json_file(
        args.input,
        min_tetrads=args.min_tetrads,
        bootstrap_draws=args.bootstrap_draws,
    )
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        atomic_write_json(args.output, report)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
