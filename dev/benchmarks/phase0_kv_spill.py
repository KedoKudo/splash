#!/usr/bin/env python3
"""Phase 0 Qwen4 KV-spill live runner, manifest planner/validator, and Materiality Gate evaluator.

Drives dedicated `splash serve-native` processes isolated to private `HOME` and
`TMPDIR` directories, pairs `ps` `comm` and `args` tables for space-safe server
conflict checks, hashes portable cross-Mac assembly artifacts (`splash`,
`splash.metallib`, `target/`, `draft/`, `tokenizer/`, and portable `config.json`
/ `model.json` excluding host-local paths/mtimes and normalizing local draft paths),
verifies independent `9b9c018a` stock build identity (`src-<64hex>`) separately
for embedded on-disk binaries and live `/status` runtime responses alongside full
40-hex commit pins, enforces real-corpus frozen tokenized workloads indexed by
`(canonical_context_id, document_id)` + `tokens_sha256` and exact
`actual_bootstrap_draws == 10000` for confirmatory decisions over the 4 designated
`(Mac, context)` cells, computes pure decode throughput using exact first-batch
subtraction `(completion_tokens - first_emit_tokens) / decode_s`, and validates
mutually exclusive 64 GiB Mac17,16 4 x 256K receipts without ln(0).
"""

from __future__ import annotations

import argparse
import array
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shlex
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
STOCK_9B9C018A_BUILD_ID = (
    "src-1b76dab26f0f1acb0ff7aa260a7617179434a6bdee3b9a970a6538dbf53a286f"
)
BUILD_ID_DOMAIN = b"splash-production-build-identity-v1\0"
STOCK_BUILD_ID_CONSTANTS: dict[str, str] = {
    "engine_cxxflags": (
        "-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4"
    ),
    "engine_objcxxflags": (
        "-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -fobjc-arc"
    ),
    "engine_linkflags": (
        "-framework Foundation -framework Metal -framework IOKit "
        "-framework IOSurface -framework AVFoundation -framework CoreMedia -framework CoreVideo"
    ),
    "production_metalflags": (
        "-std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4"
    ),
}
MAX_LOGICAL_TOKENS = 1_048_576
MINI_4X256K_TOKENS_PER_LANE = 262_144
MINI_4X256K_DEFAULT_PROMPT_TOKENS = 241_664
MINI_4X256K_DEFAULT_OUTPUT_TOKENS = 20_480
MINI_4X256K_MIN_OUTPUT_TOKENS = 2_048
MINI_4X256K_LANES = 4
MINI_MACHINE_ID = "Mac17,16"
MINI_MEMORY_BYTES = 68_719_476_736  # 64 GiB exact (64 * 2^30)
DEFAULT_FLEET_MACHINES = ("Mac17,16", "Mac17,6")
CONFIRMATORY_CONTEXT_BUDGETS: dict[str, tuple[int, int]] = {
    "128k": (129_024, 2_048),
    "256k": (260_096, 2_048),
}
DEFAULT_CONFIRMATORY_CELLS = tuple(
    f"{machine}:{context}"
    for machine in DEFAULT_FLEET_MACHINES
    for context in ("128k", "256k")
)
DEFAULT_MIN_TETRADS = 24
MAX_THERMAL_REPEATS = 2
MEAN_MACHINE_CPU_LIMIT_PERCENT = 5.0
P95_MACHINE_CPU_LIMIT_PERCENT = 10.0
MAX_MACHINE_CPU_LIMIT_PERCENT = 24.0
QUIETNESS_POLICY_VERSION = (
    "v2_post_ready_per_slot_and_decode_core_norm_5mean_10p95_24max"
)
MINI_4X256K_PROTOCOL: dict[str, Any] = {
    "prompt_tokens": MINI_4X256K_DEFAULT_PROMPT_TOKENS,
    "max_output_tokens": MINI_4X256K_DEFAULT_OUTPUT_TOKENS,
    "total_tokens": MINI_4X256K_TOKENS_PER_LANE,
    "requires_b4_delta_positive": True,
}
DEFAULT_PROBE_TIMEOUT_S = 5.0
BOOTSTRAP_DRAWS = 10_000
MATERIALITY_RATIO_THRESHOLD = 0.95
MINI_SHORTFALL_BYTES_THRESHOLD = 1 << 30
RATE_REL_TOLERANCE = 1e-6
HOT_THERMAL_STATES = ("serious", "critical")
MEMORY_CAPACITY_FAILURE_KINDS = frozenset(
    {
        "memory_capacity_admission",
        "memory_budget_admission",
        "context_budget_admission",
    }
)
SHELL_EXES = frozenset({"sh", "bash", "zsh", "dash", "fish", "csh", "tcsh", "ksh"})
PYTHON_NOARG_SHORT_FLAGS = frozenset("uPBEsSOIqvbdix")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BUILD_ID_RE = re.compile(r"^src-[0-9a-f]{64}$")
BUILD_ID_BYTES_RE = re.compile(rb"src-[0-9a-f]{64}")
PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
WORKLOAD_SOURCES = frozenset({"real_corpus", "synthetic_seed"})
DISK_POLICIES = frozenset({"matched_disk", "resident_capacity_only"})
PORTABLE_MODEL_DIGEST_KEYS = (
    "model_sha256",
    "draft_sha256",
    "tokenizer_sha256",
    "portable_config_sha256",
)
ARTIFACT_DIGEST_KEYS = (
    "binary_sha256",
    "metallib_sha256",
    *PORTABLE_MODEL_DIGEST_KEYS,
)
STOCK_ARMS = frozenset(
    {
        "stock_resident",
        "stock_spill",
        "nvfp4_padded",
        "resident_capacity_only",
    }
)
SPILL_ARMS = frozenset({"stock_spill", "nvfp4_padded", "nvfp4_compact"})
RESIDENT_ARMS = frozenset(
    {"stock_resident", "candidate_flags_off", "resident_capacity_only"}
)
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


def cell_key(machine_id: str, context_id: str) -> str:
    return f"{machine_id}:{context_id}"


def parse_cell_key(key: str) -> tuple[str, str]:
    if not isinstance(key, str) or ":" not in key:
        raise ValueError(
            f"cell key must have composite 'machine_id:context_id' format, got {key!r}"
        )
    machine_id, context_id = key.split(":", 1)
    if not machine_id or not context_id:
        raise ValueError(f"invalid composite cell key: {key!r}")
    return machine_id, context_id


def canonical_context_id(context_id: str) -> str:
    """Map context aliases (`256k_nvfp4`, `nvfp4_256k`, `256k_cap_probe`, `capacity_256k`) to `128k`/`256k`."""
    if context_id in (
        "128k",
        "128k_nvfp4",
        "nvfp4_128k",
        "128k_cap_probe",
        "capacity_128k",
    ):
        return "128k"
    if context_id in (
        "256k",
        "256k_nvfp4",
        "nvfp4_256k",
        "256k_cap_probe",
        "capacity_256k",
    ):
        return "256k"
    return context_id


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _require_bool(mapping: dict[str, Any], key: str) -> bool:
    if key not in mapping or not _is_strict_bool(mapping[key]):
        raise ValueError(f"field {key!r} must be a strict boolean")
    return mapping[key]


def _require_int(
    mapping: dict[str, Any], key: str, *, allow_none: bool = False
) -> int | None:
    if key not in mapping:
        raise ValueError(f"missing required integer field {key!r}")
    val = mapping[key]
    if val is None and allow_none:
        return None
    if not _is_strict_int(val):
        raise ValueError(f"field {key!r} must be a strict integer")
    return val


def _require_nonneg_int(mapping: dict[str, Any], key: str) -> int:
    val = _require_int(mapping, key)
    assert val is not None
    if val < 0:
        raise ValueError(f"field {key!r} must be a nonnegative integer, got {val}")
    return val


def _require_finite_float(
    mapping: dict[str, Any], key: str, *, allow_none: bool = False
) -> float | None:
    if key not in mapping:
        raise ValueError(f"missing required numeric field {key!r}")
    val = mapping[key]
    if val is None and allow_none:
        return None
    if not _is_finite_number(val):
        raise ValueError(f"field {key!r} must be a finite number (non-bool)")
    return float(val)


def _require_str(
    mapping: dict[str, Any], key: str, *, allow_none: bool = False
) -> str | None:
    if key not in mapping:
        raise ValueError(f"missing required string field {key!r}")
    val = mapping[key]
    if val is None and allow_none:
        return None
    if not isinstance(val, str):
        raise ValueError(f"field {key!r} must be a string")
    return val


def _is_full_commit_sha(value: Any) -> bool:
    return isinstance(value, str) and HEX40_RE.fullmatch(value) is not None


def _is_valid_build_id(value: Any) -> bool:
    return isinstance(value, str) and BUILD_ID_RE.fullmatch(value) is not None


def _commit_matches(actual: Any, expected: str) -> bool:
    """Require exact full 40-char lowercase hexadecimal commit SHA equality."""
    return (
        _is_full_commit_sha(actual)
        and _is_full_commit_sha(expected)
        and actual == expected
    )


def git_commit_exists(repo_root: Path, commit: str) -> bool:
    """Return True iff full 40-hex `commit` exists locally in `repo_root` (shallow-clone safe)."""
    if not _is_full_commit_sha(commit):
        return False
    res = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def compute_git_commit_build_id(repo_root: Path, commit: str) -> str:
    """Independently compute Splash's production build identity for a git commit."""
    if not _is_full_commit_sha(commit):
        raise ValueError(f"commit must be a full 40-hex SHA, got {commit!r}")
    if not git_commit_exists(repo_root, commit):
        raise LookupError(
            f"git commit {commit} is not present in {repo_root} (shallow clone or absent object)"
        )
    ls = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", commit],
        capture_output=True,
        text=True,
        check=True,
    )
    suffixes = (".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")
    selected = sorted(
        {
            rel
            for rel in ls.stdout.splitlines()
            if rel == "dev/tools/build_identity.py"
            or (
                rel.startswith("runtime/")
                and (
                    rel.endswith(suffixes)
                    or (
                        rel.startswith("runtime/metal/kernels/")
                        and rel.endswith(".metal")
                    )
                )
            )
        }
    )
    hasher = hashlib.sha256(BUILD_ID_DOMAIN)

    def _rec(kind: bytes, name: bytes, value: bytes) -> None:
        hasher.update(kind)
        hasher.update(len(name).to_bytes(8, "big"))
        hasher.update(name)
        hasher.update(len(value).to_bytes(8, "big"))
        hasher.update(value)

    for name, value in sorted(STOCK_BUILD_ID_CONSTANTS.items()):
        _rec(b"constant\0", name.encode(), value.encode())
    for rel in selected:
        blob = subprocess.check_output(
            ["git", "-C", str(repo_root), "show", f"{commit}:{rel}"]
        )
        _rec(b"file\0", rel.encode(), blob)
    return "src-" + hasher.hexdigest()


def extract_embedded_build_id(binary: Path) -> str:
    """Extract the unique embedded `src-<64hex>` production build identity from a splash binary."""
    resolved = binary.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"splash binary not found: {resolved}")
    matches = {
        m.decode("ascii") for m in BUILD_ID_BYTES_RE.findall(resolved.read_bytes())
    }
    if len(matches) != 1:
        raise ValueError(
            f"binary {resolved} must embed exactly one src-<64hex> build_id, found {sorted(matches)}"
        )
    return next(iter(matches))


def compute_pure_decode_tps(
    completion_tokens: int, first_emit_tokens: int, decode_micros: int
) -> float:
    """Exact pure decode throughput matching server/metrics.py:367-400."""
    if (
        not _is_strict_int(completion_tokens)
        or not _is_strict_int(first_emit_tokens)
        or not _is_strict_int(decode_micros)
    ):
        raise ValueError("decode rate inputs must be strict integers")
    if first_emit_tokens <= 0 or first_emit_tokens >= completion_tokens:
        raise ValueError(
            f"invalid first_emit_tokens ({first_emit_tokens}) for "
            f"completion_tokens ({completion_tokens})"
        )
    if decode_micros <= 0:
        raise ValueError("decode_micros must be positive")
    decode_tokens = completion_tokens - first_emit_tokens
    return float(decode_tokens) / (float(decode_micros) / 1_000_000.0)


@dataclasses.dataclass(frozen=True)
class RunSample:
    ok: bool
    tokens_per_second: float
    emit_gap_p99_ms: float | None = None
    mean_draft_cycle_ms: float | None = None
    verify_p99_ms: float | None = None
    failure_kind: str | None = None
    memory_capacity_receipt_verified: bool = False
    startup_required_bytes: int | None = None
    startup_budget_bytes: int | None = None
    plan_context_tokens: int | None = None
    requested_context_tokens: int | None = None
    prefill_micros: int = 0
    decode_micros: int = 0
    wall_micros: int = 0
    prompt_tokens_actual: int = 0
    completion_tokens_actual: int = 0
    first_emit_tokens: int = 0
    workload_tokens_sha256: str = ""
    engine_start_ns: int = 0
    engine_done_ns: int = 0
    engine_lane: int = -1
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
    disk_read_bytes_delta: int = 0
    metal_gib: float | None = None
    embedded_build_id_observed: str = ""
    runtime_build_id_observed: str | None = None
    verify_rows_observed: str = ""
    kv_format_observed: str = ""
    slot_bytes_observed: int | None = None
    cache_salt: str = ""


class ConflictPreflightError(RuntimeError):
    """Raised when preflight detects an already-running Splash server (must abort untouched)."""


class MonitorDrainError(RuntimeError):
    """Raised when the background environment monitor thread fails to drain on shutdown."""


@dataclasses.dataclass(frozen=True)
class TetradAttempt:
    attempt_index: int
    quiet: bool
    probe_errors: tuple[str, ...]
    base_runs: tuple[RunSample, RunSample]
    cand_runs: tuple[RunSample, RunSample]
    slot_windows: tuple[dict[str, Any], ...] | None = None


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
    foreign_cpu_percent: float | None
    cpu_ok: bool
    runtime_thermal_ok: bool = True
    runtime_thermal_state: str = "nominal"
    probe_error: str = ""
    logical_cpus: int = 1
    machine_cpu_percent: float | None = None

    @property
    def normalized_machine_cpu_percent(self) -> float | None:
        if self.machine_cpu_percent is not None:
            val = float(self.machine_cpu_percent)
            return val if math.isfinite(val) and val >= 0.0 else None
        if self.foreign_cpu_percent is None:
            return None
        raw = float(self.foreign_cpu_percent)
        if not math.isfinite(raw) or raw < 0.0:
            return None
        n_cpus = max(1, int(self.logical_cpus))
        return raw / float(n_cpus)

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


def sha256_path_or_dir(path: Path, *, suffixes: tuple[str, ...] | None = None) -> str:
    """Deterministically SHA-256 a regular file or a sorted directory of artifact files."""
    resolved = path.resolve()
    if resolved.is_file():
        return sha256_file(resolved)
    if not resolved.is_dir():
        raise FileNotFoundError(f"artifact path does not exist: {resolved}")
    files = sorted(
        p
        for p in resolved.rglob("*")
        if p.is_file()
        and (suffixes is None or p.name.endswith(suffixes))
        and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(
            f"no matching artifact files found under directory: {resolved}"
        )
    digest = hashlib.sha256()
    for item in files:
        rel = item.relative_to(resolved).as_posix().encode("utf-8")
        file_digest = sha256_file(item).encode("ascii")
        size_bytes = str(item.stat().st_size).encode("ascii")
        digest.update(rel + b"\0" + size_bytes + b"\0" + file_digest + b"\n")
    return digest.hexdigest()


def _is_local_draft_source(src_val: dict[str, Any]) -> bool:
    """Detect local-directory draft identity (`install/hub.py:724-734, 929-930`)."""
    if src_val.get("revision") is not None:
        return False
    repo = src_val.get("repo")
    if not isinstance(repo, str) or not repo:
        return False
    return repo.startswith(("/", "~", "./", "../")) or "/" in repo


def _canonicalize_portable_model_json(raw_model_json: dict[str, Any]) -> dict[str, Any]:
    """Strip host-local provenance (`path`, `mtime_ns`, `ctime_ns`) and normalize local draft paths."""
    portable: dict[str, Any] = {}
    for key, value in raw_model_json.items():
        if key == "files" and isinstance(value, dict):
            portable_files: dict[str, Any] = {}
            for rel_name, entry in sorted(value.items()):
                if isinstance(entry, dict):
                    portable_files[rel_name] = {
                        k: v
                        for k, v in entry.items()
                        if k not in ("path", "mtime_ns", "ctime_ns")
                    }
                else:
                    portable_files[rel_name] = entry
            portable["files"] = portable_files
        elif key == "sources" and isinstance(value, dict):
            portable_sources: dict[str, Any] = {}
            for src_key, src_val in sorted(value.items()):
                if isinstance(src_val, dict):
                    cleaned = {
                        k: v
                        for k, v in src_val.items()
                        if k not in ("path", "local_path", "mtime_ns", "ctime_ns")
                    }
                    if src_key == "draft" and _is_local_draft_source(cleaned):
                        cleaned["repo"] = "<local_draft>"
                    portable_sources[src_key] = cleaned
                else:
                    portable_sources[src_key] = src_val
            portable["sources"] = portable_sources
        else:
            portable[key] = value
    return portable


def _sha256_portable_assembly_config(model_root: Path) -> tuple[str, str | None]:
    """Hash portable assembly config (`config.json` + host-stripped `model.json`) & raw local `model.json`."""
    root = model_root.resolve()
    config_file = root / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(
            f"production assembly root {root} missing required config.json"
        )
    digest = hashlib.sha256()
    cfg_bytes = config_file.read_bytes()
    digest.update(b"config.json\0" + str(len(cfg_bytes)).encode("ascii") + b"\0")
    digest.update(hashlib.sha256(cfg_bytes).hexdigest().encode("ascii") + b"\n")

    local_model_json_sha: str | None = None
    model_json_file = root / "model.json"
    if model_json_file.is_file():
        raw_bytes = model_json_file.read_bytes()
        local_model_json_sha = hashlib.sha256(raw_bytes).hexdigest()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict):
            portable = _canonicalize_portable_model_json(parsed)
            encoded = json.dumps(
                portable, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            digest.update(
                b"model.json.portable\0" + str(len(encoded)).encode("ascii") + b"\0"
            )
            digest.update(hashlib.sha256(encoded).hexdigest().encode("ascii") + b"\n")
    return digest.hexdigest(), local_model_json_sha


def compute_arm_artifact_digests(
    binary: Path,
    model_root: Path,
    *,
    metallib_path: Path | None = None,
    tokenizer_path: Path | None = None,
) -> dict[str, Any]:
    """Compute portable cross-Mac SHA-256 digests + embedded build_id for `splash` & assembly dirs."""
    bin_path = binary.resolve()
    if not bin_path.is_file():
        raise FileNotFoundError(f"splash binary not found: {bin_path}")
    meta_path = (
        metallib_path.resolve()
        if metallib_path is not None
        else (bin_path.parent / "splash.metallib").resolve()
    )
    if not meta_path.is_file():
        raise FileNotFoundError(f"splash.metallib not found beside binary: {meta_path}")
    root = model_root.resolve()
    target_dir = root / "target"
    draft_dir = root / "draft"
    if not target_dir.is_dir() or not draft_dir.is_dir():
        raise FileNotFoundError(
            f"assembly root {root} must contain target/ and draft/ directories"
        )
    tok_path = (
        tokenizer_path.resolve()
        if tokenizer_path is not None
        else (root / "tokenizer").resolve()
    )
    if not tok_path.exists():
        raise FileNotFoundError(
            f"assembly root {root} missing required tokenizer/ directory: {tok_path}"
        )

    portable_cfg_sha, local_model_json_sha = _sha256_portable_assembly_config(root)
    embedded_build_id = extract_embedded_build_id(bin_path)
    return {
        "expected_build_id": embedded_build_id,
        "binary_sha256": sha256_file(bin_path),
        "metallib_sha256": sha256_file(meta_path),
        "model_sha256": sha256_path_or_dir(target_dir),
        "draft_sha256": sha256_path_or_dir(draft_dir),
        "tokenizer_sha256": sha256_path_or_dir(tok_path),
        "portable_config_sha256": portable_cfg_sha,
        "local_model_json_sha256": local_model_json_sha,
    }


def verify_on_disk_artifacts(
    manifest: dict[str, Any],
    arm_id: str,
    binary: Path,
    model_root: Path,
    *,
    metallib_path: Path | None = None,
    tokenizer_path: Path | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    expected_machine_id: str | None = None,
) -> dict[str, Any]:
    """Hash portable on-disk artifacts & embedded build_id against frozen manifest & machine_id."""
    arms = manifest.get("arms", {})
    if arm_id not in arms:
        raise ValueError(f"arm {arm_id!r} not declared in frozen manifest")
    spec = arms[arm_id]
    machine_id = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    allowed_machines = manifest.get("machines", list(DEFAULT_FLEET_MACHINES))
    if not machine_id:
        raise RuntimeError("unable to determine host hw.model machine_id")
    if expected_machine_id is not None and machine_id != expected_machine_id:
        raise RuntimeError(
            f"machine_id mismatch: expected {expected_machine_id!r}, observed {machine_id!r}"
        )
    if machine_id not in allowed_machines:
        raise RuntimeError(
            f"host machine_id {machine_id!r} not in frozen manifest machines {allowed_machines!r}"
        )

    observed = compute_arm_artifact_digests(
        binary,
        model_root,
        metallib_path=metallib_path,
        tokenizer_path=tokenizer_path,
    )
    mismatches: list[str] = []
    if observed["expected_build_id"] != spec.get("expected_build_id"):
        mismatches.append(
            f"{arm_id}.embedded_build_id: observed {observed['expected_build_id']} "
            f"!= manifest {spec.get('expected_build_id')}"
        )
    for key in ARTIFACT_DIGEST_KEYS:
        expected = spec.get(key)
        if observed[key] != expected:
            mismatches.append(
                f"{arm_id}.{key}: observed {observed[key]} != manifest {expected}"
            )
    if mismatches:
        raise ValueError(
            "on-disk artifact digest mismatch against frozen manifest: "
            + "; ".join(mismatches)
        )
    return {
        "arm_id": arm_id,
        "machine_id": machine_id,
        "embedded_build_id_observed": observed["expected_build_id"],
        "runtime_build_id_observed": None,  # Set ONLY from live /status identity.cache.build_id!
        "disk_policy": spec["disk_policy"],
        "local_model_json_sha256": observed["local_model_json_sha256"],
        **{k: observed[k] for k in ARTIFACT_DIGEST_KEYS},
    }


def _verify_observed_artifact_record(
    observed: Any,
    expected_spec: dict[str, Any],
    *,
    expected_arm_id: str,
    expected_machine_id: str,
    require_runtime_build_id: bool = True,
    runtime_build_id_mode: str | None = None,
) -> str | None:
    if not isinstance(observed, dict):
        return f"missing observed_artifacts entry for arm {expected_arm_id!r}"
    if observed.get("arm_id") != expected_arm_id:
        return f"observed_artifacts arm_id {observed.get('arm_id')!r} != {expected_arm_id!r}"
    if observed.get("machine_id") != expected_machine_id:
        return (
            f"observed_artifacts machine_id {observed.get('machine_id')!r} "
            f"!= {expected_machine_id!r}"
        )
    exp_bid = expected_spec.get("expected_build_id")
    if observed.get("embedded_build_id_observed") != exp_bid:
        return f"observed_artifacts embedded_build_id_observed mismatch for {expected_arm_id!r}"
    mode = (
        runtime_build_id_mode
        if runtime_build_id_mode is not None
        else ("required" if require_runtime_build_id else "optional")
    )
    rt_bid = observed.get("runtime_build_id_observed")
    if mode == "required":
        if rt_bid != exp_bid:
            return (
                f"observed_artifacts runtime_build_id_observed {rt_bid!r} "
                f"!= pinned {exp_bid!r} for {expected_arm_id!r}"
            )
    elif mode == "must_be_none":
        if rt_bid is not None:
            return (
                f"observed_artifacts runtime_build_id_observed must be null for "
                f"pre-Ready-only arm {expected_arm_id!r}, got {rt_bid!r}"
            )
    elif mode == "optional":
        if rt_bid is not None and rt_bid != exp_bid:
            return (
                f"observed_artifacts runtime_build_id_observed {rt_bid!r} "
                f"!= pinned {exp_bid!r} for {expected_arm_id!r}"
            )
    else:
        return f"invalid runtime_build_id_mode {mode!r}"
    if observed.get("disk_policy") != expected_spec.get("disk_policy"):
        return f"observed_artifacts disk_policy mismatch for {expected_arm_id!r}"
    for key in ARTIFACT_DIGEST_KEYS:
        if observed.get(key) != expected_spec.get(key):
            return f"observed_artifacts {expected_arm_id}.{key} does not match manifest"
    return None


def canonical_manifest_sha256(manifest: dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tokens_sha256(token_ids: Sequence[int]) -> str:
    """Compute canonical SHA-256 of packed little-endian uint32 prompt token IDs."""
    arr = array.array("I", token_ids)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Persist strict RFC-8259 JSON (no NaN/Infinity) atomically via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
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
) -> array.array:
    """Return deterministic frozen uint32 prompt token IDs identical across all 4 runs of a tetrad."""
    if token_ids is not None:
        if len(token_ids) != prompt_tokens or not all(
            _is_strict_int(t) and t >= 0 for t in token_ids
        ):
            raise ValueError(
                "frozen token_ids must have exact length prompt_tokens of nonnegative ints"
            )
        return array.array("I", token_ids)
    raw = hashlib.shake_128(
        f"splash-phase0-prompt:{prompt_seed}".encode("ascii")
    ).digest(prompt_tokens * 2)
    words = array.array("H")
    words.frombytes(raw)
    return array.array("I", (1000 + (w % 30_000) for w in words))


def plan_tetrad_orders(n_workloads: int, seed: int = 42) -> list[str]:
    """Return deterministic balanced randomized ABBA/BAAB orders for n_workloads tetrads."""
    if not _is_strict_int(n_workloads) or n_workloads <= 0:
        raise ValueError("n_workloads must be a positive integer")
    rng = random.Random(seed)
    half = n_workloads // 2
    orders = ["ABBA"] * half + ["BAAB"] * (n_workloads - half)
    rng.shuffle(orders)
    return orders


@dataclasses.dataclass(frozen=True)
class RealCorpusIndex:
    """Composite `(canonical_context_id, document_id)` and `tokens_sha256` real-corpus index."""

    contexts: dict[str, list[dict[str, Any]]]
    by_context_doc: dict[tuple[str, str], tuple[str, list[int]]]
    by_sha: dict[str, list[int]]

    def resolve(
        self, context_id: str, document_id: str, expected_sha256: str, expected_len: int
    ) -> list[int]:
        canon_ctx = canonical_context_id(context_id)
        entry = self.by_context_doc.get((canon_ctx, document_id))
        if entry is None:
            raise ValueError(
                f"real-corpus index missing ({canon_ctx!r}, {document_id!r})"
            )
        entry_sha, toks = entry
        if entry_sha != expected_sha256:
            raise ValueError(
                f"real-corpus ({canon_ctx!r}, {document_id!r}) digest {entry_sha} "
                f"!= manifest {expected_sha256}"
            )
        sha_toks = self.by_sha.get(expected_sha256)
        if sha_toks is None or sha_toks != toks:
            raise ValueError(
                f"real-corpus tokens_sha256 lookup mismatch for {expected_sha256}"
            )
        if len(toks) != expected_len or tokens_sha256(toks) != expected_sha256:
            raise ValueError(
                f"real-corpus vector length/hash validation failed for ({canon_ctx!r}, {document_id!r})"
            )
        return toks


def load_real_corpus_workloads(path: Path) -> RealCorpusIndex:
    """Load and validate frozen real-corpus tokenized workloads indexed by `(context, doc_id)` + `sha256`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("workload_source") != "real_corpus":
        raise ValueError(
            "real-corpus workloads file must be a JSON object with workload_source='real_corpus'"
        )
    contexts = raw.get("contexts")
    if not isinstance(contexts, dict) or not contexts:
        raise ValueError(
            "real-corpus workloads file must contain a non-empty 'contexts' map"
        )
    validated: dict[str, list[dict[str, Any]]] = {}
    seen_canonical: dict[str, str] = {}
    by_ctx_doc: dict[tuple[str, str], tuple[str, list[int]]] = {}
    by_sha: dict[str, list[int]] = {}
    for raw_ctx_id, docs in contexts.items():
        ctx_id = canonical_context_id(str(raw_ctx_id))
        if ctx_id in seen_canonical:
            raise ValueError(
                f"duplicate canonical context {ctx_id!r} from raw keys "
                f"{seen_canonical[ctx_id]!r} and {raw_ctx_id!r}"
            )
        seen_canonical[ctx_id] = str(raw_ctx_id)
        if not isinstance(docs, list) or not docs:
            raise ValueError(
                f"context {ctx_id!r} must contain a non-empty list of documents"
            )
        seen_docs: set[str] = set()
        seen_shas: set[str] = set()
        out_docs: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            if not isinstance(doc, dict):
                raise ValueError(f"context {ctx_id!r} entry {idx} is not an object")
            doc_id = doc.get("document_id")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(
                    f"context {ctx_id!r} entry {idx} missing non-empty document_id"
                )
            if doc_id in seen_docs:
                raise ValueError(
                    f"context {ctx_id!r} has duplicate document_id {doc_id!r}"
                )
            seen_docs.add(doc_id)
            tok_ids = doc.get("prompt_token_ids")
            if (
                not isinstance(tok_ids, list)
                or not tok_ids
                or not all(_is_strict_int(t) and t >= 0 for t in tok_ids)
            ):
                raise ValueError(
                    f"document {doc_id!r} prompt_token_ids must be a non-empty list of nonnegative ints"
                )
            max_out = doc.get("max_output_tokens")
            validate_workload_budget(len(tok_ids), max_out)
            digest = tokens_sha256(tok_ids)
            if "tokens_sha256" in doc and doc["tokens_sha256"] != digest:
                raise ValueError(
                    f"document {doc_id!r} stored tokens_sha256 does not match prompt_token_ids"
                )
            if digest in seen_shas:
                raise ValueError(
                    f"context {ctx_id!r} has duplicate token sequence on {doc_id!r}"
                )
            seen_shas.add(digest)
            by_ctx_doc[(ctx_id, doc_id)] = (digest, tok_ids)
            by_sha[digest] = tok_ids
            out_docs.append(
                {
                    "document_id": doc_id,
                    "prompt_tokens": len(tok_ids),
                    "max_output_tokens": max_out,
                    "tokens_sha256": digest,
                    "prompt_token_ids": tok_ids,
                }
            )
        validated[ctx_id] = out_docs
    return RealCorpusIndex(contexts=validated, by_context_doc=by_ctx_doc, by_sha=by_sha)


def build_frozen_manifest(
    *,
    stock_digests: dict[str, Any],
    candidate_digests: dict[str, Any] | None = None,
    stock_commit: str = STOCK_BASE_COMMIT,
    candidate_commit: str | None = None,
    machines: Sequence[str] = DEFAULT_FLEET_MACHINES,
    context_budgets: dict[str, tuple[int, int]] | None = None,
    real_corpus_contexts: dict[str, list[dict[str, Any]]] | None = None,
    workloads_file_sha256: str | None = None,
    workloads_per_cell: int = DEFAULT_MIN_TETRADS,
    seed: int = 42,
    include_nvfp4: bool = False,
    include_resident_capacity_only: bool = False,
    allow_non_stock_build_id: bool = False,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 pinned Phase 0 manifest.

    Pins `STOCK_9B9C018A_BUILD_ID` on stock binaries unless `allow_non_stock_build_id=True`
    (diagnostic mode), separates any extra `--machine` cells beyond `DEFAULT_FLEET_MACHINES`
    into `diagnostic_cells` so `required_cells` stays strictly bound to the designated
    confirmatory cells, and marks `confirmatory_eligible=True` ONLY when all real-corpus,
    stock build-ID, 2-Mac, and exact `128k`/`256k` requirements hold.
    """
    if workloads_per_cell < DEFAULT_MIN_TETRADS:
        raise ValueError(
            f"workloads_per_cell ({workloads_per_cell}) must be >= {DEFAULT_MIN_TETRADS}"
        )
    if not _is_full_commit_sha(stock_commit):
        raise ValueError(
            f"stock_commit must be a full 40-hex SHA, got {stock_commit!r}"
        )
    if (
        not allow_non_stock_build_id
        and stock_digests.get("expected_build_id") != STOCK_9B9C018A_BUILD_ID
    ):
        raise ValueError(
            f"--stock-binary embedded build_id {stock_digests.get('expected_build_id')!r} "
            f"!= canonical 9b9c018a stock build_id {STOCK_9B9C018A_BUILD_ID!r} "
            "(pass --diagnostic for non-confirmatory diagnostic builds)"
        )
    if include_nvfp4:
        if candidate_digests is None:
            raise ValueError("--include-nvfp4 requires distinct --candidate-binary")
        if not _is_full_commit_sha(candidate_commit):
            raise ValueError(
                "--include-nvfp4 requires explicit 40-hex --candidate-commit (never defaulting to stock_commit)"
            )
        if candidate_commit == stock_commit:
            raise ValueError(
                "nvfp4_compact candidate_commit must differ from stock_commit"
            )
        if candidate_digests["binary_sha256"] == stock_digests["binary_sha256"]:
            raise ValueError(
                "nvfp4_padded and nvfp4_compact cannot use identical binary_sha256"
            )
        if candidate_digests["expected_build_id"] == stock_digests["expected_build_id"]:
            raise ValueError(
                "nvfp4_padded and nvfp4_compact cannot share identical expected_build_id"
            )

    def _arm_digest_fields(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "expected_build_id": d["expected_build_id"],
            **{k: d[k] for k in ARTIFACT_DIGEST_KEYS},
        }

    ctx_map = context_budgets or dict(CONFIRMATORY_CONTEXT_BUDGETS)
    machine_list = list(machines)
    required_set: set[str] = set()
    diagnostic_cells: list[str] = []
    for machine in machine_list:
        for ctx in ctx_map:
            ck = cell_key(machine, ctx)
            if machine in DEFAULT_FLEET_MACHINES and ctx in ("128k", "256k"):
                required_set.add(ck)
            else:
                diagnostic_cells.append(ck)
    required_cells = [c for c in DEFAULT_CONFIRMATORY_CELLS if c in required_set]
    if not required_cells:
        # Pure diagnostic run on non-fleet machines.
        required_cells = list(diagnostic_cells)
        diagnostic_cells = []

    arms: dict[str, Any] = {
        "stock_resident": {
            "git_commit": stock_commit,
            "kv_format": "int8",
            "disk_policy": "matched_disk",
            "expected_slot_pitch": 4160,
            "expected_slot_bytes": 360_448,
            **_arm_digest_fields(stock_digests),
        },
        "stock_spill": {
            "git_commit": stock_commit,
            "kv_format": "int8",
            "disk_policy": "matched_disk",
            "expected_slot_pitch": 4160,
            "expected_slot_bytes": 360_448,
            **_arm_digest_fields(stock_digests),
        },
    }
    if include_resident_capacity_only:
        arms["resident_capacity_only"] = {
            "git_commit": stock_commit,
            "kv_format": "int8",
            "disk_policy": "resident_capacity_only",
            "expected_slot_pitch": None,
            "expected_slot_bytes": None,
            **_arm_digest_fields(stock_digests),
        }
    if include_nvfp4:
        assert candidate_digests is not None and candidate_commit is not None
        arms["nvfp4_padded"] = {
            "git_commit": stock_commit,
            "kv_format": "nvfp4",
            "disk_policy": "matched_disk",
            "expected_slot_pitch": 4096,
            "expected_slot_bytes": 360_448,
            **_arm_digest_fields(stock_digests),
        }
        arms["nvfp4_compact"] = {
            "git_commit": candidate_commit,
            "kv_format": "nvfp4",
            "disk_policy": "matched_disk",
            "expected_slot_pitch": 2304,
            "expected_slot_bytes": 212_992,
            **_arm_digest_fields(candidate_digests),
        }

    all_cells: list[tuple[str, str, str, str, int, int]] = []
    for machine in machine_list:
        for ctx, (pt, ot) in ctx_map.items():
            all_cells.append(
                (
                    cell_key(machine, ctx),
                    machine,
                    ctx,
                    canonical_context_id(ctx),
                    pt,
                    ot,
                )
            )
    if include_nvfp4:
        pt256, ot256 = ctx_map.get("256k", CONFIRMATORY_CONTEXT_BUDGETS["256k"])
        for machine in machine_list:
            all_cells.append(
                (
                    cell_key(machine, "256k_nvfp4"),
                    machine,
                    "256k_nvfp4",
                    "256k",
                    pt256,
                    ot256,
                )
            )
    if include_resident_capacity_only:
        pt256, ot256 = ctx_map.get("256k", CONFIRMATORY_CONTEXT_BUDGETS["256k"])
        for machine in machine_list:
            all_cells.append(
                (
                    cell_key(machine, "256k_cap_probe"),
                    machine,
                    "256k_cap_probe",
                    "256k",
                    pt256,
                    ot256,
                )
            )

    workload_source = (
        "real_corpus" if real_corpus_contexts is not None else "synthetic_seed"
    )
    workloads: dict[str, list[dict[str, Any]]] = {}

    for cell_idx, (ckey, machine, ctx, corpus_ctx, pt, ot) in enumerate(all_cells):
        validate_workload_budget(pt, ot)
        orders = plan_tetrad_orders(workloads_per_cell, seed=seed + cell_idx * 97)
        entries: list[dict[str, Any]] = []
        if real_corpus_contexts is not None:
            docs = real_corpus_contexts.get(corpus_ctx)
            if not docs or len(docs) < workloads_per_cell:
                raise ValueError(
                    f"real-corpus workloads for context {corpus_ctx!r} require at least "
                    f"{workloads_per_cell} documents, found {0 if not docs else len(docs)}"
                )
            for idx, order in enumerate(orders):
                doc = docs[idx]
                if doc["prompt_tokens"] != pt or doc["max_output_tokens"] != ot:
                    raise ValueError(
                        f"real-corpus document {doc['document_id']!r} budget "
                        f"({doc['prompt_tokens']}+{doc['max_output_tokens']}) != ({pt}+{ot})"
                    )
                entries.append(
                    {
                        "workload_id": f"{ckey}-w{idx:02d}",
                        "workload_source": "real_corpus",
                        "document_id": doc["document_id"],
                        "machine_id": machine,
                        "context_id": ctx,
                        "prompt_tokens": pt,
                        "max_output_tokens": ot,
                        "order": order,
                        "tokens_sha256": doc["tokens_sha256"],
                    }
                )
        else:
            for idx, order in enumerate(orders):
                prompt_seed = seed * 1_000_000 + cell_idx * 10_000 + idx
                toks = frozen_prompt_tokens(pt, prompt_seed=prompt_seed)
                entries.append(
                    {
                        "workload_id": f"{ckey}-w{idx:02d}",
                        "workload_source": "synthetic_seed",
                        "document_id": None,
                        "machine_id": machine,
                        "context_id": ctx,
                        "prompt_tokens": pt,
                        "max_output_tokens": ot,
                        "order": order,
                        "prompt_seed": prompt_seed,
                        "tokens_sha256": tokens_sha256(toks),
                    }
                )
        workloads[ckey] = entries

    manifest: dict[str, Any] = {
        "machines": machine_list,
        "required_cells": required_cells,
        "diagnostic_cells": diagnostic_cells,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "workload_source": workload_source,
        "workloads_file_sha256": workloads_file_sha256,
        "quietness_policy_version": QUIETNESS_POLICY_VERSION,
        "mini_4x256k_protocol": dict(MINI_4X256K_PROTOCOL),
        "diagnostic_mode": bool(allow_non_stock_build_id),
        "confirmatory_eligible": False,
        "arms": arms,
        "workloads": workloads,
    }
    manifest["confirmatory_eligible"] = (
        len(check_confirmatory_manifest_requirements(manifest, ignore_flag=True)) == 0
    )
    manifest["manifest_sha256"] = canonical_manifest_sha256(manifest)
    errors = validate_frozen_manifest(manifest)
    if errors:
        raise ValueError(
            "generated manifest failed self-validation: " + "; ".join(errors)
        )
    return manifest


def check_confirmatory_manifest_requirements(
    manifest: dict[str, Any] | None, *, ignore_flag: bool = False
) -> list[str]:
    """Return reasons a manifest is diagnostic-only rather than confirmatory."""
    reasons: list[str] = []
    if not isinstance(manifest, dict):
        return ["missing frozen manifest"]
    if manifest.get("diagnostic_mode", False) is True:
        reasons.append(
            "manifest was planned with diagnostic_mode=True (--diagnostic -> DIAGNOSTIC_ONLY)"
        )
    if manifest.get("quietness_policy_version") != QUIETNESS_POLICY_VERSION:
        reasons.append(
            f"quietness_policy_version={manifest.get('quietness_policy_version')!r} "
            f"!= required {QUIETNESS_POLICY_VERSION!r} (legacy/unversioned manifest is DIAGNOSTIC_ONLY)"
        )
    if manifest.get("mini_4x256k_protocol") != MINI_4X256K_PROTOCOL:
        reasons.append(
            f"mini_4x256k_protocol={manifest.get('mini_4x256k_protocol')!r} "
            f"!= required {MINI_4X256K_PROTOCOL!r}"
        )
    if manifest.get("workload_source") != "real_corpus":
        reasons.append(
            f"workload_source={manifest.get('workload_source')!r} != 'real_corpus' "
            "(synthetic seeded PRNG workloads are DIAGNOSTIC_ONLY)"
        )
    if not ignore_flag and manifest.get("confirmatory_eligible") is not True:
        reasons.append("manifest confirmatory_eligible is not True")
    arms = manifest.get("arms", {})
    for stock_arm in ("stock_resident", "stock_spill"):
        bid = arms.get(stock_arm, {}).get("expected_build_id")
        if bid != STOCK_9B9C018A_BUILD_ID:
            reasons.append(
                f"{stock_arm}.expected_build_id={bid!r} != canonical 9b9c018a {STOCK_9B9C018A_BUILD_ID!r}"
            )
    machines = manifest.get("machines", [])
    for mac in DEFAULT_FLEET_MACHINES:
        if mac not in machines:
            reasons.append(f"missing required confirmatory machine {mac!r}")
    required_cells = manifest.get("required_cells", [])
    if tuple(required_cells) != DEFAULT_CONFIRMATORY_CELLS:
        reasons.append(
            f"required_cells {required_cells!r} != designated confirmatory cells {list(DEFAULT_CONFIRMATORY_CELLS)!r}"
        )
    if manifest.get("bootstrap_draws") != BOOTSTRAP_DRAWS:
        reasons.append(
            f"bootstrap_draws={manifest.get('bootstrap_draws')!r} != {BOOTSTRAP_DRAWS}"
        )
    workloads = manifest.get("workloads", {})
    for cell in DEFAULT_CONFIRMATORY_CELLS:
        items = workloads.get(cell)
        if not isinstance(items, list) or len(items) < DEFAULT_MIN_TETRADS:
            reasons.append(
                f"confirmatory cell {cell!r} has fewer than {DEFAULT_MIN_TETRADS} workloads"
            )
            continue
        _, ctx = parse_cell_key(cell)
        exp_pt, exp_ot = CONFIRMATORY_CONTEXT_BUDGETS[ctx]
        seen_docs: set[str] = set()
        for w in items:
            if w.get("workload_source") != "real_corpus":
                reasons.append(
                    f"cell {cell!r} workload {w.get('workload_id')!r} is not real_corpus"
                )
                break
            doc_id = w.get("document_id")
            if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in seen_docs:
                reasons.append(
                    f"cell {cell!r} workload {w.get('workload_id')!r} missing unique document_id"
                )
                break
            seen_docs.add(doc_id)
            if w.get("prompt_tokens") != exp_pt or w.get("max_output_tokens") != exp_ot:
                reasons.append(
                    f"cell {cell!r} workload {w.get('workload_id')!r} uses reduced/non-confirmatory "
                    f"budget ({w.get('prompt_tokens')}+{w.get('max_output_tokens')}) != "
                    f"({exp_pt}+{exp_ot})"
                )
                break
    return reasons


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

    effective_disk_bytes = max_cache_disk_bytes
    if arm == "resident_capacity_only":
        effective_disk_bytes = 0
    elif effective_disk_bytes is not None:
        if not _is_strict_int(effective_disk_bytes) or effective_disk_bytes <= 0:
            raise ValueError(
                "matched_disk arms require positive max_cache_disk_bytes "
                "(use arm='resident_capacity_only' for MAX_CACHE_DISK_BYTES=0)"
            )

    cmd = [
        str(binary),
        "serve-native",
        str(model_root),
        str(max_context),
        str(max_memory_bytes),
    ]
    if effective_disk_bytes is not None:
        cmd.append(str(effective_disk_bytes))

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
    if cache_dir is not None and arm != "resident_capacity_only":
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


NON_SERVER_PYTHON_TOOLS = frozenset(
    {
        "pytest",
        "py.test",
        "ruff",
        "mypy",
        "flake8",
        "black",
        "isort",
        "pip",
        "pip3",
        "uv",
        "tox",
        "nox",
        "coverage",
        "gunicorn",
        "uvicorn",
    }
)


_ARGV0_STOP_RE = re.compile(
    r"(?:\.py(?:\s|$)|(?:^|\s)--|(?:^|\s)-[A-Za-z]|\s(?:/|\.\.?/))"
)


def _strip_comm_prefix(comm: str, raw_args: str) -> str:
    """Strip exact `comm` executable path (or framework-symlinked venv Python argv[0]) from `args`."""
    c = comm.strip()
    a = raw_args.strip()
    if not a:
        return ""
    if a == c:
        return ""
    if a.startswith(c) and (len(a) == len(c) or a[len(c)].isspace()):
        return a[len(c) :].lstrip()
    base = Path(c).name
    if base and a.startswith(base) and (len(a) == len(base) or a[len(base)].isspace()):
        return a[len(base) :].lstrip()
    # Framework-symlinked venv Python (comm is .../Python while argv[0] may contain spaces, " - ", or "Python" dirs).
    if base and PYTHON_EXE_RE.fullmatch(base):
        bare_py = re.match(r"^python(?:\d+(?:\.\d+)*)?(?=\s|$)", a, re.IGNORECASE)
        if bare_py:
            return a[bare_py.end() :].lstrip()
        for pattern in (
            r"/(?:bin|MacOS)/python(?:\d+(?:\.\d+)*)?(?=\s|$)",
            r"/python(?:\d+(?:\.\d+)*)?(?=\s|$)",
        ):
            matches = list(re.finditer(pattern, a, re.IGNORECASE))
            if matches and _ARGV0_STOP_RE.search(a[: matches[0].start()]) is None:
                best = matches[0]
                for m in matches[1:]:
                    between = a[best.end() : m.start()]
                    if "/" in between and _ARGV0_STOP_RE.search(between) is None:
                        best = m
                    else:
                        break
                return a[best.end() :].lstrip()
    # Fallback: locate `/base ` boundary if argv[0] was a relative/symlink spelling of comm.
    marker = f"/{base}"
    pos = a.find(marker)
    if pos != -1:
        end = pos + len(marker)
        if end == len(a) or a[end].isspace():
            return a[end:].lstrip()
    parts = a.split(None, 1)
    return parts[1].lstrip() if len(parts) > 1 else ""


def _match_python_script_path(rem: str) -> bool:
    """Match ONLY the first positional Python entrypoint script against `server/server.py`."""
    rem = rem.lstrip()
    if not rem:
        return False
    if rem[0] in ("'", '"'):
        try:
            first_arg = shlex.split(rem)[0]
        except ValueError:
            first_arg = rem.split(None, 1)[0].strip("'\"")
        norm = first_arg.replace("\\", "/")
        return norm == "server/server.py" or norm.endswith("/server/server.py")

    tokens = rem.split()
    first = tokens[0].replace("\\", "/")
    if first == "server/server.py" or first.endswith("/server/server.py"):
        return True
    if first.endswith(".py"):
        return False
    first_path = Path(first)
    if (
        first_path.parent.name == "bin"
        or first_path.name.lower() in NON_SERVER_PYTHON_TOOLS
        or os.path.isfile(first)
    ):
        return False

    # Reconstruct a single unquoted spaced path ending at the first `.py` token;
    # stop immediately on console-script `/bin/<name>` boundaries, flags, or new path args.
    parts = [first]
    for tok in tokens[1:]:
        norm_tok = tok.replace("\\", "/")
        if (
            norm_tok.startswith(("-", "/", "./", "../"))
            or norm_tok == "server/server.py"
        ):
            return False
        parts.append(norm_tok)
        candidate = " ".join(parts)
        if norm_tok.endswith(".py"):
            return candidate == "server/server.py" or candidate.endswith(
                "/server/server.py"
            )
        cand_path = Path(candidate)
        if (
            cand_path.parent.name == "bin"
            or cand_path.name.lower() in NON_SERVER_PYTHON_TOOLS
            or os.path.isfile(candidate)
        ):
            return False
    return False


def _parse_python_tail_for_server(tail_str: str) -> bool:
    """Inspect Python interpreter arguments after executable for `server.server` or `server/server.py`."""
    rem = tail_str.lstrip()
    while rem:
        if not rem.startswith("-"):
            return _match_python_script_path(rem)

        tok_match = re.match(r"^(\S+)(?:\s+(.*))?$", rem)
        if not tok_match:
            return False
        tok = tok_match.group(1)
        rest = (tok_match.group(2) or "").lstrip()

        if tok == "--":
            return _match_python_script_path(rest)
        if tok == "--check-hash-based-pycs":
            next_m = re.match(r"^\S+(?:\s+(.*))?$", rest)
            rem = (next_m.group(1) or "").lstrip() if next_m else ""
            continue
        if tok.startswith("--"):
            rem = rest
            continue
        if tok == "-c" or tok.startswith("-c"):
            return False
        if tok in ("-W", "-X"):
            next_m = re.match(r"^\S+(?:\s+(.*))?$", rest)
            rem = (next_m.group(1) or "").lstrip() if next_m else ""
            continue
        if tok.startswith(("-W", "-X")):
            rem = rest
            continue

        # Short flags, possibly combined (`-um`, `-Pum`, `-mserver.server`, `-umserver.server`).
        flags = tok[1:]
        m_pos = flags.find("m")
        if m_pos != -1 and all(ch in PYTHON_NOARG_SHORT_FLAGS for ch in flags[:m_pos]):
            mod_attached = flags[m_pos + 1 :]
            if mod_attached:
                mod = mod_attached
            else:
                if not rest:
                    return False
                mod = rest.split(None, 1)[0]
            return mod in ("server.server", "server")
        if all(ch in PYTHON_NOARG_SHORT_FLAGS for ch in flags):
            rem = rest
            continue
        # Unknown short flag: skip token and continue scanning flags safely.
        rem = rest
    return False


def _is_conflicting_server_tuple(comm: str, raw_args: str) -> str | None:
    """Classify one `(comm, args)` process record cleanly without space-splitting `comm`."""
    exe_base = Path(comm.strip()).name
    if not exe_base or exe_base.lower() in SHELL_EXES:
        return None
    tail_str = _strip_comm_prefix(comm, raw_args)
    if exe_base == "splash":
        try:
            tokens = shlex.split(tail_str)
        except ValueError:
            tokens = tail_str.split()
        for tok in tokens:
            if tok.startswith("-"):
                continue
            return "splash" if tok in ("serve-native", "serve") else None
        return None
    if PYTHON_EXE_RE.fullmatch(exe_base):
        return exe_base if _parse_python_tail_for_server(tail_str) else None
    return None


def _parse_pid_column_ps(output: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in output.splitlines():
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
        mapping[pid] = parts[1].strip()
    return mapping


def collect_macos_process_table(
    *,
    timeout_s: float = 5.0,
    run_cmd: Callable[..., Any] = subprocess.run,
) -> list[tuple[int, str, str]]:
    """Pair `ps -axo pid=,comm=` with `ps -axo pid=,args=` by PID and reconcile newly-visible PIDs."""
    comm_res = run_cmd(
        ["ps", "-axo", "pid=,comm="],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if comm_res.returncode != 0:
        raise RuntimeError(f"ps comm preflight exited {comm_res.returncode}")
    args_res = run_cmd(
        ["ps", "-axo", "pid=,args="],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if args_res.returncode != 0:
        raise RuntimeError(f"ps args preflight exited {args_res.returncode}")
    comm_map = _parse_pid_column_ps(comm_res.stdout)
    args_map = _parse_pid_column_ps(args_res.stdout)
    if not comm_map or not args_map:
        raise RuntimeError("empty process table while checking for running Splash")
    missing_comm_pids = sorted(set(args_map) - set(comm_map))
    if missing_comm_pids:
        followup = run_cmd(
            [
                "ps",
                "-p",
                ",".join(str(p) for p in missing_comm_pids),
                "-o",
                "pid=,comm=",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if followup.returncode == 0 and followup.stdout:
            comm_map.update(_parse_pid_column_ps(followup.stdout))
    return [(pid, comm, args_map.get(pid, comm)) for pid, comm in comm_map.items()]


def check_no_conflicting_splash_process_table(
    processes: Sequence[tuple[int, str, str]], own_pids: set[int]
) -> list[str]:
    """Return conflicting Splash server processes as `(pid, exe_base)` only (never dumping argv)."""
    if not processes:
        raise RuntimeError("empty process table while checking for running Splash")
    conflicts: list[str] = []
    for pid, comm, raw_args in processes:
        if pid in own_pids:
            continue
        exe_base = _is_conflicting_server_tuple(comm, raw_args)
        if exe_base is not None:
            conflicts.append(f"pid={pid} ({exe_base})")
    return conflicts


def check_no_conflicting_splash_processes(
    ps_output: str, own_pids: set[int]
) -> list[str]:
    """Compatibility helper parsing `pid\\tcomm\\targs` or `pid args` lines into `(pid, comm, args)`."""
    if not ps_output or not ps_output.strip():
        raise RuntimeError("empty process listing while checking for running Splash")
    table: list[tuple[int, str, str]] = []
    for line in ps_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "\t" in stripped:
            parts = stripped.split("\t", 2)
            if len(parts) == 3:
                try:
                    table.append(
                        (int(parts[0].strip()), parts[1].strip(), parts[2].strip())
                    )
                except ValueError:
                    continue
                continue
        parts = stripped.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        raw = parts[1].strip()
        # Infer comm for plain single-column fixtures cleanly.
        m_splash = re.match(r"^((?:.*/)?splash)(?:\s|$)", raw)
        m_py = re.match(
            r"^((?:.*/)?python(?:\d+(?:\.\d+)*)?)(?:\s|$)", raw, re.IGNORECASE
        )
        if m_splash:
            comm = m_splash.group(1)
        elif m_py:
            comm = m_py.group(1)
        else:
            comm = raw.split(None, 1)[0]
        table.append((pid, comm, raw))
    return check_no_conflicting_splash_process_table(table, own_pids)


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
    disk_policy: str = "matched_disk",
    before_instance_id: str | None = None,
    after_instance_id: str | None = None,
    expected_build_id: str | None = None,
    expected_kv_format: str | None = None,
    expected_model_sha256: str | None = None,
    expected_layout_sha256: str | None = None,
    expected_slot_bytes: int | None = None,
    require_spill_activity: bool = True,
) -> dict[str, Any]:
    """Verify real golden /status paths (Status.cpp & MemoryPlan.cpp)."""
    if mode not in ("spill", "resident"):
        raise ValueError(f"mode must be 'spill' or 'resident', got {mode!r}")
    if disk_policy not in DISK_POLICIES:
        raise ValueError(f"invalid disk_policy: {disk_policy!r}")
    if disk_policy == "resident_capacity_only" and mode != "resident":
        raise ValueError("resident_capacity_only disk_policy requires mode='resident'")

    def _fail(reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "valid": False,
            "reason": reason,
            "read_delta": 0,
            "logical_read_bytes_delta": 0,
            "disk_read_bytes_delta": 0,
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
    if expected_build_id is not None and build_id != expected_build_id:
        return _fail(
            f"identity.cache.build_id mismatch: expected {expected_build_id!r}, observed {build_id!r}"
        )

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

    kv_spill_plan = dig(after_status, "memory_plan.budget.kv_spill")
    slot_bytes_observed = _strict_int_field(
        after_status, "memory_plan.budget.kv_spill.slot_bytes"
    )
    if disk_policy == "resident_capacity_only":
        if kv_spill_plan is not None:
            return _fail(
                "resident_capacity_only (MAX_CACHE_DISK_BYTES=0) expected memory_plan.budget.kv_spill=null"
            )
    elif expected_slot_bytes is not None and slot_bytes_observed != expected_slot_bytes:
        return _fail(
            f"memory_plan.budget.kv_spill.slot_bytes mismatch (possible swapped build): "
            f"expected {expected_slot_bytes}, observed {slot_bytes_observed}"
        )

    disk_read_b = _strict_int_field(before_status, "disk.read_bytes")
    disk_read_a = _strict_int_field(after_status, "disk.read_bytes")
    if disk_read_b is None or disk_read_a is None:
        return _fail("missing disk.read_bytes in before or after /status")
    disk_read_delta = disk_read_a - disk_read_b
    if disk_read_delta < 0:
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

    if mode == "spill" and require_spill_activity:
        if read_delta <= 0 or bytes_delta <= 0:
            return _fail(
                "spill arm recorded zero cold block_cache.read or read_bytes (warm-only hits rejected)",
                metrics,
            )
        if spilled_a <= 0 and index_a <= 0:
            return _fail(
                "spill arm reported zero spilled/index pages in kv_spill.pages", metrics
            )
        if sp_req_delta + conv_delta <= 0:
            return _fail(
                "spill arm recorded zero spill or converted requests in kv_spill.requests",
                metrics,
            )
    elif mode == "resident":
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


def _stats_from_raw_ps(
    raw_ps_samples: Sequence[float], logical_cpus: int
) -> tuple[float | None, float | None, float | None]:
    if not raw_ps_samples:
        return None, None, None
    norm = [float(v) / float(logical_cpus) for v in raw_ps_samples]
    sorted_vals = sorted(norm)
    return (
        sum(norm) / float(len(norm)),
        _percentile(sorted_vals, 0.95),
        sorted_vals[-1],
    )


def _cpu_stats_quiet(
    mean_pct: float | None, p95_pct: float | None, max_pct: float | None
) -> bool:
    return (
        mean_pct is not None
        and p95_pct is not None
        and max_pct is not None
        and mean_pct <= MEAN_MACHINE_CPU_LIMIT_PERCENT
        and p95_pct <= P95_MACHINE_CPU_LIMIT_PERCENT
        and max_pct < MAX_MACHINE_CPU_LIMIT_PERCENT
    )


def summarize_environment_window(
    samples: Sequence[EnvironmentSample],
    *,
    decode_start_index: int | None = None,
    sample_timestamps: Sequence[float] | None = None,
    decode_started_at: float | None = None,
    logical_cpus: int | None = None,
    require_decode_samples: bool = False,
) -> dict[str, Any]:
    """Evaluate strict JSON-safe core-normalized full-window + raw_samples[decode_start_index:] quietness."""
    n_cpus = max(
        1,
        logical_cpus
        if logical_cpus is not None
        else (
            max(1, int(samples[0].logical_cpus)) if samples else (os.cpu_count() or 1)
        ),
    )
    if sample_timestamps is not None and len(sample_timestamps) != len(samples):
        raise ValueError("sample_timestamps length must match samples length")
    if not samples:
        return {
            "logical_cpus": n_cpus,
            "raw_samples": [],
            "sample_count": 0,
            "mean_machine_cpu_pct": None,
            "p95_machine_cpu_pct": None,
            "max_machine_cpu_pct": None,
            "decode_start_index": None,
            "decode_raw_samples": [],
            "decode_sample_count": 0,
            "decode_mean_machine_cpu_pct": None,
            "decode_p95_machine_cpu_pct": None,
            "decode_max_machine_cpu_pct": None,
            "probe_error_count": 1,
            "probe_errors": ["no environment samples collected during measured window"],
            "thermal_ok": False,
            "quiet": False,
        }

    probe_errors: list[str] = []
    raw_samples: list[float] = []
    thermal_ok = True
    resolved_decode_start: int | None = None
    for idx, s in enumerate(samples):
        if not (s.thermal_ok and s.runtime_thermal_ok):
            thermal_ok = False
        if s.probe_error:
            probe_errors.append(s.probe_error)
            continue
        if (
            s.foreign_cpu_percent is None
            or not _is_finite_number(s.foreign_cpu_percent)
            or float(s.foreign_cpu_percent) < 0.0
        ):
            probe_errors.append("nonfinite or negative foreign CPU reading")
            continue
        if resolved_decode_start is None:
            if sample_timestamps is not None and decode_started_at is not None:
                if sample_timestamps[idx] >= decode_started_at:
                    resolved_decode_start = len(raw_samples)
            elif decode_start_index is not None and idx >= decode_start_index:
                resolved_decode_start = len(raw_samples)
        raw_samples.append(float(s.foreign_cpu_percent))

    decode_raw_samples = (
        raw_samples[resolved_decode_start:] if resolved_decode_start is not None else []
    )
    mean_pct, p95_pct, max_pct = _stats_from_raw_ps(raw_samples, n_cpus)
    dec_mean, dec_p95, dec_max = _stats_from_raw_ps(decode_raw_samples, n_cpus)
    probe_error_count = len(probe_errors)
    full_ok = _cpu_stats_quiet(mean_pct, p95_pct, max_pct)
    if resolved_decode_start is not None and decode_raw_samples:
        decode_ok = _cpu_stats_quiet(dec_mean, dec_p95, dec_max)
    else:
        decode_ok = not require_decode_samples
    quiet = probe_error_count == 0 and thermal_ok and full_ok and decode_ok
    return {
        "logical_cpus": n_cpus,
        "raw_samples": raw_samples,
        "sample_count": len(raw_samples),
        "mean_machine_cpu_pct": mean_pct,
        "p95_machine_cpu_pct": p95_pct,
        "max_machine_cpu_pct": max_pct,
        "decode_start_index": resolved_decode_start,
        "decode_raw_samples": decode_raw_samples,
        "decode_sample_count": len(decode_raw_samples),
        "decode_mean_machine_cpu_pct": dec_mean,
        "decode_p95_machine_cpu_pct": dec_p95,
        "decode_max_machine_cpu_pct": dec_max,
        "probe_error_count": probe_error_count,
        "probe_errors": probe_errors,
        "thermal_ok": thermal_ok,
        "quiet": quiet,
    }


def _validate_environment_window(
    window: Any,
    *,
    claimed_quiet: bool | None = None,
    require_decode_samples: bool = False,
) -> str | None:
    """Validate strict JSON-safe environment_window with raw_samples[decode_start_index:] & bidirectional quiet."""
    if not isinstance(window, dict):
        return "environment_window must be a JSON object"
    n_cpus = window.get("logical_cpus")
    if not _is_strict_int(n_cpus) or n_cpus < 1:
        return "environment_window.logical_cpus must be a positive integer"
    thermal_ok = window.get("thermal_ok")
    if not _is_strict_bool(thermal_ok):
        return "environment_window.thermal_ok must be a strict boolean"
    rec_quiet = window.get("quiet")
    if not _is_strict_bool(rec_quiet):
        return "environment_window.quiet must be a strict boolean"
    probe_err_count = window.get("probe_error_count")
    if not _is_strict_int(probe_err_count) or probe_err_count < 0:
        return (
            "environment_window.probe_error_count must be a nonnegative strict integer"
        )
    raw_errs = window.get("probe_errors", [])
    if not isinstance(raw_errs, list) or not all(isinstance(e, str) for e in raw_errs):
        return "environment_window.probe_errors must be a list of strings"
    if len(raw_errs) != probe_err_count:
        return (
            f"environment_window.probe_error_count ({probe_err_count}) "
            f"!= len(probe_errors) ({len(raw_errs)})"
        )

    raw = window.get("raw_samples")
    sample_count = window.get("sample_count")
    if not isinstance(raw, list) or not all(
        _is_finite_number(x) and float(x) >= 0.0 for x in raw
    ):
        return "environment_window.raw_samples must be a list of finite nonnegative numbers"
    if not _is_strict_int(sample_count) or sample_count != len(raw):
        return (
            f"environment_window.sample_count ({sample_count!r}) "
            f"!= len(raw_samples) ({len(raw)})"
        )
    if sample_count == 0 and probe_err_count == 0:
        return "environment_window has zero raw_samples with probe_error_count == 0"

    has_dec_start = "decode_start_index" in window
    dec_start = window.get("decode_start_index")
    if require_decode_samples and probe_err_count == 0:
        if (
            not has_dec_start
            or not _is_strict_int(dec_start)
            or not (0 <= dec_start < len(raw))
        ):
            return (
                f"environment_window.decode_start_index ({dec_start!r}) must be an int "
                f"in [0, {len(raw)}) for successful error-free timing slots"
            )
    elif dec_start is not None:
        if not _is_strict_int(dec_start) or not (0 <= dec_start < len(raw)):
            return (
                f"environment_window.decode_start_index ({dec_start!r}) out of bounds "
                f"for raw_samples length {len(raw)}"
            )

    expected_dec_raw = (
        [float(x) for x in raw[dec_start:]] if dec_start is not None else []
    )
    expected_dec_count = len(expected_dec_raw)
    if "decode_raw_samples" in window:
        dec_raw = window.get("decode_raw_samples")
        if not isinstance(dec_raw, list) or not all(
            _is_finite_number(x) and float(x) >= 0.0 for x in dec_raw
        ):
            return "environment_window.decode_raw_samples must be a list of finite nonnegative numbers"
        if len(dec_raw) != expected_dec_count or any(
            abs(float(got) - exp) > 1e-9
            for got, exp in zip(dec_raw, expected_dec_raw, strict=True)
        ):
            return (
                "environment_window.decode_raw_samples does not match "
                "raw_samples[decode_start_index:]"
            )
    if "decode_sample_count" in window or dec_start is not None:
        dec_count = window.get("decode_sample_count")
        if not _is_strict_int(dec_count) or dec_count != expected_dec_count:
            return (
                f"environment_window.decode_sample_count ({dec_count!r}) "
                f"!= len(raw_samples[decode_start_index:]) ({expected_dec_count})"
            )

    exp_mean, exp_p95, exp_max = _stats_from_raw_ps([float(x) for x in raw], n_cpus)
    for key, exp_val in (
        ("mean_machine_cpu_pct", exp_mean),
        ("p95_machine_cpu_pct", exp_p95),
        ("max_machine_cpu_pct", exp_max),
    ):
        got_val = window.get(key)
        if exp_val is None:
            if got_val is not None:
                return f"environment_window.{key} must be null when sample_count == 0"
        elif not _is_finite_number(got_val) or abs(float(got_val) - exp_val) > 1e-6:
            return f"environment_window.{key} disagrees with raw_samples / logical_cpus"

    exp_dmean, exp_dp95, exp_dmax = _stats_from_raw_ps(expected_dec_raw, n_cpus)
    for key, exp_val in (
        ("decode_mean_machine_cpu_pct", exp_dmean),
        ("decode_p95_machine_cpu_pct", exp_dp95),
        ("decode_max_machine_cpu_pct", exp_dmax),
    ):
        if key not in window and exp_val is None:
            continue
        got_val = window.get(key)
        if exp_val is None:
            if got_val is not None:
                return f"environment_window.{key} must be null when decode_sample_count == 0"
        elif not _is_finite_number(got_val) or abs(float(got_val) - exp_val) > 1e-6:
            return (
                f"environment_window.{key} disagrees with "
                "raw_samples[decode_start_index:] / logical_cpus"
            )

    full_ok = _cpu_stats_quiet(exp_mean, exp_p95, exp_max)
    if expected_dec_count > 0:
        decode_ok = _cpu_stats_quiet(exp_dmean, exp_dp95, exp_dmax)
    else:
        decode_ok = not require_decode_samples
    expected_quiet = probe_err_count == 0 and thermal_ok and full_ok and decode_ok
    if rec_quiet != expected_quiet:
        return (
            f"environment_window.quiet={rec_quiet} disagrees with recomputed "
            f"expected_quiet={expected_quiet}"
        )
    if claimed_quiet is not None and claimed_quiet != expected_quiet:
        return (
            f"claimed quiet={claimed_quiet} disagrees with recomputed "
            f"expected_quiet={expected_quiet}"
        )
    return None


def probe_macos_environment(
    own_pids_provider: Callable[[], set[int]] | set[int] | None = None,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    *,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    logical_cpus: int | None = None,
) -> EnvironmentSample:
    """Fail-closed macOS thermal, runtime thermal_state, and JSON-safe core-normalized foreign-CPU probe."""
    n_cpus = max(1, logical_cpus if logical_cpus is not None else (os.cpu_count() or 1))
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
            foreign_cpu_percent=None,
            cpu_ok=False,
            probe_error=f"pmset failed: {error}",
            logical_cpus=n_cpus,
            machine_cpu_percent=None,
        )
    if therm.returncode != 0:
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason="probe_error",
            foreign_cpu_percent=None,
            cpu_ok=False,
            probe_error=f"pmset exited {therm.returncode}",
            logical_cpus=n_cpus,
            machine_cpu_percent=None,
        )
    thermal_ok, thermal_reason = parse_pmset_therm(therm.stdout + "\n" + therm.stderr)
    if thermal_reason.startswith("probe_error:"):
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason=thermal_reason,
            foreign_cpu_percent=None,
            cpu_ok=False,
            probe_error=thermal_reason,
            logical_cpus=n_cpus,
            machine_cpu_percent=None,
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
            foreign_cpu_percent=None,
            cpu_ok=False,
            probe_error=f"ps probe failed: {error}",
            logical_cpus=n_cpus,
            machine_cpu_percent=None,
        )

    machine_cpu_pct = foreign_cpu / float(n_cpus)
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
                cpu_ok=machine_cpu_pct < MAX_MACHINE_CPU_LIMIT_PERCENT,
                runtime_thermal_ok=False,
                runtime_thermal_state="unknown",
                probe_error=f"runtime thermal probe failed: {error}",
                logical_cpus=n_cpus,
                machine_cpu_percent=machine_cpu_pct,
            )

    return EnvironmentSample(
        thermal_ok=thermal_ok,
        thermal_reason=thermal_reason,
        foreign_cpu_percent=foreign_cpu,
        cpu_ok=machine_cpu_pct < MAX_MACHINE_CPU_LIMIT_PERCENT,
        runtime_thermal_ok=runtime_thermal_ok,
        runtime_thermal_state=runtime_thermal_state,
        logical_cpus=n_cpus,
        machine_cpu_percent=machine_cpu_pct,
    )


def _is_pre_ready_failure(sample: RunSample) -> bool:
    if sample.ok:
        return False
    fk = sample.failure_kind or ""
    return fk in (
        "memory_budget_admission",
        "context_budget_admission",
        "invalid_memory_budget_bytes",
        "invalid_context_budget_plan_bound",
    ) or fk.startswith("start_failed_")


def _is_verified_memory_capacity_refusal(
    sample: RunSample,
    *,
    arm_spec: dict[str, Any] | None = None,
    workload_spec: dict[str, Any] | None = None,
) -> bool:
    """Validate verified memory/context-budget refusal including build IDs, bounds, and disk policy."""
    if sample.ok or not sample.memory_capacity_receipt_verified:
        return False
    if sample.failure_kind not in MEMORY_CAPACITY_FAILURE_KINDS:
        return False
    if sample.failure_kind in ("memory_budget_admission", "context_budget_admission"):
        if sample.runtime_build_id_observed is not None:
            return False
    if arm_spec is not None:
        exp_bid = arm_spec.get("expected_build_id")
        if exp_bid is not None:
            if sample.embedded_build_id_observed != exp_bid:
                return False
            if (
                sample.failure_kind == "memory_capacity_admission"
                and sample.runtime_build_id_observed != exp_bid
            ):
                return False
    if sample.failure_kind == "memory_budget_admission":
        # Startup StartFailedEvent(MEMORY_BUDGET): requires startup_required_bytes > startup_budget_bytes > 0!
        req_b = sample.startup_required_bytes
        bud_b = sample.startup_budget_bytes
        if (
            not _is_strict_int(req_b)
            or not _is_strict_int(bud_b)
            or not (req_b > bud_b > 0)
        ):
            return False
    elif sample.failure_kind == "context_budget_admission":
        # Valid ONLY on resident_capacity_only (--max-cache-disk 0) with 0 < plan < requested!
        if (
            arm_spec is not None
            and arm_spec.get("disk_policy") != "resident_capacity_only"
        ):
            return False
        req_ctx = sample.requested_context_tokens
        if workload_spec is not None:
            expected_req = (
                workload_spec["prompt_tokens"] + workload_spec["max_output_tokens"]
            )
            if req_ctx != expected_req:
                return False
        plan_ctx = sample.plan_context_tokens
        if (
            not _is_strict_int(plan_ctx)
            or not _is_strict_int(req_ctx)
            or not (0 < plan_ctx < req_ctx)
        ):
            return False
    return True


def _sample_failure_reason(
    sample: RunSample,
    *,
    mode: str,
    arm_spec: dict[str, Any] | None = None,
    workload_spec: dict[str, Any] | None = None,
) -> str | None:
    if not _is_strict_bool(sample.ok) or not sample.ok:
        return sample.failure_kind or "run_failed"
    if (
        not _is_finite_number(sample.tokens_per_second)
        or sample.tokens_per_second <= 0.0
    ):
        return "nonpositive_rate"
    if sample.bounded:
        return "context_clipped"
    if sample.finish_reason != "length":
        return f"premature_finish_{sample.finish_reason}"
    if sample.verify_rows_observed != "all":
        return "verify_rows_mismatch"
    if not sample.kv_format_observed:
        return "missing_kv_format_observed"
    if sample.spill_read_failures_delta > 0:
        return "spill_read_failure"

    if (
        not _is_strict_int(sample.completion_tokens_actual)
        or not _is_strict_int(sample.first_emit_tokens)
        or not _is_strict_int(sample.decode_micros)
        or sample.first_emit_tokens <= 0
        or sample.first_emit_tokens >= sample.completion_tokens_actual
        or sample.decode_micros <= 0
    ):
        return "invalid_raw_decode_fields"

    recomputed = compute_pure_decode_tps(
        sample.completion_tokens_actual,
        sample.first_emit_tokens,
        sample.decode_micros,
    )
    rel_err = abs(sample.tokens_per_second - recomputed) / max(recomputed, 1e-12)
    if rel_err > RATE_REL_TOLERANCE:
        return (
            f"tokens_per_second_mismatch(stored={sample.tokens_per_second:.6f},"
            f"recomputed={recomputed:.6f})"
        )

    if workload_spec is not None:
        exp_pt = workload_spec["prompt_tokens"]
        exp_ot = workload_spec["max_output_tokens"]
        exp_sha = workload_spec.get("tokens_sha256")
        if sample.prompt_tokens_actual != exp_pt:
            return f"prompt_tokens_mismatch({sample.prompt_tokens_actual}!={exp_pt})"
        if sample.completion_tokens_actual != exp_ot:
            return f"completion_tokens_mismatch({sample.completion_tokens_actual}!={exp_ot})"
        if exp_sha is not None and sample.workload_tokens_sha256 != exp_sha:
            return "workload_tokens_sha256_mismatch"

    if arm_spec is not None:
        exp_bid = arm_spec.get("expected_build_id")
        if exp_bid is not None:
            if sample.embedded_build_id_observed != exp_bid:
                return f"embedded_build_id_mismatch({sample.embedded_build_id_observed}!={exp_bid})"
            if sample.runtime_build_id_observed != exp_bid:
                return f"runtime_build_id_mismatch({sample.runtime_build_id_observed}!={exp_bid})"
        exp_fmt = arm_spec.get("kv_format")
        if exp_fmt is not None and sample.kv_format_observed != exp_fmt:
            return f"kv_format_mismatch({sample.kv_format_observed}!={exp_fmt})"
        disk_policy = arm_spec.get("disk_policy", "matched_disk")
        exp_slot = arm_spec.get("expected_slot_bytes")
        if disk_policy == "resident_capacity_only":
            if sample.slot_bytes_observed is not None:
                return "unexpected_slot_bytes_on_resident_capacity_only"
        elif exp_slot is not None and sample.slot_bytes_observed != exp_slot:
            return f"slot_bytes_mismatch({sample.slot_bytes_observed}!={exp_slot})"

    if mode == "spill":
        if sample.spill_read_delta <= 0 or sample.spill_read_bytes_delta <= 0:
            return "missing_spill_delta"
        if sample.spilled_pages <= 0 and sample.index_pages <= 0:
            return "missing_spilled_pages"
        if sample.spill_requests_delta + sample.converted_requests_delta <= 0:
            return "missing_spill_requests_delta"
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
    else:
        return f"unknown_mode_{mode}"
    return None


def _attempt_has_stage_a_fault(
    base_runs: Sequence[RunSample],
    cand_runs: Sequence[RunSample],
    *,
    base_mode: str,
    cand_mode: str,
    base_arm_spec: dict[str, Any] | None = None,
    cand_arm_spec: dict[str, Any] | None = None,
    workload_spec: dict[str, Any] | None = None,
    allow_expected_baseline_capacity_refusal: bool = False,
) -> bool:
    for r in base_runs:
        if (
            _sample_failure_reason(
                r, mode=base_mode, arm_spec=base_arm_spec, workload_spec=workload_spec
            )
            is not None
        ):
            if (
                allow_expected_baseline_capacity_refusal
                and _is_verified_memory_capacity_refusal(
                    r, arm_spec=base_arm_spec, workload_spec=workload_spec
                )
            ):
                continue
            return True
    return any(
        _sample_failure_reason(
            r, mode=cand_mode, arm_spec=cand_arm_spec, workload_spec=workload_spec
        )
        is not None
        for r in cand_runs
    )


def _slot_runs_in_order(
    order: str,
    base_runs: tuple[RunSample, RunSample],
    cand_runs: tuple[RunSample, RunSample],
) -> list[tuple[int, str, RunSample]]:
    a_idx = 0
    b_idx = 0
    ordered: list[tuple[int, str, RunSample]] = []
    for slot_idx, arm_letter in enumerate(order):
        if arm_letter == "A":
            ordered.append((slot_idx, arm_letter, base_runs[a_idx]))
            a_idx += 1
        else:
            ordered.append((slot_idx, arm_letter, cand_runs[b_idx]))
            b_idx += 1
    return ordered


def run_tetrad_with_guard(
    workload_id: str,
    order: str,
    execute_arm: Callable[..., RunSample],
    probe_env: Callable[[], EnvironmentSample],
    *,
    max_repeats: int = MAX_THERMAL_REPEATS,
    poll_interval_s: float = 0.25,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    base_mode: str = "resident",
    cand_mode: str = "spill",
    base_arm_spec: dict[str, Any] | None = None,
    cand_arm_spec: dict[str, Any] | None = None,
    workload_spec: dict[str, Any] | None = None,
    allow_expected_baseline_capacity_refusal: bool = False,
    uses_measured_window: bool = False,
    on_attempt_complete: Callable[[TetradAttempt], None] | None = None,
    on_fatal_error: Callable[[str, int], None] | None = None,
) -> TetradResult:
    """Run one symmetric ABBA/BAAB tetrad with independent per-slot + decode-window quietness."""
    if order not in ("ABBA", "BAAB"):
        raise ValueError(f"invalid tetrad order: {order!r}")
    if not _is_strict_int(max_repeats) or not (0 <= max_repeats <= MAX_THERMAL_REPEATS):
        raise ValueError(f"max_repeats must be in [0, {MAX_THERMAL_REPEATS}]")
    join_timeout_s = max(float(probe_timeout_s) + 3.0, float(poll_interval_s) * 6.0)

    attempts: list[TetradAttempt] = []
    for attempt_index in range(max_repeats + 1):
        base_samples: list[RunSample] = []
        cand_samples: list[RunSample] = []
        slot_windows: list[dict[str, Any]] = []
        all_probe_errors: list[str] = []

        for slot_idx, arm_letter in enumerate(order):
            entered_window = False
            timed_samples: list[tuple[float, EnvironmentSample]] = []
            decode_started_at: float | None = None
            decode_sample_taken = False
            stop_requested = False
            wake_requested = False
            monitor_internal_error: str | None = None
            slot_cond = threading.Condition()

            def _mark_decode_start() -> None:
                # Runs on MultiplexedRuntime's stdout reader thread: O(1) timestamp + Condition signal ONLY!
                nonlocal decode_started_at, wake_requested
                now = time.monotonic()
                with slot_cond:
                    if decode_started_at is None:
                        decode_started_at = now
                    wake_requested = True
                    slot_cond.notify_all()

            @contextlib.contextmanager
            def _measured_window():
                nonlocal entered_window, stop_requested
                entered_window = True
                start_ts = time.monotonic()
                start_env = probe_env()
                with slot_cond:
                    timed_samples.append((start_ts, start_env))

                def _poll_loop() -> None:
                    nonlocal decode_sample_taken, wake_requested, monitor_internal_error
                    try:
                        while True:
                            with slot_cond:
                                if not wake_requested and not stop_requested:
                                    slot_cond.wait(timeout=poll_interval_s)
                                need_decode = (
                                    decode_started_at is not None
                                    and not decode_sample_taken
                                )
                                if stop_requested and not need_decode:
                                    return
                                wake_requested = False
                                sampled_at = time.monotonic()
                                dec_at = decode_started_at
                            sample_env = probe_env()
                            with slot_cond:
                                timed_samples.append((sampled_at, sample_env))
                                if dec_at is not None and sampled_at >= dec_at:
                                    decode_sample_taken = True
                                slot_cond.notify_all()
                                if stop_requested and (
                                    decode_started_at is None or decode_sample_taken
                                ):
                                    return
                    except BaseException as exc:
                        with slot_cond:
                            monitor_internal_error = f"{type(exc).__name__}: {exc}"
                            slot_cond.notify_all()

                poller = threading.Thread(target=_poll_loop, daemon=True)
                poller.start()
                stopped = False

                def _stop_monitor(arm_exc: BaseException | None = None) -> None:
                    nonlocal stopped, stop_requested
                    if stopped:
                        return
                    stopped = True
                    with slot_cond:
                        stop_requested = True
                        slot_cond.notify_all()
                    poller.join(timeout=join_timeout_s)
                    drain_err: str | None = None
                    if poller.is_alive():
                        drain_err = f"environment monitor thread failed to drain within {join_timeout_s:.1f}s"
                    elif monitor_internal_error is not None:
                        drain_err = f"environment monitor thread failed: {monitor_internal_error}"
                    if drain_err is not None:
                        if on_fatal_error is not None:
                            on_fatal_error(drain_err, attempt_index)
                        raise MonitorDrainError(drain_err) from arm_exc

                arm_exc: BaseException | None = None
                try:
                    yield _mark_decode_start, _stop_monitor
                except BaseException as exc:
                    arm_exc = exc
                    raise
                finally:
                    _stop_monitor(arm_exc)

            try:
                if uses_measured_window:
                    sample = execute_arm(arm_letter, slot_idx, _measured_window)
                else:
                    with _measured_window() as (mark_decode, stop_monitor):
                        sample = execute_arm(arm_letter, slot_idx)
                        if sample.ok and decode_started_at is None:
                            mark_decode()
                        stop_monitor()
            except ConflictPreflightError:
                raise
            except MonitorDrainError:
                raise
            except Exception as error:
                sample = RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind=f"exception:{type(error).__name__}:{error}",
                )

            if not entered_window:
                # Pre-Ready startup refusal or launch error never entered the measured request window.
                post_ts = time.monotonic()
                post_env = probe_env()
                with slot_cond:
                    timed_samples.append((post_ts, post_env))

            slot_summary = summarize_environment_window(
                [s for _, s in timed_samples],
                sample_timestamps=[ts for ts, _ in timed_samples],
                decode_started_at=decode_started_at,
                require_decode_samples=bool(sample.ok),
            )
            slot_summary["slot"] = slot_idx
            slot_summary["arm_letter"] = arm_letter
            slot_windows.append(slot_summary)
            all_probe_errors.extend(slot_summary["probe_errors"])

            if arm_letter == "A":
                base_samples.append(sample)
            else:
                cand_samples.append(sample)

        quiet = all(bool(sw["quiet"]) for sw in slot_windows)
        attempt = TetradAttempt(
            attempt_index=attempt_index,
            quiet=quiet,
            probe_errors=tuple(all_probe_errors),
            base_runs=(base_samples[0], base_samples[1]),
            cand_runs=(cand_samples[0], cand_samples[1]),
            slot_windows=tuple(slot_windows),
        )
        attempts.append(attempt)
        if on_attempt_complete is not None:
            on_attempt_complete(attempt)

        if _attempt_has_stage_a_fault(
            attempt.base_runs,
            attempt.cand_runs,
            base_mode=base_mode,
            cand_mode=cand_mode,
            base_arm_spec=base_arm_spec,
            cand_arm_spec=cand_arm_spec,
            workload_spec=workload_spec,
            allow_expected_baseline_capacity_refusal=allow_expected_baseline_capacity_refusal,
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
    base_arm_spec: dict[str, Any] | None = None,
    cand_arm_spec: dict[str, Any] | None = None,
    workload_specs: dict[str, dict[str, Any]] | None = None,
    alpha: float = 0.05,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260420,
) -> dict[str, Any]:
    """Run strict two-stage Stage A (feasibility/validity) and Stage B (ratio) evaluation."""
    if base_mode not in ("resident", "spill") or cand_mode not in ("resident", "spill"):
        return {
            "cell": cell_name,
            "verdict": "HOLD_INCOMPLETE",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "reason": f"unknown arm mode(s): base={base_mode!r}, cand={cand_mode!r}"
            },
            "stage_b": None,
        }
    if not tetrads:
        return {
            "cell": cell_name,
            "verdict": "HOLD_INCOMPLETE",
            "n_attempted": 0,
            "n_complete": 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {"reason": "no tetrads recorded"},
            "stage_b": None,
        }

    seen_ids: set[str] = set()
    derived_finals: list[
        tuple[TetradResult, tuple[RunSample, RunSample], tuple[RunSample, RunSample]]
    ] = []
    has_complete_env_windows = True

    for tetrad in tetrads:
        if tetrad.workload_id in seen_ids:
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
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
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {"reason": f"invalid tetrad order {tetrad.order!r}"},
                "stage_b": None,
            }
        if not _is_strict_int(tetrad.repeats) or tetrad.repeats < 0:
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {"reason": f"invalid repeats count {tetrad.repeats!r}"},
                "stage_b": None,
            }
        if not tetrad.attempts:
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {
                    "reason": f"workload {tetrad.workload_id} missing required non-empty attempts ledger"
                },
                "stage_b": None,
            }
        expected_indices = list(range(len(tetrad.attempts)))
        actual_indices = [a.attempt_index for a in tetrad.attempts]
        if (
            actual_indices != expected_indices
            or tetrad.repeats != len(tetrad.attempts) - 1
        ):
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {
                    "reason": f"workload {tetrad.workload_id} attempts are non-contiguous or disagree with repeats"
                },
                "stage_b": None,
            }
        for att in tetrad.attempts:
            if att.quiet and att.probe_errors:
                return {
                    "cell": cell_name,
                    "verdict": "HOLD_INCOMPLETE",
                    "n_attempted": len(tetrads),
                    "n_complete": 0,
                    "actual_bootstrap_draws": bootstrap_draws,
                    "has_complete_environment_windows": False,
                    "stage_a": {
                        "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} claims quiet=True with probe_errors"
                    },
                    "stage_b": None,
                }
            if att.slot_windows is None:
                has_complete_env_windows = False
            else:
                if len(att.slot_windows) != 4:
                    return {
                        "cell": cell_name,
                        "verdict": "HOLD_INCOMPLETE",
                        "n_attempted": len(tetrads),
                        "n_complete": 0,
                        "actual_bootstrap_draws": bootstrap_draws,
                        "has_complete_environment_windows": False,
                        "stage_a": {
                            "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} slot_windows must contain 4 slots"
                        },
                        "stage_b": None,
                    }
                slot_runs = _slot_runs_in_order(
                    tetrad.order, att.base_runs, att.cand_runs
                )
                total_slot_errs = 0
                for (slot_idx, arm_letter, slot_run), sw in zip(
                    slot_runs, att.slot_windows, strict=True
                ):
                    if not isinstance(sw, dict):
                        return {
                            "cell": cell_name,
                            "verdict": "HOLD_INCOMPLETE",
                            "n_attempted": len(tetrads),
                            "n_complete": 0,
                            "actual_bootstrap_draws": bootstrap_draws,
                            "has_complete_environment_windows": False,
                            "stage_a": {
                                "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} slot {slot_idx} window is not an object"
                            },
                            "stage_b": None,
                        }
                    if sw.get("slot") != slot_idx or sw.get("arm_letter") != arm_letter:
                        return {
                            "cell": cell_name,
                            "verdict": "HOLD_INCOMPLETE",
                            "n_attempted": len(tetrads),
                            "n_complete": 0,
                            "actual_bootstrap_draws": bootstrap_draws,
                            "has_complete_environment_windows": False,
                            "stage_a": {
                                "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} slot {slot_idx} metadata mismatch"
                            },
                            "stage_b": None,
                        }
                    win_err = _validate_environment_window(
                        sw,
                        claimed_quiet=sw.get("quiet"),
                        require_decode_samples=bool(slot_run.ok),
                    )
                    if win_err is not None:
                        return {
                            "cell": cell_name,
                            "verdict": "HOLD_INCOMPLETE",
                            "n_attempted": len(tetrads),
                            "n_complete": 0,
                            "actual_bootstrap_draws": bootstrap_draws,
                            "has_complete_environment_windows": False,
                            "stage_a": {
                                "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} slot {slot_idx}: {win_err}"
                            },
                            "stage_b": None,
                        }
                    total_slot_errs += int(sw["probe_error_count"])
                expected_att_quiet = all(bool(sw["quiet"]) for sw in att.slot_windows)
                if att.quiet != expected_att_quiet:
                    return {
                        "cell": cell_name,
                        "verdict": "HOLD_INCOMPLETE",
                        "n_attempted": len(tetrads),
                        "n_complete": 0,
                        "actual_bootstrap_draws": bootstrap_draws,
                        "has_complete_environment_windows": False,
                        "stage_a": {
                            "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} attempt quiet={att.quiet} disagrees with slot_windows={expected_att_quiet}"
                        },
                        "stage_b": None,
                    }
                if len(att.probe_errors) != total_slot_errs:
                    return {
                        "cell": cell_name,
                        "verdict": "HOLD_INCOMPLETE",
                        "n_attempted": len(tetrads),
                        "n_complete": 0,
                        "actual_bootstrap_draws": bootstrap_draws,
                        "has_complete_environment_windows": False,
                        "stage_a": {
                            "reason": f"workload {tetrad.workload_id}#a{att.attempt_index} probe_errors count disagrees with slot_windows"
                        },
                        "stage_b": None,
                    }
        if any(att.quiet for att in tetrad.attempts[:-1]):
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {
                    "reason": f"workload {tetrad.workload_id} retried after an already-quiet attempt"
                },
                "stage_b": None,
            }
        last_attempt = tetrad.attempts[-1]
        if (
            tetrad.base_runs != last_attempt.base_runs
            or tetrad.cand_runs != last_attempt.cand_runs
        ):
            return {
                "cell": cell_name,
                "verdict": "HOLD_INCOMPLETE",
                "n_attempted": len(tetrads),
                "n_complete": 0,
                "actual_bootstrap_draws": bootstrap_draws,
                "stage_a": {
                    "reason": f"workload {tetrad.workload_id} final runs do not match attempt ledger"
                },
                "stage_b": None,
            }
        derived_finals.append((tetrad, last_attempt.base_runs, last_attempt.cand_runs))

    base_mem_capacity_failures = 0
    base_non_capacity_failures: list[str] = []
    cand_failures: list[str] = []
    cand_rates: list[float] = []
    cand_metal_gibs: list[float] = []
    cand_emit_gap_p99s: list[float] = []
    total_cold_reads = 0
    total_cold_read_bytes = 0
    total_disk_read_bytes = 0
    total_warm_hits = 0

    for tetrad, _, final_cand in derived_finals:
        wspec = (
            workload_specs.get(tetrad.workload_id)
            if workload_specs is not None
            else None
        )
        for attempt in tetrad.attempts:
            for run in attempt.base_runs:
                reason = _sample_failure_reason(
                    run,
                    mode=base_mode,
                    arm_spec=base_arm_spec,
                    workload_spec=wspec,
                )
                if reason is not None:
                    if _is_verified_memory_capacity_refusal(
                        run, arm_spec=base_arm_spec, workload_spec=wspec
                    ):
                        base_mem_capacity_failures += 1
                    else:
                        base_non_capacity_failures.append(
                            f"{tetrad.workload_id}#a{attempt.attempt_index}:{reason}"
                        )
            for run in attempt.cand_runs:
                reason = _sample_failure_reason(
                    run,
                    mode=cand_mode,
                    arm_spec=cand_arm_spec,
                    workload_spec=wspec,
                )
                if reason is not None:
                    cand_failures.append(
                        f"{tetrad.workload_id}#a{attempt.attempt_index}:{reason}"
                    )

        for run in final_cand:
            if (
                _sample_failure_reason(
                    run,
                    mode=cand_mode,
                    arm_spec=cand_arm_spec,
                    workload_spec=wspec,
                )
                is None
            ):
                cand_rates.append(run.tokens_per_second)
                total_cold_reads += run.spill_read_delta
                total_cold_read_bytes += run.spill_read_bytes_delta
                total_warm_hits += run.spill_hits_delta
                total_disk_read_bytes += run.disk_read_bytes_delta
                if run.metal_gib is not None and _is_finite_number(run.metal_gib):
                    cand_metal_gibs.append(run.metal_gib)
                if run.emit_gap_p99_ms is not None and _is_finite_number(
                    run.emit_gap_p99_ms
                ):
                    cand_emit_gap_p99s.append(run.emit_gap_p99_ms)

    if base_non_capacity_failures:
        return {
            "cell": cell_name,
            "verdict": "BLOCKED_BASELINE_FAULT",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "reason": "non-memory-capacity or unverified baseline failure",
                "baseline_faults": base_non_capacity_failures,
            },
            "stage_b": None,
        }

    if cand_failures:
        verdict = (
            "CAPACITY_RESCUE_FAIL"
            if base_mem_capacity_failures > 0
            else "CANDIDATE_FAILED"
        )
        return {
            "cell": cell_name,
            "verdict": verdict,
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "classification": (
                    "capacity_only_rescue"
                    if base_mem_capacity_failures > 0
                    else "baseline_feasible"
                ),
                "base_memory_capacity_failures": base_mem_capacity_failures,
                "cand_failures": cand_failures,
            },
            "stage_b": None,
        }

    thermally_inconclusive = [
        t.workload_id
        for t in tetrads
        if t.thermally_inconclusive
        or not t.attempts[-1].quiet
        or len(t.attempts) > MAX_THERMAL_REPEATS + 1
        or t.repeats > MAX_THERMAL_REPEATS
    ]
    if thermally_inconclusive:
        return {
            "cell": cell_name,
            "verdict": "THERMALLY_INCONCLUSIVE",
            "n_attempted": len(tetrads),
            "n_complete": 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "reason": "thermal or foreign-CPU repeat cap exceeded",
                "failed_workloads": thermally_inconclusive,
            },
            "stage_b": None,
        }

    if base_mem_capacity_failures > 0:
        cand_ok = len(tetrads) >= min_tetrads
        sorted_rates = sorted(cand_rates)
        iqr_tps = (
            _percentile(sorted_rates, 0.75) - _percentile(sorted_rates, 0.25)
            if sorted_rates
            else 0.0
        )
        return {
            "cell": cell_name,
            "verdict": "CAPACITY_RESCUE_PASS" if cand_ok else "HOLD_INCOMPLETE",
            "n_attempted": len(tetrads),
            "n_complete": len(tetrads) if cand_ok else 0,
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "classification": "capacity_only_rescue",
                "base_memory_capacity_failures": base_mem_capacity_failures,
                "cand_failures": [],
                "cand_completion_rate": 1.0,
                "cand_median_tps": (
                    statistics.median(sorted_rates) if sorted_rates else 0.0
                ),
                "cand_iqr_tps": iqr_tps,
                "cand_max_metal_gib": max(cand_metal_gibs) if cand_metal_gibs else None,
                "cand_emit_gap_p99_ms": (
                    max(cand_emit_gap_p99s) if cand_emit_gap_p99s else None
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
            "actual_bootstrap_draws": bootstrap_draws,
            "stage_a": {
                "reason": f"only {len(tetrads)} tetrads recorded, need at least {min_tetrads}",
            },
            "stage_b": None,
        }

    log_diffs: list[float] = []
    emit_gap_log_diffs: list[float] = []
    draft_cycle_log_diffs: list[float] = []
    for _, final_base, final_cand in derived_finals:
        b1, b2 = final_cand[0].tokens_per_second, final_cand[1].tokens_per_second
        a1, a2 = final_base[0].tokens_per_second, final_base[1].tokens_per_second
        log_diffs.append(0.5 * (math.log(b1 / a1) + math.log(b2 / a2)))
        if (
            final_base[0].emit_gap_p99_ms is not None
            and final_base[1].emit_gap_p99_ms is not None
            and final_cand[0].emit_gap_p99_ms is not None
            and final_cand[1].emit_gap_p99_ms is not None
            and final_base[0].emit_gap_p99_ms > 0
            and final_base[1].emit_gap_p99_ms > 0
            and final_cand[0].emit_gap_p99_ms > 0
            and final_cand[1].emit_gap_p99_ms > 0
        ):
            gb1, gb2 = final_cand[0].emit_gap_p99_ms, final_cand[1].emit_gap_p99_ms
            ga1, ga2 = final_base[0].emit_gap_p99_ms, final_base[1].emit_gap_p99_ms
            emit_gap_log_diffs.append(0.5 * (math.log(gb1 / ga1) + math.log(gb2 / ga2)))
        if (
            final_base[0].mean_draft_cycle_ms is not None
            and final_base[1].mean_draft_cycle_ms is not None
            and final_cand[0].mean_draft_cycle_ms is not None
            and final_cand[1].mean_draft_cycle_ms is not None
            and final_base[0].mean_draft_cycle_ms > 0
            and final_base[1].mean_draft_cycle_ms > 0
            and final_cand[0].mean_draft_cycle_ms > 0
            and final_cand[1].mean_draft_cycle_ms > 0
        ):
            db1, db2 = (
                final_cand[0].mean_draft_cycle_ms,
                final_cand[1].mean_draft_cycle_ms,
            )
            da1, da2 = (
                final_base[0].mean_draft_cycle_ms,
                final_base[1].mean_draft_cycle_ms,
            )
            draft_cycle_log_diffs.append(
                0.5 * (math.log(db1 / da1) + math.log(db2 / da2))
            )

    tps_stats = bootstrap_log_ratio_ci(
        log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed
    )
    emit_gap_stats = (
        bootstrap_log_ratio_ci(
            emit_gap_log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed + 1
        )
        if len(emit_gap_log_diffs) == len(derived_finals)
        else None
    )
    draft_cycle_stats = (
        bootstrap_log_ratio_ci(
            draft_cycle_log_diffs, draws=bootstrap_draws, alpha=alpha, seed=seed + 2
        )
        if len(draft_cycle_log_diffs) == len(derived_finals)
        else None
    )

    return {
        "cell": cell_name,
        "verdict": "COMPLETE",
        "n_attempted": len(tetrads),
        "n_complete": len(tetrads),
        "actual_bootstrap_draws": bootstrap_draws,
        "has_complete_environment_windows": has_complete_env_windows,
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
            "emit_gap_p99_ms_ratio": emit_gap_stats,
            "mean_draft_cycle_ms_ratio": draft_cycle_stats,
            "verify_p99_ms_ratio": None,
        },
    }


def validate_frozen_manifest(
    manifest: dict[str, Any] | None, *, require_exact_bootstrap_draws: bool = True
) -> list[str]:
    """Validate SHA-256 pinned Phase 0 manifest across ALL declared arms and cells."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]

    pin = manifest.get("manifest_sha256")
    if not isinstance(pin, str) or not HEX64_RE.fullmatch(pin):
        errors.append("manifest_sha256 must be a 64-char lowercase hex SHA-256")
    elif pin != canonical_manifest_sha256(manifest):
        errors.append("manifest_sha256 does not match canonical manifest contents")

    wsource = manifest.get("workload_source")
    if wsource not in WORKLOAD_SOURCES:
        errors.append(
            f"workload_source must be one of {sorted(WORKLOAD_SOURCES)}, got {wsource!r}"
        )
    if "diagnostic_mode" in manifest and not _is_strict_bool(
        manifest.get("diagnostic_mode")
    ):
        errors.append("diagnostic_mode must be a strict boolean")
    if not _is_strict_bool(manifest.get("confirmatory_eligible")):
        errors.append("confirmatory_eligible must be a strict boolean")
    elif (
        manifest.get("diagnostic_mode") is True
        and manifest.get("confirmatory_eligible") is True
    ):
        errors.append("diagnostic_mode=True conflicts with confirmatory_eligible=True")

    machines = manifest.get("machines")
    if (
        not isinstance(machines, list)
        or not machines
        or not all(isinstance(m, str) and m for m in machines)
    ):
        errors.append("machines must be a non-empty list of machine IDs")
        machine_set: set[str] = set()
    else:
        machine_set = set(machines)

    required_cells = manifest.get("required_cells")
    if (
        not isinstance(required_cells, list)
        or not required_cells
        or not all(isinstance(c, str) and c for c in required_cells)
    ):
        errors.append("required_cells must be a non-empty list of composite cell IDs")
    else:
        if len(set(required_cells)) != len(required_cells):
            errors.append("required_cells contains duplicate cell IDs")
        for cell in required_cells:
            try:
                mac, _ = parse_cell_key(cell)
                if machine_set and mac not in machine_set:
                    errors.append(
                        f"required cell {cell!r} references undeclared machine {mac!r}"
                    )
            except ValueError as err:
                errors.append(str(err))

    diag_cells = manifest.get("diagnostic_cells", [])
    if not isinstance(diag_cells, list) or not all(
        isinstance(c, str) and c for c in diag_cells
    ):
        errors.append("diagnostic_cells must be a list of composite cell IDs")
    else:
        if len(set(diag_cells)) != len(diag_cells):
            errors.append("diagnostic_cells contains duplicate cell IDs")
        req_set = set(required_cells) if isinstance(required_cells, list) else set()
        for cell in diag_cells:
            if cell in req_set:
                errors.append(
                    f"diagnostic cell {cell!r} duplicates a cell in required_cells"
                )
            try:
                mac, _ = parse_cell_key(cell)
                if machine_set and mac not in machine_set:
                    errors.append(
                        f"diagnostic cell {cell!r} references undeclared machine {mac!r}"
                    )
            except ValueError as err:
                errors.append(str(err))

    draws = manifest.get("bootstrap_draws")
    if not _is_strict_int(draws) or (
        require_exact_bootstrap_draws and draws != BOOTSTRAP_DRAWS
    ):
        errors.append(f"bootstrap_draws must equal {BOOTSTRAP_DRAWS}")

    arms = manifest.get("arms")
    if not isinstance(arms, dict) or not arms:
        errors.append("arms must be a non-empty object of arm build specs")
    else:
        for req_arm in ("stock_resident", "stock_spill"):
            if req_arm not in arms:
                errors.append(f"arms missing required stock arm {req_arm!r}")
        portable_ref: dict[str, str] | None = None
        for arm_id, spec in arms.items():
            if arm_id not in ALL_ARMS:
                errors.append(f"unknown arm_id {arm_id!r}")
                continue
            if not isinstance(spec, dict):
                errors.append(f"arm {arm_id!r} spec must be an object")
                continue
            commit = spec.get("git_commit")
            if not _is_full_commit_sha(commit):
                errors.append(
                    f"arm {arm_id!r} git_commit must be a full 40-hex SHA, got {commit!r}"
                )
            elif arm_id in STOCK_ARMS and not _commit_matches(
                commit, STOCK_BASE_COMMIT
            ):
                errors.append(
                    f"stock arm {arm_id!r} must pin exact commit {STOCK_BASE_COMMIT}, got {commit!r}"
                )
            bid = spec.get("expected_build_id")
            if not _is_valid_build_id(bid):
                errors.append(
                    f"arm {arm_id!r} expected_build_id must match src-<64hex>, got {bid!r}"
                )
            kv_fmt = spec.get("kv_format")
            if kv_fmt not in ("int8", "bf16", "nvfp4", "q4_gs32_zpf16"):
                errors.append(f"arm {arm_id!r} has invalid kv_format {kv_fmt!r}")
            policy = spec.get("disk_policy")
            if policy not in DISK_POLICIES:
                errors.append(f"arm {arm_id!r} has invalid disk_policy {policy!r}")
            elif (
                arm_id == "resident_capacity_only"
                and policy != "resident_capacity_only"
            ):
                errors.append(
                    "arm 'resident_capacity_only' must declare disk_policy='resident_capacity_only'"
                )
            elif arm_id != "resident_capacity_only" and policy != "matched_disk":
                errors.append(f"arm {arm_id!r} must declare disk_policy='matched_disk'")
            for digest_key in ARTIFACT_DIGEST_KEYS:
                val = spec.get(digest_key)
                if not isinstance(val, str) or not HEX64_RE.fullmatch(val):
                    errors.append(f"arm {arm_id!r} {digest_key} must be 64-char hex")
            if all(isinstance(spec.get(k), str) for k in PORTABLE_MODEL_DIGEST_KEYS):
                cur_portable = {k: spec[k] for k in PORTABLE_MODEL_DIGEST_KEYS}
                if portable_ref is None:
                    portable_ref = cur_portable
                elif cur_portable != portable_ref:
                    errors.append(
                        f"arm {arm_id!r} portable model/draft/tokenizer/config digests differ from other arms"
                    )
            for int_key in ("expected_slot_pitch", "expected_slot_bytes"):
                val = spec.get(int_key)
                if policy == "resident_capacity_only":
                    if val is not None:
                        errors.append(
                            f"arm {arm_id!r} (resident_capacity_only) must set {int_key}=null"
                        )
                elif not _is_strict_int(val) or val <= 0:
                    errors.append(f"arm {arm_id!r} {int_key} must be a positive int")

        if "stock_resident" in arms and "stock_spill" in arms:
            sr, ss = arms["stock_resident"], arms["stock_spill"]
            for shared_key in (
                "git_commit",
                "expected_build_id",
                "binary_sha256",
                "metallib_sha256",
            ):
                if sr.get(shared_key) != ss.get(shared_key):
                    errors.append(
                        f"stock_resident and stock_spill must share identical {shared_key}"
                    )
        if "nvfp4_padded" in arms and "nvfp4_compact" in arms:
            npad, ncmp = arms["nvfp4_padded"], arms["nvfp4_compact"]
            if npad.get("git_commit") == ncmp.get("git_commit"):
                errors.append(
                    "nvfp4_padded and nvfp4_compact must pin distinct git_commit SHAs"
                )
            if npad.get("binary_sha256") == ncmp.get("binary_sha256"):
                errors.append(
                    "nvfp4_padded and nvfp4_compact must pin distinct binary_sha256 digests"
                )
            if npad.get("expected_build_id") == ncmp.get("expected_build_id"):
                errors.append(
                    "nvfp4_padded and nvfp4_compact must pin distinct expected_build_id values"
                )

    workloads = manifest.get("workloads")
    if not isinstance(workloads, dict) or not workloads:
        errors.append("workloads must be a non-empty map of composite cell -> list")
    else:
        if isinstance(required_cells, list):
            for cell in required_cells:
                if cell not in workloads:
                    errors.append(f"required cell {cell!r} missing from workloads")
        if isinstance(diag_cells, list):
            for cell in diag_cells:
                if cell not in workloads:
                    errors.append(f"diagnostic cell {cell!r} missing from workloads")
        for cell, items in workloads.items():
            try:
                mac, _ = parse_cell_key(cell)
                if machine_set and mac not in machine_set:
                    errors.append(
                        f"workload cell {cell!r} references undeclared machine {mac!r}"
                    )
            except ValueError as err:
                errors.append(str(err))
            if not isinstance(items, list) or len(items) < DEFAULT_MIN_TETRADS:
                errors.append(
                    f"cell {cell!r} must declare at least {DEFAULT_MIN_TETRADS} distinct workloads"
                )
                continue
            seen: set[str] = set()
            seen_digests: set[str] = set()
            seen_docs: set[str] = set()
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
                item_src = item.get("workload_source")
                if item_src != wsource:
                    errors.append(
                        f"workload {wid!r} workload_source {item_src!r} != manifest {wsource!r}"
                    )
                if wsource == "real_corpus":
                    doc_id = item.get("document_id")
                    if (
                        not isinstance(doc_id, str)
                        or not doc_id.strip()
                        or doc_id in seen_docs
                    ):
                        errors.append(
                            f"workload {wid!r} missing unique non-empty real-corpus document_id"
                        )
                    else:
                        seen_docs.add(doc_id)
                tsha = item.get("tokens_sha256")
                if not isinstance(tsha, str) or not HEX64_RE.fullmatch(tsha):
                    errors.append(f"workload {wid!r} tokens_sha256 must be 64-char hex")
                elif tsha in seen_digests:
                    errors.append(
                        f"cell {cell!r} contains duplicate tokens_sha256 on {wid!r}"
                    )
                else:
                    seen_digests.add(tsha)
                try:
                    validate_workload_budget(
                        item.get("prompt_tokens"), item.get("max_output_tokens")
                    )
                except ValueError as err:
                    errors.append(f"workload {wid!r}: {err}")

    return errors


def _validate_admitted_cohort_spill_delta(cohort_spill: Any) -> str | None:
    """Full spill-counter validator for admitted 4x256K cohorts (never trusts a boolean `valid` flag!)."""
    if not isinstance(cohort_spill, dict):
        return "4x256K admitted receipt missing cohort_spill_delta object"
    required_nonneg = (
        "read_failures_delta",
        "hits_delta",
        "read_delta",
        "logical_read_bytes_delta",
        "disk_read_bytes_delta",
        "spilled_pages",
        "index_pages",
        "write_through_pages_delta",
        "spill_requests_delta",
        "converted_requests_delta",
    )
    for key in required_nonneg:
        val = cohort_spill.get(key)
        if not _is_strict_int(val) or val < 0:
            return (
                f"4x256K cohort_spill_delta.{key} must be a nonnegative strict integer"
            )
    if cohort_spill["read_failures_delta"] != 0:
        return "4x256K cohort_spill_delta recorded nonzero read_failures_delta"
    if cohort_spill["read_delta"] <= 0 or cohort_spill["logical_read_bytes_delta"] <= 0:
        return (
            "4x256K cohort_spill_delta lacks positive cold block_cache reads/read_bytes"
        )
    if cohort_spill["spilled_pages"] <= 0 and cohort_spill["index_pages"] <= 0:
        return "4x256K cohort_spill_delta lacks positive spilled_pages or index_pages"
    if (
        cohort_spill["spill_requests_delta"] + cohort_spill["converted_requests_delta"]
        <= 0
    ):
        return "4x256K cohort_spill_delta lacks positive spill_requests_delta + converted_requests_delta"
    return None


def validate_mini_4x256k_receipt(
    receipt: dict[str, Any] | None,
    *,
    manifest: dict[str, Any] | None = None,
    expected_protocol: dict[str, Any] | None = None,
    require_environment_window: bool = False,
) -> dict[str, Any]:
    """Validate a manifest-bound, mutually exclusive 64 GiB Mac17,16 4 x 256K receipt."""

    def _invalid(reason: str) -> dict[str, Any]:
        return {
            "valid": False,
            "reason": reason,
            "admitted_all_four": False,
            "verified_shortfall_bytes": None,
            "verified_shortfall_gib": None,
        }

    if not isinstance(receipt, dict):
        return _invalid("missing concurrent 4x256K Mac mini admission receipt")

    synthetic = receipt.get("synthetic")
    if not _is_strict_bool(synthetic) or synthetic:
        return _invalid(
            "synthetic or non-boolean 4x256K memory receipt rejected; real run required"
        )
    env_quiet = receipt.get("environment_quiet")
    probe_errors = receipt.get("probe_errors")
    if not _is_strict_bool(env_quiet):
        return _invalid("4x256K receipt environment_quiet must be a strict boolean")
    if not isinstance(probe_errors, list) or not all(
        isinstance(e, str) for e in probe_errors
    ):
        return _invalid("4x256K receipt probe_errors must be a list of strings")
    if env_quiet and probe_errors:
        return _invalid(
            "4x256K receipt claims environment_quiet=True with non-empty probe_errors"
        )
    env_win = receipt.get("environment_window")
    if env_win is not None:
        win_err = _validate_environment_window(
            env_win, claimed_quiet=env_quiet, require_decode_samples=False
        )
        if win_err is not None:
            return _invalid(f"4x256K receipt {win_err}")
    elif require_environment_window:
        return _invalid("4x256K receipt missing required environment_window")
    if not env_quiet:
        return _invalid("4x256K receipt environment_quiet is False")

    if receipt.get("machine_id") != MINI_MACHINE_ID:
        return _invalid(
            f"4x256K receipt machine_id must be {MINI_MACHINE_ID!r}, got {receipt.get('machine_id')!r}"
        )
    if receipt.get("hw_memsize_bytes") != MINI_MEMORY_BYTES:
        return _invalid(
            f"4x256K receipt hw_memsize_bytes must equal {MINI_MEMORY_BYTES} (64 GiB), "
            f"got {receipt.get('hw_memsize_bytes')!r}"
        )
    if not _commit_matches(receipt.get("git_commit"), STOCK_BASE_COMMIT):
        return _invalid(
            f"4x256K receipt must pin exact stock commit {STOCK_BASE_COMMIT}"
        )
    if receipt.get("kv_spill_mode") != "always" or receipt.get("verify_rows") != "all":
        return _invalid(
            "4x256K receipt must run with --kv-spill always and --verify-rows all"
        )
    if (
        receipt.get("requested_lanes") != MINI_4X256K_LANES
        or receipt.get("requested_context_tokens") != MINI_4X256K_TOKENS_PER_LANE
    ):
        return _invalid(
            "4x256K receipt must target requested_lanes=4 and requested_context_tokens=262144"
        )

    startup_refusal = receipt.get("startup_memory_refusal")
    if not _is_strict_bool(startup_refusal):
        return _invalid("4x256K startup_memory_refusal must be a strict boolean")

    if manifest is not None:
        if receipt.get("manifest_sha256") != manifest.get("manifest_sha256"):
            return _invalid("4x256K receipt manifest_sha256 does not match manifest")
        stock_spill_spec = manifest.get("arms", {}).get("stock_spill")
        if not isinstance(stock_spill_spec, dict):
            return _invalid("manifest missing stock_spill arm spec for 4x256K receipt")
        art_err = _verify_observed_artifact_record(
            receipt.get("observed_artifacts"),
            stock_spill_spec,
            expected_arm_id="stock_spill",
            expected_machine_id=MINI_MACHINE_ID,
            require_runtime_build_id=(not startup_refusal),
        )
        if art_err is not None:
            return _invalid(f"4x256K receipt {art_err}")

    ledger = receipt.get("memory_ledger")
    if not isinstance(ledger, dict):
        return _invalid("4x256K receipt missing physical memory_ledger")
    for key in REQUIRED_MINI_LEDGER_KEYS:
        val = ledger.get(key)
        if not _is_strict_int(val) or val < 0:
            return _invalid(
                f"4x256K memory_ledger.{key} must be a nonnegative strict integer"
            )
    if ledger["hard_budget_bytes"] <= 0:
        return _invalid("4x256K memory_ledger.hard_budget_bytes must be positive")
    expected_shortfall = max(0, ledger["required_bytes"] - ledger["hard_budget_bytes"])
    if ledger["shortfall_bytes"] != expected_shortfall:
        return _invalid(
            f"4x256K shortfall_bytes ({ledger['shortfall_bytes']}) does not match "
            f"max(0, required_bytes - hard_budget_bytes) ({expected_shortfall})"
        )

    lanes = receipt.get("lanes")
    active_lanes_peak = receipt.get("engine_active_lanes_peak")
    b4_batches = receipt.get("engine_b4_decode_batches")
    b4_before = receipt.get("engine_b4_decode_batches_before")
    b4_after = receipt.get("engine_b4_decode_batches_after")
    b4_delta = receipt.get("engine_b4_decode_batches_delta")
    if not _is_strict_int(active_lanes_peak) or not _is_strict_int(b4_batches):
        return _invalid(
            "4x256K receipt missing strict int engine_active_lanes_peak / engine_b4_decode_batches"
        )
    if not _is_strict_int(b4_delta) or b4_delta < 0:
        return _invalid(
            "4x256K receipt missing nonnegative strict int engine_b4_decode_batches_delta"
        )
    cohort_spill = receipt.get("cohort_spill_delta")

    # Mutually exclusive Branch A: Startup memory-budget refusal!
    if startup_refusal:
        if not isinstance(lanes, list) or len(lanes) != 0:
            return _invalid(
                "startup_memory_refusal conflicts with non-empty lane completions"
            )
        if receipt.get("admitted_lanes") != 0:
            return _invalid("startup_memory_refusal requires admitted_lanes == 0")
        if (
            active_lanes_peak != 0
            or b4_batches != 0
            or b4_delta != 0
            or (b4_before is not None and b4_before != 0)
            or (b4_after is not None and b4_after != 0)
        ):
            return _invalid(
                "startup_memory_refusal conflicts with nonzero execution concurrency counters"
            )
        if cohort_spill is not None:
            return _invalid("startup_memory_refusal requires cohort_spill_delta=null")
        obs = receipt.get("observed_artifacts")
        if isinstance(obs, dict) and obs.get("runtime_build_id_observed") is not None:
            return _invalid(
                "startup_memory_refusal before Ready must have runtime_build_id_observed=null"
            )
        if receipt.get("startup_failure_kind") != "memory_budget":
            return _invalid(
                "startup_memory_refusal requires startup_failure_kind='memory_budget'"
            )
        if receipt.get("startup_shortfall_bound") not in (
            "device_memory",
            "max_memory",
        ):
            return _invalid(
                "startup_memory_refusal requires device_memory or max_memory shortfall bound"
            )
        if ledger["shortfall_bytes"] <= 0:
            return _invalid("startup_memory_refusal requires positive shortfall_bytes")
        return {
            "valid": True,
            "reason": "",
            "admitted_all_four": False,
            "verified_shortfall_bytes": ledger["shortfall_bytes"],
            "verified_shortfall_gib": ledger["shortfall_bytes"] / float(1 << 30),
            "admitted_count": 0,
            "refused_capacity_count": MINI_4X256K_LANES,
        }

    # Mutually exclusive Branch B: Admitted 4-lane simultaneous receipt!
    if (
        not _is_strict_int(b4_before)
        or not _is_strict_int(b4_after)
        or b4_before < 0
        or b4_after < 0
    ):
        return _invalid(
            "admitted 4x256K receipt requires both engine_b4_decode_batches_before and "
            "engine_b4_decode_batches_after as nonnegative strict integers"
        )
    if b4_after < b4_before:
        return _invalid(
            f"admitted 4x256K receipt final b4 count regressed ({b4_after} < {b4_before})"
        )
    if b4_after != b4_batches:
        return _invalid(
            f"admitted 4x256K receipt engine_b4_decode_batches ({b4_batches}) "
            f"!= final engine_b4_decode_batches_after ({b4_after})"
        )
    if (b4_after - b4_before) != b4_delta:
        return _invalid(
            f"admitted 4x256K receipt engine_b4_decode_batches_delta ({b4_delta}) "
            f"!= after - before ({b4_after - b4_before})"
        )
    if receipt.get("startup_failure_kind") is not None:
        return _invalid(
            f"4x256K receipt has startup_failure_kind={receipt.get('startup_failure_kind')!r} "
            "(incomplete / non-admitted)"
        )
    if receipt.get("startup_shortfall_bound") is not None:
        return _invalid(
            "admitted 4x256K receipt conflicts with non-null startup_shortfall_bound"
        )
    if receipt.get("admitted_lanes") != MINI_4X256K_LANES:
        return _invalid(
            f"admitted 4x256K receipt requires admitted_lanes == {MINI_4X256K_LANES}"
        )
    if not isinstance(lanes, list) or len(lanes) != MINI_4X256K_LANES:
        return _invalid(
            f"4x256K receipt must contain exactly {MINI_4X256K_LANES} lanes"
        )

    proto = (
        expected_protocol
        if expected_protocol is not None
        else (
            manifest.get("mini_4x256k_protocol") if isinstance(manifest, dict) else None
        )
    )
    proto_split: tuple[int, int] | None = None
    if isinstance(proto, dict):
        p_pt = proto.get("prompt_tokens")
        p_ot = proto.get("max_output_tokens")
        if _is_strict_int(p_pt) and _is_strict_int(p_ot):
            proto_split = (p_pt, p_ot)

    salts: set[str] = set()
    engine_lanes: set[int] = set()
    engine_starts: list[int] = []
    engine_dones: list[int] = []
    expected_lane_split: tuple[int, int] | None = None

    for idx, lane in enumerate(lanes):
        if not isinstance(lane, dict):
            return _invalid(f"lane {idx} entry is not an object")
        pt = lane.get("prompt_tokens")
        ot = lane.get("max_output_tokens")
        if (
            not _is_strict_int(pt)
            or not _is_strict_int(ot)
            or pt <= 0
            or ot < MINI_4X256K_MIN_OUTPUT_TOKENS
            or pt + ot != MINI_4X256K_TOKENS_PER_LANE
        ):
            return _invalid(
                f"lane {idx} must have prompt_tokens > 0, max_output_tokens >= {MINI_4X256K_MIN_OUTPUT_TOKENS}, "
                f"and prompt_tokens + max_output_tokens == {MINI_4X256K_TOKENS_PER_LANE}"
            )
        if proto_split is not None and (pt, ot) != proto_split:
            return _invalid(
                f"lane {idx} budget ({pt}+{ot}) diverges from manifest mini_4x256k_protocol "
                f"({proto_split[0]}+{proto_split[1]})"
            )
        if expected_lane_split is None:
            expected_lane_split = (pt, ot)
        elif (pt, ot) != expected_lane_split:
            return _invalid(
                f"lane {idx} budget ({pt}+{ot}) disagrees with lane 0 ({expected_lane_split[0]}+{expected_lane_split[1]})"
            )
        salt = lane.get("cache_salt")
        if not isinstance(salt, str) or not salt or salt in salts:
            return _invalid(f"lane {idx} missing unique unshared cache_salt")
        salts.add(salt)

        outcome = lane.get("outcome")
        if outcome != "admitted":
            return _invalid(
                f"lane {idx} did not complete post-start (outcome={outcome!r}; unknown unallocated demand)"
            )
        s_ns = lane.get("engine_start_ns")
        d_ns = lane.get("engine_done_ns")
        elane = lane.get("engine_lane")
        if (
            not _is_strict_int(s_ns)
            or not _is_strict_int(d_ns)
            or s_ns <= 0
            or d_ns <= s_ns
        ):
            return _invalid(
                f"admitted lane {idx} missing valid engine StartEvent/DoneEvent timestamps"
            )
        if not _is_strict_int(elane) or elane < 0 or elane in engine_lanes:
            return _invalid(
                f"admitted lane {idx} missing distinct non-negative engine_lane"
            )
        engine_lanes.add(elane)
        engine_starts.append(s_ns)
        engine_dones.append(d_ns)

    shortfall_bytes = ledger["shortfall_bytes"]
    if shortfall_bytes != 0:
        return _invalid(
            f"contradictory 4x256K receipt: all 4 lanes admitted yet shortfall_bytes={shortfall_bytes} > 0"
        )
    if max(engine_starts) >= min(engine_dones):
        return _invalid(
            "4x256K lanes did not achieve simultaneous engine StartEvent residency before earliest DoneEvent"
        )
    if active_lanes_peak < MINI_4X256K_LANES or b4_delta <= 0:
        return _invalid(
            f"4x256K receipt requires BOTH engine_active_lanes_peak >= 4 AND "
            f"engine_b4_decode_batches_delta > 0 "
            f"(observed peak={active_lanes_peak}, b4_delta={b4_delta})"
        )

    cohort_err = _validate_admitted_cohort_spill_delta(cohort_spill)
    if cohort_err is not None:
        return _invalid(cohort_err)

    return {
        "valid": True,
        "reason": "",
        "admitted_all_four": True,
        "verified_shortfall_bytes": 0,
        "verified_shortfall_gib": 0.0,
        "admitted_count": MINI_4X256K_LANES,
        "refused_capacity_count": 0,
    }


def evaluate_materiality_gate(
    cell_reports: dict[str, dict[str, Any]],
    *,
    mini_4x256k_receipt: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    required_cells: Sequence[str] = DEFAULT_CONFIRMATORY_CELLS,
    actual_bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Decide Phase 0 Materiality Gate strictly over designated `required_cells` (ignoring extra diagnostic cells)."""
    if not required_cells:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": ["required_cells must not be empty"],
        }

    scoped_cells = tuple(required_cells)
    # 1. Cross-cell Stage A faults strictly over the designated required_cells (order-independent).
    baseline_fault_cells = sorted(
        cell
        for cell in scoped_cells
        if cell in cell_reports
        and cell_reports[cell].get("verdict") == "BLOCKED_BASELINE_FAULT"
    )
    if baseline_fault_cells:
        return {
            "verdict": "BLOCKED_BASELINE_FAULT",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [
                f"baseline non-memory fault on cell(s): {', '.join(baseline_fault_cells)}"
            ],
        }

    cand_fail_cells = sorted(
        cell
        for cell in scoped_cells
        if cell in cell_reports
        and cell_reports[cell].get("verdict")
        in ("CANDIDATE_FAILED", "STAGE_A_CANDIDATE_FAIL", "CAPACITY_RESCUE_FAIL")
    )
    if cand_fail_cells:
        verdict = (
            "CAPACITY_RESCUE_FAIL"
            if all(
                cell_reports[c]["verdict"] == "CAPACITY_RESCUE_FAIL"
                for c in cand_fail_cells
            )
            else "CANDIDATE_FAILED"
        )
        return {
            "verdict": verdict,
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [
                f"Stage A candidate failure on cell(s): {', '.join(cand_fail_cells)}"
            ],
        }

    missing = [cell for cell in scoped_cells if cell not in cell_reports]
    if missing:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [f"missing required cell(s): {', '.join(missing)}"],
        }

    hold_cells = [
        cell
        for cell in scoped_cells
        if cell_reports[cell].get("verdict") == "HOLD_INCOMPLETE"
    ]
    if hold_cells:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [f"incomplete cell(s): {', '.join(hold_cells)}"],
        }

    thermal_cells = sorted(
        cell
        for cell in scoped_cells
        if cell_reports[cell].get("verdict") == "THERMALLY_INCONCLUSIVE"
    )
    if thermal_cells:
        return {
            "verdict": "THERMALLY_INCONCLUSIVE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [
                f"thermal/foreign-CPU repeat cap exceeded on cell(s): {', '.join(thermal_cells)}"
            ],
        }

    missing_timing_cells = [
        cell for cell in scoped_cells if cell_reports[cell].get("stage_b") is None
    ]
    mini_check = validate_mini_4x256k_receipt(mini_4x256k_receipt, manifest=manifest)
    if missing_timing_cells:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [
                f"missing Stage B timing ratios on required cell(s): {', '.join(missing_timing_cells)}"
            ],
            "mini_4x256k": mini_check,
        }

    diagnostic_reasons: list[str] = []
    if actual_bootstrap_draws != BOOTSTRAP_DRAWS:
        diagnostic_reasons.append(
            f"actual_bootstrap_draws={actual_bootstrap_draws} != {BOOTSTRAP_DRAWS}"
        )
    if scoped_cells != DEFAULT_CONFIRMATORY_CELLS:
        diagnostic_reasons.append(
            f"required_cells {list(scoped_cells)!r} != designated confirmatory cells {list(DEFAULT_CONFIRMATORY_CELLS)!r}"
        )
    if manifest is None:
        diagnostic_reasons.append(
            "missing frozen manifest in materiality gate evaluation (DIAGNOSTIC_ONLY)"
        )
    else:
        if actual_bootstrap_draws != manifest.get("bootstrap_draws"):
            diagnostic_reasons.append(
                f"actual_bootstrap_draws={actual_bootstrap_draws} != "
                f"manifest bootstrap_draws={manifest.get('bootstrap_draws')}"
            )
        diagnostic_reasons.extend(check_confirmatory_manifest_requirements(manifest))

    for cell in scoped_cells:
        if cell_reports[cell].get("has_complete_environment_windows") is not True:
            diagnostic_reasons.append(
                f"cell {cell} missing complete per-slot environment_windows (DIAGNOSTIC_ONLY)"
            )
        cell_draws = cell_reports[cell].get("actual_bootstrap_draws")
        ratio_draws = cell_reports[cell]["stage_b"]["tokens_per_second_ratio"].get(
            "draws"
        )
        if cell_draws is not None and cell_draws != BOOTSTRAP_DRAWS:
            diagnostic_reasons.append(
                f"cell {cell} actual_bootstrap_draws={cell_draws} != {BOOTSTRAP_DRAWS}"
            )
        elif ratio_draws is not None and int(ratio_draws) != BOOTSTRAP_DRAWS:
            diagnostic_reasons.append(
                f"cell {cell} bootstrap draws={ratio_draws} != {BOOTSTRAP_DRAWS}"
            )
    if (
        isinstance(mini_4x256k_receipt, dict)
        and mini_4x256k_receipt.get("environment_window") is None
    ):
        diagnostic_reasons.append(
            "4x256K receipt missing cohort environment_window (DIAGNOSTIC_ONLY)"
        )

    if diagnostic_reasons:
        return {
            "verdict": "DIAGNOSTIC_ONLY",
            "confirmatory_eligible": False,
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": diagnostic_reasons,
            "mini_4x256k": mini_check,
        }

    mini_check = validate_mini_4x256k_receipt(
        mini_4x256k_receipt, manifest=manifest, require_environment_window=True
    )
    if not mini_check["valid"]:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": [mini_check["reason"]],
            "mini_4x256k": mini_check,
        }

    memory_triggered = (
        mini_check["verified_shortfall_bytes"] is not None
        and mini_check["verified_shortfall_bytes"] > MINI_SHORTFALL_BYTES_THRESHOLD
    )

    trigger_reasons: list[str] = []
    inconclusive_cells: list[str] = []

    for cell in DEFAULT_CONFIRMATORY_CELLS:
        stage_b = cell_reports[cell]["stage_b"]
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
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": trigger_reasons,
            "mini_4x256k": mini_check,
        }

    if inconclusive_cells:
        return {
            "verdict": "INCONCLUSIVE",
            "trigger_track_1b": False,
            "actual_bootstrap_draws": actual_bootstrap_draws,
            "reasons": inconclusive_cells,
            "mini_4x256k": mini_check,
        }

    return {
        "verdict": "SKIP_TRACK_1B_GO_PHASE_2",
        "trigger_track_1b": False,
        "actual_bootstrap_draws": actual_bootstrap_draws,
        "reasons": [
            "all 4 designated confirmatory real-corpus (Mac, context) cells satisfy lower_95 >= 0.95 "
            "at 10,000 bootstrap draws and verified 64 GiB 4x256K mini shortfall <= 1.0 GiB"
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
            "actual_bootstrap_draws": report.get("actual_bootstrap_draws"),
            "tokens_per_second_ratio": (
                stage_b["tokens_per_second_ratio"] if stage_b else None
            ),
            "emit_gap_p99_ms_ratio": (
                stage_b["emit_gap_p99_ms_ratio"] if stage_b else None
            ),
            "mean_draft_cycle_ms_ratio": (
                stage_b["mean_draft_cycle_ms_ratio"] if stage_b else None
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


def detect_hardware_memsize() -> int:
    """Query macOS physical RAM size in bytes (`sysctl -n hw.memsize`)."""
    res = subprocess.run(
        ["sysctl", "-n", "hw.memsize"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if res.returncode != 0:
        return 0
    try:
        return int(res.stdout.strip())
    except ValueError:
        return 0


class NativeSession:
    """Owned `splash serve-native` driver with private `HOME`/`TMPDIR`, stderr log, and pre-launch PID sink."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        owned_scratch_root: Path,
        runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
        startup_timeout_s: float = 300.0,
        skip_process_preflight: bool = False,
        owned_pids_sink: tuple[set[int], threading.Lock] | None = None,
        expected_build_id: str | None = None,
        embedded_build_id: str = "",
    ) -> None:
        self.command = tuple(command)
        self.owned_scratch_root = owned_scratch_root.resolve()
        self.child_home = self.owned_scratch_root / "home"
        self.child_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.child_home, 0o700)
        self.child_tmpdir = self.owned_scratch_root / "tmp"
        self.child_tmpdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.stderr_log_path = self.owned_scratch_root / "engine_stderr.log"
        self._runtime_factory = runtime_factory
        self._startup_timeout_s = startup_timeout_s
        self._skip_process_preflight = skip_process_preflight
        self._owned_pids_sink = owned_pids_sink
        self._expected_build_id = expected_build_id
        self.embedded_build_id = embedded_build_id or (expected_build_id or "")
        self._registered_pids: set[int] = set()
        self._runtime: Any = None
        self._proc: Any = None
        self._proc_lock = threading.Lock()
        self.runtime_build_id: str | None = None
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

    def _register_pid(self, pid: int | None) -> None:
        if pid is None:
            return
        self._registered_pids.add(int(pid))
        if self._owned_pids_sink is not None:
            sink, lock = self._owned_pids_sink
            with lock:
                sink.add(int(pid))

    def _unregister_pids(self) -> None:
        if self._owned_pids_sink is not None and self._registered_pids:
            sink, lock = self._owned_pids_sink
            with lock:
                sink.difference_update(self._registered_pids)
        self._registered_pids.clear()

    def _child_env(self) -> dict[str, str]:
        """Isolate BOTH `HOME` and `TMPDIR` so `CacheDirectory::removeStale` never touches user caches."""
        env = dict(os.environ)
        env["HOME"] = str(self.child_home)
        env["TMPDIR"] = str(self.child_tmpdir)
        env["SPLASH_ENGINE_STOPPED_BY_PARENT"] = "1"
        return env

    def _spawn_process(self, env: dict[str, str]) -> subprocess.Popen[bytes]:
        """Spawn child with stderr log file and register PID in monitor sink immediately."""
        stderr_file = self.stderr_log_path.open("ab")
        try:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                bufsize=0,
                env=env,
            )
        finally:
            stderr_file.close()
        with self._proc_lock:
            self._proc = proc
        self._register_pid(proc.pid)
        return proc

    def start(self) -> None:
        env = self._child_env()
        if self._runtime_factory is not None:
            self._runtime = self._runtime_factory(self.command, env)
            rt_proc = getattr(self._runtime, "_process", None)
            if rt_proc is not None:
                self._register_pid(getattr(rt_proc, "pid", None))
        else:
            if not self._skip_process_preflight:
                proc_table = collect_macos_process_table(timeout_s=5.0)
                conflicts = check_no_conflicting_splash_process_table(
                    proc_table, self.own_pids()
                )
                if conflicts:
                    raise ConflictPreflightError(
                        "refusing to launch benchmark engine while another Splash process runs: "
                        + "; ".join(conflicts)
                    )
            from server import runtime as native_runtime

            self._runtime = native_runtime.MultiplexedRuntime(
                process_factory=lambda: self._spawn_process(env),
                startup_timeout=self._startup_timeout_s,
            )

        self._runtime.start()
        rt_proc = getattr(self._runtime, "_process", None)
        if rt_proc is not None:
            self._register_pid(getattr(rt_proc, "pid", None))
        if not self._runtime.wait_ready(timeout=self._startup_timeout_s):
            raise RuntimeError(
                f"serve-native failed to reach ready state: {redact_command(self.command)}"
            )
        st = self.status(timeout_s=10.0, fail_unanswered=True)
        build_id = dig(st, "identity.cache.build_id")
        if not isinstance(build_id, str) or not build_id:
            raise RuntimeError("serve-native status missing identity.cache.build_id")
        if self._expected_build_id is not None and build_id != self._expected_build_id:
            raise RuntimeError(
                f"serve-native reported identity.cache.build_id={build_id!r} != "
                f"pinned expected_build_id={self._expected_build_id!r}"
            )
        self.runtime_build_id = build_id
        self.instance_id = f"{build_id}:gen{getattr(self._runtime, 'restart_count', 0)}"

    def own_pids(self) -> set[int]:
        pids = {os.getpid()} | set(self._registered_pids)
        with self._proc_lock:
            if self._proc is not None and getattr(self._proc, "pid", None):
                pids.add(int(self._proc.pid))
        proc = getattr(self._runtime, "_process", None)
        if proc is not None and getattr(proc, "pid", None):
            pids.add(int(proc.pid))
        return pids

    def status(
        self, timeout_s: float = 10.0, *, fail_unanswered: bool = False
    ) -> dict[str, Any]:
        if self._runtime is None:
            raise RuntimeError("NativeSession is not started")
        event = self._runtime.status(timeout=timeout_s, fail_unanswered=fail_unanswered)
        return decode_status_event(event)

    def run_generation(
        self,
        prompt_token_ids: Sequence[int],
        max_output_tokens: int,
        *,
        mode: str,
        disk_policy: str = "matched_disk",
        cache_salt: str,
        expected_kv_format: str,
        expected_build_id: str | None = None,
        expected_model_sha256: str | None = None,
        expected_layout_sha256: str | None = None,
        expected_slot_bytes: int | None = None,
        require_spill_activity: bool = True,
        request_timeout_s: float = 1800.0,
        on_first_emit: Callable[[], None] | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> RunSample:
        validate_workload_budget(len(prompt_token_ids), max_output_tokens)
        prompt_sha = tokens_sha256(prompt_token_ids)
        try:
            before = self.status(timeout_s=10.0, fail_unanswered=False)
        except TimeoutError:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="status_timeout_before",
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
                cache_salt=cache_salt,
            )
        before_id = f"{dig(before, 'identity.cache.build_id') or 'unknown'}:gen{getattr(self._runtime, 'restart_count', 0)}"
        if before_id != self.instance_id:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="engine_restarted_before_request",
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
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
            flags=wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
            cache_salt=salt_128,
        )
        req = native_runtime.GenerationRequest(
            frame=frame,
            deadline=time.monotonic() + request_timeout_s,
            mask_provider=None,
            fingerprint=wire.request_fingerprint(frame),
        )

        event_state: dict[str, int] = {
            "engine_start_ns": 0,
            "engine_lane": -1,
            "first_emit_tokens": 0,
        }

        def _on_event(_call: Any, event: Any) -> None:
            if (
                isinstance(event, wire.StartEvent)
                and event_state["engine_start_ns"] == 0
            ):
                event_state["engine_start_ns"] = time.monotonic_ns()
                event_state["engine_lane"] = int(event.lane)
            elif (
                isinstance(event, wire.TokensEvent)
                and event_state["first_emit_tokens"] == 0
            ):
                event_state["first_emit_tokens"] = len(event.tokens)
                if on_first_emit is not None:
                    on_first_emit()

        call: Any = None
        try:
            call = self._runtime.submit(req, on_event=_on_event)
            done = call.result(timeout=request_timeout_s)
            engine_done_ns = time.monotonic_ns()
        except TimeoutError:
            if call is not None:
                try:
                    call.cancel()
                except Exception:
                    pass
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="timeout",
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
                cache_salt=cache_salt,
            )
        except native_runtime.RequestFailed as error:
            code = error.code.decode("ascii", errors="replace")
            is_mem_cap = (
                code == "capacity_exhausted"
                and error.capacity_limit == wire.CapacityLimit.MEMORY
            )
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="memory_capacity_admission" if is_mem_cap else code,
                memory_capacity_receipt_verified=is_mem_cap,
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
                cache_salt=cache_salt,
            )
        except Exception as error:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind=type(error).__name__,
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
                cache_salt=cache_salt,
            )

        if on_done is not None:
            on_done()

        try:
            after = self.status(timeout_s=10.0, fail_unanswered=False)
        except TimeoutError:
            return RunSample(
                ok=False,
                tokens_per_second=0.0,
                failure_kind="status_timeout_after",
                workload_tokens_sha256=prompt_sha,
                embedded_build_id_observed=self.embedded_build_id,
                runtime_build_id_observed=self.runtime_build_id,
                cache_salt=cache_salt,
            )
        after_id = f"{dig(after, 'identity.cache.build_id') or 'unknown'}:gen{getattr(self._runtime, 'restart_count', 0)}"
        delta = verify_status_delta(
            before,
            after,
            mode=mode,
            disk_policy=disk_policy,
            before_instance_id=before_id,
            after_instance_id=after_id,
            expected_build_id=expected_build_id or self._expected_build_id,
            expected_kv_format=expected_kv_format,
            expected_model_sha256=expected_model_sha256,
            expected_layout_sha256=expected_layout_sha256,
            expected_slot_bytes=expected_slot_bytes,
            require_spill_activity=require_spill_activity,
        )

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
        first_emit = event_state["first_emit_tokens"]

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
        elif first_emit <= 0 or first_emit >= completion_actual:
            failure_kind = (
                f"invalid_first_emit_tokens({first_emit}/{completion_actual})"
            )
        elif decode_micros <= 0:
            failure_kind = "nonpositive_decode_micros"

        tps = (
            compute_pure_decode_tps(completion_actual, first_emit, decode_micros)
            if failure_kind is None
            else 0.0
        )

        emit_gap_p99_ms: float | None = None
        raw_gap_p99 = dig(after, "metrics.decode_gap_ms.p99")
        if _is_finite_number(raw_gap_p99) and float(raw_gap_p99) > 0.0:
            emit_gap_p99_ms = float(raw_gap_p99)

        mean_draft_cycle_ms: float | None = None
        if getattr(done, "draft_cycles", 0) > 0 and decode_micros > 0:
            mean_draft_cycle_ms = (
                float(decode_micros) / float(done.draft_cycles)
            ) / 1000.0

        metal_bytes = dig(after, "memory_actual.peak_bytes")
        return RunSample(
            ok=failure_kind is None,
            tokens_per_second=tps,
            emit_gap_p99_ms=emit_gap_p99_ms,
            mean_draft_cycle_ms=mean_draft_cycle_ms,
            verify_p99_ms=None,
            failure_kind=failure_kind,
            prefill_micros=prefill_micros,
            decode_micros=decode_micros,
            wall_micros=wall_micros,
            prompt_tokens_actual=prompt_actual,
            completion_tokens_actual=completion_actual,
            first_emit_tokens=first_emit,
            workload_tokens_sha256=prompt_sha,
            engine_start_ns=event_state["engine_start_ns"],
            engine_done_ns=engine_done_ns,
            engine_lane=event_state["engine_lane"],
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
            embedded_build_id_observed=self.embedded_build_id,
            runtime_build_id_observed=delta["build_id"],
            verify_rows_observed=str(after.get("verify_rows", "")),
            kv_format_observed=str(delta["kv_format"] or ""),
            slot_bytes_observed=delta["slot_bytes_observed"],
            cache_salt=cache_salt,
        )

    def close(self) -> None:
        runtime = self._runtime
        self._runtime = None
        procs: list[Any] = []
        with self._proc_lock:
            if self._proc is not None:
                procs.append(self._proc)
                self._proc = None
        if runtime is not None:
            rt_proc = getattr(runtime, "_process", None)
            if rt_proc is not None and rt_proc not in procs:
                procs.append(rt_proc)
            try:
                runtime.close()
            finally:
                for proc in procs:
                    self._reap_proc(proc)
                self._unregister_pids()
        else:
            for proc in procs:
                self._reap_proc(proc)
            self._unregister_pids()

    @staticmethod
    def _reap_proc(proc: Any) -> None:
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def _extract_mini_memory_ledger(status: dict[str, Any]) -> dict[str, int]:
    """Extract physical memory ledger strictly from real golden /status keys."""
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


def _status_execution_concurrency(
    status: dict[str, Any],
) -> tuple[int | None, int | None]:
    """Return `(state.active_lanes, scheduler.decode_batches_by_width.b4)` without silently defaulting missing fields."""
    active_lanes = _strict_int_field(status, "state.active_lanes")
    b4_batches = _strict_int_field(status, "scheduler.decode_batches_by_width.b4")
    return active_lanes, b4_batches


def _require_status_execution_concurrency(status: dict[str, Any]) -> tuple[int, int]:
    """Return strict `(state.active_lanes, scheduler.decode_batches_by_width.b4)`, failing if absent."""
    active_lanes, b4_batches = _status_execution_concurrency(status)
    if active_lanes is None or b4_batches is None:
        raise RuntimeError(
            "4x256K /status missing required state.active_lanes or scheduler.decode_batches_by_width.b4"
        )
    return active_lanes, b4_batches


def run_mini_4x256k_live(
    binary: Path,
    model_root: Path,
    git_commit: str,
    *,
    manifest: dict[str, Any],
    prompt_tokens: int = MINI_4X256K_DEFAULT_PROMPT_TOKENS,
    max_output_tokens: int = MINI_4X256K_DEFAULT_OUTPUT_TOKENS,
    allow_protocol_override: bool = False,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int = 64 * (1 << 30),
    request_timeout_s: float = 1800.0,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    hardware_memsize_provider: Callable[[], int] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    poll_interval_s: float = 0.25,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Execute 4 simultaneous unshared 256K lanes on 64 GiB Mac17,16 under stock spill."""
    errors = validate_frozen_manifest(manifest, require_exact_bootstrap_draws=False)
    if errors:
        raise ValueError("invalid frozen manifest: " + "; ".join(errors))
    if (
        not _is_strict_int(prompt_tokens)
        or not _is_strict_int(max_output_tokens)
        or prompt_tokens <= 0
        or max_output_tokens < MINI_4X256K_MIN_OUTPUT_TOKENS
        or prompt_tokens + max_output_tokens != MINI_4X256K_TOKENS_PER_LANE
    ):
        raise ValueError(
            f"run-mini-4x256k requires prompt_tokens > 0, max_output_tokens >= {MINI_4X256K_MIN_OUTPUT_TOKENS}, "
            f"and prompt_tokens + max_output_tokens == {MINI_4X256K_TOKENS_PER_LANE}"
        )
    manifest_proto = manifest.get("mini_4x256k_protocol")
    if isinstance(manifest_proto, dict) and not allow_protocol_override:
        exp_pt = manifest_proto.get("prompt_tokens")
        exp_ot = manifest_proto.get("max_output_tokens")
        if prompt_tokens != exp_pt or max_output_tokens != exp_ot:
            raise ValueError(
                f"run-mini-4x256k budget ({prompt_tokens}+{max_output_tokens}) diverges from "
                f"manifest mini_4x256k_protocol ({exp_pt}+{exp_ot}); pass --diagnostic to override"
            )
    if not _commit_matches(git_commit, STOCK_BASE_COMMIT):
        raise ValueError(
            f"run-mini-4x256k must pin exact stock commit {STOCK_BASE_COMMIT}"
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
    hw_memsize_bytes = (
        hardware_memsize_provider()
        if hardware_memsize_provider is not None
        else detect_hardware_memsize()
    )
    if hw_memsize_bytes != MINI_MEMORY_BYTES:
        raise RuntimeError(
            f"run-mini-4x256k requires 64 GiB ({MINI_MEMORY_BYTES} bytes), "
            f"detected hw.memsize={hw_memsize_bytes}"
        )

    observed_artifacts = verify_on_disk_artifacts(
        manifest,
        "stock_spill",
        binary,
        model_root,
        hardware_model_provider=lambda: machine_id,
        expected_machine_id=MINI_MACHINE_ID,
    )
    stock_spec = manifest["arms"]["stock_spill"]
    stock_slot_bytes = stock_spec["expected_slot_bytes"]
    stock_build_id = stock_spec["expected_build_id"]

    owned_pids: set[int] = {os.getpid()}
    owned_pids_lock = threading.Lock()

    def _get_owned_pids() -> set[int]:
        with owned_pids_lock:
            return set(owned_pids)

    post_refusal_env_fn = probe_env or (
        lambda: probe_macos_environment(
            _get_owned_pids, None, timeout_s=probe_timeout_s
        )
    )

    scratch = create_owned_scratch_root()
    join_timeout_s = max(float(probe_timeout_s) + 3.0, float(poll_interval_s) * 6.0)
    ledger_state: dict[str, Any] = {
        "manifest_sha256": manifest["manifest_sha256"],
        "machine_id": machine_id,
        "hw_memsize_bytes": hw_memsize_bytes,
        "phase": "starting",
        "observed_artifacts": observed_artifacts,
        "environment_quiet": None,
        "probe_errors": [],
        "fatal_error": None,
    }
    if ledger_path is not None:
        atomic_write_json(ledger_path, ledger_state)

    try:
        cmd = build_native_command(
            binary,
            model_root,
            "stock_spill",
            max_context=MINI_4X256K_TOKENS_PER_LANE,
            max_memory_bytes=max_memory_bytes,
            max_cache_disk_bytes=max_cache_disk_bytes,
            max_concurrent_requests=MINI_4X256K_LANES,
            kv_format="int8",
        )
        from server import protocol as wire
        from server import runtime as native_runtime

        try:
            with NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=runtime_factory,
                owned_pids_sink=(owned_pids, owned_pids_lock),
                expected_build_id=stock_build_id,
                embedded_build_id=observed_artifacts["embedded_build_id_observed"],
            ) as session:
                observed_artifacts["runtime_build_id_observed"] = (
                    session.runtime_build_id
                )
                env_fn = probe_env or (
                    lambda: probe_macos_environment(
                        _get_owned_pids,
                        lambda: session.status(
                            timeout_s=probe_timeout_s, fail_unanswered=False
                        ),
                        timeout_s=probe_timeout_s,
                    )
                )
                cohort_before = session.status(timeout_s=10.0, fail_unanswered=False)
                cohort_before_id = session.instance_id
                _, b4_before = _require_status_execution_concurrency(cohort_before)
                active_lanes_peak = 0
                mon_lock = threading.Lock()
                # Start foreign-CPU sampling strictly during the measured cohort window after server readiness.
                env_samples: list[EnvironmentSample] = [env_fn()]

                stop_mon = threading.Event()
                monitor_internal_error: str | None = None

                def _monitor_loop() -> None:
                    nonlocal active_lanes_peak, monitor_internal_error
                    try:
                        while not stop_mon.wait(poll_interval_s):
                            env_sample = env_fn()
                            with mon_lock:
                                env_samples.append(env_sample)
                            try:
                                mid_st = session.status(
                                    timeout_s=probe_timeout_s, fail_unanswered=False
                                )
                                act, _ = _status_execution_concurrency(mid_st)
                                if act is not None:
                                    with mon_lock:
                                        if act > active_lanes_peak:
                                            active_lanes_peak = act
                            except Exception:
                                pass
                    except BaseException as exc:
                        with mon_lock:
                            monitor_internal_error = f"{type(exc).__name__}: {exc}"

                monitor = threading.Thread(target=_monitor_loop, daemon=True)
                monitor.start()
                cohort_exc: BaseException | None = None
                try:
                    barrier = threading.Barrier(MINI_4X256K_LANES)

                    def _run_lane(lane_idx: int) -> dict[str, Any]:
                        salt = f"mini-4x256k-lane{lane_idx}-{manifest['manifest_sha256'][:12]}"
                        tokens = frozen_prompt_tokens(
                            prompt_tokens, prompt_seed=9000 + lane_idx
                        )
                        barrier.wait()
                        sample = session.run_generation(
                            tokens,
                            max_output_tokens,
                            mode="spill",
                            cache_salt=salt,
                            expected_kv_format="int8",
                            expected_build_id=stock_build_id,
                            expected_slot_bytes=stock_slot_bytes,
                            require_spill_activity=False,
                            request_timeout_s=request_timeout_s,
                        )
                        return {
                            "lane": lane_idx,
                            "prompt_tokens": prompt_tokens,
                            "max_output_tokens": max_output_tokens,
                            "cache_salt": salt,
                            "engine_start_ns": sample.engine_start_ns,
                            "engine_done_ns": sample.engine_done_ns,
                            "engine_lane": sample.engine_lane,
                            "outcome": (
                                "admitted"
                                if sample.ok
                                else (sample.failure_kind or "run_failed")
                            ),
                        }

                    with ThreadPoolExecutor(max_workers=MINI_4X256K_LANES) as pool:
                        lanes = list(pool.map(_run_lane, range(MINI_4X256K_LANES)))
                except BaseException as exc:
                    cohort_exc = exc
                    raise
                finally:
                    stop_mon.set()
                    monitor.join(timeout=join_timeout_s)
                    drain_err: str | None = None
                    if monitor.is_alive():
                        drain_err = f"4x256K monitor thread failed to drain within {join_timeout_s:.1f}s"
                    elif monitor_internal_error is not None:
                        drain_err = (
                            f"4x256K monitor thread failed: {monitor_internal_error}"
                        )
                    if drain_err is not None:
                        ledger_state["fatal_error"] = drain_err
                        ledger_state["phase"] = "monitor_drain_failed"
                        if ledger_path is not None:
                            atomic_write_json(ledger_path, ledger_state)
                        raise MonitorDrainError(drain_err) from cohort_exc

                env_samples.append(env_fn())
                env_summary = summarize_environment_window(
                    env_samples, require_decode_samples=False
                )

                cohort_after = session.status(timeout_s=10.0, fail_unanswered=False)
                cohort_after_id = f"{dig(cohort_after, 'identity.cache.build_id') or 'unknown'}:gen{getattr(session._runtime, 'restart_count', 0)}"
                act_end, b4_after = _require_status_execution_concurrency(cohort_after)
                active_lanes_peak = max(active_lanes_peak, act_end)
                b4_delta = b4_after - b4_before
                cohort_spill = verify_status_delta(
                    cohort_before,
                    cohort_after,
                    mode="spill",
                    disk_policy="matched_disk",
                    before_instance_id=cohort_before_id,
                    after_instance_id=cohort_after_id,
                    expected_build_id=stock_build_id,
                    expected_kv_format="int8",
                    expected_slot_bytes=stock_slot_bytes,
                    require_spill_activity=True,
                )
                ledger = _extract_mini_memory_ledger(cohort_after)
                admitted_count = sum(
                    1 for item in lanes if item["outcome"] == "admitted"
                )
                receipt = {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "synthetic": False,
                    "startup_memory_refusal": False,
                    "startup_failure_kind": None,
                    "startup_shortfall_bound": None,
                    "environment_quiet": bool(env_summary["quiet"]),
                    "probe_errors": list(env_summary["probe_errors"]),
                    "environment_window": env_summary,
                    "machine_id": machine_id,
                    "hw_memsize_bytes": hw_memsize_bytes,
                    "git_commit": git_commit,
                    "kv_spill_mode": "always",
                    "verify_rows": str(cohort_after.get("verify_rows", "")),
                    "requested_lanes": MINI_4X256K_LANES,
                    "requested_context_tokens": MINI_4X256K_TOKENS_PER_LANE,
                    "admitted_lanes": admitted_count,
                    "engine_active_lanes_peak": active_lanes_peak,
                    "engine_b4_decode_batches": b4_after,
                    "engine_b4_decode_batches_before": b4_before,
                    "engine_b4_decode_batches_after": b4_after,
                    "engine_b4_decode_batches_delta": b4_delta,
                    "cohort_spill_delta": cohort_spill,
                    "observed_artifacts": observed_artifacts,
                    "lanes": lanes,
                    "memory_ledger": ledger,
                }
                if ledger_path is not None:
                    ledger_state.update(phase="completed", receipt=receipt)
                    atomic_write_json(ledger_path, ledger_state)
                return receipt
        except native_runtime.EngineStartFailed as start_err:
            event = start_err.event
            # Engine failed before Ready: runtime_build_id_observed stays None!
            observed_artifacts["runtime_build_id_observed"] = None
            ref_env_summary = summarize_environment_window(
                [post_refusal_env_fn()], require_decode_samples=False
            )
            is_mem_bound = event.bound in (
                wire.ShortfallBound.DEVICE_MEMORY,
                wire.ShortfallBound.MAX_MEMORY,
            )
            if event.kind == wire.StartFailureKind.MEMORY_BUDGET and is_mem_bound:
                required_b = int(event.required_bytes)
                budget_b = int(event.budget_bytes)
                receipt = {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "synthetic": False,
                    "startup_memory_refusal": True,
                    "startup_failure_kind": event.kind.name.lower(),
                    "startup_shortfall_bound": event.bound.name.lower(),
                    "environment_quiet": bool(ref_env_summary["quiet"]),
                    "probe_errors": list(ref_env_summary["probe_errors"]),
                    "environment_window": ref_env_summary,
                    "machine_id": machine_id,
                    "hw_memsize_bytes": hw_memsize_bytes,
                    "git_commit": git_commit,
                    "kv_spill_mode": "always",
                    "verify_rows": "all",
                    "requested_lanes": MINI_4X256K_LANES,
                    "requested_context_tokens": MINI_4X256K_TOKENS_PER_LANE,
                    "admitted_lanes": 0,
                    "engine_active_lanes_peak": 0,
                    "engine_b4_decode_batches": 0,
                    "engine_b4_decode_batches_before": 0,
                    "engine_b4_decode_batches_after": 0,
                    "engine_b4_decode_batches_delta": 0,
                    "cohort_spill_delta": None,
                    "observed_artifacts": observed_artifacts,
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
                if ledger_path is not None:
                    ledger_state.update(phase="startup_memory_refusal", receipt=receipt)
                    atomic_write_json(ledger_path, ledger_state)
                return receipt
            if event.kind == wire.StartFailureKind.CONTEXT_BUDGET and is_mem_bound:
                receipt = {
                    "manifest_sha256": manifest["manifest_sha256"],
                    "synthetic": False,
                    "startup_memory_refusal": False,
                    "startup_failure_kind": "context_budget",
                    "startup_shortfall_bound": event.bound.name.lower(),
                    "plan_context_tokens": int(event.plan_context_tokens),
                    "environment_quiet": bool(ref_env_summary["quiet"]),
                    "probe_errors": list(ref_env_summary["probe_errors"]),
                    "environment_window": ref_env_summary,
                    "machine_id": machine_id,
                    "hw_memsize_bytes": hw_memsize_bytes,
                    "git_commit": git_commit,
                    "kv_spill_mode": "always",
                    "verify_rows": "all",
                    "requested_lanes": MINI_4X256K_LANES,
                    "requested_context_tokens": MINI_4X256K_TOKENS_PER_LANE,
                    "admitted_lanes": 0,
                    "engine_active_lanes_peak": 0,
                    "engine_b4_decode_batches": 0,
                    "engine_b4_decode_batches_before": 0,
                    "engine_b4_decode_batches_after": 0,
                    "engine_b4_decode_batches_delta": 0,
                    "cohort_spill_delta": None,
                    "observed_artifacts": observed_artifacts,
                    "lanes": [],
                    "memory_ledger": {
                        "kv_base_bytes": 0,
                        "kv_index_bytes": 0,
                        "block_cache_bytes": 0,
                        "history_stream_bytes": 0,
                        "runway_bytes": 0,
                        "speculative_scratch_bytes": 0,
                        "hard_budget_bytes": 1,
                        "required_bytes": 0,
                        "shortfall_bytes": 0,
                    },
                }
                if ledger_path is not None:
                    ledger_state.update(phase="startup_context_budget", receipt=receipt)
                    atomic_write_json(ledger_path, ledger_state)
                return receipt
            ledger_state["fatal_error"] = str(start_err)
            ledger_state["phase"] = "startup_failed"
            if ledger_path is not None:
                atomic_write_json(ledger_path, ledger_state)
            raise
        except BaseException as exc:
            ledger_state["fatal_error"] = f"{type(exc).__name__}: {exc}"
            ledger_state["phase"] = "aborted"
            if ledger_path is not None:
                atomic_write_json(ledger_path, ledger_state)
            raise
    finally:
        safe_cleanup_owned_path(scratch, scratch)


def run_cell_live(
    *,
    cell_name: str,
    workloads: Sequence[dict[str, Any]],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    manifest: dict[str, Any] | None = None,
    manifest_sha256: str = "",
    base_arm: str = "stock_resident",
    cand_arm: str = "stock_spill",
    base_expected_slot_bytes: int | None = None,
    cand_expected_slot_bytes: int | None = None,
    expected_model_sha256: str | None = None,
    real_corpus_index: RealCorpusIndex | None = None,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int = 32 * (1 << 30),
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    poll_interval_s: float = 0.25,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ledger_path: Path | None = None,
    verify_artifacts: bool = False,
) -> tuple[list[TetradResult], dict[str, Any]]:
    """Execute randomized ABBA/BAAB tetrads with private HOME/TMPDIR and composite corpus lookup."""
    if base_arm not in ALL_ARMS or cand_arm not in ALL_ARMS:
        raise ValueError(f"invalid arms: base={base_arm!r}, cand={cand_arm!r}")
    base_binary = stock_binary if base_arm in STOCK_ARMS else candidate_binary
    cand_binary = stock_binary if cand_arm in STOCK_ARMS else candidate_binary
    base_mode = "spill" if base_arm in SPILL_ARMS else "resident"
    cand_mode = "spill" if cand_arm in SPILL_ARMS else "resident"
    base_policy = (
        "resident_capacity_only"
        if base_arm == "resident_capacity_only"
        else "matched_disk"
    )
    cand_policy = (
        "resident_capacity_only"
        if cand_arm == "resident_capacity_only"
        else "matched_disk"
    )
    base_fmt = "nvfp4" if base_arm in ("nvfp4_padded", "nvfp4_compact") else "int8"
    cand_fmt = "nvfp4" if cand_arm in ("nvfp4_padded", "nvfp4_compact") else "int8"

    base_arm_spec = (
        manifest["arms"].get(base_arm) if isinstance(manifest, dict) else None
    )
    cand_arm_spec = (
        manifest["arms"].get(cand_arm) if isinstance(manifest, dict) else None
    )
    base_build_id = (
        base_arm_spec.get("expected_build_id")
        if isinstance(base_arm_spec, dict)
        else None
    )
    cand_build_id = (
        cand_arm_spec.get("expected_build_id")
        if isinstance(cand_arm_spec, dict)
        else None
    )

    observed_artifacts: dict[str, Any] = {}
    machine_id = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    expected_mac: str | None = None
    if ":" in cell_name:
        expected_mac, _ = parse_cell_key(cell_name)
    if verify_artifacts:
        if manifest is None:
            raise ValueError("verify_artifacts=True requires a frozen manifest")
        observed_artifacts[base_arm] = verify_on_disk_artifacts(
            manifest,
            base_arm,
            base_binary,
            model_root,
            hardware_model_provider=lambda: machine_id,
            expected_machine_id=expected_mac,
        )
        observed_artifacts[cand_arm] = verify_on_disk_artifacts(
            manifest,
            cand_arm,
            cand_binary,
            model_root,
            hardware_model_provider=lambda: machine_id,
            expected_machine_id=expected_mac,
        )

    results: list[TetradResult] = []
    persisted_attempts: dict[str, list[dict[str, Any]]] = {}
    fatal_errors: list[dict[str, Any]] = []

    def _flush_ledger() -> None:
        if ledger_path is not None:
            atomic_write_json(
                ledger_path,
                {
                    "manifest_sha256": manifest_sha256,
                    "machine_id": machine_id,
                    "cell": cell_name,
                    "base_arm": base_arm,
                    "cand_arm": cand_arm,
                    "base_mode": base_mode,
                    "cand_mode": cand_mode,
                    "observed_artifacts": observed_artifacts,
                    "attempts_by_workload": persisted_attempts,
                    "fatal_errors": fatal_errors,
                },
            )

    for idx, item in enumerate(workloads):
        wid = str(item["workload_id"])
        order = str(item["order"])
        pt = int(item["prompt_tokens"])
        ot = int(item["max_output_tokens"])
        validate_workload_budget(pt, ot)
        if item.get("workload_source") == "real_corpus":
            doc_id = item.get("document_id")
            explicit_toks = item.get("prompt_token_ids")
            if explicit_toks is None:
                if real_corpus_index is None or not isinstance(doc_id, str):
                    raise ValueError(
                        f"real-corpus workload {wid!r} requires real_corpus_index & document_id"
                    )
                ctx_id = str(item.get("context_id") or parse_cell_key(cell_name)[1])
                explicit_toks = real_corpus_index.resolve(
                    ctx_id, doc_id, str(item["tokens_sha256"]), pt
                )
            frozen_tokens = frozen_prompt_tokens(
                pt, prompt_seed=0, token_ids=explicit_toks
            )
        else:
            seed_val = int(item.get("prompt_seed", 10_000 + idx))
            frozen_tokens = frozen_prompt_tokens(
                pt, prompt_seed=seed_val, token_ids=item.get("prompt_token_ids")
            )
        prompt_sha = tokens_sha256(frozen_tokens)
        if item.get("tokens_sha256") and prompt_sha != item["tokens_sha256"]:
            raise ValueError(
                f"workload {wid!r} prompt_token_ids digest does not match manifest tokens_sha256"
            )
        persisted_attempts[wid] = []

        owned_pids: set[int] = {os.getpid()}
        owned_pids_lock = threading.Lock()
        active_session_lock = threading.Lock()
        active_session: list[NativeSession] = []

        def _dynamic_own_pids() -> set[int]:
            with owned_pids_lock:
                pids = set(owned_pids)
            with active_session_lock:
                for sess in active_session:
                    pids.update(sess.own_pids())
            return pids

        def _dynamic_status() -> dict[str, Any]:
            with active_session_lock:
                sess = active_session[-1] if active_session else None
            if sess is not None:
                return sess.status(timeout_s=probe_timeout_s, fail_unanswered=False)
            return {"thermal_state": "nominal"}

        def _exec(
            arm_letter: str, slot_idx: int, measured_window: Callable[[], Any]
        ) -> RunSample:
            from server import protocol as wire
            from server import runtime as native_runtime

            is_base = arm_letter == "A"
            arm = base_arm if is_base else cand_arm
            binary = base_binary if is_base else cand_binary
            mode = base_mode if is_base else cand_mode
            policy = base_policy if is_base else cand_policy
            fmt = base_fmt if is_base else cand_fmt
            exp_bid = base_build_id if is_base else cand_build_id
            emb_bid = (
                observed_artifacts[arm]["embedded_build_id_observed"]
                if arm in observed_artifacts
                else (exp_bid or "")
            )
            slot_b = base_expected_slot_bytes if is_base else cand_expected_slot_bytes
            salt = f"{cell_name}-{wid}-slot{slot_idx}-{manifest_sha256[:12]}"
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
                session = NativeSession(
                    cmd,
                    owned_scratch_root=scratch,
                    runtime_factory=runtime_factory,
                    owned_pids_sink=(owned_pids, owned_pids_lock),
                    expected_build_id=exp_bid,
                    embedded_build_id=emb_bid,
                )
                try:
                    with session:
                        if arm in observed_artifacts:
                            observed_artifacts[arm]["runtime_build_id_observed"] = (
                                session.runtime_build_id
                            )
                        with active_session_lock:
                            active_session.append(session)
                        try:
                            # Sample foreign CPU strictly during the measured request window after server readiness!
                            with measured_window() as (mark_decode, stop_monitor):
                                return session.run_generation(
                                    frozen_tokens,
                                    ot,
                                    mode=mode,
                                    disk_policy=policy,
                                    cache_salt=salt,
                                    expected_kv_format=fmt,
                                    expected_build_id=exp_bid,
                                    expected_model_sha256=expected_model_sha256,
                                    expected_slot_bytes=slot_b,
                                    on_first_emit=mark_decode,
                                    on_done=stop_monitor,
                                )
                        finally:
                            with active_session_lock:
                                if session in active_session:
                                    active_session.remove(session)
                except native_runtime.EngineStartFailed as start_err:
                    event = start_err.event
                    # Pre-Ready startup refusal: runtime_build_id_observed stays None!
                    is_mem_bound = event.bound in (
                        wire.ShortfallBound.DEVICE_MEMORY,
                        wire.ShortfallBound.MAX_MEMORY,
                    )
                    if (
                        event.kind == wire.StartFailureKind.MEMORY_BUDGET
                        and is_mem_bound
                    ):
                        req_b = int(event.required_bytes)
                        bud_b = int(event.budget_bytes)
                        valid_bytes = req_b > bud_b > 0
                        return RunSample(
                            ok=False,
                            tokens_per_second=0.0,
                            failure_kind=(
                                "memory_budget_admission"
                                if valid_bytes
                                else "invalid_memory_budget_bytes"
                            ),
                            memory_capacity_receipt_verified=valid_bytes,
                            startup_required_bytes=req_b,
                            startup_budget_bytes=bud_b,
                            requested_context_tokens=pt + ot,
                            workload_tokens_sha256=prompt_sha,
                            embedded_build_id_observed=emb_bid,
                            runtime_build_id_observed=None,
                            cache_salt=salt,
                        )
                    if (
                        event.kind == wire.StartFailureKind.CONTEXT_BUDGET
                        and is_mem_bound
                        and policy == "resident_capacity_only"
                    ):
                        plan_ctx = int(event.plan_context_tokens)
                        req_ctx = pt + ot
                        valid_bound = 0 < plan_ctx < req_ctx
                        return RunSample(
                            ok=False,
                            tokens_per_second=0.0,
                            failure_kind=(
                                "context_budget_admission"
                                if valid_bound
                                else "invalid_context_budget_plan_bound"
                            ),
                            memory_capacity_receipt_verified=valid_bound,
                            plan_context_tokens=plan_ctx,
                            requested_context_tokens=req_ctx,
                            workload_tokens_sha256=prompt_sha,
                            embedded_build_id_observed=emb_bid,
                            runtime_build_id_observed=None,
                            cache_salt=salt,
                        )
                    return RunSample(
                        ok=False,
                        tokens_per_second=0.0,
                        failure_kind=f"start_failed_{event.kind.name.lower()}_{event.bound.name.lower()}",
                        memory_capacity_receipt_verified=False,
                        plan_context_tokens=int(event.plan_context_tokens),
                        requested_context_tokens=pt + ot,
                        workload_tokens_sha256=prompt_sha,
                        embedded_build_id_observed=emb_bid,
                        runtime_build_id_observed=None,
                        cache_salt=salt,
                    )
            finally:
                safe_cleanup_owned_path(scratch, scratch)

        def _on_attempt(attempt: TetradAttempt) -> None:
            persisted_attempts[wid].append(dataclasses.asdict(attempt))
            _flush_ledger()

        def _on_fatal(reason: str, attempt_index: int) -> None:
            fatal_errors.append(
                {
                    "workload_id": wid,
                    "attempt_index": attempt_index,
                    "error": reason,
                }
            )
            _flush_ledger()

        env_fn = probe_env or (
            lambda: probe_macos_environment(
                _dynamic_own_pids, _dynamic_status, timeout_s=probe_timeout_s
            )
        )
        results.append(
            run_tetrad_with_guard(
                wid,
                order,
                _exec,
                env_fn,
                max_repeats=MAX_THERMAL_REPEATS,
                poll_interval_s=poll_interval_s,
                probe_timeout_s=probe_timeout_s,
                base_mode=base_mode,
                cand_mode=cand_mode,
                base_arm_spec=base_arm_spec,
                cand_arm_spec=cand_arm_spec,
                workload_spec=item,
                allow_expected_baseline_capacity_refusal=(
                    base_policy == "resident_capacity_only"
                ),
                uses_measured_window=True,
                on_attempt_complete=_on_attempt,
                on_fatal_error=_on_fatal,
            )
        )
    metadata = {
        "machine_id": machine_id,
        "base_arm": base_arm,
        "cand_arm": cand_arm,
        "base_mode": base_mode,
        "cand_mode": cand_mode,
        "base_disk_policy": base_policy,
        "cand_disk_policy": cand_policy,
        "observed_artifacts": observed_artifacts,
    }
    return results, metadata


def _sample_from_dict(item: dict[str, Any]) -> RunSample:
    if not isinstance(item, dict):
        raise ValueError("RunSample entry must be a JSON object")
    ok = _require_bool(item, "ok")
    tps = _require_finite_float(item, "tokens_per_second")
    assert tps is not None
    mem_cap_verified = (
        _require_bool(item, "memory_capacity_receipt_verified")
        if "memory_capacity_receipt_verified" in item
        else False
    )

    def _opt_int(key: str, default: int = 0) -> int:
        if key not in item:
            return default
        val = _require_int(item, key)
        assert val is not None
        return val

    def _opt_nullable_int(key: str) -> int | None:
        if key not in item:
            return None
        return _require_int(item, key, allow_none=True)

    def _opt_nullable_float(key: str) -> float | None:
        if key not in item:
            return None
        return _require_finite_float(item, key, allow_none=True)

    def _opt_str(key: str, default: str = "") -> str:
        if key not in item:
            return default
        val = _require_str(item, key)
        assert val is not None
        return val

    # Zero omitted-counter or omitted-boolean defaults on ok=True samples!
    if ok:
        bounded = _require_bool(item, "bounded")
        embedded_bid = _require_str(item, "embedded_build_id_observed")
        runtime_bid = _require_str(item, "runtime_build_id_observed")
        verify_rows_obs = _require_str(item, "verify_rows_observed")
        kv_format_obs = _require_str(item, "kv_format_observed")
        finish_reason = _require_str(item, "finish_reason")
        prompt_actual = _require_nonneg_int(item, "prompt_tokens_actual")
        completion_actual = _require_nonneg_int(item, "completion_tokens_actual")
        first_emit = _require_nonneg_int(item, "first_emit_tokens")
        decode_micros = _require_nonneg_int(item, "decode_micros")
        tokens_digest = _require_str(item, "workload_tokens_sha256")
        slot_bytes_obs = _require_int(item, "slot_bytes_observed", allow_none=True)
        spill_read_delta = _require_nonneg_int(item, "spill_read_delta")
        spill_read_bytes_delta = _require_nonneg_int(item, "spill_read_bytes_delta")
        spill_hits_delta = _require_nonneg_int(item, "spill_hits_delta")
        spill_read_failures_delta = _require_nonneg_int(
            item, "spill_read_failures_delta"
        )
        spilled_pages = _require_nonneg_int(item, "spilled_pages")
        index_pages = _require_nonneg_int(item, "index_pages")
        write_through_pages_delta = _require_nonneg_int(
            item, "write_through_pages_delta"
        )
        spill_requests_delta = _require_nonneg_int(item, "spill_requests_delta")
        converted_requests_delta = _require_nonneg_int(item, "converted_requests_delta")
        disk_read_bytes_delta = _require_nonneg_int(item, "disk_read_bytes_delta")
        assert (
            embedded_bid is not None
            and runtime_bid is not None
            and verify_rows_obs is not None
            and kv_format_obs is not None
            and finish_reason is not None
            and tokens_digest is not None
        )
    else:
        bounded = _require_bool(item, "bounded") if "bounded" in item else False
        embedded_bid = _opt_str("embedded_build_id_observed", "")
        runtime_bid = (
            _require_str(item, "runtime_build_id_observed", allow_none=True)
            if "runtime_build_id_observed" in item
            else None
        )
        verify_rows_obs = _opt_str("verify_rows_observed", "")
        kv_format_obs = _opt_str("kv_format_observed", "")
        finish_reason = _opt_str("finish_reason", "")
        prompt_actual = _opt_int("prompt_tokens_actual", 0)
        completion_actual = _opt_int("completion_tokens_actual", 0)
        first_emit = _opt_int("first_emit_tokens", 0)
        decode_micros = _opt_int("decode_micros", 0)
        tokens_digest = _opt_str("workload_tokens_sha256", "")
        slot_bytes_obs = _opt_nullable_int("slot_bytes_observed")
        spill_read_delta = _opt_int("spill_read_delta", 0)
        spill_read_bytes_delta = _opt_int("spill_read_bytes_delta", 0)
        spill_hits_delta = _opt_int("spill_hits_delta", 0)
        spill_read_failures_delta = _opt_int("spill_read_failures_delta", 0)
        spilled_pages = _opt_int("spilled_pages", 0)
        index_pages = _opt_int("index_pages", 0)
        write_through_pages_delta = _opt_int("write_through_pages_delta", 0)
        spill_requests_delta = _opt_int("spill_requests_delta", 0)
        converted_requests_delta = _opt_int("converted_requests_delta", 0)
        disk_read_bytes_delta = _opt_int("disk_read_bytes_delta", 0)

    failure_kind = (
        _require_str(item, "failure_kind", allow_none=True)
        if "failure_kind" in item
        else None
    )

    return RunSample(
        ok=ok,
        tokens_per_second=tps,
        emit_gap_p99_ms=_opt_nullable_float("emit_gap_p99_ms"),
        mean_draft_cycle_ms=_opt_nullable_float("mean_draft_cycle_ms"),
        verify_p99_ms=_opt_nullable_float("verify_p99_ms"),
        failure_kind=failure_kind,
        memory_capacity_receipt_verified=mem_cap_verified,
        startup_required_bytes=_opt_nullable_int("startup_required_bytes"),
        startup_budget_bytes=_opt_nullable_int("startup_budget_bytes"),
        plan_context_tokens=_opt_nullable_int("plan_context_tokens"),
        requested_context_tokens=_opt_nullable_int("requested_context_tokens"),
        prefill_micros=_opt_int("prefill_micros"),
        decode_micros=decode_micros,
        wall_micros=_opt_int("wall_micros"),
        prompt_tokens_actual=prompt_actual,
        completion_tokens_actual=completion_actual,
        first_emit_tokens=first_emit,
        workload_tokens_sha256=tokens_digest,
        engine_start_ns=_opt_int("engine_start_ns"),
        engine_done_ns=_opt_int("engine_done_ns"),
        engine_lane=_opt_int("engine_lane", -1),
        finish_reason=finish_reason,
        bounded=bounded,
        spill_read_delta=spill_read_delta,
        spill_read_bytes_delta=spill_read_bytes_delta,
        spill_hits_delta=spill_hits_delta,
        spill_read_failures_delta=spill_read_failures_delta,
        spilled_pages=spilled_pages,
        index_pages=index_pages,
        write_through_pages_delta=write_through_pages_delta,
        spill_requests_delta=spill_requests_delta,
        converted_requests_delta=converted_requests_delta,
        disk_read_bytes_delta=disk_read_bytes_delta,
        metal_gib=_opt_nullable_float("metal_gib"),
        embedded_build_id_observed=embedded_bid,
        runtime_build_id_observed=runtime_bid,
        verify_rows_observed=verify_rows_obs,
        kv_format_observed=kv_format_obs,
        slot_bytes_observed=slot_bytes_obs,
        cache_salt=_opt_str("cache_salt"),
    )


def _tetrad_from_dict(raw: dict[str, Any]) -> TetradResult:
    if not isinstance(raw, dict):
        raise ValueError("tetrad entry must be a JSON object")
    wid = _require_str(raw, "workload_id")
    order = _require_str(raw, "order")
    assert wid is not None and order is not None
    raw_base = raw.get("base_runs")
    raw_cand = raw.get("cand_runs")
    if not isinstance(raw_base, list) or not isinstance(raw_cand, list):
        raise ValueError("base_runs and cand_runs must be lists")
    base = tuple(_sample_from_dict(x) for x in raw_base)
    cand = tuple(_sample_from_dict(x) for x in raw_cand)
    if len(base) != 2 or len(cand) != 2:
        raise ValueError("each tetrad requires exactly 2 base_runs and 2 cand_runs")

    repeats = _require_int(raw, "repeats") if "repeats" in raw else 0
    assert repeats is not None
    therm_inc = (
        _require_bool(raw, "thermally_inconclusive")
        if "thermally_inconclusive" in raw
        else False
    )

    raw_attempts = raw.get("attempts")
    if not isinstance(raw_attempts, list) or not raw_attempts:
        raise ValueError(
            f"workload {wid!r} must include a non-empty attempts ledger list"
        )
    attempts_list: list[TetradAttempt] = []
    for att in raw_attempts:
        if not isinstance(att, dict):
            raise ValueError(f"workload {wid!r} contains non-object attempt")
        att_idx = _require_int(att, "attempt_index")
        quiet = _require_bool(att, "quiet")
        assert att_idx is not None
        raw_errs = att.get("probe_errors", [])
        if not isinstance(raw_errs, list) or not all(
            isinstance(e, str) for e in raw_errs
        ):
            raise ValueError(f"workload {wid!r} attempt probe_errors must be list[str]")
        att_b = att.get("base_runs")
        att_c = att.get("cand_runs")
        if (
            not isinstance(att_b, list)
            or len(att_b) != 2
            or not isinstance(att_c, list)
            or len(att_c) != 2
        ):
            raise ValueError(
                f"workload {wid!r} attempt must carry 2 base_runs and 2 cand_runs"
            )
        raw_slot_wins = att.get("slot_windows")
        parsed_slot_wins: tuple[dict[str, Any], ...] | None = None
        if raw_slot_wins is not None:
            if not isinstance(raw_slot_wins, list):
                raise ValueError(
                    f"workload {wid!r} attempt slot_windows must be a list or null"
                )
            parsed_slot_wins = tuple(raw_slot_wins)
        attempts_list.append(
            TetradAttempt(
                attempt_index=att_idx,
                quiet=quiet,
                probe_errors=tuple(raw_errs),
                base_runs=(_sample_from_dict(att_b[0]), _sample_from_dict(att_b[1])),
                cand_runs=(_sample_from_dict(att_c[0]), _sample_from_dict(att_c[1])),
                slot_windows=parsed_slot_wins,
            )
        )
    return TetradResult(
        workload_id=wid,
        order=order,
        base_runs=(base[0], base[1]),
        cand_runs=(cand[0], cand[1]),
        repeats=repeats,
        thermally_inconclusive=therm_inc,
        attempts=tuple(attempts_list),
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"nonstandard JSON constant not allowed: {token!r}")


def evaluate_json_file(
    input_path: Path,
    *,
    min_tetrads: int = DEFAULT_MIN_TETRADS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Load recorded Phase 0 manifest + tetrad JSON, enforce strict pins/draws, and evaluate."""
    try:
        payload = json.loads(
            input_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except ValueError as err:
        return {
            "cells": {},
            "diagnostic_cells": {},
            "diagnostic_cell_errors": [],
            "nvfp4_comparison": {},
            "capacity_probes": {},
            "actual_bootstrap_draws": bootstrap_draws,
            "manifest_errors": [str(err)],
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "actual_bootstrap_draws": bootstrap_draws,
                "reasons": [str(err)],
            },
        }
    if not isinstance(payload, dict):
        return {
            "cells": {},
            "diagnostic_cells": {},
            "diagnostic_cell_errors": [],
            "nvfp4_comparison": {},
            "capacity_probes": {},
            "actual_bootstrap_draws": bootstrap_draws,
            "manifest_errors": ["input JSON root must be an object"],
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "actual_bootstrap_draws": bootstrap_draws,
                "reasons": ["input JSON root must be an object"],
            },
        }
    manifest = payload.get("manifest")
    manifest_errors = validate_frozen_manifest(
        manifest,
        require_exact_bootstrap_draws=True,
    )
    diagnostic_cell_errors: list[str] = []
    if manifest_errors:
        return {
            "cells": {},
            "diagnostic_cells": {},
            "diagnostic_cell_errors": diagnostic_cell_errors,
            "nvfp4_comparison": {},
            "capacity_probes": {},
            "actual_bootstrap_draws": bootstrap_draws,
            "manifest_errors": manifest_errors,
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "actual_bootstrap_draws": bootstrap_draws,
                "reasons": manifest_errors,
            },
        }

    assert isinstance(manifest, dict)
    manifest_sha = manifest["manifest_sha256"]
    manifest_workloads = manifest["workloads"]
    manifest_arms = manifest["arms"]
    required_set = set(manifest["required_cells"])

    def _arm_samples_from_tetrads(
        tetrads_list: Sequence[TetradResult], side: str
    ) -> list[RunSample]:
        samples: list[RunSample] = []
        for tet in tetrads_list:
            samples.extend(tet.base_runs if side == "base" else tet.cand_runs)
            for att in tet.attempts:
                samples.extend(att.base_runs if side == "base" else att.cand_runs)
        return samples

    def _eval_group(
        group_name: str,
        raw_group: Any,
        *,
        allowed_pair: tuple[str, str],
        expected_modes: tuple[str, str],
        expected_kv_format: str,
        diagnostic_group: bool = False,
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(raw_group, dict):
            target_err = diagnostic_cell_errors if diagnostic_group else manifest_errors
            target_err.append(f"{group_name} section must be an object")
            return {}
        out: dict[str, dict[str, Any]] = {}
        req_base_arm, req_cand_arm = allowed_pair
        req_base_mode, req_cand_mode = expected_modes

        for cell_name, cell_data in raw_group.items():
            is_diag_cell = diagnostic_group or (
                group_name == "cell" and cell_name not in required_set
            )
            err_sink = diagnostic_cell_errors if is_diag_cell else manifest_errors
            if not isinstance(cell_data, dict):
                err_sink.append(f"{group_name} {cell_name!r} must be an object")
                continue
            if cell_name not in manifest_workloads:
                err_sink.append(
                    f"undeclared {group_name} {cell_name!r} not in frozen manifest workloads"
                )
                continue
            try:
                expected_machine, _ = parse_cell_key(cell_name)
            except ValueError as err:
                err_sink.append(f"{group_name} {cell_name!r}: {err}")
                continue
            if cell_data.get("manifest_sha256") != manifest_sha:
                err_sink.append(
                    f"{group_name} {cell_name!r} manifest_sha256 does not match frozen manifest"
                )
                continue
            if cell_data.get("machine_id") != expected_machine:
                err_sink.append(
                    f"{group_name} {cell_name!r} machine_id {cell_data.get('machine_id')!r} "
                    f"!= expected {expected_machine!r}"
                )
                continue

            base_arm_name = cell_data.get("base_arm")
            cand_arm_name = cell_data.get("cand_arm")
            base_mode = cell_data.get("base_mode")
            cand_mode = cell_data.get("cand_mode")
            if (base_arm_name, cand_arm_name) != (req_base_arm, req_cand_arm):
                err_sink.append(
                    f"{group_name} {cell_name!r} arm pair ({base_arm_name!r}, {cand_arm_name!r}) "
                    f"!= permitted ({req_base_arm!r}, {req_cand_arm!r})"
                )
                continue
            if (base_mode, cand_mode) != (req_base_mode, req_cand_mode):
                err_sink.append(
                    f"{group_name} {cell_name!r} mode pair ({base_mode!r}, {cand_mode!r}) "
                    f"!= permitted ({req_base_mode!r}, {req_cand_mode!r})"
                )
                continue
            if req_base_arm not in manifest_arms or req_cand_arm not in manifest_arms:
                err_sink.append(
                    f"{group_name} {cell_name!r} references undeclared arm(s) in manifest"
                )
                continue
            base_spec = manifest_arms[req_base_arm]
            cand_spec = manifest_arms[req_cand_arm]
            if (
                base_spec.get("kv_format") != expected_kv_format
                or cand_spec.get("kv_format") != expected_kv_format
            ):
                err_sink.append(
                    f"{group_name} {cell_name!r} arm kv_format != {expected_kv_format!r}"
                )
                continue

            obs_map = cell_data.get("observed_artifacts")
            if not isinstance(obs_map, dict):
                err_sink.append(
                    f"{group_name} {cell_name!r} missing required observed_artifacts map"
                )
                continue
            # Pre-check embedded_build_id and on-disk digests before inspecting tetrads.
            b_pre_err = _verify_observed_artifact_record(
                obs_map.get(req_base_arm),
                base_spec,
                expected_arm_id=req_base_arm,
                expected_machine_id=expected_machine,
                runtime_build_id_mode="optional",
            )
            c_pre_err = _verify_observed_artifact_record(
                obs_map.get(req_cand_arm),
                cand_spec,
                expected_arm_id=req_cand_arm,
                expected_machine_id=expected_machine,
                runtime_build_id_mode="optional",
            )
            if b_pre_err is not None or c_pre_err is not None:
                err_sink.append(f"{group_name} {cell_name!r}: {b_pre_err or c_pre_err}")
                continue

            raw_tetrads = cell_data.get("tetrads")
            if not isinstance(raw_tetrads, list):
                err_sink.append(f"{group_name} {cell_name!r}: tetrads must be a list")
                continue
            try:
                tetrads = [_tetrad_from_dict(t) for t in raw_tetrads]
            except (ValueError, TypeError, KeyError) as err:
                err_sink.append(f"{group_name} {cell_name!r}: {err}")
                continue

            expected_pairs = [
                (w["workload_id"], w["order"]) for w in manifest_workloads[cell_name]
            ]
            actual_pairs = [(t.workload_id, t.order) for t in tetrads]
            if actual_pairs != expected_pairs:
                err_sink.append(
                    f"{group_name} {cell_name!r} workload IDs/orders diverge from frozen manifest"
                )
                continue

            # Enforce arm-level runtime_build_id_observed based on whether any attempt reached Ready.
            arm_rt_err: str | None = None
            for side, arm_name, arm_spec_cur in (
                ("base", req_base_arm, base_spec),
                ("cand", req_cand_arm, cand_spec),
            ):
                side_samples = _arm_samples_from_tetrads(tetrads, side)
                reached_ready = any(
                    s.ok or s.failure_kind == "memory_capacity_admission"
                    for s in side_samples
                )
                all_pre_ready = bool(side_samples) and all(
                    _is_pre_ready_failure(s) for s in side_samples
                )
                if reached_ready:
                    rt_mode = "required"
                elif all_pre_ready:
                    rt_mode = "must_be_none"
                else:
                    rt_mode = "optional"
                arm_rt_err = _verify_observed_artifact_record(
                    obs_map.get(arm_name),
                    arm_spec_cur,
                    expected_arm_id=arm_name,
                    expected_machine_id=expected_machine,
                    runtime_build_id_mode=rt_mode,
                )
                if arm_rt_err is not None:
                    break
            if arm_rt_err is not None:
                err_sink.append(f"{group_name} {cell_name!r}: {arm_rt_err}")
                continue

            wspecs = {w["workload_id"]: w for w in manifest_workloads[cell_name]}

            out[cell_name] = evaluate_cell(
                cell_name,
                tetrads,
                min_tetrads=min_tetrads,
                base_mode=req_base_mode,
                cand_mode=req_cand_mode,
                base_arm_spec=base_spec,
                cand_arm_spec=cand_spec,
                workload_specs=wspecs,
                bootstrap_draws=bootstrap_draws,
            )
        return out

    all_int8_reports = _eval_group(
        "cell",
        payload.get("cells", {}),
        allowed_pair=("stock_resident", "stock_spill"),
        expected_modes=("resident", "spill"),
        expected_kv_format="int8",
    )
    reports = {k: v for k, v in all_int8_reports.items() if k in required_set}
    diag_reports = {k: v for k, v in all_int8_reports.items() if k not in required_set}
    if "diagnostic_cells" in payload:
        extra_diag = _eval_group(
            "diagnostic cell",
            payload.get("diagnostic_cells", {}),
            allowed_pair=("stock_resident", "stock_spill"),
            expected_modes=("resident", "spill"),
            expected_kv_format="int8",
            diagnostic_group=True,
        )
        diag_reports.update(extra_diag)
    nvfp4_reports = _eval_group(
        "nvfp4 cell",
        payload.get("nvfp4_cells", {}),
        allowed_pair=("nvfp4_padded", "nvfp4_compact"),
        expected_modes=("spill", "spill"),
        expected_kv_format="nvfp4",
    )
    cap_probe_reports = _eval_group(
        "capacity probe cell",
        payload.get("capacity_probe_cells", {}),
        allowed_pair=("resident_capacity_only", "stock_spill"),
        expected_modes=("resident", "spill"),
        expected_kv_format="int8",
    )

    if manifest_errors:
        return {
            "cells": reports,
            "diagnostic_cells": diag_reports,
            "diagnostic_cell_errors": diagnostic_cell_errors,
            "nvfp4_comparison": evaluate_nvfp4_comparison(nvfp4_reports),
            "capacity_probes": cap_probe_reports,
            "actual_bootstrap_draws": bootstrap_draws,
            "manifest_errors": manifest_errors,
            "materiality_gate": {
                "verdict": "HOLD_INCOMPLETE",
                "trigger_track_1b": False,
                "actual_bootstrap_draws": bootstrap_draws,
                "reasons": manifest_errors,
            },
        }

    gate = evaluate_materiality_gate(
        reports,
        mini_4x256k_receipt=payload.get("mini_4x256k_receipt"),
        manifest=manifest,
        required_cells=tuple(manifest["required_cells"]),
        actual_bootstrap_draws=bootstrap_draws,
    )
    return {
        "cells": reports,
        "diagnostic_cells": diag_reports,
        "diagnostic_cell_errors": diagnostic_cell_errors,
        "nvfp4_comparison": evaluate_nvfp4_comparison(nvfp4_reports),
        "capacity_probes": cap_probe_reports,
        "actual_bootstrap_draws": bootstrap_draws,
        "manifest_errors": manifest_errors,
        "materiality_gate": gate,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 0 Qwen4 KV-spill live runner, manifest planner, and Materiality Gate evaluator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser(
        "plan",
        help="Generate a deterministic SHA-256 pinned frozen manifest with portable artifact digests.",
    )
    plan_cmd.add_argument("--stock-binary", type=Path, required=True)
    plan_cmd.add_argument("--candidate-binary", type=Path, default=None)
    plan_cmd.add_argument("--model-root", type=Path, required=True)
    plan_cmd.add_argument("--stock-commit", default=STOCK_BASE_COMMIT)
    plan_cmd.add_argument("--candidate-commit", default=None)
    plan_cmd.add_argument("--stock-build-id", default=None)
    plan_cmd.add_argument("--candidate-build-id", default=None)
    plan_cmd.add_argument(
        "--diagnostic",
        action="store_true",
        help="Allow non-9b9c018a stock build_id for diagnostic-only runs (confirmatory_eligible=False).",
    )
    plan_cmd.add_argument(
        "--workloads-file",
        type=Path,
        default=None,
        help="Frozen real-corpus tokenized workloads JSON (required for confirmatory eligibility).",
    )
    plan_cmd.add_argument("--workloads", type=int, default=DEFAULT_MIN_TETRADS)
    plan_cmd.add_argument("--seed", type=int, default=42)
    plan_cmd.add_argument(
        "--machine",
        action="append",
        default=None,
        help="Optional machine list (defaults to Mac17,16 and Mac17,6; extra machines go to diagnostic_cells).",
    )
    plan_cmd.add_argument(
        "--context-spec",
        action="append",
        default=None,
        help="Optional diagnostic context override NAME:PROMPT:OUTPUT (repeatable).",
    )
    plan_cmd.add_argument("--include-nvfp4", action="store_true")
    plan_cmd.add_argument("--include-resident-capacity-only", action="store_true")
    plan_cmd.add_argument("--output", type=Path, default=None)

    run_cmd = sub.add_parser(
        "run",
        help="Verify on-disk artifacts against frozen manifest and run ABBA/BAAB tetrads.",
    )
    run_cmd.add_argument("--manifest", type=Path, required=True)
    run_cmd.add_argument("--cell", required=True)
    run_cmd.add_argument("--stock-binary", type=Path, required=True)
    run_cmd.add_argument("--candidate-binary", type=Path, required=True)
    run_cmd.add_argument("--model-root", type=Path, required=True)
    run_cmd.add_argument("--workloads-file", type=Path, default=None)
    run_cmd.add_argument("--base-arm", default="stock_resident")
    run_cmd.add_argument("--cand-arm", default="stock_spill")
    run_cmd.add_argument("--ledger", type=Path, default=None)
    run_cmd.add_argument("--output", type=Path, required=True)

    mini_cmd = sub.add_parser(
        "run-mini-4x256k",
        help="Verify on-disk artifacts against frozen manifest and run 4 simultaneous 256K lanes.",
    )
    mini_cmd.add_argument("--manifest", type=Path, required=True)
    mini_cmd.add_argument("--stock-binary", type=Path, required=True)
    mini_cmd.add_argument("--model-root", type=Path, required=True)
    mini_cmd.add_argument("--git-commit", default=STOCK_BASE_COMMIT)
    mini_cmd.add_argument(
        "--prompt-tokens", type=int, default=MINI_4X256K_DEFAULT_PROMPT_TOKENS
    )
    mini_cmd.add_argument(
        "--max-output-tokens", type=int, default=MINI_4X256K_DEFAULT_OUTPUT_TOKENS
    )
    mini_cmd.add_argument(
        "--diagnostic",
        action="store_true",
        help="Allow overriding manifest mini_4x256k_protocol token split for diagnostic runs.",
    )
    mini_cmd.add_argument("--ledger", type=Path, default=None)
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
        stock_digests = compute_arm_artifact_digests(args.stock_binary, args.model_root)
        if (
            args.stock_build_id is not None
            and stock_digests["expected_build_id"] != args.stock_build_id
        ):
            raise ValueError(
                f"--stock-binary embedded build_id {stock_digests['expected_build_id']} "
                f"!= pinned --stock-build-id {args.stock_build_id}"
            )
        cand_digests: dict[str, Any] | None = None
        if args.candidate_binary is not None:
            cand_digests = compute_arm_artifact_digests(
                args.candidate_binary, args.model_root
            )
            if (
                args.candidate_build_id is not None
                and cand_digests["expected_build_id"] != args.candidate_build_id
            ):
                raise ValueError(
                    f"--candidate-binary embedded build_id {cand_digests['expected_build_id']} "
                    f"!= pinned --candidate-build-id {args.candidate_build_id}"
                )
        real_corpus_idx: RealCorpusIndex | None = None
        wf_sha: str | None = None
        if args.workloads_file is not None:
            real_corpus_idx = load_real_corpus_workloads(args.workloads_file)
            wf_sha = sha256_file(args.workloads_file)

        custom_ctx: dict[str, tuple[int, int]] | None = None
        if args.context_spec:
            custom_ctx = {}
            for spec_str in args.context_spec:
                parts = spec_str.split(":")
                if len(parts) != 3:
                    raise ValueError(
                        f"--context-spec must be NAME:PROMPT:OUTPUT, got {spec_str!r}"
                    )
                custom_ctx[parts[0]] = (int(parts[1]), int(parts[2]))

        manifest = build_frozen_manifest(
            stock_digests=stock_digests,
            candidate_digests=cand_digests,
            stock_commit=args.stock_commit,
            candidate_commit=args.candidate_commit,
            machines=tuple(args.machine) if args.machine else DEFAULT_FLEET_MACHINES,
            context_budgets=custom_ctx,
            real_corpus_contexts=(
                real_corpus_idx.contexts if real_corpus_idx is not None else None
            ),
            workloads_file_sha256=wf_sha,
            workloads_per_cell=args.workloads,
            seed=args.seed,
            include_nvfp4=args.include_nvfp4,
            include_resident_capacity_only=args.include_resident_capacity_only,
            allow_non_stock_build_id=args.diagnostic,
        )
        if args.output is not None:
            atomic_write_json(args.output, manifest)
        else:
            print(json.dumps(manifest, indent=2, allow_nan=False))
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
        corpus_idx: RealCorpusIndex | None = None
        if manifest.get("workload_source") == "real_corpus":
            if args.workloads_file is None:
                raise ValueError(
                    "real-corpus manifest requires --workloads-file at run time"
                )
            if (
                manifest.get("workloads_file_sha256")
                and sha256_file(args.workloads_file)
                != manifest["workloads_file_sha256"]
            ):
                raise ValueError(
                    "--workloads-file SHA-256 does not match frozen manifest"
                )
            corpus_idx = load_real_corpus_workloads(args.workloads_file)
        derived_ledger = args.ledger or args.output.with_suffix(".ledger.json")
        tetrads, meta = run_cell_live(
            cell_name=args.cell,
            workloads=workloads,
            stock_binary=args.stock_binary,
            candidate_binary=args.candidate_binary,
            model_root=args.model_root,
            manifest=manifest,
            manifest_sha256=manifest["manifest_sha256"],
            base_arm=args.base_arm,
            cand_arm=args.cand_arm,
            base_expected_slot_bytes=base_spec.get("expected_slot_bytes"),
            cand_expected_slot_bytes=cand_spec.get("expected_slot_bytes"),
            expected_model_sha256=base_spec.get("status_model_sha256"),
            real_corpus_index=corpus_idx,
            ledger_path=derived_ledger,
            verify_artifacts=True,
        )
        atomic_write_json(
            args.output,
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "cell": args.cell,
                **meta,
                "tetrads": [dataclasses.asdict(t) for t in tetrads],
            },
        )
        return 0

    if args.command == "run-mini-4x256k":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        errors = validate_frozen_manifest(manifest)
        if errors:
            raise ValueError("invalid frozen manifest: " + "; ".join(errors))
        derived_ledger = args.ledger or args.output.with_suffix(".ledger.json")
        receipt = run_mini_4x256k_live(
            args.stock_binary,
            args.model_root,
            args.git_commit,
            manifest=manifest,
            prompt_tokens=args.prompt_tokens,
            max_output_tokens=args.max_output_tokens,
            allow_protocol_override=args.diagnostic,
            ledger_path=derived_ledger,
        )
        atomic_write_json(args.output, receipt)
        return 0

    report = evaluate_json_file(
        args.input,
        min_tetrads=args.min_tetrads,
        bootstrap_draws=args.bootstrap_draws,
    )
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        atomic_write_json(args.output, report)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
