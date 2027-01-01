#!/usr/bin/env python3
"""Track-2 Muse-Glimmer-1.5-30B DC-Box (R=0) benchmark runner, manifest planner, and evaluator.

Drives isolated `splash serve-native` subprocesses with private `HOME` and
`TMPDIR` directories, pairs `ps` `comm` and `args` tables for space-safe server
conflict checks, computes and verifies mandatory on-disk + runtime artifact pins,
enforces content-disjoint SHA-256-pinned Development (`12`/cell) and Holdout
(`>= 24`/cell) manifests within `prompt_tokens + max_output_tokens <= 1,048,576`,
binds confirmatory Holdout runs cryptographically to a verified `dev_lock.json`
with exclusive single-shot `O_CREAT | O_EXCL` per-cell reservation, records
`verify_burst_emit_gap_p99_ms` (1-to-1 `TokensEvent` per completed `DFlash-2`
target verify step) alongside real `Status.cpp` physical global-KV accounting,
and recomputes every Holdout verdict strictly from raw bound receipts.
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
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

STOCK_BASE_COMMIT = "9b9c018a3c98277a1c245917b24a96858ec18f5a"
STOCK_9B9C018A_BUILD_ID = (
    "src-1b76dab26f0f1acb0ff7aa260a7617179434a6bdee3b9a970a6538dbf53a286f"
)
CANDIDATE_PHASE2B_COMMIT = "a3aaa874a17b97300f3c5f6b4dbb8d9248d5ae8f"
CANDIDATE_PHASE2B_BUILD_ID = (
    "src-435467ea94652d06be870f353a2851480ac83384987b6dd4aca491de9fbbca62"
)
BUILD_ID_DOMAIN = b"splash-production-build-identity-v1\0"
BUILD_ID_CONSTANTS: dict[str, str] = {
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
ALL_MODE_MAX_CONTEXT_TOKENS = 32_768
DCBOX_DENSE_PAGES = 64
MUSE_VOCAB_SIZE = 202_048
MAX_WIRE_SCORE_TOKENS = 255
COLD_SPILL_MIN_TOKEN_POS = 4_096
# Safely past 4,096 (64 dense + 64 window pages) + 2,048 prefill chunk so p_1 always spills to SSD.
COLD_SPILL_FIRST_SCORED_POS = 8_192
KV_PAGE_TOKENS = 32
SATURATION_MAX_OUTPUT_CAP = 12_288
CANONICAL_LOCK_DIR_DEFAULT = Path.home() / ".cache" / "splash-phase2-locks"

MINI_MACHINE_ID = "Mac17,16"
MAX_MACHINE_ID = "Mac17,6"
DEFAULT_FLEET_MACHINES = (MINI_MACHINE_ID, MAX_MACHINE_ID)

CONTEXT_BUDGETS: dict[str, tuple[int, int]] = {
    "32k": (30_720, 2_048),
    "128k": (129_024, 2_048),
    "256k": (260_096, 2_048),
    "512k": (522_240, 2_048),
    "1m": (1_046_528, 2_048),
}
CONTEXT_PROMPT_BOUNDS: dict[str, tuple[int, int]] = {
    "32k": (28_000, 32_768),
    "128k": (120_000, 131_072),
    "256k": (240_000, 262_144),
    "512k": (490_000, 524_288),
    "1m": (1_000_000, 1_046_528),
    "4x256k": (240_000, 241_664),
}
CONFIRMATORY_CONTEXT_IDS = ("128k", "256k")
DEFAULT_CONFIRMATORY_CELLS = tuple(
    f"{machine}:{context}"
    for machine in DEFAULT_FLEET_MACHINES
    for context in CONFIRMATORY_CONTEXT_IDS
)
CAPACITY_4X256K_LANES = 4
CAPACITY_4X256K_PROMPT_TOKENS = 241_664
CAPACITY_4X256K_MIN_PROMPT_TOKENS = 240_000
CAPACITY_4X256K_MAX_PROMPT_TOKENS = 241_664
CAPACITY_4X256K_OUTPUT_TOKENS = 20_480
CAPACITY_4X256K_TOTAL_TOKENS = 262_144
CAPACITY_4X256K_KV_REDUCTION_MIN = 0.60

DEV_WORKLOADS_PER_CELL = 12
HOLDOUT_MIN_TETRADS = 24
HOLDOUT_MIN_ORACLE_DOCS = 24
ORACLE_MIN_POSITIONS_PER_DOC = 8
ORACLE_DEFAULT_POSITIONS_PER_DOC = 8
NEEDLE_DOCS_PER_CELL = 52
NEEDLE_QUERIES_PER_DOC = 4
NEEDLE_QUERIES_PER_CELL = NEEDLE_DOCS_PER_CELL * NEEDLE_QUERIES_PER_DOC
CODING_TASKS_COUNT = 24
CODING_MIN_PROMPT_TOKENS = 65_536
CODING_MAX_PROMPT_TOKENS = 262_144
CODING_DEFAULT_MAX_OUTPUT_TOKENS = 2_048
CODING_MIN_MAX_OUTPUT_TOKENS = 256
CAPACITY_1M_MIN_PROMPT_TOKENS = 1_044_480
SATURATION_N_COLD = (8, 32, 64, 128, 256, 512, 768)
SATURATION_N_HOT = (8, 32, 64)
SATURATION_N_DENSE = (8, 32)
SATURATION_DEV_CONTEXTS = ("128k", "256k")
SATURATION_HOLDOUT_CONTEXTS = ("128k", "256k", "512k", "1m")
SATURATION_POSITIVE_CONTROL_MIN_RECALL = 0.75
DENSE_SINK_LO_TOKEN = 64
DENSE_SINK_HI_TOKEN = 2_048
DEV_BLOCKING_FAULT_CLASSES = frozenset(
    {"conflict", "monitor", "artifact", "baseline", "thermal", "incomplete"}
)
ALLOWED_CLEAN_PAUSE_REASONS = frozenset(
    {"operator_interrupt", "prelaunch_process_conflict"}
)
ALLOWED_CLEAN_PAUSE_EXCEPTIONS = frozenset(
    {"KeyboardInterrupt", "ConflictPreflightError"}
)
ALLOWED_CLEAN_PAUSE_PAIRS = frozenset(
    {
        ("operator_interrupt", "KeyboardInterrupt"),
        ("prelaunch_process_conflict", "ConflictPreflightError"),
    }
)
INFRA_FAILURE_TOKENS = (
    "status_timeout_before",
    "status_timeout_after",
    "status_probe_error",
    "engine_restarted_before_request",
    "engine_restarted",
    "engine_restart",
    "restarts_delta",
    "restart_count",
    "pid_changed",
    "instance/generation changed",
    "monitor_error",
    "artifact_error",
    "ipc_error",
    "conflict_preflight",
    "status_delta",
    "build_id",
    "kv_format",
    "kv.format",
    "dcbox_mode",
    "dcbox_block_tokens",
    "dcbox_far_boxes",
    "dense_pages",
    "slot_bytes",
    "verify_rows_mismatch",
    "exception:MonitorDrainError",
    "exception:ConflictPreflightError",
    "exception:ArtifactVerificationError",
)
# Per-ABBA-tetrad conservative upper bounds (4 slots x 82.0 s at 128K; 4 slots x 135.0 s at 256K).
CONSERVATIVE_TETRAD_SEC_128K = 328.0
CONSERVATIVE_TETRAD_SEC_256K = 540.0
REQUIRED_SERVING_SCENARIOS = ("churn", "agent", "load")

BOOTSTRAP_DRAWS = 10_000
ALPHA_FAMILY = 0.05
MAX_THERMAL_REPEATS = 2
MEAN_MACHINE_CPU_LIMIT_PERCENT = 5.0
P95_MACHINE_CPU_LIMIT_PERCENT = 10.0
MAX_MACHINE_CPU_LIMIT_PERCENT = 24.0
MIN_ENV_RAW_SAMPLES = 2
MIN_ENV_DECODE_SAMPLES = 2
QUIETNESS_POLICY_VERSION = (
    "v2_post_ready_per_slot_and_decode_core_norm_5mean_10p95_24max"
)
DEFAULT_PROBE_TIMEOUT_S = 5.0
RATE_REL_TOLERANCE = 1e-6
HOT_THERMAL_STATES = ("serious", "critical")

# Track-2 binding thresholds (conservative Bonferroni alpha_adj = 0.05 / M_2).
MAX_MEAN_KL = 0.02
MAX_DOC_P99_KL = 0.15
MAX_MEAN_DNLL = math.log(1.005)  # 0.0049875415110389695
MIN_TOP1_AGREEMENT = 0.97
MAX_ACCEPTANCE_DROP_PP = 2.0
MIN_DECODE_RATIO = 0.85
MAX_VERIFY_P99_RATIO = 1.25
MAX_NEEDLE_EMPIRICAL_DROP = 0.01  # 1.0 pp
MAX_NEEDLE_BONFERRONI_UPPER = 0.10  # 10.0%

# Serving thresholds matching dev/benchmarks/serving/check.py.
SERVING_GAP_MAX_S = 10.0
SERVING_CHURN_GAP_P99_S = 5.0
SERVING_MAX_TICK_MS = 5_000.0

# Verified Muse-Glimmer-1.5-30B SlotFormat v2 Part-A slot sizes (bytes/page).
MUSE_SLOT_BYTES_V2: dict[tuple[str, int], int] = {
    ("int8", 16): 240 * 1024,  # 245,760 B
    ("int8", 32): 224 * 1024,  # 229,376 B
    ("bf16", 16): 432 * 1024,  # 442,368 B
    ("bf16", 32): 432 * 1024,  # 442,368 B
}

MEMORY_CAPACITY_FAILURE_KINDS = frozenset(
    {
        "memory_capacity_admission",
        "memory_budget_admission",
        "context_budget_admission",
    }
)
SHELL_EXES = frozenset({"sh", "bash", "zsh", "dash", "fish", "csh", "tcsh", "ksh"})
PYTHON_NOARG_SHORT_FLAGS = frozenset("uPBEsSOIqvbdix")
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
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BUILD_ID_RE = re.compile(r"^src-[0-9a-f]{64}$")
BUILD_ID_BYTES_RE = re.compile(rb"src-[0-9a-f]{64}")
PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
_ARGV0_STOP_RE = re.compile(
    r"(?:\.py(?:\s|$)|(?:^|\s)--|(?:^|\s)-[A-Za-z]|\s(?:/|\.\.?/))"
)
WORKLOAD_SOURCES = frozenset({"real_corpus", "synthetic_seed"})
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
REQUIRED_PINNED_ARTIFACT_KEYS = (
    "machine_id",
    "expected_build_id",
    *ARTIFACT_DIGEST_KEYS,
)


@dataclasses.dataclass(frozen=True)
class ArmConfig:
    arm_id: str
    kind: str  # "resident" | "dcbox"
    kv_format: str
    dcbox_tokens: int | None = None
    dcbox_mode: str | None = None
    dcbox_far_boxes: int | None = None
    dcbox_far_boxes_by_context: tuple[tuple[int, int], ...] = ()
    spill_always: bool = False
    is_stock: bool = False
    is_screenable_candidate: bool = False
    is_control: bool = False
    max_context_limit: int = MAX_LOGICAL_TOKENS

    def effective_dcbox_far_boxes(
        self, max_context: int | str | None = None
    ) -> int | None:
        """Resolve `--kv-dcbox-far-boxes` for the given context window (supports context-scaled K_far)."""
        if self.dcbox_far_boxes_by_context and _is_strict_int(max_context):
            for limit_tokens, k_far in self.dcbox_far_boxes_by_context:
                if max_context <= limit_tokens:
                    return k_far
        return self.dcbox_far_boxes


ARM_CONFIGS: dict[str, ArmConfig] = {
    "stock_resident_int8": ArmConfig(
        arm_id="stock_resident_int8",
        kind="resident",
        kv_format="int8",
        is_stock=True,
    ),
    "stock_resident_bf16": ArmConfig(
        arm_id="stock_resident_bf16",
        kind="resident",
        kv_format="bf16",
        is_stock=True,
    ),
    "stock_resident_q4": ArmConfig(
        arm_id="stock_resident_q4",
        kind="resident",
        kv_format="q4_gs32_zpf16",
        is_stock=True,
    ),
    "candidate_flags_off_int8": ArmConfig(
        arm_id="candidate_flags_off_int8",
        kind="resident",
        kv_format="int8",
        is_control=True,
    ),
    "candidate_flags_off_bf16": ArmConfig(
        arm_id="candidate_flags_off_bf16",
        kind="resident",
        kv_format="bf16",
        is_control=True,
    ),
    "dcbox_all_b16_int8": ArmConfig(
        arm_id="dcbox_all_b16_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="all",
        dcbox_far_boxes=128,
        spill_always=True,
        is_control=True,
        max_context_limit=ALL_MODE_MAX_CONTEXT_TOKENS,
    ),
    "dcbox_all_b32_int8": ArmConfig(
        arm_id="dcbox_all_b32_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="all",
        dcbox_far_boxes=64,
        spill_always=True,
        is_control=True,
        max_context_limit=ALL_MODE_MAX_CONTEXT_TOKENS,
    ),
    "dcbox_shuffled_b16_int8": ArmConfig(
        arm_id="dcbox_shuffled_b16_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="shuffled",
        dcbox_far_boxes=128,
        spill_always=True,
        is_control=True,
    ),
    "dcbox_shuffled_b32_int8": ArmConfig(
        arm_id="dcbox_shuffled_b32_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="shuffled",
        dcbox_far_boxes=64,
        spill_always=True,
        is_control=True,
    ),
    "dcbox_b16_union_int8": ArmConfig(
        arm_id="dcbox_b16_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="union",
        dcbox_far_boxes=128,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b16_ub_int8": ArmConfig(
        arm_id="dcbox_b16_ub_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="ub",
        dcbox_far_boxes=128,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b16_mid_int8": ArmConfig(
        arm_id="dcbox_b16_mid_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="mid",
        dcbox_far_boxes=128,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_union_int8": ArmConfig(
        arm_id="dcbox_b32_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=64,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_ub_int8": ArmConfig(
        arm_id="dcbox_b32_ub_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="ub",
        dcbox_far_boxes=64,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_mid_int8": ArmConfig(
        arm_id="dcbox_b32_mid_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="mid",
        dcbox_far_boxes=64,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b16_union_bf16": ArmConfig(
        arm_id="dcbox_b16_union_bf16",
        kind="dcbox",
        kv_format="bf16",
        dcbox_tokens=16,
        dcbox_mode="union",
        dcbox_far_boxes=128,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_union_bf16": ArmConfig(
        arm_id="dcbox_b32_union_bf16",
        kind="dcbox",
        kv_format="bf16",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=64,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_k192_union_int8": ArmConfig(
        arm_id="dcbox_b32_k192_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=192,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_k256_union_int8": ArmConfig(
        arm_id="dcbox_b32_k256_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=256,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b16_k256_union_int8": ArmConfig(
        arm_id="dcbox_b16_k256_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="union",
        dcbox_far_boxes=256,
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_kscale192_union_int8": ArmConfig(
        arm_id="dcbox_b32_kscale192_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=192,
        dcbox_far_boxes_by_context=((131_072, 64),),
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_b32_kscale256_union_int8": ArmConfig(
        arm_id="dcbox_b32_kscale256_union_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="union",
        dcbox_far_boxes=256,
        dcbox_far_boxes_by_context=((131_072, 64),),
        spill_always=True,
        is_screenable_candidate=True,
    ),
    "dcbox_shuffled_b32_k192_int8": ArmConfig(
        arm_id="dcbox_shuffled_b32_k192_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="shuffled",
        dcbox_far_boxes=192,
        spill_always=True,
        is_control=True,
    ),
    "dcbox_shuffled_b32_k256_int8": ArmConfig(
        arm_id="dcbox_shuffled_b32_k256_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="shuffled",
        dcbox_far_boxes=256,
        spill_always=True,
        is_control=True,
    ),
    "dcbox_shuffled_b16_k256_int8": ArmConfig(
        arm_id="dcbox_shuffled_b16_k256_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=16,
        dcbox_mode="shuffled",
        dcbox_far_boxes=256,
        spill_always=True,
        is_control=True,
    ),
    "dcbox_shuffled_b32_kscale192_int8": ArmConfig(
        arm_id="dcbox_shuffled_b32_kscale192_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="shuffled",
        dcbox_far_boxes=192,
        dcbox_far_boxes_by_context=((131_072, 64),),
        spill_always=True,
        is_control=True,
    ),
    "dcbox_shuffled_b32_kscale256_int8": ArmConfig(
        arm_id="dcbox_shuffled_b32_kscale256_int8",
        kind="dcbox",
        kv_format="int8",
        dcbox_tokens=32,
        dcbox_mode="shuffled",
        dcbox_far_boxes=256,
        dcbox_far_boxes_by_context=((131_072, 64),),
        spill_always=True,
        is_control=True,
    ),
}

SCREENABLE_DEV_ARMS = tuple(
    arm_id for arm_id, cfg in ARM_CONFIGS.items() if cfg.is_screenable_candidate
)
SHUFFLED_CONTROL_ARMS = tuple(
    arm_id
    for arm_id, cfg in ARM_CONFIGS.items()
    if cfg.is_control and cfg.dcbox_mode == "shuffled"
)
# Controls with full 128K/256K spilled prefixes whose facts are hot/dense-resident or absent:
# exempt from cold block_cache reads/hits, but MUST still record spill/index residency & request conversion.
SATURATION_NO_COLD_READ_CONTROLS = frozenset(
    {
        "hot_positive_control",
        "hot_tail",
        "dense_resident_control",
        "dense_resident",
        "negative_absent",
    }
)
# Short 31-token control that never reaches the spill threshold: exempt from both cold reads and spill residency.
SATURATION_SHORT_NO_SPILL_CONTROLS = frozenset({"no_context"})
SATURATION_RESIDENT_OR_EMPTY_CONTROLS = (
    SATURATION_NO_COLD_READ_CONTROLS | SATURATION_SHORT_NO_SPILL_CONTROLS
)

# Portable cryptographic content pins enforced across Dev receipt & baseline oracle cache reuse.
# Deliberately excludes mtime_ns- and host-path-sensitive `local_model_json_sha256` because
# `portable_config_sha256` already hashes `config.json` + canonicalized `model.json` (all content
# digests, sizes, reasoning/format metadata, stripped only of `mtime_ns` and host `path`), matching
# `REQUIRED_PINNED_ARTIFACT_KEYS` and `verify_on_disk_artifacts`.
REUSE_ARTIFACT_PIN_KEYS = (
    "expected_build_id",
    "binary_sha256",
    "metallib_sha256",
    "model_sha256",
    "draft_sha256",
    "assistant_model_sha256",
    "assistant_config_sha256",
    "tokenizer_sha256",
    "portable_config_sha256",
)
ORACLE_CACHE_REQUIRED_PIN_PAIRS = (
    ("stock_binary_sha256", "binary_sha256"),
    ("metallib_sha256", "metallib_sha256"),
    ("model_sha256", "model_sha256"),
    ("draft_sha256", "draft_sha256"),
    ("tokenizer_sha256", "tokenizer_sha256"),
    ("portable_config_sha256", "portable_config_sha256"),
)
ORACLE_CACHE_OPTIONAL_PIN_PAIRS = (
    ("assistant_model_sha256", "assistant_model_sha256"),
    ("assistant_config_sha256", "assistant_config_sha256"),
)


def saturation_case_max_context(
    context_id: str,
    n_facts: int,
    *,
    diagnostic: bool = False,
    short_diagnostic: bool = False,
) -> int:
    """Shared saturation case total-context sizing helper used across execution, reuse, and evaluation."""
    out_b = saturation_output_budget(int(n_facts), diagnostic=diagnostic)
    base_p = CONTEXT_BUDGETS[str(context_id)][0]
    p_cap = (
        min(base_p, 512)
        if (diagnostic and short_diagnostic)
        else min(base_p, MAX_LOGICAL_TOKENS - out_b)
    )
    return min(MAX_LOGICAL_TOKENS, p_cap + out_b)


def saturation_case_effective_far_boxes(
    arm: ArmConfig,
    *,
    context_id: str,
    n_facts: int,
    diagnostic: bool = False,
    short_diagnostic: bool = False,
) -> int | None:
    """Shared saturation case `effective_dcbox_far_boxes` helper used across execution, reuse, and evaluation."""
    if arm.kind != "dcbox":
        return None
    case_ctx = saturation_case_max_context(
        context_id,
        n_facts,
        diagnostic=diagnostic,
        short_diagnostic=short_diagnostic,
    )
    return arm.effective_dcbox_far_boxes(case_ctx)


def _cell_max_context_from_manifest(
    dev_manifest: dict[str, Any], cell_name: str
) -> int:
    cell = (dev_manifest.get("cells") or {}).get(cell_name) or {}
    tot = cell.get("total_tokens")
    if _is_strict_int(tot) and tot > 0:
        return int(tot)
    pt = cell.get("prompt_tokens")
    ot = cell.get("max_output_tokens")
    if _is_strict_int(pt) and _is_strict_int(ot):
        return int(pt) + int(ot)
    _, ctx_id = parse_cell_key(cell_name)
    b_pt, b_ot = CONTEXT_BUDGETS[ctx_id]
    return int(b_pt) + int(b_ot)


def _validate_dev_shuffled_control_coverage(
    planned_arms: Sequence[str],
    *,
    cell_max_contexts: dict[str, int],
    sat_plan: Sequence[dict[str, Any]],
    diagnostic: bool = False,
) -> list[str]:
    """Verify planned Shuffled controls cover every `(dcbox_tokens, effective_dcbox_far_boxes)` used by planned candidates."""
    cands = [
        aid
        for aid in planned_arms
        if aid in ARM_CONFIGS
        and ARM_CONFIGS[aid].is_screenable_candidate
        and ARM_CONFIGS[aid].kind == "dcbox"
    ]
    shufs = [aid for aid in planned_arms if aid in SHUFFLED_CONTROL_ARMS]
    if not cands:
        return []
    if not shufs:
        return [
            "MISSING_REQUIRED_CONTROLS: confirmatory Dev manifest has planned DC-Box candidates but zero Shuffled controls"
        ]
    short_diag = bool(
        diagnostic and max((int(it["n_facts"]) for it in sat_plan), default=0) <= 16
    )
    covered_oracle: set[tuple[str, int | None, int | None]] = set()
    covered_sat: set[tuple[str, int | None, int | None]] = set()
    for ctrl_id in shufs:
        ctrl = ARM_CONFIGS[ctrl_id]
        for ck, mctx in cell_max_contexts.items():
            covered_oracle.add(
                (ck, ctrl.dcbox_tokens, ctrl.effective_dcbox_far_boxes(mctx))
            )
        for item in sat_plan:
            if str(item["control_kind"]) != "cold_saturation":
                continue
            cid = str(item["case_id"])
            eff_k = saturation_case_effective_far_boxes(
                ctrl,
                context_id=str(item["context_id"]),
                n_facts=int(item["n_facts"]),
                diagnostic=diagnostic,
                short_diagnostic=short_diag,
            )
            covered_sat.add((cid, ctrl.dcbox_tokens, eff_k))

    errors: list[str] = []
    for cand_id in cands:
        cand = ARM_CONFIGS[cand_id]
        missing_oracle: list[str] = []
        for ck, mctx in sorted(cell_max_contexts.items()):
            eff_k = cand.effective_dcbox_far_boxes(mctx)
            if (ck, cand.dcbox_tokens, eff_k) not in covered_oracle:
                missing_oracle.append(f"{ck}(B={cand.dcbox_tokens},K={eff_k})")
        missing_sat_bk: set[tuple[int | None, int | None]] = set()
        for item in sat_plan:
            if str(item["control_kind"]) != "cold_saturation":
                continue
            cid = str(item["case_id"])
            eff_k = saturation_case_effective_far_boxes(
                cand,
                context_id=str(item["context_id"]),
                n_facts=int(item["n_facts"]),
                diagnostic=diagnostic,
                short_diagnostic=short_diag,
            )
            if (cid, cand.dcbox_tokens, eff_k) not in covered_sat:
                missing_sat_bk.add((cand.dcbox_tokens, eff_k))
        if missing_oracle or missing_sat_bk:
            parts: list[str] = []
            if missing_oracle:
                parts.append("oracle cells " + ", ".join(missing_oracle[:4]))
            if missing_sat_bk:
                bk_str = ", ".join(f"(B={b},K={k})" for b, k in sorted(missing_sat_bk))
                parts.append(f"cold saturation {bk_str}")
            errors.append(
                f"MISSING_REQUIRED_CONTROLS: candidate {cand_id!r} lacks exact matched Shuffled control for "
                + " and ".join(parts)
            )
    return errors


class ConflictPreflightError(RuntimeError):
    """Raised when preflight detects an already-running Splash server."""


class MonitorDrainError(RuntimeError):
    """Raised when the background environment monitor thread fails to drain."""


class HoldoutAlreadyConsumedError(RuntimeError):
    """Raised when a confirmatory Holdout cell reservation already exists on disk."""


class HoldoutRecoveryMismatchError(RuntimeError):
    """Raised when --resume-reservation disagrees with canonical lock directory, checkpoint, or receipts."""


class ArtifactVerificationError(RuntimeError):
    """Raised when required artifact pins are missing or disagree with on-disk/runtime state."""


class DevLockVerificationError(RuntimeError):
    """Raised when dev_lock.json fails cryptographic or Dev-receipt verification."""


# ---------------------------------------------------------------------------
# Strict JSON typing & identifier helpers
# ---------------------------------------------------------------------------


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


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant forbidden: {token!r}")


def load_strict_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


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


def _is_full_commit_sha(value: Any) -> bool:
    return isinstance(value, str) and HEX40_RE.fullmatch(value) is not None


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and HEX64_RE.fullmatch(value) is not None


def _is_valid_build_id(value: Any) -> bool:
    return isinstance(value, str) and BUILD_ID_RE.fullmatch(value) is not None


def git_commit_exists(repo_root: Path, commit: str) -> bool:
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
    if not _is_full_commit_sha(commit):
        raise ValueError(f"commit must be a full 40-hex SHA, got {commit!r}")
    if not git_commit_exists(repo_root, commit):
        raise LookupError(f"git commit {commit} is not present in {repo_root}")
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

    for name, value in sorted(BUILD_ID_CONSTANTS.items()):
        _rec(b"constant\0", name.encode(), value.encode())
    for rel in selected:
        blob = subprocess.check_output(
            ["git", "-C", str(repo_root), "show", f"{commit}:{rel}"]
        )
        _rec(b"file\0", rel.encode(), blob)
    return "src-" + hasher.hexdigest()


def extract_embedded_build_id(binary: Path) -> str:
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
    """Exact pure post-first-emit decode throughput matching server/metrics.py."""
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
    return float(completion_tokens - first_emit_tokens) / (
        float(decode_micros) / 1_000_000.0
    )


def bonferroni_alpha(m_hypotheses: int) -> float:
    if not _is_strict_int(m_hypotheses) or m_hypotheses < 1:
        raise ValueError(f"m_hypotheses must be a positive int, got {m_hypotheses!r}")
    return ALPHA_FAMILY / float(m_hypotheses)


def normalized_text_sha256(text: str) -> str:
    """SHA-256 of whitespace-normalized prompt text for content-hash split disjointness."""
    norm = " ".join(text.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def tokens_sha256(tokens: Sequence[int]) -> str:
    buf = array.array("I", tokens)
    if sys.byteorder != "little":
        buf.byteswap()
    return hashlib.sha256(buf.tobytes()).hexdigest()


def canonical_json_sha256(
    payload: dict[str, Any], *, exclude_keys: Sequence[str] = ()
) -> str:
    excluded = set(exclude_keys)
    stripped = {k: v for k, v in payload.items() if k not in excluded}
    raw = json.dumps(
        stripped, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_manifest_sha256(manifest: dict[str, Any]) -> str:
    return canonical_json_sha256(manifest, exclude_keys=("manifest_sha256",))


def redact_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def validate_workload_budget(
    prompt_tokens: int,
    max_output_tokens: int,
    *,
    context_id: str | None = None,
    diagnostic: bool = False,
) -> None:
    if not _is_strict_int(prompt_tokens) or not _is_strict_int(max_output_tokens):
        raise ValueError("prompt_tokens and max_output_tokens must be strict integers")
    if prompt_tokens <= 0 or max_output_tokens <= 0:
        raise ValueError(
            f"prompt_tokens ({prompt_tokens}) and max_output_tokens ({max_output_tokens}) must be positive"
        )
    if prompt_tokens + max_output_tokens > MAX_LOGICAL_TOKENS:
        raise ValueError(
            f"logical budget {prompt_tokens} + {max_output_tokens} = "
            f"{prompt_tokens + max_output_tokens} exceeds {MAX_LOGICAL_TOKENS}"
        )
    if (
        not diagnostic
        and context_id is not None
        and context_id in CONTEXT_PROMPT_BOUNDS
    ):
        lo, hi = CONTEXT_PROMPT_BOUNDS[context_id]
        if not (lo <= prompt_tokens <= hi):
            raise ValueError(
                f"confirmatory context {context_id!r} requires prompt_tokens in [{lo}, {hi}], "
                f"got {prompt_tokens}"
            )


# ---------------------------------------------------------------------------
# Portable cross-Mac artifact hashing & mandatory verification
# ---------------------------------------------------------------------------


def detect_hardware_model() -> str:
    try:
        res = subprocess.run(
            ["sysctl", "-n", "hw.model"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_path_or_dir(path: Path, *, suffixes: tuple[str, ...] | None = None) -> str:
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
    if src_val.get("revision") is not None:
        return False
    repo = src_val.get("repo")
    if not isinstance(repo, str) or not repo:
        return False
    return repo.startswith(("/", "~", "./", "../")) or "/" in repo


def _canonicalize_portable_model_json(raw_model_json: dict[str, Any]) -> dict[str, Any]:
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
    machine_id: str | None = None,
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
    resolved_machine = machine_id or detect_hardware_model()
    result: dict[str, Any] = {
        "machine_id": resolved_machine,
        "expected_build_id": extract_embedded_build_id(bin_path),
        "binary_sha256": sha256_file(bin_path),
        "metallib_sha256": sha256_file(meta_path),
        "model_sha256": sha256_path_or_dir(target_dir),
        "draft_sha256": sha256_path_or_dir(draft_dir),
        "tokenizer_sha256": sha256_path_or_dir(tok_path),
        "portable_config_sha256": portable_cfg_sha,
        "local_model_json_sha256": local_model_json_sha,
    }
    draft_weights = draft_dir / "model.safetensors"
    draft_cfg = draft_dir / "config.json"
    if draft_weights.is_file():
        result["assistant_model_sha256"] = sha256_file(draft_weights)
    if draft_cfg.is_file():
        result["assistant_config_sha256"] = sha256_file(draft_cfg)
    return result


def required_baseline_arm_id(arm_id: str) -> str:
    """Return the matched Stock Resident baseline arm for any Track-2 candidate arm."""
    if arm_id not in ARM_CONFIGS:
        raise ValueError(f"unknown arm_id: {arm_id!r}")
    cfg = ARM_CONFIGS[arm_id]
    if cfg.is_stock:
        return arm_id
    if cfg.kv_format == "bf16":
        return "stock_resident_bf16"
    if cfg.kv_format == "q4_gs32_zpf16":
        return "stock_resident_q4"
    return "stock_resident_int8"


def expand_planned_arms_with_baselines(arms: Sequence[str]) -> tuple[str, ...]:
    """Ensure every planned candidate arm has its matched Stock Resident baseline pinned."""
    ordered: list[str] = []
    for aid in arms:
        if aid not in ARM_CONFIGS:
            raise ValueError(f"unknown arm_id: {aid!r}")
        base_id = required_baseline_arm_id(aid)
        if base_id not in ordered:
            ordered.append(base_id)
        if aid not in ordered:
            ordered.append(aid)
    return tuple(ordered)


def append_fsync_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one strict JSON line and fsync immediately for crash-safe incremental persistence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_manifest_arm_artifacts(
    manifest: dict[str, Any], required_arms: Sequence[str]
) -> list[str]:
    """Fail-closed check that every planned arm AND its matched baseline has complete artifact pins."""
    errors: list[str] = []
    expanded = expand_planned_arms_with_baselines(required_arms)
    arm_artifacts = manifest.get("arm_artifacts")
    if not isinstance(arm_artifacts, dict) or not arm_artifacts:
        return ["manifest missing non-empty arm_artifacts dictionary"]
    for arm_id in expanded:
        if arm_id not in arm_artifacts or not isinstance(arm_artifacts[arm_id], dict):
            errors.append(f"manifest missing arm_artifacts entry for {arm_id!r}")
            continue
        entry = arm_artifacts[arm_id]
        for key in REQUIRED_PINNED_ARTIFACT_KEYS:
            val = entry.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"arm_artifacts[{arm_id!r}].{key} is missing or empty")
                continue
            if key == "expected_build_id" and not _is_valid_build_id(val):
                errors.append(
                    f"arm_artifacts[{arm_id!r}].expected_build_id invalid: {val!r}"
                )
            elif key.endswith("_sha256") and not _is_hex64(val):
                errors.append(f"arm_artifacts[{arm_id!r}].{key} is not 64-hex: {val!r}")
    return errors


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
    """Recompute observed digests from disk and verify fail-closed against manifest pins."""
    if arm_id not in ARM_CONFIGS:
        raise ArtifactVerificationError(f"unknown Track-2 arm: {arm_id!r}")
    pin_errors = validate_manifest_arm_artifacts(manifest, (arm_id,))
    if pin_errors:
        raise ArtifactVerificationError("; ".join(pin_errors))

    cfg = ARM_CONFIGS[arm_id]
    machine = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    if expected_machine_id is not None and machine != expected_machine_id:
        raise ArtifactVerificationError(
            f"hardware model {machine!r} != expected {expected_machine_id!r}"
        )

    actual = compute_arm_artifact_digests(
        binary,
        model_root,
        machine_id=machine,
        metallib_path=metallib_path,
        tokenizer_path=tokenizer_path,
    )
    pinned = manifest["arm_artifacts"][arm_id]

    manifest_bid = (
        manifest.get("stock_build_id")
        if cfg.is_stock
        else manifest.get("candidate_build_id")
    )
    if manifest_bid is not None and actual["expected_build_id"] != manifest_bid:
        raise ArtifactVerificationError(
            f"embedded build_id {actual['expected_build_id']!r} != manifest {manifest_bid!r} for {arm_id!r}"
        )
    if actual["expected_build_id"] != pinned["expected_build_id"]:
        raise ArtifactVerificationError(
            f"embedded build_id {actual['expected_build_id']!r} != pinned {pinned['expected_build_id']!r}"
        )
    for key in ARTIFACT_DIGEST_KEYS:
        if pinned[key] != actual[key]:
            raise ArtifactVerificationError(
                f"artifact digest mismatch for {arm_id}.{key}: "
                f"pinned={pinned[key]!r}, actual={actual[key]!r}"
            )
    # Keep expected_artifacts and observed_artifacts cleanly separated.
    return {
        "arm_id": arm_id,
        "expected_artifacts": dict(pinned),
        "observed_artifacts": {
            "machine_id": machine,
            "embedded_build_id_observed": actual["expected_build_id"],
            "runtime_build_id_observed": None,
            **{k: actual[k] for k in ARTIFACT_DIGEST_KEYS},
            "local_model_json_sha256": actual["local_model_json_sha256"],
        },
    }


# ---------------------------------------------------------------------------
# Frozen real-corpus indexing, disjoint Dev/Holdout planning & generators
# ---------------------------------------------------------------------------


def plan_tetrad_orders(count: int, seed: int) -> list[str]:
    if not _is_strict_int(count) or count < 1:
        raise ValueError("tetrad count must be a positive integer")
    rng = random.Random(seed)
    half = count // 2
    orders = ["ABBA"] * half + ["BAAB"] * (count - half)
    rng.shuffle(orders)
    return orders


def synthetic_prompt_tokens(
    prompt_tokens: int, seed: int, vocab_size: int = MUSE_VOCAB_SIZE
) -> list[int]:
    """Deterministic diagnostic-only token vector (excluded from confirmatory runs)."""
    rng = random.Random(seed)
    hi = max(256, min(vocab_size - 64, 128_000))
    return [rng.randrange(128, hi) for _ in range(prompt_tokens)]


@dataclasses.dataclass(frozen=True)
class RealCorpusDocument:
    document_id: str
    context_id: str
    tokens: tuple[int, ...]
    tokens_sha256: str
    prompt_text_sha256: str = ""
    source_path: str = ""


def load_real_corpus_jsonl(
    corpus_path: Path,
    *,
    expected_context_id: str | None = None,
    min_tokens: int = 1,
    vocab_size: int = MUSE_VOCAB_SIZE,
) -> list[RealCorpusDocument]:
    """Load frozen real-corpus tokenized documents from JSONL (`document_id`, `context_id`, `tokens`)."""
    docs: list[RealCorpusDocument] = []
    seen_ids: set[str] = set()
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped, parse_constant=_reject_json_constant)
            if not isinstance(item, dict):
                raise ValueError(f"{corpus_path}:{line_no}: expected JSON object")
            doc_id = _require_str(item, "document_id")
            assert doc_id is not None
            if not doc_id or doc_id in seen_ids:
                raise ValueError(
                    f"{corpus_path}:{line_no}: invalid/duplicate document_id {doc_id!r}"
                )
            ctx = str(item.get("context_id") or expected_context_id or "")
            if expected_context_id is not None and ctx != expected_context_id:
                continue
            raw_tokens = item.get("tokens")
            if not isinstance(raw_tokens, list) or len(raw_tokens) < min_tokens:
                raise ValueError(
                    f"{corpus_path}:{line_no}: tokens must be a list of >= {min_tokens} ints"
                )
            tok_list: list[int] = []
            for t in raw_tokens:
                if not _is_strict_int(t) or not (0 <= t < vocab_size):
                    raise ValueError(
                        f"{corpus_path}:{line_no}: token {t!r} out of [0, {vocab_size})"
                    )
                tok_list.append(t)
            tsha = tokens_sha256(tok_list)
            declared_sha = item.get("tokens_sha256")
            if declared_sha is not None and declared_sha != tsha:
                raise ValueError(
                    f"{corpus_path}:{line_no}: tokens_sha256 mismatch ({declared_sha} != {tsha})"
                )
            prompt_text = item.get("prompt_text")
            if isinstance(prompt_text, str) and prompt_text.strip():
                text_sha = normalized_text_sha256(prompt_text)
            else:
                text_sha = str(item.get("prompt_text_sha256") or tsha)
            seen_ids.add(doc_id)
            docs.append(
                RealCorpusDocument(
                    document_id=doc_id,
                    context_id=ctx,
                    tokens=tuple(tok_list),
                    tokens_sha256=tsha,
                    prompt_text_sha256=text_sha,
                    source_path=str(item.get("source_path", "")),
                )
            )
    return docs


def build_frozen_split_manifest(
    *,
    split: str,
    machines: Sequence[str],
    contexts: Sequence[str],
    seed: int,
    workload_source: str = "real_corpus",
    corpus_by_context: dict[str, Sequence[RealCorpusDocument]] | None = None,
    workloads_per_cell: int | None = None,
    arm_artifacts: dict[str, dict[str, Any]] | None = None,
    planned_arms: Sequence[str] | None = None,
    dev_manifest_sha256: str | None = None,
    include_512k_oracle: bool = False,
    diagnostic: bool = False,
    stock_commit: str = STOCK_BASE_COMMIT,
    candidate_commit: str = CANDIDATE_PHASE2B_COMMIT,
    stock_build_id: str = STOCK_9B9C018A_BUILD_ID,
    candidate_build_id: str = CANDIDATE_PHASE2B_BUILD_ID,
    prompt_tokens_override: dict[str, tuple[int, int]] | None = None,
    holdout_assets: dict[str, Any] | None = None,
    saturation_context_id: str = "128k",
    saturation_contexts: Sequence[str] | None = None,
    dcbox_indexer_binary_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a SHA-256-pinned Development (`12`/cell) or Holdout (`>= 24`/cell) manifest with artifact pins."""
    if split not in ("dev", "holdout"):
        raise ValueError(f"split must be 'dev' or 'holdout', got {split!r}")
    if workload_source not in WORKLOAD_SOURCES:
        raise ValueError(f"invalid workload_source: {workload_source!r}")
    if not _is_full_commit_sha(stock_commit) or not _is_full_commit_sha(
        candidate_commit
    ):
        raise ValueError("stock_commit and candidate_commit must be full 40-hex SHAs")
    if not _is_valid_build_id(stock_build_id) or not _is_valid_build_id(
        candidate_build_id
    ):
        raise ValueError("stock_build_id and candidate_build_id must be src-<64hex>")

    default_n = DEV_WORKLOADS_PER_CELL if split == "dev" else HOLDOUT_MIN_TETRADS
    n_per_cell = default_n if workloads_per_cell is None else workloads_per_cell
    if not _is_strict_int(n_per_cell) or n_per_cell < 1:
        raise ValueError("workloads_per_cell must be a positive integer")

    raw_planned = (
        planned_arms
        if planned_arms is not None
        else (
            (*SCREENABLE_DEV_ARMS, *SHUFFLED_CONTROL_ARMS)
            if split == "dev"
            else tuple(SCREENABLE_DEV_ARMS)
        )
    )
    required_arms = expand_planned_arms_with_baselines(raw_planned)
    if not diagnostic:
        if arm_artifacts is None:
            raise ArtifactVerificationError(
                "confirmatory manifest requires complete arm_artifacts pins"
            )
        pin_errs = validate_manifest_arm_artifacts(
            {"arm_artifacts": arm_artifacts}, required_arms
        )
        if pin_errs:
            raise ArtifactVerificationError("; ".join(pin_errs))
        if split == "dev" and not _is_hex64(dcbox_indexer_binary_sha256):
            raise ArtifactVerificationError(
                "confirmatory Dev manifest requires valid non-empty 64-hex dcbox_indexer_binary_sha256"
            )
    if dcbox_indexer_binary_sha256 is not None and not _is_hex64(
        dcbox_indexer_binary_sha256
    ):
        raise ArtifactVerificationError(
            f"dcbox_indexer_binary_sha256 must be 64-hex lowercase sha256, got {dcbox_indexer_binary_sha256!r}"
        )

    confirmatory_eligible = (
        split == "holdout"
        and not diagnostic
        and workload_source == "real_corpus"
        and n_per_cell >= HOLDOUT_MIN_TETRADS
        and arm_artifacts is not None
    )

    m_hypotheses = 5 if include_512k_oracle else 4
    cells: dict[str, dict[str, Any]] = {}
    for machine in machines:
        machine_contexts = list(contexts)
        if (
            include_512k_oracle
            and machine == MAX_MACHINE_ID
            and "512k" not in machine_contexts
        ):
            machine_contexts.append("512k")
        for ctx in machine_contexts:
            if ctx not in CONTEXT_BUDGETS:
                raise ValueError(f"unknown context_id: {ctx!r}")
            if prompt_tokens_override and ctx in prompt_tokens_override:
                pt, ot = prompt_tokens_override[ctx]
            else:
                pt, ot = CONTEXT_BUDGETS[ctx]
            validate_workload_budget(pt, ot, context_id=ctx, diagnostic=diagnostic)
            ck = cell_key(machine, ctx)
            orders = plan_tetrad_orders(
                n_per_cell,
                seed + int(hashlib.sha256(ck.encode("utf-8")).hexdigest()[:8], 16),
            )
            workloads: list[dict[str, Any]] = []
            seen_doc_ids: set[str] = set()
            seen_tok_hashes: set[str] = set()
            seen_text_hashes: set[str] = set()
            if workload_source == "real_corpus":
                docs = list((corpus_by_context or {}).get(ctx, ()))
                if len(docs) < n_per_cell:
                    raise ValueError(
                        f"real_corpus for context {ctx!r} has {len(docs)} documents, "
                        f"need at least {n_per_cell}"
                    )
                for idx in range(n_per_cell):
                    doc = docs[idx]
                    sliced = doc.tokens[:pt]
                    if len(sliced) != pt:
                        raise ValueError(
                            f"document {doc.document_id!r} has {len(doc.tokens)} tokens < {pt}"
                        )
                    tsha = tokens_sha256(sliced)
                    first_page_sha = tokens_sha256(sliced[:KV_PAGE_TOKENS])
                    text_sha = doc.prompt_text_sha256 or tsha
                    if (
                        doc.document_id in seen_doc_ids
                        or tsha in seen_tok_hashes
                        or text_sha in seen_text_hashes
                    ):
                        raise ValueError(
                            f"duplicate document/content hash in cell {ck}: {doc.document_id!r}"
                        )
                    seen_doc_ids.add(doc.document_id)
                    seen_tok_hashes.add(tsha)
                    seen_text_hashes.add(text_sha)
                    workloads.append(
                        {
                            "workload_id": f"{split}_{machine}_{ctx}_{idx:03d}",
                            "document_id": doc.document_id,
                            "order": orders[idx],
                            "prompt_tokens": pt,
                            "max_output_tokens": ot,
                            "tokens_sha256": tsha,
                            "first_page_sha256": first_page_sha,
                            "prompt_text_sha256": text_sha,
                        }
                    )
            else:
                for idx in range(n_per_cell):
                    tok_seed = seed * 100_003 + int(
                        hashlib.sha256(f"{ck}:{idx}".encode("utf-8")).hexdigest()[:8],
                        16,
                    )
                    toks = synthetic_prompt_tokens(pt, tok_seed)
                    tsha = tokens_sha256(toks)
                    first_page_sha = tokens_sha256(toks[:KV_PAGE_TOKENS])
                    workloads.append(
                        {
                            "workload_id": f"{split}_{machine}_{ctx}_{idx:03d}",
                            "document_id": f"synth_{split}_{ctx}_{idx:03d}",
                            "order": orders[idx],
                            "prompt_tokens": pt,
                            "max_output_tokens": ot,
                            "seed": tok_seed,
                            "tokens_sha256": tsha,
                            "first_page_sha256": first_page_sha,
                            "prompt_text_sha256": tsha,
                        }
                    )
            cells[ck] = {
                "machine_id": machine,
                "context_id": ctx,
                "prompt_tokens": pt,
                "max_output_tokens": ot,
                "total_tokens": pt + ot,
                "workloads": workloads,
            }

    if saturation_contexts is not None:
        resolved_sat_contexts = tuple(saturation_contexts)
    elif diagnostic:
        resolved_sat_contexts = (saturation_context_id,)
    elif split == "holdout":
        resolved_sat_contexts = SATURATION_HOLDOUT_CONTEXTS
    else:
        present = tuple(c for c in SATURATION_DEV_CONTEXTS if c in contexts)
        resolved_sat_contexts = present if present else (saturation_context_id,)

    sat_plan = build_multi_context_saturation_plan(
        contexts=resolved_sat_contexts, seed=seed
    )
    if split == "dev" and not diagnostic:
        cell_max_ctxs = {ck: int(c["total_tokens"]) for ck, c in cells.items()}
        shuf_cov_errs = _validate_dev_shuffled_control_coverage(
            required_arms,
            cell_max_contexts=cell_max_ctxs,
            sat_plan=sat_plan,
            diagnostic=False,
        )
        if shuf_cov_errs:
            raise ValueError("; ".join(shuf_cov_errs))
    sat_case_ids = [str(s["case_id"]) for s in sat_plan]
    manifest: dict[str, Any] = {
        "schema_version": 3,
        "track": "track2_muse_dcbox_r0",
        "split": split,
        "diagnostic": bool(diagnostic),
        "confirmatory_eligible": confirmatory_eligible,
        "workload_source": workload_source,
        "seed": seed,
        "stock_commit": stock_commit,
        "candidate_commit": candidate_commit,
        "stock_build_id": stock_build_id,
        "candidate_build_id": candidate_build_id,
        "dcbox_indexer_binary_sha256": dcbox_indexer_binary_sha256,
        "planned_arms": list(required_arms),
        "arm_artifacts": dict(arm_artifacts or {}),
        "dev_manifest_sha256": dev_manifest_sha256,
        "m_hypotheses": m_hypotheses,
        "bonferroni_alpha": bonferroni_alpha(m_hypotheses),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "quietness_policy_version": QUIETNESS_POLICY_VERSION,
        "saturation_grid": {
            "contexts": list(resolved_sat_contexts),
            "context_id": resolved_sat_contexts[0],
            "n_cold_values": list(SATURATION_N_COLD),
            "n_hot_values": list(SATURATION_N_HOT),
            "n_dense_values": list(SATURATION_N_DENSE),
            "case_ids": sat_case_ids,
        },
        "holdout_assets": dict(holdout_assets) if holdout_assets is not None else {},
        "cells": cells,
    }
    manifest["manifest_sha256"] = canonical_manifest_sha256(manifest)
    return manifest


def validate_disjoint_manifests(
    dev_manifest: dict[str, Any], holdout_manifest: dict[str, Any]
) -> list[str]:
    """Verify 100% content-hash & ID disjointness between Dev and Holdout manifests."""
    errors: list[str] = []
    if dev_manifest.get("split") != "dev":
        errors.append("dev_manifest.split must be 'dev'")
    if holdout_manifest.get("split") != "holdout":
        errors.append("holdout_manifest.split must be 'holdout'")
    for label, m in (("dev", dev_manifest), ("holdout", holdout_manifest)):
        expected = canonical_manifest_sha256(m)
        if m.get("manifest_sha256") != expected:
            errors.append(f"{label} manifest_sha256 mismatch")

    dev_docs: set[str] = set()
    dev_tok_hashes: set[str] = set()
    dev_text_hashes: set[str] = set()
    dev_first_pages: set[str] = set()
    for cell in dev_manifest.get("cells", {}).values():
        for w in cell.get("workloads", []):
            dev_docs.add(str(w.get("document_id", "")))
            dev_tok_hashes.add(str(w.get("tokens_sha256", "")))
            text_sha = str(w.get("prompt_text_sha256") or w.get("tokens_sha256", ""))
            dev_text_hashes.add(text_sha)
            fp = str(w.get("first_page_sha256", ""))
            if fp:
                dev_first_pages.add(fp)

    for ck, cell in holdout_manifest.get("cells", {}).items():
        for w in cell.get("workloads", []):
            doc_id = str(w.get("document_id", ""))
            tsha = str(w.get("tokens_sha256", ""))
            text_sha = str(w.get("prompt_text_sha256") or tsha)
            fp = str(w.get("first_page_sha256", ""))
            if doc_id in dev_docs:
                errors.append(f"holdout cell {ck} reuses Dev document_id {doc_id!r}")
            if tsha in dev_tok_hashes:
                errors.append(f"holdout cell {ck} reuses Dev tokens_sha256 {tsha!r}")
            if text_sha in dev_text_hashes:
                errors.append(
                    f"holdout cell {ck} reuses Dev prompt_text_sha256 {text_sha!r}"
                )
            if fp and fp in dev_first_pages:
                errors.append(
                    f"holdout cell {ck} reuses Dev first_page_sha256 {fp[:12]!r} "
                    f"(cross-split prefix contamination)"
                )
    return errors


def validate_no_cross_cell_prefix_sharing(manifest: dict[str, Any]) -> list[str]:
    """Verify documents across different context lengths do not share first-page 32-token prefixes."""
    errors: list[str] = []
    seen_prefix_by_ctx: dict[str, str] = {}
    for ck, cell in manifest.get("cells", {}).items():
        _, ctx_id = parse_cell_key(ck)
        for w in cell.get("workloads", []):
            fp = str(w.get("first_page_sha256", ""))
            if not fp:
                continue
            prev_ctx = seen_prefix_by_ctx.get(fp)
            if prev_ctx is not None and prev_ctx != ctx_id:
                errors.append(
                    f"cross-context first-page prefix reuse between {prev_ctx!r} and {ctx_id!r} "
                    f"(workload {w.get('workload_id')!r}, first_page_sha256={fp[:12]})"
                )
            else:
                seen_prefix_by_ctx[fp] = ctx_id
    return errors


class DeterministicReversibleCodec:
    """Lossless ASCII byte-level token codec for offline tests and tokenizer-free fallback.

    Maps byte `b` (`0..255`) to token ID `token_offset + b` so arbitrary multi-fact
    `[FACT_k: NONCE_k]` strings encode and decode losslessly inside any vocab `>= token_offset + 256`.
    """

    def __init__(
        self, *, token_offset: int = 1_000, vocab_size: int = MUSE_VOCAB_SIZE
    ) -> None:
        if token_offset + 256 > vocab_size:
            token_offset = max(4, vocab_size - 256)
        self.token_offset = token_offset
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        return [self.token_offset + b for b in text.encode("utf-8")]

    def decode(self, tokens: Sequence[int]) -> str:
        raw = bytearray()
        lo = self.token_offset
        hi = lo + 256
        for t in tokens:
            if lo <= int(t) < hi:
                raw.append(int(t) - lo)
        return raw.decode("utf-8", errors="replace")


class AssemblyTextTokenizer:
    """Real tokenizer loader supporting `tokenizer/tokenizer.json` and GGUF metadata (`install.gguf`).

    Silent fallback to `DeterministicReversibleCodec` is FORBIDDEN unless
    `allow_synthetic_tokenizer=True` is explicitly opted into (unit tests / diagnostic only).
    """

    def __init__(
        self,
        model_root: Path | None = None,
        *,
        vocab_size: int = MUSE_VOCAB_SIZE,
        allow_synthetic_tokenizer: bool = False,
    ) -> None:
        self._hf_tok: Any = None
        self._gguf_vocab: list[str] | None = None
        self._gguf_tok_to_id: dict[str, int] | None = None
        self.source: str = ""
        self._codec = (
            DeterministicReversibleCodec(vocab_size=vocab_size)
            if allow_synthetic_tokenizer
            else None
        )
        load_errors: list[str] = []
        if model_root is not None:
            tok_json = model_root / "tokenizer" / "tokenizer.json"
            if tok_json.is_file():
                try:
                    from tokenizers import (
                        Tokenizer as HFTokenizer,  # type: ignore[import-not-found]
                    )

                    loaded = HFTokenizer.from_file(str(tok_json))
                    if loaded.get_vocab_size() >= 256:
                        self._hf_tok = loaded
                        self.source = f"tokenizer_json:{tok_json}"
                except Exception as err:
                    load_errors.append(f"tokenizer.json: {err}")

            if self._hf_tok is None:
                gguf_candidates = sorted(
                    (model_root / "target").glob("*.gguf")
                ) + sorted(model_root.glob("*.gguf"))
                for gguf_path in gguf_candidates:
                    try:
                        from install import gguf as install_gguf

                        meta = install_gguf.Metadata(gguf_path)
                        try:
                            derived = install_gguf.tokenizer_files(meta)
                            raw_tok_json = derived.get("tokenizer/tokenizer.json")
                            if isinstance(raw_tok_json, (bytes, bytearray)):
                                from tokenizers import (
                                    Tokenizer as HFTokenizer,  # type: ignore[import-not-found]
                                )

                                loaded = HFTokenizer.from_str(
                                    raw_tok_json.decode("utf-8")
                                )
                                if loaded.get_vocab_size() >= 256:
                                    self._hf_tok = loaded
                                    self.source = f"gguf_derived:{gguf_path}"
                                    break
                        except Exception:
                            # Direct GGUF vocabulary fallback for minimal/synthetic GGUF headers.
                            raw_tokens = meta.values.get("tokenizer.ggml.tokens")
                            if isinstance(raw_tokens, list) and len(raw_tokens) >= 256:
                                self._gguf_vocab = [str(t) for t in raw_tokens]
                                self._gguf_tok_to_id = {
                                    tok: i for i, tok in enumerate(self._gguf_vocab)
                                }
                                self.source = f"gguf_vocab:{gguf_path}"
                                break
                    except Exception as err:
                        load_errors.append(f"gguf({gguf_path.name}): {err}")

        if self._hf_tok is None and self._gguf_vocab is None and self._codec is None:
            raise RuntimeError(
                "failed to load a real tokenizer from tokenizer/tokenizer.json or target/*.gguf "
                f"(synthetic fallback disabled): {'; '.join(load_errors) or 'no tokenizer files found'}"
            )
        if (
            self._hf_tok is None
            and self._gguf_vocab is None
            and self._codec is not None
        ):
            self.source = "synthetic_reversible_codec"

    def encode(self, text: str) -> list[int]:
        if self._hf_tok is not None:
            return [
                int(t) for t in self._hf_tok.encode(text, add_special_tokens=False).ids
            ]
        if self._gguf_tok_to_id is not None:
            out: list[int] = []
            for b in text.encode("utf-8"):
                ch = chr(b)
                if ch in self._gguf_tok_to_id:
                    out.append(self._gguf_tok_to_id[ch])
                else:
                    hex_key = f"<0x{b:02X}>"
                    if hex_key in self._gguf_tok_to_id:
                        out.append(self._gguf_tok_to_id[hex_key])
                    else:
                        out.append(b % len(self._gguf_tok_to_id))
            return out
        assert self._codec is not None
        return self._codec.encode(text)

    def decode(self, tokens: Sequence[int]) -> str:
        if self._hf_tok is not None:
            return str(
                self._hf_tok.decode([int(t) for t in tokens], skip_special_tokens=True)
            )
        if self._gguf_vocab is not None:
            parts: list[str] = []
            for t in tokens:
                idx = int(t)
                if 0 <= idx < len(self._gguf_vocab):
                    piece = self._gguf_vocab[idx]
                    if (
                        len(piece) == 6
                        and piece.startswith("<0x")
                        and piece.endswith(">")
                    ):
                        parts.append(chr(int(piece[3:5], 16)))
                    else:
                        parts.append(piece)
            return "".join(parts)
        assert self._codec is not None
        return self._codec.decode(tokens)


FACT_NONCE_RE = re.compile(r"FACT_(\d+)\s*:\s*([0-9a-fA-F]{6,16})")


def saturation_output_budget(n_facts: int, *, diagnostic: bool = False) -> int:
    """Output token budget large enough to emit all N planned `[FACT_k: NONCE_k]` records."""
    if diagnostic and n_facts <= 16:
        return max(128, min(SATURATION_MAX_OUTPUT_CAP, 32 * max(1, n_facts)))
    return min(SATURATION_MAX_OUTPUT_CAP, max(512, 16 * max(1, n_facts)))


def saturation_cold_bounds(
    body_budget: int, *, diagnostic: bool = False
) -> tuple[int, int]:
    """Return strict `[cold_lo, cold_hi)` bounds inside spilled cold history (`PageForm::Index`)."""
    if diagnostic and body_budget <= COLD_SPILL_FIRST_SCORED_POS + 4_096:
        lo = max(KV_PAGE_TOKENS * 2, body_budget // 8)
        hi = max(
            lo + KV_PAGE_TOKENS * 4,
            body_budget - max(KV_PAGE_TOKENS * 2, body_budget // 8),
        )
        return lo, min(body_budget, hi)
    lo = COLD_SPILL_FIRST_SCORED_POS
    hi = body_budget - 2_048
    if hi <= lo + KV_PAGE_TOKENS * 8:
        raise ValueError(
            f"body_budget={body_budget} too small for strict cold span [{lo}, {hi})"
        )
    return lo, hi


def build_saturation_prompt_tokens(
    item: dict[str, Any],
    *,
    tokenizer: Any,
    target_prompt_tokens: int,
    haystack_text: str | None = None,
    diagnostic: bool = False,
) -> tuple[list[int], dict[str, str], dict[str, Any]]:
    """Build real saturation prompt tokens with post-tokenization verified cold/hot fact placement."""
    control_kind = str(item["control_kind"])
    placement = str(item.get("placement", "dispersed"))
    facts: list[dict[str, Any]] = list(item.get("facts", []))
    question_text = (
        "\nQuestion: List every [FACT_k: NONCE] record appearing in the text above, "
        "one per line, preserving exact hex nonces.\nAnswer:\n"
    )
    question_toks = tokenizer.encode(question_text)
    if control_kind == "no_context":
        return (
            list(question_toks),
            {},
            {
                "actual_fact_offsets": [],
                "distinct_pages": 0,
                "actual_span_tokens": 0,
                "cold_lo": 0,
                "cold_hi": 0,
            },
        )

    filler_unit = (
        haystack_text
        if haystack_text
        else (
            "The archive catalog records regional telemetry, geological survey notes, "
            "and seasonal hydrology measurements across mountain watersheds. "
        )
    )
    filler_toks = tokenizer.encode(filler_unit)
    if not filler_toks:
        raise ValueError("tokenizer produced empty filler token sequence")

    body_budget = max(
        len(question_toks) + 64, target_prompt_tokens - len(question_toks)
    )
    cold_lo, cold_hi = saturation_cold_bounds(body_budget, diagnostic=diagnostic)
    expected_map: dict[str, str] = {}
    encoded_facts: list[tuple[int, list[int]]] = []
    for idx, f in enumerate(facts):
        nonce = str(f["nonce"]).lower()
        key = f"FACT_{idx:04d}"
        expected_map[key] = nonce
        rec_toks = tokenizer.encode(f" [{key}: {nonce}] ")
        encoded_facts.append((idx, rec_toks))

    max_rec_len = max((len(r) for _, r in encoded_facts), default=1)
    n_facts = len(encoded_facts)
    planted_records: list[tuple[int, list[int]]] = []

    if control_kind in ("dense_resident_control", "dense_resident") and n_facts > 0:
        # Plant all facts strictly inside the always-resident dense sink [64, 2_048)
        # while the prompt body stays padded to full body_budget so cold spilling is active.
        dense_lo = DENSE_SINK_LO_TOKEN if not diagnostic or body_budget >= 2_048 else 8
        dense_hi = min(DENSE_SINK_HI_TOKEN, body_budget - max_rec_len)
        avail_dense = max(1, dense_hi - dense_lo - max_rec_len)
        stride = max(max_rec_len, avail_dense // max(1, n_facts))
        for idx, rec_toks in encoded_facts:
            offset = dense_lo + idx * stride
            if offset + len(rec_toks) > dense_hi:
                offset = max(dense_lo, dense_hi - len(rec_toks))
            planted_records.append((offset, rec_toks))
    elif control_kind in ("hot_positive_control", "hot_tail") and n_facts > 0:
        hot_lo = max(0, body_budget - 2_000)
        hot_span = max(1, body_budget - hot_lo - max_rec_len)
        for idx, rec_toks in encoded_facts:
            offset = hot_lo + ((idx * hot_span) // max(1, n_facts))
            planted_records.append((max(0, offset), rec_toks))
    elif control_kind == "cold_saturation" and n_facts > 0:
        page_stride = max(
            KV_PAGE_TOKENS,
            ((max_rec_len + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS) * KV_PAGE_TOKENS,
        )
        if placement == "clustered":
            cluster_width = n_facts * page_stride
            avail = cold_hi - cold_lo
            if cluster_width > avail:
                page_stride = max(max_rec_len, avail // n_facts)
                cluster_width = n_facts * page_stride
            anchor = (
                cold_lo
                + ((max(0, avail - cluster_width) // 3) // KV_PAGE_TOKENS)
                * KV_PAGE_TOKENS
            )
            for idx, rec_toks in encoded_facts:
                planted_records.append((anchor + idx * page_stride, rec_toks))
        else:
            # Dispersed uniformly across the full [cold_lo, cold_hi) span on distinct 32-token pages.
            usable_span = max(page_stride, (cold_hi - cold_lo) - max_rec_len)
            for idx, rec_toks in encoded_facts:
                if n_facts == 1:
                    off = cold_lo + usable_span // 2
                else:
                    raw = cold_lo + int(round(usable_span * (idx / float(n_facts - 1))))
                    # Align to 32-token page start inside [cold_lo, cold_hi - len(rec_toks)].
                    off = (raw // KV_PAGE_TOKENS) * KV_PAGE_TOKENS
                    off = max(cold_lo, min(cold_hi - len(rec_toks), off))
                planted_records.append((off, rec_toks))

    # Build base haystack to exact `body_budget`, then splice non-overlapping fact records in order.
    reps = (body_budget // len(filler_toks)) + 2
    buf = (filler_toks * reps)[:body_budget]
    planted_records.sort(key=lambda pair: pair[0])
    cursor = 0
    actual_offsets: list[int] = []
    for desired_off, rec_toks in planted_records:
        pos = max(cursor, desired_off)
        if control_kind == "cold_saturation" and pos < cold_lo:
            pos = cold_lo
        if pos + len(rec_toks) > len(buf):
            buf.extend(filler_toks[: (pos + len(rec_toks) - len(buf))])
        buf[pos : pos + len(rec_toks)] = rec_toks
        actual_offsets.append(pos)
        cursor = pos + len(rec_toks)

    if len(buf) > body_budget and cursor <= body_budget:
        buf = buf[:body_budget]

    # Post-tokenization placement invariant checks for cold saturation & dense_resident positive control.
    distinct_pages = len({off // KV_PAGE_TOKENS for off in actual_offsets})
    actual_span = (
        (actual_offsets[-1] - actual_offsets[0]) if len(actual_offsets) >= 2 else 0
    )
    if control_kind in ("dense_resident_control", "dense_resident") and actual_offsets:
        if not diagnostic:
            if any(
                off < DENSE_SINK_LO_TOKEN or off >= DENSE_SINK_HI_TOKEN
                for off in actual_offsets
            ):
                raise ValueError(
                    f"post-tokenization dense_resident offset out of [{DENSE_SINK_LO_TOKEN}, "
                    f"{DENSE_SINK_HI_TOKEN}): min={min(actual_offsets)}, max={max(actual_offsets)}"
                )
    if control_kind == "cold_saturation" and actual_offsets:
        if any(off < cold_lo or off >= cold_hi for off in actual_offsets):
            raise ValueError(
                f"post-tokenization cold fact offset out of [{cold_lo}, {cold_hi}): "
                f"min={min(actual_offsets)}, max={max(actual_offsets)}"
            )
        if not diagnostic and distinct_pages < min(
            n_facts, (cold_hi - cold_lo) // KV_PAGE_TOKENS
        ):
            raise ValueError(
                f"cold saturation facts collapsed onto {distinct_pages} distinct pages < {n_facts}"
            )

    prompt_toks = buf + question_toks
    placement_meta = {
        "actual_fact_offsets": actual_offsets,
        "distinct_pages": distinct_pages,
        "actual_span_tokens": actual_span,
        "cold_lo": cold_lo,
        "cold_hi": cold_hi,
        "placement": placement,
    }
    return prompt_toks, expected_map, placement_meta


def parse_emitted_fact_nonces(text: str) -> dict[str, str]:
    """Extract emitted `FACT_<k>: <nonce>` mappings from decoded model completion text."""
    found: dict[str, str] = {}
    for m in FACT_NONCE_RE.finditer(text):
        key = f"FACT_{int(m.group(1)):04d}"
        found[key] = m.group(2).lower()
    return found


def build_multi_needle_plan(
    *,
    context_id: str,
    seed: int,
    n_docs: int = NEEDLE_DOCS_PER_CELL,
    queries_per_doc: int = NEEDLE_QUERIES_PER_DOC,
) -> list[dict[str, Any]]:
    if context_id not in CONTEXT_BUDGETS:
        raise ValueError(f"unknown context_id: {context_id!r}")
    pt, ot = CONTEXT_BUDGETS[context_id]
    validate_workload_budget(pt, ot, context_id=context_id)
    rng = random.Random(seed)
    plan: list[dict[str, Any]] = []
    cold_start = COLD_SPILL_FIRST_SCORED_POS
    cold_end = max(cold_start + 512, pt - 2_304)
    for doc_idx in range(n_docs):
        doc_id = f"needle_{context_id}_doc{doc_idx:03d}"
        queries: list[dict[str, Any]] = []
        span = max(1, (cold_end - cold_start) // queries_per_doc)
        for q_idx in range(queries_per_doc):
            lo = cold_start + q_idx * span
            hi = min(cold_end, lo + span - 1)
            pos = rng.randint(lo, max(lo, hi))
            nonce = f"{rng.randrange(16**8):08x}"
            queries.append(
                {
                    "query_id": f"{doc_id}_q{q_idx}",
                    "insert_token_offset": pos,
                    "needle_key": f"KEY-{doc_idx:03d}-{q_idx}",
                    "expected_value": f"VAL-{nonce}",
                }
            )
        prompt_sha = hashlib.sha256(
            f"{doc_id}:{seed}:{json.dumps(queries, sort_keys=True)}".encode("utf-8")
        ).hexdigest()
        plan.append(
            {
                "document_id": doc_id,
                "context_id": context_id,
                "prompt_tokens": pt,
                "max_output_tokens": min(128, ot),
                "prompt_sha256": prompt_sha,
                "queries": queries,
            }
        )
    return plan


def build_saturation_plan(
    *,
    context_id: str,
    seed: int,
    n_cold_values: Sequence[int] = SATURATION_N_COLD,
    n_hot_values: Sequence[int] = SATURATION_N_HOT,
    n_dense_values: Sequence[int] = SATURATION_N_DENSE,
) -> list[dict[str, Any]]:
    if context_id not in CONTEXT_BUDGETS:
        raise ValueError(f"unknown context_id: {context_id!r}")
    pt, ot = CONTEXT_BUDGETS[context_id]
    validate_workload_budget(pt, ot, context_id=context_id)
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []
    cold_start = COLD_SPILL_FIRST_SCORED_POS

    for placement in ("dispersed", "clustered"):
        for n_cold in n_cold_values:
            out_budget = saturation_output_budget(n_cold, diagnostic=False)
            eff_pt = min(pt, MAX_LOGICAL_TOKENS - out_budget)
            item_cold_end = max(cold_start + 4_096, eff_pt - 2_304)
            cluster_width = n_cold * KV_PAGE_TOKENS
            cluster_anchor = (
                cold_start
                + (
                    (max(0, (item_cold_end - cold_start) - cluster_width) // 3)
                    // KV_PAGE_TOKENS
                )
                * KV_PAGE_TOKENS
            )
            facts = [
                {
                    "fact_id": f"cold_{placement}_{n_cold}_{i:04d}",
                    "nonce": f"{rng.randrange(16**6):06x}",
                    "region": "cold",
                    "offset": (
                        cold_start
                        + ((i * (item_cold_end - cold_start)) // max(1, n_cold))
                        if placement == "dispersed"
                        else cluster_anchor + (i * KV_PAGE_TOKENS)
                    ),
                }
                for i in range(n_cold)
            ]
            specs.append(
                {
                    "case_id": f"sat_{context_id}_cold_{placement}_n{n_cold}",
                    "context_id": context_id,
                    "control_kind": "cold_saturation",
                    "placement": placement,
                    "n_facts": n_cold,
                    "facts": facts,
                }
            )
    for n_hot in n_hot_values:
        eff_pt_hot = min(
            pt, MAX_LOGICAL_TOKENS - saturation_output_budget(n_hot, diagnostic=False)
        )
        item_hot_start = max(cold_start + 4_096, eff_pt_hot - 2_000)
        item_hot_end = max(item_hot_start + 64, eff_pt_hot - 64)
        facts = [
            {
                "fact_id": f"hot_{n_hot}_{i:04d}",
                "nonce": f"{rng.randrange(16**6):06x}",
                "region": "hot",
                "offset": item_hot_start
                + ((i * (item_hot_end - item_hot_start)) // max(1, n_hot)),
            }
            for i in range(n_hot)
        ]
        specs.append(
            {
                "case_id": f"sat_{context_id}_hot_positive_n{n_hot}",
                "context_id": context_id,
                "control_kind": "hot_positive_control",
                "placement": "hot",
                "n_facts": n_hot,
                "facts": facts,
            }
        )
    for n_dense in n_dense_values:
        dense_span = max(KV_PAGE_TOKENS, DENSE_SINK_HI_TOKEN - DENSE_SINK_LO_TOKEN - 64)
        facts = [
            {
                "fact_id": f"dense_{n_dense}_{i:04d}",
                "nonce": f"{rng.randrange(16**6):06x}",
                "region": "dense_sink",
                "offset": DENSE_SINK_LO_TOKEN + ((i * dense_span) // max(1, n_dense)),
            }
            for i in range(n_dense)
        ]
        specs.append(
            {
                "case_id": f"sat_{context_id}_dense_resident_n{n_dense}",
                "context_id": context_id,
                "control_kind": "dense_resident_control",
                "placement": "dense_sink",
                "n_facts": n_dense,
                "facts": facts,
            }
        )
    for ctrl in ("negative_absent", "no_context"):
        specs.append(
            {
                "case_id": f"sat_{context_id}_{ctrl}",
                "context_id": context_id,
                "control_kind": ctrl,
                "placement": "none",
                "n_facts": 0,
                "facts": [],
            }
        )
    return specs


def build_multi_context_saturation_plan(
    *,
    contexts: Sequence[str],
    seed: int,
    n_cold_values: Sequence[int] = SATURATION_N_COLD,
    n_hot_values: Sequence[int] = SATURATION_N_HOT,
    n_dense_values: Sequence[int] = SATURATION_N_DENSE,
) -> list[dict[str, Any]]:
    """Build deterministic saturation specs across multiple contexts (`128k`, `256k`, `512k`, `1m`)."""
    all_specs: list[dict[str, Any]] = []
    for idx, ctx in enumerate(contexts):
        all_specs.extend(
            build_saturation_plan(
                context_id=ctx,
                seed=seed + idx * 10_007,
                n_cold_values=n_cold_values,
                n_hot_values=n_hot_values,
                n_dense_values=n_dense_values,
            )
        )
    return all_specs


# ---------------------------------------------------------------------------
# Command construction, scratch ownership, and space-safe conflict preflight
# ---------------------------------------------------------------------------


def build_native_command(
    binary: str | Path,
    model_root: str | Path,
    arm_id: str,
    *,
    max_context: int | str = MAX_LOGICAL_TOKENS,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int | None = 32 * (1 << 30),
    cache_dir: str | Path | None = None,
    max_concurrent_requests: int = 1,
    kv_format_override: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    if arm_id not in ARM_CONFIGS:
        raise ValueError(f"unknown Track-2 arm: {arm_id!r}")
    cfg = ARM_CONFIGS[arm_id]
    kv_format = kv_format_override or cfg.kv_format
    if kv_format not in ("int8", "bf16", "nvfp4", "q4_gs32_zpf16"):
        raise ValueError(f"unsupported kv_format: {kv_format!r}")
    if cfg.dcbox_tokens is not None and kv_format == "q4_gs32_zpf16":
        raise ValueError(
            "--kv-format q4_gs32_zpf16 is incompatible with --kv-dcbox; use int8 or bf16"
        )
    if max_context != "auto":
        if (
            not _is_strict_int(max_context)
            or max_context <= 0
            or max_context > MAX_LOGICAL_TOKENS
        ):
            raise ValueError(f"invalid max_context: {max_context!r}")
        if max_context > cfg.max_context_limit:
            raise ValueError(
                f"arm {arm_id!r} requires max_context <= {cfg.max_context_limit}, got {max_context}"
            )
    elif cfg.dcbox_mode == "all":
        raise ValueError("--kv-dcbox-mode all requires explicit max_context <= 32768")

    if not _is_strict_int(max_concurrent_requests) or not (
        1 <= max_concurrent_requests <= 4
    ):
        raise ValueError("max_concurrent_requests must be an integer in [1, 4]")

    if max_cache_disk_bytes is not None:
        if not _is_strict_int(max_cache_disk_bytes) or max_cache_disk_bytes < 0:
            raise ValueError("max_cache_disk_bytes must be a nonnegative integer")
        if cfg.kind == "dcbox" and max_cache_disk_bytes == 0:
            raise ValueError("DC-Box spill arms require positive max_cache_disk_bytes")

    cmd = [
        str(binary),
        "serve-native",
        str(model_root),
        str(max_context),
        str(max_memory_bytes),
    ]
    if max_cache_disk_bytes is not None:
        cmd.append(str(max_cache_disk_bytes))

    cmd += [
        "--kv-format",
        kv_format,
        "--verify-rows",
        "all",
        "--max-concurrent-requests",
        str(max_concurrent_requests),
    ]
    if cfg.spill_always:
        cmd += ["--kv-spill", "always"]
    if cfg.dcbox_tokens is not None:
        cmd += ["--kv-dcbox", str(cfg.dcbox_tokens)]
        if cfg.dcbox_mode is not None:
            cmd += ["--kv-dcbox-mode", cfg.dcbox_mode]
        eff_far_boxes = cfg.effective_dcbox_far_boxes(max_context)
        if eff_far_boxes is not None:
            cmd += ["--kv-dcbox-far-boxes", str(eff_far_boxes)]
    if cache_dir is not None and (
        max_cache_disk_bytes is None or max_cache_disk_bytes > 0
    ):
        cmd += ["--persistent-cache", "on", "--cache-dir", str(cache_dir)]
    cmd.extend(extra_args)
    return cmd


# Exact option grammar mirroring runtime/engine/NativeArguments.cpp:113-250.
NATIVE_ARGUMENTS_OPTIONS: frozenset[str] = frozenset(
    {
        "--kv-format",
        "--state-format",
        "--cached-states",
        "--decode-share",
        "--decode-gap",
        "--max-image-patches",
        "--max-video-bytes",
        "--persistent-cache",
        "--max-cache-disk-writes",
        "--cache-history-spacing",
        "--cache-dir",
        "--idle-release",
        "--idle-sleep",
        "--ple-memory",
        "--ple-file-cache",
        "--expert-memory",
        "--expert-file-cache",
        "--sparse-kv-memory",
        "--kv-spill",
        "--kv-dcbox",
        "--kv-dcbox-mode",
        "--kv-dcbox-far-boxes",
        "--ane",
        "--ane-calibration",
        "--activations",
        "--weights",
        "--verify-rows",
        "--gpu-share",
        "--max-concurrent-requests",
        "--relaunch-context",
        "--loop-adapter",
    }
)


def validate_native_arguments_grammar(argv: Sequence[str]) -> list[str]:
    """Validate a `serve-native` argv against the exact `runtime/engine/NativeArguments.cpp` grammar."""
    errors: list[str] = []
    if len(argv) < 5 or argv[1] != "serve-native":
        return [
            "serve-native requires [binary, 'serve-native', MODEL_DIR, MAX_CONTEXT, MAX_MEMORY_BYTES]"
        ]
    max_ctx_raw = argv[3]
    max_mem_raw = argv[4]
    if max_ctx_raw != "auto" and (not max_ctx_raw.isdigit() or int(max_ctx_raw) <= 0):
        errors.append(f"invalid MAX_CONTEXT: {max_ctx_raw!r}")
    if max_mem_raw != "auto" and (not max_mem_raw.isdigit() or int(max_mem_raw) <= 0):
        errors.append(f"invalid MAX_MEMORY_BYTES: {max_mem_raw!r}")

    idx = 5
    disk_quota: int | None = None
    if idx < len(argv) and not argv[idx].startswith("--"):
        if not argv[idx].isdigit():
            errors.append(f"invalid positional MAX_CACHE_DISK_BYTES: {argv[idx]!r}")
        else:
            disk_quota = int(argv[idx])
        idx += 1

    opts: dict[str, str] = {}
    while idx < len(argv):
        opt = argv[idx]
        if opt not in NATIVE_ARGUMENTS_OPTIONS:
            errors.append(f"unexpected argument {opt!r} (not in NativeArguments.cpp)")
            idx += 1
            continue
        if idx + 1 >= len(argv):
            errors.append(f"option {opt!r} missing required value")
            break
        val = argv[idx + 1]
        if val.startswith("--"):
            errors.append(
                f"option {opt!r} value {val!r} looks like another flag (wrong arity)"
            )
        opts[opt] = val
        if opt == "--kv-spill" and val != "always":
            errors.append(f"--kv-spill requires 'always', got {val!r}")
        elif opt == "--kv-dcbox" and val not in ("16", "32"):
            errors.append(f"--kv-dcbox requires '16' or '32', got {val!r}")
        elif opt == "--kv-dcbox-mode" and val not in (
            "union",
            "ub",
            "mid",
            "shuffled",
            "all",
        ):
            errors.append(f"--kv-dcbox-mode invalid value {val!r}")
        elif opt == "--kv-dcbox-far-boxes" and (not val.isdigit() or int(val) <= 0):
            errors.append(f"--kv-dcbox-far-boxes requires positive int, got {val!r}")
        elif opt == "--kv-format" and val not in (
            "int8",
            "bf16",
            "q4_gs32_zpf16",
            "nvfp4",
        ):
            errors.append(f"--kv-format invalid value {val!r}")
        elif opt == "--verify-rows" and val not in ("auto", "all"):
            errors.append(f"--verify-rows requires 'auto' or 'all', got {val!r}")
        elif opt == "--max-concurrent-requests" and (
            not val.isdigit() or not (1 <= int(val) <= 4)
        ):
            errors.append(f"--max-concurrent-requests must be in [1, 4], got {val!r}")
        idx += 2

    if "--kv-dcbox" in opts and opts.get("--kv-format") == "q4_gs32_zpf16":
        errors.append("--kv-format q4_gs32_zpf16 is incompatible with --kv-dcbox")
    if (
        "--kv-dcbox-mode" in opts or "--kv-dcbox-far-boxes" in opts
    ) and "--kv-dcbox" not in opts:
        errors.append(
            "--kv-dcbox-mode and --kv-dcbox-far-boxes require --kv-dcbox 16 or 32"
        )
    if opts.get("--kv-dcbox-mode") == "all":
        if max_ctx_raw == "auto" or (
            max_ctx_raw.isdigit() and int(max_ctx_raw) > 32_768
        ):
            errors.append("--kv-dcbox-mode all requires MAX_CONTEXT <= 32768")
    if opts.get("--persistent-cache") == "on" and disk_quota == 0:
        errors.append("--persistent-cache on requires positive MAX_CACHE_DISK_BYTES")
    return errors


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


def create_owned_scratch_root(prefix: str = "splash-phase2-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix)).resolve()


def safe_cleanup_owned_path(target: Path, owned_root: Path) -> bool:
    resolved_root = owned_root.resolve()
    resolved_target = target.resolve()
    for forbidden in _forbidden_roots():
        if resolved_root == forbidden or resolved_target == forbidden:
            raise ValueError(
                f"refusing cleanup of shared or protected path: {resolved_target}"
            )
    if not resolved_root.name.startswith("splash-phase2-"):
        raise ValueError(
            f"refusing cleanup outside a splash-phase2-* scratch root: {resolved_root}"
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


def _strip_comm_prefix(comm: str, raw_args: str) -> str:
    c = comm.strip()
    a = raw_args.strip()
    if not a or a == c:
        return ""
    if a.startswith(c) and (len(a) == len(c) or a[len(c)].isspace()):
        return a[len(c) :].lstrip()
    base = Path(c).name
    if base and a.startswith(base) and (len(a) == len(base) or a[len(base)].isspace()):
        return a[len(base) :].lstrip()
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
    marker = f"/{base}"
    pos = a.find(marker)
    if pos != -1:
        end = pos + len(marker)
        if end == len(a) or a[end].isspace():
            return a[end:].lstrip()
    parts = a.split(None, 1)
    return parts[1].lstrip() if len(parts) > 1 else ""


def _match_python_script_path(rem: str) -> bool:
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
        rem = rest
    return False


def _is_conflicting_server_tuple(comm: str, raw_args: str) -> str | None:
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


def _assert_no_conflicting_splash_processes(
    own_pids: set[int] | None = None, *, timeout_s: float = 5.0
) -> None:
    """Pre-launch foreign Splash process check raising ConflictPreflightError cleanly before item_start."""
    proc_table = collect_macos_process_table(timeout_s=timeout_s)
    conflicts = check_no_conflicting_splash_process_table(
        proc_table, own_pids if own_pids is not None else {os.getpid()}
    )
    if conflicts:
        raise ConflictPreflightError(
            "refusing to launch benchmark engine while another Splash process runs: "
            + "; ".join(conflicts)
        )


# ---------------------------------------------------------------------------
# Real Status.cpp parsing, physical global-KV accounting & DC-Box delta check
# ---------------------------------------------------------------------------


def dig(document: dict[str, Any], path: str) -> Any:
    current: Any = document
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _strict_int_field(document: dict[str, Any], path: str) -> int | None:
    val = dig(document, path)
    return val if _is_strict_int(val) else None


def decode_status_event(event: Any) -> dict[str, Any]:
    raw = getattr(event, "json", None)
    if isinstance(raw, (bytes, bytearray)):
        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise RuntimeError("status JSON payload must be an object")
        return parsed
    raise RuntimeError(
        f"expected StatusJsonEvent with .json bytes, got {type(event).__name__}"
    )


def extract_physical_global_kv_bytes(
    status: dict[str, Any], *, arm: ArmConfig
) -> dict[str, int]:
    """Extract comparable physical KV pool + spill RAM bytes strictly from real Status.cpp keys (fail-closed).

    Real keys read (`runtime/engine/Status.cpp` & `runtime/engine/MemoryPlan.cpp`):
      - `kv.allocated_bytes` (> 0)
      - `memory_plan.budget.kv_page_bytes` (> 0)
      - `memory_governor.accounts[name=="kv"].current_bytes` (> 0)
      - `kv.window.window_pages` (recorded as policy metadata >= 0 when present)
      - For DC-Box arms:
        - `kv_spill.block_cache.bytes` (> 0)
        - `kv_spill.history_stream.staging_bytes` (>= 0)
        - `kv_spill.index_runway_bytes` (>= 0)
    """
    kv_allocated = _strict_int_field(status, "kv.allocated_bytes")
    if kv_allocated is None or kv_allocated <= 0:
        raise ValueError(
            f"real Status.cpp field kv.allocated_bytes missing or nonpositive: {kv_allocated!r}"
        )
    kv_page_bytes = _strict_int_field(status, "memory_plan.budget.kv_page_bytes")
    if kv_page_bytes is None or kv_page_bytes <= 0:
        raise ValueError(
            f"real Status.cpp field memory_plan.budget.kv_page_bytes missing or nonpositive: {kv_page_bytes!r}"
        )

    accounts = dig(status, "memory_governor.accounts")
    if not isinstance(accounts, list) or not accounts:
        raise ValueError("real Status.cpp field memory_governor.accounts missing/empty")
    kv_acct = next(
        (a for a in accounts if isinstance(a, dict) and a.get("name") == "kv"), None
    )
    if kv_acct is None:
        raise ValueError("memory_governor.accounts missing 'kv' account")
    kv_gov_bytes = kv_acct.get("current_bytes")
    if not _is_strict_int(kv_gov_bytes) or kv_gov_bytes <= 0:
        raise ValueError(
            f"memory_governor.accounts['kv'].current_bytes missing or nonpositive: {kv_gov_bytes!r}"
        )

    window_policy_pages = 0
    if isinstance(dig(status, "kv.window"), dict):
        win_pages = _strict_int_field(status, "kv.window.window_pages")
        if win_pages is None or win_pages < 0:
            raise ValueError(f"invalid kv.window.window_pages: {win_pages!r}")
        window_policy_pages = win_pages

    pool_global_bytes = max(kv_allocated, kv_gov_bytes)

    block_cache_bytes = 0
    staging_bytes = 0
    index_runway_bytes = 0
    if arm.kind == "dcbox":
        bc_b = _strict_int_field(status, "kv_spill.block_cache.bytes")
        st_b = _strict_int_field(status, "kv_spill.history_stream.staging_bytes")
        rn_b = _strict_int_field(status, "kv_spill.index_runway_bytes")
        if bc_b is None or bc_b <= 0:
            raise ValueError(
                f"DC-Box arm missing positive kv_spill.block_cache.bytes: {bc_b!r}"
            )
        if st_b is None or st_b < 0:
            raise ValueError(
                f"DC-Box arm missing nonnegative kv_spill.history_stream.staging_bytes: {st_b!r}"
            )
        if rn_b is None or rn_b < 0:
            raise ValueError(
                f"DC-Box arm missing nonnegative kv_spill.index_runway_bytes: {rn_b!r}"
            )
        block_cache_bytes = bc_b
        staging_bytes = st_b
        index_runway_bytes = rn_b

    total_global_kv_bytes = (
        pool_global_bytes + block_cache_bytes + staging_bytes + index_runway_bytes
    )
    return {
        "kv_allocated_bytes": kv_allocated,
        "kv_governor_current_bytes": kv_gov_bytes,
        "kv_page_bytes": kv_page_bytes,
        "kv_window_policy_pages": window_policy_pages,
        "pool_global_bytes": pool_global_bytes,
        "block_cache_bytes": block_cache_bytes,
        "history_stream_staging_bytes": staging_bytes,
        "index_runway_bytes": index_runway_bytes,
        "total_global_kv_bytes": total_global_kv_bytes,
    }


def verify_dcbox_status_delta(
    before_status: dict[str, Any],
    after_status: dict[str, Any],
    *,
    arm: ArmConfig,
    before_instance_id: str | None = None,
    after_instance_id: str | None = None,
    expected_build_id: str | None = None,
    expected_kv_format: str | None = None,
    expected_dcbox_far_boxes: int | None = None,
    require_spill_activity: bool = True,
    require_block_cache_reads: bool = True,
    allow_block_cache_hits: bool = False,
    activity_mode: str = "decode",
) -> dict[str, Any]:
    """Verify `/status` deltas for Resident or DC-Box arms.

    `activity_mode`:
      - `"decode"` (default): generation paths read cold SSD pages through
        `kv_spill.block_cache` (`read > 0`, `read_bytes > 0`; or when
        `allow_block_cache_hits=True` in a shared persistent saturation session,
        `hits + read > 0` with `read_bytes > 0` whenever `read > 0`).
      - `"prefill"`: prefill-only `score_tokens` routes cold SSD reads through
        `kv_spill.history_stream` (`pages > 0`, `bytes > 0`) when prefix > 4,096 tokens.
    """
    if activity_mode not in ("decode", "prefill"):
        raise ValueError(f"invalid activity_mode: {activity_mode!r}")

    def _fail(reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "valid": False,
            "reason": reason,
            "read_delta": 0,
            "read_bytes_delta": 0,
            "hits_delta": 0,
            "read_failures_delta": 0,
            "history_stream_pages_delta": 0,
            "history_stream_bytes_delta": 0,
            "history_stream_commands_delta": 0,
            "spilled_pages": 0,
            "index_pages": 0,
            "write_through_pages_delta": 0,
            "spill_requests_delta": 0,
            "converted_requests_delta": 0,
            "dense_pages_observed": None,
            "dcbox_mode_observed": None,
            "dcbox_far_boxes_observed": None,
            "dcbox_mandatory_overflows_delta": 0,
            "slot_bytes_observed": None,
            "b4_batches_delta": 0,
            "restarts_delta": 0,
            "build_id": None,
            "kv_format": None,
        }
        if extra:
            payload.update(extra)
        return payload

    def _status_restarts(doc: dict[str, Any]) -> int:
        for path in ("restarts", "state.restarts", "metrics.restarts", "restart_count"):
            val = _strict_int_field(doc, path)
            if val is not None:
                return val
        return 0

    restarts_b = _status_restarts(before_status)
    restarts_a = _status_restarts(after_status)
    restarts_delta = max(0, restarts_a - restarts_b)
    if restarts_delta > 0:
        return _fail(
            f"engine_restarted: status restarts_delta={restarts_delta} > 0",
            {"restarts_delta": restarts_delta},
        )
    pid_b = _strict_int_field(before_status, "pid") or _strict_int_field(
        before_status, "state.pid"
    )
    pid_a = _strict_int_field(after_status, "pid") or _strict_int_field(
        after_status, "state.pid"
    )
    if pid_b is not None and pid_a is not None and pid_b != pid_a:
        return _fail(
            f"pid_changed: status pid changed from {pid_b} to {pid_a}",
            {"restarts_delta": max(1, restarts_delta)},
        )

    if (
        before_instance_id is not None
        and after_instance_id is not None
        and before_instance_id != after_instance_id
    ):
        return _fail(
            "engine_restarted: engine instance/generation changed between status snapshots",
            {"restarts_delta": max(1, restarts_delta)},
        )

    build_id = dig(after_status, "identity.cache.build_id")
    if not isinstance(build_id, str) or not build_id:
        return _fail("missing identity.cache.build_id in /status")
    if expected_build_id is not None and build_id != expected_build_id:
        return _fail(
            f"identity.cache.build_id mismatch: expected {expected_build_id!r}, got {build_id!r}"
        )

    if after_status.get("verify_rows") != "all":
        return _fail(
            f"expected verify_rows='all', observed {after_status.get('verify_rows')!r}"
        )

    observed_fmt = dig(after_status, "identity.kv.format")
    if not isinstance(observed_fmt, str) or not observed_fmt:
        return _fail("missing identity.kv.format in /status")
    exp_fmt = expected_kv_format or arm.kv_format
    if observed_fmt != exp_fmt:
        return _fail(
            f"identity.kv.format mismatch: expected {exp_fmt!r}, got {observed_fmt!r}"
        )

    b4_b = _strict_int_field(before_status, "scheduler.decode_batches_by_width.b4") or 0
    b4_a = _strict_int_field(after_status, "scheduler.decode_batches_by_width.b4") or 0
    b4_delta = max(0, b4_a - b4_b)

    slot_bytes_observed = _strict_int_field(
        after_status, "memory_plan.budget.kv_spill.slot_bytes"
    )
    has_before_spill = isinstance(before_status.get("kv_spill"), dict)
    has_after_spill = isinstance(after_status.get("kv_spill"), dict)

    if arm.kind == "resident":
        if has_before_spill or has_after_spill:
            read_b = _strict_int_field(before_status, "kv_spill.block_cache.read") or 0
            read_a = _strict_int_field(after_status, "kv_spill.block_cache.read") or 0
            spilled_a = _strict_int_field(after_status, "kv_spill.pages.spilled") or 0
            if read_a > read_b or spilled_a > 0:
                return _fail("resident arm exhibited hidden KV spill activity")
        return {
            "valid": True,
            "reason": "",
            "read_delta": 0,
            "read_bytes_delta": 0,
            "hits_delta": 0,
            "read_failures_delta": 0,
            "history_stream_pages_delta": 0,
            "history_stream_bytes_delta": 0,
            "history_stream_commands_delta": 0,
            "spilled_pages": 0,
            "index_pages": 0,
            "write_through_pages_delta": 0,
            "spill_requests_delta": 0,
            "converted_requests_delta": 0,
            "dense_pages_observed": None,
            "dcbox_mode_observed": None,
            "dcbox_far_boxes_observed": None,
            "dcbox_mandatory_overflows_delta": 0,
            "slot_bytes_observed": slot_bytes_observed,
            "b4_batches_delta": b4_delta,
            "restarts_delta": restarts_delta,
            "build_id": build_id,
            "kv_format": observed_fmt,
        }

    if not (has_before_spill and has_after_spill):
        return _fail("missing kv_spill section in before or after /status")

    assert arm.dcbox_tokens is not None
    expected_slot = MUSE_SLOT_BYTES_V2.get((observed_fmt, arm.dcbox_tokens))
    if expected_slot is not None and slot_bytes_observed != expected_slot:
        return _fail(
            f"memory_plan.budget.kv_spill.slot_bytes mismatch: "
            f"expected {expected_slot}, observed {slot_bytes_observed}"
        )

    dense_pages = _strict_int_field(after_status, "kv_spill.dense_pages")
    dcbox_mode = dig(after_status, "kv_spill.dcbox_mode")
    dcbox_far_boxes = _strict_int_field(after_status, "kv_spill.dcbox_far_boxes")
    ovf_b = _strict_int_field(before_status, "kv_spill.dcbox_mandatory_overflows")
    ovf_a = _strict_int_field(after_status, "kv_spill.dcbox_mandatory_overflows")
    if dense_pages != DCBOX_DENSE_PAGES:
        return _fail(
            f"kv_spill.dense_pages mismatch: expected {DCBOX_DENSE_PAGES}, got {dense_pages!r}"
        )
    if arm.dcbox_mode is not None and dcbox_mode != arm.dcbox_mode:
        return _fail(
            f"kv_spill.dcbox_mode mismatch: expected {arm.dcbox_mode!r}, got {dcbox_mode!r}"
        )
    exp_far = (
        expected_dcbox_far_boxes
        if expected_dcbox_far_boxes is not None
        else arm.dcbox_far_boxes
    )
    if exp_far is not None and dcbox_far_boxes != exp_far:
        return _fail(
            f"kv_spill.dcbox_far_boxes mismatch: expected {exp_far}, got {dcbox_far_boxes!r}"
        )
    if ovf_b is None or ovf_a is None or ovf_a < ovf_b:
        return _fail("invalid or missing kv_spill.dcbox_mandatory_overflows")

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
    spilled_a = _strict_int_field(after_status, "kv_spill.pages.spilled")
    index_a = _strict_int_field(after_status, "kv_spill.pages.index")
    hs_pages_b = _strict_int_field(before_status, "kv_spill.history_stream.pages") or 0
    hs_pages_a = _strict_int_field(after_status, "kv_spill.history_stream.pages") or 0
    hs_bytes_b = _strict_int_field(before_status, "kv_spill.history_stream.bytes") or 0
    hs_bytes_a = _strict_int_field(after_status, "kv_spill.history_stream.bytes") or 0
    hs_cmds_b = (
        _strict_int_field(before_status, "kv_spill.history_stream.commands") or 0
    )
    hs_cmds_a = _strict_int_field(after_status, "kv_spill.history_stream.commands") or 0

    req_vals = (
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
        spilled_a,
        index_a,
    )
    if any(v is None for v in req_vals):
        return _fail(
            "missing required kv_spill / block_cache fields (singular read, read_bytes)"
        )
    assert (
        read_b is not None
        and read_a is not None
        and bytes_b is not None
        and bytes_a is not None
        and hits_b is not None
        and hits_a is not None
        and fail_b is not None
        and fail_a is not None
        and wt_b is not None
        and wt_a is not None
        and sp_req_b is not None
        and sp_req_a is not None
        and conv_b is not None
        and conv_a is not None
        and spilled_a is not None
        and index_a is not None
    )

    read_delta = read_a - read_b
    bytes_delta = bytes_a - bytes_b
    hits_delta = hits_a - hits_b
    fail_delta = fail_a - fail_b
    wt_delta = wt_a - wt_b
    sp_req_delta = sp_req_a - sp_req_b
    conv_delta = conv_a - conv_b
    ovf_delta = ovf_a - ovf_b
    hs_pages_delta = hs_pages_a - hs_pages_b
    hs_bytes_delta = hs_bytes_a - hs_bytes_b
    hs_cmds_delta = hs_cmds_a - hs_cmds_b

    metrics = {
        "read_delta": read_delta,
        "read_bytes_delta": bytes_delta,
        "hits_delta": hits_delta,
        "read_failures_delta": fail_delta,
        "history_stream_pages_delta": hs_pages_delta,
        "history_stream_bytes_delta": hs_bytes_delta,
        "history_stream_commands_delta": hs_cmds_delta,
        "spilled_pages": spilled_a,
        "index_pages": index_a,
        "write_through_pages_delta": wt_delta,
        "spill_requests_delta": sp_req_delta,
        "converted_requests_delta": conv_delta,
        "dense_pages_observed": dense_pages,
        "dcbox_mode_observed": dcbox_mode,
        "dcbox_far_boxes_observed": dcbox_far_boxes,
        "dcbox_mandatory_overflows_delta": ovf_delta,
        "slot_bytes_observed": slot_bytes_observed,
        "b4_batches_delta": b4_delta,
        "restarts_delta": restarts_delta,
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
            hs_pages_delta,
            hs_bytes_delta,
            hs_cmds_delta,
        )
    ):
        return _fail(
            "negative kv_spill counter delta between status snapshots", metrics
        )
    if fail_delta > 0:
        return _fail(
            f"kv_spill.block_cache recorded {fail_delta} read failure(s)", metrics
        )
    if require_spill_activity:
        if activity_mode == "prefill":
            if hs_pages_delta <= 0 or hs_bytes_delta <= 0:
                return _fail(
                    "DC-Box prefill oracle recorded zero kv_spill.history_stream pages/bytes",
                    metrics,
                )
        else:
            if require_block_cache_reads:
                if allow_block_cache_hits:
                    if hits_delta + read_delta <= 0 or (
                        read_delta > 0 and bytes_delta <= 0
                    ):
                        return _fail(
                            "DC-Box decode arm recorded zero cold block_cache hits/reads or read_bytes",
                            metrics,
                        )
                else:
                    if read_delta <= 0 or bytes_delta <= 0:
                        return _fail(
                            "DC-Box decode arm recorded zero cold block_cache.read or read_bytes",
                            metrics,
                        )
            if spilled_a <= 0 and index_a <= 0:
                return _fail(
                    "DC-Box spill arm reported zero spilled/index pages", metrics
                )
            if sp_req_delta + conv_delta <= 0:
                return _fail(
                    "DC-Box spill arm recorded zero spill or converted requests",
                    metrics,
                )
    return {"valid": True, "reason": "", **metrics}


@dataclasses.dataclass(frozen=True)
class RunSample:
    """Single-run measurement receipt.

    `verify_burst_emit_gap_p99_ms`: p99 wall-clock gap between consecutive
    post-first-emit `TokensEvent` bursts; in `serve-native`, each `TokensEvent`
    corresponds 1-to-1 with one completed `DFlash-2` target verify step.
    """

    ok: bool
    tokens_per_second: float
    verify_burst_emit_gap_p99_ms: float | None = None
    verify_emit_burst_count: int = 0
    server_decode_gap_p99_ms: float | None = None
    mean_draft_cycle_ms: float | None = None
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
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    draft_cycles: int = 0
    workload_tokens_sha256: str = ""
    engine_start_ns: int = 0
    engine_done_ns: int = 0
    engine_lane: int = -1
    b4_batches_delta: int = 0
    restarts_delta: int = 0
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
    dense_pages_observed: int | None = None
    dcbox_mode_observed: str | None = None
    dcbox_far_boxes_observed: int | None = None
    dcbox_mandatory_overflows_delta: int = 0
    metal_gib: float | None = None
    global_kv_physical_bytes: int | None = None
    global_kv_breakdown: dict[str, int] | None = None
    embedded_build_id_observed: str = ""
    runtime_build_id_observed: str | None = None
    verify_rows_observed: str = ""
    kv_format_observed: str = ""
    slot_bytes_observed: int | None = None
    cache_salt: str = ""
    output_tokens: tuple[int, ...] = ()

    @property
    def acceptance_rate(self) -> float | None:
        if self.drafted_tokens <= 0:
            return None
        return float(self.accepted_draft_tokens) / float(self.drafted_tokens)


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
    def quiet(self) -> bool:
        return (
            not self.probe_error
            and self.thermal_ok
            and self.cpu_ok
            and self.runtime_thermal_ok
        )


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


def _run_sample_from_dict(raw: dict[str, Any]) -> RunSample:
    if isinstance(raw, RunSample):
        return raw
    d = dict(raw)
    if "output_tokens" in d and isinstance(d["output_tokens"], list):
        d["output_tokens"] = tuple(int(x) for x in d["output_tokens"])
    return RunSample(**d)


def _tetrad_from_dict(raw: dict[str, Any] | TetradResult) -> TetradResult:
    if isinstance(raw, TetradResult):
        return raw
    base_pair = (
        _run_sample_from_dict(raw["base_runs"][0]),
        _run_sample_from_dict(raw["base_runs"][1]),
    )
    cand_pair = (
        _run_sample_from_dict(raw["cand_runs"][0]),
        _run_sample_from_dict(raw["cand_runs"][1]),
    )
    attempts: list[TetradAttempt] = []
    for a in raw.get("attempts", []):
        sw = a.get("slot_windows")
        attempts.append(
            TetradAttempt(
                attempt_index=int(a["attempt_index"]),
                quiet=bool(a["quiet"]),
                probe_errors=tuple(a.get("probe_errors", ())),
                base_runs=(
                    _run_sample_from_dict(a["base_runs"][0]),
                    _run_sample_from_dict(a["base_runs"][1]),
                ),
                cand_runs=(
                    _run_sample_from_dict(a["cand_runs"][0]),
                    _run_sample_from_dict(a["cand_runs"][1]),
                ),
                slot_windows=tuple(sw) if sw is not None else None,
            )
        )
    return TetradResult(
        workload_id=str(raw["workload_id"]),
        order=str(raw["order"]),
        base_runs=base_pair,
        cand_runs=cand_pair,
        repeats=int(raw.get("repeats", 0)),
        thermally_inconclusive=bool(raw.get("thermally_inconclusive", False)),
        attempts=tuple(attempts),
    )


# ---------------------------------------------------------------------------
# Environment probes, quietness windows, and symmetric tetrad guard
# ---------------------------------------------------------------------------


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * float(len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def parse_pmset_therm(output: str) -> tuple[bool, str]:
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
    min_raw_samples: int = MIN_ENV_RAW_SAMPLES,
    min_decode_samples: int = MIN_ENV_DECODE_SAMPLES,
) -> dict[str, Any]:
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
            "sample_timestamps": [],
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
    kept_timestamps: list[float] = []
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
        ts_val = (
            float(sample_timestamps[idx])
            if sample_timestamps is not None
            else float(idx)
        )
        if resolved_decode_start is None:
            if sample_timestamps is not None and decode_started_at is not None:
                if ts_val >= decode_started_at:
                    resolved_decode_start = len(raw_samples)
            elif decode_start_index is not None and idx >= decode_start_index:
                resolved_decode_start = len(raw_samples)
        raw_samples.append(float(s.foreign_cpu_percent))
        kept_timestamps.append(ts_val)

    decode_raw_samples = (
        raw_samples[resolved_decode_start:] if resolved_decode_start is not None else []
    )
    mean_pct, p95_pct, max_pct = _stats_from_raw_ps(raw_samples, n_cpus)
    dec_mean, dec_p95, dec_max = _stats_from_raw_ps(decode_raw_samples, n_cpus)
    effective_min_raw = min_raw_samples if require_decode_samples else 1
    full_ok = len(raw_samples) >= effective_min_raw and _cpu_stats_quiet(
        mean_pct, p95_pct, max_pct
    )
    if (
        resolved_decode_start is not None
        and len(decode_raw_samples) >= min_decode_samples
    ):
        decode_ok = _cpu_stats_quiet(dec_mean, dec_p95, dec_max)
    else:
        decode_ok = not require_decode_samples
    quiet = len(probe_errors) == 0 and thermal_ok and full_ok and decode_ok
    return {
        "logical_cpus": n_cpus,
        "raw_samples": raw_samples,
        "sample_timestamps": kept_timestamps,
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
        "probe_error_count": len(probe_errors),
        "probe_errors": probe_errors,
        "thermal_ok": thermal_ok,
        "quiet": quiet,
    }


def validate_environment_window(
    window: Any,
    *,
    claimed_quiet: bool | None = None,
    require_decode_samples: bool = False,
    min_raw_samples: int = MIN_ENV_RAW_SAMPLES,
    min_decode_samples: int = MIN_ENV_DECODE_SAMPLES,
) -> str | None:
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
        return "environment_window.probe_error_count disagrees with probe_errors length"

    raw = window.get("raw_samples")
    sample_count = window.get("sample_count")
    if not isinstance(raw, list) or not all(
        _is_finite_number(x) and float(x) >= 0.0 for x in raw
    ):
        return "environment_window.raw_samples must be finite nonnegative numbers"
    if not _is_strict_int(sample_count) or sample_count != len(raw):
        return "environment_window.sample_count disagrees with raw_samples length"
    if sample_count == 0 and probe_err_count == 0:
        return "environment_window has zero raw_samples with probe_error_count == 0"
    effective_min_raw = min_raw_samples if require_decode_samples else 1
    if probe_err_count == 0 and sample_count < effective_min_raw:
        return (
            f"environment_window has {sample_count} raw samples, "
            f"minimum required is {effective_min_raw}"
        )

    timestamps = window.get("sample_timestamps")
    if timestamps is not None:
        if (
            not isinstance(timestamps, list)
            or len(timestamps) != len(raw)
            or not all(_is_finite_number(t) for t in timestamps)
        ):
            return "environment_window.sample_timestamps must match raw_samples with finite values"
        for i in range(1, len(timestamps)):
            if float(timestamps[i]) < float(timestamps[i - 1]):
                return "environment_window.sample_timestamps must be monotonically non-decreasing"

    dec_start = window.get("decode_start_index")
    if require_decode_samples and probe_err_count == 0:
        if not _is_strict_int(dec_start) or not (0 <= dec_start < len(raw)):
            return "environment_window.decode_start_index missing or out of bounds"
    elif dec_start is not None:
        if not _is_strict_int(dec_start) or not (0 <= dec_start < len(raw)):
            return "environment_window.decode_start_index out of bounds"

    expected_dec = [float(x) for x in raw[dec_start:]] if dec_start is not None else []
    if (
        require_decode_samples
        and probe_err_count == 0
        and len(expected_dec) < min_decode_samples
    ):
        return (
            f"decode window has {len(expected_dec)} samples, "
            f"minimum required is {min_decode_samples}"
        )
    exp_mean, exp_p95, exp_max = _stats_from_raw_ps([float(x) for x in raw], n_cpus)
    exp_dmean, exp_dp95, exp_dmax = _stats_from_raw_ps(expected_dec, n_cpus)
    full_ok = len(raw) >= effective_min_raw and _cpu_stats_quiet(
        exp_mean, exp_p95, exp_max
    )
    decode_ok = (
        _cpu_stats_quiet(exp_dmean, exp_dp95, exp_dmax)
        if len(expected_dec) >= min_decode_samples
        else (not require_decode_samples)
    )
    expected_quiet = probe_err_count == 0 and thermal_ok and full_ok and decode_ok
    if rec_quiet != expected_quiet:
        return f"environment_window.quiet={rec_quiet} != recomputed {expected_quiet}"
    if claimed_quiet is not None and claimed_quiet != expected_quiet:
        return f"claimed quiet={claimed_quiet} != recomputed {expected_quiet}"
    return None


def probe_macos_environment(
    own_pids_provider: Callable[[], set[int]] | set[int] | None = None,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    *,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    logical_cpus: int | None = None,
) -> EnvironmentSample:
    n_cpus = max(1, logical_cpus if logical_cpus is not None else (os.cpu_count() or 1))
    pids = set(
        own_pids_provider()
        if callable(own_pids_provider)
        else (own_pids_provider or set())
    )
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
        )
    if therm.returncode != 0:
        return EnvironmentSample(
            thermal_ok=False,
            thermal_reason="probe_error",
            foreign_cpu_percent=None,
            cpu_ok=False,
            probe_error=f"pmset exited {therm.returncode}",
            logical_cpus=n_cpus,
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


def _is_verified_memory_capacity_refusal(
    sample: RunSample, *, expected_build_id: str | None = None
) -> bool:
    if sample.ok or not sample.memory_capacity_receipt_verified:
        return False
    if sample.failure_kind not in MEMORY_CAPACITY_FAILURE_KINDS:
        return False
    if expected_build_id is not None and sample.embedded_build_id_observed:
        if sample.embedded_build_id_observed != expected_build_id:
            return False
    if sample.failure_kind == "memory_budget_admission":
        req_b = sample.startup_required_bytes
        bud_b = sample.startup_budget_bytes
        if (
            not _is_strict_int(req_b)
            or not _is_strict_int(bud_b)
            or not (req_b > bud_b > 0)
        ):
            return False
    elif sample.failure_kind == "context_budget_admission":
        plan_ctx = sample.plan_context_tokens
        req_ctx = sample.requested_context_tokens
        if (
            not _is_strict_int(plan_ctx)
            or not _is_strict_int(req_ctx)
            or not (0 < plan_ctx < req_ctx)
        ):
            return False
    return True


def default_macos_env_probe(
    own_pids_provider: Callable[[], set[int]] | set[int] | None = None,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    *,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
) -> EnvironmentSample:
    """Default real macOS environment probe (pmset + ps + optional /status thermal check)."""
    return probe_macos_environment(
        own_pids_provider=own_pids_provider,
        status_provider=status_provider,
        timeout_s=timeout_s,
    )


def _classify_sample_infra_fault(reason: str | None) -> str | None:
    """Return blocking fault class ('monitor'/'artifact'/'conflict') for harness, restart, or identity faults."""
    if not isinstance(reason, str) or not reason:
        return None
    low = reason.lower()
    if "conflict" in low:
        return "conflict"
    for art_tok in (
        "artifact",
        "build_id",
        "kv_format",
        "kv.format",
        "dcbox_mode",
        "dcbox_block_tokens",
        "dcbox_far_boxes",
        "dense_pages",
        "slot_bytes",
        "verify_rows_mismatch",
    ):
        if art_tok in low:
            return "artifact"
    for tok in INFRA_FAILURE_TOKENS:
        if tok.lower() in low:
            return "monitor"
    return None


def _sample_failure_reason(
    sample: RunSample,
    *,
    arm: ArmConfig,
    workload_spec: dict[str, Any] | None = None,
    expected_build_id: str | None = None,
) -> str | None:
    if not _is_strict_bool(sample.ok) or not sample.ok:
        return sample.failure_kind or "run_failed"
    if _is_strict_int(sample.restarts_delta) and sample.restarts_delta > 0:
        return f"engine_restarted:restarts_delta={sample.restarts_delta}"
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
    if (
        abs(sample.tokens_per_second - recomputed) / max(recomputed, 1e-12)
        > RATE_REL_TOLERANCE
    ):
        return "tokens_per_second_mismatch"
    if workload_spec is not None:
        if sample.prompt_tokens_actual != workload_spec["prompt_tokens"]:
            return "prompt_tokens_mismatch"
        if sample.completion_tokens_actual != workload_spec["max_output_tokens"]:
            return "completion_tokens_mismatch"
        exp_sha = workload_spec.get("tokens_sha256")
        if exp_sha is not None and sample.workload_tokens_sha256 != exp_sha:
            return "workload_tokens_sha256_mismatch"
    if expected_build_id is not None:
        if sample.embedded_build_id_observed != expected_build_id:
            return "embedded_build_id_mismatch"
        if sample.runtime_build_id_observed != expected_build_id:
            return "runtime_build_id_mismatch"
    if arm.kind == "dcbox":
        if sample.dense_pages_observed != DCBOX_DENSE_PAGES:
            return "dcbox_dense_pages_mismatch"
        if arm.dcbox_mode is not None and sample.dcbox_mode_observed != arm.dcbox_mode:
            return "dcbox_mode_mismatch"
        ctx_tokens_for_far: int | None = None
        if workload_spec is not None:
            ctx_tokens_for_far = int(workload_spec["prompt_tokens"]) + int(
                workload_spec["max_output_tokens"]
            )
        elif (
            _is_strict_int(sample.prompt_tokens_actual)
            and _is_strict_int(sample.completion_tokens_actual)
            and sample.prompt_tokens_actual > 0
        ):
            ctx_tokens_for_far = int(sample.prompt_tokens_actual) + int(
                sample.completion_tokens_actual
            )
        expected_far = arm.effective_dcbox_far_boxes(ctx_tokens_for_far)
        if expected_far is not None and sample.dcbox_far_boxes_observed != expected_far:
            return "dcbox_far_boxes_mismatch"
        if sample.spill_read_delta <= 0 or sample.spill_read_bytes_delta <= 0:
            return "missing_spill_delta"
    else:
        if sample.spill_read_delta > 0 or sample.spilled_pages > 0:
            return "resident_hidden_spill"
    return None


def run_tetrad_with_guard(
    workload_id: str,
    order: str,
    execute_arm: Callable[..., RunSample],
    probe_env: Callable[[], EnvironmentSample],
    *,
    base_arm: ArmConfig,
    cand_arm: ArmConfig,
    max_repeats: int = MAX_THERMAL_REPEATS,
    poll_interval_s: float = 0.25,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    workload_spec: dict[str, Any] | None = None,
    min_raw_samples: int = MIN_ENV_RAW_SAMPLES,
    min_decode_samples: int = MIN_ENV_DECODE_SAMPLES,
    uses_measured_window: bool = False,
    allow_expected_baseline_capacity_refusal: bool = False,
    on_attempt: Callable[[TetradAttempt], None] | None = None,
) -> TetradResult:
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
            decode_samples_taken = 0
            stop_requested = False
            wake_requested = False
            monitor_internal_error: str | None = None
            slot_cond = threading.Condition()

            def _mark_decode_start() -> None:
                # O(1) on MultiplexedRuntime stdout reader thread: timestamp + Condition signal ONLY.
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
                    nonlocal \
                        decode_samples_taken, \
                        wake_requested, \
                        monitor_internal_error
                    try:
                        while True:
                            with slot_cond:
                                if not wake_requested and not stop_requested:
                                    slot_cond.wait(timeout=poll_interval_s)
                                need_decode = (
                                    decode_started_at is not None
                                    and decode_samples_taken == 0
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
                                    decode_samples_taken += 1
                                slot_cond.notify_all()
                                if stop_requested and (
                                    decode_started_at is None
                                    or decode_samples_taken > 0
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
                    if poller.is_alive():
                        raise MonitorDrainError(
                            f"environment monitor failed to drain within {join_timeout_s:.1f}s"
                        ) from arm_exc
                    if monitor_internal_error is not None:
                        raise MonitorDrainError(
                            f"environment monitor failed: {monitor_internal_error}"
                        ) from arm_exc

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
            except (ConflictPreflightError, MonitorDrainError):
                raise
            except Exception as error:
                sample = RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind=f"exception:{type(error).__name__}:{error}",
                )

            if not entered_window:
                post_ts = time.monotonic()
                post_env = probe_env()
                with slot_cond:
                    timed_samples.append((post_ts, post_env))

            samples_only = [item[1] for item in timed_samples]
            ts_only = [item[0] for item in timed_samples]
            require_dec = bool(sample.ok)
            slot_summary = summarize_environment_window(
                samples_only,
                sample_timestamps=ts_only,
                decode_started_at=decode_started_at,
                require_decode_samples=require_dec,
                min_raw_samples=min_raw_samples if require_dec else 1,
                min_decode_samples=min_decode_samples if require_dec else 1,
            )
            slot_summary["slot"] = slot_idx
            slot_summary["arm_letter"] = arm_letter
            slot_windows.append(slot_summary)
            all_probe_errors.extend(slot_summary["probe_errors"])

            if arm_letter == "A":
                base_samples.append(sample)
            else:
                cand_samples.append(sample)

        base_pair = (base_samples[0], base_samples[1])
        cand_pair = (cand_samples[0], cand_samples[1])
        attempt_quiet = all(w["quiet"] for w in slot_windows)
        attempt = TetradAttempt(
            attempt_index=attempt_index,
            quiet=attempt_quiet,
            probe_errors=tuple(all_probe_errors),
            base_runs=base_pair,
            cand_runs=cand_pair,
            slot_windows=tuple(slot_windows),
        )
        attempts.append(attempt)
        if on_attempt is not None:
            on_attempt(attempt)

        has_base_fault = False
        has_cand_fault = False
        for r in base_pair:
            if (
                _sample_failure_reason(r, arm=base_arm, workload_spec=workload_spec)
                is not None
            ):
                if (
                    allow_expected_baseline_capacity_refusal
                    and _is_verified_memory_capacity_refusal(r)
                ):
                    continue
                has_base_fault = True
        for r in cand_pair:
            if (
                _sample_failure_reason(r, arm=cand_arm, workload_spec=workload_spec)
                is not None
            ):
                has_cand_fault = True

        # Only short-circuit retries on a candidate failure when the window was verified quiet;
        # a candidate failure during a hot/noisy window MUST retry up to MAX_THERMAL_REPEATS!
        if attempt_quiet or has_base_fault:
            return TetradResult(
                workload_id=workload_id,
                order=order,
                base_runs=base_pair,
                cand_runs=cand_pair,
                repeats=attempt_index,
                thermally_inconclusive=False,
                attempts=tuple(attempts),
            )
        if has_cand_fault and attempt_index >= max_repeats:
            break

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


# ---------------------------------------------------------------------------
# Isolated `splash serve-native` session driver
# ---------------------------------------------------------------------------


class NativeSession:
    """Owned `splash serve-native` driver with private `HOME`/`TMPDIR`, stderr log, and preflight guard."""

    STDERR_MAX_BYTES = 300 * 1024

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
        self._command_max_context: int | None = None
        if len(self.command) >= 4 and self.command[1] == "serve-native":
            try:
                self._command_max_context = int(self.command[3])
            except ValueError:
                self._command_max_context = None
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
        env = dict(os.environ)
        env["HOME"] = str(self.child_home)
        env["TMPDIR"] = str(self.child_tmpdir)
        env["SPLASH_ENGINE_STOPPED_BY_PARENT"] = "1"
        return env

    def _spawn_process(self, env: dict[str, str]) -> subprocess.Popen[bytes]:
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

    def read_stderr_tail(self) -> str:
        if not self.stderr_log_path.is_file():
            return ""
        data = self.stderr_log_path.read_bytes()
        if len(data) > self.STDERR_MAX_BYTES:
            data = data[-self.STDERR_MAX_BYTES :]
        return data.decode("utf-8", errors="replace")

    def own_pids(self) -> set[int]:
        pids = {os.getpid()} | set(self._registered_pids)
        with self._proc_lock:
            if self._proc is not None and getattr(self._proc, "pid", None):
                pids.add(int(self._proc.pid))
        proc = getattr(self._runtime, "_process", None)
        if proc is not None and getattr(proc, "pid", None):
            pids.add(int(proc.pid))
        return pids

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
        arm: ArmConfig,
        cache_salt: str,
        expected_build_id: str | None = None,
        expected_kv_format: str | None = None,
        require_spill_activity: bool = True,
        require_block_cache_reads: bool = True,
        allow_block_cache_hits: bool = False,
        ignore_eos: bool = True,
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
        req_flags = (
            wire.RequestFlag.IGNORE_END_OF_SEQUENCE
            if ignore_eos
            else wire.RequestFlag(0)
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
            flags=req_flags,
            cache_salt=salt_128,
        )
        req = native_runtime.GenerationRequest(
            frame=frame,
            deadline=time.monotonic() + request_timeout_s,
            mask_provider=None,
            fingerprint=wire.request_fingerprint(frame),
        )

        event_state: dict[str, Any] = {
            "engine_start_ns": 0,
            "engine_lane": -1,
            "first_emit_tokens": 0,
            "emit_timestamps_ns": [],
            "output_tokens": [],
        }

        def _on_event(_call: Any, event: Any) -> None:
            if (
                isinstance(event, wire.StartEvent)
                and event_state["engine_start_ns"] == 0
            ):
                event_state["engine_start_ns"] = time.monotonic_ns()
                event_state["engine_lane"] = int(event.lane)
            elif isinstance(event, wire.TokensEvent):
                now_ns = time.monotonic_ns()
                event_state["emit_timestamps_ns"].append(now_ns)
                event_state["output_tokens"].extend(int(t) for t in event.tokens)
                if event_state["first_emit_tokens"] == 0:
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
        delta = verify_dcbox_status_delta(
            before,
            after,
            arm=arm,
            before_instance_id=before_id,
            after_instance_id=after_id,
            expected_build_id=expected_build_id or self._expected_build_id,
            expected_kv_format=expected_kv_format,
            expected_dcbox_far_boxes=arm.effective_dcbox_far_boxes(
                self._command_max_context
            ),
            require_spill_activity=require_spill_activity,
            require_block_cache_reads=require_block_cache_reads,
            allow_block_cache_hits=allow_block_cache_hits,
        )

        kv_breakdown: dict[str, int] | None = None
        kv_phys_error: str | None = None
        try:
            kv_breakdown = extract_physical_global_kv_bytes(after, arm=arm)
        except ValueError as err:
            kv_phys_error = f"invalid_physical_kv_status:{err}"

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
        first_emit = int(event_state["first_emit_tokens"])

        failure_kind: str | None = None
        if not delta["valid"]:
            failure_kind = delta["reason"]
        elif kv_phys_error is not None:
            failure_kind = kv_phys_error
        elif prompt_actual != len(prompt_token_ids):
            failure_kind = (
                f"prompt_tokens_mismatch({prompt_actual}!={len(prompt_token_ids)})"
            )
        elif bounded:
            failure_kind = "context_clipped"
        elif ignore_eos and (
            finish_reason != "length" or completion_actual != max_output_tokens
        ):
            failure_kind = f"premature_finish_{finish_reason}({completion_actual}/{max_output_tokens})"
        elif ignore_eos and (first_emit <= 0 or first_emit >= completion_actual):
            failure_kind = (
                f"invalid_first_emit_tokens({first_emit}/{completion_actual})"
            )
        elif ignore_eos and decode_micros <= 0:
            failure_kind = "nonpositive_decode_micros"

        tps = (
            compute_pure_decode_tps(completion_actual, first_emit, decode_micros)
            if (
                failure_kind is None
                and first_emit > 0
                and first_emit < completion_actual
                and decode_micros > 0
            )
            else 0.0
        )

        emit_ts: list[int] = event_state["emit_timestamps_ns"]
        # Post-first-emit `TokensEvent` bursts correspond 1-to-1 with completed DFlash-2 verify steps.
        verify_emit_burst_count = max(0, len(emit_ts) - 1)
        verify_burst_emit_gap_p99_ms: float | None = None
        if len(emit_ts) >= 2:
            gaps_ms = sorted(
                float(emit_ts[i] - emit_ts[i - 1]) / 1_000_000.0
                for i in range(1, len(emit_ts))
            )
            verify_burst_emit_gap_p99_ms = _percentile(gaps_ms, 0.99)
        server_decode_gap_p99_ms: float | None = None
        raw_gap_p99 = dig(after, "metrics.decode_gap_ms.p99")
        if _is_finite_number(raw_gap_p99) and float(raw_gap_p99) > 0.0:
            server_decode_gap_p99_ms = float(raw_gap_p99)
            if verify_burst_emit_gap_p99_ms is None:
                verify_burst_emit_gap_p99_ms = server_decode_gap_p99_ms

        draft_cycles = int(getattr(done, "draft_cycles", 0))
        mean_draft_cycle_ms: float | None = None
        if draft_cycles > 0 and decode_micros > 0:
            mean_draft_cycle_ms = (float(decode_micros) / float(draft_cycles)) / 1000.0

        metal_bytes = dig(after, "memory_actual.peak_bytes")
        return RunSample(
            ok=failure_kind is None,
            tokens_per_second=tps,
            verify_burst_emit_gap_p99_ms=verify_burst_emit_gap_p99_ms,
            verify_emit_burst_count=verify_emit_burst_count,
            server_decode_gap_p99_ms=server_decode_gap_p99_ms,
            mean_draft_cycle_ms=mean_draft_cycle_ms,
            failure_kind=failure_kind,
            prefill_micros=prefill_micros,
            decode_micros=decode_micros,
            wall_micros=wall_micros,
            prompt_tokens_actual=prompt_actual,
            completion_tokens_actual=completion_actual,
            first_emit_tokens=first_emit,
            drafted_tokens=int(getattr(done, "drafted_tokens", 0)),
            accepted_draft_tokens=int(getattr(done, "accepted_draft_tokens", 0)),
            draft_cycles=draft_cycles,
            workload_tokens_sha256=prompt_sha,
            engine_start_ns=event_state["engine_start_ns"],
            engine_done_ns=engine_done_ns,
            engine_lane=event_state["engine_lane"],
            b4_batches_delta=delta["b4_batches_delta"],
            restarts_delta=int(delta.get("restarts_delta", 0)),
            finish_reason=finish_reason,
            bounded=bounded,
            spill_read_delta=delta["read_delta"],
            spill_read_bytes_delta=delta["read_bytes_delta"],
            spill_hits_delta=delta["hits_delta"],
            spill_read_failures_delta=delta["read_failures_delta"],
            spilled_pages=delta["spilled_pages"],
            index_pages=delta["index_pages"],
            write_through_pages_delta=delta["write_through_pages_delta"],
            spill_requests_delta=delta["spill_requests_delta"],
            converted_requests_delta=delta["converted_requests_delta"],
            dense_pages_observed=delta["dense_pages_observed"],
            dcbox_mode_observed=delta["dcbox_mode_observed"],
            dcbox_far_boxes_observed=delta["dcbox_far_boxes_observed"],
            dcbox_mandatory_overflows_delta=delta["dcbox_mandatory_overflows_delta"],
            metal_gib=(
                float(metal_bytes) / float(1 << 30)
                if _is_strict_int(metal_bytes)
                else None
            ),
            global_kv_physical_bytes=(
                kv_breakdown["total_global_kv_bytes"]
                if kv_breakdown is not None
                else None
            ),
            global_kv_breakdown=kv_breakdown,
            embedded_build_id_observed=self.embedded_build_id,
            runtime_build_id_observed=delta["build_id"],
            verify_rows_observed=str(after.get("verify_rows", "")),
            kv_format_observed=str(delta["kv_format"] or ""),
            slot_bytes_observed=delta["slot_bytes_observed"],
            cache_salt=cache_salt,
            output_tokens=tuple(event_state["output_tokens"]),
        )

    def score_full_vocab_position(
        self,
        prefix_tokens: Sequence[int],
        *,
        arm: ArmConfig,
        vocab_size: int = MUSE_VOCAB_SIZE,
        cache_salt: str = "oracle",
        request_timeout_s: float = 600.0,
        require_spill_activity: bool = False,
        allow_short_diagnostic_prefix: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Collect exact full-vocabulary FP32 logits via chunked 255-token `score_tokens`.

        Prefill-only `score_tokens` routes cold SSD reads through `kv_spill.history_stream`
        (`pages > 0`, `bytes > 0`) strictly when `len(prefix_tokens) > 4,096` tokens (past
        the 64 dense + 64 hot-window pages).
        """
        if not prefix_tokens:
            raise ValueError("prefix_tokens must be non-empty")
        if (
            require_spill_activity
            and arm.kind == "dcbox"
            and not allow_short_diagnostic_prefix
            and len(prefix_tokens) <= COLD_SPILL_MIN_TOKEN_POS
        ):
            raise ValueError(
                f"cold-spill prefill oracle requires prefix length > {COLD_SPILL_MIN_TOKEN_POS}, "
                f"got {len(prefix_tokens)}"
            )
        from server import protocol as wire
        from server import runtime as native_runtime

        before = self.status(timeout_s=10.0, fail_unanswered=False)
        salt_128 = int.from_bytes(
            hashlib.sha256(cache_salt.encode("utf-8")).digest()[:16], "little"
        )
        out = np.empty(vocab_size, dtype=np.float32)
        prompt_arr = array.array("I", prefix_tokens)
        for start in range(0, vocab_size, MAX_WIRE_SCORE_TOKENS):
            end = min(vocab_size, start + MAX_WIRE_SCORE_TOKENS)
            chunk_ids = tuple(range(start, end))
            if len(chunk_ids) == 1:
                chunk_ids = (0, start)
                single_tail = True
            else:
                single_tail = False
            frame = wire.RequestFrame(
                request_id=0,
                priority=wire.RequestPriority.FOREGROUND,
                absolute_deadline_unix_micros=0,
                remaining_deadline_micros=0,
                logical_max_output_tokens=0,
                prompt_tokens=prompt_arr,
                sampling=wire.SamplingParameters(),
                seed=0,
                constraint=wire.ConstraintMode.NONE,
                image_spans=(),
                score_tokens=chunk_ids,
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
            done = call.result(timeout=request_timeout_s)
            if len(done.option_logits) != len(chunk_ids):
                raise RuntimeError(
                    f"score_tokens returned {len(done.option_logits)} logits, expected {len(chunk_ids)}"
                )
            if single_tail:
                out[start] = np.float32(done.option_logits[1])
            else:
                out[start:end] = np.asarray(done.option_logits, dtype=np.float32)

        after = self.status(timeout_s=10.0, fail_unanswered=False)
        delta = verify_dcbox_status_delta(
            before,
            after,
            arm=arm,
            expected_build_id=self._expected_build_id,
            expected_dcbox_far_boxes=arm.effective_dcbox_far_boxes(
                self._command_max_context
            ),
            require_spill_activity=require_spill_activity,
            activity_mode="prefill",
        )
        if not delta["valid"]:
            raise RuntimeError(
                f"oracle scoring /status verification failed: {delta['reason']}"
            )
        return out, delta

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


# ---------------------------------------------------------------------------
# Statistical engines: bootstrap, oracle quality, multi-needle, saturation, coding
# ---------------------------------------------------------------------------


def exact_two_sided_sign_test_p(values: Sequence[float]) -> float:
    nonzero = [v for v in values if v != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    k = min(sum(1 for v in nonzero if v > 0.0), sum(1 for v in nonzero if v < 0.0))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    alpha: float,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260420,
    exp_transform: bool = False,
) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot bootstrap empty sample")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not _is_strict_int(draws) or draws < 1:
        raise ValueError(f"draws must be positive int, got {draws}")
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap input contains non-finite values")
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = arr[idx].mean(axis=1)
    means.sort()
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0
    lo_raw = float(np.interp(lo_q * (draws - 1), np.arange(draws), means))
    hi_raw = float(np.interp(hi_q * (draws - 1), np.arange(draws), means))
    point_raw = float(arr.mean())
    if exp_transform:
        return {
            "point": math.exp(point_raw),
            "ci_low": math.exp(lo_raw),
            "ci_high": math.exp(hi_raw),
            "mean_log": point_raw,
            "sd_log": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
            "alpha": alpha,
            "draws": draws,
            "n": n,
        }
    return {
        "point": point_raw,
        "ci_low": lo_raw,
        "ci_high": hi_raw,
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "alpha": alpha,
        "draws": draws,
        "n": n,
    }


def _log_softmax_fp64(logits: np.ndarray) -> np.ndarray:
    vals = np.asarray(logits, dtype=np.float64)
    shifted = vals - np.max(vals, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def compare_document_logits(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    next_tokens: Sequence[int],
    *,
    expected_vocab_size: int | None = None,
) -> dict[str, Any]:
    ref = np.asarray(ref_logits, dtype=np.float64)
    cand = np.asarray(cand_logits, dtype=np.float64)
    if ref.ndim != 2 or cand.ndim != 2 or ref.shape != cand.shape:
        raise ValueError(
            f"logit shapes must match 2D [T, V], got {ref.shape} vs {cand.shape}"
        )
    n_tok, vocab = ref.shape
    if n_tok == 0 or vocab < 2:
        raise ValueError(f"invalid logit dimensions: {ref.shape}")
    if expected_vocab_size is not None and vocab != expected_vocab_size:
        raise ValueError(
            f"full-vocabulary oracle expected vocab={expected_vocab_size}, got {vocab}"
        )
    if len(next_tokens) != n_tok:
        raise ValueError("next_tokens length must match scored token rows")

    ref_lp = _log_softmax_fp64(ref)
    cand_lp = _log_softmax_fp64(cand)
    kls: list[float] = []
    dnlls: list[float] = []
    agrees: list[float] = []
    for t in range(n_tok):
        p = ref_lp[t]
        q = cand_lp[t]
        support = np.isfinite(p)
        if not np.all(np.isfinite(q[support])):
            kls.append(float("inf"))
        else:
            kl_val = float(np.exp(p[support]) @ (p[support] - q[support]))
            kls.append(max(0.0, kl_val))
        nxt = int(next_tokens[t])
        if not (0 <= nxt < vocab):
            raise ValueError(f"next_token {nxt} out of vocab [0, {vocab})")
        dnlls.append(float(p[nxt] - q[nxt]))
        agrees.append(1.0 if int(np.argmax(ref[t])) == int(np.argmax(cand[t])) else 0.0)

    kl_sorted = sorted(kls)
    # Finite-position Q_0.99 linear interpolation: for T < 100 positions/doc, Q_0.99
    # interpolates between the top two order statistics (conservative tail estimate).
    doc_p99_kl = _percentile(kl_sorted, 0.99)
    return {
        "tokens": n_tok,
        "vocab_size": vocab,
        "mean_kl": float(sum(kls) / float(n_tok)),
        "doc_p99_kl": float(doc_p99_kl),
        "doc_p99_quantile_resolution": (
            f"linear_Q0.99_over_{n_tok}_stratified_cold_positions"
        ),
        "mean_dnll": float(sum(dnlls) / float(n_tok)),
        "top1_agreement": float(sum(agrees) / float(n_tok)),
        "token_kls": kls,
        "token_dnlls": dnlls,
        "token_agrees": agrees,
    }


def evaluate_oracle_quality(
    doc_records: Sequence[dict[str, Any]],
    *,
    alpha_adj: float,
    min_docs: int = HOLDOUT_MIN_ORACLE_DOCS,
    min_positions_per_doc: int = ORACLE_MIN_POSITIONS_PER_DOC,
    min_scored_position: int = COLD_SPILL_MIN_TOKEN_POS + 1,
    require_spill_proof: bool = True,
    expected_doc_hashes: dict[str, str] | None = None,
    expected_cand_build_id: str | None = None,
    expected_kv_format: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    require_acceptance: bool = True,
    seed: int = 20260421,
) -> dict[str, Any]:
    """Evaluate macro-document oracle quality strictly from unique cold-spill raw receipts.

    Finite-position `doc_p99_kl` uses linear interpolation at `q = 0.99` over the
    stratified cold-spill positions (`pos > 4,096` tokens, `>= 8` positions/doc in
    confirmatory runs). Prefill `score_tokens` cold-spill proof verifies positive
    `kv_spill.history_stream` pages and bytes (`read_failures == 0`, `dense_pages == 64`).
    """
    if not doc_records:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": "no oracle document records supplied",
        }

    seen_doc_ids: set[str] = set()
    seen_hashes: set[str] = set()
    mean_kls: list[float] = []
    p99_kls: list[float] = []
    mean_dnlls: list[float] = []
    top1s: list[float] = []
    acc_drops_pp: list[float] = []
    total_tokens = 0
    pooled_kl_sum = 0.0
    pooled_dnll_sum = 0.0
    pooled_top1_sum = 0.0

    for rec in doc_records:
        if not isinstance(rec, dict):
            return {
                "status": "FAIL",
                "pass": False,
                "reason": "oracle record must be dict",
            }
        doc_id = _require_str(rec, "document_id")
        assert doc_id is not None
        if not doc_id or doc_id in seen_doc_ids:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"missing or duplicate oracle document_id {doc_id!r}",
            }
        seen_doc_ids.add(doc_id)

        tsha = rec.get("tokens_sha256")
        if expected_doc_hashes is not None:
            if doc_id not in expected_doc_hashes:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"oracle document {doc_id!r} not in frozen manifest",
                }
            if tsha != expected_doc_hashes[doc_id]:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"oracle document {doc_id!r} tokens_sha256 mismatch",
                }
        if isinstance(tsha, str) and tsha:
            if tsha in seen_hashes:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"duplicate oracle tokens_sha256 {tsha!r}",
                }
            seen_hashes.add(tsha)

        if expected_cand_build_id is not None:
            obs_bid = rec.get("candidate_build_id_observed")
            if obs_bid is not None and obs_bid != expected_cand_build_id:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"oracle doc {doc_id!r} candidate_build_id mismatch: {obs_bid!r}",
                }
        if expected_kv_format is not None:
            obs_fmt = rec.get("kv_format_observed")
            if obs_fmt is not None and obs_fmt != expected_kv_format:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"oracle doc {doc_id!r} kv_format mismatch: {obs_fmt!r}",
                }

        n_tok = _require_nonneg_int(rec, "tokens")
        if n_tok < min_positions_per_doc:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"document {doc_id!r} scored {n_tok} positions < minimum {min_positions_per_doc}",
            }
        raw_positions = rec.get("scored_positions")
        if min_scored_position > 0:
            if (
                not isinstance(raw_positions, list)
                or len(raw_positions) < min_positions_per_doc
            ):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"document {doc_id!r} missing scored_positions list (>= {min_positions_per_doc})",
                }
            for pos in raw_positions:
                if not _is_strict_int(pos) or pos < min_scored_position:
                    return {
                        "status": "FAIL",
                        "pass": False,
                        "reason": (
                            f"document {doc_id!r} scored position {pos!r} <= cold-spill boundary "
                            f"{min_scored_position - 1}"
                        ),
                    }
        if require_spill_proof:
            hs_pages = _require_nonneg_int(rec, "history_stream_pages_delta")
            hs_bytes = _require_nonneg_int(rec, "history_stream_bytes_delta")
            sp_fail = _require_nonneg_int(rec, "spill_read_failures_delta")
            dp = _require_int(rec, "dense_pages_observed")
            if hs_pages <= 0 or hs_bytes <= 0 or sp_fail > 0 or dp != DCBOX_DENSE_PAGES:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": (
                        f"document {doc_id!r} failed prefill history_stream cold-spill proof "
                        f"(pages={hs_pages}, bytes={hs_bytes}, fail={sp_fail}, dense_pages={dp})"
                    ),
                }

        m_kl = _require_finite_float(rec, "mean_kl")
        p_kl = _require_finite_float(rec, "doc_p99_kl")
        m_dnll = _require_finite_float(rec, "mean_dnll")
        top1 = _require_finite_float(rec, "top1_agreement")
        assert (
            m_kl is not None
            and p_kl is not None
            and m_dnll is not None
            and top1 is not None
        )
        mean_kls.append(m_kl)
        p99_kls.append(p_kl)
        mean_dnlls.append(m_dnll)
        top1s.append(top1)

        total_tokens += n_tok
        pooled_kl_sum += m_kl * n_tok
        pooled_dnll_sum += m_dnll * n_tok
        pooled_top1_sum += top1 * n_tok

        if "base_acceptance_rate" in rec and "cand_acceptance_rate" in rec:
            b_acc = _require_finite_float(rec, "base_acceptance_rate")
            c_acc = _require_finite_float(rec, "cand_acceptance_rate")
            assert b_acc is not None and c_acc is not None
            acc_drops_pp.append((b_acc - c_acc) * 100.0)
        elif "acceptance_drop_pp" in rec:
            drop_pp = _require_finite_float(rec, "acceptance_drop_pp")
            assert drop_pp is not None
            acc_drops_pp.append(drop_pp)

    if expected_doc_hashes is not None:
        missing_docs = sorted(set(expected_doc_hashes) - seen_doc_ids)
        if missing_docs:
            return {
                "status": "HOLD_INCOMPLETE",
                "pass": False,
                "reason": (
                    f"oracle completed {len(seen_doc_ids)}/{len(expected_doc_hashes)} "
                    f"frozen manifest documents (missing {missing_docs[:3]})"
                ),
                "documents": len(seen_doc_ids),
            }
    if len(seen_doc_ids) < min_docs:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": f"oracle has {len(seen_doc_ids)} unique documents, need >= {min_docs}",
            "documents": len(seen_doc_ids),
        }

    kl_ci = bootstrap_mean_ci(mean_kls, alpha=alpha_adj, draws=draws, seed=seed)
    p99_ci = bootstrap_mean_ci(p99_kls, alpha=alpha_adj, draws=draws, seed=seed + 1)
    dnll_ci = bootstrap_mean_ci(mean_dnlls, alpha=alpha_adj, draws=draws, seed=seed + 2)
    top1_ci = bootstrap_mean_ci(top1s, alpha=alpha_adj, draws=draws, seed=seed + 3)
    acc_ci = (
        bootstrap_mean_ci(acc_drops_pp, alpha=alpha_adj, draws=draws, seed=seed + 4)
        if len(acc_drops_pp) == len(doc_records)
        else None
    )

    nominal = {
        "mean_kl_95": bootstrap_mean_ci(
            mean_kls, alpha=0.05, draws=draws, seed=seed + 10
        ),
        "doc_p99_kl_95": bootstrap_mean_ci(
            p99_kls, alpha=0.05, draws=draws, seed=seed + 11
        ),
        "mean_dnll_95": bootstrap_mean_ci(
            mean_dnlls, alpha=0.05, draws=draws, seed=seed + 12
        ),
        "top1_95": bootstrap_mean_ci(top1s, alpha=0.05, draws=draws, seed=seed + 13),
    }

    def _upper_gate(ci: dict[str, Any], bound: float) -> str:
        if ci["ci_high"] <= bound:
            return "PASS"
        if ci["ci_low"] <= bound < ci["ci_high"]:
            return "INCONCLUSIVE"
        return "FAIL"

    def _lower_gate(ci: dict[str, Any], bound: float) -> str:
        if ci["ci_low"] >= bound:
            return "PASS"
        if ci["ci_low"] < bound <= ci["ci_high"]:
            return "INCONCLUSIVE"
        return "FAIL"

    checks: dict[str, str] = {
        "mean_kl": _upper_gate(kl_ci, MAX_MEAN_KL),
        "doc_p99_kl": _upper_gate(p99_ci, MAX_DOC_P99_KL),
        "mean_dnll": _upper_gate(dnll_ci, MAX_MEAN_DNLL),
        "top1_agreement": _lower_gate(top1_ci, MIN_TOP1_AGREEMENT),
    }
    if require_acceptance:
        checks["acceptance_drop_pp"] = (
            _upper_gate(acc_ci, MAX_ACCEPTANCE_DROP_PP)
            if acc_ci is not None
            else "MISSING"
        )

    if any(v == "FAIL" for v in checks.values()):
        status = "FAIL"
    elif any(v == "MISSING" for v in checks.values()):
        status = "HOLD_INCOMPLETE"
    elif any(v == "INCONCLUSIVE" for v in checks.values()):
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "status": status,
        "pass": status == "PASS",
        "documents": len(doc_records),
        "total_tokens": total_tokens,
        "alpha_adj": alpha_adj,
        "actual_bootstrap_draws": draws,
        "macro": {
            "mean_kl": kl_ci,
            "doc_p99_kl": p99_ci,
            "mean_dnll": dnll_ci,
            "top1_agreement": top1_ci,
            "acceptance_drop_pp": acc_ci,
        },
        "token_pooled_secondary": {
            "mean_kl": pooled_kl_sum / float(total_tokens),
            "mean_dnll": pooled_dnll_sum / float(total_tokens),
            "top1_agreement": pooled_top1_sum / float(total_tokens),
        },
        "nominal_95_descriptive": nominal,
        "checks": checks,
    }


def clopper_pearson_zero_loss_upper(n_docs: int, alpha_adj: float) -> float:
    if not _is_strict_int(n_docs) or n_docs < 1:
        raise ValueError(f"n_docs must be positive int, got {n_docs}")
    if not (0.0 < alpha_adj < 1.0):
        raise ValueError(f"alpha_adj must be in (0, 1), got {alpha_adj}")
    return 1.0 - (alpha_adj ** (1.0 / float(n_docs)))


def evaluate_multi_needle_clustered(
    doc_results: Sequence[dict[str, Any]],
    *,
    alpha_adj: float,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260422,
    required_docs: int = NEEDLE_DOCS_PER_CELL,
    queries_per_doc: int = NEEDLE_QUERIES_PER_DOC,
    expected_manifest_sha256: str | None = None,
    expected_arm_id: str | None = None,
    expected_cand_build_id: str | None = None,
    expected_base_build_id: str | None = None,
    expected_kv_format: str | None = None,
) -> dict[str, Any]:
    """Document-clustered multi-needle evaluator enforcing binding metadata & baseline engine health."""
    n_docs = len(doc_results)
    if n_docs < required_docs:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": f"multi-needle has {n_docs} documents, need >= {required_docs}",
            "n_docs": n_docs,
            "required_docs": required_docs,
        }

    seen_doc_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    loss_indicators: list[int] = []
    doc_drops: list[float] = []
    total_queries = 0
    total_base_correct = 0
    total_cand_correct = 0
    offsetting_gain_docs = 0

    for doc in doc_results:
        if not isinstance(doc, dict):
            return {
                "status": "FAIL",
                "pass": False,
                "reason": "needle doc must be dict",
            }
        doc_id = _require_str(doc, "document_id")
        assert doc_id is not None
        if not doc_id or doc_id in seen_doc_ids:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"missing or duplicate needle document_id {doc_id!r}",
            }
        seen_doc_ids.add(doc_id)

        for field, expected in (
            ("manifest_sha256", expected_manifest_sha256),
            ("arm_id", expected_arm_id),
            ("cand_build_id", expected_cand_build_id),
            ("base_build_id", expected_base_build_id),
            ("kv_format", expected_kv_format),
        ):
            if expected is not None:
                obs = doc.get(field)
                if obs != expected:
                    return {
                        "status": "FAIL",
                        "pass": False,
                        "reason": f"needle doc {doc_id!r} {field}={obs!r} != expected {expected!r}",
                    }

        psha = doc.get("prompt_sha256")
        if not isinstance(psha, str) or not psha:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"needle document {doc_id!r} missing prompt_sha256",
            }
        if psha in seen_prompt_hashes:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"duplicate needle prompt_sha256 {psha!r}",
            }
        seen_prompt_hashes.add(psha)

        if "base_engine_succeeded" in doc:
            if not _is_strict_bool(doc["base_engine_succeeded"]):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"needle doc {doc_id!r} base_engine_succeeded must be boolean",
                }
            if not doc["base_engine_succeeded"]:
                return {
                    "status": "HOLD_BASELINE_FAILURE",
                    "pass": False,
                    "reason": f"needle doc {doc_id!r} baseline engine failed",
                }
        if "cand_engine_succeeded" in doc and not _require_bool(
            doc, "cand_engine_succeeded"
        ):
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"needle doc {doc_id!r} candidate engine failed",
            }

        queries = doc.get("queries")
        if not isinstance(queries, list) or len(queries) != queries_per_doc:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"document {doc_id!r} must contain exactly {queries_per_doc} queries",
            }
        seen_qids: set[str] = set()
        any_loss = False
        any_gain = False
        b_hits = 0
        c_hits = 0
        for q_idx, q in enumerate(queries):
            qid = str(q.get("query_id") or f"{doc_id}_q{q_idx}")
            if qid in seen_qids:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"duplicate query_id {qid!r} inside {doc_id!r}",
                }
            seen_qids.add(qid)
            # Require baseline engine health: a baseline engine failure is HOLD_BASELINE_FAILURE,
            # NEVER silently scored as a baseline wrong answer!
            if "base_engine_succeeded" not in q or not _is_strict_bool(
                q["base_engine_succeeded"]
            ):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"needle query {qid!r} missing explicit boolean base_engine_succeeded",
                }
            if not q["base_engine_succeeded"]:
                return {
                    "status": "HOLD_BASELINE_FAILURE",
                    "pass": False,
                    "reason": f"needle query {qid!r} baseline engine failed (cannot score as wrong answer)",
                }
            if "cand_engine_succeeded" in q and not _require_bool(
                q, "cand_engine_succeeded"
            ):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"needle query {qid!r} candidate engine failed",
                }
            b_ok = _require_bool(q, "base_correct")
            c_ok = _require_bool(q, "cand_correct")
            b_hits += int(b_ok)
            c_hits += int(c_ok)
            if b_ok and not c_ok:
                any_loss = True
            elif c_ok and not b_ok:
                any_gain = True
        if any_loss and any_gain:
            offsetting_gain_docs += 1
        loss_indicators.append(1 if any_loss else 0)
        doc_drops.append(float(b_hits - c_hits) / float(queries_per_doc))
        total_queries += queries_per_doc
        total_base_correct += b_hits
        total_cand_correct += c_hits

    sum_loss_docs = sum(loss_indicators)
    empirical_mean_drop = sum(doc_drops) / float(n_docs)
    cp_zero_upper = clopper_pearson_zero_loss_upper(n_docs, alpha_adj)

    all_zero_delta = all(d == 0.0 for d in doc_drops)
    if all_zero_delta:
        upper_bound = cp_zero_upper
        bound_method = "exact_clopper_pearson_zero_loss"
        boot_info = None
    else:
        boot_info = bootstrap_mean_ci(
            doc_drops, alpha=alpha_adj, draws=draws, seed=seed
        )
        upper_bound = max(
            float(boot_info["ci_high"]), cp_zero_upper if sum_loss_docs == 0 else 0.0
        )
        bound_method = "document_cluster_bootstrap"

    zero_loss_ok = sum_loss_docs == 0
    empirical_ok = empirical_mean_drop <= MAX_NEEDLE_EMPIRICAL_DROP
    bound_ok = upper_bound <= MAX_NEEDLE_BONFERRONI_UPPER

    if not zero_loss_ok or not empirical_ok:
        status = "FAIL"
    elif not bound_ok:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "status": status,
        "pass": status == "PASS",
        "n_docs": n_docs,
        "total_queries": total_queries,
        "base_recall": float(total_base_correct) / float(total_queries),
        "cand_recall": float(total_cand_correct) / float(total_queries),
        "sum_loss_docs": sum_loss_docs,
        "offsetting_gain_docs": offsetting_gain_docs,
        "empirical_mean_recall_drop": empirical_mean_drop,
        "bonferroni_upper_bound": upper_bound,
        "clopper_pearson_zero_loss_upper": cp_zero_upper,
        "bound_method": bound_method,
        "bootstrap": boot_info,
        "alpha_adj": alpha_adj,
        "checks": {
            "sum_L_i_zero": zero_loss_ok,
            "empirical_drop_le_1pp": empirical_ok,
            "bonferroni_upper_le_10pct": bound_ok,
        },
    }


def evaluate_saturation_curve(
    records: Sequence[dict[str, Any]],
    *,
    k_far_boxes: int,
    arm: ArmConfig | None = None,
    diagnostic: bool = False,
    expected_case_ids: Sequence[str] | None = None,
    require_complete_grid: bool = False,
    enforce_positive_controls: bool = True,
    stock_admission_by_context: dict[str, dict[str, Any]] | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260423,
) -> dict[str, Any]:
    if not records:
        return {"status": "HOLD_INCOMPLETE", "points": {}, "cold_recall_mean": 0.0}

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    failed_cases: list[str] = []
    baseline_faults: list[str] = []
    infra_faults: list[str] = []
    env_invalid_faults: list[str] = []
    thermal_faults: list[str] = []
    positive_control_failures: list[str] = []
    seen_case_ids: set[str] = set()
    cold_n8_recalls: list[float] = []
    cold_n8_base_recalls: list[float] = []
    cold_recall_by_case: dict[str, float] = {}
    contexts_seen: set[str] = set()
    short_diag = bool(
        diagnostic
        and max(
            (
                int(r.get("n_facts", 0))
                for r in records
                if isinstance(r, dict) and _is_strict_int(r.get("n_facts"))
            ),
            default=0,
        )
        <= 16
    )

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            failed_cases.append(f"record[{idx}]: not a dict")
            continue
        cid_label = str(rec.get("case_id", idx))
        restarts_obs = rec.get("restarts_delta")
        if _is_strict_int(restarts_obs) and restarts_obs > 0:
            infra_faults.append(
                f"{cid_label}: engine_restarted (restarts_delta={restarts_obs})"
            )
            continue
        if rec.get("infra_fault"):
            infra_faults.append(f"{cid_label}: infra fault ({rec.get('infra_fault')})")
            continue
        if rec.get("ok") is not True:
            fk = str(rec.get("failure_kind") or "ok!=True")
            env_sum = rec.get("env_summary")
            env_sample_count = (
                int(env_sum.get("sample_count", 0))
                if isinstance(env_sum, dict)
                and _is_strict_int(env_sum.get("sample_count"))
                else 0
            )
            env_probe_errs = (
                int(env_sum.get("probe_error_count", 0))
                if isinstance(env_sum, dict)
                and _is_strict_int(env_sum.get("probe_error_count"))
                else 0
            )
            if rec.get("base_engine_succeeded") is False:
                baseline_faults.append(f"{cid_label}: baseline failed ({fk})")
            elif _classify_sample_infra_fault(fk) is not None:
                infra_faults.append(f"{cid_label}: infra/artifact fault ({fk})")
            elif (
                not isinstance(env_sum, dict)
                or env_sample_count < 1
                or env_probe_errs > 0
                or rec.get("quiet") is None
                or rec.get("thermal_ok") is None
            ):
                env_invalid_faults.append(
                    f"{cid_label}: unmeasured/invalid environment during failure "
                    f"(sample_count={env_sample_count}, probe_errors={env_probe_errs}, "
                    f"quiet={rec.get('quiet')!r}, thermal_ok={rec.get('thermal_ok')!r}, {fk})"
                )
            elif rec.get("quiet") is False or rec.get("thermal_ok") is False:
                thermal_faults.append(
                    f"{cid_label}: noisy/hot environment during failure "
                    f"(quiet={rec.get('quiet')!r}, thermal_ok={rec.get('thermal_ok')!r}, {fk})"
                )
            else:
                failed_cases.append(f"{cid_label}: request failed ({fk})")
            continue
        cid = str(rec.get("case_id") or "")
        if cid:
            if cid in seen_case_ids:
                failed_cases.append(f"duplicate saturation case_id {cid!r}")
                continue
            seen_case_ids.add(cid)
        if rec.get("context_id"):
            contexts_seen.add(str(rec["context_id"]))
        kind = str(rec.get("control_kind", "cold_saturation"))
        placement = str(rec.get("placement", "dispersed"))
        n_facts = _require_nonneg_int(rec, "n_facts")
        if (
            arm is not None
            and arm.kind == "dcbox"
            and "dcbox_far_boxes_observed" in rec
        ):
            rec_ctx = str(rec.get("context_id") or "128k")
            if rec_ctx in CONTEXT_BUDGETS:
                exp_far = saturation_case_effective_far_boxes(
                    arm,
                    context_id=rec_ctx,
                    n_facts=n_facts,
                    diagnostic=diagnostic,
                    short_diagnostic=short_diag,
                )
            else:
                exp_far = arm.dcbox_far_boxes
            obs_far = rec.get("dcbox_far_boxes_observed")
            if not _is_strict_int(obs_far) or obs_far != exp_far:
                infra_faults.append(
                    f"{cid_label}: dcbox_far_boxes_observed={obs_far!r} != expected {exp_far!r}"
                )
                continue
        tp = _require_nonneg_int(rec, "tp")
        fp = _require_nonneg_int(rec, "fp")
        fn = _require_nonneg_int(rec, "fn")
        rec_v = (
            float(tp) / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        )
        if kind == "cold_saturation" and cid:
            cold_recall_by_case[cid] = rec_v
        if enforce_positive_controls:
            if kind in (
                "dense_resident_control",
                "dense_resident",
                "hot_positive_control",
                "hot_tail",
            ):
                if n_facts <= 0:
                    positive_control_failures.append(
                        f"{cid or kind}: positive control planted 0 facts (degenerate)"
                    )
                elif rec_v < SATURATION_POSITIVE_CONTROL_MIN_RECALL:
                    positive_control_failures.append(
                        f"{cid or kind}: positive control recall={rec_v:.3f} < "
                        f"{SATURATION_POSITIVE_CONTROL_MIN_RECALL:.2f}"
                    )
                if "base_recall" in rec and rec["base_recall"] is not None:
                    b_rec = _require_finite_float(rec, "base_recall")
                    assert b_rec is not None
                    if b_rec < SATURATION_POSITIVE_CONTROL_MIN_RECALL:
                        positive_control_failures.append(
                            f"{cid or kind}: baseline positive control recall={b_rec:.3f} < "
                            f"{SATURATION_POSITIVE_CONTROL_MIN_RECALL:.2f}"
                        )
            elif kind == "cold_saturation" and n_facts == 8:
                cold_n8_recalls.append(rec_v)
                if "base_recall" in rec and rec["base_recall"] is not None:
                    b_rec = _require_finite_float(rec, "base_recall")
                    assert b_rec is not None
                    cold_n8_base_recalls.append(b_rec)
        grouped.setdefault((kind, placement, n_facts), []).append(rec)

    if baseline_faults:
        return {
            "status": "BLOCKED_BASELINE_FAULT",
            "pass": False,
            "k_far_boxes": k_far_boxes,
            "cold_recall_mean": 0.0,
            "baseline_faults": baseline_faults,
            "failures": baseline_faults,
            "points": {},
        }
    if infra_faults:
        return {
            "status": "FAIL_INFRA_FAULT",
            "pass": False,
            "k_far_boxes": k_far_boxes,
            "cold_recall_mean": 0.0,
            "infra_faults": infra_faults,
            "failures": infra_faults,
            "points": {},
        }
    if env_invalid_faults:
        return {
            "status": "FAIL_ENVIRONMENT_INVALID",
            "pass": False,
            "k_far_boxes": k_far_boxes,
            "cold_recall_mean": 0.0,
            "env_errors": env_invalid_faults,
            "failures": env_invalid_faults,
            "points": {},
        }
    if thermal_faults:
        return {
            "status": "THERMALLY_INCONCLUSIVE",
            "pass": False,
            "k_far_boxes": k_far_boxes,
            "cold_recall_mean": 0.0,
            "thermal_faults": thermal_faults,
            "failures": thermal_faults,
            "points": {},
        }
    if failed_cases:
        return {
            "status": "FAIL",
            "pass": False,
            "k_far_boxes": k_far_boxes,
            "cold_recall_mean": 0.0,
            "failures": failed_cases,
            "points": {},
        }

    if enforce_positive_controls:
        if cold_n8_recalls and max(cold_n8_recalls) <= 0.0:
            positive_control_failures.append(
                "degenerate N_cold=8 recall: candidate recall == 0.0 across all N_cold=8 cases"
            )
        if cold_n8_base_recalls and max(cold_n8_base_recalls) <= 0.0:
            positive_control_failures.append(
                "degenerate N_cold=8 recall: baseline recall == 0.0 across all N_cold=8 cases"
            )

    points: dict[str, dict[str, Any]] = {}
    cold_recalls: list[float] = []
    for (kind, placement, n_facts), items in sorted(grouped.items()):
        recalls: list[float] = []
        precisions: list[float] = []
        f1s: list[float] = []
        exact_counts: list[float] = []
        omitted_masses: list[float] = []
        retained_masses: list[float] = []
        for item in items:
            tp = _require_nonneg_int(item, "tp")
            fp = _require_nonneg_int(item, "fp")
            fn = _require_nonneg_int(item, "fn")
            prec = (
                float(tp) / float(tp + fp)
                if (tp + fp) > 0
                else (1.0 if fn == 0 else 0.0)
            )
            rec_v = (
                float(tp) / float(tp + fn)
                if (tp + fn) > 0
                else (1.0 if fp == 0 else 0.0)
            )
            f1 = (2.0 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0.0 else 0.0
            precisions.append(prec)
            recalls.append(rec_v)
            f1s.append(f1)
            exact_counts.append(1.0 if (fp == 0 and fn == 0) else 0.0)
            if "omitted_mass_est" in item and item["omitted_mass_est"] is not None:
                om = _require_finite_float(item, "omitted_mass_est")
                assert om is not None
                omitted_masses.append(om)
            if "true_retained_mass" in item and item["true_retained_mass"] is not None:
                rm = _require_finite_float(item, "true_retained_mass")
                assert rm is not None
                retained_masses.append(rm)

        if kind == "cold_saturation":
            cold_recalls.extend(recalls)

        key = f"{kind}:{placement}:n{n_facts}"
        points[key] = {
            "control_kind": kind,
            "placement": placement,
            "n_facts": n_facts,
            "samples": len(items),
            "precision_mean": float(statistics.fmean(precisions)),
            "recall_ci_95": bootstrap_mean_ci(
                recalls, alpha=0.05, draws=draws, seed=seed
            ),
            "f1_mean": float(statistics.fmean(f1s)),
            "exact_count_accuracy": float(statistics.fmean(exact_counts)),
            "uniform_mass_reference_k_over_n": (
                min(1.0, float(k_far_boxes) / float(n_facts))
                if (kind == "cold_saturation" and n_facts > 0)
                else None
            ),
            "uncertified_omitted_mass_est_mean": (
                float(statistics.fmean(omitted_masses)) if omitted_masses else None
            ),
            "true_retained_mass_mean": (
                float(statistics.fmean(retained_masses)) if retained_masses else None
            ),
        }

    observed_cold = {
        n_facts for (kind, _pl, n_facts) in grouped if kind == "cold_saturation"
    }
    observed_hot = {
        n_facts
        for (kind, _pl, n_facts) in grouped
        if kind in ("hot_positive_control", "hot_tail")
    }
    observed_dense = {
        n_facts
        for (kind, _pl, n_facts) in grouped
        if kind in ("dense_resident_control", "dense_resident")
    }
    missing_cold = [n for n in SATURATION_N_COLD if n not in observed_cold]
    missing_hot = [n for n in SATURATION_N_HOT if n not in observed_hot]
    missing_dense = [n for n in SATURATION_N_DENSE if n not in observed_dense]
    missing_case_ids: list[str] = []
    unexpected_case_ids: list[str] = []
    if expected_case_ids is not None:
        exp_set = set(expected_case_ids)
        missing_case_ids = sorted(exp_set - seen_case_ids)
        unexpected_case_ids = sorted(seen_case_ids - exp_set)

    capacity_rescue_contexts: list[str] = []
    if isinstance(stock_admission_by_context, dict):
        for ctx, adm in stock_admission_by_context.items():
            if isinstance(adm, dict) and (
                adm.get("base_admitted") is False or adm.get("admitted") is False
            ):
                if adm.get("memory_governor_refusal_verified") is True:
                    capacity_rescue_contexts.append(ctx)
                else:
                    failed_cases.append(
                        f"saturation context {ctx}: base_admitted=False without verified MemoryGovernor refusal"
                    )

    if failed_cases or unexpected_case_ids:
        status = "FAIL"
    elif positive_control_failures:
        status = "FAIL_DEGENERATE_POSITIVE_CONTROL"
    elif missing_case_ids or (
        require_complete_grid and (missing_cold or missing_hot or missing_dense)
    ):
        status = "HOLD_INCOMPLETE"
    else:
        status = (
            "COMPLETE"
            if (not missing_cold and not missing_hot and not missing_dense)
            else "PARTIAL"
        )
    return {
        "status": status,
        "pass": status == "COMPLETE",
        "k_far_boxes": k_far_boxes,
        "contexts_observed": sorted(contexts_seen),
        "capacity_rescue_contexts": sorted(capacity_rescue_contexts),
        "missing_n_cold": missing_cold,
        "missing_n_hot": missing_hot,
        "missing_n_dense": missing_dense,
        "missing_case_ids": missing_case_ids,
        "unexpected_case_ids": unexpected_case_ids,
        "positive_control_failures": positive_control_failures,
        "failures": failed_cases,
        "cold_recall_mean": (
            float(statistics.fmean(cold_recalls)) if cold_recalls else 0.0
        ),
        "cold_recall_by_case": cold_recall_by_case,
        "points": points,
    }


def _wilson_bounds(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_newcombe_interval(
    n11: int, n10: int, n01: int, n00: int, *, z: float = 1.959963984540054
) -> dict[str, float]:
    n = n11 + n10 + n01 + n00
    if n <= 0:
        raise ValueError("total paired observations must be positive")
    base_k = n11 + n10
    cand_k = n11 + n01
    p_base = float(base_k) / float(n)
    p_cand = float(cand_k) / float(n)
    diff = p_cand - p_base
    l1, u1 = _wilson_bounds(cand_k, n, z=z)
    l2, u2 = _wilson_bounds(base_k, n, z=z)
    denom_sq = float(cand_k * (n - cand_k) * base_k * (n - base_k))
    phi = (
        max(0.0, float(n11 * n00 - n10 * n01) / math.sqrt(denom_sq))
        if denom_sq > 0.0
        else 0.0
    )
    delta_lo = math.sqrt(
        max(
            0.0,
            (p_cand - l1) ** 2
            - 2.0 * phi * (p_cand - l1) * (u2 - p_base)
            + (u2 - p_base) ** 2,
        )
    )
    delta_hi = math.sqrt(
        max(
            0.0,
            (u1 - p_cand) ** 2
            - 2.0 * phi * (u1 - p_cand) * (p_base - l2)
            + (p_base - l2) ** 2,
        )
    )
    return {
        "diff": diff,
        "ci_low": max(-1.0, diff - delta_lo),
        "ci_high": min(1.0, diff + delta_hi),
        "p_base": p_base,
        "p_cand": p_cand,
    }


def evaluate_coding_guardrail(
    task_results: Sequence[dict[str, Any]],
    *,
    required_tasks: int = CODING_TASKS_COUNT,
    expected_manifest_sha256: str | None = None,
    expected_arm_id: str | None = None,
    expected_arm: ArmConfig | None = None,
    expected_cand_build_id: str | None = None,
    expected_base_build_id: str | None = None,
    expected_kv_format: str | None = None,
) -> dict[str, Any]:
    """Long-context coding guardrail enforcing metadata binding, baseline health, and 0 crashes/timeouts."""
    n_tasks = len(task_results)
    if n_tasks < required_tasks:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": f"coding guardrail has {n_tasks} tasks, need >= {required_tasks}",
        }
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    n11 = n10 = n01 = n00 = 0
    cand_crashes = 0
    cand_timeouts = 0
    cand_verifier_timeouts = 0
    cand_signal_kills = 0
    base_crashes = 0
    for rec in task_results:
        if not isinstance(rec, dict):
            return {
                "status": "FAIL",
                "pass": False,
                "reason": "coding task must be dict",
            }
        tid = _require_str(rec, "task_id")
        assert tid is not None
        if not tid or tid in seen_ids:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"missing or duplicate coding task_id {tid!r}",
            }
        seen_ids.add(tid)
        psha = rec.get("prompt_sha256")
        if not isinstance(psha, str) or not psha:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"coding task {tid!r} missing prompt_sha256",
            }
        if psha in seen_prompts:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"duplicate coding prompt_sha256 {psha!r}",
            }
        seen_prompts.add(psha)

        for field, expected in (
            ("manifest_sha256", expected_manifest_sha256),
            ("arm_id", expected_arm_id),
            ("candidate_build_id_observed", expected_cand_build_id),
            ("base_build_id_observed", expected_base_build_id),
            ("kv_format_observed", expected_kv_format),
        ):
            if expected is not None:
                obs = rec.get(field)
                if obs != expected:
                    return {
                        "status": "FAIL",
                        "pass": False,
                        "reason": f"coding task {tid!r} {field}={obs!r} != expected {expected!r}",
                    }
        eff_arm = expected_arm or (
            ARM_CONFIGS.get(expected_arm_id) if expected_arm_id else None
        )
        if eff_arm is not None and eff_arm.kind == "dcbox":
            has_far_obs = "dcbox_far_boxes_observed" in rec
            if has_far_obs or eff_arm.dcbox_far_boxes_by_context:
                rec_max_ctx = rec.get("max_context_tokens")
                if eff_arm.dcbox_far_boxes_by_context and (
                    not _is_strict_int(rec_max_ctx) or rec_max_ctx <= 0
                ):
                    return {
                        "status": "FAIL",
                        "pass": False,
                        "reason": f"coding task {tid!r} missing valid max_context_tokens for context-scaled arm",
                    }
                exp_far = eff_arm.effective_dcbox_far_boxes(
                    int(rec_max_ctx) if _is_strict_int(rec_max_ctx) else None
                )
                obs_far = rec.get("dcbox_far_boxes_observed")
                if not _is_strict_int(obs_far) or obs_far != exp_far:
                    return {
                        "status": "FAIL",
                        "pass": False,
                        "reason": (
                            f"coding task {tid!r} dcbox_far_boxes_observed={obs_far!r} != "
                            f"expected {exp_far!r} (max_context_tokens={rec_max_ctx!r})"
                        ),
                    }

        # Require explicit crash/timeout/engine-success flags on BOTH baseline and candidate.
        for req_flag in (
            "base_engine_succeeded",
            "engine_succeeded",
            "cand_crash",
            "cand_timeout",
            "verifier_timeout",
        ):
            if req_flag not in rec or not _is_strict_bool(rec[req_flag]):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"coding task {tid!r} missing explicit boolean {req_flag!r}",
                }
        if (
            not rec["base_engine_succeeded"]
            or bool(rec.get("base_crash", False))
            or bool(rec.get("base_timeout", False))
        ):
            return {
                "status": "HOLD_BASELINE_FAILURE",
                "pass": False,
                "reason": f"coding task {tid!r} baseline engine failed (cannot treat as baseline wrong answer)",
            }

        # Require raw execution verifier receipts for both baseline and candidate.
        for side in ("base_verifier", "cand_verifier"):
            vr = rec.get(side)
            if not isinstance(vr, dict):
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"coding task {tid!r} missing {side} execution receipt",
                }
            _require_int(vr, "exit_code")
            out_sha = _require_str(vr, "stdout_sha256")
            if not out_sha:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"coding task {tid!r} {side}.stdout_sha256 empty",
                }
            wall_s = _require_finite_float(vr, "wall_s")
            assert wall_s is not None
            if wall_s <= 0.0:
                return {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"coding task {tid!r} {side}.wall_s must be positive",
                }

        b_pass = _require_bool(rec, "base_pass")
        c_pass = _require_bool(rec, "cand_pass")
        b_exit = int(rec["base_verifier"]["exit_code"])
        c_exit = int(rec["cand_verifier"]["exit_code"])
        if b_pass and b_exit != 0:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"coding task {tid!r} base_pass=True disagrees with exit_code={b_exit}",
            }
        if c_pass and c_exit != 0:
            return {
                "status": "FAIL",
                "pass": False,
                "reason": f"coding task {tid!r} cand_pass=True disagrees with exit_code={c_exit}",
            }
        engine_ok = bool(rec["engine_succeeded"])
        v_timeout = bool(rec["verifier_timeout"])
        c_crash = bool(rec["cand_crash"]) or (not engine_ok) or (c_exit < 0)
        c_timeout = bool(rec["cand_timeout"]) or v_timeout
        b_crash = _require_bool(rec, "base_crash") if "base_crash" in rec else False
        if c_exit < 0:
            cand_signal_kills += 1
        if v_timeout:
            cand_verifier_timeouts += 1
        if b_pass and c_pass:
            n11 += 1
        elif b_pass and not c_pass:
            n10 += 1
        elif not b_pass and c_pass:
            n01 += 1
        else:
            n00 += 1
        cand_crashes += int(c_crash)
        cand_timeouts += int(c_timeout)
        base_crashes += int(b_crash)

    base_pass = n11 + n10
    cand_pass = n11 + n01
    newcombe = paired_newcombe_interval(n11, n10, n01, n00)
    binding_ok = (
        cand_pass >= base_pass - 1
        and cand_crashes == 0
        and cand_timeouts == 0
        and cand_verifier_timeouts == 0
        and cand_signal_kills == 0
    )
    if not binding_ok:
        status = "HOLD_NO_GO"
        reason = None
    elif base_pass < 1:
        status = "HOLD_DEGENERATE_CODING_BASELINE"
        reason = f"degenerate coding baseline: base_pass={base_pass}/{n_tasks} (must be >= 1)"
    else:
        status = "PASS"
        reason = None
    out_eval: dict[str, Any] = {
        "status": status,
        "pass": status == "PASS",
        "n_tasks": n_tasks,
        "base_pass": base_pass,
        "cand_pass": cand_pass,
        "cand_crashes": cand_crashes,
        "cand_timeouts": cand_timeouts,
        "cand_verifier_timeouts": cand_verifier_timeouts,
        "cand_signal_kills": cand_signal_kills,
        "base_crashes": base_crashes,
        "contingency": {"n11": n11, "n10": n10, "n01": n01, "n00": n00},
        "paired_newcombe_95_descriptive": newcombe,
    }
    if reason is not None:
        out_eval["reason"] = reason
    return out_eval


# ---------------------------------------------------------------------------
# Stage A / Stage B timing evaluator, Capacity, Serving, Dev Lock & Holdout
# ---------------------------------------------------------------------------


def evaluate_timing_cell(
    tetrads: Sequence[TetradResult | dict[str, Any]],
    *,
    base_arm: ArmConfig,
    cand_arm: ArmConfig,
    alpha_adj: float,
    min_tetrads: int = HOLDOUT_MIN_TETRADS,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 20260420,
    workloads_by_id: dict[str, dict[str, Any]] | None = None,
    expected_base_build_id: str | None = None,
    expected_cand_build_id: str | None = None,
    allow_capacity_rescue: bool = False,
    min_raw_samples: int = MIN_ENV_RAW_SAMPLES,
    min_decode_samples: int = MIN_ENV_DECODE_SAMPLES,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Two-stage timing & DFlash-2 acceptance evaluator.

    - Required `{128k, 256k}` cells pass `allow_capacity_rescue=False`: any baseline
      refusal or fault yields `BLOCKED_BASELINE_FAULT`.
    - Optional/capacity cells pass `allow_capacity_rescue=True`: `CAPACITY_ONLY_RESCUE`
      is permitted ONLY when 100% of baseline slots deterministically fail verified
      `MemoryGovernor` admission (`0` admitted baseline slots). Mixed admitted +
      refused baseline slots yield `BLOCKED_MIXED_BASELINE_ADMISSION`.
    """
    parsed_tetrads = [_tetrad_from_dict(t) for t in tetrads]
    n_total = len(parsed_tetrads)
    if n_total == 0:
        return {
            "stage_a_status": "HOLD_INCOMPLETE",
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": "no tetrads recorded for cell",
        }
    if not diagnostic and n_total < min_tetrads:
        return {
            "stage_a_status": "HOLD_INCOMPLETE",
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": f"cell has {n_total} tetrads, need >= {min_tetrads}",
        }

    seen_wids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    membership_errors: list[str] = []
    thermally_inconclusive = 0
    env_invalid_reasons: list[str] = []
    base_admitted_slots = 0
    base_capacity_refusals = 0
    base_noncapacity_faults: list[str] = []
    cand_infra_faults: list[str] = []
    cand_faults: list[str] = []
    decode_log_ratios: list[float] = []
    verify_log_ratios: list[float] = []
    cand_tps_all: list[float] = []
    cand_verify_p99_all: list[float] = []
    cand_metal_gib_all: list[float] = []
    cand_acc_drops_pp: list[float] = []

    for t in parsed_tetrads:
        if not t.workload_id or t.workload_id in seen_wids:
            membership_errors.append(f"duplicate/empty workload_id {t.workload_id!r}")
        seen_wids.add(t.workload_id)
        w_spec = (workloads_by_id or {}).get(t.workload_id)
        if workloads_by_id is not None and w_spec is None:
            membership_errors.append(
                f"workload {t.workload_id!r} not in frozen manifest cell"
            )
        if w_spec is not None:
            tsha = str(w_spec.get("tokens_sha256", ""))
            if tsha and tsha in seen_prompt_hashes:
                membership_errors.append(f"duplicate workload tokens_sha256 {tsha!r}")
            if tsha:
                seen_prompt_hashes.add(tsha)
            if t.order != w_spec.get("order"):
                membership_errors.append(
                    f"workload {t.workload_id!r} order {t.order!r} != manifest {w_spec.get('order')!r}"
                )

        tetrad_noisy = bool(t.thermally_inconclusive)
        if not t.attempts:
            env_invalid_reasons.append(f"{t.workload_id}: missing attempt records")
        else:
            last_attempt = t.attempts[-1]
            if not last_attempt.quiet:
                tetrad_noisy = True
            if last_attempt.slot_windows is None or len(last_attempt.slot_windows) != 4:
                env_invalid_reasons.append(
                    f"{t.workload_id}: missing 4 per-slot environment_windows"
                )
            else:
                a_idx = 0
                b_idx = 0
                ordered_samples: list[RunSample] = []
                for arm_letter in t.order:
                    if arm_letter == "A":
                        ordered_samples.append(t.base_runs[a_idx])
                        a_idx += 1
                    else:
                        ordered_samples.append(t.cand_runs[b_idx])
                        b_idx += 1
                for sw_idx, sw in enumerate(last_attempt.slot_windows):
                    slot_ok = ordered_samples[sw_idx].ok
                    err = validate_environment_window(
                        sw,
                        require_decode_samples=bool(slot_ok) and not tetrad_noisy,
                        min_raw_samples=min_raw_samples if not diagnostic else 1,
                        min_decode_samples=min_decode_samples if not diagnostic else 1,
                    )
                    if err is not None:
                        env_invalid_reasons.append(f"{t.workload_id}: {err}")
                    elif not bool(sw.get("quiet", False)) or not bool(
                        sw.get("thermal_ok", False)
                    ):
                        tetrad_noisy = True
        if tetrad_noisy:
            thermally_inconclusive += 1

        base_ok_this = True
        for r in t.base_runs:
            reason = _sample_failure_reason(
                r,
                arm=base_arm,
                workload_spec=w_spec,
                expected_build_id=expected_base_build_id,
            )
            if reason is None:
                base_admitted_slots += 1
            else:
                base_ok_this = False
                if _is_verified_memory_capacity_refusal(
                    r, expected_build_id=expected_base_build_id
                ):
                    base_capacity_refusals += 1
                else:
                    base_noncapacity_faults.append(f"{t.workload_id}: base {reason}")

        cand_ok_this = True
        for r in t.cand_runs:
            reason = _sample_failure_reason(
                r,
                arm=cand_arm,
                workload_spec=w_spec,
                expected_build_id=expected_cand_build_id,
            )
            if reason is not None:
                cand_ok_this = False
                if _classify_sample_infra_fault(reason) is not None:
                    cand_infra_faults.append(f"{t.workload_id}: cand infra {reason}")
                else:
                    cand_faults.append(f"{t.workload_id}: cand {reason}")
            else:
                cand_tps_all.append(r.tokens_per_second)
                if (
                    r.verify_burst_emit_gap_p99_ms is not None
                    and r.verify_burst_emit_gap_p99_ms > 0.0
                ):
                    cand_verify_p99_all.append(r.verify_burst_emit_gap_p99_ms)
                if r.metal_gib is not None:
                    cand_metal_gib_all.append(r.metal_gib)

        if base_ok_this and cand_ok_this and not tetrad_noisy:
            d_tps = 0.5 * (
                math.log(
                    t.cand_runs[0].tokens_per_second / t.base_runs[0].tokens_per_second
                )
                + math.log(
                    t.cand_runs[1].tokens_per_second / t.base_runs[1].tokens_per_second
                )
            )
            decode_log_ratios.append(d_tps)
            b_v = [r.verify_burst_emit_gap_p99_ms for r in t.base_runs]
            c_v = [r.verify_burst_emit_gap_p99_ms for r in t.cand_runs]
            if all(v is not None and v > 0.0 for v in (*b_v, *c_v)):
                assert (
                    b_v[0] is not None
                    and b_v[1] is not None
                    and c_v[0] is not None
                    and c_v[1] is not None
                )
                verify_log_ratios.append(
                    0.5 * (math.log(c_v[0] / b_v[0]) + math.log(c_v[1] / b_v[1]))
                )
            b_accs = [r.acceptance_rate for r in t.base_runs]
            c_accs = [r.acceptance_rate for r in t.cand_runs]
            if all(a is not None for a in (*b_accs, *c_accs)):
                assert (
                    b_accs[0] is not None
                    and b_accs[1] is not None
                    and c_accs[0] is not None
                    and c_accs[1] is not None
                )
                b_mean = 0.5 * (b_accs[0] + b_accs[1])
                c_mean = 0.5 * (c_accs[0] + c_accs[1])
                cand_acc_drops_pp.append((b_mean - c_mean) * 100.0)

    # Require exact 1-to-1 completion of ALL frozen manifest workloads when workloads_by_id is provided.
    missing_manifest_wids = (
        sorted(set(workloads_by_id) - seen_wids) if workloads_by_id is not None else []
    )
    if missing_manifest_wids and not diagnostic:
        return {
            "stage_a_status": "HOLD_INCOMPLETE",
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": (
                f"cell completed {len(seen_wids)}/{len(workloads_by_id or {})} frozen "
                f"manifest workloads (missing {missing_manifest_wids[:3]})"
            ),
            "missing_workloads": missing_manifest_wids,
            "n_total": n_total,
        }

    # Strict precedence inside cell evaluation:
    # 1. Baseline faults / mixed admission > 2. Membership/Env/Candidate FAIL > 3. Thermal > 4. Stage B.
    if base_noncapacity_faults:
        return {
            "stage_a_status": "BLOCKED_BASELINE_FAULT",
            "status": "BLOCKED_BASELINE_FAULT",
            "pass": False,
            "baseline_faults": base_noncapacity_faults,
            "candidate_faults": cand_faults,
            "n_total": n_total,
        }
    if base_capacity_refusals > 0:
        if not allow_capacity_rescue:
            return {
                "stage_a_status": "BLOCKED_BASELINE_FAULT",
                "status": "BLOCKED_BASELINE_FAULT",
                "pass": False,
                "reason": "baseline capacity refusal on required baseline-feasible cell",
                "baseline_capacity_refusals": base_capacity_refusals,
                "baseline_admitted_slots": base_admitted_slots,
                "n_total": n_total,
            }
        if base_admitted_slots > 0:
            # Mixed admitted + refused baseline slots NEVER erase speed data into Capacity-Only Rescue.
            return {
                "stage_a_status": "BLOCKED_MIXED_BASELINE_ADMISSION",
                "status": "BLOCKED_MIXED_BASELINE_ADMISSION",
                "pass": False,
                "reason": (
                    f"mixed baseline admission: {base_admitted_slots} admitted and "
                    f"{base_capacity_refusals} refused slots"
                ),
                "baseline_admitted_slots": base_admitted_slots,
                "baseline_capacity_refusals": base_capacity_refusals,
                "n_total": n_total,
            }
        if membership_errors:
            return {
                "stage_a_status": "FAIL_MEMBERSHIP",
                "status": "FAIL",
                "pass": False,
                "membership_errors": membership_errors,
                "n_total": n_total,
            }
        if env_invalid_reasons:
            return {
                "stage_a_status": "FAIL_ENVIRONMENT_INVALID",
                "status": "FAIL",
                "pass": False,
                "env_errors": env_invalid_reasons,
                "n_total": n_total,
            }
        if cand_infra_faults:
            return {
                "stage_a_status": "FAIL_INFRA_FAULT",
                "status": "FAIL",
                "pass": False,
                "infra_faults": cand_infra_faults,
                "n_total": n_total,
            }
        if thermally_inconclusive > 0:
            return {
                "stage_a_status": "THERMALLY_INCONCLUSIVE",
                "status": "THERMALLY_INCONCLUSIVE",
                "pass": False,
                "thermally_inconclusive_tetrads": thermally_inconclusive,
                "n_total": n_total,
            }
        if cand_faults:
            return {
                "stage_a_status": "FAIL_CANDIDATE_COMPLETION",
                "status": "FAIL",
                "pass": False,
                "candidate_faults": cand_faults,
                "n_total": n_total,
            }
        # 100% deterministic baseline MemoryGovernor refusal + 100% candidate completion -> Capacity-Only Rescue.
        sorted_tps = sorted(cand_tps_all)
        return {
            "stage_a_status": "CAPACITY_ONLY_RESCUE",
            "status": "CAPACITY_ONLY_RESCUE",
            "pass": True,
            "n_total": n_total,
            "baseline_capacity_refusals": base_capacity_refusals,
            "candidate_completion_rate": 1.0,
            "candidate_median_tps": _percentile(sorted_tps, 0.5)
            if sorted_tps
            else None,
            "candidate_iqr_tps": (
                (_percentile(sorted_tps, 0.75) - _percentile(sorted_tps, 0.25))
                if sorted_tps
                else None
            ),
            "candidate_verify_burst_emit_gap_p99_median_ms": (
                statistics.median(cand_verify_p99_all) if cand_verify_p99_all else None
            ),
            "candidate_metal_gib_max": (
                max(cand_metal_gib_all) if cand_metal_gib_all else None
            ),
        }

    # Environment, membership, infra, and thermal checks MUST precede candidate-only failure!
    if membership_errors:
        return {
            "stage_a_status": "FAIL_MEMBERSHIP",
            "status": "FAIL",
            "pass": False,
            "errors": membership_errors,
            "n_total": n_total,
        }
    if env_invalid_reasons:
        return {
            "stage_a_status": "FAIL_ENVIRONMENT_INVALID",
            "status": "FAIL",
            "pass": False,
            "errors": env_invalid_reasons,
            "n_total": n_total,
        }
    if cand_infra_faults:
        return {
            "stage_a_status": "FAIL_INFRA_FAULT",
            "status": "FAIL",
            "pass": False,
            "infra_faults": cand_infra_faults,
            "n_total": n_total,
        }
    if thermally_inconclusive > 0:
        return {
            "stage_a_status": "THERMALLY_INCONCLUSIVE",
            "status": "THERMALLY_INCONCLUSIVE",
            "pass": False,
            "thermally_inconclusive_tetrads": thermally_inconclusive,
            "n_total": n_total,
        }
    if cand_faults:
        return {
            "stage_a_status": "FAIL_CANDIDATE_COMPLETION",
            "status": "FAIL",
            "pass": False,
            "candidate_faults": cand_faults,
            "n_total": n_total,
        }

    if len(decode_log_ratios) != n_total:
        return {
            "stage_a_status": "FAIL",
            "status": "FAIL",
            "pass": False,
            "reason": f"incomplete paired tetrads ({len(decode_log_ratios)}/{n_total})",
        }

    tps_ci = bootstrap_mean_ci(
        decode_log_ratios,
        alpha=alpha_adj,
        draws=draws,
        seed=seed,
        exp_transform=True,
    )
    tps_nom_95 = bootstrap_mean_ci(
        decode_log_ratios,
        alpha=0.05,
        draws=draws,
        seed=seed + 100,
        exp_transform=True,
    )
    tps_sign_p = exact_two_sided_sign_test_p(decode_log_ratios)

    if tps_ci["ci_low"] >= MIN_DECODE_RATIO:
        tps_gate = "PASS"
    elif tps_ci["ci_low"] < MIN_DECODE_RATIO <= tps_ci["ci_high"]:
        tps_gate = "INCONCLUSIVE"
    else:
        tps_gate = "FAIL"

    verify_ci: dict[str, Any] | None = None
    verify_gate = "MISSING"
    if len(verify_log_ratios) == n_total:
        verify_ci = bootstrap_mean_ci(
            verify_log_ratios,
            alpha=alpha_adj,
            draws=draws,
            seed=seed + 1,
            exp_transform=True,
        )
        if verify_ci["ci_high"] <= MAX_VERIFY_P99_RATIO:
            verify_gate = "PASS"
        elif verify_ci["ci_low"] <= MAX_VERIFY_P99_RATIO < verify_ci["ci_high"]:
            verify_gate = "INCONCLUSIVE"
        else:
            verify_gate = "FAIL"

    # Enforce DFlash-2 / assistant acceptance drop <= 2.0 pp directly from real generation tetrads.
    acc_ci: dict[str, Any] | None = None
    acc_gate = "MISSING"
    if len(cand_acc_drops_pp) == n_total:
        acc_ci = bootstrap_mean_ci(
            cand_acc_drops_pp, alpha=alpha_adj, draws=draws, seed=seed + 2
        )
        if acc_ci["ci_high"] <= MAX_ACCEPTANCE_DROP_PP:
            acc_gate = "PASS"
        elif acc_ci["ci_low"] <= MAX_ACCEPTANCE_DROP_PP < acc_ci["ci_high"]:
            acc_gate = "INCONCLUSIVE"
        else:
            acc_gate = "FAIL"

    gates = {
        "decode_ratio": tps_gate,
        "verify_burst_emit_gap_p99_ratio": verify_gate,
        "acceptance_drop_pp": acc_gate,
    }
    if any(v == "FAIL" for v in gates.values()):
        status = "FAIL"
    elif any(v == "MISSING" for v in gates.values()):
        status = "HOLD_INCOMPLETE"
    elif any(v == "INCONCLUSIVE" for v in gates.values()):
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "stage_a_status": "PASS",
        "status": status,
        "pass": status == "PASS",
        "n_completed": len(decode_log_ratios),
        "n_total": n_total,
        "alpha_adj": alpha_adj,
        "actual_bootstrap_draws": draws,
        "decode_ratio": tps_ci,
        "decode_ratio_nominal_95_descriptive": tps_nom_95,
        "decode_sign_test_p_descriptive": tps_sign_p,
        "verify_burst_emit_gap_p99_ratio": verify_ci,
        "acceptance_drop_pp": acc_ci,
        "sigma_d_hat": tps_ci["sd_log"],
        "checks": gates,
    }


def evaluate_capacity_cell(
    receipt: dict[str, Any],
    *,
    cell_kind: str,
    expected_arm_id: str | None = None,
    expected_cand_build_id: str | None = None,
    expected_base_build_id: str | None = None,
    expected_kv_format: str | None = None,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Validate `1m` and `4x256k` capacity cells strictly from real in-overlap Status.cpp fields."""
    if cell_kind not in ("1m", "4x256k"):
        raise ValueError(f"unknown capacity cell_kind: {cell_kind!r}")
    runs = receipt.get("runs")
    if not isinstance(runs, list) or not runs:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "reason": f"capacity cell {cell_kind} has no runs",
        }
    failures: list[str] = []
    thermally_noisy = False
    if not diagnostic:
        env_win = receipt.get("environment_window")
        err = validate_environment_window(
            env_win,
            require_decode_samples=True,
            min_raw_samples=MIN_ENV_RAW_SAMPLES,
            min_decode_samples=MIN_ENV_DECODE_SAMPLES,
        )
        if err is not None:
            failures.append(f"capacity environment_window invalid: {err}")
        elif not bool(env_win.get("quiet", False)) or not bool(
            env_win.get("thermal_ok", False)
        ):
            thermally_noisy = True

    arm_id = str(receipt.get("arm_id") or "")
    if arm_id not in ARM_CONFIGS:
        failures.append(f"capacity cell missing valid arm_id: {arm_id!r}")
    elif expected_arm_id is not None and arm_id != expected_arm_id:
        failures.append(
            f"capacity cell arm_id={arm_id!r} != locked {expected_arm_id!r}"
        )

    for idx, r in enumerate(runs):
        pt = _require_nonneg_int(r, "prompt_tokens_actual")
        ot = _require_nonneg_int(r, "completion_tokens_actual")
        try:
            validate_workload_budget(
                pt, ot, context_id=cell_kind, diagnostic=diagnostic
            )
            if (
                not diagnostic
                and cell_kind == "4x256k"
                and ot != CAPACITY_4X256K_OUTPUT_TOKENS
            ):
                raise ValueError(
                    f"confirmatory 4x256k requires completion_tokens={CAPACITY_4X256K_OUTPUT_TOKENS}, got {ot}"
                )
        except ValueError as err:
            failures.append(f"run[{idx}]: {err}")
        if not _require_bool(r, "ok"):
            failures.append(f"run[{idx}] failed: {r.get('failure_kind')}")
        if _require_nonneg_int(r, "spill_read_failures_delta") > 0:
            failures.append(f"run[{idx}] recorded spill read failures")
        if expected_cand_build_id is not None:
            rb = r.get("runtime_build_id_observed")
            if rb != expected_cand_build_id:
                failures.append(
                    f"run[{idx}] runtime_build_id_observed={rb!r} != {expected_cand_build_id!r}"
                )
        if expected_kv_format is not None:
            rf = r.get("kv_format_observed")
            if rf != expected_kv_format:
                failures.append(
                    f"run[{idx}] kv_format_observed={rf!r} != {expected_kv_format!r}"
                )
        g_kv = r.get("global_kv_physical_bytes")
        if not _is_strict_int(g_kv) or g_kv <= 0:
            failures.append(
                f"run[{idx}] missing positive physical global_kv_physical_bytes: {g_kv!r}"
            )

    kv_reduction: float | None = None
    if cell_kind == "4x256k":
        if len(runs) < CAPACITY_4X256K_LANES:
            failures.append(
                f"4x256k requires >= {CAPACITY_4X256K_LANES} concurrent lanes, got {len(runs)}"
            )
        else:
            starts = [_require_nonneg_int(r, "engine_start_ns") for r in runs[:4]]
            dones = [_require_nonneg_int(r, "engine_done_ns") for r in runs[:4]]
            lanes = {_require_nonneg_int(r, "engine_lane") for r in runs[:4]}
            b4_deltas = [_require_nonneg_int(r, "b4_batches_delta") for r in runs[:4]]
            if max(starts) >= min(dones):
                failures.append("4x256k lanes did not overlap simultaneously")
            if len(lanes) < CAPACITY_4X256K_LANES:
                failures.append(
                    f"4x256k used {len(lanes)} distinct lanes, need {CAPACITY_4X256K_LANES}"
                )
            if max(b4_deltas) <= 0:
                failures.append(
                    "4x256k missing positive scheduler.decode_batches_by_width.b4 delta"
                )

        # Require in-overlap Status.cpp snapshot (sampled while active_lanes == 4 and 0 lanes finished).
        cand_status = receipt.get("in_overlap_status_snapshot")
        if not isinstance(cand_status, dict):
            failures.append(
                "4x256k missing required in_overlap_status_snapshot (must sample during 4-lane overlap)"
            )
            cand_kv = None
        else:
            active_lanes_obs = _strict_int_field(cand_status, "state.active_lanes")
            finished_at_sample = receipt.get("in_overlap_finished_lanes")
            if active_lanes_obs is None or active_lanes_obs < CAPACITY_4X256K_LANES:
                failures.append(
                    f"4x256k in_overlap_status_snapshot state.active_lanes={active_lanes_obs!r} < 4"
                )
            if not _is_strict_int(finished_at_sample) or finished_at_sample != 0:
                failures.append(
                    f"4x256k in_overlap_finished_lanes={finished_at_sample!r} must be 0 during overlap"
                )
            if expected_cand_build_id is not None:
                c_bid = dig(cand_status, "identity.cache.build_id")
                if c_bid != expected_cand_build_id:
                    failures.append(
                        f"4x256k candidate snapshot build_id={c_bid!r} != {expected_cand_build_id!r}"
                    )
            if expected_kv_format is not None:
                c_fmt = dig(cand_status, "identity.kv.format")
                if c_fmt != expected_kv_format:
                    failures.append(
                        f"4x256k candidate snapshot kv_format={c_fmt!r} != {expected_kv_format!r}"
                    )
            cand_kv = None
            if arm_id in ARM_CONFIGS:
                try:
                    cand_kv = extract_physical_global_kv_bytes(
                        cand_status, arm=ARM_CONFIGS[arm_id]
                    )["total_global_kv_bytes"]
                except ValueError as err:
                    failures.append(f"in_overlap_status_snapshot invalid: {err}")

        # Resident physical global-KV strictly from comparable KV-only accounting.
        # NEVER compare candidate KV bytes against whole-engine StartFailed required_bytes (which includes weights!).
        res_status = receipt.get("resident_in_overlap_status_snapshot") or receipt.get(
            "resident_status_snapshot"
        )
        res_kv: int | None = None
        kv_ram_reduction_verified = False
        unverified_kv_reason: str | None = None
        base_arm = ARM_CONFIGS[
            required_baseline_arm_id(arm_id)
            if arm_id in ARM_CONFIGS
            else "stock_resident_int8"
        ]
        if isinstance(res_status, dict):
            if expected_base_build_id is not None:
                r_bid = dig(res_status, "identity.cache.build_id")
                if r_bid != expected_base_build_id:
                    failures.append(
                        f"4x256k resident snapshot build_id={r_bid!r} != {expected_base_build_id!r}"
                    )
            if expected_kv_format is not None:
                r_fmt = dig(res_status, "identity.kv.format")
                if r_fmt != expected_kv_format:
                    failures.append(
                        f"4x256k resident snapshot kv_format={r_fmt!r} != {expected_kv_format!r}"
                    )
            try:
                res_kv = extract_physical_global_kv_bytes(res_status, arm=base_arm)[
                    "total_global_kv_bytes"
                ]
                kv_ram_reduction_verified = True
            except ValueError as err:
                failures.append(f"resident_status_snapshot invalid: {err}")
        elif receipt.get("resident_memory_governor_refusal") is True:
            if expected_base_build_id is not None:
                ref_bid = receipt.get("resident_build_id_observed")
                if ref_bid != expected_base_build_id:
                    failures.append(
                        f"4x256k resident refusal build_id={ref_bid!r} != {expected_base_build_id!r}"
                    )
            # Whole-engine refusal confirms admission refusal ONLY; KV-only reduction requires
            # explicit verified KV-only extent-rounded bytes (excluding target/draft weights).
            kv_only_b = receipt.get("resident_kv_only_bytes")
            kv_only_verified = receipt.get("resident_kv_only_verified") is True
            if kv_only_verified and _is_strict_int(kv_only_b) and kv_only_b > 0:
                res_kv = kv_only_b
                kv_ram_reduction_verified = True
            else:
                unverified_kv_reason = (
                    "4x256k resident refusal lacks verified KV-only baseline accounting "
                    "(whole-engine StartFailed required_bytes includes weights and is not comparable)"
                )
        else:
            unverified_kv_reason = "4x256k requires resident_in_overlap_status_snapshot or verified KV-only refusal accounting"

        if res_kv is not None and cand_kv is not None and kv_ram_reduction_verified:
            kv_reduction = float(res_kv - cand_kv) / float(res_kv)
            if kv_reduction < CAPACITY_4X256K_KV_REDUCTION_MIN:
                failures.append(
                    f"4x256k physical global-KV RAM reduction {kv_reduction:.3f} < "
                    f"{CAPACITY_4X256K_KV_REDUCTION_MIN:.2f}"
                )

    if cell_kind == "1m":
        kv_ram_reduction_verified = True
        unverified_kv_reason = None
        cand_status_1m = receipt.get("candidate_status_snapshot")
        if not isinstance(cand_status_1m, dict) or arm_id not in ARM_CONFIGS:
            failures.append(
                "1m capacity cell missing required real Status.cpp candidate_status_snapshot"
            )
        else:
            if expected_cand_build_id is not None:
                c_bid = dig(cand_status_1m, "identity.cache.build_id")
                if c_bid != expected_cand_build_id:
                    failures.append(
                        f"1m snapshot build_id={c_bid!r} != {expected_cand_build_id!r}"
                    )
            if expected_kv_format is not None:
                c_fmt = dig(cand_status_1m, "identity.kv.format")
                if c_fmt != expected_kv_format:
                    failures.append(
                        f"1m snapshot kv_format={c_fmt!r} != {expected_kv_format!r}"
                    )
            try:
                extract_physical_global_kv_bytes(
                    cand_status_1m, arm=ARM_CONFIGS[arm_id]
                )
            except ValueError as err:
                failures.append(f"1m candidate_status_snapshot invalid: {err}")

    if failures:
        status = "FAIL"
    elif cell_kind == "4x256k" and not kv_ram_reduction_verified:
        status = "HOLD_UNVERIFIED_KV_MEMORY"
    elif thermally_noisy:
        status = "THERMALLY_INCONCLUSIVE"
    else:
        status = "PASS"
    return {
        "status": status,
        "pass": status == "PASS",
        "cell_kind": cell_kind,
        "kv_reduction_fraction": kv_reduction,
        "kv_ram_reduction_verified": (
            kv_ram_reduction_verified if cell_kind == "4x256k" else True
        ),
        "unverified_kv_reason": unverified_kv_reason if cell_kind == "4x256k" else None,
        "failures": failures,
    }


def extract_serving_status_snapshots(
    raw_records: Sequence[Any],
) -> list[dict[str, Any]]:
    """Unwrap `dev/benchmarks/serving/clients.py` `{"t": ..., "status": {...}}` JSONL lines."""
    out: list[dict[str, Any]] = []
    for rec in raw_records:
        if not isinstance(rec, dict):
            continue
        inner = rec.get("status")
        if isinstance(inner, dict):
            out.append(inner)
        else:
            out.append(rec)
    return out


def load_serving_scenario_part_snapshots(
    run_dir: Path,
    label: str,
    meta: dict[str, Any],
    *,
    scenario: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load per-part `<part_label>.status.jsonl` files matching `dev/benchmarks/serving/check.py`."""
    raw_parts = meta.get("parts")
    if isinstance(raw_parts, list) and raw_parts:
        part_labels = [
            str(p["label"])
            for p in raw_parts
            if isinstance(p, dict) and isinstance(p.get("label"), str) and p["label"]
        ]
    elif scenario == "load":
        part_labels = []
    else:
        part_labels = [label]

    by_part: dict[str, list[dict[str, Any]]] = {}
    flat: list[dict[str, Any]] = []
    for plabel in part_labels:
        spath = run_dir / f"{plabel}.status.jsonl"
        recs: list[dict[str, Any]] = []
        if spath.is_file():
            for line in spath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    recs.append(json.loads(line, parse_constant=_reject_json_constant))
        by_part[plabel] = recs
        flat.extend(recs)
    return by_part, flat


def evaluate_serving_gates(
    serving_receipts: dict[str, Any],
    *,
    locked_arm: ArmConfig | None = None,
    expected_cand_build_id: str | None = None,
) -> dict[str, Any]:
    """Parse and verify raw `dev/benchmarks/serving` artifacts & per-part `/status` DC-Box route proof."""
    if not isinstance(serving_receipts, dict):
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "missing_scenarios": list(REQUIRED_SERVING_SCENARIOS),
            "failures": ["serving_receipts must be a dict"],
        }
    missing = [s for s in REQUIRED_SERVING_SCENARIOS if s not in serving_receipts]
    if missing:
        return {
            "status": "HOLD_INCOMPLETE",
            "pass": False,
            "missing_scenarios": missing,
            "failures": [],
        }
    failures: list[str] = []
    for scenario in REQUIRED_SERVING_SCENARIOS:
        rec = serving_receipts[scenario]
        if not isinstance(rec, dict):
            failures.append(f"{scenario}: receipt must be a JSON object")
            continue
        meta = rec.get("meta")
        out_text = rec.get("out_text")
        check_exit = rec.get("check_exit_code")
        check_stdout = rec.get("check_stdout")
        metrics = rec.get("parsed_metrics")
        raw_by_part = rec.get("status_snapshots_by_part")
        raw_snapshots = rec.get("status_snapshots")

        if (
            not isinstance(meta, dict)
            or not isinstance(out_text, str)
            or not _is_strict_int(check_exit)
            or not isinstance(check_stdout, str)
            or not isinstance(metrics, dict)
        ):
            failures.append(
                f"{scenario}: missing raw serving artifacts (meta, out_text, check_exit_code, "
                f"check_stdout, parsed_metrics)"
            )
            continue

        # Resolve per-part snapshots (`load` requires every declared part in meta["parts"], e.g. -n1/-n2/-n4).
        declared_parts_raw = meta.get("parts")
        declared_part_labels: list[str] = []
        if isinstance(declared_parts_raw, list) and declared_parts_raw:
            for p_idx, p in enumerate(declared_parts_raw):
                if (
                    not isinstance(p, dict)
                    or not isinstance(p.get("label"), str)
                    or not p["label"]
                ):
                    failures.append(
                        f"{scenario}: meta.parts[{p_idx}] missing valid string label"
                    )
                else:
                    declared_part_labels.append(str(p["label"]))
        elif scenario == "load":
            failures.append(
                f"{scenario}: multi-part load scenario requires non-empty meta['parts']"
            )
            continue

        part_snapshots_map: dict[str, list[dict[str, Any]]] = {}
        if declared_part_labels:
            if isinstance(raw_by_part, dict):
                for plabel in declared_part_labels:
                    part_raw = raw_by_part.get(plabel)
                    part_snaps = (
                        extract_serving_status_snapshots(part_raw)
                        if isinstance(part_raw, list)
                        else []
                    )
                    if not part_snaps:
                        failures.append(
                            f"{scenario}: missing or empty status snapshots for declared part {plabel!r}"
                        )
                    else:
                        part_snapshots_map[plabel] = part_snaps
            elif len(declared_part_labels) == 1 and isinstance(raw_snapshots, list):
                snaps_one = extract_serving_status_snapshots(raw_snapshots)
                if not snaps_one:
                    failures.append(
                        f"{scenario}: empty status snapshots for part {declared_part_labels[0]!r}"
                    )
                else:
                    part_snapshots_map[declared_part_labels[0]] = snaps_one
            else:
                failures.append(
                    f"{scenario}: multi-part scenario ({declared_part_labels}) requires "
                    f"status_snapshots_by_part keyed by every part label"
                )
        else:
            snaps_flat = (
                extract_serving_status_snapshots(raw_snapshots)
                if isinstance(raw_snapshots, list)
                else []
            )
            if not snaps_flat:
                failures.append(f"{scenario}: missing non-empty status_snapshots")
            else:
                part_snapshots_map[str(meta.get("label") or scenario)] = snaps_flat

        if meta.get("scenario") != scenario:
            failures.append(
                f"{scenario}: meta.scenario={meta.get('scenario')!r} != {scenario!r}"
            )
        if out_text.rstrip().rpartition("\n")[2] != "DONE":
            failures.append(f"{scenario}: LABEL.out did not end with DONE")
        if check_exit != 0:
            failures.append(f"{scenario}: serving check.py exited {check_exit}")
        check_lines = [
            line.strip() for line in check_stdout.splitlines() if line.strip()
        ]
        if any(
            line.startswith(("FAIL ", "INVALID ")) for line in check_lines
        ) or not any(line == "check: PASS" for line in check_lines):
            failures.append(f"{scenario}: serving check.py reported FAIL/INVALID")

        # Verify live /status snapshots on EVERY declared part proved the locked DC-Box arm served G4/G8/G9.
        for plabel, part_snaps in part_snapshots_map.items():
            saw_spill_activity = False
            for s_idx, snap in enumerate(part_snaps):
                if not isinstance(snap, dict):
                    failures.append(
                        f"{scenario}[{plabel}]: status_snapshots[{s_idx}] not a dict"
                    )
                    break
                if expected_cand_build_id is not None:
                    s_bid = dig(snap, "identity.cache.build_id")
                    if s_bid != expected_cand_build_id:
                        failures.append(
                            f"{scenario}[{plabel}]: status snapshot build_id={s_bid!r} != {expected_cand_build_id!r}"
                        )
                        break
                if locked_arm is not None:
                    s_fmt = dig(snap, "identity.kv.format")
                    if s_fmt != locked_arm.kv_format:
                        failures.append(
                            f"{scenario}[{plabel}]: status snapshot kv.format={s_fmt!r} != {locked_arm.kv_format!r}"
                        )
                        break
                    if locked_arm.kind == "dcbox":
                        s_mode = dig(snap, "kv_spill.dcbox_mode")
                        s_far = _strict_int_field(snap, "kv_spill.dcbox_far_boxes")
                        s_dense = _strict_int_field(snap, "kv_spill.dense_pages")
                        s_max_ctx = _strict_int_field(snap, "maximum_context_tokens")
                        if s_mode != locked_arm.dcbox_mode:
                            failures.append(
                                f"{scenario}[{plabel}]: status kv_spill.dcbox_mode={s_mode!r} != "
                                f"{locked_arm.dcbox_mode!r}"
                            )
                            break
                        if locked_arm.dcbox_far_boxes_by_context and (
                            s_max_ctx is None or s_max_ctx <= 0
                        ):
                            failures.append(
                                f"{scenario}[{plabel}]: context-scaled arm requires positive "
                                f"maximum_context_tokens in /status snapshot"
                            )
                            break
                        exp_far = locked_arm.effective_dcbox_far_boxes(s_max_ctx)
                        if s_far != exp_far:
                            failures.append(
                                f"{scenario}[{plabel}]: status kv_spill.dcbox_far_boxes={s_far!r} != "
                                f"{exp_far!r} (maximum_context_tokens={s_max_ctx!r})"
                            )
                            break
                        if s_dense != DCBOX_DENSE_PAGES:
                            failures.append(
                                f"{scenario}[{plabel}]: status kv_spill.dense_pages={s_dense!r} != {DCBOX_DENSE_PAGES}"
                            )
                            break
                bc_read = _strict_int_field(snap, "kv_spill.block_cache.read") or 0
                hs_pages = _strict_int_field(snap, "kv_spill.history_stream.pages") or 0
                if bc_read > 0 or hs_pages > 0:
                    saw_spill_activity = True
            if (
                locked_arm is not None
                and locked_arm.kind == "dcbox"
                and not saw_spill_activity
            ):
                failures.append(
                    f"{scenario}[{plabel}]: serving /status snapshots recorded zero DC-Box spill activity"
                )

        # G4: stall guard
        max_gap_s = _require_finite_float(metrics, "max_client_gap_s")
        p99_gap_s = _require_finite_float(metrics, "p99_client_gap_s")
        assert max_gap_s is not None and p99_gap_s is not None
        if max_gap_s > SERVING_GAP_MAX_S:
            failures.append(f"{scenario}: G4 max_client_gap_s={max_gap_s} > 10.0")
        if scenario == "churn" and p99_gap_s > SERVING_CHURN_GAP_P99_S:
            failures.append(f"{scenario}: G4 churn p99_client_gap_s={p99_gap_s} > 5.0")

        # G8: server health, zero restarts, clean stop, tick budget
        if _require_nonneg_int(metrics, "restarts") > 0:
            failures.append(f"{scenario}: G8 engine restarted")
        if _require_nonneg_int(metrics, "failed_requests") > 0:
            failures.append(f"{scenario}: G8 failed requests > 0")
        if _require_nonneg_int(metrics, "unanswered_requests") > 0:
            failures.append(f"{scenario}: G8 unanswered requests > 0")
        if _require_nonneg_int(metrics, "metal_failures") > 0:
            failures.append(f"{scenario}: G8 metal failures > 0")
        max_tick = _require_finite_float(metrics, "max_tick_ms")
        assert max_tick is not None
        if max_tick > SERVING_MAX_TICK_MS:
            failures.append(f"{scenario}: G8 max_tick_ms={max_tick} > 5000")
        if not _require_bool(metrics, "clean_stop"):
            failures.append(f"{scenario}: G8 server did not stop cleanly on SIGINT")

        # G9: memory bookkeeping
        if _require_nonneg_int(metrics, "owed_bytes_end") > 0:
            failures.append(f"{scenario}: G9 owed_bytes_end > 0")
        if _require_nonneg_int(metrics, "account_sum_mismatches") > 0:
            failures.append(f"{scenario}: G9 memory_governor account sum mismatch")

    return {
        "status": "PASS" if not failures else "FAIL",
        "pass": not failures,
        "missing_scenarios": [],
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Dev screening (raw-receipt recomputation), dcbox_score_gqa probe & dev_lock.json
# ---------------------------------------------------------------------------

DCBOX_INDEXER_LINE_RE = re.compile(
    r"dcbox_score_gqa\s+1M\b.*?B=16\s+([0-9]+(?:\.[0-9]+)?)\s*ms,\s*B=32\s+([0-9]+(?:\.[0-9]+)?)\s*ms"
)


def run_dcbox_score_gqa_probe(
    indexer_binary: Path,
    metallib_path: Path,
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute `build/tests/dcbox-indexer <metallib>` and parse 1M B=16 vs B=32 median GPU ms."""
    if not indexer_binary.is_file():
        raise FileNotFoundError(f"dcbox-indexer binary not found: {indexer_binary}")
    if not metallib_path.is_file():
        raise FileNotFoundError(f"metallib not found: {metallib_path}")
    res = subprocess.run(
        [str(indexer_binary), str(metallib_path)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"dcbox-indexer exited {res.returncode}: {res.stderr[-300:] or res.stdout[-300:]}"
        )
    m = DCBOX_INDEXER_LINE_RE.search(res.stdout)
    if m is None or "dcbox_indexer_test: PASS" not in res.stdout:
        raise RuntimeError(
            f"could not parse dcbox_score_gqa 1M timing from stdout: {res.stdout[-300:]!r}"
        )
    b16_ms = float(m.group(1))
    b32_ms = float(m.group(2))
    if not (
        math.isfinite(b16_ms)
        and b16_ms > 0.0
        and math.isfinite(b32_ms)
        and b32_ms > 0.0
    ):
        raise RuntimeError(
            f"non-positive dcbox_score_gqa timing: B16={b16_ms}, B32={b32_ms}"
        )
    return {
        "exit_code": 0,
        "b16_ms": b16_ms,
        "b32_ms": b32_ms,
        "indexer_binary_sha256": sha256_file(indexer_binary),
        "metallib_sha256": sha256_file(metallib_path),
        "stdout_sha256": hashlib.sha256(res.stdout.encode("utf-8")).hexdigest(),
    }


class _DevBlockingFaultError(ValueError):
    """Internal marker for non-candidate blocking Dev faults (conflict/monitor/artifact/baseline/thermal/incomplete)."""

    def __init__(self, fault_class: str, message: str) -> None:
        super().__init__(message)
        self.fault_class = fault_class


class _DevCandidateInfeasibleError(ValueError):
    """Internal marker for demonstrated candidate-only infeasibility on a quiet, baseline-healthy cell."""


def _recompute_dev_arm_from_raw(
    arm_id: str,
    rec: dict[str, Any],
    *,
    dev_manifest: dict[str, Any],
    required_cells: Sequence[str],
    diagnostic: bool,
    draws: int,
    require_timing: bool = True,
) -> dict[str, Any]:
    """Recompute every Dev arm metric strictly from raw cell receipts, separating blocking faults from candidate infeasibility."""
    cfg = ARM_CONFIGS[arm_id]
    base_arm = ARM_CONFIGS[required_baseline_arm_id(arm_id)]
    base_bid = dev_manifest.get("stock_build_id")
    cand_bid = dev_manifest.get("candidate_build_id")
    alpha_dev = bonferroni_alpha(4)

    cells_raw = rec.get("cells")
    if not isinstance(cells_raw, dict) or not cells_raw:
        raise _DevBlockingFaultError(
            "incomplete",
            f"Dev arm {arm_id!r} missing raw per-cell receipts dict 'cells'",
        )

    missing_cells = [ck for ck in required_cells if ck not in cells_raw]
    if missing_cells:
        raise _DevBlockingFaultError(
            "incomplete",
            f"Dev arm {arm_id!r} missing required Dev cells: {missing_cells}",
        )

    decode_ratios: list[float] = []
    verify_ratios: list[float] = []
    acc_drops: list[float] = []
    mean_kls: list[float] = []
    cell_oracle_mean_kl: dict[str, float] = {}
    p99_kls: list[float] = []
    mean_dnlls: list[float] = []
    top1s: list[float] = []
    sigma_by_cell: dict[str, float] = {}
    total_workloads = 0
    cell_statuses: dict[str, str] = {}

    for ck in required_cells:
        c_rec = cells_raw[ck]
        if not isinstance(c_rec, dict):
            raise _DevBlockingFaultError(
                "incomplete", f"Dev arm {arm_id!r} cell {ck} receipt must be a dict"
            )
        m_cell = dev_manifest["cells"][ck]
        w_by_id = {str(w["workload_id"]): w for w in m_cell["workloads"]}
        doc_hashes = {
            str(w["document_id"]): str(w["tokens_sha256"]) for w in m_cell["workloads"]
        }

        raw_tets = c_rec.get("timing_tetrads")
        if require_timing:
            if not isinstance(raw_tets, list) or not raw_tets:
                raise _DevBlockingFaultError(
                    "incomplete",
                    f"Dev arm {arm_id!r} cell {ck} missing raw timing_tetrads",
                )
            t_eval = evaluate_timing_cell(
                raw_tets,
                base_arm=base_arm,
                cand_arm=cfg,
                alpha_adj=alpha_dev,
                min_tetrads=1 if diagnostic else DEV_WORKLOADS_PER_CELL,
                draws=draws,
                workloads_by_id=w_by_id,
                expected_base_build_id=base_bid,
                expected_cand_build_id=cand_bid,
                allow_capacity_rescue=False,
                min_raw_samples=1 if diagnostic else MIN_ENV_RAW_SAMPLES,
                min_decode_samples=1 if diagnostic else MIN_ENV_DECODE_SAMPLES,
                diagnostic=diagnostic,
            )
            t_status = str(t_eval.get("status", "FAIL"))
            t_stage_a = str(t_eval.get("stage_a_status", ""))
            cell_statuses[f"{ck}:timing"] = t_status
            if t_status in (
                "BLOCKED_BASELINE_FAULT",
                "BLOCKED_MIXED_BASELINE_ADMISSION",
            ):
                raise _DevBlockingFaultError(
                    "baseline",
                    f"Dev arm {arm_id!r} cell {ck} timing baseline fault: {t_status} "
                    f"({t_eval.get('reason', t_eval.get('baseline_faults', ''))})",
                )
            if t_status == "THERMALLY_INCONCLUSIVE":
                raise _DevBlockingFaultError(
                    "thermal",
                    f"Dev arm {arm_id!r} cell {ck} timing thermally inconclusive",
                )
            if t_stage_a == "FAIL_ENVIRONMENT_INVALID":
                raise _DevBlockingFaultError(
                    "monitor",
                    f"Dev arm {arm_id!r} cell {ck} invalid EnvMonitor window: {t_eval.get('errors')}",
                )
            if t_stage_a == "FAIL_INFRA_FAULT":
                raise _DevBlockingFaultError(
                    "monitor",
                    f"Dev arm {arm_id!r} cell {ck} harness/probe infra fault: {t_eval.get('infra_faults')}",
                )
            if t_stage_a == "FAIL_MEMBERSHIP":
                raise _DevBlockingFaultError(
                    "artifact",
                    f"Dev arm {arm_id!r} cell {ck} timing membership/artifact mismatch: {t_eval.get('errors')}",
                )
            if t_stage_a == "FAIL_CANDIDATE_COMPLETION":
                # Baseline succeeded and environment was quiet & thermally valid; candidate failed/OOMed.
                raise _DevCandidateInfeasibleError(
                    f"Dev arm {arm_id!r} cell {ck} demonstrated candidate failure: "
                    f"{t_eval.get('candidate_faults')}"
                )
            if t_status == "HOLD_INCOMPLETE":
                raise _DevBlockingFaultError(
                    "incomplete",
                    f"Dev arm {arm_id!r} cell {ck} timing incomplete: {t_eval.get('reason', '')}",
                )
            if (
                t_eval.get("decode_ratio") is None
                or t_eval.get("verify_burst_emit_gap_p99_ratio") is None
                or t_eval.get("acceptance_drop_pp") is None
            ):
                raise _DevBlockingFaultError(
                    "incomplete",
                    f"Dev arm {arm_id!r} cell {ck} missing required decode_ratio, "
                    f"verify_burst_emit_gap_p99_ratio, or acceptance_drop_pp",
                )
            decode_ratios.append(float(t_eval["decode_ratio"]["point"]))
            verify_ratios.append(
                float(t_eval["verify_burst_emit_gap_p99_ratio"]["point"])
            )
            acc_drops.append(float(t_eval["acceptance_drop_pp"]["point"]))
            sigma_by_cell[ck] = float(t_eval["sigma_d_hat"])
            total_workloads += int(t_eval["n_completed"])

        raw_ora = c_rec.get("oracle_docs")
        if not isinstance(raw_ora, list) or not raw_ora:
            raise _DevBlockingFaultError(
                "incomplete", f"Dev arm {arm_id!r} cell {ck} missing raw oracle_docs"
            )
        o_eval = evaluate_oracle_quality(
            raw_ora,
            alpha_adj=alpha_dev,
            min_docs=1 if diagnostic else DEV_WORKLOADS_PER_CELL,
            min_positions_per_doc=2 if diagnostic else ORACLE_MIN_POSITIONS_PER_DOC,
            min_scored_position=0 if diagnostic else COLD_SPILL_MIN_TOKEN_POS + 1,
            require_spill_proof=True,
            expected_doc_hashes=doc_hashes,
            expected_cand_build_id=cand_bid,
            expected_kv_format=cfg.kv_format,
            require_acceptance=require_timing,
            draws=draws,
        )
        o_status = str(o_eval.get("status", "FAIL"))
        cell_statuses[f"{ck}:oracle"] = o_status
        o_reason = str(o_eval.get("reason", ""))
        o_infra_cls = _classify_sample_infra_fault(o_reason)
        if o_status == "FAIL" and o_infra_cls is not None:
            raise _DevBlockingFaultError(
                o_infra_cls,
                f"Dev arm {arm_id!r} cell {ck} oracle infra/artifact fault: {o_reason}",
            )
        if o_status == "HOLD_INCOMPLETE" or "macro" not in o_eval:
            raise _DevBlockingFaultError(
                "incomplete",
                f"Dev arm {arm_id!r} cell {ck} oracle invalid/incomplete: "
                f"{o_eval.get('reason', o_status)}",
            )
        cell_kl = float(o_eval["macro"]["mean_kl"]["point"])
        mean_kls.append(cell_kl)
        cell_oracle_mean_kl[ck] = cell_kl
        p99_kls.append(float(o_eval["macro"]["doc_p99_kl"]["point"]))
        mean_dnlls.append(float(o_eval["macro"]["mean_dnll"]["point"]))
        top1s.append(float(o_eval["macro"]["top1_agreement"]["point"]))

    raw_sat = rec.get("saturation_records")
    if not isinstance(raw_sat, list) or not raw_sat:
        raise _DevBlockingFaultError(
            "incomplete", f"Dev arm {arm_id!r} missing raw saturation_records"
        )
    sat_grid = dev_manifest.get("saturation_grid") or {}
    expected_sat_cases = (
        list(sat_grid["case_ids"])
        if (
            not diagnostic
            and isinstance(sat_grid.get("case_ids"), list)
            and sat_grid["case_ids"]
        )
        else None
    )
    is_shuffled_ctrl = cfg.dcbox_mode == "shuffled"
    sat_eval = evaluate_saturation_curve(
        raw_sat,
        k_far_boxes=cfg.dcbox_far_boxes or 128,
        arm=cfg,
        diagnostic=diagnostic,
        expected_case_ids=expected_sat_cases,
        require_complete_grid=not diagnostic,
        enforce_positive_controls=(not diagnostic and not is_shuffled_ctrl),
        draws=draws,
    )
    sat_status = sat_eval.get("status")
    if sat_status == "BLOCKED_BASELINE_FAULT":
        raise _DevBlockingFaultError(
            "baseline",
            f"Dev arm {arm_id!r} saturation baseline fault: {sat_eval.get('baseline_faults')}",
        )
    if sat_status == "FAIL_INFRA_FAULT":
        first_inf = str((sat_eval.get("infra_faults") or [""])[0])
        inf_cls = _classify_sample_infra_fault(first_inf) or "monitor"
        raise _DevBlockingFaultError(
            inf_cls,
            f"Dev arm {arm_id!r} saturation infra/artifact fault: {sat_eval.get('infra_faults')}",
        )
    if sat_status == "FAIL_ENVIRONMENT_INVALID":
        raise _DevBlockingFaultError(
            "monitor",
            f"Dev arm {arm_id!r} saturation unmeasured/invalid environment: {sat_eval.get('env_errors')}",
        )
    if sat_status == "THERMALLY_INCONCLUSIVE":
        raise _DevBlockingFaultError(
            "thermal",
            f"Dev arm {arm_id!r} saturation thermal/noisy fault: {sat_eval.get('thermal_faults')}",
        )
    if sat_status == "FAIL_DEGENERATE_POSITIVE_CONTROL":
        raise _DevCandidateInfeasibleError(
            f"Dev arm {arm_id!r} failed positive-control recall floor: "
            f"{sat_eval.get('positive_control_failures')}"
        )
    if sat_status == "FAIL":
        raise _DevCandidateInfeasibleError(
            f"Dev arm {arm_id!r} saturation failed: {sat_eval.get('failures')}"
        )
    if not diagnostic and sat_status != "COMPLETE":
        raise _DevBlockingFaultError(
            "incomplete",
            f"Dev arm {arm_id!r} saturation grid incomplete: missing_cases={sat_eval.get('missing_case_ids')[:5]}, "
            f"missing_cold={sat_eval.get('missing_n_cold')}, missing_hot={sat_eval.get('missing_n_hot')}, "
            f"missing_dense={sat_eval.get('missing_n_dense')}",
        )

    return {
        "workloads_evaluated": total_workloads,
        "mean_kl": float(statistics.fmean(mean_kls)),
        "cell_oracle_mean_kl": cell_oracle_mean_kl,
        "doc_p99_kl": float(statistics.fmean(p99_kls)),
        "mean_dnll": float(statistics.fmean(mean_dnlls)),
        "top1_agreement": float(statistics.fmean(top1s)),
        "acceptance_drop_pp": (
            float(statistics.fmean(acc_drops)) if acc_drops else None
        ),
        "decode_ratio": (
            float(statistics.fmean(decode_ratios)) if decode_ratios else None
        ),
        "verify_burst_emit_gap_p99_ratio": (
            float(statistics.fmean(verify_ratios)) if verify_ratios else None
        ),
        "sigma_d_hat": (
            float(statistics.fmean(sigma_by_cell.values())) if sigma_by_cell else 0.0
        ),
        "sigma_d_by_cell": sigma_by_cell,
        "saturation_cold_recall_mean": float(sat_eval["cold_recall_mean"]),
        "saturation": sat_eval,
        "cell_statuses": cell_statuses,
    }


def evaluate_dev_screening(
    dev_manifest: dict[str, Any],
    dev_receipts: dict[str, Any],
    *,
    holdout_manifest_sha256: str = "",
    holdout_manifest: dict[str, Any] | None = None,
    machine_id: str | None = None,
    allow_diagnostic: bool = False,
    draws: int = 500,
) -> dict[str, Any]:
    """Validate raw Dev receipts across all required cells (128K + 256K) & emit `dev_lock.json`.

    Blocking environment/monitor/artifact/baseline/thermal/incomplete faults on ANY candidate
    arm raise `HOLD_INCOMPLETE_DEV_EVIDENCE` so a rival arm can NEVER be locked because a
    contender hit a harness or environmental fault.
    """
    if dev_manifest.get("split") != "dev":
        raise ValueError("evaluate_dev_screening requires a 'dev' manifest")
    expected_m_sha = canonical_manifest_sha256(dev_manifest)
    if dev_manifest.get("manifest_sha256") != expected_m_sha:
        raise ValueError("dev_manifest.manifest_sha256 mismatch")

    diagnostic = bool(dev_manifest.get("diagnostic", False))
    if diagnostic and not allow_diagnostic:
        raise ValueError(
            "diagnostic Dev manifest/receipts cannot produce a confirmatory dev_lock.json"
        )
    if dev_receipts.get("dev_manifest_sha256") != expected_m_sha:
        raise ValueError(
            f"dev_receipts.dev_manifest_sha256 mismatch: "
            f"{dev_receipts.get('dev_manifest_sha256')!r} != {expected_m_sha!r}"
        )

    receipt_machine = dev_receipts.get("machine_id")
    if not isinstance(receipt_machine, str) or not receipt_machine:
        raise ValueError("dev_receipts missing machine_id")
    if machine_id is not None and machine_id and receipt_machine != machine_id:
        raise ValueError(
            f"dev_receipts.machine_id={receipt_machine!r} != requested {machine_id!r}"
        )
    target_machine = receipt_machine

    manifest_cells_for_machine = sorted(
        ck
        for ck in dev_manifest.get("cells", {})
        if parse_cell_key(ck)[0] == target_machine
    )
    if not manifest_cells_for_machine:
        raise ValueError(
            f"dev_manifest contains no cells for machine {target_machine!r}"
        )
    if not diagnostic:
        for req_ctx in CONFIRMATORY_CONTEXT_IDS:
            req_ck = cell_key(target_machine, req_ctx)
            if req_ck not in manifest_cells_for_machine:
                raise ValueError(
                    f"non-diagnostic Dev screening requires cell {req_ck!r} in dev_manifest"
                )

    # Validate dcbox_score_gqa GPU timing receipt (including binary AND metallib SHA-256 manifest pins).
    gqa_probe = dev_receipts.get("dcbox_score_gqa")
    if not isinstance(gqa_probe, dict):
        raise ValueError(
            "dev_receipts missing required dcbox_score_gqa GPU timing receipt"
        )
    if _require_int(gqa_probe, "exit_code") != 0:
        raise ValueError("dcbox_score_gqa probe did not exit 0")
    b16_ms = _require_finite_float(gqa_probe, "b16_ms")
    b32_ms = _require_finite_float(gqa_probe, "b32_ms")
    assert b16_ms is not None and b32_ms is not None
    if b16_ms <= 0.0 or b32_ms <= 0.0:
        raise ValueError("dcbox_score_gqa timings must be positive")
    if not diagnostic:
        if not _is_hex64(gqa_probe.get("indexer_binary_sha256")):
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: dcbox_score_gqa missing valid 64-hex indexer_binary_sha256"
            )
        if not _is_hex64(gqa_probe.get("metallib_sha256")):
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: dcbox_score_gqa missing valid 64-hex metallib_sha256"
            )
        pinned_idx = dev_manifest.get("dcbox_indexer_binary_sha256")
        if not _is_hex64(pinned_idx):
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: confirmatory dev_manifest missing valid non-empty "
                "64-hex dcbox_indexer_binary_sha256"
            )
        if gqa_probe.get("indexer_binary_sha256") != pinned_idx:
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: dcbox_score_gqa indexer_binary_sha256 mismatch "
                "vs dev_manifest pin"
            )
        arm_pins = dev_manifest.get("arm_artifacts") or {}
        for aid, pin in arm_pins.items():
            if (
                aid in ARM_CONFIGS
                and not ARM_CONFIGS[aid].is_stock
                and isinstance(pin, dict)
            ):
                pinned_lib = pin.get("metallib_sha256")
                if pinned_lib and gqa_probe.get("metallib_sha256") != pinned_lib:
                    raise ValueError(
                        "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: dcbox_score_gqa metallib_sha256 mismatch "
                        "vs manifest candidate pin"
                    )
                break

    arm_receipts = dev_receipts.get("arms")
    if not isinstance(arm_receipts, dict) or not arm_receipts:
        raise ValueError("dev_receipts.arms must be a non-empty dictionary")

    # Recompute Shuffled negative controls strictly on oracle + saturation (no timing / acceptance_drop_pp!)
    # and index exact `(cell, dcbox_tokens, effective_dcbox_far_boxes)` & `(case_id, dcbox_tokens, effective_dcbox_far_boxes)`
    # tables with NO loose same-B or global fallback!
    planned_shuffled = [
        aid
        for aid in (dev_manifest.get("planned_arms") or [])
        if aid in SHUFFLED_CONTROL_ARMS
    ]
    cell_max_ctxs_for_machine = {
        ck: _cell_max_context_from_manifest(dev_manifest, ck)
        for ck in manifest_cells_for_machine
    }
    sat_grid_dev = dev_manifest.get("saturation_grid") or {}
    sat_ctxs_dev = (
        tuple(sat_grid_dev["contexts"])
        if isinstance(sat_grid_dev.get("contexts"), list) and sat_grid_dev["contexts"]
        else (str(sat_grid_dev.get("context_id") or "128k"),)
    )
    sat_plan_dev = build_multi_context_saturation_plan(
        contexts=sat_ctxs_dev,
        seed=int(dev_manifest["seed"]),
        n_cold_values=(8,) if diagnostic else SATURATION_N_COLD,
        n_hot_values=(8,) if diagnostic else SATURATION_N_HOT,
        n_dense_values=(8,) if diagnostic else SATURATION_N_DENSE,
    )
    if diagnostic:
        sat_plan_dev = sat_plan_dev[:2]
    sat_spec_by_cid = {str(it["case_id"]): it for it in sat_plan_dev}
    sat_short_diag = bool(
        diagnostic and max((int(it["n_facts"]) for it in sat_plan_dev), default=0) <= 16
    )

    evaluated_shuffled_count = 0
    shuffled_oracle_by_cell_bk: dict[tuple[str, int, int | None], float] = {}
    shuffled_sat_by_case_bk: dict[tuple[str, int, int | None], float] = {}
    for ctrl_id in SHUFFLED_CONTROL_ARMS:
        if (
            not diagnostic
            and ctrl_id in planned_shuffled
            and ctrl_id not in arm_receipts
        ):
            raise ValueError(
                f"MISSING_REQUIRED_CONTROLS: planned Shuffled negative control {ctrl_id!r} missing from dev_receipts"
            )
        if ctrl_id in arm_receipts:
            try:
                ctrl_metrics = _recompute_dev_arm_from_raw(
                    ctrl_id,
                    arm_receipts[ctrl_id],
                    dev_manifest=dev_manifest,
                    required_cells=manifest_cells_for_machine,
                    diagnostic=diagnostic,
                    draws=draws,
                    require_timing=False,
                )
            except _DevBlockingFaultError as err:
                raise ValueError(
                    f"MISSING_REQUIRED_CONTROLS: required control {ctrl_id!r} incomplete/faulted: {err}"
                ) from err
            except _DevCandidateInfeasibleError as err:
                raise ValueError(
                    f"MISSING_REQUIRED_CONTROLS: required control {ctrl_id!r} failed: {err}"
                ) from err
            evaluated_shuffled_count += 1
            ctrl_cfg = ARM_CONFIGS[ctrl_id]
            ctrl_bt = ctrl_cfg.dcbox_tokens
            if ctrl_bt is not None:
                for ck, c_kl in (ctrl_metrics.get("cell_oracle_mean_kl") or {}).items():
                    eff_k = ctrl_cfg.effective_dcbox_far_boxes(
                        cell_max_ctxs_for_machine[ck]
                    )
                    key_o = (ck, ctrl_bt, eff_k)
                    prev_o = shuffled_oracle_by_cell_bk.get(key_o)
                    shuffled_oracle_by_cell_bk[key_o] = (
                        float(c_kl) if prev_o is None else min(prev_o, float(c_kl))
                    )
                for cid, c_rec in (
                    (ctrl_metrics.get("saturation") or {}).get("cold_recall_by_case")
                    or {}
                ).items():
                    spec = sat_spec_by_cid.get(cid)
                    if spec is None:
                        continue
                    eff_k = saturation_case_effective_far_boxes(
                        ctrl_cfg,
                        context_id=str(spec["context_id"]),
                        n_facts=int(spec["n_facts"]),
                        diagnostic=diagnostic,
                        short_diagnostic=sat_short_diag,
                    )
                    key_s = (cid, ctrl_bt, eff_k)
                    prev_s = shuffled_sat_by_case_bk.get(key_s)
                    shuffled_sat_by_case_bk[key_s] = (
                        float(c_rec) if prev_s is None else max(prev_s, float(c_rec))
                    )
            if not diagnostic:
                shuf_oracle_passed = (
                    ctrl_metrics["mean_kl"] <= MAX_MEAN_KL
                    and ctrl_metrics["doc_p99_kl"] <= MAX_DOC_P99_KL
                    and ctrl_metrics["mean_dnll"] <= MAX_MEAN_DNLL
                    and ctrl_metrics["top1_agreement"] >= MIN_TOP1_AGREEMENT
                )
                shuf_sat_passed = (
                    ctrl_metrics["saturation_cold_recall_mean"]
                    >= SATURATION_POSITIVE_CONTROL_MIN_RECALL
                )
                if shuf_oracle_passed and shuf_sat_passed:
                    raise ValueError(
                        f"HOLD_NEGATIVE_CONTROL_PASSED: negative sensitivity control {ctrl_id!r} passed "
                        f"both oracle (mean_kl={ctrl_metrics['mean_kl']:.4f}) and cold saturation "
                        f"(recall={ctrl_metrics['saturation_cold_recall_mean']:.3f})"
                    )
    if not diagnostic and evaluated_shuffled_count == 0:
        raise ValueError(
            "MISSING_REQUIRED_CONTROLS: non-diagnostic Dev screening requires a complete raw Shuffled negative control"
        )

    # Validate All-Selected@32K positive control when present (failure raises HOLD_POSITIVE_CONTROL_FAILED).
    for sanity_id in ("dcbox_all_b16_int8", "dcbox_all_b32_int8", "dcbox_all_b16_bf16"):
        if sanity_id in arm_receipts:
            srec = arm_receipts[sanity_id]
            if isinstance(srec, dict) and isinstance(srec.get("cells"), dict):
                try:
                    s_metrics = _recompute_dev_arm_from_raw(
                        sanity_id,
                        srec,
                        dev_manifest=dev_manifest,
                        required_cells=manifest_cells_for_machine,
                        diagnostic=diagnostic,
                        draws=draws,
                        require_timing=False,
                    )
                except _DevBlockingFaultError as err:
                    raise ValueError(
                        f"MISSING_REQUIRED_CONTROLS: positive control {sanity_id!r} incomplete/faulted: {err}"
                    ) from err
                except _DevCandidateInfeasibleError as err:
                    raise ValueError(
                        f"HOLD_POSITIVE_CONTROL_FAILED: positive control {sanity_id!r} failed: {err}"
                    ) from err
                s_kl = s_metrics["mean_kl"]
                s_top1 = s_metrics["top1_agreement"]
            else:
                s_kl = _require_finite_float(srec, "mean_kl")
                s_top1 = _require_finite_float(srec, "top1_agreement")
                assert s_kl is not None and s_top1 is not None
            if s_kl > 1e-3 or s_top1 < 0.999:
                raise ValueError(
                    f"HOLD_POSITIVE_CONTROL_FAILED: All-Selected positive control {sanity_id!r} failed: "
                    f"mean_kl={s_kl}, top1_agreement={s_top1}"
                )

    for arm_id in arm_receipts:
        if arm_id not in ARM_CONFIGS:
            raise ValueError(f"unknown arm_id in dev_receipts: {arm_id!r}")

    planned_screenable = [
        aid
        for aid in (dev_manifest.get("planned_arms") or [])
        if aid in ARM_CONFIGS and ARM_CONFIGS[aid].is_screenable_candidate
    ]
    observed_screenable = [
        aid
        for aid in arm_receipts
        if aid in ARM_CONFIGS and ARM_CONFIGS[aid].is_screenable_candidate
    ]
    target_candidate_arms = (
        sorted(set(planned_screenable) | set(observed_screenable))
        if not diagnostic
        else sorted(set(observed_screenable))
    )

    candidates: list[dict[str, Any]] = []
    blocking_faults: list[str] = []
    for arm_id in target_candidate_arms:
        cfg = ARM_CONFIGS[arm_id]
        if arm_id not in arm_receipts:
            msg = f"planned candidate arm {arm_id!r} missing from dev_receipts"
            blocking_faults.append(f"{arm_id}[incomplete]: {msg}")
            candidates.append(
                {
                    "arm_id": arm_id,
                    "kv_format": cfg.kv_format,
                    "baseline_arm_id": required_baseline_arm_id(arm_id),
                    "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                    "fault_class": "incomplete",
                    "blocking_fault": True,
                    "feasible": False,
                    "failure_reasons": [msg],
                }
            )
            continue
        rec = arm_receipts[arm_id]

        if isinstance(rec, dict):
            fault_class = str(rec.get("fault_class") or "")
            if (
                rec.get("blocking_fault") is True
                or fault_class in DEV_BLOCKING_FAULT_CLASSES
                or rec.get("arm_status") == "BLOCKING_DEV_EVIDENCE_FAULT"
            ):
                reasons = list(
                    rec.get("failure_reasons")
                    or [f"blocking fault ({fault_class or 'unknown'})"]
                )
                blocking_faults.append(
                    f"{arm_id}[{fault_class or 'blocking'}]: {'; '.join(reasons)}"
                )
                candidates.append(
                    {
                        "arm_id": arm_id,
                        "kv_format": cfg.kv_format,
                        "baseline_arm_id": required_baseline_arm_id(arm_id),
                        "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                        "fault_class": fault_class or "incomplete",
                        "blocking_fault": True,
                        "feasible": False,
                        "failure_reasons": reasons,
                    }
                )
                continue

            if rec.get("arm_status") in (
                "CANDIDATE_INFEASIBLE",
                "INFEASIBLE_OR_FAILED",
            ):
                # Demonstrated candidate-only failure requires verified baseline health + quiet/thermal evidence.
                base_ok = rec.get("base_engine_succeeded")
                env_ok = rec.get("quiet") is True and rec.get("thermal_ok") is True
                if rec.get("arm_status") == "CANDIDATE_INFEASIBLE" and (
                    base_ok is True and env_ok
                ):
                    candidates.append(
                        {
                            "arm_id": arm_id,
                            "kv_format": cfg.kv_format,
                            "baseline_arm_id": required_baseline_arm_id(arm_id),
                            "arm_status": "CANDIDATE_INFEASIBLE",
                            "blocking_fault": False,
                            "feasible": False,
                            "failure_reasons": list(
                                rec.get("failure_reasons")
                                or ["demonstrated candidate infeasibility"]
                            ),
                        }
                    )
                    continue
                # Untyped or unverified failure without baseline+quiet+thermal proof is BLOCKING!
                reasons = list(
                    rec.get("failure_reasons")
                    or ["unverified arm failure without baseline/quiet/thermal proof"]
                )
                blocking_faults.append(f"{arm_id}[incomplete]: {'; '.join(reasons)}")
                continue

        try:
            metrics = _recompute_dev_arm_from_raw(
                arm_id,
                rec,
                dev_manifest=dev_manifest,
                required_cells=manifest_cells_for_machine,
                diagnostic=diagnostic,
                draws=draws,
                require_timing=True,
            )
        except _DevBlockingFaultError as err:
            blocking_faults.append(f"{arm_id}[{err.fault_class}]: {err}")
            candidates.append(
                {
                    "arm_id": arm_id,
                    "kv_format": cfg.kv_format,
                    "baseline_arm_id": required_baseline_arm_id(arm_id),
                    "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                    "fault_class": err.fault_class,
                    "blocking_fault": True,
                    "feasible": False,
                    "failure_reasons": [str(err)],
                }
            )
            continue
        except _DevCandidateInfeasibleError as err:
            candidates.append(
                {
                    "arm_id": arm_id,
                    "kv_format": cfg.kv_format,
                    "baseline_arm_id": required_baseline_arm_id(arm_id),
                    "arm_status": "CANDIDATE_INFEASIBLE",
                    "blocking_fault": False,
                    "feasible": False,
                    "failure_reasons": [str(err)],
                }
            )
            continue

        beats_shuffled = True
        failure_reasons: list[str] = []
        if cfg.kind == "dcbox" and cfg.dcbox_tokens is not None:
            matched_oracle_kls: list[float] = []
            missing_oracle_ctrls: list[str] = []
            for ck in manifest_cells_for_machine:
                eff_k = cfg.effective_dcbox_far_boxes(cell_max_ctxs_for_machine[ck])
                ctrl_kl_val = shuffled_oracle_by_cell_bk.get(
                    (ck, cfg.dcbox_tokens, eff_k)
                )
                if ctrl_kl_val is None:
                    missing_oracle_ctrls.append(f"{ck}(B={cfg.dcbox_tokens},K={eff_k})")
                else:
                    matched_oracle_kls.append(ctrl_kl_val)

            cand_sat_by_case = (metrics.get("saturation") or {}).get(
                "cold_recall_by_case"
            ) or {}
            matched_sat_recalls: list[float] = []
            missing_sat_ctrls: list[str] = []
            for cid in sorted(cand_sat_by_case):
                spec = sat_spec_by_cid.get(cid)
                if spec is None:
                    continue
                eff_k = saturation_case_effective_far_boxes(
                    cfg,
                    context_id=str(spec["context_id"]),
                    n_facts=int(spec["n_facts"]),
                    diagnostic=diagnostic,
                    short_diagnostic=sat_short_diag,
                )
                ctrl_rec_val = shuffled_sat_by_case_bk.get(
                    (cid, cfg.dcbox_tokens, eff_k)
                )
                if ctrl_rec_val is None:
                    missing_sat_ctrls.append(f"{cid}(B={cfg.dcbox_tokens},K={eff_k})")
                else:
                    matched_sat_recalls.append(ctrl_rec_val)

            if not diagnostic and (missing_oracle_ctrls or missing_sat_ctrls):
                raise ValueError(
                    f"MISSING_REQUIRED_CONTROLS: candidate {arm_id!r} lacks exact "
                    f"(dcbox_tokens, effective_dcbox_far_boxes) Shuffled control coverage: "
                    f"oracle_missing={missing_oracle_ctrls[:4]}, sat_missing={missing_sat_ctrls[:4]}"
                )
            if (
                matched_sat_recalls
                and len(matched_sat_recalls) == len(cand_sat_by_case)
                and metrics["saturation_cold_recall_mean"]
                <= float(statistics.fmean(matched_sat_recalls))
            ):
                beats_shuffled = False
                failure_reasons.append("failed to beat Shuffled saturation recall")
            if (
                matched_oracle_kls
                and len(matched_oracle_kls) == len(manifest_cells_for_machine)
                and metrics["mean_kl"] >= float(statistics.fmean(matched_oracle_kls))
            ):
                beats_shuffled = False
                failure_reasons.append("failed to beat Shuffled oracle mean_kl")

        if metrics["mean_kl"] > MAX_MEAN_KL:
            failure_reasons.append(f"mean_kl={metrics['mean_kl']:.4f} > {MAX_MEAN_KL}")
        if metrics["doc_p99_kl"] > MAX_DOC_P99_KL:
            failure_reasons.append(
                f"doc_p99_kl={metrics['doc_p99_kl']:.4f} > {MAX_DOC_P99_KL}"
            )
        if metrics["mean_dnll"] > MAX_MEAN_DNLL:
            failure_reasons.append(
                f"mean_dnll={metrics['mean_dnll']:.5f} > {MAX_MEAN_DNLL:.5f}"
            )
        if metrics["top1_agreement"] < MIN_TOP1_AGREEMENT:
            failure_reasons.append(
                f"top1={metrics['top1_agreement']:.4f} < {MIN_TOP1_AGREEMENT}"
            )
        if (
            metrics["acceptance_drop_pp"] is None
            or metrics["acceptance_drop_pp"] > MAX_ACCEPTANCE_DROP_PP
        ):
            failure_reasons.append(
                f"acceptance_drop_pp={metrics['acceptance_drop_pp']} > {MAX_ACCEPTANCE_DROP_PP}"
            )
        if (
            metrics["decode_ratio"] is None
            or metrics["decode_ratio"] < MIN_DECODE_RATIO
        ):
            failure_reasons.append(
                f"decode_ratio={metrics['decode_ratio']} < {MIN_DECODE_RATIO}"
            )
        if (
            metrics["verify_burst_emit_gap_p99_ratio"] is None
            or metrics["verify_burst_emit_gap_p99_ratio"] > MAX_VERIFY_P99_RATIO
        ):
            failure_reasons.append(
                f"verify_ratio={metrics['verify_burst_emit_gap_p99_ratio']} > {MAX_VERIFY_P99_RATIO}"
            )
        if metrics["saturation_cold_recall_mean"] <= 0.0:
            failure_reasons.append("saturation_cold_recall_mean <= 0")

        feasible = (not failure_reasons) and beats_shuffled
        candidates.append(
            {
                "arm_id": arm_id,
                "kv_format": cfg.kv_format,
                "baseline_arm_id": required_baseline_arm_id(arm_id),
                "arm_status": "FEASIBLE" if feasible else "CANDIDATE_INFEASIBLE",
                "blocking_fault": False,
                "feasible": feasible,
                "failure_reasons": failure_reasons,
                "beats_shuffled_control": beats_shuffled,
                **metrics,
            }
        )

    if not candidates:
        raise ValueError("dev_receipts contains zero screenable Track-2 candidate arms")
    # ANY blocking environment/monitor/artifact/baseline/thermal/incomplete fault refuses dev_lock.json across ALL arms!
    if blocking_faults:
        raise ValueError(
            "HOLD_INCOMPLETE_DEV_EVIDENCE: blocking fault(s) prevent emitting dev_lock.json: "
            + "; ".join(blocking_faults)
        )

    passing = [c for c in candidates if c["feasible"]]
    passing.sort(
        key=lambda c: (
            c["mean_kl"],
            -c["saturation_cold_recall_mean"],
            -c["decode_ratio"],
            c["arm_id"],
        )
    )
    selected = passing[0] if passing else None
    dev_receipts_sha = canonical_json_sha256(dev_receipts)
    selected_arm_id = selected["arm_id"] if selected else None
    if holdout_manifest is not None and not diagnostic:
        hm_sha = canonical_manifest_sha256(holdout_manifest)
        if holdout_manifest.get("manifest_sha256") != hm_sha:
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: holdout_manifest.manifest_sha256 mismatch"
            )
        if holdout_manifest_sha256 and holdout_manifest_sha256 != hm_sha:
            raise ValueError(
                "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: holdout_manifest_sha256 disagrees with holdout_manifest"
            )
        holdout_manifest_sha256 = hm_sha
        if selected_arm_id is not None:
            hm_planned = holdout_manifest.get("planned_arms")
            if isinstance(hm_planned, list) and selected_arm_id not in hm_planned:
                raise ValueError(
                    f"HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: selected winner {selected_arm_id!r} "
                    f"is missing from holdout_manifest.planned_arms"
                )
            hm_pin_errs = validate_manifest_arm_artifacts(
                holdout_manifest, [selected_arm_id]
            )
            if hm_pin_errs:
                raise ValueError(
                    "HOLD_INCOMPLETE_DEV_EVIDENCE: artifact fault: selected winner "
                    f"{selected_arm_id!r} missing arm_artifacts pins in holdout_manifest: "
                    + "; ".join(hm_pin_errs)
                )
    lock_record: dict[str, Any] = {
        "schema_version": 3,
        "confirmatory_eligible": not diagnostic,
        "dev_manifest_sha256": expected_m_sha,
        "holdout_manifest_sha256": holdout_manifest_sha256,
        "dev_receipts_sha256": dev_receipts_sha,
        "machine_id": target_machine,
        "required_dev_cells": manifest_cells_for_machine,
        "dcbox_score_gqa": dict(gqa_probe),
        "ranking_rule": "feasible_then_min_mean_kl_max_saturation_recall_max_decode_ratio",
        "screened_arms": [c["arm_id"] for c in candidates],
        "selected_arm_id": selected_arm_id,
        "selected_kv_format": (
            ARM_CONFIGS[selected_arm_id].kv_format if selected_arm_id else None
        ),
        "baseline_arm_id": (
            required_baseline_arm_id(selected_arm_id) if selected_arm_id else None
        ),
        "sigma_d_by_cell": (dict(selected["sigma_d_by_cell"]) if selected else {}),
        "dev_metrics_summary": selected,
        "candidates": candidates,
    }
    lock_record["lock_sha256"] = canonical_json_sha256(
        lock_record, exclude_keys=("lock_sha256",)
    )
    return lock_record


def verify_dev_lock(
    dev_lock: dict[str, Any],
    dev_manifest: dict[str, Any],
    dev_receipts: dict[str, Any],
    holdout_manifest: dict[str, Any],
    *,
    allow_diagnostic: bool = False,
) -> str:
    """Cryptographically verify `dev_lock.json` against Dev manifest, raw Dev receipts, and Holdout manifest."""
    if not isinstance(dev_lock, dict):
        raise DevLockVerificationError("dev_lock must be a JSON object")
    expected_lock_sha = canonical_json_sha256(dev_lock, exclude_keys=("lock_sha256",))
    if dev_lock.get("lock_sha256") != expected_lock_sha:
        raise DevLockVerificationError("dev_lock.lock_sha256 tampered or invalid")
    if not allow_diagnostic and not bool(dev_lock.get("confirmatory_eligible", False)):
        raise DevLockVerificationError(
            "dev_lock is diagnostic-only and not confirmatory_eligible"
        )

    dev_m_sha = canonical_manifest_sha256(dev_manifest)
    hold_m_sha = canonical_manifest_sha256(holdout_manifest)
    if dev_lock.get("dev_manifest_sha256") != dev_m_sha:
        raise DevLockVerificationError("dev_lock.dev_manifest_sha256 mismatch")
    if dev_lock.get("holdout_manifest_sha256") != hold_m_sha:
        raise DevLockVerificationError("dev_lock.holdout_manifest_sha256 mismatch")

    try:
        recomputed = evaluate_dev_screening(
            dev_manifest,
            dev_receipts,
            holdout_manifest_sha256=hold_m_sha,
            holdout_manifest=holdout_manifest,
            machine_id=str(dev_lock.get("machine_id", "")),
            allow_diagnostic=allow_diagnostic,
        )
    except ValueError as err:
        raise DevLockVerificationError(str(err)) from err

    if dev_lock.get("dev_receipts_sha256") != recomputed["dev_receipts_sha256"]:
        raise DevLockVerificationError("dev_lock.dev_receipts_sha256 mismatch")
    selected = dev_lock.get("selected_arm_id")
    if not isinstance(selected, str) or selected not in ARM_CONFIGS:
        raise DevLockVerificationError(
            f"dev_lock.selected_arm_id invalid or unselected: {selected!r}"
        )
    if selected != recomputed["selected_arm_id"]:
        raise DevLockVerificationError(
            f"dev_lock.selected_arm_id={selected!r} disagrees with recomputed Dev winner "
            f"{recomputed['selected_arm_id']!r}"
        )
    if dev_lock.get("selected_kv_format") != ARM_CONFIGS[selected].kv_format:
        raise DevLockVerificationError("dev_lock.selected_kv_format mismatch")
    if dev_lock.get("baseline_arm_id") != required_baseline_arm_id(selected):
        raise DevLockVerificationError("dev_lock.baseline_arm_id mismatch")
    if selected not in dev_lock.get("screened_arms", []):
        raise DevLockVerificationError(
            f"dev_lock.selected_arm_id={selected!r} was not in screened_arms"
        )
    return selected


def holdout_reservation_id(
    *,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    machine_id: str,
    cell_id: str,
) -> str:
    return hashlib.sha256(
        f"{holdout_manifest_sha256}:{dev_lock_sha256}:{machine_id}:{cell_id}".encode(
            "utf-8"
        )
    ).hexdigest()[:24]


def holdout_reservation_path(
    ledger_dir: Path,
    *,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    machine_id: str,
    cell_id: str,
) -> Path:
    key = holdout_reservation_id(
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    return ledger_dir.resolve() / f"holdout_cell_{key}.lock.jsonl"


def canonical_ledger_entries_sha256(entries: Sequence[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over canonical JSONL lines of Holdout reservation + attempt records."""
    payload = "".join(
        json.dumps(e, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for e in entries
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_create_lock_file(path: Path, header: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as err:
        raise HoldoutAlreadyConsumedError(
            f"Holdout cell ({header['machine_id']}, {header['cell_id']}) for manifest "
            f"{header['holdout_manifest_sha256'][:12]} and lock "
            f"{header['dev_lock_sha256'][:12]} has already been consumed at {path}"
        ) from err
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise


def canonical_receipt_sha256(receipt: Any) -> str:
    """Deterministic SHA-256 over any receipt (dict or dataclass) for ledger-to-receipt reconciliation."""
    obj = dataclasses.asdict(receipt) if dataclasses.is_dataclass(receipt) else receipt
    return canonical_json_sha256(obj)


class DualHoldoutLedger:
    """Append-only fsynced dual writer persisting every ledger event to BOTH canonical lock & mirror."""

    def __init__(self, canon_path: Path, mirror_path: Path) -> None:
        self.canon_path = canon_path.resolve()
        self.mirror_path = mirror_path.resolve()

    def append(self, record: dict[str, Any]) -> None:
        append_holdout_attempt(self.canon_path, record)
        if self.mirror_path != self.canon_path:
            append_holdout_attempt(self.mirror_path, record)

    def read_canonical_entries(self) -> list[dict[str, Any]]:
        return _read_ledger_entries(self.canon_path)


def scan_canonical_ledger_state(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Scan canonical Holdout ledger entries to classify completed, failed, orphaned, and retry-eligible items."""
    done: dict[tuple[str, str], dict[str, Any]] = {}
    failed: dict[tuple[str, str], dict[str, Any]] = {}
    active_starts: dict[tuple[str, str], dict[str, Any]] = {}
    thermal_retry_pending: dict[tuple[str, str], dict[str, Any]] = {}
    seen_thermal_retries: dict[tuple[str, str], set[int]] = {}
    attempt_violations: list[str] = []
    stage_failures: list[dict[str, Any]] = []
    stage_pauses_clean: list[dict[str, Any]] = []
    any_started = False

    for idx, entry in enumerate(entries):
        kind = str(entry.get("kind") or "")
        if kind == "stage_start":
            any_started = True
        elif kind == "stage_failure":
            stage_failures.append(entry)
        elif kind == "stage_paused_clean":
            stage_pauses_clean.append(entry)
        elif kind == "item_start":
            any_started = True
            stage = str(entry.get("stage") or "")
            item_id = str(entry.get("item_id") or "")
            att_idx = int(entry.get("attempt_idx", 0))
            key = (stage, item_id)
            if att_idx > MAX_THERMAL_REPEATS:
                attempt_violations.append(
                    f"{stage}/{item_id}: attempt_idx={att_idx} > {MAX_THERMAL_REPEATS}"
                )
            if att_idx > 0 and att_idx not in seen_thermal_retries.get(key, set()):
                attempt_violations.append(
                    f"{stage}/{item_id}: attempt_idx={att_idx} without prior item_thermal_retry"
                )
            if key in active_starts:
                attempt_violations.append(
                    f"{stage}/{item_id}: duplicate item_start at entry {idx} before prior start settled"
                )
            thermal_retry_pending.pop(key, None)
            active_starts[key] = {"attempt_idx": att_idx, "entry_index": idx}
        elif kind == "item_thermal_retry":
            stage = str(entry.get("stage") or "")
            item_id = str(entry.get("item_id") or "")
            next_att = int(entry.get("next_attempt_idx", 1))
            key = (stage, item_id)
            active_starts.pop(key, None)
            seen_thermal_retries.setdefault(key, set()).add(next_att)
            if next_att <= MAX_THERMAL_REPEATS:
                thermal_retry_pending[key] = {
                    "next_attempt_idx": next_att,
                    "entry_index": idx,
                }
            else:
                failed[key] = {
                    "error": f"exceeded max thermal retries ({next_att})",
                    "attempt_idx": next_att,
                }
        elif kind == "item_done":
            stage = str(entry.get("stage") or "")
            item_id = str(entry.get("item_id") or "")
            att_idx = int(entry.get("attempt_idx", 0))
            key = (stage, item_id)
            if key not in active_starts:
                attempt_violations.append(
                    f"{stage}/{item_id}: item_done without preceding item_start"
                )
            active_starts.pop(key, None)
            thermal_retry_pending.pop(key, None)
            done[key] = {
                "receipt_sha256": str(entry.get("receipt_sha256") or ""),
                "attempt_idx": att_idx,
                "entry_index": idx,
            }
        elif kind == "item_failure":
            stage = str(entry.get("stage") or "")
            item_id = str(entry.get("item_id") or "")
            att_idx = int(entry.get("attempt_idx", 0))
            key = (stage, item_id)
            active_starts.pop(key, None)
            thermal_retry_pending.pop(key, None)
            failed[key] = {
                "error": str(entry.get("error") or "item_failure"),
                "attempt_idx": att_idx,
                "entry_index": idx,
            }

    return {
        "done": done,
        "failed": failed,
        "orphaned_starts": active_starts,
        "thermal_retry_pending": thermal_retry_pending,
        "stage_failures": stage_failures,
        "stage_pauses_clean": stage_pauses_clean,
        "attempt_violations": attempt_violations,
        "any_started": any_started,
    }


def reserve_holdout_cell_ledger(
    ledger_dir: Path,
    *,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    machine_id: str,
    cell_id: str,
    arm_id: str = "",
    bound_output_dir: Path | None = None,
    canonical_lock_root: Path | None = None,
) -> Path:
    """Atomically reserve one single-shot Holdout cell in BOTH the canonical registry and `ledger_dir`.

    Binds `bound_output_dir` and `bound_checkpoint_path` in the canonical reservation header
    so `--resume-reservation` can never silently re-run into a fresh output directory.
    """
    canon_root = (
        canonical_lock_root
        if canonical_lock_root is not None
        else CANONICAL_LOCK_DIR_DEFAULT
    )
    res_id = holdout_reservation_id(
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    run_res_id = holdout_run_reservation_id(
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
    )
    canon_path = holdout_reservation_path(
        canon_root,
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    user_path = holdout_reservation_path(
        ledger_dir,
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    resolved_out = (
        str(bound_output_dir.resolve()) if bound_output_dir is not None else ""
    )
    resolved_ckpt = (
        str((bound_output_dir.resolve() / "holdout_results.json"))
        if bound_output_dir is not None
        else ""
    )
    header = {
        "kind": "holdout_reservation",
        "reservation_id": res_id,
        "run_reservation_id": run_res_id,
        "holdout_manifest_sha256": holdout_manifest_sha256,
        "dev_lock_sha256": dev_lock_sha256,
        "machine_id": machine_id,
        "cell_id": cell_id,
        "arm_id": arm_id,
        "bound_output_dir": resolved_out,
        "bound_checkpoint_path": resolved_ckpt,
        "canonical_path": str(canon_path),
        "reserved_at_unix_s": time.time(),
    }
    _atomic_create_lock_file(canon_path, header)
    if user_path.resolve() != canon_path.resolve():
        try:
            _atomic_create_lock_file(user_path, header)
        except BaseException:
            if canon_path.exists():
                canon_path.unlink()
            raise
    return user_path


def reconcile_holdout_ledger_with_receipts(
    ledger_receipts: dict[str, Any],
    *,
    present_cells: Sequence[str],
    timing_tetrads_by_cell: dict[str, Sequence[TetradResult | dict[str, Any]]],
    oracle_docs_by_cell: dict[str, Sequence[dict[str, Any]]],
    needle_docs_by_cell: dict[str, Sequence[dict[str, Any]]],
    saturation_records: Sequence[dict[str, Any]] | None = None,
    coding_task_receipts: Sequence[dict[str, Any]] | None = None,
    capacity_receipts: dict[str, dict[str, Any]] | None = None,
    serving_raw_receipts: dict[str, Any] | None = None,
) -> list[str]:
    """Strictly reconcile canonical `ledger_entries` 1-to-1 against every Holdout receipt.

    Rejects any `item_failure`, `stage_failure`, orphaned `item_start`, unauthorized retry,
    or missing/mismatched `item_done` `receipt_sha256`.
    """
    errors: list[str] = []
    combined_done: dict[tuple[str, str], dict[str, Any]] = {}
    for ck in present_cells:
        rec = ledger_receipts.get(ck)
        if not isinstance(rec, dict) or not isinstance(rec.get("ledger_entries"), list):
            errors.append(f"cell {ck!r}: missing ledger_entries for reconciliation")
            continue
        state = scan_canonical_ledger_state(rec["ledger_entries"])
        if state["stage_failures"]:
            errors.append(
                f"cell {ck!r}: ledger contains {len(state['stage_failures'])} unresolved stage_failure record(s)"
            )
        for p_idx, pause_entry in enumerate(state.get("stage_pauses_clean") or ()):
            pr = pause_entry.get("pause_reason")
            et = pause_entry.get("exception_type")
            if (pr, et) not in ALLOWED_CLEAN_PAUSE_PAIRS:
                errors.append(
                    f"cell {ck!r}: stage_paused_clean[{p_idx}] invalid/unwhitelisted "
                    f"(pause_reason={pr!r}, exception_type={et!r})"
                )
        if state["failed"]:
            errors.append(
                f"cell {ck!r}: ledger contains permanent item_failure(s): {sorted(state['failed'])[:5]}"
            )
        if state["orphaned_starts"]:
            errors.append(
                f"cell {ck!r}: ledger contains orphaned item_start(s) (interrupted mid-item): "
                f"{sorted(state['orphaned_starts'])[:5]}"
            )
        if state["attempt_violations"]:
            errors.extend(f"cell {ck!r}: {v}" for v in state["attempt_violations"][:5])
        for key, info in state["done"].items():
            combined_done[key] = info

    def _check_item(stage: str, item_id: str, obj: Any) -> None:
        key = (stage, item_id)
        info = combined_done.get(key)
        if info is None:
            errors.append(
                f"ledger reconciliation missing item_done for ({stage!r}, {item_id!r})"
            )
            return
        expected_sha = canonical_receipt_sha256(obj)
        recorded_sha = info.get("receipt_sha256")
        if not _is_hex64(recorded_sha) or recorded_sha != expected_sha:
            errors.append(
                f"ledger receipt_sha256 mismatch for ({stage!r}, {item_id!r}): "
                f"recorded={str(recorded_sha)[:12]} != actual={expected_sha[:12]}"
            )

    for ck in present_cells:
        for t in timing_tetrads_by_cell.get(ck, ()):
            wid = (
                t.workload_id
                if isinstance(t, TetradResult)
                else str(t.get("workload_id", ""))
            )
            _check_item(f"{ck}:timing", wid, t)
        for o in oracle_docs_by_cell.get(ck, ()):
            _check_item(f"{ck}:oracle", str(o.get("document_id", "")), o)
        for n in needle_docs_by_cell.get(ck, ()):
            _check_item(f"{ck}:needle", str(n.get("document_id", "")), n)

    if saturation_records is not None:
        for s in saturation_records:
            _check_item("saturation", str(s.get("case_id", "")), s)
    if coding_task_receipts is not None:
        for c in coding_task_receipts:
            _check_item("coding", str(c.get("task_id", "")), c)
    if isinstance(capacity_receipts, dict):
        for cap_kind, cap_rec in capacity_receipts.items():
            _check_item(f"capacity_{cap_kind}", cap_kind, cap_rec)
    if isinstance(serving_raw_receipts, dict):
        for scen in REQUIRED_SERVING_SCENARIOS:
            if scen in serving_raw_receipts:
                _check_item(f"serving:{scen}", scen, serving_raw_receipts[scen])
    return errors


def verify_holdout_ledger_receipts(
    ledger_receipts: dict[str, Any] | None,
    *,
    expected_cells: Sequence[str],
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
) -> list[str]:
    """Verify every evaluated Holdout cell carries canonical ledger entries + recomputed non-zero SHA-256."""
    if not isinstance(ledger_receipts, dict) or not ledger_receipts:
        return ["missing or empty holdout_ledger_receipts map"]
    errors: list[str] = []
    zero_sha = "0" * 64
    for ck in expected_cells:
        rec = ledger_receipts.get(ck)
        if not isinstance(rec, dict):
            errors.append(f"missing holdout ledger receipt for cell {ck!r}")
            continue
        if rec.get("holdout_manifest_sha256") != holdout_manifest_sha256:
            errors.append(f"cell {ck!r} ledger holdout_manifest_sha256 mismatch")
        if rec.get("dev_lock_sha256") != dev_lock_sha256:
            errors.append(f"cell {ck!r} ledger dev_lock_sha256 mismatch")
        declared_sha = rec.get("ledger_sha256")
        if not _is_hex64(declared_sha) or declared_sha == zero_sha:
            errors.append(f"cell {ck!r} ledger_sha256 missing, invalid, or all-zero")
            continue
        entries = rec.get("ledger_entries")
        if not isinstance(entries, list) or len(entries) < 2:
            errors.append(
                f"cell {ck!r} missing canonical ledger_entries (need reservation header + >= 1 attempt)"
            )
            continue
        if entries[0].get("kind") != "holdout_reservation":
            errors.append(
                f"cell {ck!r} ledger_entries[0] is not holdout_reservation header"
            )
            continue
        if (
            entries[0].get("holdout_manifest_sha256") != holdout_manifest_sha256
            or entries[0].get("dev_lock_sha256") != dev_lock_sha256
            or entries[0].get("cell_id") != ck
        ):
            errors.append(f"cell {ck!r} ledger reservation header metadata mismatch")
            continue
        recomputed_sha = canonical_ledger_entries_sha256(entries)
        if recomputed_sha != declared_sha:
            errors.append(
                f"cell {ck!r} ledger_sha256 tamper/mismatch: declared={declared_sha[:12]} "
                f"!= recomputed={recomputed_sha[:12]}"
            )
        if _require_nonneg_int(rec, "attempt_count") < 1 or len(entries) - 1 < 1:
            errors.append(f"cell {ck!r} ledger recorded 0 attempts")
    return errors


def append_holdout_attempt(ledger_path: Path, record: dict[str, Any]) -> None:
    """Append-only fsynced attempt persistence inside the single reserved Holdout ledger."""
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fd = os.open(str(ledger_path), os.O_WRONLY | os.O_APPEND)
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        raise


# ---------------------------------------------------------------------------
# Full raw-receipt Holdout recomputation & global precedence engine
# ---------------------------------------------------------------------------


def validate_manifest_holdout_asset_pins_schema(manifest: dict[str, Any]) -> list[str]:
    """Verify confirmatory Holdout manifest carries all 4 mandatory SHA-256 asset pin blocks."""
    pins = manifest.get("holdout_assets")
    if not isinstance(pins, dict) or not pins:
        return [
            "confirmatory Holdout manifest missing mandatory holdout_assets pins "
            "(requires coding_tasks, capacity_1m, capacity_4x256k, serving_tree)"
        ]
    errors: list[str] = []
    for key in ("coding_tasks", "capacity_1m", "capacity_4x256k"):
        pin = pins.get(key)
        if not isinstance(pin, dict) or not _is_hex64(pin.get("sha256")):
            errors.append(
                f"confirmatory Holdout manifest missing valid 64-hex holdout_assets[{key!r}].sha256"
            )
    s_pin = pins.get("serving_tree")
    if not isinstance(s_pin, dict) or not isinstance(s_pin.get("files_sha256"), dict):
        errors.append(
            "confirmatory Holdout manifest missing holdout_assets['serving_tree'].files_sha256"
        )
    else:
        fmap = s_pin["files_sha256"]
        for rel in (
            "dev/benchmarks/serving/run.py",
            "dev/benchmarks/serving/check.py",
            "dev/benchmarks/serving/clients.py",
        ):
            if not _is_hex64(fmap.get(rel)):
                errors.append(
                    f"confirmatory Holdout manifest missing 64-hex serving pin for {rel!r}"
                )
    return errors


def evaluate_oracle_admission_probe(probe: dict[str, Any] | None) -> dict[str, Any]:
    """Determine M_2 in {4, 5} strictly from Mac17,6 resident oracle admission receipts."""
    if not isinstance(probe, dict):
        return {"valid": False, "reason": "missing Mac17,6 oracle_admission_probe"}
    mac_cells = probe.get("Mac17,6")
    if not isinstance(mac_cells, dict):
        return {"valid": False, "reason": "oracle_admission_probe missing Mac17,6"}
    for ctx in ("32k", "128k", "256k", "512k", "1m"):
        if ctx not in mac_cells or not isinstance(mac_cells[ctx], dict):
            return {
                "valid": False,
                "reason": f"oracle_admission_probe['Mac17,6'] missing {ctx!r}",
            }
    c512 = mac_cells["512k"]
    admitted = _require_bool(c512, "admitted")
    swap_bytes = _require_nonneg_int(c512, "vm_swapusage_bytes")
    if admitted and swap_bytes == 0:
        return {"valid": True, "m_hypotheses": 5, "require_mac17_6_512k": True}
    if not admitted:
        # Must carry verified MemoryGovernor refusal receipt to justify M_2 = 4.
        ref_verified = bool(c512.get("memory_governor_refusal_verified", False))
        if not ref_verified:
            return {
                "valid": False,
                "reason": "Mac17,6:512k not admitted without verified MemoryGovernor refusal receipt",
            }
        return {"valid": True, "m_hypotheses": 4, "require_mac17_6_512k": False}
    return {
        "valid": False,
        "reason": f"Mac17,6:512k admitted with non-zero vm.swapusage ({swap_bytes} B)",
    }


def evaluate_track2_holdout(
    *,
    manifest: dict[str, Any],
    timing_tetrads_by_cell: dict[str, Sequence[TetradResult | dict[str, Any]]],
    oracle_docs_by_cell: dict[str, Sequence[dict[str, Any]]],
    needle_docs_by_cell: dict[str, Sequence[dict[str, Any]]],
    coding_task_receipts: Sequence[dict[str, Any]] | None = None,
    capacity_receipts: dict[str, dict[str, Any]] | None = None,
    serving_raw_receipts: dict[str, Any] | None = None,
    saturation_records: Sequence[dict[str, Any]] | None = None,
    oracle_admission_probe: dict[str, Any] | None = None,
    holdout_ledger_receipts: dict[str, Any] | None = None,
    dev_lock: dict[str, Any] | None = None,
    dev_manifest: dict[str, Any] | None = None,
    dev_receipts: dict[str, Any] | None = None,
    base_arm_id: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Recompute EVERY Holdout metric, CI, and verdict strictly from raw bound receipts.

    Global precedence:
      DIAGNOSTIC_ONLY (if --diagnostic)
      > FAIL_MANIFEST_CONTAMINATION
      > BLOCKED_BASELINE_FAULT / BLOCKED_MIXED_BASELINE_ADMISSION
      > FAIL (verdict="NO_GO")
      > HOLD_INCOMPLETE
      > THERMALLY_INCONCLUSIVE
      > INCONCLUSIVE
      > INCOMPLETE_PENDING_MAC17_6
      > PROMOTE
    """
    diagnostic = bool(manifest.get("diagnostic", False))
    confirmatory_eligible = bool(manifest.get("confirmatory_eligible", False))
    if diagnostic or not confirmatory_eligible:
        return {
            "verdict": "DIAGNOSTIC_ONLY",
            "confirmatory_eligible": False,
            "reason": "diagnostic or non-confirmatory manifest is fenced from promotion",
        }

    expected_m_sha = canonical_manifest_sha256(manifest)
    if manifest.get("manifest_sha256") != expected_m_sha:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": ["holdout manifest_sha256 mismatch"],
        }

    prefix_errs = validate_no_cross_cell_prefix_sharing(manifest)
    if prefix_errs:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": prefix_errs,
        }

    # Verify cryptographic dev_lock + Dev/Holdout content disjointness.
    if dev_lock is None or dev_manifest is None or dev_receipts is None:
        return {
            "verdict": "HOLD_INCOMPLETE",
            "confirmatory_eligible": True,
            "reason": "confirmatory Holdout requires bound dev_lock, dev_manifest, and dev_receipts",
        }
    disjoint_errors = validate_disjoint_manifests(dev_manifest, manifest)
    if disjoint_errors:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": disjoint_errors,
        }
    try:
        cand_arm_id = verify_dev_lock(
            dev_lock, dev_manifest, dev_receipts, manifest, allow_diagnostic=False
        )
    except (DevLockVerificationError, ValueError) as err:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": [str(err)],
        }

    # Derive baseline arm strictly from locked arm's KV format; reject any mismatch.
    derived_base_arm_id = required_baseline_arm_id(cand_arm_id)
    if base_arm_id is not None and base_arm_id != derived_base_arm_id:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": [
                f"baseline arm {base_arm_id!r} disagrees with locked KV format "
                f"(expected {derived_base_arm_id!r} for {cand_arm_id!r})"
            ],
        }
    resolved_base_arm_id = derived_base_arm_id

    pin_errs = validate_manifest_arm_artifacts(
        manifest, (resolved_base_arm_id, cand_arm_id)
    )
    if pin_errs:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": pin_errs,
        }

    asset_pin_errs = validate_manifest_holdout_asset_pins_schema(manifest)
    if asset_pin_errs:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": asset_pin_errs,
        }

    base_arm = ARM_CONFIGS[resolved_base_arm_id]
    cand_arm = ARM_CONFIGS[cand_arm_id]
    base_bid = manifest.get("stock_build_id")
    cand_bid = manifest.get("candidate_build_id")

    present_keys = sorted(
        set(timing_tetrads_by_cell)
        | set(oracle_docs_by_cell)
        | set(needle_docs_by_cell)
    )
    manifest_cells = manifest.get("cells", {})
    off_manifest = [ck for ck in present_keys if ck not in manifest_cells]
    if off_manifest:
        return {
            "verdict": "FAIL_MANIFEST_CONTAMINATION",
            "confirmatory_eligible": False,
            "errors": [f"off-manifest Holdout cells supplied: {off_manifest}"],
        }

    # Mandatory single-shot Holdout ledger verification (missing/zero/tampered -> FAIL_LEDGER_INTEGRITY).
    ledger_errs = verify_holdout_ledger_receipts(
        holdout_ledger_receipts,
        expected_cells=present_keys,
        holdout_manifest_sha256=expected_m_sha,
        dev_lock_sha256=str(dev_lock["lock_sha256"]),
    )
    if ledger_errs:
        return {
            "verdict": "FAIL_LEDGER_INTEGRITY",
            "confirmatory_eligible": False,
            "errors": ledger_errs,
        }

    # Strict 1-to-1 ledger-to-receipt reconciliation (orphaned start / failure / missing item_done -> FAIL_LEDGER_RECONCILIATION).
    assert isinstance(holdout_ledger_receipts, dict)
    reconcile_errs = reconcile_holdout_ledger_with_receipts(
        holdout_ledger_receipts,
        present_cells=present_keys,
        timing_tetrads_by_cell=timing_tetrads_by_cell,
        oracle_docs_by_cell=oracle_docs_by_cell,
        needle_docs_by_cell=needle_docs_by_cell,
        saturation_records=saturation_records,
        coding_task_receipts=coding_task_receipts,
        capacity_receipts=capacity_receipts,
        serving_raw_receipts=serving_raw_receipts,
    )
    if reconcile_errs:
        return {
            "verdict": "FAIL_LEDGER_RECONCILIATION",
            "confirmatory_eligible": False,
            "errors": reconcile_errs,
        }

    has_any_max_cell = any(k.startswith(f"{MAX_MACHINE_ID}:") for k in present_keys)

    # Determine M_2 from Mac17,6 oracle admission probe when Mac17,6 cells are present.
    probe_eval = evaluate_oracle_admission_probe(oracle_admission_probe)
    if has_any_max_cell:
        if not probe_eval["valid"]:
            m_hyp = int(manifest.get("m_hypotheses", 4))
            probe_incomplete = True
        else:
            m_hyp = int(probe_eval["m_hypotheses"])
            probe_incomplete = False
    else:
        m_hyp = 4
        probe_incomplete = False

    alpha_adj = bonferroni_alpha(m_hyp)
    required_mini = [f"{MINI_MACHINE_ID}:{c}" for c in CONFIRMATORY_CONTEXT_IDS]
    required_max = [f"{MAX_MACHINE_ID}:{c}" for c in CONFIRMATORY_CONTEXT_IDS]
    if has_any_max_cell and probe_eval.get("require_mac17_6_512k"):
        required_max.append(f"{MAX_MACHINE_ID}:512k")

    # Recompute every timing, oracle, and needle cell strictly from raw receipts.
    timing_evals: dict[str, dict[str, Any]] = {}
    oracle_evals: dict[str, dict[str, Any]] = {}
    needle_evals: dict[str, dict[str, Any]] = {}

    for ck in present_keys:
        _, ctx_id = parse_cell_key(ck)
        is_optional_cap = ctx_id not in CONFIRMATORY_CONTEXT_IDS
        m_cell = manifest_cells[ck]
        w_by_id = {str(w["workload_id"]): w for w in m_cell["workloads"]}
        doc_hashes = {
            str(w["document_id"]): str(w["tokens_sha256"]) for w in m_cell["workloads"]
        }

        if ck in timing_tetrads_by_cell:
            raw_t = timing_tetrads_by_cell[ck]
            if not isinstance(raw_t, (list, tuple)):
                timing_evals[ck] = {
                    "status": "FAIL",
                    "pass": False,
                    "reason": "timing_tetrads must be a raw sequence of TetradResult records",
                }
            else:
                timing_evals[ck] = evaluate_timing_cell(
                    raw_t,
                    base_arm=base_arm,
                    cand_arm=cand_arm,
                    alpha_adj=alpha_adj,
                    min_tetrads=HOLDOUT_MIN_TETRADS,
                    draws=draws,
                    workloads_by_id=w_by_id,
                    expected_base_build_id=base_bid,
                    expected_cand_build_id=cand_bid,
                    allow_capacity_rescue=is_optional_cap,
                )

        if ck in oracle_docs_by_cell:
            raw_o = oracle_docs_by_cell[ck]
            if not isinstance(raw_o, (list, tuple)):
                oracle_evals[ck] = {
                    "status": "FAIL",
                    "pass": False,
                    "reason": "oracle_docs must be a raw list of per-document receipts",
                }
            else:
                oracle_evals[ck] = evaluate_oracle_quality(
                    raw_o,
                    alpha_adj=alpha_adj,
                    min_docs=HOLDOUT_MIN_ORACLE_DOCS,
                    min_positions_per_doc=ORACLE_MIN_POSITIONS_PER_DOC,
                    min_scored_position=COLD_SPILL_MIN_TOKEN_POS + 1,
                    require_spill_proof=True,
                    expected_doc_hashes=doc_hashes,
                    expected_cand_build_id=cand_bid,
                    expected_kv_format=cand_arm.kv_format,
                    draws=draws,
                )

        if ck in needle_docs_by_cell:
            raw_n = needle_docs_by_cell[ck]
            if not isinstance(raw_n, (list, tuple)):
                needle_evals[ck] = {
                    "status": "FAIL",
                    "pass": False,
                    "reason": "needle_docs must be a raw list of 52 document receipts",
                }
            else:
                needle_evals[ck] = evaluate_multi_needle_clustered(
                    raw_n,
                    alpha_adj=alpha_adj,
                    draws=draws,
                    required_docs=NEEDLE_DOCS_PER_CELL,
                    expected_manifest_sha256=expected_m_sha,
                    expected_arm_id=cand_arm_id,
                    expected_cand_build_id=cand_bid,
                    expected_base_build_id=base_bid,
                    expected_kv_format=cand_arm.kv_format,
                )

    coding_eval = (
        evaluate_coding_guardrail(
            coding_task_receipts,
            expected_manifest_sha256=expected_m_sha,
            expected_arm_id=cand_arm_id,
            expected_arm=cand_arm,
            expected_cand_build_id=cand_bid,
            expected_base_build_id=base_bid,
            expected_kv_format=cand_arm.kv_format,
        )
        if coding_task_receipts is not None
        else None
    )
    cap_evals: dict[str, dict[str, Any]] = {}
    if isinstance(capacity_receipts, dict):
        for cap_kind, cap_rec in capacity_receipts.items():
            if cap_kind in ("1m", "4x256k"):
                cap_evals[cap_kind] = evaluate_capacity_cell(
                    cap_rec,
                    cell_kind=cap_kind,
                    expected_arm_id=cand_arm_id,
                    expected_cand_build_id=cand_bid,
                    expected_base_build_id=base_bid,
                    expected_kv_format=cand_arm.kv_format,
                )
            else:
                cap_evals[cap_kind] = {
                    "status": "FAIL",
                    "pass": False,
                    "reason": f"unknown capacity cell kind: {cap_kind!r}",
                }
    serving_eval = (
        evaluate_serving_gates(
            serving_raw_receipts,
            locked_arm=cand_arm,
            expected_cand_build_id=cand_bid,
        )
        if serving_raw_receipts is not None
        else None
    )
    sat_grid = manifest.get("saturation_grid") or {}
    expected_sat_cases = (
        list(sat_grid["case_ids"])
        if isinstance(sat_grid.get("case_ids"), list) and sat_grid["case_ids"]
        else None
    )
    stock_adm_by_ctx: dict[str, dict[str, Any]] = {}
    if isinstance(oracle_admission_probe, dict):
        for _mac_k, per_ctx in oracle_admission_probe.items():
            if isinstance(per_ctx, dict):
                for ctx_k in ("512k", "1m"):
                    entry = per_ctx.get(ctx_k)
                    if isinstance(entry, dict) and ctx_k not in stock_adm_by_ctx:
                        stock_adm_by_ctx[ctx_k] = {
                            "base_admitted": bool(entry.get("admitted", False)),
                            "memory_governor_refusal_verified": bool(
                                entry.get("memory_governor_refusal_verified", False)
                            ),
                        }
    sat_eval = (
        evaluate_saturation_curve(
            saturation_records,
            k_far_boxes=cand_arm.dcbox_far_boxes or 128,
            arm=cand_arm,
            diagnostic=bool(manifest.get("diagnostic", False)),
            expected_case_ids=expected_sat_cases,
            require_complete_grid=True,
            enforce_positive_controls=True,
            stock_admission_by_context=stock_adm_by_ctx or None,
            draws=draws,
        )
        if saturation_records is not None
        else None
    )

    known_statuses = frozenset(
        {
            "PASS",
            "COMPLETE",
            "CAPACITY_ONLY_RESCUE",
            "FAIL",
            "FAIL_INFRA_FAULT",
            "FAIL_ENVIRONMENT_INVALID",
            "FAIL_DEGENERATE_POSITIVE_CONTROL",
            "HOLD_DEGENERATE_CODING_BASELINE",
            "HOLD_NO_GO",
            "HOLD_INCOMPLETE",
            "HOLD_BASELINE_FAILURE",
            "HOLD_UNVERIFIED_KV_MEMORY",
            "THERMALLY_INCONCLUSIVE",
            "INCONCLUSIVE",
            "BLOCKED_BASELINE_FAULT",
            "BLOCKED_MIXED_BASELINE_ADMISSION",
        }
    )
    all_statuses: list[str] = []
    for group in (timing_evals, oracle_evals, needle_evals, cap_evals):
        for ev in group.values():
            st = str(ev.get("status", "UNKNOWN"))
            all_statuses.append(st if st in known_statuses else "FAIL")
    if coding_eval is not None:
        all_statuses.append(str(coding_eval.get("status", "FAIL")))
    if serving_eval is not None:
        all_statuses.append(str(serving_eval.get("status", "FAIL")))
    if sat_eval is not None:
        s_st = str(sat_eval.get("status", "FAIL"))
        all_statuses.append("PASS" if s_st == "COMPLETE" else s_st)

    missing_mini = [
        ck
        for ck in required_mini
        if ck not in timing_evals or ck not in oracle_evals or ck not in needle_evals
    ]
    missing_max = [
        ck
        for ck in required_max
        if ck not in timing_evals or ck not in oracle_evals or ck not in needle_evals
    ]
    missing_capacity = [c for c in ("1m", "4x256k") if c not in cap_evals]
    mini_missing_global = (
        bool(missing_mini)
        or coding_eval is None
        or serving_eval is None
        or sat_eval is None
        or bool(missing_capacity)
    )

    # Exact global verdict precedence:
    # FAIL_LEDGER_INTEGRITY / FAIL_MANIFEST_CONTAMINATION > BLOCKED_MIXED_BASELINE_ADMISSION
    # > BLOCKED_BASELINE_FAULT / HOLD_BASELINE_FAILURE > NO_GO > HOLD_UNVERIFIED_KV_MEMORY
    # > HOLD_INCOMPLETE > THERMALLY_INCONCLUSIVE > INCONCLUSIVE > INCOMPLETE_PENDING_MAC17_6 > PROMOTE
    if "BLOCKED_MIXED_BASELINE_ADMISSION" in all_statuses:
        verdict = "BLOCKED_MIXED_BASELINE_ADMISSION"
    elif "BLOCKED_BASELINE_FAULT" in all_statuses:
        verdict = "BLOCKED_BASELINE_FAULT"
    elif "HOLD_BASELINE_FAILURE" in all_statuses:
        verdict = "HOLD_BASELINE_FAILURE"
    elif "HOLD_DEGENERATE_CODING_BASELINE" in all_statuses:
        verdict = "HOLD_DEGENERATE_CODING_BASELINE"
    elif any(
        s
        in (
            "FAIL",
            "FAIL_INFRA_FAULT",
            "FAIL_ENVIRONMENT_INVALID",
            "FAIL_DEGENERATE_POSITIVE_CONTROL",
            "HOLD_NO_GO",
        )
        for s in all_statuses
    ):
        verdict = "NO_GO"
    elif "HOLD_UNVERIFIED_KV_MEMORY" in all_statuses:
        verdict = "HOLD_UNVERIFIED_KV_MEMORY"
    elif (
        mini_missing_global
        or probe_incomplete
        or any(s == "HOLD_INCOMPLETE" for s in all_statuses)
        or (has_any_max_cell and bool(missing_max))
    ):
        verdict = "HOLD_INCOMPLETE"
    elif "THERMALLY_INCONCLUSIVE" in all_statuses:
        verdict = "THERMALLY_INCONCLUSIVE"
    elif "INCONCLUSIVE" in all_statuses:
        verdict = "INCONCLUSIVE"
    elif not has_any_max_cell or missing_max:
        verdict = "INCOMPLETE_PENDING_MAC17_6"
    else:
        verdict = "PROMOTE"

    return {
        "verdict": verdict,
        "confirmatory_eligible": True,
        "selected_arm_id": cand_arm_id,
        "baseline_arm_id": resolved_base_arm_id,
        "selected_kv_format": cand_arm.kv_format,
        "dev_lock_sha256": dev_lock["lock_sha256"],
        "manifest_sha256": expected_m_sha,
        "m_hypotheses": m_hyp,
        "bonferroni_alpha": alpha_adj,
        "missing_mac17_16_cells": missing_mini,
        "missing_mac17_6_cells": missing_max,
        "missing_capacity_cells": missing_capacity,
        "oracle_admission_probe": probe_eval,
        "timing_cells": timing_evals,
        "oracle_cells": oracle_evals,
        "needle_cells": needle_evals,
        "saturation": sat_eval,
        "coding": coding_eval,
        "capacity_cells": cap_evals,
        "serving": serving_eval,
    }


# ---------------------------------------------------------------------------
# Live cell drivers (timing, multi-position oracle, 4x256K capacity, dev & holdout)
# ---------------------------------------------------------------------------


def run_timing_cell_live(
    *,
    cell_name: str,
    workloads: Sequence[dict[str, Any]],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    base_arm_id: str = "stock_resident_int8",
    cand_arm_id: str = "dcbox_b16_union_int8",
    manifest: dict[str, Any] | None = None,
    corpus_tokens_by_doc: dict[str, Sequence[int]] | None = None,
    max_memory_bytes: int | str = "auto",
    max_cache_disk_bytes: int = 32 * (1 << 30),
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    poll_interval_s: float = 0.25,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    min_raw_samples: int = MIN_ENV_RAW_SAMPLES,
    min_decode_samples: int = MIN_ENV_DECODE_SAMPLES,
    ledger_path: Path | None = None,
    reserved_holdout_ledger: Path | DualHoldoutLedger | None = None,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
    existing_tetrads: Sequence[dict[str, Any]] | None = None,
    blocked_workload_ids: set[str] | None = None,
    on_tetrad_wall_s: Callable[[str, float | None], None] | None = None,
    on_tetrad_checkpoint: Callable[[], None] | None = None,
) -> tuple[list[TetradResult], dict[str, Any]]:
    if base_arm_id not in ARM_CONFIGS or cand_arm_id not in ARM_CONFIGS:
        raise ValueError(f"invalid arms: base={base_arm_id!r}, cand={cand_arm_id!r}")
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    base_arm = ARM_CONFIGS[base_arm_id]
    cand_arm = ARM_CONFIGS[cand_arm_id]
    base_binary = stock_binary if base_arm.is_stock else candidate_binary
    cand_binary = stock_binary if cand_arm.is_stock else candidate_binary
    manifest_sha = str((manifest or {}).get("manifest_sha256", ""))
    base_bid = (manifest or {}).get(
        "stock_build_id" if base_arm.is_stock else "candidate_build_id"
    )
    cand_bid = (manifest or {}).get(
        "stock_build_id" if cand_arm.is_stock else "candidate_build_id"
    )

    expected_artifacts: dict[str, Any] = {}
    observed_artifacts: dict[str, Any] = {}
    machine_id = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    expected_mac = parse_cell_key(cell_name)[0] if ":" in cell_name else None
    ctx_id = parse_cell_key(cell_name)[1] if ":" in cell_name else None

    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError(
                "verify_artifacts=True requires a frozen manifest"
            )
        for aid, bpath in ((base_arm_id, base_binary), (cand_arm_id, cand_binary)):
            checked = verify_on_disk_artifacts(
                manifest,
                aid,
                bpath,
                model_root,
                hardware_model_provider=lambda: machine_id,
                expected_machine_id=expected_mac,
            )
            expected_artifacts[aid] = checked["expected_artifacts"]
            observed_artifacts[aid] = checked["observed_artifacts"]

    results: list[TetradResult] = []
    persisted_tetrads: list[dict[str, Any]] = []
    resumed_by_wid: dict[str, dict[str, Any]] = {}
    if existing_tetrads:
        for raw_t in existing_tetrads:
            if isinstance(raw_t, dict) and raw_t.get("workload_id"):
                resumed_by_wid[str(raw_t["workload_id"])] = raw_t

    def _flush_ledger() -> None:
        if ledger_path is not None:
            atomic_write_json(
                ledger_path,
                {
                    "manifest_sha256": manifest_sha,
                    "machine_id": machine_id,
                    "cell": cell_name,
                    "base_arm_id": base_arm_id,
                    "cand_arm_id": cand_arm_id,
                    "expected_artifacts": expected_artifacts,
                    "observed_artifacts": observed_artifacts,
                    "tetrads": persisted_tetrads,
                },
            )

    for idx, item in enumerate(workloads):
        wid = str(item["workload_id"])
        order = str(item["order"])
        pt = int(item["prompt_tokens"])
        ot = int(item["max_output_tokens"])
        validate_workload_budget(pt, ot, context_id=ctx_id, diagnostic=diagnostic)
        if wid in resumed_by_wid:
            prev_t = _tetrad_from_dict(resumed_by_wid[wid])
            if prev_t.order == order:
                results.append(prev_t)
                persisted_tetrads.append(dataclasses.asdict(prev_t))
                if on_tetrad_wall_s is not None and ctx_id is not None:
                    on_tetrad_wall_s(ctx_id, None)
                continue
        if blocked_workload_ids and wid in blocked_workload_ids:
            # Permanently failed/interrupted item from a prior attempt is NEVER re-run on resume.
            continue
        doc_id = str(item.get("document_id", ""))
        if corpus_tokens_by_doc is not None and doc_id in corpus_tokens_by_doc:
            frozen_tokens = list(corpus_tokens_by_doc[doc_id][:pt])
        elif "prompt_token_ids" in item:
            frozen_tokens = [int(t) for t in item["prompt_token_ids"][:pt]]
        else:
            tok_seed = int(item.get("seed", 10_000 + idx))
            frozen_tokens = synthetic_prompt_tokens(pt, tok_seed)
        if len(frozen_tokens) != pt:
            raise ValueError(
                f"workload {wid!r} supplied {len(frozen_tokens)} tokens != {pt}"
            )
        prompt_sha = tokens_sha256(frozen_tokens)
        if item.get("tokens_sha256") and prompt_sha != item["tokens_sha256"]:
            raise ValueError(f"workload {wid!r} tokens_sha256 mismatch")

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
            exp_bid = base_bid if is_base else cand_bid
            emb_bid = (
                observed_artifacts[arm.arm_id]["embedded_build_id_observed"]
                if arm.arm_id in observed_artifacts
                else (exp_bid or "")
            )
            salt = f"{cell_name}-{wid}-slot{slot_idx}-{manifest_sha[:12]}"
            scratch = create_owned_scratch_root()
            try:
                cmd = build_native_command(
                    binary,
                    model_root,
                    arm.arm_id,
                    max_context=pt + ot,
                    max_memory_bytes=max_memory_bytes,
                    max_cache_disk_bytes=(
                        0 if arm.kind == "resident" else max_cache_disk_bytes
                    ),
                    max_concurrent_requests=1,
                )
                session = NativeSession(
                    cmd,
                    owned_scratch_root=scratch,
                    runtime_factory=runtime_factory,
                    skip_process_preflight=skip_process_preflight,
                    owned_pids_sink=(owned_pids, owned_pids_lock),
                    expected_build_id=exp_bid,
                    embedded_build_id=emb_bid,
                )
                try:
                    with session:
                        if arm.arm_id in observed_artifacts:
                            observed_artifacts[arm.arm_id][
                                "runtime_build_id_observed"
                            ] = session.runtime_build_id
                        with active_session_lock:
                            active_session.append(session)
                        try:
                            with measured_window() as (mark_decode, stop_monitor):
                                return session.run_generation(
                                    frozen_tokens,
                                    ot,
                                    arm=arm,
                                    cache_salt=salt,
                                    expected_build_id=exp_bid,
                                    require_spill_activity=(arm.kind == "dcbox"),
                                    on_first_emit=mark_decode,
                                    on_done=stop_monitor,
                                )
                        finally:
                            with active_session_lock:
                                if session in active_session:
                                    active_session.remove(session)
                except native_runtime.EngineStartFailed as start_err:
                    event = start_err.event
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
                        valid_b = req_b > bud_b > 0
                        return RunSample(
                            ok=False,
                            tokens_per_second=0.0,
                            failure_kind=(
                                "memory_budget_admission"
                                if valid_b
                                else "invalid_memory_budget_bytes"
                            ),
                            memory_capacity_receipt_verified=valid_b,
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
                        and arm.kind == "resident"
                    ):
                        plan_ctx = int(event.plan_context_tokens)
                        req_ctx = pt + ot
                        valid_ctx = 0 < plan_ctx < req_ctx
                        return RunSample(
                            ok=False,
                            tokens_per_second=0.0,
                            failure_kind=(
                                "context_budget_admission"
                                if valid_ctx
                                else "invalid_context_budget_plan_bound"
                            ),
                            memory_capacity_receipt_verified=valid_ctx,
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
                        failure_kind=f"start_failed_{event.kind.name.lower()}",
                        workload_tokens_sha256=prompt_sha,
                        embedded_build_id_observed=emb_bid,
                        runtime_build_id_observed=None,
                        cache_salt=salt,
                    )
            finally:
                safe_cleanup_owned_path(scratch, scratch)

        effective_probe = (
            probe_env
            if probe_env is not None
            else (
                lambda: probe_macos_environment(
                    own_pids_provider=_dynamic_own_pids,
                    status_provider=_dynamic_status,
                    timeout_s=probe_timeout_s,
                )
            )
        )

        def _emit_ledger(entry: dict[str, Any]) -> None:
            if reserved_holdout_ledger is None:
                return
            if isinstance(reserved_holdout_ledger, DualHoldoutLedger):
                reserved_holdout_ledger.append(entry)
            else:
                append_holdout_attempt(reserved_holdout_ledger, entry)

        timing_stage = f"{cell_name}:timing"
        if not skip_process_preflight:
            _assert_no_conflicting_splash_processes({os.getpid()})
        _emit_ledger(
            {
                "kind": "item_start",
                "stage": timing_stage,
                "item_id": wid,
                "attempt_idx": 0,
                "ts_unix_s": time.time(),
            }
        )

        def _on_attempt(att: TetradAttempt) -> None:
            _emit_ledger(
                {
                    "kind": "tetrad_attempt",
                    "stage": timing_stage,
                    "item_id": wid,
                    "workload_id": wid,
                    "attempt_idx": int(att.attempt_index),
                    "attempt": dataclasses.asdict(att),
                }
            )
            if not att.quiet and int(att.attempt_index) < MAX_THERMAL_REPEATS:
                next_idx = int(att.attempt_index) + 1
                _emit_ledger(
                    {
                        "kind": "item_thermal_retry",
                        "stage": timing_stage,
                        "item_id": wid,
                        "attempt_idx": int(att.attempt_index),
                        "next_attempt_idx": next_idx,
                        "ts_unix_s": time.time(),
                    }
                )
                _emit_ledger(
                    {
                        "kind": "item_start",
                        "stage": timing_stage,
                        "item_id": wid,
                        "attempt_idx": next_idx,
                        "ts_unix_s": time.time(),
                    }
                )

        t_wall_0 = time.monotonic()
        try:
            tetrad = run_tetrad_with_guard(
                wid,
                order,
                _exec,
                effective_probe,
                base_arm=base_arm,
                cand_arm=cand_arm,
                poll_interval_s=poll_interval_s,
                probe_timeout_s=probe_timeout_s,
                workload_spec=item,
                min_raw_samples=min_raw_samples,
                min_decode_samples=min_decode_samples,
                uses_measured_window=True,
                allow_expected_baseline_capacity_refusal=(
                    ctx_id not in CONFIRMATORY_CONTEXT_IDS
                ),
                on_attempt=_on_attempt,
            )
        except BaseException as exc:
            _emit_ledger(
                {
                    "kind": "item_failure",
                    "stage": timing_stage,
                    "item_id": wid,
                    "attempt_idx": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                    "ts_unix_s": time.time(),
                }
            )
            raise
        t_wall_s = max(1e-6, time.monotonic() - t_wall_0)
        if on_tetrad_wall_s is not None and ctx_id is not None:
            on_tetrad_wall_s(ctx_id, t_wall_s)
        tet_dict = dataclasses.asdict(tetrad)
        _emit_ledger(
            {
                "kind": "item_done",
                "stage": timing_stage,
                "item_id": wid,
                "attempt_idx": int(tetrad.repeats),
                "receipt_sha256": canonical_receipt_sha256(tet_dict),
                "wall_s": t_wall_s,
                "ts_unix_s": time.time(),
            }
        )
        results.append(tetrad)
        persisted_tetrads.append(tet_dict)
        _flush_ledger()
        if on_tetrad_checkpoint is not None:
            on_tetrad_checkpoint()

    if persisted_tetrads:
        _flush_ledger()

    return results, {
        "cell": cell_name,
        "machine_id": machine_id,
        "base_arm_id": base_arm_id,
        "cand_arm_id": cand_arm_id,
        "expected_artifacts": expected_artifacts,
        "observed_artifacts": observed_artifacts,
    }


ALLOWED_CODING_VERIFIER_KEYS = frozenset({"verifier_cmd", "verifier_timeout_s"})
UNSUPPORTED_CODING_VERIFIER_KEYS = frozenset(
    {"verifier_module", "verifier_fn", "verifier_script", "verifier_py"}
)


def validate_coding_tasks_payload(
    tasks: Any,
    *,
    forbidden_first_pages: set[str] | None = None,
    diagnostic: bool = False,
) -> list[str]:
    """Validate frozen coding guardrail tasks strictly from real token IDs, disjoint prefixes, & whitelisted verifier_cmd."""
    if not isinstance(tasks, list) or not tasks:
        return ["coding_tasks must be a non-empty list"]
    errors: list[str] = []
    if not diagnostic and len(tasks) != CODING_TASKS_COUNT:
        errors.append(
            f"confirmatory coding_tasks requires exactly {CODING_TASKS_COUNT} tasks, got {len(tasks)}"
        )
    seen_ids: set[str] = set()
    seen_prompt_shas: set[str] = set()
    seen_first_pages: set[str] = set()
    for idx, t in enumerate(tasks):
        if not isinstance(t, dict):
            errors.append(f"coding_tasks[{idx}] must be an object")
            continue
        tid = str(t.get("task_id") or "")
        if not tid or tid in seen_ids:
            errors.append(f"coding_tasks[{idx}] missing or duplicate task_id {tid!r}")
        else:
            seen_ids.add(tid)

        # Reject unsupported/ignored verifier keys (e.g. verifier_module) in ALL modes!
        bad_ver_keys = sorted(
            k
            for k in t
            if k in UNSUPPORTED_CODING_VERIFIER_KEYS
            or (k.startswith("verifier_") and k not in ALLOWED_CODING_VERIFIER_KEYS)
        )
        if bad_ver_keys:
            errors.append(
                f"coding task {tid!r} contains unsupported verifier field(s): {bad_ver_keys}"
            )

        tok_list: list[int] | None = None
        if isinstance(t.get("prompt_tokens"), list):
            tok_list = t["prompt_tokens"]
        elif isinstance(t.get("tokens"), list):
            tok_list = t["tokens"]

        declared_pt: int | None = None
        if "prompt_token_count" in t and _is_strict_int(t["prompt_token_count"]):
            declared_pt = int(t["prompt_token_count"])
        elif _is_strict_int(t.get("prompt_tokens")):
            declared_pt = int(t["prompt_tokens"])

        ot = int(t.get("max_output_tokens", CODING_DEFAULT_MAX_OUTPUT_TOKENS))

        if tok_list is not None:
            if not tok_list or not all(_is_strict_int(x) and x >= 0 for x in tok_list):
                errors.append(
                    f"coding task {tid!r} prompt_tokens must be a non-empty list of non-negative ints"
                )
                continue
            actual_len = len(tok_list)
            if declared_pt is not None and declared_pt != actual_len:
                errors.append(
                    f"coding task {tid!r} declared prompt_token_count={declared_pt} != actual len(prompt_tokens)={actual_len}"
                )
            psha = tokens_sha256(tok_list)
            if psha in seen_prompt_shas:
                errors.append(
                    f"coding task {tid!r} duplicates another task's prompt_sha256"
                )
            seen_prompt_shas.add(psha)
            if actual_len >= KV_PAGE_TOKENS:
                fp = tokens_sha256(tok_list[:KV_PAGE_TOKENS])
                if fp in seen_first_pages:
                    errors.append(
                        f"coding task {tid!r} duplicates another task's first_page_sha256"
                    )
                seen_first_pages.add(fp)
                if forbidden_first_pages and fp in forbidden_first_pages:
                    errors.append(
                        f"coding task {tid!r} shares first_page_sha256 with Dev/Holdout corpus"
                    )
            if not diagnostic:
                if not (
                    CODING_MIN_PROMPT_TOKENS <= actual_len <= CODING_MAX_PROMPT_TOKENS
                ):
                    errors.append(
                        f"coding task {tid!r} len(prompt_tokens)={actual_len} outside "
                        f"[{CODING_MIN_PROMPT_TOKENS}, {CODING_MAX_PROMPT_TOKENS}]"
                    )
                elif ot < CODING_MIN_MAX_OUTPUT_TOKENS:
                    errors.append(
                        f"coding task {tid!r} max_output_tokens={ot} < {CODING_MIN_MAX_OUTPUT_TOKENS}"
                    )
                elif actual_len + ot > MAX_LOGICAL_TOKENS:
                    errors.append(
                        f"coding task {tid!r} prompt+output={actual_len + ot} > {MAX_LOGICAL_TOKENS}"
                    )
        else:
            if not diagnostic:
                errors.append(
                    f"coding task {tid!r} missing required real token list 'prompt_tokens: list[int]'"
                )
            elif isinstance(t.get("prompt_text"), str) and t["prompt_text"]:
                t_sha = normalized_text_sha256(t["prompt_text"])
                if t_sha in seen_prompt_shas:
                    errors.append(
                        f"coding task {tid!r} duplicates another task's prompt_text"
                    )
                seen_prompt_shas.add(t_sha)

        if not diagnostic:
            v_cmd = t.get("verifier_cmd")
            if (
                not isinstance(v_cmd, list)
                or not v_cmd
                or not all(isinstance(arg, str) and arg for arg in v_cmd)
            ):
                errors.append(
                    f"coding task {tid!r} requires non-empty verifier_cmd: list[str]"
                )
    return errors


def validate_capacity_1m_payload(raw_1m: Any, *, diagnostic: bool = False) -> list[str]:
    """Validate pinned 1M capacity vector (`prompt_tokens >= 1_044_480`, `pt + ot <= 1_048_576`)."""
    if isinstance(raw_1m, dict):
        toks = raw_1m.get("tokens")
        ot = int(raw_1m.get("max_output_tokens", 2_048))
    else:
        toks = raw_1m
        ot = 16 if diagnostic else 2_048
    if not isinstance(toks, list) or not toks:
        return ["capacity_1m must contain a non-empty token vector"]
    if not diagnostic:
        if len(toks) < CAPACITY_1M_MIN_PROMPT_TOKENS:
            return [
                f"capacity_1m prompt_tokens={len(toks)} < {CAPACITY_1M_MIN_PROMPT_TOKENS}"
            ]
        if len(toks) + ot > MAX_LOGICAL_TOKENS:
            return [
                f"capacity_1m prompt+output={len(toks) + ot} > {MAX_LOGICAL_TOKENS}"
            ]
    return []


def validate_capacity_4x256k_payload(
    raw_4x: Any,
    *,
    forbidden_first_pages: set[str] | None = None,
    diagnostic: bool = False,
) -> list[str]:
    """Validate pinned 4x256K capacity vectors: 4 lanes, [240_000, 241_664] input tokens, 20_480 output, disjoint prefixes."""
    if isinstance(raw_4x, dict):
        vecs = raw_4x.get("vectors")
        ot = int(raw_4x.get("max_output_tokens", CAPACITY_4X256K_OUTPUT_TOKENS))
    else:
        vecs = raw_4x
        ot = 16 if diagnostic else CAPACITY_4X256K_OUTPUT_TOKENS
    if not isinstance(vecs, list) or len(vecs) != CAPACITY_4X256K_LANES:
        return [
            f"capacity_4x256k must contain exactly {CAPACITY_4X256K_LANES} lanes, "
            f"got {len(vecs) if isinstance(vecs, list) else type(vecs).__name__}"
        ]
    errors: list[str] = []
    if not diagnostic and ot != CAPACITY_4X256K_OUTPUT_TOKENS:
        errors.append(
            f"capacity_4x256k max_output_tokens={ot} != required {CAPACITY_4X256K_OUTPUT_TOKENS}"
        )
    seen_fps: set[str] = set()
    for lane_idx, vec in enumerate(vecs):
        if not isinstance(vec, list) or len(vec) < KV_PAGE_TOKENS:
            errors.append(
                f"capacity_4x256k lane {lane_idx} must have >= {KV_PAGE_TOKENS} tokens"
            )
            continue
        if not diagnostic:
            if not (
                CAPACITY_4X256K_MIN_PROMPT_TOKENS
                <= len(vec)
                <= CAPACITY_4X256K_MAX_PROMPT_TOKENS
            ):
                errors.append(
                    f"capacity_4x256k lane {lane_idx} prompt_tokens={len(vec)} outside "
                    f"[{CAPACITY_4X256K_MIN_PROMPT_TOKENS}, {CAPACITY_4X256K_MAX_PROMPT_TOKENS}]"
                )
            if len(vec) + CAPACITY_4X256K_OUTPUT_TOKENS > CAPACITY_4X256K_TOTAL_TOKENS:
                errors.append(
                    f"capacity_4x256k lane {lane_idx} prompt+output="
                    f"{len(vec) + CAPACITY_4X256K_OUTPUT_TOKENS} > {CAPACITY_4X256K_TOTAL_TOKENS}"
                )
        fp = tokens_sha256(vec[:KV_PAGE_TOKENS])
        if fp in seen_fps:
            errors.append(
                f"capacity_4x256k lane {lane_idx} duplicates another lane's first_page_sha256"
            )
        seen_fps.add(fp)
        if forbidden_first_pages and fp in forbidden_first_pages:
            errors.append(
                f"capacity_4x256k lane {lane_idx} shares first_page_sha256 with Dev/Holdout corpus"
            )
    return errors


def _collect_manifest_first_pages(*manifests: dict[str, Any] | None) -> set[str]:
    fps: set[str] = set()
    for m in manifests:
        if not isinstance(m, dict):
            continue
        for cell in m.get("cells", {}).values():
            for w in cell.get("workloads", []):
                fp = str(w.get("first_page_sha256") or "")
                if fp:
                    fps.add(fp)
    return fps


def generate_pinned_capacity_assets(
    asset_dir: Path,
    *,
    seed: int,
    forbidden_first_pages: set[str] | None = None,
    diagnostic: bool = False,
) -> tuple[Path, Path]:
    """Deterministically generate and write `capacity_1m.json` and `capacity_4x256k.json` with disjoint prefixes."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    pt_1m = 64 if diagnostic else CONTEXT_BUDGETS["1m"][0]
    ot_1m = 16 if diagnostic else CONTEXT_BUDGETS["1m"][1]
    pt_4x = 64 if diagnostic else CAPACITY_4X256K_PROMPT_TOKENS
    ot_4x = 16 if diagnostic else CAPACITY_4X256K_OUTPUT_TOKENS

    used_fps = set(forbidden_first_pages or set())
    toks_1m = synthetic_prompt_tokens(pt_1m, seed + 900_001)
    used_fps.add(tokens_sha256(toks_1m[:KV_PAGE_TOKENS]))

    vecs_4x: list[list[int]] = []
    for lane in range(CAPACITY_4X256K_LANES):
        s_try = seed + 910_000 + lane * 1_009
        while True:
            cand = synthetic_prompt_tokens(pt_4x, s_try)
            fp = tokens_sha256(cand[:KV_PAGE_TOKENS])
            if fp not in used_fps:
                used_fps.add(fp)
                vecs_4x.append(cand)
                break
            s_try += 1

    p_1m = asset_dir / "capacity_1m.json"
    p_4x = asset_dir / "capacity_4x256k.json"
    atomic_write_json(p_1m, {"tokens": toks_1m, "max_output_tokens": ot_1m})
    atomic_write_json(p_4x, {"vectors": vecs_4x, "max_output_tokens": ot_4x})
    return p_1m, p_4x


def compute_holdout_asset_pins(
    *,
    coding_tasks_path: Path | None = None,
    capacity_1m_path: Path | None = None,
    capacity_4x256k_path: Path | None = None,
    serving_tree_root: Path | None = None,
    forbidden_first_pages: set[str] | None = None,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """Compute and validate SHA-256 pins for auxiliary Holdout inputs so manifests freeze all confirmatory assets."""
    pins: dict[str, Any] = {}
    if coding_tasks_path is not None:
        resolved = coding_tasks_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"holdout asset 'coding_tasks' not found: {resolved}"
            )
        raw_c = load_strict_json(resolved)
        tasks = (
            raw_c["tasks"] if isinstance(raw_c, dict) and "tasks" in raw_c else raw_c
        )
        errs = validate_coding_tasks_payload(
            tasks,
            forbidden_first_pages=forbidden_first_pages,
            diagnostic=diagnostic,
        )
        if errs:
            raise ValueError("invalid coding_tasks asset: " + "; ".join(errs))
        pins["coding_tasks"] = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
            "count": len(tasks),
        }
    if capacity_1m_path is not None:
        resolved = capacity_1m_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"holdout asset 'capacity_1m' not found: {resolved}"
            )
        raw_1m = load_strict_json(resolved)
        errs = validate_capacity_1m_payload(raw_1m, diagnostic=diagnostic)
        if errs:
            raise ValueError("invalid capacity_1m asset: " + "; ".join(errs))
        toks = raw_1m["tokens"] if isinstance(raw_1m, dict) else raw_1m
        pins["capacity_1m"] = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
            "prompt_tokens": len(toks),
        }
    if capacity_4x256k_path is not None:
        resolved = capacity_4x256k_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"holdout asset 'capacity_4x256k' not found: {resolved}"
            )
        raw_4x = load_strict_json(resolved)
        errs = validate_capacity_4x256k_payload(
            raw_4x,
            forbidden_first_pages=forbidden_first_pages,
            diagnostic=diagnostic,
        )
        if errs:
            raise ValueError("invalid capacity_4x256k asset: " + "; ".join(errs))
        vecs = raw_4x["vectors"] if isinstance(raw_4x, dict) else raw_4x
        pins["capacity_4x256k"] = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
            "lanes": len(vecs),
            "first_pages_sha256": [tokens_sha256(v[:KV_PAGE_TOKENS]) for v in vecs],
        }
    if serving_tree_root is not None:
        tree = serving_tree_root.resolve()
        serving_files: dict[str, str] = {}
        for rel in (
            "dev/benchmarks/serving/run.py",
            "dev/benchmarks/serving/check.py",
            "dev/benchmarks/serving/clients.py",
        ):
            fp = tree / rel
            if not fp.is_file():
                if not diagnostic:
                    raise FileNotFoundError(
                        f"required serving harness file missing: {fp}"
                    )
            else:
                serving_files[rel] = sha256_file(fp)
        pins["serving_tree"] = {"path": str(tree), "files_sha256": serving_files}
    return pins


def verify_holdout_asset_pins(
    manifest: dict[str, Any],
    *,
    coding_tasks_path: Path | None = None,
    capacity_1m_path: Path | None = None,
    capacity_4x256k_path: Path | None = None,
    serving_tree_root: Path | None = None,
    dev_manifest: dict[str, Any] | None = None,
    require_complete: bool = False,
) -> list[str]:
    """Verify pinned Holdout assets exist, match manifest SHA-256 digests, and reject unpinned overrides."""
    diagnostic = bool(manifest.get("diagnostic", False))
    pins = manifest.get("holdout_assets")
    overrides = {
        "coding_tasks": coding_tasks_path,
        "capacity_1m": capacity_1m_path,
        "capacity_4x256k": capacity_4x256k_path,
    }
    errors: list[str] = []

    if not isinstance(pins, dict) or not pins:
        if require_complete:
            return [
                "confirmatory Holdout manifest missing mandatory holdout_assets pins "
                "(requires coding_tasks, capacity_1m, capacity_4x256k, serving_tree)"
            ]
        # Even outside require_complete, reject unpinned CLI overrides on non-diagnostic Holdout!
        if manifest.get("split") == "holdout" and not diagnostic:
            provided = [k for k, v in overrides.items() if v is not None]
            if provided:
                return [
                    f"unpinned CLI override(s) {provided} rejected: manifest.holdout_assets is empty"
                ]
        return []

    if require_complete:
        for req_key in (
            "coding_tasks",
            "capacity_1m",
            "capacity_4x256k",
            "serving_tree",
        ):
            if not isinstance(pins.get(req_key), dict):
                errors.append(
                    f"confirmatory Holdout manifest missing mandatory holdout_assets[{req_key!r}] pin"
                )

    forbidden_fps = _collect_manifest_first_pages(manifest, dev_manifest)
    for key, override_path in overrides.items():
        pin = pins.get(key)
        if override_path is not None and not isinstance(pin, dict):
            errors.append(
                f"unpinned CLI override for {key!r} rejected (not pinned in manifest.holdout_assets)"
            )
            continue
        if not isinstance(pin, dict):
            continue
        expected_sha = pin.get("sha256")
        if not _is_hex64(expected_sha):
            errors.append(f"pinned holdout asset {key!r} missing valid 64-hex sha256")
            continue
        raw_path = override_path or (Path(pin["path"]) if pin.get("path") else None)
        if raw_path is None or not Path(raw_path).is_file():
            errors.append(f"pinned holdout asset {key!r} missing at {raw_path}")
            continue
        actual_sha = sha256_file(Path(raw_path))
        if actual_sha != expected_sha:
            errors.append(
                f"pinned holdout asset {key!r} sha256 mismatch: {actual_sha[:12]} != {str(expected_sha)[:12]}"
            )
            continue
        # Validate content schema of verified asset file.
        try:
            payload = load_strict_json(Path(raw_path))
        except Exception as err:
            errors.append(f"pinned holdout asset {key!r} JSON parse failed: {err}")
            continue
        if key == "coding_tasks":
            tasks = (
                payload["tasks"]
                if isinstance(payload, dict) and "tasks" in payload
                else payload
            )
            errors.extend(
                validate_coding_tasks_payload(
                    tasks,
                    forbidden_first_pages=forbidden_fps,
                    diagnostic=diagnostic,
                )
            )
        elif key == "capacity_1m":
            errors.extend(validate_capacity_1m_payload(payload, diagnostic=diagnostic))
        elif key == "capacity_4x256k":
            errors.extend(
                validate_capacity_4x256k_payload(
                    payload,
                    forbidden_first_pages=forbidden_fps,
                    diagnostic=diagnostic,
                )
            )

    s_pin = pins.get("serving_tree")
    if serving_tree_root is not None and not isinstance(s_pin, dict) and not diagnostic:
        errors.append(
            "unpinned CLI override for 'serving_tree' rejected (not pinned in manifest.holdout_assets)"
        )
    elif isinstance(s_pin, dict):
        tree = (
            serving_tree_root.resolve()
            if serving_tree_root is not None
            else (Path(s_pin["path"]) if s_pin.get("path") else None)
        )
        files_sha = s_pin.get("files_sha256") or {}
        req_serving_files = (
            "dev/benchmarks/serving/run.py",
            "dev/benchmarks/serving/check.py",
            "dev/benchmarks/serving/clients.py",
        )
        if tree is None or not tree.is_dir():
            errors.append(f"pinned serving_tree missing at {tree}")
        elif not isinstance(files_sha, dict):
            errors.append("pinned serving_tree missing files_sha256 map")
        else:
            if require_complete:
                for rel in req_serving_files:
                    if not _is_hex64(files_sha.get(rel)):
                        errors.append(
                            f"pinned serving_tree missing required sha256 for {rel!r}"
                        )
            for rel, exp_sha in files_sha.items():
                fp = tree / rel
                if not fp.is_file():
                    errors.append(f"pinned serving file missing: {fp}")
                elif sha256_file(fp) != exp_sha:
                    errors.append(f"pinned serving file {rel!r} sha256 mismatch")
    return errors


def load_pinned_holdout_assets(
    manifest: dict[str, Any],
    *,
    coding_tasks_path: Path | None = None,
    capacity_1m_path: Path | None = None,
    capacity_4x256k_path: Path | None = None,
    serving_tree_root: Path | None = None,
    dev_manifest: dict[str, Any] | None = None,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Load and SHA-256-verify auxiliary Holdout inputs from `holdout_manifest['holdout_assets']`."""
    pin_errs = verify_holdout_asset_pins(
        manifest,
        coding_tasks_path=coding_tasks_path,
        capacity_1m_path=capacity_1m_path,
        capacity_4x256k_path=capacity_4x256k_path,
        serving_tree_root=serving_tree_root,
        dev_manifest=dev_manifest,
        require_complete=require_complete,
    )
    if pin_errs:
        raise ArtifactVerificationError("; ".join(pin_errs))
    pins = manifest.get("holdout_assets") or {}
    loaded: dict[str, Any] = {
        "coding_tasks": None,
        "capacity_1m_tokens": None,
        "capacity_4x256k_vectors": None,
        "serving_tree_root": serving_tree_root,
    }
    c_path = coding_tasks_path or (
        Path(pins["coding_tasks"]["path"])
        if isinstance(pins.get("coding_tasks"), dict)
        and pins["coding_tasks"].get("path")
        else None
    )
    if c_path is not None:
        raw_c = load_strict_json(c_path)
        loaded["coding_tasks"] = (
            raw_c["tasks"] if isinstance(raw_c, dict) and "tasks" in raw_c else raw_c
        )
    m1_path = capacity_1m_path or (
        Path(pins["capacity_1m"]["path"])
        if isinstance(pins.get("capacity_1m"), dict) and pins["capacity_1m"].get("path")
        else None
    )
    if m1_path is not None:
        raw_1m = load_strict_json(m1_path)
        loaded["capacity_1m_tokens"] = (
            raw_1m["tokens"]
            if isinstance(raw_1m, dict) and "tokens" in raw_1m
            else raw_1m
        )
    c4_path = capacity_4x256k_path or (
        Path(pins["capacity_4x256k"]["path"])
        if isinstance(pins.get("capacity_4x256k"), dict)
        and pins["capacity_4x256k"].get("path")
        else None
    )
    if c4_path is not None:
        raw_4x = load_strict_json(c4_path)
        loaded["capacity_4x256k_vectors"] = (
            raw_4x["vectors"]
            if isinstance(raw_4x, dict) and "vectors" in raw_4x
            else raw_4x
        )
    if loaded["serving_tree_root"] is None and isinstance(
        pins.get("serving_tree"), dict
    ):
        s_path = pins["serving_tree"].get("path")
        if s_path:
            loaded["serving_tree_root"] = Path(s_path)
    return loaded


def preflight_validate_run(
    *,
    manifest: dict[str, Any],
    arms: Sequence[str],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    target_machine_id: str | None = None,
    corpus_tokens_by_doc: dict[str, Sequence[int]] | None = None,
    dev_manifest: dict[str, Any] | None = None,
    dev_receipts: dict[str, Any] | None = None,
    dev_lock: dict[str, Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    coding_tasks_path: Path | None = None,
    capacity_1m_path: Path | None = None,
    capacity_4x256k_path: Path | None = None,
    serving_tree_root: Path | None = None,
    indexer_binary: Path | None = None,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
) -> tuple[str, list[str]]:
    """Run ALL preflight checks BEFORE launching any engine subprocess or reserving any Holdout lock."""
    actual_machine = (
        hardware_model_provider()
        if hardware_model_provider is not None
        else detect_hardware_model()
    )
    resolved_machine = target_machine_id or actual_machine
    if resolved_machine != actual_machine:
        raise RuntimeError(
            f"target machine_id={resolved_machine!r} != current host hw.model={actual_machine!r}"
        )

    if not skip_process_preflight:
        proc_table = collect_macos_process_table(timeout_s=5.0)
        conflicts = check_no_conflicting_splash_process_table(proc_table, {os.getpid()})
        if conflicts:
            raise ConflictPreflightError(
                "refusing to start benchmark while another Splash process runs: "
                + "; ".join(conflicts)
            )

    expected_m_sha = canonical_manifest_sha256(manifest)
    if manifest.get("manifest_sha256") != expected_m_sha:
        raise ValueError("manifest.manifest_sha256 mismatch")

    prefix_errs = validate_no_cross_cell_prefix_sharing(manifest)
    if prefix_errs:
        raise ValueError("; ".join(prefix_errs))

    if dev_manifest is not None:
        disjoint = validate_disjoint_manifests(dev_manifest, manifest)
        if disjoint:
            raise DevLockVerificationError("; ".join(disjoint))
    if dev_lock is not None:
        if dev_manifest is None or dev_receipts is None:
            raise DevLockVerificationError(
                "dev_lock verification requires dev_manifest and dev_receipts"
            )
        verify_dev_lock(
            dev_lock,
            dev_manifest,
            dev_receipts,
            manifest,
            allow_diagnostic=diagnostic,
        )

    require_complete_assets = manifest.get("split") == "holdout" and not diagnostic
    asset_errs = verify_holdout_asset_pins(
        manifest,
        coding_tasks_path=coding_tasks_path,
        capacity_1m_path=capacity_1m_path,
        capacity_4x256k_path=capacity_4x256k_path,
        serving_tree_root=serving_tree_root,
        dev_manifest=dev_manifest,
        require_complete=require_complete_assets,
    )
    if asset_errs:
        raise ArtifactVerificationError("; ".join(asset_errs))

    pinned_idx_sha = manifest.get("dcbox_indexer_binary_sha256")
    if not diagnostic and verify_artifacts:
        if manifest.get("split") == "dev" and not _is_hex64(pinned_idx_sha):
            raise ArtifactVerificationError(
                "confirmatory Dev manifest missing valid non-empty 64-hex dcbox_indexer_binary_sha256"
            )
        if pinned_idx_sha is not None:
            if not _is_hex64(pinned_idx_sha):
                raise ArtifactVerificationError(
                    f"invalid dcbox_indexer_binary_sha256 in manifest: {pinned_idx_sha!r}"
                )
            idx_path = indexer_binary or (
                candidate_binary.parent / "tests" / "dcbox-indexer"
            )
            if not idx_path.is_file():
                raise ArtifactVerificationError(
                    f"pinned dcbox-indexer binary not found at {idx_path}"
                )
            actual_idx_sha = sha256_file(idx_path)
            if actual_idx_sha != pinned_idx_sha:
                raise ArtifactVerificationError(
                    f"dcbox-indexer binary sha256 mismatch: {actual_idx_sha[:12]} != {str(pinned_idx_sha)[:12]}"
                )

    if tokenizer is None and not allow_synthetic_tokenizer and not diagnostic:
        AssemblyTextTokenizer(model_root, allow_synthetic_tokenizer=False)

    target_cells = sorted(
        ck
        for ck in manifest.get("cells", {})
        if parse_cell_key(ck)[0] == resolved_machine
    )
    if not target_cells:
        raise ValueError(
            f"manifest contains zero cells for target machine {resolved_machine!r}"
        )

    # Validate EVERY workload's token vector, budget bounds, and frozen SHA-256 up front.
    for ck in target_cells:
        _, ctx_id = parse_cell_key(ck)
        cell = manifest["cells"][ck]
        for idx, item in enumerate(cell.get("workloads", [])):
            wid = str(item["workload_id"])
            pt = int(item["prompt_tokens"])
            ot = int(item["max_output_tokens"])
            validate_workload_budget(pt, ot, context_id=ctx_id, diagnostic=diagnostic)
            doc_id = str(item.get("document_id", ""))
            if corpus_tokens_by_doc is not None and doc_id in corpus_tokens_by_doc:
                toks = list(corpus_tokens_by_doc[doc_id][:pt])
            elif "prompt_token_ids" in item:
                toks = [int(t) for t in item["prompt_token_ids"][:pt]]
            elif diagnostic or manifest.get("workload_source") == "synthetic_seed":
                toks = synthetic_prompt_tokens(pt, int(item.get("seed", 10_000 + idx)))
            else:
                raise ValueError(
                    f"preflight failed: missing corpus token vector for document {doc_id!r} in cell {ck}"
                )
            if len(toks) != pt:
                raise ValueError(
                    f"preflight failed: workload {wid!r} has {len(toks)} tokens != {pt}"
                )
            if (
                item.get("tokens_sha256")
                and tokens_sha256(toks) != item["tokens_sha256"]
            ):
                raise ValueError(
                    f"preflight failed: workload {wid!r} tokens_sha256 mismatch"
                )

    # Verify ALL candidate arms AND their matched Stock Resident baselines up front.
    expanded_arms = expand_planned_arms_with_baselines(arms)
    if verify_artifacts:
        pin_errs = validate_manifest_arm_artifacts(manifest, expanded_arms)
        if pin_errs:
            raise ArtifactVerificationError("; ".join(pin_errs))
        for aid in expanded_arms:
            cfg = ARM_CONFIGS[aid]
            bpath = stock_binary if cfg.is_stock else candidate_binary
            verify_on_disk_artifacts(
                manifest,
                aid,
                bpath,
                model_root,
                hardware_model_provider=lambda: resolved_machine,
                expected_machine_id=resolved_machine,
            )

    return resolved_machine, target_cells


ORACLE_CACHE_CONFLICT_CHECK_PIN_PAIRS = (
    *ORACLE_CACHE_REQUIRED_PIN_PAIRS,
    *ORACLE_CACHE_OPTIONAL_PIN_PAIRS,
    ("binary_sha256", "binary_sha256"),
    ("expected_build_id", "expected_build_id"),
)


def _baseline_oracle_cache_metadata_matches(
    cmeta: dict[str, Any],
    *,
    manifest: dict[str, Any] | None,
    reuse_dev_manifest: dict[str, Any] | None,
    base_arm_id: str,
    base_kv_format: str,
    base_bid: str | None,
    cell_name: str,
    doc_id: str,
    tsha: str,
    positions: Sequence[int],
    vocab_size: int,
    diagnostic: bool = False,
) -> bool:
    """Validate Stock Resident baseline oracle cache metadata fail-closed.

    Rejects any non-empty content pin explicitly present in `cmeta` that conflicts with
    `manifest["arm_artifacts"][base_arm_id]` BEFORE permitting `reuse_dev_manifest` to
    backfill missing legacy pins. Deliberately ignores `mtime_ns`/path-sensitive
    `local_model_json_sha256` while strictly enforcing `portable_config_sha256` and all
    other portable content pins.
    """
    if not isinstance(cmeta, dict):
        return False
    if (
        cmeta.get("stock_build_id") != base_bid
        or cmeta.get("kv_format") != base_kv_format
        or cmeta.get("document_id") != doc_id
        or cmeta.get("tokens_sha256") != tsha
        or cmeta.get("positions") != list(positions)
        or cmeta.get("vocab_size") != vocab_size
    ):
        return False

    manifest_sha = str((manifest or {}).get("manifest_sha256", ""))
    base_pin = ((manifest or {}).get("arm_artifacts") or {}).get(base_arm_id) or {}
    has_base_pin = isinstance(base_pin, dict) and bool(base_pin)

    # First, fail-closed on ANY explicitly present non-empty content pin in `cmeta`
    # that disagrees with the current manifest's portable pin — even in legacy fallback!
    for ck, pk in ORACLE_CACHE_CONFLICT_CHECK_PIN_PAIRS:
        if ck not in cmeta or cmeta[ck] is None:
            continue
        c_val = cmeta[ck]
        if not isinstance(c_val, str):
            return False
        if not c_val.strip():
            continue
        if has_base_pin:
            if c_val != base_pin.get(pk):
                return False
        elif not diagnostic:
            return False

    same_manifest = bool(manifest_sha and cmeta.get("manifest_sha256") == manifest_sha)
    all_inline_pins_present = all(
        isinstance(cmeta.get(ck), str) and bool(cmeta.get(ck))
        for ck, _ in ORACLE_CACHE_REQUIRED_PIN_PAIRS
    )
    if same_manifest:
        return True
    if all_inline_pins_present:
        if diagnostic and not has_base_pin:
            return True
        if not has_base_pin:
            return False
        return all(
            bool(base_pin.get(pk)) and cmeta.get(ck) == base_pin.get(pk)
            for ck, pk in ORACLE_CACHE_REQUIRED_PIN_PAIRS
        ) and all(
            cmeta.get(ck) == base_pin.get(pk)
            for ck, pk in ORACLE_CACHE_OPTIONAL_PIN_PAIRS
        )
    if (
        reuse_dev_manifest is not None
        and manifest is not None
        and isinstance(reuse_dev_manifest, dict)
    ):
        rm_sha = canonical_manifest_sha256(reuse_dev_manifest)
        if (
            reuse_dev_manifest.get("manifest_sha256") == rm_sha
            and cmeta.get("manifest_sha256") == rm_sha
            and reuse_dev_manifest.get("stock_build_id") == base_bid
            and _arm_artifact_pins_equal(
                manifest,
                reuse_dev_manifest,
                (base_arm_id,),
                diagnostic=diagnostic,
            )
        ):
            rm_wls = (reuse_dev_manifest.get("cells") or {}).get(cell_name, {}).get(
                "workloads"
            ) or ()
            return any(
                isinstance(rw, dict)
                and str(rw.get("document_id") or "") == doc_id
                and rw.get("tokens_sha256") == tsha
                for rw in rm_wls
            )
    return False


def _baseline_oracle_cache_paths(
    cache_dir: Path,
    *,
    cell_name: str,
    kv_format: str,
    doc_id: str,
) -> tuple[Path, Path]:
    safe_cell = cell_name.replace(":", "_")
    safe_doc = re.sub(r"[^A-Za-z0-9_.-]+", "_", doc_id)
    base = cache_dir / f"{safe_cell}_{kv_format}_{safe_doc}"
    return base.with_suffix(".npy"), base.with_suffix(".meta.json")


def run_oracle_cell_live(
    *,
    cell_name: str,
    workloads: Sequence[dict[str, Any]],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    base_arm_id: str = "stock_resident_int8",
    cand_arm_id: str = "dcbox_b16_union_int8",
    manifest: dict[str, Any] | None = None,
    corpus_tokens_by_doc: dict[str, Sequence[int]] | None = None,
    positions_per_doc: int = ORACLE_DEFAULT_POSITIONS_PER_DOC,
    vocab_size: int = MUSE_VOCAB_SIZE,
    acceptance_by_doc: dict[str, tuple[float, float]] | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
    incremental_jsonl_path: Path | None = None,
    baseline_cache_dir: Path | None = None,
    reuse_dev_manifest: dict[str, Any] | None = None,
    existing_records_by_doc: dict[str, dict[str, Any]] | None = None,
    dual_ledger: DualHoldoutLedger | None = None,
    blocked_doc_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run stratified cold-spill prefill oracle scoring at monotonic `p_1 < ... < p_M` (`p_1 >= 8,192`) with per-position `history_stream` proof."""
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    base_arm = ARM_CONFIGS[base_arm_id]
    cand_arm = ARM_CONFIGS[cand_arm_id]
    base_binary = stock_binary if base_arm.is_stock else candidate_binary
    cand_binary = stock_binary if cand_arm.is_stock else candidate_binary
    manifest_sha = str((manifest or {}).get("manifest_sha256", ""))
    base_bid = (manifest or {}).get("stock_build_id")
    cand_bid = (manifest or {}).get("candidate_build_id")
    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError("verify_artifacts=True requires a manifest")
        verify_on_disk_artifacts(manifest, base_arm_id, base_binary, model_root)
        verify_on_disk_artifacts(manifest, cand_arm_id, cand_binary, model_root)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(workloads):
        doc_id = str(item["document_id"])
        pt = int(item["prompt_tokens"])
        ot = int(item["max_output_tokens"])
        if corpus_tokens_by_doc is not None and doc_id in corpus_tokens_by_doc:
            toks = list(corpus_tokens_by_doc[doc_id][:pt])
        elif "prompt_token_ids" in item:
            toks = [int(t) for t in item["prompt_token_ids"][:pt]]
        else:
            toks = synthetic_prompt_tokens(pt, int(item.get("seed", 20_000 + idx)))
        tsha = tokens_sha256(toks)

        if existing_records_by_doc and doc_id in existing_records_by_doc:
            prev = existing_records_by_doc[doc_id]
            if prev.get("tokens_sha256") == tsha and (
                cand_bid is None or prev.get("candidate_build_id_observed") == cand_bid
            ):
                records.append(prev)
                continue
        if blocked_doc_ids and doc_id in blocked_doc_ids:
            continue
        oracle_stage = f"{cell_name}:oracle"
        if not skip_process_preflight:
            _assert_no_conflicting_splash_processes({os.getpid()})
        if dual_ledger is not None:
            dual_ledger.append(
                {
                    "kind": "item_start",
                    "stage": oracle_stage,
                    "item_id": doc_id,
                    "attempt_idx": 0,
                    "ts_unix_s": time.time(),
                }
            )

        # Stratified monotonic cold-spill positions: p_1 >= 8,192 (above 4,096 + 2,048 chunk).
        if diagnostic and len(toks) <= COLD_SPILL_MIN_TOKEN_POS + 2:
            n_pos = max(2, min(positions_per_doc, max(2, len(toks) - 2)))
            lo_pos = max(2, len(toks) // 2)
            hi_pos = len(toks) - 1
        else:
            if len(toks) <= COLD_SPILL_MIN_TOKEN_POS + 1:
                raise ValueError(
                    f"cold-spill oracle document {doc_id!r} has {len(toks)} tokens <= {COLD_SPILL_MIN_TOKEN_POS + 1}"
                )
            n_pos = max(ORACLE_MIN_POSITIONS_PER_DOC, positions_per_doc)
            lo_pos = min(COLD_SPILL_FIRST_SCORED_POS, len(toks) - 1)
            if lo_pos <= COLD_SPILL_MIN_TOKEN_POS:
                lo_pos = COLD_SPILL_MIN_TOKEN_POS + 1
            hi_pos = len(toks) - 1
        if hi_pos <= lo_pos:
            positions = [lo_pos]
        else:
            positions = sorted(
                {
                    int(
                        round(
                            lo_pos + (hi_pos - lo_pos) * (k / float(max(1, n_pos - 1)))
                        )
                    )
                    for k in range(n_pos)
                }
            )
        next_tokens = [toks[p] for p in positions]

        # Check verified matched Stock Resident baseline oracle cache before launching Stock Resident.
        # Match strictly by cryptographic content identity plus full Stock Resident artifact pins.
        # Cross-manifest entries missing inline pins are treated as a cache miss unless
        # `reuse_dev_manifest` cryptographically binds that cache entry's manifest, build_id,
        # Stock Resident artifact pins, and document token hash.
        base_pin = ((manifest or {}).get("arm_artifacts") or {}).get(base_arm_id) or {}
        ref_mat: np.ndarray | None = None
        if baseline_cache_dir is not None:
            npy_p, meta_p = _baseline_oracle_cache_paths(
                baseline_cache_dir,
                cell_name=cell_name,
                kv_format=base_arm.kv_format,
                doc_id=doc_id,
            )
            if npy_p.is_file() and meta_p.is_file():
                try:
                    cmeta = load_strict_json(meta_p)
                    if _baseline_oracle_cache_metadata_matches(
                        cmeta,
                        manifest=manifest,
                        reuse_dev_manifest=reuse_dev_manifest,
                        base_arm_id=base_arm_id,
                        base_kv_format=base_arm.kv_format,
                        base_bid=base_bid,
                        cell_name=cell_name,
                        doc_id=doc_id,
                        tsha=tsha,
                        positions=positions,
                        vocab_size=vocab_size,
                        diagnostic=diagnostic,
                    ) and sha256_file(npy_p) == cmeta.get("logits_sha256"):
                        loaded_arr = np.load(npy_p)
                        if loaded_arr.shape == (len(positions), vocab_size):
                            ref_mat = loaded_arr
                except Exception:
                    ref_mat = None

        ref_rows: list[np.ndarray] = []
        cand_rows: list[np.ndarray] = []
        hs_pages_sum = 0
        hs_bytes_sum = 0
        spill_read_sum = 0
        spill_bytes_sum = 0
        spill_fail_sum = 0
        dense_pages_obs: int | None = None
        cand_bid_obs: str | None = None
        kv_fmt_obs: str = ""

        # Shared per-(cell, doc) salt across monotonic p_1 < p_2 < ... < p_M reuses spilled SSD
        # prefix while STILL asserting positive history_stream reads on EVERY scored position.
        doc_salt = f"oracle-{cell_name}-{doc_id}"
        passes: list[tuple[bool, ArmConfig, Path, str | None, list[np.ndarray]]] = []
        if ref_mat is None:
            passes.append((True, base_arm, base_binary, base_bid, ref_rows))
        passes.append((False, cand_arm, cand_binary, cand_bid, cand_rows))

        try:
            for is_base, arm, binary, exp_bid, dest in passes:
                scratch = create_owned_scratch_root()
                try:
                    cmd = build_native_command(
                        binary,
                        model_root,
                        arm.arm_id,
                        max_context=pt + ot,
                        max_cache_disk_bytes=(0 if is_base else 32 * (1 << 30)),
                    )
                    with NativeSession(
                        cmd,
                        owned_scratch_root=scratch,
                        runtime_factory=runtime_factory,
                        skip_process_preflight=skip_process_preflight,
                        expected_build_id=exp_bid,
                    ) as sess:
                        for pos in positions:
                            vec, delta = sess.score_full_vocab_position(
                                toks[:pos],
                                arm=arm,
                                vocab_size=vocab_size,
                                cache_salt=doc_salt,
                                require_spill_activity=(not is_base),
                                allow_short_diagnostic_prefix=diagnostic,
                            )
                            dest.append(vec)
                            if not is_base:
                                hs_pages_sum += int(delta["history_stream_pages_delta"])
                                hs_bytes_sum += int(delta["history_stream_bytes_delta"])
                                spill_read_sum += int(delta["read_delta"])
                                spill_bytes_sum += int(delta["read_bytes_delta"])
                                spill_fail_sum += int(delta["read_failures_delta"])
                                dense_pages_obs = delta["dense_pages_observed"]
                                cand_bid_obs = delta["build_id"]
                                kv_fmt_obs = str(delta["kv_format"] or "")
                finally:
                    safe_cleanup_owned_path(scratch, scratch)
        except BaseException as exc:
            if dual_ledger is not None:
                dual_ledger.append(
                    {
                        "kind": "item_failure",
                        "stage": oracle_stage,
                        "item_id": doc_id,
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
            raise

        if ref_mat is None:
            ref_mat = np.stack(ref_rows, axis=0)
            if baseline_cache_dir is not None:
                baseline_cache_dir.mkdir(parents=True, exist_ok=True)
                npy_p, meta_p = _baseline_oracle_cache_paths(
                    baseline_cache_dir,
                    cell_name=cell_name,
                    kv_format=base_arm.kv_format,
                    doc_id=doc_id,
                )
                tmp_npy = npy_p.with_name(f".{npy_p.name}.{os.getpid()}.tmp.npy")
                np.save(tmp_npy, ref_mat)
                os.replace(tmp_npy, npy_p)
                meta_payload: dict[str, Any] = {
                    "manifest_sha256": manifest_sha,
                    "stock_build_id": base_bid,
                    "kv_format": base_arm.kv_format,
                    "document_id": doc_id,
                    "tokens_sha256": tsha,
                    "positions": positions,
                    "vocab_size": vocab_size,
                    "logits_sha256": sha256_file(npy_p),
                }
                for ck, pk in (
                    *ORACLE_CACHE_REQUIRED_PIN_PAIRS,
                    *ORACLE_CACHE_OPTIONAL_PIN_PAIRS,
                ):
                    if base_pin.get(pk):
                        meta_payload[ck] = base_pin[pk]
                atomic_write_json(meta_p, meta_payload)

        comp = compare_document_logits(
            ref_mat,
            np.stack(cand_rows, axis=0),
            next_tokens,
            expected_vocab_size=vocab_size,
        )
        doc_rec: dict[str, Any] = {
            "document_id": doc_id,
            "tokens_sha256": tsha,
            "scored_positions": positions,
            "tokens": comp["tokens"],
            "vocab_size": comp["vocab_size"],
            "mean_kl": comp["mean_kl"],
            "doc_p99_kl": comp["doc_p99_kl"],
            "doc_p99_quantile_resolution": comp["doc_p99_quantile_resolution"],
            "mean_dnll": comp["mean_dnll"],
            "top1_agreement": comp["top1_agreement"],
            "history_stream_pages_delta": hs_pages_sum,
            "history_stream_bytes_delta": hs_bytes_sum,
            "spill_read_delta": spill_read_sum,
            "spill_read_bytes_delta": spill_bytes_sum,
            "spill_read_failures_delta": spill_fail_sum,
            "dense_pages_observed": dense_pages_obs,
            "candidate_build_id_observed": cand_bid_obs,
            "kv_format_observed": kv_fmt_obs,
        }
        if acceptance_by_doc is not None and doc_id in acceptance_by_doc:
            b_acc, c_acc = acceptance_by_doc[doc_id]
            doc_rec["base_acceptance_rate"] = b_acc
            doc_rec["cand_acceptance_rate"] = c_acc
        records.append(doc_rec)
        if incremental_jsonl_path is not None:
            append_fsync_jsonl(incremental_jsonl_path, doc_rec)
        if dual_ledger is not None:
            dual_ledger.append(
                {
                    "kind": "item_done",
                    "stage": oracle_stage,
                    "item_id": doc_id,
                    "attempt_idx": 0,
                    "receipt_sha256": canonical_receipt_sha256(doc_rec),
                    "ts_unix_s": time.time(),
                }
            )
    return records


def run_concurrent_4x256k_live(
    *,
    binary: Path,
    model_root: Path,
    arm_id: str,
    prompt_vectors: Sequence[Sequence[int]],
    max_output_tokens: int = CAPACITY_4X256K_OUTPUT_TOKENS,
    manifest: dict[str, Any] | None = None,
    expected_build_id: str | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    poll_interval_s: float = 0.25,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
) -> dict[str, Any]:
    """Execute 4 concurrent 256K lanes and sample `/status` & `EnvMonitor` strictly over `[overlap_start_ts, overlap_end_ts]`."""
    if len(prompt_vectors) < CAPACITY_4X256K_LANES:
        raise ValueError("4x256k requires 4 prompt token vectors")
    if not diagnostic:
        if max_output_tokens != CAPACITY_4X256K_OUTPUT_TOKENS:
            raise ValueError(
                f"confirmatory 4x256k requires max_output_tokens={CAPACITY_4X256K_OUTPUT_TOKENS}, got {max_output_tokens}"
            )
        for lane_i, pv in enumerate(prompt_vectors[:CAPACITY_4X256K_LANES]):
            if not (
                CAPACITY_4X256K_MIN_PROMPT_TOKENS
                <= len(pv)
                <= CAPACITY_4X256K_MAX_PROMPT_TOKENS
            ):
                raise ValueError(
                    f"confirmatory 4x256k lane {lane_i} prompt_tokens={len(pv)} outside "
                    f"[{CAPACITY_4X256K_MIN_PROMPT_TOKENS}, {CAPACITY_4X256K_MAX_PROMPT_TOKENS}]"
                )
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError("verify_artifacts=True requires a manifest")
        verify_on_disk_artifacts(manifest, arm_id, binary, model_root)

    arm = ARM_CONFIGS[arm_id]
    scratch = create_owned_scratch_root()
    try:
        cmd = build_native_command(
            binary,
            model_root,
            arm_id,
            max_context=CAPACITY_4X256K_TOTAL_TOKENS,
            max_concurrent_requests=CAPACITY_4X256K_LANES,
        )
        timed_env_samples: list[tuple[float, EnvironmentSample]] = []
        samples_lock = threading.Lock()
        overlap_cond = threading.Condition()
        overlap_state: dict[str, Any] = {
            "started_emit": 0,
            "finished": 0,
            "snapshot": None,
            "finished_at_sample": None,
            "overlap_start_ts": None,
            "overlap_end_ts": None,
            "done_all": False,
        }

        with NativeSession(
            cmd,
            owned_scratch_root=scratch,
            runtime_factory=runtime_factory,
            skip_process_preflight=skip_process_preflight,
            expected_build_id=expected_build_id,
        ) as session:
            eff_probe = (
                probe_env
                if probe_env is not None
                else (
                    lambda: probe_macos_environment(
                        own_pids_provider=session.own_pids,
                        status_provider=lambda: session.status(
                            timeout_s=DEFAULT_PROBE_TIMEOUT_S, fail_unanswered=False
                        ),
                    )
                )
            )

            def _record_sample() -> None:
                s = eff_probe()
                ts = time.monotonic()
                with samples_lock:
                    timed_env_samples.append((ts, s))

            _record_sample()

            def _on_lane_first_emit() -> None:
                with overlap_cond:
                    overlap_state["started_emit"] += 1
                    if (
                        overlap_state["started_emit"] == CAPACITY_4X256K_LANES
                        and overlap_state["finished"] == 0
                        and overlap_state["overlap_start_ts"] is None
                    ):
                        overlap_state["overlap_start_ts"] = time.monotonic()
                    overlap_cond.notify_all()

            def _on_lane_done() -> None:
                with overlap_cond:
                    if (
                        overlap_state["finished"] == 0
                        and overlap_state["overlap_start_ts"] is not None
                        and overlap_state["overlap_end_ts"] is None
                    ):
                        overlap_state["overlap_end_ts"] = time.monotonic()
                    overlap_state["finished"] += 1
                    overlap_cond.notify_all()

            def _overlap_sampler() -> None:
                with overlap_cond:
                    while (
                        overlap_state["started_emit"] < CAPACITY_4X256K_LANES
                        and not overlap_state["done_all"]
                    ):
                        overlap_cond.wait(timeout=0.02)
                    fin_before = overlap_state["finished"]
                if not overlap_state["done_all"] and fin_before == 0:
                    _record_sample()
                    snap = session.status(timeout_s=10.0, fail_unanswered=False)
                    with overlap_cond:
                        fin_after = overlap_state["finished"]
                        overlap_state["snapshot"] = snap
                        overlap_state["finished_at_sample"] = fin_after
                    _record_sample()
                    while True:
                        with overlap_cond:
                            if (
                                overlap_state["finished"] > 0
                                or overlap_state["done_all"]
                            ):
                                break
                            overlap_cond.wait(timeout=max(0.02, poll_interval_s))
                            if (
                                overlap_state["finished"] > 0
                                or overlap_state["done_all"]
                            ):
                                break
                        _record_sample()

            sampler_thread = threading.Thread(target=_overlap_sampler, daemon=True)
            sampler_thread.start()
            try:
                with ThreadPoolExecutor(max_workers=CAPACITY_4X256K_LANES) as pool:
                    futs = [
                        pool.submit(
                            session.run_generation,
                            prompt_vectors[i],
                            max_output_tokens,
                            arm=arm,
                            cache_salt=f"cap4x256k-lane{i}",
                            expected_build_id=expected_build_id,
                            require_spill_activity=(arm.kind == "dcbox"),
                            on_first_emit=_on_lane_first_emit,
                            on_done=_on_lane_done,
                        )
                        for i in range(CAPACITY_4X256K_LANES)
                    ]
                    samples = [f.result() for f in futs]
            finally:
                with overlap_cond:
                    if (
                        overlap_state["overlap_start_ts"] is not None
                        and overlap_state["overlap_end_ts"] is None
                    ):
                        overlap_state["overlap_end_ts"] = time.monotonic()
                    overlap_state["done_all"] = True
                    overlap_cond.notify_all()
                sampler_thread.join(timeout=5.0)

            _record_sample()
            with samples_lock:
                all_timed = list(timed_env_samples)
            ov_start = overlap_state["overlap_start_ts"]
            ov_end = overlap_state["overlap_end_ts"]
            if ov_start is not None and ov_end is not None:
                pre_samples = [s for ts, s in all_timed if ts < ov_start]
                in_ov_samples = [s for ts, s in all_timed if ov_start <= ts <= ov_end]
                if len(in_ov_samples) >= MIN_ENV_DECODE_SAMPLES:
                    ordered = (pre_samples[:1] if pre_samples else []) + in_ov_samples
                    dec_idx = 1 if pre_samples else 0
                else:
                    ordered = [s for _, s in all_timed]
                    dec_idx = 1 if len(ordered) > 1 else 0
            else:
                in_ov_samples = []
                ordered = [s for _, s in all_timed]
                dec_idx = 1 if len(ordered) > 1 else 0

            in_overlap_snap = overlap_state["snapshot"]
            post_status = session.status(timeout_s=10.0, fail_unanswered=False)
            env_window = summarize_environment_window(
                ordered,
                decode_start_index=dec_idx,
                require_decode_samples=True,
                min_raw_samples=MIN_ENV_RAW_SAMPLES,
                min_decode_samples=MIN_ENV_DECODE_SAMPLES,
            )
            kv_source = (
                in_overlap_snap if isinstance(in_overlap_snap, dict) else post_status
            )
            kv_info = extract_physical_global_kv_bytes(kv_source, arm=arm)
            return {
                "arm_id": arm_id,
                "runs": [dataclasses.asdict(s) for s in samples],
                "in_overlap_status_snapshot": in_overlap_snap,
                "in_overlap_finished_lanes": overlap_state["finished_at_sample"],
                "overlap_start_ts": ov_start,
                "overlap_end_ts": ov_end,
                "overlap_env_samples_count": len(in_ov_samples),
                "candidate_status_snapshot": post_status,
                "candidate_global_kv_bytes": kv_info["total_global_kv_bytes"],
                "environment_window": env_window,
            }
    finally:
        safe_cleanup_owned_path(scratch, scratch)


def run_capacity_1m_live(
    *,
    binary: Path,
    model_root: Path,
    arm_id: str,
    prompt_tokens: Sequence[int],
    max_output_tokens: int = 2_048,
    manifest: dict[str, Any] | None = None,
    expected_build_id: str | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
) -> dict[str, Any]:
    """Execute 1M-context capacity run with environment window and real Status.cpp snapshot."""
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError("verify_artifacts=True requires a manifest")
        verify_on_disk_artifacts(manifest, arm_id, binary, model_root)
    arm = ARM_CONFIGS[arm_id]
    scratch = create_owned_scratch_root()
    try:
        cmd = build_native_command(
            binary,
            model_root,
            arm_id,
            max_context=len(prompt_tokens) + max_output_tokens,
            max_concurrent_requests=1,
        )
        env_samples: list[EnvironmentSample] = []
        with NativeSession(
            cmd,
            owned_scratch_root=scratch,
            runtime_factory=runtime_factory,
            skip_process_preflight=skip_process_preflight,
            expected_build_id=expected_build_id,
        ) as sess:
            eff_probe = (
                probe_env
                if probe_env is not None
                else (
                    lambda: probe_macos_environment(
                        own_pids_provider=sess.own_pids,
                        status_provider=lambda: sess.status(
                            timeout_s=DEFAULT_PROBE_TIMEOUT_S, fail_unanswered=False
                        ),
                    )
                )
            )
            env_samples.append(eff_probe())
            sample = sess.run_generation(
                prompt_tokens,
                max_output_tokens,
                arm=arm,
                cache_salt="cap1m-single",
                expected_build_id=expected_build_id,
                require_spill_activity=(arm.kind == "dcbox"),
            )
            env_samples.append(eff_probe())
            env_samples.append(eff_probe())
            status_snap = sess.status(timeout_s=10.0, fail_unanswered=False)
            env_window = summarize_environment_window(
                env_samples,
                decode_start_index=1,
                require_decode_samples=True,
                min_raw_samples=MIN_ENV_RAW_SAMPLES,
                min_decode_samples=MIN_ENV_DECODE_SAMPLES,
            )
            return {
                "arm_id": arm_id,
                "runs": [dataclasses.asdict(sample)],
                "candidate_status_snapshot": status_snap,
                "environment_window": env_window,
            }
    finally:
        safe_cleanup_owned_path(scratch, scratch)


def run_saturation_cell_live(
    *,
    arm_id: str,
    binary: Path,
    model_root: Path,
    context_id: str = "128k",
    contexts: Sequence[str] | None = None,
    seed: int = 20260420,
    manifest: dict[str, Any] | None = None,
    expected_build_id: str | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    haystack_text: str | None = None,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
    max_items: int | None = None,
    n_cold_values: Sequence[int] = SATURATION_N_COLD,
    n_hot_values: Sequence[int] = SATURATION_N_HOT,
    n_dense_values: Sequence[int] = SATURATION_N_DENSE,
    vocab_size: int = MUSE_VOCAB_SIZE,
    incremental_jsonl_path: Path | None = None,
    existing_records_by_case: dict[str, dict[str, Any]] | None = None,
    dual_ledger: DualHoldoutLedger | None = None,
    blocked_case_ids: set[str] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
) -> list[dict[str, Any]]:
    """Run live distributed-fact saturation across one or more contexts with verified cold/dense/hot placement."""
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError("verify_artifacts=True requires a manifest")
        verify_on_disk_artifacts(manifest, arm_id, binary, model_root)

    arm = ARM_CONFIGS[arm_id]
    tok = (
        tokenizer
        if tokenizer is not None
        else AssemblyTextTokenizer(
            model_root,
            vocab_size=vocab_size,
            allow_synthetic_tokenizer=allow_synthetic_tokenizer,
        )
    )
    resolved_ctxs = tuple(contexts) if contexts is not None else (context_id,)
    plan = build_multi_context_saturation_plan(
        contexts=resolved_ctxs,
        seed=seed,
        n_cold_values=n_cold_values,
        n_hot_values=n_hot_values,
        n_dense_values=n_dense_values,
    )
    if max_items is not None:
        plan = plan[:max_items]

    short_diag = bool(
        diagnostic and max((int(x["n_facts"]) for x in plan), default=0) <= 16
    )

    def _item_max_ctx(it: dict[str, Any]) -> int:
        return saturation_case_max_context(
            str(it["context_id"]),
            int(it["n_facts"]),
            diagnostic=diagnostic,
            short_diagnostic=short_diag,
        )

    records: list[dict[str, Any]] = []
    pending_plan: list[dict[str, Any]] = []
    for item in plan:
        cid = str(item["case_id"])
        if existing_records_by_case and cid in existing_records_by_case:
            records.append(existing_records_by_case[cid])
        elif blocked_case_ids and cid in blocked_case_ids:
            continue
        else:
            pending_plan.append(item)
    if not pending_plan:
        return records

    # Group pending cases by effective K_far so fixed-K_far arms share one persistent session
    # while context-scaled K_far arms launch each K_far tier with its exact CLI flag.
    session_groups: list[tuple[int | None, list[dict[str, Any]]]] = []
    group_index_by_kfar: dict[int | None, int] = {}
    for item in pending_plan:
        eff_kfar = saturation_case_effective_far_boxes(
            arm,
            context_id=str(item["context_id"]),
            n_facts=int(item["n_facts"]),
            diagnostic=diagnostic,
            short_diagnostic=short_diag,
        )
        if eff_kfar not in group_index_by_kfar:
            group_index_by_kfar[eff_kfar] = len(session_groups)
            session_groups.append((eff_kfar, []))
        session_groups[group_index_by_kfar[eff_kfar]][1].append(item)

    for _group_kfar, group_items in session_groups:
        group_max_ctx = max((_item_max_ctx(it) for it in group_items), default=512)
        if not skip_process_preflight:
            _assert_no_conflicting_splash_processes({os.getpid()})

        scratch = create_owned_scratch_root()
        prestarted_case_id: str | None = None
        try:
            cmd = build_native_command(
                binary,
                model_root,
                arm_id,
                max_context=group_max_ctx,
                max_cache_disk_bytes=(0 if arm.is_stock else 32 * (1 << 30)),
            )
            if dual_ledger is not None and group_items:
                prestarted_case_id = str(group_items[0]["case_id"])
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": "saturation",
                        "item_id": prestarted_case_id,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
            try:
                sess_cm = NativeSession(
                    cmd,
                    owned_scratch_root=scratch,
                    runtime_factory=runtime_factory,
                    skip_process_preflight=skip_process_preflight,
                    expected_build_id=expected_build_id,
                )
                sess = sess_cm.__enter__()
            except BaseException as exc:
                if dual_ledger is not None and prestarted_case_id is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_failure",
                            "stage": "saturation",
                            "item_id": prestarted_case_id,
                            "attempt_idx": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ts_unix_s": time.time(),
                        }
                    )
                raise
            try:
                eff_probe: Callable[[], EnvironmentSample] = (
                    probe_env
                    if probe_env is not None
                    else (
                        lambda: default_macos_env_probe(
                            own_pids_provider=sess.own_pids,
                            status_provider=lambda: sess.status(
                                timeout_s=DEFAULT_PROBE_TIMEOUT_S, fail_unanswered=False
                            ),
                        )
                    )
                )
                for item in group_items:
                    item_ctx = str(item["context_id"])
                    n_facts = int(item["n_facts"])
                    out_len = saturation_output_budget(n_facts, diagnostic=diagnostic)
                    base_pt = CONTEXT_BUDGETS[item_ctx][0]
                    prompt_cap = (
                        min(base_pt, 512)
                        if diagnostic and n_facts <= 16
                        else min(base_pt, MAX_LOGICAL_TOKENS - out_len)
                    )
                    target_pt = min(prompt_cap, MAX_LOGICAL_TOKENS - out_len)
                    prompt_toks, expected_map, placement_meta = (
                        build_saturation_prompt_tokens(
                            item,
                            tokenizer=tok,
                            target_prompt_tokens=target_pt,
                            haystack_text=haystack_text,
                            diagnostic=diagnostic,
                        )
                    )
                    case_id = str(item["case_id"])
                    control_kind = str(item["control_kind"])
                    if dual_ledger is not None and case_id != prestarted_case_id:
                        dual_ledger.append(
                            {
                                "kind": "item_start",
                                "stage": "saturation",
                                "item_id": case_id,
                                "attempt_idx": 0,
                                "ts_unix_s": time.time(),
                            }
                        )
                    env_samples_sat: list[EnvironmentSample] = []
                    sat_env_stop = threading.Event()

                    def _poll_sat_env() -> None:
                        while not sat_env_stop.wait(0.25):
                            try:
                                env_samples_sat.append(eff_probe())
                            except Exception as perr:
                                env_samples_sat.append(
                                    EnvironmentSample(
                                        thermal_ok=False,
                                        thermal_reason="probe_error",
                                        foreign_cpu_percent=None,
                                        cpu_ok=False,
                                        probe_error=f"env probe exception: {perr}",
                                    )
                                )

                    try:
                        env_samples_sat.append(eff_probe())
                    except Exception as perr:
                        env_samples_sat.append(
                            EnvironmentSample(
                                thermal_ok=False,
                                thermal_reason="probe_error",
                                foreign_cpu_percent=None,
                                cpu_ok=False,
                                probe_error=f"env probe exception: {perr}",
                            )
                        )
                    poller_sat = threading.Thread(target=_poll_sat_env, daemon=True)
                    poller_sat.start()
                    is_no_context = control_kind in SATURATION_SHORT_NO_SPILL_CONTROLS
                    is_cold_sat = (
                        not is_no_context
                        and control_kind not in SATURATION_NO_COLD_READ_CONTROLS
                    )
                    try:
                        sample = sess.run_generation(
                            prompt_toks,
                            out_len,
                            arm=arm,
                            cache_salt=f"sat-{arm_id}-{case_id}",
                            expected_build_id=expected_build_id,
                            require_spill_activity=(
                                arm.kind == "dcbox" and not is_no_context
                            ),
                            require_block_cache_reads=(
                                arm.kind == "dcbox" and is_cold_sat
                            ),
                            allow_block_cache_hits=(
                                arm.kind == "dcbox" and is_cold_sat
                            ),
                            ignore_eos=False,
                        )
                    except BaseException as exc:
                        sat_env_stop.set()
                        poller_sat.join(timeout=2.0)
                        if dual_ledger is not None:
                            dual_ledger.append(
                                {
                                    "kind": "item_failure",
                                    "stage": "saturation",
                                    "item_id": case_id,
                                    "attempt_idx": 0,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "ts_unix_s": time.time(),
                                }
                            )
                        raise
                    sat_env_stop.set()
                    poller_sat.join(timeout=2.0)
                    try:
                        env_samples_sat.append(eff_probe())
                    except Exception as perr:
                        env_samples_sat.append(
                            EnvironmentSample(
                                thermal_ok=False,
                                thermal_reason="probe_error",
                                foreign_cpu_percent=None,
                                cpu_ok=False,
                                probe_error=f"env probe exception: {perr}",
                            )
                        )

                    env_summary_sat: dict[str, Any] | None = None
                    sat_quiet: bool | None = None
                    sat_thermal_ok: bool | None = None
                    if env_samples_sat:
                        env_summary_sat = summarize_environment_window(
                            env_samples_sat,
                            require_decode_samples=False,
                            min_raw_samples=1,
                            min_decode_samples=0,
                        )
                        if (
                            int(env_summary_sat.get("sample_count", 0)) >= 1
                            and int(env_summary_sat.get("probe_error_count", 0)) == 0
                        ):
                            sat_quiet = bool(env_summary_sat.get("quiet", False))
                            sat_thermal_ok = bool(
                                env_summary_sat.get("thermal_ok", False)
                            )
                    fk_sat = sample.failure_kind or (
                        None if sample.ok else "generation_failed"
                    )
                    sat_infra_fault = (
                        fk_sat
                        if (
                            fk_sat is not None
                            and _classify_sample_infra_fault(fk_sat) is not None
                        )
                        else (
                            f"engine_restarted:restarts_delta={sample.restarts_delta}"
                            if sample.restarts_delta > 0
                            else None
                        )
                    )
                    spill_meta = {
                        "spill_hits_delta": int(sample.spill_hits_delta),
                        "spill_read_delta": int(sample.spill_read_delta),
                        "spill_read_bytes_delta": int(sample.spill_read_bytes_delta),
                        "spilled_pages": int(sample.spilled_pages),
                        "index_pages": int(sample.index_pages),
                        "dcbox_far_boxes_observed": sample.dcbox_far_boxes_observed,
                        "runtime_build_id_observed": sample.runtime_build_id_observed,
                    }
                    if not sample.ok:
                        rec = {
                            "case_id": case_id,
                            "context_id": item_ctx,
                            "control_kind": control_kind,
                            "placement": item["placement"],
                            "n_facts": n_facts,
                            "tp": 0,
                            "fp": 0,
                            "fn": n_facts,
                            "ok": False,
                            "failure_kind": fk_sat or "generation_failed",
                            "restarts_delta": int(sample.restarts_delta),
                            "quiet": sat_quiet,
                            "thermal_ok": sat_thermal_ok,
                            "env_summary": env_summary_sat,
                            "infra_fault": sat_infra_fault,
                            "prompt_tokens_actual": len(prompt_toks),
                            "max_output_tokens": out_len,
                            "actual_fact_offsets": placement_meta[
                                "actual_fact_offsets"
                            ],
                            "distinct_pages": placement_meta["distinct_pages"],
                            "actual_span_tokens": placement_meta["actual_span_tokens"],
                            **spill_meta,
                        }
                        records.append(rec)
                        if incremental_jsonl_path is not None:
                            append_fsync_jsonl(incremental_jsonl_path, rec)
                        if dual_ledger is not None:
                            dual_ledger.append(
                                {
                                    "kind": "item_failure",
                                    "stage": "saturation",
                                    "item_id": case_id,
                                    "attempt_idx": 0,
                                    "error": str(rec["failure_kind"]),
                                    "ts_unix_s": time.time(),
                                }
                            )
                        continue

                    emitted_text = tok.decode(sample.output_tokens)
                    emitted_map = parse_emitted_fact_nonces(emitted_text)
                    tp = sum(
                        1
                        for k, expected_nonce in expected_map.items()
                        if emitted_map.get(k) == expected_nonce
                    )
                    fn = len(expected_map) - tp
                    fp = sum(
                        1
                        for k, got_nonce in emitted_map.items()
                        if expected_map.get(k) != got_nonce
                    )
                    rec = {
                        "case_id": case_id,
                        "context_id": item_ctx,
                        "control_kind": control_kind,
                        "placement": item["placement"],
                        "n_facts": n_facts,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "ok": True,
                        "restarts_delta": int(sample.restarts_delta),
                        "quiet": sat_quiet,
                        "thermal_ok": sat_thermal_ok,
                        "env_summary": env_summary_sat,
                        "infra_fault": sat_infra_fault,
                        "prompt_tokens_actual": len(prompt_toks),
                        "max_output_tokens": out_len,
                        "actual_fact_offsets": placement_meta["actual_fact_offsets"],
                        "distinct_pages": placement_meta["distinct_pages"],
                        "actual_span_tokens": placement_meta["actual_span_tokens"],
                        **spill_meta,
                    }
                    records.append(rec)
                    if incremental_jsonl_path is not None:
                        append_fsync_jsonl(incremental_jsonl_path, rec)
                    if dual_ledger is not None:
                        dual_ledger.append(
                            {
                                "kind": "item_done",
                                "stage": "saturation",
                                "item_id": case_id,
                                "attempt_idx": 0,
                                "receipt_sha256": canonical_receipt_sha256(rec),
                                "ts_unix_s": time.time(),
                            }
                        )
            finally:
                sess_cm.__exit__(None, None, None)
        finally:
            safe_cleanup_owned_path(scratch, scratch)
    return records


def run_needle_cell_live(
    *,
    cell_name: str,
    context_id: str,
    seed: int,
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    base_arm_id: str,
    cand_arm_id: str,
    manifest: dict[str, Any] | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    n_docs: int = NEEDLE_DOCS_PER_CELL,
    queries_per_doc: int = NEEDLE_QUERIES_PER_DOC,
    vocab_size: int = MUSE_VOCAB_SIZE,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
    incremental_jsonl_path: Path | None = None,
    baseline_cache_path: Path | None = None,
    existing_docs_by_id: dict[str, dict[str, Any]] | None = None,
    dual_ledger: DualHoldoutLedger | None = None,
    blocked_doc_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run live multi-needle retrieval strictly sequentially (one `NativeSession` at a time)."""
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    base_arm = ARM_CONFIGS[base_arm_id]
    cand_arm = ARM_CONFIGS[cand_arm_id]
    manifest_sha = str((manifest or {}).get("manifest_sha256", ""))
    base_bid = (manifest or {}).get("stock_build_id")
    cand_bid = (manifest or {}).get("candidate_build_id")
    if verify_artifacts:
        if manifest is None:
            raise ArtifactVerificationError("verify_artifacts=True requires a manifest")
        verify_on_disk_artifacts(manifest, base_arm_id, stock_binary, model_root)
        verify_on_disk_artifacts(manifest, cand_arm_id, candidate_binary, model_root)

    tok = (
        tokenizer
        if tokenizer is not None
        else AssemblyTextTokenizer(
            model_root,
            vocab_size=vocab_size,
            allow_synthetic_tokenizer=allow_synthetic_tokenizer,
        )
    )
    plan = build_multi_needle_plan(
        context_id=context_id,
        seed=seed,
        n_docs=n_docs,
        queries_per_doc=queries_per_doc,
    )
    target_pt = 256 if diagnostic else CONTEXT_BUDGETS[context_id][0]
    out_len = 64

    prepared: list[dict[str, Any]] = []
    for doc_idx, doc_spec in enumerate(plan):
        doc_id = str(doc_spec["document_id"])
        q_specs = list(doc_spec["queries"])
        sat_like_item = {
            "control_kind": "cold_saturation",
            "placement": "dispersed",
            "facts": [
                {
                    "fact_id": q["query_id"],
                    "nonce": str(q["expected_value"]).removeprefix("VAL-"),
                    "offset": int(q["insert_token_offset"]),
                }
                for q in q_specs
            ],
        }
        prompt_toks, expected_map, _ = build_saturation_prompt_tokens(
            sat_like_item,
            tokenizer=tok,
            target_prompt_tokens=target_pt,
            haystack_text=f"Document {doc_idx} archive record {cell_name}. ",
            diagnostic=diagnostic,
        )
        prepared.append(
            {
                "doc_id": doc_id,
                "q_specs": q_specs,
                "prompt_toks": prompt_toks,
                "expected_map": expected_map,
                "prompt_sha256": tokens_sha256(prompt_toks),
            }
        )

    pending_docs = [
        p
        for p in prepared
        if not (existing_docs_by_id and p["doc_id"] in existing_docs_by_id)
        and not (blocked_doc_ids and p["doc_id"] in blocked_doc_ids)
    ]
    if not pending_docs:
        return [
            existing_docs_by_id[p["doc_id"]]
            for p in prepared
            if existing_docs_by_id and p["doc_id"] in existing_docs_by_id
        ]

    # Step 1 (Baseline ONLY): reload verified baseline cache or run one isolated baseline NativeSession.
    base_by_doc: dict[str, dict[str, Any]] = {}
    if baseline_cache_path is not None and baseline_cache_path.is_file():
        try:
            cached = load_strict_json(baseline_cache_path)
            if (
                cached.get("manifest_sha256") == manifest_sha
                and cached.get("base_build_id") == base_bid
                and cached.get("kv_format") == base_arm.kv_format
                and cached.get("cell_name") == cell_name
                and isinstance(cached.get("docs"), dict)
            ):
                base_by_doc = dict(cached["docs"])
        except Exception:
            base_by_doc = {}

    needle_stage = f"{cell_name}:needle"
    started_needle_docs: set[str] = set()
    need_base = [
        p
        for p in pending_docs
        if p["doc_id"] not in base_by_doc
        or base_by_doc[p["doc_id"]].get("prompt_sha256") != p["prompt_sha256"]
    ]
    if need_base:
        if not skip_process_preflight:
            _assert_no_conflicting_splash_processes({os.getpid()})
        scratch_b = create_owned_scratch_root()
        prestarted_nb: str | None = None
        try:
            cmd_b = build_native_command(
                stock_binary,
                model_root,
                base_arm_id,
                max_context=target_pt + out_len,
                max_cache_disk_bytes=0,
            )
            if dual_ledger is not None and need_base:
                prestarted_nb = str(need_base[0]["doc_id"])
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": needle_stage,
                        "item_id": prestarted_nb,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
                started_needle_docs.add(prestarted_nb)
            try:
                sess_b_cm = NativeSession(
                    cmd_b,
                    owned_scratch_root=scratch_b,
                    runtime_factory=runtime_factory,
                    skip_process_preflight=skip_process_preflight,
                    expected_build_id=base_bid,
                )
                sess_b = sess_b_cm.__enter__()
            except BaseException as exc:
                if dual_ledger is not None and prestarted_nb is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_failure",
                            "stage": needle_stage,
                            "item_id": prestarted_nb,
                            "attempt_idx": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ts_unix_s": time.time(),
                        }
                    )
                raise
            try:
                for p in need_base:
                    doc_id = p["doc_id"]
                    if dual_ledger is not None and doc_id not in started_needle_docs:
                        dual_ledger.append(
                            {
                                "kind": "item_start",
                                "stage": needle_stage,
                                "item_id": doc_id,
                                "attempt_idx": 0,
                                "ts_unix_s": time.time(),
                            }
                        )
                        started_needle_docs.add(doc_id)
                    q_base: list[dict[str, Any]] = []
                    base_all_ok = True
                    base_bid_obs: str | None = None
                    base_fmt_obs: str = ""
                    try:
                        for q_i, q in enumerate(p["q_specs"]):
                            key = f"FACT_{q_i:04d}"
                            ans = p["expected_map"][key]
                            sb = sess_b.run_generation(
                                p["prompt_toks"],
                                out_len,
                                arm=base_arm,
                                cache_salt=f"needle-b-{cell_name}-{doc_id}-{q_i}",
                                expected_build_id=base_bid,
                                require_spill_activity=False,
                                ignore_eos=False,
                            )
                            if not sb.ok:
                                base_all_ok = False
                            if sb.runtime_build_id_observed:
                                base_bid_obs = sb.runtime_build_id_observed
                            if sb.kv_format_observed:
                                base_fmt_obs = sb.kv_format_observed
                            b_found = parse_emitted_fact_nonces(
                                tok.decode(sb.output_tokens)
                            )
                            q_base.append(
                                {
                                    "query_id": q["query_id"],
                                    "base_correct": bool(
                                        sb.ok and b_found.get(key) == ans
                                    ),
                                    "base_engine_succeeded": bool(sb.ok),
                                }
                            )
                    except BaseException as exc:
                        if dual_ledger is not None:
                            dual_ledger.append(
                                {
                                    "kind": "item_failure",
                                    "stage": needle_stage,
                                    "item_id": doc_id,
                                    "attempt_idx": 0,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "ts_unix_s": time.time(),
                                }
                            )
                        raise
                    base_by_doc[doc_id] = {
                        "prompt_sha256": p["prompt_sha256"],
                        "base_engine_succeeded": base_all_ok,
                        "base_build_id_observed": base_bid_obs or base_bid,
                        "kv_format_observed": base_fmt_obs or base_arm.kv_format,
                        "queries": q_base,
                    }
            finally:
                sess_b_cm.__exit__(None, None, None)
        finally:
            safe_cleanup_owned_path(scratch_b, scratch_b)
        if baseline_cache_path is not None:
            atomic_write_json(
                baseline_cache_path,
                {
                    "manifest_sha256": manifest_sha,
                    "base_build_id": base_bid,
                    "kv_format": base_arm.kv_format,
                    "cell_name": cell_name,
                    "docs": base_by_doc,
                },
            )

    # Step 2 (Candidate ONLY): baseline NativeSession is 100% exited & reaped before candidate starts.
    cand_results_by_doc: dict[str, dict[str, Any]] = (
        dict(existing_docs_by_id) if existing_docs_by_id else {}
    )
    if not skip_process_preflight:
        _assert_no_conflicting_splash_processes({os.getpid()})
    scratch_c = create_owned_scratch_root()
    prestarted_nc: str | None = None
    try:
        cmd_c = build_native_command(
            candidate_binary,
            model_root,
            cand_arm_id,
            max_context=target_pt + out_len,
        )
        if dual_ledger is not None and pending_docs:
            first_nc = str(pending_docs[0]["doc_id"])
            if first_nc not in started_needle_docs:
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": needle_stage,
                        "item_id": first_nc,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
                started_needle_docs.add(first_nc)
            prestarted_nc = first_nc
        try:
            sess_c_cm = NativeSession(
                cmd_c,
                owned_scratch_root=scratch_c,
                runtime_factory=runtime_factory,
                skip_process_preflight=skip_process_preflight,
                expected_build_id=cand_bid,
            )
            sess_c = sess_c_cm.__enter__()
        except BaseException as exc:
            if dual_ledger is not None and prestarted_nc is not None:
                dual_ledger.append(
                    {
                        "kind": "item_failure",
                        "stage": needle_stage,
                        "item_id": prestarted_nc,
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
            raise
        try:
            for p in pending_docs:
                doc_id = p["doc_id"]
                if dual_ledger is not None and doc_id not in started_needle_docs:
                    dual_ledger.append(
                        {
                            "kind": "item_start",
                            "stage": needle_stage,
                            "item_id": doc_id,
                            "attempt_idx": 0,
                            "ts_unix_s": time.time(),
                        }
                    )
                b_doc = base_by_doc[doc_id]
                b_q_list = b_doc["queries"]
                q_out: list[dict[str, Any]] = []
                cand_all_ok = True
                cand_bid_obs: str | None = None
                cand_fmt_obs: str = ""
                try:
                    for q_i, q in enumerate(p["q_specs"]):
                        key = f"FACT_{q_i:04d}"
                        ans = p["expected_map"][key]
                        sc = sess_c.run_generation(
                            p["prompt_toks"],
                            out_len,
                            arm=cand_arm,
                            cache_salt=f"needle-c-{cell_name}-{doc_id}-{q_i}",
                            expected_build_id=cand_bid,
                            require_spill_activity=True,
                            ignore_eos=False,
                        )
                        if not sc.ok:
                            cand_all_ok = False
                        if sc.runtime_build_id_observed:
                            cand_bid_obs = sc.runtime_build_id_observed
                        if sc.kv_format_observed:
                            cand_fmt_obs = sc.kv_format_observed
                        c_found = parse_emitted_fact_nonces(
                            tok.decode(sc.output_tokens)
                        )
                        bq = b_q_list[q_i]
                        q_out.append(
                            {
                                "query_id": q["query_id"],
                                "base_correct": bool(bq["base_correct"]),
                                "cand_correct": bool(sc.ok and c_found.get(key) == ans),
                                "base_engine_succeeded": bool(
                                    bq["base_engine_succeeded"]
                                ),
                                "cand_engine_succeeded": bool(sc.ok),
                            }
                        )
                except BaseException as exc:
                    if dual_ledger is not None:
                        dual_ledger.append(
                            {
                                "kind": "item_failure",
                                "stage": needle_stage,
                                "item_id": doc_id,
                                "attempt_idx": 0,
                                "error": f"{type(exc).__name__}: {exc}",
                                "ts_unix_s": time.time(),
                            }
                        )
                    raise
                rec = {
                    "document_id": doc_id,
                    "prompt_sha256": p["prompt_sha256"],
                    "manifest_sha256": manifest_sha,
                    "arm_id": cand_arm_id,
                    "cand_build_id": cand_bid_obs or cand_bid,
                    "base_build_id": b_doc.get("base_build_id_observed") or base_bid,
                    "kv_format": cand_fmt_obs or cand_arm.kv_format,
                    "base_engine_succeeded": bool(b_doc["base_engine_succeeded"]),
                    "cand_engine_succeeded": cand_all_ok,
                    "queries": q_out,
                }
                cand_results_by_doc[doc_id] = rec
                if incremental_jsonl_path is not None:
                    append_fsync_jsonl(incremental_jsonl_path, rec)
                if dual_ledger is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_done",
                            "stage": needle_stage,
                            "item_id": doc_id,
                            "attempt_idx": 0,
                            "receipt_sha256": canonical_receipt_sha256(rec),
                            "ts_unix_s": time.time(),
                        }
                    )
        finally:
            sess_c_cm.__exit__(None, None, None)
    finally:
        safe_cleanup_owned_path(scratch_c, scratch_c)

    return [
        cand_results_by_doc[p["doc_id"]]
        for p in prepared
        if p["doc_id"] in cand_results_by_doc
    ]


def run_coding_guardrail_live(
    *,
    tasks: Sequence[dict[str, Any]],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    base_arm_id: str,
    cand_arm_id: str,
    manifest: dict[str, Any] | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    verifier_runner: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    vocab_size: int = MUSE_VOCAB_SIZE,
    verify_artifacts: bool = True,
    diagnostic: bool = False,
    skip_process_preflight: bool = False,
    incremental_jsonl_path: Path | None = None,
    baseline_cache_path: Path | None = None,
    existing_tasks_by_id: dict[str, dict[str, Any]] | None = None,
    dual_ledger: DualHoldoutLedger | None = None,
    blocked_task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run paired coding guardrail tasks strictly sequentially (one `NativeSession` at a time)."""
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    base_arm = ARM_CONFIGS[base_arm_id]
    cand_arm = ARM_CONFIGS[cand_arm_id]
    manifest_sha = str((manifest or {}).get("manifest_sha256", ""))
    base_bid = (manifest or {}).get("stock_build_id")
    cand_bid = (manifest or {}).get("candidate_build_id")
    if verify_artifacts and manifest is not None:
        verify_on_disk_artifacts(manifest, base_arm_id, stock_binary, model_root)
        verify_on_disk_artifacts(manifest, cand_arm_id, candidate_binary, model_root)

    tok = (
        tokenizer
        if tokenizer is not None
        else AssemblyTextTokenizer(
            model_root,
            vocab_size=vocab_size,
            allow_synthetic_tokenizer=allow_synthetic_tokenizer,
        )
    )

    def _default_verifier(task: dict[str, Any], completion_text: str) -> dict[str, Any]:
        cmd = task.get("verifier_cmd")
        t0 = time.monotonic()
        if isinstance(cmd, list) and cmd:
            timeout_s = float(task.get("verifier_timeout_s", 30.0))
            try:
                res = subprocess.run(
                    cmd,
                    input=completion_text,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "exit_code": -9,
                    "timed_out": True,
                    "stdout_sha256": hashlib.sha256(b"").hexdigest(),
                    "wall_s": max(1e-6, time.monotonic() - t0),
                }
            wall = max(1e-6, time.monotonic() - t0)
            return {
                "exit_code": int(res.returncode),
                "timed_out": False,
                "stdout_sha256": hashlib.sha256(res.stdout.encode("utf-8")).hexdigest(),
                "wall_s": wall,
            }
        expected_sub = str(task.get("expected_substring", ""))
        ok = bool(expected_sub) and (expected_sub in completion_text)
        wall = max(1e-6, time.monotonic() - t0)
        return {
            "exit_code": 0 if ok else 1,
            "timed_out": False,
            "stdout_sha256": hashlib.sha256(
                completion_text.encode("utf-8")
            ).hexdigest(),
            "wall_s": wall,
        }

    run_ver = verifier_runner or _default_verifier
    prepared: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        tid = str(task["task_id"])
        if isinstance(task.get("prompt_tokens"), list):
            ptoks = [int(x) for x in task["prompt_tokens"]]
        elif isinstance(task.get("tokens"), list):
            ptoks = [int(x) for x in task["tokens"]]
        else:
            ptoks = tok.encode(str(task.get("prompt_text", f"Solve coding task {tid}")))
        ot = int(task.get("max_output_tokens", CODING_DEFAULT_MAX_OUTPUT_TOKENS))
        prepared.append(
            {
                "idx": idx,
                "task": task,
                "task_id": tid,
                "prompt_toks": ptoks,
                "prompt_sha256": tokens_sha256(ptoks),
                "max_output_tokens": ot,
            }
        )

    pending_tasks = [
        p
        for p in prepared
        if not (existing_tasks_by_id and p["task_id"] in existing_tasks_by_id)
        and not (blocked_task_ids and p["task_id"] in blocked_task_ids)
    ]
    if not pending_tasks:
        return [
            existing_tasks_by_id[p["task_id"]]
            for p in prepared
            if existing_tasks_by_id and p["task_id"] in existing_tasks_by_id
        ]

    max_ctx = max(
        (len(p["prompt_toks"]) + p["max_output_tokens"] for p in prepared),
        default=1024,
    )

    # Step 1 (Baseline ONLY): reload verified baseline cache or run one isolated baseline NativeSession.
    base_by_tid: dict[str, dict[str, Any]] = {}
    if baseline_cache_path is not None and baseline_cache_path.is_file():
        try:
            cached = load_strict_json(baseline_cache_path)
            if (
                cached.get("manifest_sha256") == manifest_sha
                and cached.get("base_build_id") == base_bid
                and cached.get("kv_format") == base_arm.kv_format
                and isinstance(cached.get("tasks"), dict)
            ):
                base_by_tid = dict(cached["tasks"])
        except Exception:
            base_by_tid = {}

    started_coding_tids: set[str] = set()
    need_base = [
        p
        for p in pending_tasks
        if p["task_id"] not in base_by_tid
        or base_by_tid[p["task_id"]].get("prompt_sha256") != p["prompt_sha256"]
    ]
    if need_base:
        if not skip_process_preflight:
            _assert_no_conflicting_splash_processes({os.getpid()})
        scratch_b = create_owned_scratch_root()
        prestarted_cb: str | None = None
        try:
            cmd_b = build_native_command(
                stock_binary,
                model_root,
                base_arm_id,
                max_context=max_ctx,
                max_cache_disk_bytes=0,
            )
            if dual_ledger is not None and need_base:
                prestarted_cb = str(need_base[0]["task_id"])
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": "coding",
                        "item_id": prestarted_cb,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
                started_coding_tids.add(prestarted_cb)
            try:
                sess_b_cm = NativeSession(
                    cmd_b,
                    owned_scratch_root=scratch_b,
                    runtime_factory=runtime_factory,
                    skip_process_preflight=skip_process_preflight,
                    expected_build_id=base_bid,
                )
                sess_b = sess_b_cm.__enter__()
            except BaseException as exc:
                if dual_ledger is not None and prestarted_cb is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_failure",
                            "stage": "coding",
                            "item_id": prestarted_cb,
                            "attempt_idx": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ts_unix_s": time.time(),
                        }
                    )
                raise
            try:
                for p in need_base:
                    tid = p["task_id"]
                    if dual_ledger is not None and tid not in started_coding_tids:
                        dual_ledger.append(
                            {
                                "kind": "item_start",
                                "stage": "coding",
                                "item_id": tid,
                                "attempt_idx": 0,
                                "ts_unix_s": time.time(),
                            }
                        )
                        started_coding_tids.add(tid)
                    try:
                        sb = sess_b.run_generation(
                            p["prompt_toks"],
                            p["max_output_tokens"],
                            arm=base_arm,
                            cache_salt=f"code-b-{tid}-{p['idx']}",
                            expected_build_id=base_bid,
                            require_spill_activity=False,
                            ignore_eos=False,
                        )
                        bv = run_ver(p["task"], tok.decode(sb.output_tokens))
                    except BaseException as exc:
                        if dual_ledger is not None:
                            dual_ledger.append(
                                {
                                    "kind": "item_failure",
                                    "stage": "coding",
                                    "item_id": tid,
                                    "attempt_idx": 0,
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "ts_unix_s": time.time(),
                                }
                            )
                        raise
                    base_by_tid[tid] = {
                        "prompt_sha256": p["prompt_sha256"],
                        "base_engine_succeeded": bool(sb.ok),
                        "base_crash": bool(not sb.ok),
                        "base_pass": bool(
                            sb.ok
                            and int(bv["exit_code"]) == 0
                            and not bool(bv.get("timed_out", False))
                        ),
                        "base_verifier": bv,
                        "base_build_id_observed": sb.runtime_build_id_observed
                        or base_bid,
                        "kv_format_observed": sb.kv_format_observed
                        or base_arm.kv_format,
                    }
            finally:
                sess_b_cm.__exit__(None, None, None)
        finally:
            safe_cleanup_owned_path(scratch_b, scratch_b)
        if baseline_cache_path is not None:
            atomic_write_json(
                baseline_cache_path,
                {
                    "manifest_sha256": manifest_sha,
                    "base_build_id": base_bid,
                    "kv_format": base_arm.kv_format,
                    "tasks": base_by_tid,
                },
            )

    # Step 2 (Candidate ONLY): baseline NativeSession is 100% exited & reaped before candidate starts.
    receipts_by_tid: dict[str, dict[str, Any]] = (
        dict(existing_tasks_by_id) if existing_tasks_by_id else {}
    )
    if not skip_process_preflight:
        _assert_no_conflicting_splash_processes({os.getpid()})
    scratch_c = create_owned_scratch_root()
    prestarted_cc: str | None = None
    try:
        cmd_c = build_native_command(
            candidate_binary, model_root, cand_arm_id, max_context=max_ctx
        )
        if dual_ledger is not None and pending_tasks:
            first_cc = str(pending_tasks[0]["task_id"])
            if first_cc not in started_coding_tids:
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": "coding",
                        "item_id": first_cc,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
                started_coding_tids.add(first_cc)
            prestarted_cc = first_cc
        try:
            sess_c_cm = NativeSession(
                cmd_c,
                owned_scratch_root=scratch_c,
                runtime_factory=runtime_factory,
                skip_process_preflight=skip_process_preflight,
                expected_build_id=cand_bid,
            )
            sess_c = sess_c_cm.__enter__()
        except BaseException as exc:
            if dual_ledger is not None and prestarted_cc is not None:
                dual_ledger.append(
                    {
                        "kind": "item_failure",
                        "stage": "coding",
                        "item_id": prestarted_cc,
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
            raise
        try:
            for p in pending_tasks:
                tid = p["task_id"]
                if dual_ledger is not None and tid not in started_coding_tids:
                    dual_ledger.append(
                        {
                            "kind": "item_start",
                            "stage": "coding",
                            "item_id": tid,
                            "attempt_idx": 0,
                            "ts_unix_s": time.time(),
                        }
                    )
                b_rec = base_by_tid[tid]
                try:
                    sc = sess_c.run_generation(
                        p["prompt_toks"],
                        p["max_output_tokens"],
                        arm=cand_arm,
                        cache_salt=f"code-c-{tid}-{p['idx']}",
                        expected_build_id=cand_bid,
                        require_spill_activity=True,
                        ignore_eos=False,
                    )
                    cv = run_ver(p["task"], tok.decode(sc.output_tokens))
                except BaseException as exc:
                    if dual_ledger is not None:
                        dual_ledger.append(
                            {
                                "kind": "item_failure",
                                "stage": "coding",
                                "item_id": tid,
                                "attempt_idx": 0,
                                "error": f"{type(exc).__name__}: {exc}",
                                "ts_unix_s": time.time(),
                            }
                        )
                    raise
                ver_timeout = bool(cv.get("timed_out", False))
                c_timeout = sc.failure_kind == "timeout"
                c_crash = (not sc.ok and not c_timeout) or (
                    int(cv["exit_code"]) < 0 and not ver_timeout
                )
                rec = {
                    "task_id": tid,
                    "prompt_sha256": p["prompt_sha256"],
                    "manifest_sha256": manifest_sha,
                    "arm_id": cand_arm_id,
                    "max_context_tokens": max_ctx,
                    "dcbox_far_boxes_observed": sc.dcbox_far_boxes_observed,
                    "engine_succeeded": bool(sc.ok),
                    "base_engine_succeeded": bool(b_rec["base_engine_succeeded"]),
                    "verifier_timeout": ver_timeout,
                    "cand_crash": bool(c_crash),
                    "cand_timeout": bool(c_timeout),
                    "base_crash": bool(b_rec["base_crash"]),
                    "base_pass": bool(b_rec["base_pass"]),
                    "cand_pass": bool(
                        sc.ok
                        and int(cv["exit_code"]) == 0
                        and not c_crash
                        and not ver_timeout
                    ),
                    "base_verifier": b_rec["base_verifier"],
                    "cand_verifier": cv,
                    "candidate_build_id_observed": sc.runtime_build_id_observed
                    or cand_bid,
                    "base_build_id_observed": b_rec.get("base_build_id_observed")
                    or base_bid,
                    "kv_format_observed": sc.kv_format_observed or cand_arm.kv_format,
                }
                receipts_by_tid[tid] = rec
                if incremental_jsonl_path is not None:
                    append_fsync_jsonl(incremental_jsonl_path, rec)
                if dual_ledger is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_done",
                            "stage": "coding",
                            "item_id": tid,
                            "attempt_idx": 0,
                            "receipt_sha256": canonical_receipt_sha256(rec),
                            "ts_unix_s": time.time(),
                        }
                    )
        finally:
            sess_c_cm.__exit__(None, None, None)
    finally:
        safe_cleanup_owned_path(scratch_c, scratch_c)

    return [
        receipts_by_tid[p["task_id"]]
        for p in prepared
        if p["task_id"] in receipts_by_tid
    ]


def run_oracle_admission_probe_live(
    *,
    machine_id: str,
    stock_binary: Path,
    model_root: Path,
    base_arm_id: str,
    expected_build_id: str | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    swap_bytes_provider: Callable[[], int] | None = None,
    skip_process_preflight: bool = False,
) -> dict[str, Any]:
    """Probe Resident admission and `vm.swapusage` across `{32k, 128k, 256k, 512k, 1m}`."""
    from server import protocol as wire
    from server import runtime as native_runtime

    def _read_swap_bytes() -> int:
        if swap_bytes_provider is not None:
            return int(swap_bytes_provider())
        res = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)([KMG])", res.stdout)
        if m is None:
            return 0
        val = float(m.group(1))
        unit = m.group(2)
        mult = {"K": 1024, "M": 1 << 20, "G": 1 << 30}[unit]
        return int(round(val * mult))

    per_ctx: dict[str, dict[str, Any]] = {}
    for ctx in ("32k", "128k", "256k", "512k", "1m"):
        pt, ot = CONTEXT_BUDGETS[ctx]
        scratch = create_owned_scratch_root()
        try:
            cmd = build_native_command(
                stock_binary,
                model_root,
                base_arm_id,
                max_context=pt + ot,
                max_cache_disk_bytes=0,
            )
            try:
                with NativeSession(
                    cmd,
                    owned_scratch_root=scratch,
                    runtime_factory=runtime_factory,
                    skip_process_preflight=skip_process_preflight,
                    expected_build_id=expected_build_id,
                ):
                    per_ctx[ctx] = {
                        "admitted": True,
                        "vm_swapusage_bytes": _read_swap_bytes(),
                        "memory_governor_refusal_verified": False,
                    }
            except native_runtime.EngineStartFailed as err:
                ev = err.event
                is_mem = ev.bound in (
                    wire.ShortfallBound.DEVICE_MEMORY,
                    wire.ShortfallBound.MAX_MEMORY,
                ) and ev.kind in (
                    wire.StartFailureKind.MEMORY_BUDGET,
                    wire.StartFailureKind.CONTEXT_BUDGET,
                )
                per_ctx[ctx] = {
                    "admitted": False,
                    "vm_swapusage_bytes": _read_swap_bytes(),
                    "memory_governor_refusal_verified": bool(is_mem),
                    "required_bytes": int(ev.required_bytes),
                    "budget_bytes": int(ev.budget_bytes),
                }
        finally:
            safe_cleanup_owned_path(scratch, scratch)
    return {machine_id: per_ctx}


def create_dcbox_serving_binary_wrapper(
    wrapper_dir: Path,
    *,
    candidate_binary: Path,
    arm: ArmConfig,
    max_cache_disk_bytes: int = 32 * (1 << 30),
) -> Path:
    """Create an isolated executable launcher injecting exact `NativeArguments.cpp` DC-Box flags.

    Preserves `serve-native MODEL_DIR MAX_CONTEXT MAX_MEMORY_BYTES`, replaces/inserts
    positional arg 5 (`MAX_CACHE_DISK_BYTES`), strips conflicting `--opt val` pairs,
    and appends `--kv-format <fmt> --kv-spill always --kv-dcbox <B> --kv-dcbox-mode <mode>
    --kv-dcbox-far-boxes <K> --verify-rows all`.
    """
    if (
        arm.kind != "dcbox"
        or arm.dcbox_tokens is None
        or arm.dcbox_mode is None
        or arm.dcbox_far_boxes is None
    ):
        raise ValueError(
            f"create_dcbox_serving_binary_wrapper requires a DC-Box arm, got {arm.arm_id!r}"
        )
    if not _is_strict_int(max_cache_disk_bytes) or max_cache_disk_bytes <= 0:
        raise ValueError("max_cache_disk_bytes must be a positive integer")
    wrapper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    wrapper_path = wrapper_dir / f"splash_dcbox_{arm.arm_id}.sh"
    extra_flags = ["--kv-format", arm.kv_format]
    if arm.spill_always:
        extra_flags += ["--kv-spill", "always"]
    extra_flags += [
        "--kv-dcbox",
        str(arm.dcbox_tokens),
        "--kv-dcbox-mode",
        arm.dcbox_mode,
        "--verify-rows",
        "all",
    ]
    quoted_bin = shlex.quote(str(candidate_binary.resolve()))
    quoted_disk = shlex.quote(str(max_cache_disk_bytes))
    quoted_extra = " ".join(shlex.quote(x) for x in extra_flags)
    far_select_lines = [f"  far_boxes={shlex.quote(str(arm.dcbox_far_boxes))}"]
    if arm.dcbox_far_boxes_by_context:
        tiers = sorted(arm.dcbox_far_boxes_by_context, key=lambda pair: pair[0])
        far_select_lines.append('  case "$max_context" in')
        far_select_lines.append("    ''|*[!0-9]*) ;;")
        far_select_lines.append("    *)")
        for idx_t, (limit_toks, k_far) in enumerate(tiers):
            kw = "if" if idx_t == 0 else "elif"
            far_select_lines.append(
                f'      {kw} [ "$max_context" -le {int(limit_toks)} ]; then'
            )
            far_select_lines.append(f"        far_boxes={shlex.quote(str(int(k_far)))}")
        far_select_lines.append("      fi")
        far_select_lines.append("      ;;")
        far_select_lines.append("  esac")
    far_select_block = "\n".join(far_select_lines)
    script = (
        "#!/bin/sh\n"
        "set -eu\n"
        "q() { printf \"'%s'\" \"$(printf '%s' \"$1\" | sed \"s/'/'\\\\''/g\")\"; }\n"
        'if [ "${1:-}" = "serve-native" ] && [ "$#" -ge 4 ]; then\n'
        "  shift\n"
        '  model_root="$1"; shift\n'
        '  max_context="$1"; shift\n'
        '  max_memory="$1"; shift\n'
        '  if [ "$#" -gt 0 ]; then\n'
        '    case "$1" in\n'
        "      --*) ;;\n"
        "      *) shift ;;\n"
        "    esac\n"
        "  fi\n"
        "  filtered=''\n"
        "  skip_next=0\n"
        '  for arg in "$@"; do\n'
        '    if [ "$skip_next" = "1" ]; then skip_next=0; continue; fi\n'
        '    case "$arg" in\n'
        "      --kv-format|--kv-spill|--kv-dcbox|--kv-dcbox-mode|--kv-dcbox-far-boxes|--verify-rows)\n"
        "        skip_next=1 ;;\n"
        "      *)\n"
        '        filtered="$filtered $(q "$arg")" ;;\n'
        "    esac\n"
        "  done\n"
        f"{far_select_block}\n"
        f'  eval "exec {quoted_bin} serve-native $(q "$model_root") $(q "$max_context") $(q "$max_memory") {quoted_disk} $filtered {quoted_extra} --kv-dcbox-far-boxes $(q "$far_boxes")"\n'
        "else\n"
        f'  exec {quoted_bin} "$@"\n'
        "fi\n"
    )
    wrapper_path.write_text(script, encoding="utf-8")
    os.chmod(wrapper_path, 0o700)
    return wrapper_path


def serving_machine_label(machine_id: str) -> str:
    """Map Apple `hw.model` to `dev/benchmarks/serving/run.py` `MACHINES` (`studio|m5|m6|mini|other`)."""
    if machine_id == MAX_MACHINE_ID:
        return "m5"
    if machine_id == MINI_MACHINE_ID:
        return "mini"
    return "other"


def run_serving_gates_live(
    *,
    tree_root: Path,
    candidate_binary: Path,
    model_root: Path,
    model_id: str,
    arm_id: str,
    machine_id: str,
    out_dir: Path,
    port: int = 8099,
    minutes: int = 2,
    serving_runner: Callable[[str, Path, Path], dict[str, Any]] | None = None,
    existing_receipts: dict[str, Any] | None = None,
    blocked_scenarios: set[str] | None = None,
    dual_ledger: DualHoldoutLedger | None = None,
    on_scenario_done: Callable[[str, dict[str, Any]], None] | None = None,
    skip_process_preflight: bool = False,
) -> dict[str, Any]:
    """Run G4/G8/G9 serving scenarios (`churn`, `agent`, `load`) with per-part `meta['parts']` & per-scenario checkpointing."""
    arm = ARM_CONFIGS[arm_id]
    scratch = create_owned_scratch_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts: dict[str, Any] = dict(existing_receipts or {})
    try:
        wrapper = create_dcbox_serving_binary_wrapper(
            scratch, candidate_binary=candidate_binary, arm=arm
        )
        serving_machine = serving_machine_label(machine_id)
        for scenario in REQUIRED_SERVING_SCENARIOS:
            if scenario in receipts:
                continue
            if blocked_scenarios and scenario in blocked_scenarios:
                # Permanently failed/interrupted serving scenario is NEVER re-run on resume!
                continue
            scen_stage = f"serving:{scenario}"
            if not skip_process_preflight:
                _assert_no_conflicting_splash_processes({os.getpid()})
            if dual_ledger is not None:
                dual_ledger.append(
                    {
                        "kind": "item_start",
                        "stage": scen_stage,
                        "item_id": scenario,
                        "attempt_idx": 0,
                        "ts_unix_s": time.time(),
                    }
                )
            try:
                if serving_runner is not None:
                    scen_rec = serving_runner(scenario, wrapper, out_dir)
                else:
                    label = f"dcbox_{arm_id}_{scenario}"
                    run_dir = out_dir / scenario
                    run_dir.mkdir(parents=True, exist_ok=True)
                    py = str(tree_root / ".venv" / "bin" / "python")
                    run_cmd = [
                        py,
                        "-m",
                        "dev.benchmarks.serving.run",
                        "--tree",
                        str(tree_root),
                        "--machine",
                        serving_machine,
                        "--model",
                        model_id,
                        "--model-root",
                        str(model_root),
                        "--scenario",
                        scenario,
                        "--label",
                        label,
                        "--out",
                        str(run_dir),
                        "--port",
                        str(port),
                        "--minutes",
                        str(minutes),
                        "--server",
                        f"--binary {shlex.quote(str(wrapper))}",
                    ]
                    subprocess.run(run_cmd, cwd=tree_root, check=True)
                    chk = subprocess.run(
                        [
                            py,
                            "-m",
                            "dev.benchmarks.serving.check",
                            "run",
                            str(run_dir),
                            label,
                        ],
                        cwd=tree_root,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    meta = load_strict_json(run_dir / f"{label}.meta.json")
                    out_text = (run_dir / f"{label}.out").read_text(encoding="utf-8")
                    raw_by_part, raw_snapshots = load_serving_scenario_part_snapshots(
                        run_dir, label, meta, scenario=scenario
                    )
                    snapshots = extract_serving_status_snapshots(raw_snapshots)
                    max_tick = max(
                        (float(dig(s, "loop.max_tick_ms") or 0.0) for s in snapshots),
                        default=0.0,
                    )
                    metal_fails = max(
                        (int(dig(s, "metrics.metal_failures") or 0) for s in snapshots),
                        default=0,
                    )
                    part_owed_ends: list[int] = []
                    for _pl, part_raw in raw_by_part.items():
                        p_snaps = extract_serving_status_snapshots(part_raw)
                        if p_snaps:
                            part_owed_ends.append(
                                int(dig(p_snaps[-1], "memory_governor.owed.bytes") or 0)
                            )
                    owed_end = max(part_owed_ends, default=0)
                    parts = meta.get("parts") or []
                    clean_stop = bool(parts) and all(
                        p.get("stop")
                        == {"signals": ["SIGINT"], "exit": 0, "left_running": []}
                        for p in parts
                    )
                    scen_rec = {
                        "meta": meta,
                        "out_text": out_text,
                        "check_exit_code": int(chk.returncode),
                        "check_stdout": chk.stdout,
                        "status_snapshots_by_part": raw_by_part,
                        "status_snapshots": raw_snapshots,
                        "parsed_metrics": {
                            "max_client_gap_s": float(
                                max(
                                    (
                                        float(
                                            dig(s, "metrics.decode_gap_ms.max") or 0.0
                                        )
                                        / 1000.0
                                        for s in snapshots
                                    ),
                                    default=0.0,
                                )
                            ),
                            "p99_client_gap_s": float(
                                max(
                                    (
                                        float(
                                            dig(s, "metrics.decode_gap_ms.p99") or 0.0
                                        )
                                        / 1000.0
                                        for s in snapshots
                                    ),
                                    default=0.0,
                                )
                            ),
                            "restarts": 0,
                            "failed_requests": max(
                                (
                                    int(dig(s, "requests.failed") or 0)
                                    for s in snapshots
                                ),
                                default=0,
                            ),
                            "unanswered_requests": 0,
                            "metal_failures": metal_fails,
                            "max_tick_ms": max_tick,
                            "clean_stop": clean_stop,
                            "owed_bytes_end": owed_end,
                            "account_sum_mismatches": 0,
                        },
                    }
                    append_fsync_jsonl(
                        out_dir / "serving_receipts.jsonl",
                        {
                            "scenario": scenario,
                            "check_exit_code": scen_rec["check_exit_code"],
                        },
                    )
            except BaseException as exc:
                if dual_ledger is not None:
                    dual_ledger.append(
                        {
                            "kind": "item_failure",
                            "stage": scen_stage,
                            "item_id": scenario,
                            "attempt_idx": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ts_unix_s": time.time(),
                        }
                    )
                raise
            receipts[scenario] = scen_rec
            if dual_ledger is not None:
                dual_ledger.append(
                    {
                        "kind": "item_done",
                        "stage": scen_stage,
                        "item_id": scenario,
                        "attempt_idx": 0,
                        "receipt_sha256": canonical_receipt_sha256(scen_rec),
                        "ts_unix_s": time.time(),
                    }
                )
            if on_scenario_done is not None:
                on_scenario_done(scenario, scen_rec)
    finally:
        safe_cleanup_owned_path(scratch, scratch)
    return receipts


def _load_jsonl_records_by_key(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    """Read incremental JSONL receipts into `{key: record}`, ignoring truncated trailing lines."""
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped, parse_constant=_reject_json_constant)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get(key_field):
            out[str(obj[key_field])] = obj
    return out


def _read_ledger_entries(ledger_path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not ledger_path.is_file():
        return entries
    for raw in ledger_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped:
            obj = json.loads(stripped, parse_constant=_reject_json_constant)
            if isinstance(obj, dict):
                entries.append(obj)
    return entries


def holdout_run_reservation_id(
    *,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    machine_id: str,
) -> str:
    return hashlib.sha256(
        f"{holdout_manifest_sha256}:{dev_lock_sha256}:{machine_id}".encode("utf-8")
    ).hexdigest()[:24]


def compute_timing_reforecast(
    tetrad_durations_by_ctx: dict[str, list[float]],
    remaining_tetrads_by_ctx: dict[str, int],
) -> dict[str, Any]:
    """Compute live wall-clock timing reforecast from completed 128K/256K tetrads vs conservative upper bounds."""
    d128 = tetrad_durations_by_ctx.get("128k") or []
    d256 = tetrad_durations_by_ctx.get("256k") or []
    med_128 = float(statistics.median(d128)) if d128 else None
    med_256 = float(statistics.median(d256)) if d256 else None
    est_128 = med_128 if med_128 is not None else CONSERVATIVE_TETRAD_SEC_128K
    est_256 = med_256 if med_256 is not None else CONSERVATIVE_TETRAD_SEC_256K
    rem_128 = int(remaining_tetrads_by_ctx.get("128k", 0))
    rem_256 = int(remaining_tetrads_by_ctx.get("256k", 0))
    rem_other = sum(
        int(v) for k, v in remaining_tetrads_by_ctx.items() if k not in ("128k", "256k")
    )
    proj_sec = rem_128 * est_128 + rem_256 * est_256 + rem_other * max(est_128, est_256)
    return {
        "measured_tetrad_sec_128k": med_128,
        "measured_tetrad_sec_256k": med_256,
        "measured_count_128k": len(d128),
        "measured_count_256k": len(d256),
        "conservative_upper_bound_sec_128k": CONSERVATIVE_TETRAD_SEC_128K,
        "conservative_upper_bound_sec_256k": CONSERVATIVE_TETRAD_SEC_256K,
        "remaining_tetrads_128k": rem_128,
        "remaining_tetrads_256k": rem_256,
        "projected_remaining_timing_hours": round(proj_sec / 3600.0, 4),
    }


def _reserve_or_resume_holdout_cell(
    ledger_dir: Path,
    *,
    out_dir: Path,
    holdout_manifest_sha256: str,
    dev_lock_sha256: str,
    machine_id: str,
    cell_id: str,
    arm_id: str,
    canonical_lock_root: Path | None,
    resume_reservation_id: str | None,
    has_existing_run_reservation: bool,
) -> tuple[DualHoldoutLedger, dict[str, Any]]:
    """Atomically reserve a fresh Holdout cell OR verify canonical lock directory/checkpoint binding on resume."""
    canon_root = (
        canonical_lock_root
        if canonical_lock_root is not None
        else CANONICAL_LOCK_DIR_DEFAULT
    )
    canon_path = holdout_reservation_path(
        canon_root,
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    user_path = holdout_reservation_path(
        ledger_dir,
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )

    if resume_reservation_id is None:
        reserve_holdout_cell_ledger(
            ledger_dir,
            holdout_manifest_sha256=holdout_manifest_sha256,
            dev_lock_sha256=dev_lock_sha256,
            machine_id=machine_id,
            cell_id=cell_id,
            arm_id=arm_id,
            bound_output_dir=out_dir,
            canonical_lock_root=canonical_lock_root,
        )
        dual = DualHoldoutLedger(canon_path, user_path)
        ckpt_path = out_dir.resolve() / "holdout_results.json"
        if not ckpt_path.is_file():
            run_res_id_init = holdout_run_reservation_id(
                holdout_manifest_sha256=holdout_manifest_sha256,
                dev_lock_sha256=dev_lock_sha256,
                machine_id=machine_id,
            )
            atomic_write_json(
                ckpt_path,
                {
                    "schema_version": 3,
                    "run_reservation_id": run_res_id_init,
                    "stage": "reserved",
                    "completed_stages": [],
                    "failed_error": None,
                    "manifest": {"manifest_sha256": holdout_manifest_sha256},
                    "selected_arm_id": arm_id,
                    "dev_lock_sha256": dev_lock_sha256,
                    "machine_id": machine_id,
                },
            )
        return dual, scan_canonical_ledger_state(dual.read_canonical_entries())

    cell_res_id = holdout_reservation_id(
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
        cell_id=cell_id,
    )
    run_res_id = holdout_run_reservation_id(
        holdout_manifest_sha256=holdout_manifest_sha256,
        dev_lock_sha256=dev_lock_sha256,
        machine_id=machine_id,
    )
    if resume_reservation_id not in (cell_res_id, run_res_id):
        raise HoldoutRecoveryMismatchError(
            f"resume_reservation_id={resume_reservation_id!r} does not match expected "
            f"run={run_res_id!r} or cell={cell_res_id!r} for {cell_id}"
        )

    if not canon_path.is_file():
        if resume_reservation_id == run_res_id and has_existing_run_reservation:
            reserve_holdout_cell_ledger(
                ledger_dir,
                holdout_manifest_sha256=holdout_manifest_sha256,
                dev_lock_sha256=dev_lock_sha256,
                machine_id=machine_id,
                cell_id=cell_id,
                arm_id=arm_id,
                bound_output_dir=out_dir,
                canonical_lock_root=canonical_lock_root,
            )
            dual = DualHoldoutLedger(canon_path, user_path)
            return dual, scan_canonical_ledger_state(dual.read_canonical_entries())
        raise HoldoutRecoveryMismatchError(
            f"cannot resume reservation {resume_reservation_id!r}: canonical lock not found at {canon_path}"
        )

    canon_entries = _read_ledger_entries(canon_path)
    if not canon_entries or canon_entries[0].get("kind") != "holdout_reservation":
        raise HoldoutRecoveryMismatchError(
            f"corrupt canonical reservation header at {canon_path}"
        )
    hdr = canon_entries[0]
    if (
        hdr.get("holdout_manifest_sha256") != holdout_manifest_sha256
        or hdr.get("dev_lock_sha256") != dev_lock_sha256
        or hdr.get("machine_id") != machine_id
        or hdr.get("cell_id") != cell_id
        or (hdr.get("arm_id") and hdr.get("arm_id") != arm_id)
    ):
        raise HoldoutRecoveryMismatchError(
            f"canonical reservation header at {canon_path} does not match manifest/lock/arm"
        )

    # Enforce bound output directory & checkpoint presence BEFORE any resume launch!
    bound_out = str(hdr.get("bound_output_dir") or "")
    bound_ckpt = str(hdr.get("bound_checkpoint_path") or "")
    actual_out = str(out_dir.resolve())
    if bound_out and bound_out != actual_out:
        raise HoldoutRecoveryMismatchError(
            f"resume output directory mismatch for {cell_id}: got {actual_out!r}, "
            f"canonical lock bound to {bound_out!r}"
        )
    state = scan_canonical_ledger_state(canon_entries)
    if state["any_started"] and bound_ckpt and not Path(bound_ckpt).is_file():
        raise HoldoutRecoveryMismatchError(
            f"canonical lock {canon_path} recorded started work, but bound checkpoint "
            f"{bound_ckpt!r} is missing"
        )

    if not user_path.is_file():
        user_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(canon_path, user_path)
    dual = DualHoldoutLedger(canon_path, user_path)
    return dual, state


def _verify_resume_receipts_against_canonical_ledger(
    *,
    canonical_done: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
    prior_results: dict[str, Any],
) -> None:
    """Verify every `item_done` in the canonical lock exists on disk with matching `receipt_sha256`."""
    if not canonical_done:
        return
    # Build lookup of on-disk receipts from holdout_results.json + incremental files.
    on_disk: dict[tuple[str, str], Any] = {}
    for ck, tets in (prior_results.get("timing_tetrads_by_cell") or {}).items():
        if isinstance(tets, list):
            for t in tets:
                if isinstance(t, dict) and t.get("workload_id"):
                    on_disk[(f"{ck}:timing", str(t["workload_id"]))] = t
    for ck, docs in (prior_results.get("oracle_docs_by_cell") or {}).items():
        if isinstance(docs, list):
            for d in docs:
                if isinstance(d, dict) and d.get("document_id"):
                    on_disk[(f"{ck}:oracle", str(d["document_id"]))] = d
    for ck, docs in (prior_results.get("needle_docs_by_cell") or {}).items():
        if isinstance(docs, list):
            for d in docs:
                if isinstance(d, dict) and d.get("document_id"):
                    on_disk[(f"{ck}:needle", str(d["document_id"]))] = d
    for s in prior_results.get("saturation_records") or []:
        if isinstance(s, dict) and s.get("case_id"):
            on_disk[("saturation", str(s["case_id"]))] = s
    for c in prior_results.get("coding_task_receipts") or []:
        if isinstance(c, dict) and c.get("task_id"):
            on_disk[("coding", str(c["task_id"]))] = c
    for cap_kind, cap_rec in (prior_results.get("capacity_receipts") or {}).items():
        if isinstance(cap_rec, dict):
            on_disk[(f"capacity_{cap_kind}", str(cap_kind))] = cap_rec
    if isinstance(prior_results.get("oracle_admission_probe"), dict):
        on_disk[("oracle_admission_probe", "probe")] = prior_results[
            "oracle_admission_probe"
        ]
    for scen, srec in (prior_results.get("serving_raw_receipts") or {}).items():
        if isinstance(srec, dict):
            on_disk[(f"serving:{scen}", str(scen))] = srec

    # Also scan incremental per-item JSON/JSONL files in out_dir AND verify every
    # matching canonical_done entry across BOTH prior_results and incremental files.
    incremental_on_disk: dict[tuple[str, str], Any] = {}
    for p in out_dir.glob("*_timing.json"):
        try:
            obj = load_strict_json(p)
            ck = str(obj.get("cell") or "")
            for t in obj.get("tetrads") or []:
                if ck and isinstance(t, dict) and t.get("workload_id"):
                    key = (f"{ck}:timing", str(t["workload_id"]))
                    incremental_on_disk[key] = t
                    on_disk.setdefault(key, t)
        except Exception:
            pass
    for p in out_dir.glob("*_oracle.jsonl"):
        stem = p.stem[: -len("_oracle")]
        ck = stem.replace("_", ":", 1)
        for doc_id, rec in _load_jsonl_records_by_key(p, "document_id").items():
            key = (f"{ck}:oracle", doc_id)
            incremental_on_disk[key] = rec
            on_disk.setdefault(key, rec)
    for p in out_dir.glob("*_needle.jsonl"):
        stem = p.stem[: -len("_needle")]
        ck = stem.replace("_", ":", 1)
        for doc_id, rec in _load_jsonl_records_by_key(p, "document_id").items():
            key = (f"{ck}:needle", doc_id)
            incremental_on_disk[key] = rec
            on_disk.setdefault(key, rec)
    for cid, rec in _load_jsonl_records_by_key(
        out_dir / "holdout_saturation.jsonl", "case_id"
    ).items():
        key = ("saturation", cid)
        incremental_on_disk[key] = rec
        on_disk.setdefault(key, rec)
    for tid, rec in _load_jsonl_records_by_key(
        out_dir / "holdout_coding.jsonl", "task_id"
    ).items():
        key = ("coding", tid)
        incremental_on_disk[key] = rec
        on_disk.setdefault(key, rec)

    for (stage, item_id), info in sorted(canonical_done.items()):
        rec = on_disk.get((stage, item_id))
        if rec is None:
            raise HoldoutRecoveryMismatchError(
                f"canonical lock marks ({stage!r}, {item_id!r}) done, "
                f"but receipt is missing in bound output dir {out_dir}"
            )
        expected_sha = str(info.get("receipt_sha256") or "")
        actual_sha = canonical_receipt_sha256(rec)
        if expected_sha and actual_sha != expected_sha:
            raise HoldoutRecoveryMismatchError(
                f"canonical lock receipt_sha256 mismatch for ({stage!r}, {item_id!r}): "
                f"expected={expected_sha[:12]} != actual={actual_sha[:12]}"
            )
        inc_rec = incremental_on_disk.get((stage, item_id))
        if inc_rec is not None and expected_sha:
            inc_sha = canonical_receipt_sha256(inc_rec)
            if inc_sha != expected_sha:
                raise HoldoutRecoveryMismatchError(
                    f"incremental file receipt_sha256 mismatch for ({stage!r}, {item_id!r}): "
                    f"expected={expected_sha[:12]} != incremental={inc_sha[:12]}"
                )


def _arm_cell_runtime_signature(
    arm: ArmConfig, context_id: str, *, max_context: int | None = None
) -> tuple[Any, ...]:
    """Exact runtime execution signature of an arm at a given context window."""
    if max_context is None:
        pt, ot = CONTEXT_BUDGETS[context_id]
        eff_ctx = pt + ot
    else:
        eff_ctx = int(max_context)
    return (
        arm.kind,
        arm.kv_format,
        arm.dcbox_tokens,
        arm.dcbox_mode,
        arm.effective_dcbox_far_boxes(eff_ctx),
        arm.spill_always,
    )


def _arm_artifact_pins_equal(
    curr_manifest: dict[str, Any],
    prior_manifest: dict[str, Any],
    arm_ids: Sequence[str],
    *,
    diagnostic: bool = False,
) -> bool:
    """Strictly verify every artifact digest & build_id pin matches between two manifests."""
    curr_arts = curr_manifest.get("arm_artifacts")
    prior_arts = prior_manifest.get("arm_artifacts")
    if not isinstance(curr_arts, dict) or not isinstance(prior_arts, dict):
        return bool(diagnostic and not curr_arts and not prior_arts)
    for aid in arm_ids:
        c_entry = curr_arts.get(aid)
        p_entry = prior_arts.get(aid)
        if not isinstance(c_entry, dict) or not isinstance(p_entry, dict):
            return False
        if not diagnostic:
            for req_key in REQUIRED_PINNED_ARTIFACT_KEYS:
                c_val = c_entry.get(req_key)
                if not isinstance(c_val, str) or not c_val.strip():
                    return False
        for key in REUSE_ARTIFACT_PIN_KEYS:
            if c_entry.get(key) != p_entry.get(key):
                return False
    return True


def _verify_prior_dev_manifest_compatibility(
    dev_manifest: dict[str, Any],
    prior_manifest: dict[str, Any] | None,
    prior_receipts: dict[str, Any],
    *,
    diagnostic: bool = False,
) -> bool:
    """Cryptographically bind `prior_receipts` to `prior_manifest` and verify shared build/seed/indexer pins."""
    if not isinstance(prior_manifest, dict) or not isinstance(prior_receipts, dict):
        return False
    if prior_manifest.get("split") != "dev":
        return False
    prior_m_sha = canonical_manifest_sha256(prior_manifest)
    if prior_manifest.get("manifest_sha256") != prior_m_sha:
        return False
    if prior_receipts.get("dev_manifest_sha256") != prior_m_sha:
        return False
    if dev_manifest.get("stock_build_id") != prior_manifest.get("stock_build_id"):
        return False
    if dev_manifest.get("candidate_build_id") != prior_manifest.get(
        "candidate_build_id"
    ):
        return False
    if dev_manifest.get("seed") != prior_manifest.get("seed"):
        return False
    curr_idx = dev_manifest.get("dcbox_indexer_binary_sha256")
    prior_idx = prior_manifest.get("dcbox_indexer_binary_sha256")
    if not diagnostic:
        if not _is_hex64(curr_idx) or curr_idx != prior_idx:
            return False
    elif curr_idx != prior_idx:
        return False
    return True


def _extract_reusable_dev_receipts(
    prior_receipts: dict[str, Any],
    *,
    dev_manifest: dict[str, Any],
    prior_manifest: dict[str, Any] | None = None,
    machine_id: str,
    target_arm_id: str,
    target_cells: Sequence[str],
    sat_ctxs: Sequence[str],
    diagnostic: bool = False,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Extract cryptographically verified reusable Dev receipts from a prior Dev bundle.

    Requires `prior_manifest` matching `prior_receipts["dev_manifest_sha256"]` and identical
    build IDs, seed, indexer SHA-256, and full `arm_artifacts` pins for both the matched
    baseline arm and the matched prior arm before reusing ANY tetrad, oracle doc, or
    saturation case. Saturation reuse uses the shared case-context `effective_dcbox_far_boxes`
    helper and rejects any record whose `dcbox_far_boxes_observed` mismatches the target arm.
    """
    reused_tets_by_cell: dict[str, list[dict[str, Any]]] = {}
    reused_ora_by_cell: dict[str, dict[str, dict[str, Any]]] = {}
    reused_sat_by_case: dict[str, dict[str, Any]] = {}
    provenance: dict[str, Any] = {
        "timing_cells": {},
        "oracle_docs": {},
        "saturation_cases": {},
    }
    if not isinstance(prior_receipts, dict):
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance
    if not _verify_prior_dev_manifest_compatibility(
        dev_manifest, prior_manifest, prior_receipts, diagnostic=diagnostic
    ):
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance
    assert prior_manifest is not None
    if prior_receipts.get("machine_id") != machine_id:
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance
    prior_arms = prior_receipts.get("arms")
    if not isinstance(prior_arms, dict) or not prior_arms:
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance

    target_cfg = ARM_CONFIGS[target_arm_id]
    base_id = required_baseline_arm_id(target_arm_id)
    base_cfg = ARM_CONFIGS[base_id]
    stock_bid = dev_manifest.get("stock_build_id")
    cand_bid = dev_manifest.get("candidate_build_id")

    if not _arm_artifact_pins_equal(
        dev_manifest, prior_manifest, (base_id,), diagnostic=diagnostic
    ):
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance

    # Prefer exact arm_id match first, then any runtime-equivalent arm_id whose
    # prior manifest artifact pins match the target arm's current manifest pins.
    ordered_prior_ids: list[str] = []
    curr_target_pin = (dev_manifest.get("arm_artifacts") or {}).get(target_arm_id)
    prior_arts_map = prior_manifest.get("arm_artifacts") or {}
    for candidate_paid in [
        aid for aid in prior_arms if aid == target_arm_id and aid in ARM_CONFIGS
    ] + [aid for aid in prior_arms if aid != target_arm_id and aid in ARM_CONFIGS]:
        p_pin = prior_arts_map.get(candidate_paid)
        if diagnostic and not curr_target_pin and not p_pin:
            ordered_prior_ids.append(candidate_paid)
            continue
        if not isinstance(curr_target_pin, dict) or not isinstance(p_pin, dict):
            continue
        if not diagnostic and any(
            not isinstance(curr_target_pin.get(rk), str)
            or not str(curr_target_pin.get(rk)).strip()
            for rk in REQUIRED_PINNED_ARTIFACT_KEYS
        ):
            continue
        if all(curr_target_pin.get(k) == p_pin.get(k) for k in REUSE_ARTIFACT_PIN_KEYS):
            ordered_prior_ids.append(candidate_paid)

    if not ordered_prior_ids:
        return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance

    for ck in target_cells:
        _, ctx_id = parse_cell_key(ck)
        cell_max_ctx = _cell_max_context_from_manifest(dev_manifest, ck)
        want_sig = _arm_cell_runtime_signature(
            target_cfg, ctx_id, max_context=cell_max_ctx
        )
        workloads = dev_manifest["cells"][ck]["workloads"]
        wl_by_id = {str(w["workload_id"]): w for w in workloads}
        doc_tsha = {str(w["document_id"]): str(w["tokens_sha256"]) for w in workloads}

        for paid in ordered_prior_ids:
            if (
                _arm_cell_runtime_signature(
                    ARM_CONFIGS[paid], ctx_id, max_context=cell_max_ctx
                )
                != want_sig
            ):
                continue
            prec = prior_arms[paid]
            if not isinstance(prec, dict) or not isinstance(prec.get("cells"), dict):
                continue
            pcell = prec["cells"].get(ck)
            if not isinstance(pcell, dict):
                continue

            # 1) Reusable ABBA timing tetrads (screenable candidates only; verified per-tetrad fail-closed
            #    so clean quiet ABBA tetrads are reused while any noisy/thermally_inconclusive tetrad re-runs!).
            if target_cfg.is_screenable_candidate and isinstance(
                pcell.get("timing_tetrads"), list
            ):
                reused_map = {
                    str(t["workload_id"]): t for t in reused_tets_by_cell.get(ck, [])
                }
                min_raw = 1 if diagnostic else MIN_ENV_RAW_SAMPLES
                min_dec = 1 if diagnostic else MIN_ENV_DECODE_SAMPLES
                for raw_t in pcell["timing_tetrads"]:
                    if not isinstance(raw_t, dict):
                        continue
                    wid = str(raw_t.get("workload_id") or "")
                    if not wid or wid not in wl_by_id or wid in reused_map:
                        continue
                    w_spec = wl_by_id[wid]
                    if str(raw_t.get("order") or "") != str(w_spec["order"]):
                        continue
                    try:
                        t_obj = _tetrad_from_dict(raw_t)
                    except Exception:
                        continue
                    if t_obj.thermally_inconclusive:
                        continue
                    if len(t_obj.base_runs) != 2 or len(t_obj.cand_runs) != 2:
                        continue
                    if not t_obj.attempts:
                        continue
                    last_att = t_obj.attempts[-1]
                    if (
                        not last_att.quiet
                        or last_att.probe_errors
                        or len(last_att.slot_windows) != 4
                    ):
                        continue
                    if any(
                        not isinstance(sw, dict)
                        or sw.get("quiet") is not True
                        or sw.get("thermal_ok") is not True
                        or int(sw.get("probe_error_count") or 0) > 0
                        or int(sw.get("sample_count") or 0) < min_raw
                        or int(sw.get("decode_sample_count") or 0) < min_dec
                        for sw in last_att.slot_windows
                    ):
                        continue
                    base_ok = all(
                        _sample_failure_reason(
                            s,
                            arm=base_cfg,
                            workload_spec=w_spec,
                            expected_build_id=stock_bid,
                        )
                        is None
                        for s in t_obj.base_runs
                    )
                    cand_ok = all(
                        _sample_failure_reason(
                            s,
                            arm=target_cfg,
                            workload_spec=w_spec,
                            expected_build_id=cand_bid,
                        )
                        is None
                        for s in t_obj.cand_runs
                    )
                    if base_ok and cand_ok:
                        reused_map[wid] = raw_t
                        provenance["timing_cells"].setdefault(ck, {})[wid] = paid
                if reused_map:
                    reused_tets_by_cell[ck] = [
                        reused_map[str(w["workload_id"])]
                        for w in workloads
                        if str(w["workload_id"]) in reused_map
                    ]

            # 2) Reusable oracle docs (verified per doc against current manifest tokens_sha256 & build_id).
            if isinstance(pcell.get("oracle_docs"), list):
                cell_ora = reused_ora_by_cell.setdefault(ck, {})
                for od in pcell["oracle_docs"]:
                    if not isinstance(od, dict):
                        continue
                    did = str(od.get("document_id") or "")
                    if not did or did not in doc_tsha or did in cell_ora:
                        continue
                    if od.get("tokens_sha256") != doc_tsha[did]:
                        continue
                    if (
                        cand_bid is not None
                        and od.get("candidate_build_id_observed") != cand_bid
                    ):
                        continue
                    if od.get("kv_format_observed") != target_cfg.kv_format:
                        continue
                    if int(od.get("spill_read_failures_delta") or 0) != 0:
                        continue
                    if target_cfg.kind == "dcbox" and (
                        int(od.get("history_stream_pages_delta") or 0) <= 0
                        or int(od.get("history_stream_bytes_delta") or 0) <= 0
                    ):
                        continue
                    cell_ora[did] = od
                    provenance["oracle_docs"].setdefault(ck, {})[did] = paid

    # 3) Reusable passing saturation cases using shared case-context `effective_dcbox_far_boxes`.
    expected_sat_bid = stock_bid if target_cfg.is_stock else cand_bid
    prior_arm_observed_bids: dict[str, set[str]] = {}
    for paid in ordered_prior_ids:
        prec = prior_arms.get(paid)
        bids: set[str] = set()
        if isinstance(prec, dict) and isinstance(prec.get("cells"), dict):
            for pcell in prec["cells"].values():
                if not isinstance(pcell, dict):
                    continue
                for od in pcell.get("oracle_docs") or ():
                    if isinstance(od, dict):
                        obs = od.get(
                            "stock_build_id_observed"
                            if target_cfg.is_stock
                            else "candidate_build_id_observed"
                        )
                        if isinstance(obs, str) and obs:
                            bids.add(obs)
                for raw_t in pcell.get("timing_tetrads") or ():
                    if isinstance(raw_t, dict):
                        runs_key = "base_runs" if target_cfg.is_stock else "cand_runs"
                        for run in raw_t.get(runs_key) or ():
                            if isinstance(run, dict):
                                obs = run.get("runtime_build_id_observed") or run.get(
                                    "embedded_build_id_observed"
                                )
                                if isinstance(obs, str) and obs:
                                    bids.add(obs)
        prior_arm_observed_bids[paid] = bids

    sat_plan = build_multi_context_saturation_plan(
        contexts=sat_ctxs,
        seed=int(dev_manifest["seed"]),
        n_cold_values=(8,) if diagnostic else SATURATION_N_COLD,
        n_hot_values=(8,) if diagnostic else SATURATION_N_HOT,
        n_dense_values=(8,) if diagnostic else SATURATION_N_DENSE,
    )
    if diagnostic:
        sat_plan = sat_plan[:2]
    sat_short_diag = bool(
        diagnostic and max((int(it["n_facts"]) for it in sat_plan), default=0) <= 16
    )
    plan_by_case = {str(it["case_id"]): it for it in sat_plan}
    for cid, spec in plan_by_case.items():
        item_ctx = str(spec["context_id"])
        item_n_facts = int(spec["n_facts"])
        case_ctx = saturation_case_max_context(
            item_ctx,
            item_n_facts,
            diagnostic=diagnostic,
            short_diagnostic=sat_short_diag,
        )
        want_kfar = saturation_case_effective_far_boxes(
            target_cfg,
            context_id=item_ctx,
            n_facts=item_n_facts,
            diagnostic=diagnostic,
            short_diagnostic=sat_short_diag,
        )
        want_sig = _arm_cell_runtime_signature(
            target_cfg, item_ctx, max_context=case_ctx
        )
        for paid in ordered_prior_ids:
            prior_cfg = ARM_CONFIGS[paid]
            prior_kfar = saturation_case_effective_far_boxes(
                prior_cfg,
                context_id=item_ctx,
                n_facts=item_n_facts,
                diagnostic=diagnostic,
                short_diagnostic=sat_short_diag,
            )
            if (
                _arm_cell_runtime_signature(prior_cfg, item_ctx, max_context=case_ctx)
                != want_sig
            ):
                continue
            prec = prior_arms[paid]
            if not isinstance(prec, dict) or not isinstance(
                prec.get("saturation_records"), list
            ):
                continue
            matched = next(
                (
                    r
                    for r in prec["saturation_records"]
                    if isinstance(r, dict) and str(r.get("case_id") or "") == cid
                ),
                None,
            )
            if matched is None:
                continue
            if expected_sat_bid is not None:
                rec_bid = matched.get("runtime_build_id_observed")
                if isinstance(rec_bid, str) and rec_bid:
                    if rec_bid != expected_sat_bid:
                        continue
                elif prior_arm_observed_bids.get(paid) != {expected_sat_bid}:
                    continue
            if target_cfg.kind == "dcbox":
                if "dcbox_far_boxes_observed" in matched:
                    obs_far = matched.get("dcbox_far_boxes_observed")
                    if not _is_strict_int(obs_far) or obs_far != want_kfar:
                        continue
                elif prior_kfar != want_kfar:
                    continue
            if matched.get("ok") is not True:
                continue
            if int(matched.get("restarts_delta") or 0) != 0 or matched.get(
                "infra_fault"
            ):
                continue
            if not diagnostic and (
                matched.get("quiet") is not True
                or matched.get("thermal_ok") is not True
            ):
                continue
            if (
                str(matched.get("context_id") or "") != item_ctx
                or str(matched.get("control_kind") or "") != str(spec["control_kind"])
                or str(matched.get("placement") or "") != str(spec["placement"])
                or matched.get("n_facts") != item_n_facts
            ):
                continue
            reused_rec = dict(matched)
            if (
                target_cfg.kind == "dcbox"
                and "dcbox_far_boxes_observed" not in reused_rec
                and prior_kfar is not None
            ):
                reused_rec["dcbox_far_boxes_observed"] = prior_kfar
            reused_sat_by_case[cid] = reused_rec
            provenance["saturation_cases"][cid] = paid
            break

    return reused_tets_by_cell, reused_ora_by_cell, reused_sat_by_case, provenance


def run_dev_suite(
    *,
    dev_manifest: dict[str, Any],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    out_dir: Path,
    target_machine_id: str | None = None,
    corpus_tokens_by_doc: dict[str, Sequence[int]] | None = None,
    arms: Sequence[str] | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    indexer_probe: Callable[[], dict[str, Any]] | None = None,
    indexer_binary: Path | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    verify_artifacts: bool = True,
    skip_process_preflight: bool = False,
    resume: bool = False,
    baseline_oracle_cache_dir: Path | None = None,
    reuse_dev_receipts: dict[str, Any] | None = None,
    reuse_dev_manifest: dict[str, Any] | None = None,
    vocab_size: int = MUSE_VOCAB_SIZE,
    poll_interval_s: float = 0.25,
) -> dict[str, Any]:
    """Execute end-to-end Dev screening with blocking-fault propagation, non-candidate timing skip, & live timing reforecast."""
    diagnostic = bool(dev_manifest.get("diagnostic", False))
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    if reuse_dev_receipts is not None and reuse_dev_manifest is None:
        raise ArtifactVerificationError(
            "reuse_dev_receipts requires reuse_dev_manifest (--reuse-dev-manifest) for cryptographic artifact pin verification"
        )
    target_arms = list(
        arms if arms is not None else (*SCREENABLE_DEV_ARMS, *SHUFFLED_CONTROL_ARMS)
    )
    machine_id, target_cells = preflight_validate_run(
        manifest=dev_manifest,
        arms=target_arms,
        stock_binary=stock_binary,
        candidate_binary=candidate_binary,
        model_root=model_root,
        target_machine_id=target_machine_id,
        corpus_tokens_by_doc=corpus_tokens_by_doc,
        hardware_model_provider=hardware_model_provider,
        tokenizer=tokenizer,
        allow_synthetic_tokenizer=allow_synthetic_tokenizer,
        indexer_binary=indexer_binary,
        verify_artifacts=verify_artifacts,
        diagnostic=diagnostic,
        skip_process_preflight=skip_process_preflight,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_baseline_oracle_cache_dir = (
        baseline_oracle_cache_dir
        if baseline_oracle_cache_dir is not None
        else (out_dir / "_baseline_oracle_cache")
    )

    if indexer_probe is not None:
        gqa_probe = indexer_probe()
    else:
        idx_bin = indexer_binary or (
            candidate_binary.parent / "tests" / "dcbox-indexer"
        )
        gqa_probe = run_dcbox_score_gqa_probe(
            idx_bin, candidate_binary.parent / "splash.metallib"
        )

    dev_m_sha = dev_manifest["manifest_sha256"]
    sat_grid = dev_manifest.get("saturation_grid") or {}
    sat_ctxs = (
        tuple(sat_grid["contexts"])
        if isinstance(sat_grid.get("contexts"), list) and sat_grid["contexts"]
        else (str(sat_grid.get("context_id") or "128k"),)
    )
    arms_out: dict[str, Any] = {}
    tetrad_durations_by_ctx: dict[str, list[float]] = {}
    screenable_arms_count = sum(
        1 for aid in target_arms if ARM_CONFIGS[aid].is_screenable_candidate
    )
    total_planned_by_ctx: dict[str, int] = {}
    for ck in target_cells:
        _, ctx_id = parse_cell_key(ck)
        total_planned_by_ctx[ctx_id] = total_planned_by_ctx.get(ctx_id, 0) + (
            len(dev_manifest["cells"][ck]["workloads"]) * screenable_arms_count
        )
    completed_by_ctx: dict[str, int] = {}

    def _on_tetrad_wall(ctx_id: str, wall_s: float | None) -> None:
        if wall_s is not None:
            tetrad_durations_by_ctx.setdefault(ctx_id, []).append(wall_s)
        completed_by_ctx[ctx_id] = completed_by_ctx.get(ctx_id, 0) + 1

    def _checkpoint_dev() -> dict[str, Any]:
        remaining = {
            ctx: max(0, tot - completed_by_ctx.get(ctx, 0))
            for ctx, tot in total_planned_by_ctx.items()
        }
        payload = {
            "schema_version": 3,
            "dev_manifest_sha256": dev_m_sha,
            "machine_id": machine_id,
            "dcbox_score_gqa": gqa_probe,
            "timing_reforecast": compute_timing_reforecast(
                tetrad_durations_by_ctx, remaining
            ),
            "arms": arms_out,
        }
        atomic_write_json(out_dir / "dev_receipts.json", payload)
        atomic_write_json(out_dir / "dev_results.json", payload)
        return payload

    for arm_id in target_arms:
        arm_cfg = ARM_CONFIGS[arm_id]
        base_id = required_baseline_arm_id(arm_id)
        reused_tets_by_cell: dict[str, list[dict[str, Any]]] = {}
        reused_ora_by_cell: dict[str, dict[str, dict[str, Any]]] = {}
        reused_sat_by_case: dict[str, dict[str, Any]] = {}
        reuse_prov: dict[str, Any] = {}
        if reuse_dev_receipts is not None:
            (
                reused_tets_by_cell,
                reused_ora_by_cell,
                reused_sat_by_case,
                reuse_prov,
            ) = _extract_reusable_dev_receipts(
                reuse_dev_receipts,
                dev_manifest=dev_manifest,
                prior_manifest=reuse_dev_manifest,
                machine_id=machine_id,
                target_arm_id=arm_id,
                target_cells=target_cells,
                sat_ctxs=sat_ctxs,
                diagnostic=diagnostic,
            )
        try:
            cell_receipts: dict[str, Any] = {}
            for ck in target_cells:
                cell = dev_manifest["cells"][ck]
                workloads = cell["workloads"]
                acc_by_doc: dict[str, tuple[float, float]] = {}
                tets_serialized: list[dict[str, Any]] = []
                meta: dict[str, Any] = {}

                # Run ABBA timing tetrads ONLY on screenable candidate arms (skip non-candidate controls!).
                if arm_cfg.is_screenable_candidate:
                    timing_path = (
                        out_dir / f"dev_{arm_id}_{ck.replace(':', '_')}_timing.json"
                    )
                    merged_tets_by_wid: dict[str, dict[str, Any]] = {}
                    if ck in reused_tets_by_cell:
                        for rt in reused_tets_by_cell[ck]:
                            if isinstance(rt, dict) and rt.get("workload_id"):
                                merged_tets_by_wid[str(rt["workload_id"])] = rt
                    if resume and timing_path.is_file():
                        try:
                            prev_t = load_strict_json(timing_path)
                            if (
                                prev_t.get("manifest_sha256") == dev_m_sha
                                and prev_t.get("cand_arm_id") == arm_id
                                and prev_t.get("base_arm_id") == base_id
                                and isinstance(prev_t.get("tetrads"), list)
                            ):
                                for pt_rec in prev_t["tetrads"]:
                                    if isinstance(pt_rec, dict) and pt_rec.get(
                                        "workload_id"
                                    ):
                                        merged_tets_by_wid[
                                            str(pt_rec["workload_id"])
                                        ] = pt_rec
                        except Exception:
                            pass
                    existing_tets: list[dict[str, Any]] | None = (
                        list(merged_tets_by_wid.values())
                        if merged_tets_by_wid
                        else None
                    )
                    tetrads, meta = run_timing_cell_live(
                        cell_name=ck,
                        workloads=workloads,
                        stock_binary=stock_binary,
                        candidate_binary=candidate_binary,
                        model_root=model_root,
                        base_arm_id=base_id,
                        cand_arm_id=arm_id,
                        manifest=dev_manifest,
                        corpus_tokens_by_doc=corpus_tokens_by_doc,
                        runtime_factory=runtime_factory,
                        hardware_model_provider=lambda: machine_id,
                        probe_env=probe_env,
                        poll_interval_s=poll_interval_s,
                        min_raw_samples=1 if diagnostic else MIN_ENV_RAW_SAMPLES,
                        min_decode_samples=1 if diagnostic else MIN_ENV_DECODE_SAMPLES,
                        ledger_path=timing_path,
                        verify_artifacts=verify_artifacts,
                        diagnostic=diagnostic,
                        skip_process_preflight=skip_process_preflight,
                        existing_tetrads=existing_tets,
                        on_tetrad_wall_s=_on_tetrad_wall,
                        on_tetrad_checkpoint=_checkpoint_dev,
                    )
                    tets_serialized = [dataclasses.asdict(t) for t in tetrads]
                    for w_spec, tet in zip(workloads, tetrads, strict=True):
                        b_rates = [
                            r.acceptance_rate
                            for r in tet.base_runs
                            if r.acceptance_rate is not None
                        ]
                        c_rates = [
                            r.acceptance_rate
                            for r in tet.cand_runs
                            if r.acceptance_rate is not None
                        ]
                        if b_rates and c_rates:
                            acc_by_doc[str(w_spec["document_id"])] = (
                                statistics.fmean(b_rates),
                                statistics.fmean(c_rates),
                            )

                ora_path = out_dir / f"dev_{arm_id}_{ck.replace(':', '_')}_oracle.jsonl"
                existing_ora: dict[str, dict[str, Any]] = {}
                if ck in reused_ora_by_cell:
                    for r_did, r_od in reused_ora_by_cell[ck].items():
                        rec_copy = dict(r_od)
                        if r_did in acc_by_doc:
                            rec_copy["base_acceptance_rate"] = acc_by_doc[r_did][0]
                            rec_copy["cand_acceptance_rate"] = acc_by_doc[r_did][1]
                        existing_ora[r_did] = rec_copy
                if resume:
                    existing_ora.update(
                        _load_jsonl_records_by_key(ora_path, "document_id")
                    )
                ora_docs = run_oracle_cell_live(
                    cell_name=ck,
                    workloads=workloads,
                    stock_binary=stock_binary,
                    candidate_binary=candidate_binary,
                    model_root=model_root,
                    base_arm_id=base_id,
                    cand_arm_id=arm_id,
                    manifest=dev_manifest,
                    corpus_tokens_by_doc=corpus_tokens_by_doc,
                    positions_per_doc=(
                        2 if diagnostic else ORACLE_DEFAULT_POSITIONS_PER_DOC
                    ),
                    vocab_size=vocab_size,
                    acceptance_by_doc=acc_by_doc or None,
                    runtime_factory=runtime_factory,
                    verify_artifacts=verify_artifacts,
                    diagnostic=diagnostic,
                    skip_process_preflight=skip_process_preflight,
                    incremental_jsonl_path=ora_path,
                    baseline_cache_dir=effective_baseline_oracle_cache_dir,
                    reuse_dev_manifest=reuse_dev_manifest,
                    existing_records_by_doc=existing_ora or None,
                )
                cell_receipts[ck] = {
                    "meta": meta,
                    "timing_skipped_non_candidate": not arm_cfg.is_screenable_candidate,
                    "timing_tetrads": tets_serialized,
                    "oracle_docs": ora_docs,
                }

            sat_binary = stock_binary if arm_cfg.is_stock else candidate_binary
            sat_bid = (
                dev_manifest.get("stock_build_id")
                if arm_cfg.is_stock
                else dev_manifest.get("candidate_build_id")
            )
            sat_path = out_dir / f"dev_{arm_id}_saturation.jsonl"
            existing_sat: dict[str, dict[str, Any]] = dict(reused_sat_by_case)
            if resume:
                existing_sat.update(_load_jsonl_records_by_key(sat_path, "case_id"))
            sat_records = run_saturation_cell_live(
                arm_id=arm_id,
                binary=sat_binary,
                model_root=model_root,
                contexts=sat_ctxs,
                seed=int(dev_manifest["seed"]),
                manifest=dev_manifest,
                expected_build_id=sat_bid,
                runtime_factory=runtime_factory,
                tokenizer=tokenizer,
                allow_synthetic_tokenizer=allow_synthetic_tokenizer,
                verify_artifacts=verify_artifacts,
                diagnostic=diagnostic,
                skip_process_preflight=skip_process_preflight,
                max_items=2 if diagnostic else None,
                n_cold_values=(8,) if diagnostic else SATURATION_N_COLD,
                n_hot_values=(8,) if diagnostic else SATURATION_N_HOT,
                n_dense_values=(8,) if diagnostic else SATURATION_N_DENSE,
                vocab_size=vocab_size,
                incremental_jsonl_path=sat_path,
                existing_records_by_case=existing_sat or None,
                probe_env=probe_env,
            )
            arm_entry: dict[str, Any] = {
                "arm_status": "COMPLETE",
                "blocking_fault": False,
                "cells": cell_receipts,
                "saturation_records": sat_records,
            }
            if reuse_prov and any(reuse_prov.values()):
                arm_entry["reused_from"] = reuse_prov
            arms_out[arm_id] = arm_entry
        except (
            ConflictPreflightError,
            MonitorDrainError,
            ArtifactVerificationError,
            FileNotFoundError,
            json.JSONDecodeError,
        ) as err:
            # NEVER swallow environment/monitor/artifact/conflict faults into candidate-only failures!
            if isinstance(err, ConflictPreflightError):
                f_class = "conflict"
            elif isinstance(err, MonitorDrainError):
                f_class = "monitor"
            else:
                f_class = "artifact"
            arms_out[arm_id] = {
                "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                "blocking_fault": True,
                "fault_class": f_class,
                "failure_reasons": [f"{type(err).__name__}: {err}"],
            }
            _checkpoint_dev()
            raise
        except (RuntimeError, ValueError, TimeoutError, OSError) as err:
            if not arm_cfg.is_screenable_candidate:
                raise
            # Any untyped runtime/OS failure during Dev execution is marked blocking unless
            # proven to be candidate-only inside a quiet, baseline-healthy cell!
            arms_out[arm_id] = {
                "arm_status": "BLOCKING_DEV_EVIDENCE_FAULT",
                "blocking_fault": True,
                "fault_class": "incomplete",
                "failure_reasons": [f"{type(err).__name__}: {err}"],
            }
        _checkpoint_dev()

    return _checkpoint_dev()


def run_holdout_suite(
    *,
    holdout_manifest: dict[str, Any],
    dev_manifest: dict[str, Any],
    dev_receipts: dict[str, Any],
    dev_lock: dict[str, Any],
    stock_binary: Path,
    candidate_binary: Path,
    model_root: Path,
    out_dir: Path,
    ledger_dir: Path,
    target_machine_id: str | None = None,
    corpus_tokens_by_doc: dict[str, Sequence[int]] | None = None,
    coding_tasks: Sequence[dict[str, Any]] | None = None,
    capacity_1m_tokens: Sequence[int] | None = None,
    capacity_4x256k_vectors: Sequence[Sequence[int]] | None = None,
    serving_tree_root: Path | None = None,
    serving_model_id: str = "Muse-Glimmer-1.5-30B",
    serving_runner: Callable[[str, Path, Path], dict[str, Any]] | None = None,
    verifier_runner: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    swap_bytes_provider: Callable[[], int] | None = None,
    tokenizer: Any | None = None,
    allow_synthetic_tokenizer: bool = False,
    canonical_lock_root: Path | None = None,
    resume_reservation_id: str | None = None,
    runtime_factory: Callable[[Sequence[str], dict[str, str]], Any] | None = None,
    hardware_model_provider: Callable[[], str] | None = None,
    probe_env: Callable[[], EnvironmentSample] | None = None,
    verify_artifacts: bool = True,
    skip_process_preflight: bool = False,
    vocab_size: int = MUSE_VOCAB_SIZE,
    poll_interval_s: float = 0.25,
) -> dict[str, Any]:
    """Single-shot Holdout executor with canonical dual-write per-item ledger, bound output-dir recovery, & strict resume."""
    diagnostic = bool(holdout_manifest.get("diagnostic", False))
    if not verify_artifacts and not diagnostic:
        raise ArtifactVerificationError(
            "skipping artifact verification is forbidden outside --diagnostic mode"
        )
    selected_arm_id = verify_dev_lock(
        dev_lock,
        dev_manifest,
        dev_receipts,
        holdout_manifest,
        allow_diagnostic=diagnostic,
    )
    base_arm_id = required_baseline_arm_id(selected_arm_id)
    cand_bid = holdout_manifest.get("candidate_build_id")
    base_bid = holdout_manifest.get("stock_build_id")

    # Step 1: COMPLETE preflight BEFORE reserving ANY Holdout cell lock!
    machine_id, target_cells = preflight_validate_run(
        manifest=holdout_manifest,
        arms=(selected_arm_id,),
        stock_binary=stock_binary,
        candidate_binary=candidate_binary,
        model_root=model_root,
        target_machine_id=target_machine_id,
        corpus_tokens_by_doc=corpus_tokens_by_doc,
        dev_manifest=dev_manifest,
        dev_receipts=dev_receipts,
        dev_lock=dev_lock,
        hardware_model_provider=hardware_model_provider,
        tokenizer=tokenizer,
        allow_synthetic_tokenizer=allow_synthetic_tokenizer,
        serving_tree_root=serving_tree_root,
        verify_artifacts=verify_artifacts,
        diagnostic=diagnostic,
        skip_process_preflight=skip_process_preflight,
    )
    hold_m_sha = holdout_manifest["manifest_sha256"]
    lock_sha = dev_lock["lock_sha256"]
    run_res_id = holdout_run_reservation_id(
        holdout_manifest_sha256=hold_m_sha,
        dev_lock_sha256=lock_sha,
        machine_id=machine_id,
    )
    is_resume = resume_reservation_id is not None

    canon_root = (
        canonical_lock_root
        if canonical_lock_root is not None
        else CANONICAL_LOCK_DIR_DEFAULT
    )
    has_existing_run_res = any(
        holdout_reservation_path(
            canon_root,
            holdout_manifest_sha256=hold_m_sha,
            dev_lock_sha256=lock_sha,
            machine_id=machine_id,
            cell_id=ck,
        ).is_file()
        for ck in target_cells
    )

    # Step 1b (On Resume): validate canonical lock directory binding, checkpoint presence, &
    # EVERY canonical item_done receipt_sha256 BEFORE launching ANY subprocess!
    active_ledgers: dict[str, DualHoldoutLedger] = {}
    canonical_done: dict[tuple[str, str], dict[str, Any]] = {}
    canonical_blocked: dict[tuple[str, str], str] = {}
    prior_results: dict[str, Any] = {}
    results_path = out_dir / "holdout_results.json"

    if is_resume:
        resume_failure_reasons: list[str] = []
        for ck in target_cells:
            dual, cstate = _reserve_or_resume_holdout_cell(
                ledger_dir,
                out_dir=out_dir,
                holdout_manifest_sha256=hold_m_sha,
                dev_lock_sha256=lock_sha,
                machine_id=machine_id,
                cell_id=ck,
                arm_id=selected_arm_id,
                canonical_lock_root=canonical_lock_root,
                resume_reservation_id=resume_reservation_id,
                has_existing_run_reservation=has_existing_run_res,
            )
            active_ledgers[ck] = dual
            has_existing_run_res = True
            canonical_done.update(cstate["done"])
            if (
                cstate["stage_failures"]
                or cstate["failed"]
                or cstate["orphaned_starts"]
                or cstate["attempt_violations"]
            ):
                resume_failure_reasons.append(
                    f"{ck}(stage_failures={len(cstate['stage_failures'])}, "
                    f"item_failures={len(cstate['failed'])}, "
                    f"orphaned_starts={len(cstate['orphaned_starts'])})"
                )

        if results_path.is_file():
            loaded_prior = load_strict_json(results_path)
            if (
                loaded_prior.get("dev_lock_sha256") != lock_sha
                or loaded_prior.get("selected_arm_id") != selected_arm_id
                or loaded_prior.get("machine_id") != machine_id
                or (loaded_prior.get("manifest") or {}).get("manifest_sha256")
                != hold_m_sha
            ):
                raise HoldoutRecoveryMismatchError(
                    f"bound checkpoint {results_path} metadata disagrees with manifest/lock/arm"
                )
            prior_results = loaded_prior
        _verify_resume_receipts_against_canonical_ledger(
            canonical_done=canonical_done,
            out_dir=out_dir,
            prior_results=prior_results,
        )
        if resume_failure_reasons:
            raise HoldoutAlreadyConsumedError(
                f"cannot resume Holdout reservation {resume_reservation_id!r} after recorded permanent failure: "
                + "; ".join(resume_failure_reasons)
            )
        # Only after recovery checks pass, log the audited holdout_resume event!
        for ck, dual in active_ledgers.items():
            dual.append(
                {
                    "kind": "holdout_resume",
                    "resume_reservation_id": resume_reservation_id,
                    "cell_id": ck,
                    "resumed_at_unix_s": time.time(),
                }
            )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    timing_tetrads_by_cell: dict[str, list[dict[str, Any]]] = dict(
        prior_results.get("timing_tetrads_by_cell") or {}
    )
    oracle_docs_by_cell: dict[str, list[dict[str, Any]]] = dict(
        prior_results.get("oracle_docs_by_cell") or {}
    )
    needle_docs_by_cell: dict[str, list[dict[str, Any]]] = dict(
        prior_results.get("needle_docs_by_cell") or {}
    )
    holdout_ledger_receipts: dict[str, dict[str, Any]] = dict(
        prior_results.get("holdout_ledger_receipts") or {}
    )
    cell_meta: dict[str, Any] = dict(prior_results.get("cell_meta") or {})
    sat_records: list[dict[str, Any]] | None = prior_results.get("saturation_records")
    coding_receipts: list[dict[str, Any]] | None = prior_results.get(
        "coding_task_receipts"
    )
    capacity_receipts: dict[str, dict[str, Any]] = dict(
        prior_results.get("capacity_receipts") or {}
    )
    admission_probe: dict[str, Any] | None = prior_results.get("oracle_admission_probe")
    serving_receipts: dict[str, Any] | None = (
        dict(prior_results["serving_raw_receipts"])
        if isinstance(prior_results.get("serving_raw_receipts"), dict)
        else None
    )
    completed_stages: list[str] = list(prior_results.get("completed_stages") or [])

    # Permanently preserve any prior failed_error or canonical item failures/orphaned starts!
    preserved_failed_error: str | None = prior_results.get("failed_error")
    if canonical_blocked and not preserved_failed_error:
        preserved_failed_error = "interrupted/failed items preserved: " + "; ".join(
            f"{st}/{iid} ({why})"
            for (st, iid), why in sorted(canonical_blocked.items())[:5]
        )

    tetrad_durations_by_ctx: dict[str, list[float]] = {}
    total_planned_by_ctx: dict[str, int] = {}
    for ck in target_cells:
        _, ctx_id = parse_cell_key(ck)
        total_planned_by_ctx[ctx_id] = total_planned_by_ctx.get(ctx_id, 0) + len(
            holdout_manifest["cells"][ck]["workloads"]
        )
    completed_by_ctx: dict[str, int] = {}

    def _on_tetrad_wall(ctx_id: str, wall_s: float | None) -> None:
        if wall_s is not None:
            tetrad_durations_by_ctx.setdefault(ctx_id, []).append(wall_s)
        completed_by_ctx[ctx_id] = completed_by_ctx.get(ctx_id, 0) + 1

    current_stage = "init"

    def _refresh_ledger_receipt(ck: str, dual: DualHoldoutLedger) -> None:
        entries = dual.read_canonical_entries()
        attempt_count = sum(
            1 for e in entries if e.get("kind") != "holdout_reservation"
        )
        holdout_ledger_receipts[ck] = {
            "reservation_id": holdout_reservation_id(
                holdout_manifest_sha256=hold_m_sha,
                dev_lock_sha256=lock_sha,
                machine_id=machine_id,
                cell_id=ck,
            ),
            "run_reservation_id": run_res_id,
            "holdout_manifest_sha256": hold_m_sha,
            "dev_lock_sha256": lock_sha,
            "machine_id": machine_id,
            "cell_id": ck,
            "arm_id": selected_arm_id,
            "ledger_path": str(dual.mirror_path),
            "canonical_ledger_path": str(dual.canon_path),
            "ledger_entries": entries,
            "ledger_sha256": canonical_ledger_entries_sha256(entries),
            "attempt_count": attempt_count,
        }

    def _write_checkpoint(
        stage: str, *, failed_error: str | None = None, mark_completed: bool = True
    ) -> dict[str, Any]:
        for ck_k, dl in active_ledgers.items():
            _refresh_ledger_receipt(ck_k, dl)
        effective_err = failed_error or preserved_failed_error
        if failed_error is None and mark_completed and stage not in completed_stages:
            completed_stages.append(stage)
        remaining = {
            ctx: max(0, tot - completed_by_ctx.get(ctx, 0))
            for ctx, tot in total_planned_by_ctx.items()
        }
        bundle_payload: dict[str, Any] = {
            "schema_version": 3,
            "run_reservation_id": run_res_id,
            "stage": stage,
            "completed_stages": list(completed_stages),
            "failed_error": effective_err,
            "timing_reforecast": compute_timing_reforecast(
                tetrad_durations_by_ctx, remaining
            ),
            "manifest": holdout_manifest,
            "selected_arm_id": selected_arm_id,
            "baseline_arm_id": base_arm_id,
            "dev_lock_sha256": lock_sha,
            "machine_id": machine_id,
            "cell_meta": cell_meta,
            "holdout_ledger_receipts": holdout_ledger_receipts,
            "timing_tetrads_by_cell": timing_tetrads_by_cell,
            "oracle_docs_by_cell": oracle_docs_by_cell,
            "needle_docs_by_cell": needle_docs_by_cell,
            "saturation_records": sat_records,
            "coding_task_receipts": coding_receipts,
            "capacity_receipts": capacity_receipts or None,
            "serving_raw_receipts": serving_receipts,
            "oracle_admission_probe": admission_probe,
        }
        atomic_write_json(results_path, bundle_payload)
        atomic_write_json(out_dir / "holdout_bundle.json", bundle_payload)
        return bundle_payload

    def _blocked_for_stage(stage: str) -> set[str]:
        return {iid for (st, iid) in canonical_blocked if st == stage}

    baseline_oracle_cache_dir = out_dir / "_baseline_oracle_cache"

    try:
        # Step 2: Reserve (if not resumed) each target cell, immediately persist initial checkpoint,
        # and run ONLY unstarted items.
        for ck in target_cells:
            _, ctx_id = parse_cell_key(ck)
            cell = holdout_manifest["cells"][ck]
            current_stage = f"{ck}:reserve"
            if ck not in active_ledgers:
                dual, _ = _reserve_or_resume_holdout_cell(
                    ledger_dir,
                    out_dir=out_dir,
                    holdout_manifest_sha256=hold_m_sha,
                    dev_lock_sha256=lock_sha,
                    machine_id=machine_id,
                    cell_id=ck,
                    arm_id=selected_arm_id,
                    canonical_lock_root=canonical_lock_root,
                    resume_reservation_id=None,
                    has_existing_run_reservation=has_existing_run_res,
                )
                active_ledgers[ck] = dual
                has_existing_run_res = True
                # Immediately persist initial valid holdout_results.json right at reservation!
                _write_checkpoint("reserved", mark_completed=False)
            dual = active_ledgers[ck]
            workloads = cell["workloads"]

            current_stage = f"{ck}:timing"
            dual.append(
                {
                    "kind": "stage_start",
                    "stage": current_stage,
                    "ts_unix_s": time.time(),
                }
            )
            timing_path = out_dir / f"{ck.replace(':', '_')}_timing.json"
            existing_tets: list[dict[str, Any]] | None = None
            if is_resume:
                if timing_path.is_file():
                    prev_t = load_strict_json(timing_path)
                    if (
                        prev_t.get("manifest_sha256") == hold_m_sha
                        and prev_t.get("cand_arm_id") == selected_arm_id
                        and isinstance(prev_t.get("tetrads"), list)
                    ):
                        existing_tets = prev_t["tetrads"]
                elif ck in timing_tetrads_by_cell:
                    existing_tets = timing_tetrads_by_cell[ck]

            tetrads, meta = run_timing_cell_live(
                cell_name=ck,
                workloads=workloads,
                stock_binary=stock_binary,
                candidate_binary=candidate_binary,
                model_root=model_root,
                base_arm_id=base_arm_id,
                cand_arm_id=selected_arm_id,
                manifest=holdout_manifest,
                corpus_tokens_by_doc=corpus_tokens_by_doc,
                runtime_factory=runtime_factory,
                hardware_model_provider=lambda: machine_id,
                probe_env=probe_env,
                poll_interval_s=poll_interval_s,
                min_raw_samples=1 if diagnostic else MIN_ENV_RAW_SAMPLES,
                min_decode_samples=1 if diagnostic else MIN_ENV_DECODE_SAMPLES,
                ledger_path=timing_path,
                reserved_holdout_ledger=dual,
                verify_artifacts=verify_artifacts,
                diagnostic=diagnostic,
                skip_process_preflight=skip_process_preflight,
                existing_tetrads=existing_tets,
                blocked_workload_ids=_blocked_for_stage(current_stage),
                on_tetrad_wall_s=_on_tetrad_wall,
                on_tetrad_checkpoint=lambda st=current_stage: _write_checkpoint(
                    st, mark_completed=False
                ),
            )
            timing_tetrads_by_cell[ck] = [dataclasses.asdict(t) for t in tetrads]
            cell_meta[ck] = {
                **meta,
                "reserved_ledger_path": str(dual.mirror_path),
                "canonical_ledger_path": str(dual.canon_path),
            }
            dual.append(
                {"kind": "stage_done", "stage": current_stage, "ts_unix_s": time.time()}
            )
            _write_checkpoint(current_stage)

            acc_by_doc: dict[str, tuple[float, float]] = {}
            tets_by_wid = {t.workload_id: t for t in tetrads}
            for w_spec in workloads:
                tet = tets_by_wid.get(str(w_spec["workload_id"]))
                if tet is None:
                    continue
                b_rates = [
                    r.acceptance_rate
                    for r in tet.base_runs
                    if r.acceptance_rate is not None
                ]
                c_rates = [
                    r.acceptance_rate
                    for r in tet.cand_runs
                    if r.acceptance_rate is not None
                ]
                if b_rates and c_rates:
                    acc_by_doc[str(w_spec["document_id"])] = (
                        statistics.fmean(b_rates),
                        statistics.fmean(c_rates),
                    )

            current_stage = f"{ck}:oracle"
            dual.append(
                {
                    "kind": "stage_start",
                    "stage": current_stage,
                    "ts_unix_s": time.time(),
                }
            )
            ora_path = out_dir / f"{ck.replace(':', '_')}_oracle.jsonl"
            existing_ora = (
                _load_jsonl_records_by_key(ora_path, "document_id")
                if is_resume
                else None
            )
            ora_docs = run_oracle_cell_live(
                cell_name=ck,
                workloads=workloads,
                stock_binary=stock_binary,
                candidate_binary=candidate_binary,
                model_root=model_root,
                base_arm_id=base_arm_id,
                cand_arm_id=selected_arm_id,
                manifest=holdout_manifest,
                corpus_tokens_by_doc=corpus_tokens_by_doc,
                positions_per_doc=(
                    2 if diagnostic else ORACLE_DEFAULT_POSITIONS_PER_DOC
                ),
                vocab_size=vocab_size,
                acceptance_by_doc=acc_by_doc or None,
                runtime_factory=runtime_factory,
                verify_artifacts=verify_artifacts,
                diagnostic=diagnostic,
                skip_process_preflight=skip_process_preflight,
                incremental_jsonl_path=ora_path,
                baseline_cache_dir=baseline_oracle_cache_dir,
                existing_records_by_doc=existing_ora,
                dual_ledger=dual,
                blocked_doc_ids=_blocked_for_stage(current_stage),
            )
            oracle_docs_by_cell[ck] = ora_docs
            dual.append(
                {"kind": "stage_done", "stage": current_stage, "ts_unix_s": time.time()}
            )
            _write_checkpoint(current_stage)

            current_stage = f"{ck}:needle"
            dual.append(
                {
                    "kind": "stage_start",
                    "stage": current_stage,
                    "ts_unix_s": time.time(),
                }
            )
            ndl_path = out_dir / f"{ck.replace(':', '_')}_needle.jsonl"
            existing_ndl = (
                _load_jsonl_records_by_key(ndl_path, "document_id")
                if is_resume
                else None
            )
            ndl_docs = run_needle_cell_live(
                cell_name=ck,
                context_id=ctx_id,
                seed=int(holdout_manifest["seed"]) + 1_000,
                stock_binary=stock_binary,
                candidate_binary=candidate_binary,
                model_root=model_root,
                base_arm_id=base_arm_id,
                cand_arm_id=selected_arm_id,
                manifest=holdout_manifest,
                runtime_factory=runtime_factory,
                tokenizer=tokenizer,
                allow_synthetic_tokenizer=allow_synthetic_tokenizer,
                n_docs=2 if diagnostic else NEEDLE_DOCS_PER_CELL,
                queries_per_doc=NEEDLE_QUERIES_PER_DOC,
                vocab_size=vocab_size,
                verify_artifacts=verify_artifacts,
                diagnostic=diagnostic,
                skip_process_preflight=skip_process_preflight,
                incremental_jsonl_path=ndl_path,
                baseline_cache_path=out_dir
                / f"_baseline_needle_{ck.replace(':', '_')}.json",
                existing_docs_by_id=existing_ndl,
                dual_ledger=dual,
                blocked_doc_ids=_blocked_for_stage(current_stage),
            )
            needle_docs_by_cell[ck] = ndl_docs
            dual.append(
                {"kind": "stage_done", "stage": current_stage, "ts_unix_s": time.time()}
            )
            _write_checkpoint(current_stage)

        primary_dual = active_ledgers[target_cells[0]]

        # Step 3: Saturation (all planned contexts), Coding, Capacity (1M & 4x256K), Admission Probe & Per-Scenario Serving.
        current_stage = "saturation"
        primary_dual.append(
            {"kind": "stage_start", "stage": current_stage, "ts_unix_s": time.time()}
        )
        sat_grid = holdout_manifest.get("saturation_grid") or {}
        sat_ctxs = (
            tuple(sat_grid["contexts"])
            if isinstance(sat_grid.get("contexts"), list) and sat_grid["contexts"]
            else (str(sat_grid.get("context_id") or "128k"),)
        )
        sat_path = out_dir / "holdout_saturation.jsonl"
        existing_sat = (
            _load_jsonl_records_by_key(sat_path, "case_id") if is_resume else None
        )
        sat_records = run_saturation_cell_live(
            arm_id=selected_arm_id,
            binary=candidate_binary,
            model_root=model_root,
            contexts=sat_ctxs,
            seed=int(holdout_manifest["seed"]) + 2_000,
            manifest=holdout_manifest,
            expected_build_id=cand_bid,
            runtime_factory=runtime_factory,
            tokenizer=tokenizer,
            allow_synthetic_tokenizer=allow_synthetic_tokenizer,
            verify_artifacts=verify_artifacts,
            diagnostic=diagnostic,
            skip_process_preflight=skip_process_preflight,
            max_items=2 if diagnostic else None,
            n_cold_values=(8,) if diagnostic else SATURATION_N_COLD,
            n_hot_values=(8,) if diagnostic else SATURATION_N_HOT,
            n_dense_values=(8,) if diagnostic else SATURATION_N_DENSE,
            vocab_size=vocab_size,
            incremental_jsonl_path=sat_path,
            existing_records_by_case=existing_sat,
            dual_ledger=primary_dual,
            blocked_case_ids=_blocked_for_stage("saturation"),
            probe_env=probe_env,
        )
        primary_dual.append(
            {"kind": "stage_done", "stage": current_stage, "ts_unix_s": time.time()}
        )
        _write_checkpoint(current_stage)

        if coding_tasks is not None:
            current_stage = "coding"
            primary_dual.append(
                {
                    "kind": "stage_start",
                    "stage": current_stage,
                    "ts_unix_s": time.time(),
                }
            )
            coding_path = out_dir / "holdout_coding.jsonl"
            existing_coding = (
                _load_jsonl_records_by_key(coding_path, "task_id")
                if is_resume
                else None
            )
            coding_receipts = run_coding_guardrail_live(
                tasks=coding_tasks,
                stock_binary=stock_binary,
                candidate_binary=candidate_binary,
                model_root=model_root,
                base_arm_id=base_arm_id,
                cand_arm_id=selected_arm_id,
                manifest=holdout_manifest,
                runtime_factory=runtime_factory,
                tokenizer=tokenizer,
                allow_synthetic_tokenizer=allow_synthetic_tokenizer,
                verifier_runner=verifier_runner,
                vocab_size=vocab_size,
                verify_artifacts=verify_artifacts,
                diagnostic=diagnostic,
                skip_process_preflight=skip_process_preflight,
                incremental_jsonl_path=coding_path,
                baseline_cache_path=out_dir / "_baseline_coding.json",
                existing_tasks_by_id=existing_coding,
                dual_ledger=primary_dual,
                blocked_task_ids=_blocked_for_stage("coding"),
            )
            primary_dual.append(
                {"kind": "stage_done", "stage": current_stage, "ts_unix_s": time.time()}
            )
            _write_checkpoint(current_stage)

        if (
            capacity_1m_tokens is not None
            and ("capacity_1m", "1m") not in canonical_done
            and ("capacity_1m", "1m") not in canonical_blocked
        ):
            current_stage = "capacity_1m"
            if not skip_process_preflight:
                _assert_no_conflicting_splash_processes({os.getpid()})
            primary_dual.append(
                {
                    "kind": "item_start",
                    "stage": "capacity_1m",
                    "item_id": "1m",
                    "attempt_idx": 0,
                    "ts_unix_s": time.time(),
                }
            )
            try:
                cap_1m_rec = run_capacity_1m_live(
                    binary=candidate_binary,
                    model_root=model_root,
                    arm_id=selected_arm_id,
                    prompt_tokens=capacity_1m_tokens,
                    max_output_tokens=16 if diagnostic else 2_048,
                    manifest=holdout_manifest,
                    expected_build_id=cand_bid,
                    runtime_factory=runtime_factory,
                    probe_env=probe_env,
                    verify_artifacts=verify_artifacts,
                    diagnostic=diagnostic,
                    skip_process_preflight=skip_process_preflight,
                )
            except BaseException as exc:
                primary_dual.append(
                    {
                        "kind": "item_failure",
                        "stage": "capacity_1m",
                        "item_id": "1m",
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
                raise
            capacity_receipts["1m"] = cap_1m_rec
            primary_dual.append(
                {
                    "kind": "item_done",
                    "stage": "capacity_1m",
                    "item_id": "1m",
                    "attempt_idx": 0,
                    "receipt_sha256": canonical_receipt_sha256(cap_1m_rec),
                    "ts_unix_s": time.time(),
                }
            )
            _write_checkpoint(current_stage)

        if (
            capacity_4x256k_vectors is not None
            and ("capacity_4x256k", "4x256k") not in canonical_done
            and ("capacity_4x256k", "4x256k") not in canonical_blocked
        ):
            current_stage = "capacity_4x256k"
            if not skip_process_preflight:
                _assert_no_conflicting_splash_processes({os.getpid()})
            primary_dual.append(
                {
                    "kind": "item_start",
                    "stage": "capacity_4x256k",
                    "item_id": "4x256k",
                    "attempt_idx": 0,
                    "ts_unix_s": time.time(),
                }
            )
            try:
                cap_4x = run_concurrent_4x256k_live(
                    binary=candidate_binary,
                    model_root=model_root,
                    arm_id=selected_arm_id,
                    prompt_vectors=capacity_4x256k_vectors,
                    max_output_tokens=(
                        16 if diagnostic else CAPACITY_4X256K_OUTPUT_TOKENS
                    ),
                    manifest=holdout_manifest,
                    expected_build_id=cand_bid,
                    runtime_factory=runtime_factory,
                    probe_env=probe_env,
                    poll_interval_s=poll_interval_s,
                    verify_artifacts=verify_artifacts,
                    diagnostic=diagnostic,
                    skip_process_preflight=skip_process_preflight,
                )
                from server import protocol as wire
                from server import runtime as native_runtime

                try:
                    res_4x = run_concurrent_4x256k_live(
                        binary=stock_binary,
                        model_root=model_root,
                        arm_id=base_arm_id,
                        prompt_vectors=capacity_4x256k_vectors,
                        max_output_tokens=(
                            16 if diagnostic else CAPACITY_4X256K_OUTPUT_TOKENS
                        ),
                        manifest=holdout_manifest,
                        expected_build_id=base_bid,
                        runtime_factory=runtime_factory,
                        probe_env=probe_env,
                        poll_interval_s=poll_interval_s,
                        verify_artifacts=verify_artifacts,
                        diagnostic=diagnostic,
                        skip_process_preflight=skip_process_preflight,
                    )
                    cap_4x["resident_in_overlap_status_snapshot"] = res_4x.get(
                        "in_overlap_status_snapshot"
                    ) or res_4x.get("candidate_status_snapshot")
                except native_runtime.EngineStartFailed as err:
                    ev = err.event
                    is_mem = ev.bound in (
                        wire.ShortfallBound.DEVICE_MEMORY,
                        wire.ShortfallBound.MAX_MEMORY,
                    )
                    cap_4x["resident_memory_governor_refusal"] = bool(is_mem)
                    cap_4x["resident_whole_engine_required_bytes"] = int(
                        ev.required_bytes
                    )
                    cap_4x["resident_budget_bytes"] = int(ev.budget_bytes)
                    cap_4x["resident_kv_only_verified"] = False
                    cap_4x["resident_build_id_observed"] = base_bid
            except BaseException as exc:
                primary_dual.append(
                    {
                        "kind": "item_failure",
                        "stage": "capacity_4x256k",
                        "item_id": "4x256k",
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
                raise
            capacity_receipts["4x256k"] = cap_4x
            primary_dual.append(
                {
                    "kind": "item_done",
                    "stage": "capacity_4x256k",
                    "item_id": "4x256k",
                    "attempt_idx": 0,
                    "receipt_sha256": canonical_receipt_sha256(cap_4x),
                    "ts_unix_s": time.time(),
                }
            )
            _write_checkpoint(current_stage)

        if ("oracle_admission_probe", "probe") not in canonical_done and (
            "oracle_admission_probe",
            "probe",
        ) not in canonical_blocked:
            current_stage = "oracle_admission_probe"
            if not skip_process_preflight:
                _assert_no_conflicting_splash_processes({os.getpid()})
            primary_dual.append(
                {
                    "kind": "item_start",
                    "stage": "oracle_admission_probe",
                    "item_id": "probe",
                    "attempt_idx": 0,
                    "ts_unix_s": time.time(),
                }
            )
            try:
                admission_probe = run_oracle_admission_probe_live(
                    machine_id=machine_id,
                    stock_binary=stock_binary,
                    model_root=model_root,
                    base_arm_id=base_arm_id,
                    expected_build_id=base_bid,
                    runtime_factory=runtime_factory,
                    swap_bytes_provider=swap_bytes_provider,
                    skip_process_preflight=skip_process_preflight,
                )
            except BaseException as exc:
                primary_dual.append(
                    {
                        "kind": "item_failure",
                        "stage": "oracle_admission_probe",
                        "item_id": "probe",
                        "attempt_idx": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                        "ts_unix_s": time.time(),
                    }
                )
                raise
            primary_dual.append(
                {
                    "kind": "item_done",
                    "stage": "oracle_admission_probe",
                    "item_id": "probe",
                    "attempt_idx": 0,
                    "receipt_sha256": canonical_receipt_sha256(admission_probe),
                    "ts_unix_s": time.time(),
                }
            )
            _write_checkpoint(current_stage)

        if serving_runner is not None or serving_tree_root is not None:
            current_stage = "serving"
            blocked_scens = {
                scen
                for scen in REQUIRED_SERVING_SCENARIOS
                if (f"serving:{scen}", scen) in canonical_blocked
            }
            if serving_receipts is None:
                serving_receipts = {}

            def _on_scen_done(scen: str, srec: dict[str, Any]) -> None:
                assert serving_receipts is not None
                serving_receipts[scen] = srec
                _write_checkpoint(f"serving:{scen}")

            serving_receipts = run_serving_gates_live(
                tree_root=serving_tree_root or Path(__file__).resolve().parents[2],
                candidate_binary=candidate_binary,
                model_root=model_root,
                model_id=serving_model_id,
                arm_id=selected_arm_id,
                machine_id=machine_id,
                out_dir=out_dir / "serving",
                serving_runner=serving_runner,
                existing_receipts=serving_receipts,
                blocked_scenarios=blocked_scens,
                dual_ledger=primary_dual,
                on_scenario_done=_on_scen_done,
                skip_process_preflight=skip_process_preflight,
            )
            _write_checkpoint("serving")

        primary_dual.append(
            {"kind": "finalize", "stage": "complete", "ts_unix_s": time.time()}
        )
        return _write_checkpoint("complete")
    except BaseException as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        exc_type = type(exc).__name__
        if isinstance(exc, KeyboardInterrupt):
            pause_reason: str | None = "operator_interrupt"
        elif isinstance(exc, ConflictPreflightError):
            pause_reason = "prelaunch_process_conflict"
        else:
            pause_reason = None

        # Strict 2-reason whitelist for stage_paused_clean: ONLY KeyboardInterrupt or
        # pre-launch ConflictPreflightError when canonical ledger has 0 failures/orphans.
        # Every other exception (EngineUnhealthy, RuntimeError, TimeoutError, etc.) logs stage_failure!
        has_mid_item_fault = False
        for dl in active_ledgers.values():
            try:
                st_now = scan_canonical_ledger_state(dl.read_canonical_entries())
                if (
                    st_now["failed"]
                    or st_now["orphaned_starts"]
                    or st_now["attempt_violations"]
                    or st_now["stage_failures"]
                ):
                    has_mid_item_fault = True
                    break
            except Exception:
                has_mid_item_fault = True
                break
        is_clean_pause = (
            not has_mid_item_fault
            and (pause_reason, exc_type) in ALLOWED_CLEAN_PAUSE_PAIRS
        )
        event_kind = "stage_paused_clean" if is_clean_pause else "stage_failure"
        for dl in active_ledgers.values():
            try:
                entry_ev: dict[str, Any] = {
                    "kind": event_kind,
                    "stage": current_stage,
                    "exception_type": exc_type,
                    "error": err_msg,
                    "ts_unix_s": time.time(),
                }
                if is_clean_pause and pause_reason is not None:
                    entry_ev["pause_reason"] = pause_reason
                dl.append(entry_ev)
            except Exception:
                pass
        if active_ledgers:
            if is_clean_pause:
                _write_checkpoint(
                    f"{current_stage}:paused_clean",
                    failed_error=None,
                    mark_completed=False,
                )
            else:
                _write_checkpoint(current_stage, failed_error=err_msg)
        raise


# ---------------------------------------------------------------------------
# End-to-end CLI entrypoint: plan, run-dev, evaluate-dev, run-holdout, evaluate-holdout
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track-2 Muse-Glimmer-1.5-30B DC-Box (R=0) benchmark suite"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser(
        "plan",
        help="Write SHA-256-pinned dev or holdout manifest with mandatory artifact & asset pins",
    )
    p_plan.add_argument("--split", choices=("dev", "holdout"), required=True)
    p_plan.add_argument("--machines", nargs="+", default=list(DEFAULT_FLEET_MACHINES))
    p_plan.add_argument("--contexts", nargs="+", default=list(CONFIRMATORY_CONTEXT_IDS))
    p_plan.add_argument("--seed", type=int, default=20260420)
    p_plan.add_argument("--corpus-jsonl", type=Path, default=None)
    p_plan.add_argument("--workloads-per-cell", type=int, default=None)
    p_plan.add_argument("--stock-binary", type=Path, default=None)
    p_plan.add_argument("--candidate-binary", type=Path, default=None)
    p_plan.add_argument("--indexer-binary", type=Path, default=None)
    p_plan.add_argument("--model-root", type=Path, default=None)
    p_plan.add_argument("--machine-id", type=str, default=None)
    p_plan.add_argument("--planned-arms", nargs="+", default=None)
    p_plan.add_argument("--dev-manifest", type=Path, default=None)
    p_plan.add_argument("--coding-tasks", type=Path, default=None)
    p_plan.add_argument("--capacity-1m", type=Path, default=None)
    p_plan.add_argument("--capacity-4x256k", type=Path, default=None)
    p_plan.add_argument("--serving-tree", type=Path, default=None)
    p_plan.add_argument("--saturation-context", type=str, default="128k")
    p_plan.add_argument("--saturation-contexts", nargs="+", default=None)
    p_plan.add_argument("--include-512k-oracle", action="store_true")
    p_plan.add_argument("--diagnostic", action="store_true")
    p_plan.add_argument("--out", type=Path, required=True)

    p_rdev = sub.add_parser(
        "run-dev", help="Execute Dev screening suite into raw receipts"
    )
    p_rdev.add_argument("--dev-manifest", type=Path, required=True)
    p_rdev.add_argument("--stock-binary", type=Path, required=True)
    p_rdev.add_argument("--candidate-binary", type=Path, required=True)
    p_rdev.add_argument("--model-root", type=Path, required=True)
    p_rdev.add_argument("--machine-id", type=str, default=None)
    p_rdev.add_argument("--indexer-binary", type=Path, default=None)
    p_rdev.add_argument("--corpus-jsonl", type=Path, default=None)
    p_rdev.add_argument("--arms", nargs="+", default=None)
    p_rdev.add_argument("--out-dir", type=Path, required=True)
    p_rdev.add_argument("--resume", action="store_true")
    p_rdev.add_argument("--baseline-oracle-cache-dir", type=Path, default=None)
    p_rdev.add_argument("--reuse-dev-receipts", type=Path, default=None)
    p_rdev.add_argument("--reuse-dev-manifest", type=Path, default=None)
    p_rdev.add_argument("--allow-synthetic-tokenizer", action="store_true")
    p_rdev.add_argument("--skip-artifact-verify", action="store_true")
    p_rdev.add_argument("--diagnostic", action="store_true")

    p_edev = sub.add_parser(
        "evaluate-dev", help="Validate Dev receipts & write cryptographic dev_lock.json"
    )
    p_edev.add_argument("--dev-manifest", type=Path, required=True)
    p_edev.add_argument("--dev-receipts", type=Path, required=True)
    p_edev.add_argument("--holdout-manifest", type=Path, required=True)
    p_edev.add_argument("--out", type=Path, required=True)

    p_rhold = sub.add_parser(
        "run-holdout",
        help="Execute single-shot Holdout confirmation bound to verified dev_lock.json",
    )
    p_rhold.add_argument("--holdout-manifest", type=Path, required=True)
    p_rhold.add_argument("--dev-manifest", type=Path, required=True)
    p_rhold.add_argument("--dev-receipts", type=Path, required=True)
    p_rhold.add_argument("--dev-lock", type=Path, required=True)
    p_rhold.add_argument("--stock-binary", type=Path, required=True)
    p_rhold.add_argument("--candidate-binary", type=Path, required=True)
    p_rhold.add_argument("--model-root", type=Path, required=True)
    p_rhold.add_argument("--machine-id", type=str, default=None)
    p_rhold.add_argument("--corpus-jsonl", type=Path, default=None)
    p_rhold.add_argument("--coding-tasks", type=Path, default=None)
    p_rhold.add_argument("--capacity-1m", type=Path, default=None)
    p_rhold.add_argument("--capacity-4x256k", type=Path, default=None)
    p_rhold.add_argument("--serving-tree", type=Path, default=None)
    p_rhold.add_argument("--serving-model", type=str, default="Muse-Glimmer-1.5-30B")
    p_rhold.add_argument("--out-dir", type=Path, required=True)
    p_rhold.add_argument("--ledger-dir", type=Path, required=True)
    p_rhold.add_argument("--resume-reservation", type=str, default=None)
    p_rhold.add_argument("--allow-synthetic-tokenizer", action="store_true")
    p_rhold.add_argument("--skip-artifact-verify", action="store_true")
    p_rhold.add_argument("--diagnostic", action="store_true")

    p_ehold = sub.add_parser(
        "evaluate-holdout",
        help="Recompute Holdout verdict strictly from raw bound receipts",
    )
    p_ehold.add_argument("--bundle", type=Path, required=True)
    p_ehold.add_argument("--dev-manifest", type=Path, required=True)
    p_ehold.add_argument("--dev-receipts", type=Path, required=True)
    p_ehold.add_argument("--dev-lock", type=Path, required=True)
    p_ehold.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "plan":
        corpus_by_ctx: dict[str, Sequence[RealCorpusDocument]] | None = None
        source = "synthetic_seed" if args.corpus_jsonl is None else "real_corpus"
        is_diag = bool(args.diagnostic or (source != "real_corpus"))
        if args.corpus_jsonl is not None:
            load_ctxs = list(args.contexts)
            if args.include_512k_oracle and "512k" not in load_ctxs:
                load_ctxs.append("512k")
            corpus_by_ctx = {
                ctx: load_real_corpus_jsonl(args.corpus_jsonl, expected_context_id=ctx)
                for ctx in load_ctxs
            }
        dev_sha = None
        dev_m = None
        if args.dev_manifest is not None:
            dev_m = load_strict_json(args.dev_manifest)
            dev_sha = dev_m.get("manifest_sha256")
        if args.planned_arms is not None:
            raw_planned = tuple(args.planned_arms)
        elif args.split == "dev":
            raw_planned = (*SCREENABLE_DEV_ARMS, *SHUFFLED_CONTROL_ARMS)
        elif dev_m is not None and isinstance(dev_m.get("planned_arms"), list):
            dev_cands = tuple(
                aid
                for aid in dev_m["planned_arms"]
                if aid in ARM_CONFIGS and ARM_CONFIGS[aid].is_screenable_candidate
            )
            raw_planned = dev_cands or tuple(SCREENABLE_DEV_ARMS)
        else:
            raw_planned = tuple(SCREENABLE_DEV_ARMS)
        planned_arms = expand_planned_arms_with_baselines(raw_planned)
        if args.split == "holdout" and not is_diag and dev_m is not None:
            dev_cands_req = [
                aid
                for aid in (dev_m.get("planned_arms") or ())
                if aid in ARM_CONFIGS and ARM_CONFIGS[aid].is_screenable_candidate
            ]
            missing_in_holdout = [
                aid for aid in dev_cands_req if aid not in planned_arms
            ]
            if missing_in_holdout:
                raise SystemExit(
                    "confirmatory Holdout plan must pin every planned Dev candidate arm in arm_artifacts; "
                    f"missing from Holdout planned_arms: {missing_in_holdout}"
                )
        arm_artifacts: dict[str, dict[str, Any]] | None = None
        if (
            args.stock_binary is not None
            and args.candidate_binary is not None
            and args.model_root is not None
        ):
            machine = args.machine_id or detect_hardware_model()
            stock_dig = compute_arm_artifact_digests(
                args.stock_binary, args.model_root, machine_id=machine
            )
            cand_dig = compute_arm_artifact_digests(
                args.candidate_binary, args.model_root, machine_id=machine
            )
            arm_artifacts = {
                aid: dict(stock_dig if ARM_CONFIGS[aid].is_stock else cand_dig)
                for aid in planned_arms
            }
        indexer_sha: str | None = None
        idx_bin = args.indexer_binary or (
            args.candidate_binary.parent / "tests" / "dcbox-indexer"
            if args.candidate_binary is not None
            else None
        )
        if idx_bin is not None and idx_bin.is_file():
            indexer_sha = sha256_file(idx_bin)
        if args.split == "dev" and not is_diag and indexer_sha is None:
            raise SystemExit(
                "confirmatory Dev plan requires --indexer-binary pointing to an existing dcbox-indexer binary"
            )

        cap_1m_path = args.capacity_1m
        cap_4x_path = args.capacity_4x256k
        serving_tree = args.serving_tree
        coding_tasks_path = args.coding_tasks
        forbidden_fps = _collect_manifest_first_pages(dev_m)
        if corpus_by_ctx is not None:
            for docs in corpus_by_ctx.values():
                for d in docs:
                    if len(d.tokens) >= KV_PAGE_TOKENS:
                        forbidden_fps.add(tokens_sha256(d.tokens[:KV_PAGE_TOKENS]))

        if coding_tasks_path is not None and coding_tasks_path.is_file():
            raw_ct = load_strict_json(coding_tasks_path)
            ct_list = (
                raw_ct["tasks"]
                if isinstance(raw_ct, dict) and "tasks" in raw_ct
                else raw_ct
            )
            if (
                isinstance(ct_list, list)
                and args.model_root is not None
                and any(
                    isinstance(t, dict)
                    and not isinstance(t.get("prompt_tokens"), list)
                    and not isinstance(t.get("tokens"), list)
                    and isinstance(t.get("prompt_text"), str)
                    for t in ct_list
                )
            ):
                plan_tok = AssemblyTextTokenizer(
                    args.model_root, allow_synthetic_tokenizer=is_diag
                )
                frozen_tasks: list[dict[str, Any]] = []
                for t in ct_list:
                    if not isinstance(t, dict):
                        frozen_tasks.append(t)
                        continue
                    t_copy = dict(t)
                    if not isinstance(
                        t_copy.get("prompt_tokens"), list
                    ) and not isinstance(t_copy.get("tokens"), list):
                        ptoks = plan_tok.encode(str(t_copy.get("prompt_text", "")))
                        t_copy["prompt_tokens"] = ptoks
                        t_copy["prompt_token_count"] = len(ptoks)
                    frozen_tasks.append(t_copy)
                frozen_ct_path = (
                    args.out.resolve().parent
                    / f"{args.out.stem}_assets"
                    / "coding_tasks_frozen.json"
                )
                atomic_write_json(frozen_ct_path, {"tasks": frozen_tasks})
                coding_tasks_path = frozen_ct_path

        if args.split == "holdout" and not is_diag:
            if coding_tasks_path is None:
                raise SystemExit(
                    "confirmatory Holdout plan requires --coding-tasks (24 unique valid tasks)"
                )
            if serving_tree is None:
                serving_tree = Path(__file__).resolve().parents[2]
            if cap_1m_path is None or cap_4x_path is None:
                gen_1m, gen_4x = generate_pinned_capacity_assets(
                    args.out.resolve().parent / f"{args.out.stem}_assets",
                    seed=args.seed,
                    forbidden_first_pages=forbidden_fps,
                    diagnostic=False,
                )
                cap_1m_path = cap_1m_path or gen_1m
                cap_4x_path = cap_4x_path or gen_4x

        holdout_assets = compute_holdout_asset_pins(
            coding_tasks_path=coding_tasks_path,
            capacity_1m_path=cap_1m_path,
            capacity_4x256k_path=cap_4x_path,
            serving_tree_root=serving_tree,
            forbidden_first_pages=forbidden_fps,
            diagnostic=is_diag,
        )
        manifest = build_frozen_split_manifest(
            split=args.split,
            machines=args.machines,
            contexts=args.contexts,
            seed=args.seed,
            workload_source=source,
            corpus_by_context=corpus_by_ctx,
            workloads_per_cell=args.workloads_per_cell,
            arm_artifacts=arm_artifacts,
            planned_arms=planned_arms,
            dev_manifest_sha256=dev_sha,
            include_512k_oracle=args.include_512k_oracle,
            diagnostic=is_diag,
            holdout_assets=holdout_assets,
            saturation_context_id=args.saturation_context,
            saturation_contexts=args.saturation_contexts,
            dcbox_indexer_binary_sha256=indexer_sha,
        )
        if dev_m is not None and args.split == "holdout":
            errs = validate_disjoint_manifests(dev_m, manifest)
            if errs:
                raise SystemExit("disjoint validation failed: " + "; ".join(errs))
        atomic_write_json(args.out, manifest)
        print(f"wrote {args.out} (manifest_sha256={manifest['manifest_sha256']})")
        return 0

    if args.cmd == "run-dev":
        dev_m = load_strict_json(args.dev_manifest)
        if args.skip_artifact_verify and not (
            args.diagnostic or dev_m.get("diagnostic")
        ):
            raise SystemExit(
                "--skip-artifact-verify is forbidden outside --diagnostic mode"
            )
        corpus_map: dict[str, Sequence[int]] | None = None
        if args.corpus_jsonl is not None:
            docs = load_real_corpus_jsonl(args.corpus_jsonl)
            corpus_map = {d.document_id: d.tokens for d in docs}
        reuse_receipts = (
            load_strict_json(args.reuse_dev_receipts)
            if args.reuse_dev_receipts is not None
            else None
        )
        reuse_manifest = (
            load_strict_json(args.reuse_dev_manifest)
            if args.reuse_dev_manifest is not None
            else None
        )
        if reuse_receipts is not None and reuse_manifest is None:
            raise SystemExit(
                "--reuse-dev-receipts requires --reuse-dev-manifest for cryptographic artifact pin verification"
            )
        run_dev_suite(
            dev_manifest=dev_m,
            stock_binary=args.stock_binary,
            candidate_binary=args.candidate_binary,
            model_root=args.model_root,
            out_dir=args.out_dir,
            target_machine_id=args.machine_id,
            corpus_tokens_by_doc=corpus_map,
            arms=args.arms,
            indexer_binary=args.indexer_binary,
            allow_synthetic_tokenizer=args.allow_synthetic_tokenizer,
            verify_artifacts=not args.skip_artifact_verify,
            resume=args.resume,
            baseline_oracle_cache_dir=args.baseline_oracle_cache_dir,
            reuse_dev_receipts=reuse_receipts,
            reuse_dev_manifest=reuse_manifest,
        )
        return 0

    if args.cmd == "evaluate-dev":
        dev_m = load_strict_json(args.dev_manifest)
        dev_r = load_strict_json(args.dev_receipts)
        hold_m = load_strict_json(args.holdout_manifest)
        lock = evaluate_dev_screening(
            dev_m,
            dev_r,
            holdout_manifest_sha256=hold_m["manifest_sha256"],
            holdout_manifest=hold_m,
        )
        atomic_write_json(args.out, lock)
        print(
            json.dumps(
                {
                    "selected_arm_id": lock["selected_arm_id"],
                    "lock_sha256": lock["lock_sha256"],
                },
                indent=2,
            )
        )
        return 0 if lock["selected_arm_id"] is not None else 1

    if args.cmd == "run-holdout":
        hold_m = load_strict_json(args.holdout_manifest)
        dev_m = load_strict_json(args.dev_manifest)
        dev_r = load_strict_json(args.dev_receipts)
        lock = load_strict_json(args.dev_lock)
        is_diag = bool(args.diagnostic or hold_m.get("diagnostic"))
        if args.skip_artifact_verify and not is_diag:
            raise SystemExit(
                "--skip-artifact-verify is forbidden outside --diagnostic mode"
            )
        corpus_map = None
        if args.corpus_jsonl is not None:
            docs = load_real_corpus_jsonl(args.corpus_jsonl)
            corpus_map = {d.document_id: d.tokens for d in docs}
        assets = load_pinned_holdout_assets(
            hold_m,
            coding_tasks_path=args.coding_tasks,
            capacity_1m_path=args.capacity_1m,
            capacity_4x256k_path=args.capacity_4x256k,
            serving_tree_root=args.serving_tree,
            dev_manifest=dev_m,
            require_complete=not is_diag,
        )
        serving_tree = assets["serving_tree_root"]
        if serving_tree is None and not is_diag:
            serving_tree = Path(__file__).resolve().parents[2]
        run_holdout_suite(
            holdout_manifest=hold_m,
            dev_manifest=dev_m,
            dev_receipts=dev_r,
            dev_lock=lock,
            stock_binary=args.stock_binary,
            candidate_binary=args.candidate_binary,
            model_root=args.model_root,
            out_dir=args.out_dir,
            ledger_dir=args.ledger_dir,
            target_machine_id=args.machine_id,
            corpus_tokens_by_doc=corpus_map,
            coding_tasks=assets["coding_tasks"],
            capacity_1m_tokens=assets["capacity_1m_tokens"],
            capacity_4x256k_vectors=assets["capacity_4x256k_vectors"],
            serving_tree_root=serving_tree,
            serving_model_id=args.serving_model,
            resume_reservation_id=args.resume_reservation,
            allow_synthetic_tokenizer=args.allow_synthetic_tokenizer,
            verify_artifacts=not args.skip_artifact_verify,
        )
        return 0

    if args.cmd == "evaluate-holdout":
        bundle = load_strict_json(args.bundle)
        dev_m = load_strict_json(args.dev_manifest)
        dev_r = load_strict_json(args.dev_receipts)
        lock = load_strict_json(args.dev_lock)
        result = evaluate_track2_holdout(
            manifest=bundle["manifest"],
            timing_tetrads_by_cell=bundle.get("timing_tetrads_by_cell", {}),
            oracle_docs_by_cell=bundle.get("oracle_docs_by_cell", {}),
            needle_docs_by_cell=bundle.get("needle_docs_by_cell", {}),
            coding_task_receipts=bundle.get("coding_task_receipts"),
            capacity_receipts=bundle.get("capacity_receipts"),
            serving_raw_receipts=bundle.get("serving_raw_receipts"),
            saturation_records=bundle.get("saturation_records"),
            oracle_admission_probe=bundle.get("oracle_admission_probe"),
            holdout_ledger_receipts=bundle.get("holdout_ledger_receipts"),
            dev_lock=lock,
            dev_manifest=dev_m,
            dev_receipts=dev_r,
        )
        if args.out is not None:
            atomic_write_json(args.out, result)
        print(json.dumps({"verdict": result["verdict"]}, indent=2))
        return 0 if result["verdict"] == "PROMOTE" else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
