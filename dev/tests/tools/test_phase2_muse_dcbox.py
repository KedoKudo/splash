"""Unit and MultiplexedRuntime FakeFactory tests for dev/benchmarks/phase2_muse_dcbox.py."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from dev.benchmarks import phase2_muse_dcbox as p2
from dev.tests import native_peer
from server import protocol as wire
from server import runtime as native_runtime

STOCK_BID = p2.STOCK_9B9C018A_BUILD_ID
CAND_BID = p2.CANDIDATE_PHASE2B_BUILD_ID


def _decode_micros_for(tps: float, completion: int, first_emit: int) -> int:
    return int(round((completion - first_emit) / tps * 1_000_000.0))


def _resident_sample(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    verify_p99_ms: float = 12.0,
    tokens_sha: str = "",
    build_id: str = STOCK_BID,
    drafted: int = 200,
    accepted: int = 150,
    metal_gib: float = 24.0,
) -> p2.RunSample:
    dec_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p2.compute_pure_decode_tps(completion_tokens, first_emit_tokens, dec_us)
    return p2.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        verify_p99_ms=verify_p99_ms,
        emit_gap_p99_ms=verify_p99_ms,
        prefill_micros=500_000,
        decode_micros=dec_us,
        wall_micros=500_000 + dec_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        drafted_tokens=drafted,
        accepted_draft_tokens=accepted,
        draft_cycles=50,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=1_000,
        engine_done_ns=2_000,
        engine_lane=0,
        finish_reason="length",
        bounded=False,
        metal_gib=metal_gib,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed="int8",
    )


def _dcbox_sample(
    tps: float,
    *,
    prompt_tokens: int = 129_024,
    completion_tokens: int = 2_048,
    first_emit_tokens: int = 4,
    verify_p99_ms: float = 13.0,
    tokens_sha: str = "",
    build_id: str = CAND_BID,
    mode: str = "union",
    far_boxes: int = 128,
    drafted: int = 200,
    accepted: int = 149,
    metal_gib: float = 21.0,
) -> p2.RunSample:
    dec_us = _decode_micros_for(tps, completion_tokens, first_emit_tokens)
    exact_tps = p2.compute_pure_decode_tps(completion_tokens, first_emit_tokens, dec_us)
    return p2.RunSample(
        ok=True,
        tokens_per_second=exact_tps,
        verify_p99_ms=verify_p99_ms,
        emit_gap_p99_ms=verify_p99_ms,
        prefill_micros=500_000,
        decode_micros=dec_us,
        wall_micros=500_000 + dec_us,
        prompt_tokens_actual=prompt_tokens,
        completion_tokens_actual=completion_tokens,
        first_emit_tokens=first_emit_tokens,
        drafted_tokens=drafted,
        accepted_draft_tokens=accepted,
        draft_cycles=50,
        workload_tokens_sha256=tokens_sha,
        engine_start_ns=1_000,
        engine_done_ns=2_000,
        engine_lane=0,
        finish_reason="length",
        bounded=False,
        spill_read_delta=48,
        spill_read_bytes_delta=101_376,
        spill_hits_delta=128,
        spill_read_failures_delta=0,
        spilled_pages=512,
        index_pages=512,
        write_through_pages_delta=512,
        spill_requests_delta=1,
        converted_requests_delta=0,
        dense_pages_observed=p2.DCBOX_DENSE_PAGES,
        dcbox_mode_observed=mode,
        dcbox_far_boxes_observed=far_boxes,
        dcbox_mandatory_overflows_delta=0,
        metal_gib=metal_gib,
        embedded_build_id_observed=build_id,
        runtime_build_id_observed=build_id,
        verify_rows_observed="all",
        kv_format_observed="int8",
        slot_bytes_observed=p2.MUSE_SLOT_BYTES_V2[("int8", 16)],
    )


def _quiet_slot_windows(
    order: str, *, logical_cpus: int = 14, raw_ps: float = 4.0, n_samples: int = 3
) -> tuple[dict[str, Any], ...]:
    windows: list[dict[str, Any]] = []
    for slot_idx, arm_letter in enumerate(order):
        samples = [
            p2.EnvironmentSample(
                thermal_ok=True,
                thermal_reason="nominal",
                foreign_cpu_percent=raw_ps,
                cpu_ok=True,
                logical_cpus=logical_cpus,
                machine_cpu_percent=raw_ps / float(logical_cpus),
            )
            for _ in range(n_samples)
        ]
        summary = p2.summarize_environment_window(
            samples,
            decode_start_index=1,
            logical_cpus=logical_cpus,
            require_decode_samples=True,
            min_decode_samples=2,
        )
        summary["slot"] = slot_idx
        summary["arm_letter"] = arm_letter
        windows.append(summary)
    return tuple(windows)


def _make_tetrads(
    n: int,
    base_tps: float,
    cand_tps: float,
    *,
    base_verify_ms: float = 12.0,
    cand_verify_ms: float = 13.0,
    jitter: float = 0.004,
) -> list[p2.TetradResult]:
    out: list[p2.TetradResult] = []
    orders = p2.plan_tetrad_orders(n, 777)
    for i in range(n):
        j = 1.0 + ((i % 5) - 2) * jitter
        b0 = _resident_sample(base_tps * j, verify_p99_ms=base_verify_ms * j)
        b1 = _resident_sample(base_tps / j, verify_p99_ms=base_verify_ms / j)
        c0 = _dcbox_sample(cand_tps * j, verify_p99_ms=cand_verify_ms * j)
        c1 = _dcbox_sample(cand_tps / j, verify_p99_ms=cand_verify_ms / j)
        sw = _quiet_slot_windows(orders[i])
        out.append(
            p2.TetradResult(
                workload_id=f"w{i:03d}",
                order=orders[i],
                base_runs=(b0, b1),
                cand_runs=(c0, c1),
                repeats=0,
                thermally_inconclusive=False,
                attempts=(
                    p2.TetradAttempt(
                        attempt_index=0,
                        quiet=True,
                        probe_errors=(),
                        base_runs=(b0, b1),
                        cand_runs=(c0, c1),
                        slot_windows=sw,
                    ),
                ),
            )
        )
    return out


class _PipeFakeProcess:
    """In-process POSIX pipe peer speaking real Splash binary protocol v21 to MultiplexedRuntime."""

    def __init__(
        self,
        *,
        build_id: str,
        dcbox_active: bool = True,
        dcbox_mode: str = "union",
        dcbox_far_boxes: int = 128,
        kv_format: str = "int8",
        slot_bytes: int = p2.MUSE_SLOT_BYTES_V2[("int8", 16)],
        start_failed_event: wire.StartFailedEvent | None = None,
        emit_delay_s: float = 0.005,
        vocab_size: int = p2.MUSE_VOCAB_SIZE,
        max_concurrency: int = 4,
        hold_concurrent_lanes: int = 0,
    ) -> None:
        self.pid = 999_001
        self._build_id = build_id
        self._dcbox_active = dcbox_active
        self._dcbox_mode = dcbox_mode
        self._dcbox_far_boxes = dcbox_far_boxes
        self._kv_format = kv_format
        self._slot_bytes = slot_bytes
        self._start_failed = start_failed_event
        self._emit_delay_s = emit_delay_s
        self._vocab_size = vocab_size
        self._max_concurrency = max_concurrency
        self._hold_lanes = hold_concurrent_lanes
        self._barrier = (
            threading.Barrier(hold_concurrent_lanes, timeout=5.0)
            if hold_concurrent_lanes > 1
            else None
        )
        self._counter_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._requests_done = 0
        self._closed = False
        self._returncode: int | None = None

        c_read, p_write = os.pipe()
        p_read, c_write = os.pipe()
        self.stdin = os.fdopen(p_write, "wb", buffering=0)
        self.stdout = os.fdopen(p_read, "rb", buffering=0)
        self.stderr = None
        self._peer_in = os.fdopen(c_read, "rb", buffering=0)
        self._peer_out = os.fdopen(c_write, "wb", buffering=0)
        self._worker_threads: list[threading.Thread] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _send(self, event: wire.EngineEvent) -> None:
        raw = native_peer.serialize_event(event)
        with self._write_lock:
            if not self._closed:
                self._peer_out.write(raw)
                self._peer_out.flush()

    def _status_doc(self) -> dict[str, Any]:
        with self._counter_lock:
            done_n = self._requests_done
        doc: dict[str, Any] = {
            "schema_version": wire.STATUS_SCHEMA_VERSION,
            "ready": True,
            "memory_pressure": "normal",
            "thermal_state": "nominal",
            "verify_rows": "all",
            "metal": {"healthy": True},
            "identity": {
                "cache": {"build_id": self._build_id},
                "kv": {"format": self._kv_format},
            },
            "memory_actual": {"peak_bytes": 22 * (1 << 30)},
            "memory_plan": {
                "budget": {
                    "kv": {"bytes": 512 * (1 << 20)},
                    "kv_spill": (
                        {"slot_bytes": self._slot_bytes} if self._dcbox_active else None
                    ),
                }
            },
            "metrics": {
                "decode_gap_ms": {"p99": 12.5},
                "decode_cycle_ms": 8.0,
            },
        }
        if self._dcbox_active:
            doc["kv_spill"] = {
                "dense_pages": p2.DCBOX_DENSE_PAGES,
                "dcbox_mode": self._dcbox_mode,
                "dcbox_far_boxes": self._dcbox_far_boxes,
                "dcbox_mandatory_overflows": 0,
                "requests": {"spill": done_n, "converted": 0},
                "pages": {
                    "spilled": 256 * max(1, done_n),
                    "index": 256 * max(1, done_n),
                },
                "write_through": {"pages": 256 * done_n},
                "block_cache": {
                    "bytes": 320 * (1 << 20),
                    "read": 32 * done_n,
                    "read_bytes": 32 * 2112 * done_n,
                    "hits": 64 * done_n,
                    "read_failures": 0,
                },
            }
        return doc

    def _handle_request(self, frame: wire.RequestFrame, lane_idx: int) -> None:
        if frame.score_tokens:
            self._send(
                wire.StartEvent(
                    request_id=frame.request_id,
                    lane=lane_idx,
                    matched_prompt_tokens=0,
                )
            )
            logits = tuple(float(tok % 17) * 0.25 - 2.0 for tok in frame.score_tokens)
            self._send(
                wire.DoneEvent(
                    request_id=frame.request_id,
                    reason=wire.FinishReason.STOP,
                    prompt_tokens=len(frame.prompt_tokens),
                    completion_tokens=0,
                    prefill_micros=1_000,
                    decode_micros=0,
                    wall_micros=1_000,
                    option_logits=logits,
                )
            )
            return

        self._send(
            wire.StartEvent(
                request_id=frame.request_id,
                lane=lane_idx,
                matched_prompt_tokens=0,
            )
        )
        if self._barrier is not None:
            self._barrier.wait()
        total = frame.logical_max_output_tokens
        first_batch = min(4, max(1, total - 1))
        self._send(
            wire.TokensEvent(
                request_id=frame.request_id,
                sequence_offset=0,
                tokens=tuple(100 + i for i in range(first_batch)),
            )
        )
        rem = total - first_batch
        offset = first_batch
        batches = 4
        per = max(1, rem // batches)
        while rem > 0:
            time.sleep(self._emit_delay_s)
            step = min(per, rem)
            self._send(
                wire.TokensEvent(
                    request_id=frame.request_id,
                    sequence_offset=offset,
                    tokens=tuple(200 + ((offset + i) % 50) for i in range(step)),
                )
            )
            offset += step
            rem -= step
        with self._counter_lock:
            self._requests_done += 1
        self._send(
            wire.DoneEvent(
                request_id=frame.request_id,
                reason=wire.FinishReason.LENGTH,
                prompt_tokens=len(frame.prompt_tokens),
                completion_tokens=total,
                prefill_micros=50_000,
                decode_micros=400_000,
                wall_micros=450_000,
                option_logits=(),
                drafted_tokens=200,
                accepted_draft_tokens=150,
                draft_cycles=40,
                bounded=False,
            )
        )

    def _serve(self) -> None:
        try:
            if self._start_failed is not None:
                self._send(self._start_failed)
                return
            stops = (
                min(200_001, self._vocab_size - 2),
                min(200_008, self._vocab_size - 1),
            )
            self._send(
                wire.ReadyEvent(
                    max_concurrent_requests=self._max_concurrency,
                    max_context_tokens=p2.MAX_LOGICAL_TOKENS,
                    vision=False,
                    vocabulary_size=self._vocab_size,
                    mask_rows=9,
                    stop_token_ids=stops,
                )
            )
            reader = native_peer.ClientFrameReader()
            next_lane = 0
            while not self._closed:
                chunk = os.read(self._peer_in.fileno(), 65536)
                if not chunk:
                    break
                for frame, _raw in reader.feed(chunk):
                    if isinstance(frame, wire.StatusRequestFrame):
                        payload = json.dumps(
                            self._status_doc(), separators=(",", ":")
                        ).encode()
                        self._send(wire.StatusJsonEvent(frame.correlation_id, payload))
                    elif isinstance(frame, wire.RequestFrame):
                        lane = next_lane % self._max_concurrency
                        next_lane += 1
                        t = threading.Thread(
                            target=self._handle_request,
                            args=(frame, lane),
                            daemon=True,
                        )
                        t.start()
                        self._worker_threads.append(t)
                    elif isinstance(frame, wire.StopFrame):
                        self._closed = True
                        break
        except (OSError, ValueError):
            pass
        finally:
            for t in self._worker_threads:
                t.join(timeout=2.0)
            self._returncode = 0
            for handle in (self._peer_in, self._peer_out):
                try:
                    handle.close()
                except OSError:
                    pass

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self._thread.join(timeout=timeout)
        return 0 if self._returncode is None else self._returncode

    def terminate(self) -> None:
        self._closed = True
        try:
            self._peer_in.close()
        except OSError:
            pass

    def kill(self) -> None:
        self.terminate()


class TestPhase2MuseDcBox(unittest.TestCase):
    def test_build_native_command_and_invariants(self) -> None:
        cmd = p2.build_native_command(
            "/opt/bin/splash",
            "/opt/models/muse",
            "dcbox_b16_union_int8",
            max_context=131_072,
            max_concurrent_requests=1,
        )
        self.assertIn("--kv-dcbox", cmd)
        self.assertEqual(cmd[cmd.index("--kv-dcbox") + 1], "16")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-mode") + 1], "union")
        self.assertEqual(cmd[cmd.index("--kv-dcbox-far-boxes") + 1], "128")
        self.assertIn("--kv-spill", cmd)
        self.assertEqual(cmd[cmd.index("--verify-rows") + 1], "all")

        # Hard-reject Q4 with --kv-dcbox (matching NativeArguments.cpp:246).
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_b16_union_int8",
                kv_format_override="q4_gs32_zpf16",
            )
        # Hard-reject All-Selected past 32K or with "auto".
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_all_b16_int8",
                max_context=65_536,
            )
        with self.assertRaises(ValueError):
            p2.build_native_command(
                "/opt/bin/splash",
                "/opt/models/muse",
                "dcbox_all_b16_int8",
                max_context="auto",
            )
        cmd_all = p2.build_native_command(
            "/opt/bin/splash",
            "/opt/models/muse",
            "dcbox_all_b16_int8",
            max_context=32_768,
        )
        self.assertEqual(cmd_all[cmd_all.index("--kv-dcbox-mode") + 1], "all")

    def test_strict_json_typing_and_budget_ceiling(self) -> None:
        self.assertFalse(p2._is_strict_int(True))
        self.assertFalse(p2._is_strict_int(False))
        self.assertFalse(p2._is_finite_number(True))
        self.assertFalse(p2._is_finite_number(float("nan")))
        self.assertFalse(p2._is_finite_number(float("inf")))

        p2.validate_workload_budget(1_046_528, 2_048)
        with self.assertRaises(ValueError):
            p2.validate_workload_budget(1_046_529, 2_048)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "nan.json"
            bad.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                p2.load_strict_json(bad)

    def test_portable_assembly_digests_and_real_commit_build_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_a = Path(tmp) / "host_a"
            root_b = Path(tmp) / "host_b"
            for r, host_path, mtime in (
                (root_a, "/Volumes/A/model.gguf", 111),
                (root_b, "/Volumes/B/model.gguf", 999),
            ):
                (r / "target").mkdir(parents=True)
                (r / "draft").mkdir(parents=True)
                (r / "tokenizer").mkdir(parents=True)
                (r / "target" / "m.gguf").write_bytes(b"gguf-bytes")
                (r / "draft" / "d.safetensors").write_bytes(b"draft-bytes")
                (r / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
                (r / "config.json").write_text(
                    '{"model_type":"muse_glimmer_text"}', encoding="utf-8"
                )
                (r / "model.json").write_text(
                    json.dumps(
                        {
                            "family": "Muse-Glimmer-1.5-30B",
                            "files": {
                                "target/m.gguf": {
                                    "bytes": 10,
                                    "digest": "abc",
                                    "path": host_path,
                                    "mtime_ns": mtime,
                                    "ctime_ns": mtime,
                                }
                            },
                            "sources": {"draft": {"repo": host_path, "revision": None}},
                        }
                    ),
                    encoding="utf-8",
                )
            bin_file = Path(tmp) / "splash"
            bin_file.write_bytes(b"ELF" + CAND_BID.encode("ascii") + b"\0")
            meta_file = Path(tmp) / "splash.metallib"
            meta_file.write_bytes(b"MTLB")
            da = p2.compute_arm_artifact_digests(bin_file, root_a)
            db = p2.compute_arm_artifact_digests(bin_file, root_b)
            for k in p2.ARTIFACT_DIGEST_KEYS:
                self.assertEqual(da[k], db[k])
            self.assertNotEqual(
                da["local_model_json_sha256"], db["local_model_json_sha256"]
            )

        repo_root = Path(__file__).resolve().parents[3]
        if p2.git_commit_exists(repo_root, p2.CANDIDATE_PHASE2B_COMMIT):
            computed = p2.compute_git_commit_build_id(
                repo_root, p2.CANDIDATE_PHASE2B_COMMIT
            )
            self.assertEqual(computed, p2.CANDIDATE_PHASE2B_BUILD_ID)

    def test_space_safe_conflict_guard_and_scratch_cleanup_fence(self) -> None:
        processes = [
            (
                101,
                "/Library/Frameworks/Python.framework/Python",
                "/opt/home/a/My Repo - Dev/.venv/bin/python -mserver.server --port 8001",
            ),
            (
                102,
                "/opt/home/a/My Splash - Build/splash",
                "/opt/home/a/My Splash - Build/splash serve-native /m 1024 auto",
            ),
            (
                103,
                "/Library/Frameworks/Python.framework/Python",
                "/opt/home/a/My Repo/.venv/bin/ruff check .",
            ),
            (104, "/bin/zsh", "/bin/zsh -c 'splash serve-native'"),
            (
                105,
                "/Library/Frameworks/Python.framework/Python",
                "/opt/home/a/My Dir/server/server.py --port 8002",
            ),
        ]
        conflicts = p2.check_no_conflicting_splash_process_table(processes, {999})
        self.assertEqual(len(conflicts), 3)
        self.assertTrue(any("pid=101" in c for c in conflicts))
        self.assertTrue(any("pid=102" in c for c in conflicts))
        self.assertTrue(any("pid=105" in c for c in conflicts))

        scratch = p2.create_owned_scratch_root()
        try:
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path("/tmp"), scratch)
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(Path.home(), scratch)
            with self.assertRaises(ValueError):
                p2.safe_cleanup_owned_path(scratch, Path("/tmp"))
            child = scratch / "sub"
            child.mkdir()
            self.assertTrue(p2.safe_cleanup_owned_path(child, scratch))
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

    def test_disjoint_dev_holdout_manifests_and_diagnostic_fencing(self) -> None:
        docs_dev = [
            p2.RealCorpusDocument(
                document_id=f"dev_doc_{i:02d}",
                context_id="128k",
                tokens=tuple((i + j) % 1000 + 10 for j in range(129_024)),
                tokens_sha256="",
            )
            for i in range(12)
        ]
        docs_hold = [
            p2.RealCorpusDocument(
                document_id=f"hold_doc_{i:02d}",
                context_id="128k",
                tokens=tuple((500 + i + j) % 1000 + 10 for j in range(129_024)),
                tokens_sha256="",
            )
            for i in range(24)
        ]
        dev_m = p2.build_frozen_split_manifest(
            split="dev",
            machines=("Mac17,16",),
            contexts=("128k",),
            seed=11,
            workload_source="real_corpus",
            corpus_by_context={"128k": docs_dev},
        )
        hold_m = p2.build_frozen_split_manifest(
            split="holdout",
            machines=("Mac17,16",),
            contexts=("128k",),
            seed=22,
            workload_source="real_corpus",
            corpus_by_context={"128k": docs_hold},
            locked_arm_id="dcbox_b16_union_int8",
            dev_manifest_sha256=dev_m["manifest_sha256"],
        )
        self.assertTrue(hold_m["confirmatory_eligible"])
        self.assertEqual(p2.validate_disjoint_manifests(dev_m, hold_m), [])

        # Contamination check: sharing 1 doc fails disjoint validation.
        contaminated = p2.build_frozen_split_manifest(
            split="holdout",
            machines=("Mac17,16",),
            contexts=("128k",),
            seed=22,
            workload_source="real_corpus",
            corpus_by_context={"128k": [docs_dev[0], *docs_hold[:23]]},
            locked_arm_id="dcbox_b16_union_int8",
        )
        self.assertTrue(len(p2.validate_disjoint_manifests(dev_m, contaminated)) > 0)

        # Diagnostic fencing: synthetic or --diagnostic can NEVER promote.
        diag_m = p2.build_frozen_split_manifest(
            split="holdout",
            machines=("Mac17,16",),
            contexts=("32k",),
            seed=1,
            workload_source="synthetic_seed",
            workloads_per_cell=2,
            locked_arm_id="dcbox_b16_union_int8",
            diagnostic=True,
        )
        self.assertFalse(diag_m["confirmatory_eligible"])
        res = p2.evaluate_track2_holdout(
            manifest=diag_m, timing_cells={}, oracle_cells={}, needle_cells={}
        )
        self.assertEqual(res["verdict"], "DIAGNOSTIC_ONLY")

    def test_native_session_fake_factory_off_reader_home_isolation_and_score_vocab(
        self,
    ) -> None:
        observed_envs: list[dict[str, str]] = []

        def _factory(
            cmd: Any, env: dict[str, str]
        ) -> native_runtime.MultiplexedRuntime:
            observed_envs.append(dict(env))
            return native_runtime.MultiplexedRuntime(
                process_factory=lambda: _PipeFakeProcess(
                    build_id=CAND_BID,
                    dcbox_active=True,
                    dcbox_mode="union",
                    dcbox_far_boxes=128,
                    emit_delay_s=0.015,
                    vocab_size=511,
                ),
                startup_timeout=10.0,
            )

        scratch = p2.create_owned_scratch_root()
        try:
            cmd = p2.build_native_command(
                "/opt/splash",
                "/opt/muse",
                "dcbox_b16_union_int8",
                max_context=4096,
            )
            probe_calls = 0

            def _probe() -> p2.EnvironmentSample:
                nonlocal probe_calls
                probe_calls += 1
                return p2.EnvironmentSample(
                    thermal_ok=True,
                    thermal_reason="nominal",
                    foreign_cpu_percent=12.0,
                    cpu_ok=True,
                    logical_cpus=14,
                    machine_cpu_percent=12.0 / 14.0,
                )

            with p2.NativeSession(
                cmd,
                owned_scratch_root=scratch,
                runtime_factory=_factory,
                expected_build_id=CAND_BID,
                embedded_build_id=CAND_BID,
            ) as sess:
                # Private child HOME/TMPDIR strictly isolated from host HOME.
                self.assertEqual(len(observed_envs), 1)
                self.assertEqual(observed_envs[0]["HOME"], str(sess.child_home))
                self.assertNotEqual(observed_envs[0]["HOME"], str(Path.home()))
                self.assertEqual(observed_envs[0]["TMPDIR"], str(sess.child_tmpdir))

                on_first_threads: list[int] = []
                sample = sess.run_generation(
                    [10, 20, 30, 40],
                    20,
                    arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
                    cache_salt="salt-1",
                    expected_build_id=CAND_BID,
                    on_first_emit=lambda: on_first_threads.append(
                        threading.get_ident()
                    ),
                )
                self.assertTrue(sample.ok, sample.failure_kind)
                self.assertEqual(sample.dense_pages_observed, 64)
                self.assertEqual(sample.dcbox_mode_observed, "union")
                self.assertEqual(sample.dcbox_far_boxes_observed, 128)
                self.assertGreater(sample.spill_read_delta, 0)
                self.assertEqual(sample.drafted_tokens, 200)
                self.assertEqual(sample.accepted_draft_tokens, 150)
                self.assertIsNotNone(sample.verify_p99_ms)
                self.assertEqual(len(on_first_threads), 1)
                self.assertNotEqual(on_first_threads[0], threading.get_ident())

                # Exact full-vocab chunked-255 scoring (511 = 255 + 255 + 1 single tail).
                logits = sess.score_full_vocab_position([10, 20, 30], vocab_size=511)
                self.assertEqual(logits.shape, (511,))
                self.assertAlmostEqual(
                    float(logits[510]), float((510 % 17) * 0.25 - 2.0), places=5
                )
                self.assertAlmostEqual(float(logits[0]), -2.0, places=5)
        finally:
            p2.safe_cleanup_owned_path(scratch, scratch)

    def test_tetrad_guard_single_sample_rejection_and_thermal_repeat_cap(self) -> None:
        base_arm = p2.ARM_CONFIGS["stock_resident_int8"]
        cand_arm = p2.ARM_CONFIGS["dcbox_b16_union_int8"]

        # Hot thermal probe repeats up to MAX_THERMAL_REPEATS (2) -> Thermally Inconclusive.
        calls = 0

        def _exec_ok(arm_letter: str, _slot: int) -> p2.RunSample:
            nonlocal calls
            calls += 1
            return _resident_sample(100.0) if arm_letter == "A" else _dcbox_sample(95.0)

        def hot_env() -> p2.EnvironmentSample:
            return p2.EnvironmentSample(
                thermal_ok=False,
                thermal_reason="thermal state serious",
                foreign_cpu_percent=5.0,
                cpu_ok=True,
                logical_cpus=14,
                machine_cpu_percent=5.0 / 14.0,
            )

        res = p2.run_tetrad_with_guard(
            "w0",
            "ABBA",
            _exec_ok,
            hot_env,
            base_arm=base_arm,
            cand_arm=cand_arm,
            poll_interval_s=0.01,
            min_decode_samples=1,
        )
        self.assertTrue(res.thermally_inconclusive)
        self.assertEqual(res.repeats, p2.MAX_THERMAL_REPEATS)
        self.assertEqual(len(res.attempts), p2.MAX_THERMAL_REPEATS + 1)

        # Single-sample decode window rejected when min_decode_samples=2.
        single_sample = p2.summarize_environment_window(
            [
                p2.EnvironmentSample(True, "nominal", 2.0, True, logical_cpus=14),
                p2.EnvironmentSample(True, "nominal", 2.0, True, logical_cpus=14),
            ],
            decode_start_index=1,
            logical_cpus=14,
            require_decode_samples=True,
            min_decode_samples=2,
        )
        self.assertFalse(single_sample["quiet"])
        self.assertIsNotNone(
            p2.validate_environment_window(
                single_sample, require_decode_samples=True, min_decode_samples=2
            )
        )

    def test_stage_a_branches_blocked_fault_vs_capacity_rescue_vs_incomplete(
        self,
    ) -> None:
        base_arm = p2.ARM_CONFIGS["stock_resident_int8"]
        cand_arm = p2.ARM_CONFIGS["dcbox_b16_union_int8"]
        alpha = p2.bonferroni_alpha(4)

        # 1. Non-capacity baseline crash after admission -> BLOCKED_BASELINE_FAULT (NEVER Capacity-Only Rescue).
        crash_tetrad = p2.TetradResult(
            workload_id="w0",
            order="ABBA",
            base_runs=(
                p2.RunSample(
                    ok=False,
                    tokens_per_second=0.0,
                    failure_kind="timeout",
                    memory_capacity_receipt_verified=False,
                ),
                _resident_sample(100.0),
            ),
            cand_runs=(_dcbox_sample(95.0), _dcbox_sample(95.0)),
            attempts=(
                p2.TetradAttempt(
                    0,
                    True,
                    (),
                    (
                        p2.RunSample(
                            ok=False, tokens_per_second=0.0, failure_kind="timeout"
                        ),
                        _resident_sample(100.0),
                    ),
                    (_dcbox_sample(95.0), _dcbox_sample(95.0)),
                    _quiet_slot_windows("ABBA"),
                ),
            ),
        )
        ev_fault = p2.evaluate_timing_cell(
            [crash_tetrad],
            base_arm=base_arm,
            cand_arm=cand_arm,
            alpha_adj=alpha,
            min_tetrads=1,
            draws=500,
        )
        self.assertEqual(ev_fault["status"], "BLOCKED_BASELINE_FAULT")

        # 2. Verified MemoryGovernor refusal on baseline + 100% candidate -> CAPACITY_ONLY_RESCUE (no ln(0)).
        cap_fail = p2.RunSample(
            ok=False,
            tokens_per_second=0.0,
            failure_kind="memory_budget_admission",
            memory_capacity_receipt_verified=True,
            startup_required_bytes=70 * (1 << 30),
            startup_budget_bytes=48 * (1 << 30),
            embedded_build_id_observed=STOCK_BID,
            runtime_build_id_observed=None,
        )
        cap_tetrad = p2.TetradResult(
            workload_id="w0",
            order="ABBA",
            base_runs=(cap_fail, cap_fail),
            cand_runs=(_dcbox_sample(90.0), _dcbox_sample(92.0)),
            attempts=(
                p2.TetradAttempt(
                    0,
                    True,
                    (),
                    (cap_fail, cap_fail),
                    (_dcbox_sample(90.0), _dcbox_sample(92.0)),
                    _quiet_slot_windows("ABBA"),
                ),
            ),
        )
        ev_rescue = p2.evaluate_timing_cell(
            [cap_tetrad],
            base_arm=base_arm,
            cand_arm=cand_arm,
            alpha_adj=alpha,
            min_tetrads=1,
            draws=500,
        )
        self.assertEqual(ev_rescue["status"], "CAPACITY_ONLY_RESCUE")
        self.assertEqual(ev_rescue["candidate_completion_rate"], 1.0)
        self.assertAlmostEqual(ev_rescue["candidate_median_tps"], 91.0, places=3)

        # 3. Real run_timing_cell_live with EngineStartFailed(MEMORY_BUDGET) on A and valid DC-Box on B.
        def _cap_factory(
            cmd: Any, _env: dict[str, str]
        ) -> native_runtime.MultiplexedRuntime:
            is_dcbox = "--kv-dcbox" in cmd
            if not is_dcbox:
                return native_runtime.MultiplexedRuntime(
                    process_factory=lambda: _PipeFakeProcess(
                        build_id=STOCK_BID,
                        dcbox_active=False,
                        start_failed_event=wire.StartFailedEvent(
                            kind=wire.StartFailureKind.MEMORY_BUDGET,
                            bound=wire.ShortfallBound.DEVICE_MEMORY,
                            required_bytes=70 * (1 << 30),
                            budget_bytes=48 * (1 << 30),
                            plan_context_tokens=0,
                            message=b"insufficient device memory",
                        ),
                    ),
                    startup_timeout=10.0,
                )
            return native_runtime.MultiplexedRuntime(
                process_factory=lambda: _PipeFakeProcess(
                    build_id=CAND_BID, dcbox_active=True, emit_delay_s=0.015
                ),
                startup_timeout=10.0,
            )

        live_tetrads, _ = p2.run_timing_cell_live(
            cell_name="Mac17,16:512k",
            workloads=[
                {
                    "workload_id": "cap0",
                    "order": "ABBA",
                    "prompt_tokens": 64,
                    "max_output_tokens": 16,
                    "prompt_token_ids": [10] * 64,
                }
            ],
            stock_binary=Path("/opt/stock"),
            candidate_binary=Path("/opt/cand"),
            model_root=Path("/opt/muse"),
            manifest={"stock_build_id": STOCK_BID, "candidate_build_id": CAND_BID},
            runtime_factory=_cap_factory,
            probe_env=lambda: p2.EnvironmentSample(
                True, "nominal", 2.0, True, logical_cpus=14
            ),
            poll_interval_s=0.01,
            min_decode_samples=1,
            skip_process_preflight=True,
        )
        live_eval = p2.evaluate_timing_cell(
            live_tetrads,
            base_arm=base_arm,
            cand_arm=cand_arm,
            alpha_adj=alpha,
            min_tetrads=1,
            min_decode_samples=1,
            draws=200,
        )
        self.assertEqual(live_eval["status"], "CAPACITY_ONLY_RESCUE")

    def test_oracle_quality_doc_p99_kl_and_inconclusive_ci_spanning(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0.0, 2.0, size=(32, 64)).astype(np.float32)
        cand_good = ref + rng.normal(0.0, 0.01, size=(32, 64)).astype(np.float32)
        next_toks = [int(np.argmax(ref[t])) for t in range(32)]
        comp = p2.compare_document_logits(
            ref, cand_good, next_toks, expected_vocab_size=64
        )
        self.assertLess(comp["mean_kl"], 0.005)
        self.assertGreater(comp["top1_agreement"], 0.99)

        # Passing 24 docs.
        docs_pass = [
            {
                "document_id": f"d{i}",
                "tokens": 64,
                "mean_kl": 0.004 + (i % 4) * 0.0005,
                "doc_p99_kl": 0.03 + (i % 4) * 0.005,
                "mean_dnll": 0.001 + (i % 3) * 0.0002,
                "top1_agreement": 0.992,
                "base_acceptance_rate": 0.78,
                "cand_acceptance_rate": 0.775,
            }
            for i in range(24)
        ]
        ev_pass = p2.evaluate_oracle_quality(
            docs_pass, alpha_adj=p2.bonferroni_alpha(4), draws=2_000
        )
        self.assertEqual(ev_pass["status"], "PASS")

        # CI spanning MAX_MEAN_KL=0.02 -> INCONCLUSIVE (blocks promotion!).
        docs_span = [
            {
                "document_id": f"d{i}",
                "tokens": 64,
                "mean_kl": 0.012 if i % 2 == 0 else 0.027,
                "doc_p99_kl": 0.04,
                "mean_dnll": 0.001,
                "top1_agreement": 0.99,
                "acceptance_drop_pp": 0.5,
            }
            for i in range(24)
        ]
        ev_inc = p2.evaluate_oracle_quality(
            docs_span, alpha_adj=p2.bonferroni_alpha(4), draws=2_000
        )
        self.assertEqual(ev_inc["status"], "INCONCLUSIVE")
        self.assertEqual(ev_inc["checks"]["mean_kl"], "INCONCLUSIVE")

    def test_multi_needle_clopper_pearson_fallback_and_offsetting_gain_rejection(
        self,
    ) -> None:
        alpha_m4 = p2.bonferroni_alpha(4)
        alpha_m5 = p2.bonferroni_alpha(5)
        # Verify exact Clopper-Pearson zero-loss values at N_doc=52 (8.08% at M=4, 8.48% at M=5).
        self.assertAlmostEqual(
            p2.clopper_pearson_zero_loss_upper(52, alpha_m4), 0.080817, places=5
        )
        self.assertAlmostEqual(
            p2.clopper_pearson_zero_loss_upper(52, alpha_m5), 0.084753, places=5
        )

        # Zero-variance all-zero delta uses Clopper-Pearson, never [0, 0] bootstrap.
        perfect_docs = [
            {
                "document_id": f"doc{i:02d}",
                "queries": [
                    {"base_correct": True, "cand_correct": True} for _ in range(4)
                ],
            }
            for i in range(52)
        ]
        ev_zero = p2.evaluate_multi_needle_clustered(perfect_docs, alpha_adj=alpha_m4)
        self.assertEqual(ev_zero["status"], "PASS")
        self.assertEqual(ev_zero["bound_method"], "exact_clopper_pearson_zero_loss")
        self.assertGreater(ev_zero["bonferroni_upper_bound"], 0.08)
        self.assertLess(ev_zero["bonferroni_upper_bound"], 0.10)

        # Offsetting-gain rejection: doc 0 loses query 0 and gains query 1 -> Δr_0 == 0,
        # empirical mean drop == 0, yet sum L_i == 1 MUST FAIL!
        offset_docs = [
            {
                "document_id": "doc00",
                "queries": [
                    {"base_correct": True, "cand_correct": False},
                    {"base_correct": False, "cand_correct": True},
                    {"base_correct": True, "cand_correct": True},
                    {"base_correct": True, "cand_correct": True},
                ],
            },
            *perfect_docs[1:],
        ]
        ev_offset = p2.evaluate_multi_needle_clustered(offset_docs, alpha_adj=alpha_m4)
        self.assertEqual(ev_offset["status"], "FAIL")
        self.assertEqual(ev_offset["sum_loss_docs"], 1)
        self.assertEqual(ev_offset["offsetting_gain_docs"], 1)
        self.assertEqual(ev_offset["empirical_mean_recall_drop"], 0.0)

    def test_coding_guardrail_binding_veto_and_descriptive_newcombe(self) -> None:
        # cand_pass == base_pass - 1 with 0 crashes -> PASS (Newcombe is descriptive only).
        tasks_pass = [
            {"task_id": "t0", "base_pass": True, "cand_pass": False},
            *[
                {"task_id": f"t{i}", "base_pass": True, "cand_pass": True}
                for i in range(1, 24)
            ],
        ]
        ev_ok = p2.evaluate_coding_guardrail(tasks_pass)
        self.assertEqual(ev_ok["status"], "PASS")
        self.assertLess(ev_ok["paired_newcombe_95_descriptive"]["ci_low"], 0.0)

        # cand_pass == base_pass - 2 -> HOLD_NO_GO veto.
        tasks_veto = [
            {"task_id": "t0", "base_pass": True, "cand_pass": False},
            {"task_id": "t1", "base_pass": True, "cand_pass": False},
            *[
                {"task_id": f"t{i}", "base_pass": True, "cand_pass": True}
                for i in range(2, 24)
            ],
        ]
        self.assertEqual(
            p2.evaluate_coding_guardrail(tasks_veto)["status"], "HOLD_NO_GO"
        )

        # Crash on candidate vetoes even when cand_pass == base_pass.
        tasks_crash = [
            {
                "task_id": "t0",
                "base_pass": False,
                "cand_pass": False,
                "cand_crash": True,
            },
            *[
                {"task_id": f"t{i}", "base_pass": True, "cand_pass": True}
                for i in range(1, 24)
            ],
        ]
        self.assertEqual(
            p2.evaluate_coding_guardrail(tasks_crash)["status"], "HOLD_NO_GO"
        )

    def test_saturation_dev_screening_capacity_4x256k_and_two_mac_holdout_verdicts(
        self,
    ) -> None:
        # Saturation plan & summary.
        sat_plan = p2.build_saturation_plan(context_id="128k", seed=5)
        sat_recs = [
            {
                "control_kind": item["control_kind"],
                "placement": item["placement"],
                "n_facts": item["n_facts"],
                "tp": min(item["n_facts"], 64),
                "fp": 0,
                "fn": max(0, item["n_facts"] - 64),
                "omitted_mass_est": 0.01,
                "true_retained_mass": 0.99,
            }
            for item in sat_plan
        ]
        sat_eval = p2.evaluate_saturation_curve(sat_recs, k_far_boxes=128, draws=500)
        self.assertEqual(sat_eval["status"], "COMPLETE")
        self.assertEqual(sat_eval["missing_n_cold"], [])
        self.assertEqual(sat_eval["missing_n_hot"], [])

        # Dev screening locks at most 1 arm with lowest mean_kl + sigma_d_hat.
        dev_m = p2.build_frozen_split_manifest(
            split="dev",
            machines=("Mac17,16",),
            contexts=("128k",),
            seed=99,
            workload_source="synthetic_seed",
            workloads_per_cell=2,
            diagnostic=True,
        )
        lock = p2.evaluate_dev_screening(
            dev_m,
            {
                "dcbox_b16_union_int8": {
                    "mean_kl": 0.008,
                    "doc_p99_kl": 0.05,
                    "decode_ratio": 0.96,
                    "verify_p99_ratio": 1.05,
                    "sigma_d_hat": 0.015,
                },
                "dcbox_b32_union_int8": {
                    "mean_kl": 0.011,
                    "doc_p99_kl": 0.06,
                    "decode_ratio": 0.98,
                    "verify_p99_ratio": 1.03,
                    "sigma_d_hat": 0.018,
                },
                "dcbox_shuffled_b16_int8": {
                    "mean_kl": 0.001,
                    "doc_p99_kl": 0.01,
                    "decode_ratio": 1.0,
                    "verify_p99_ratio": 1.0,
                    "sigma_d_hat": 0.01,
                },
            },
        )
        # Shuffled negative control is excluded from lock selection; B=16 union wins by lower mean_kl.
        self.assertEqual(lock["locked_arm_id"], "dcbox_b16_union_int8")
        self.assertEqual(lock["locked_sigma_d_hat"], 0.015)

        # Live 4x256K concurrent capacity check via FakeFactory barrier proving 4-lane overlap.
        def _cap4_factory(
            _cmd: Any, _env: dict[str, str]
        ) -> native_runtime.MultiplexedRuntime:
            return native_runtime.MultiplexedRuntime(
                process_factory=lambda: _PipeFakeProcess(
                    build_id=CAND_BID,
                    dcbox_active=True,
                    max_concurrency=4,
                    hold_concurrent_lanes=4,
                    emit_delay_s=0.005,
                ),
                startup_timeout=10.0,
            )

        cap4_receipt = p2.run_concurrent_4x256k_live(
            binary=Path("/opt/cand"),
            model_root=Path("/opt/muse"),
            arm_id="dcbox_b16_union_int8",
            prompt_vectors=[[11] * 32 for _ in range(4)],
            max_output_tokens=16,
            expected_build_id=CAND_BID,
            runtime_factory=_cap4_factory,
            skip_process_preflight=True,
        )
        cap4_receipt["resident_global_kv_bytes"] = 6_700 * (1 << 20)
        cap4_eval = p2.evaluate_capacity_cell(cap4_receipt, cell_kind="4x256k")
        self.assertEqual(cap4_eval["status"], "PASS")
        self.assertGreaterEqual(cap4_eval["kv_reduction_fraction"], 0.60)

        # Holdout single-Mac Mac17,16-only run MUST return INCOMPLETE_PENDING_MAC17_6 (never false PROMOTE).
        real_docs = [
            p2.RealCorpusDocument(
                document_id=f"h_{i:02d}",
                context_id="128k",
                tokens=tuple((i + j) % 500 + 5 for j in range(129_024)),
                tokens_sha256="",
            )
            for i in range(24)
        ]
        hold_m = p2.build_frozen_split_manifest(
            split="holdout",
            machines=("Mac17,16",),
            contexts=("128k",),
            seed=33,
            workload_source="real_corpus",
            corpus_by_context={"128k": real_docs},
            locked_arm_id="dcbox_b16_union_int8",
        )
        pass_timing = p2.evaluate_timing_cell(
            _make_tetrads(24, 100.0, 96.0),
            base_arm=p2.ARM_CONFIGS["stock_resident_int8"],
            cand_arm=p2.ARM_CONFIGS["dcbox_b16_union_int8"],
            alpha_adj=p2.bonferroni_alpha(4),
            draws=1_000,
        )
        pass_oracle = {"status": "PASS", "pass": True}
        pass_needle = {"status": "PASS", "pass": True}
        coding_pass = {"status": "PASS", "pass": True}
        serving_pass = p2.evaluate_serving_gates(
            {
                s: {
                    "g4_pass": True,
                    "g8_pass": True,
                    "g9_pass": True,
                    "invalid_count": 0,
                }
                for s in ("churn", "agent", "load")
            }
        )
        self.assertEqual(serving_pass["status"], "PASS")

        mini_only = p2.evaluate_track2_holdout(
            manifest=hold_m,
            timing_cells={"Mac17,16:128k": pass_timing, "Mac17,16:256k": pass_timing},
            oracle_cells={"Mac17,16:128k": pass_oracle, "Mac17,16:256k": pass_oracle},
            needle_cells={"Mac17,16:128k": pass_needle, "Mac17,16:256k": pass_needle},
            coding_result=coding_pass,
            capacity_cells={"4x256k": cap4_eval},
            serving_result=serving_pass,
        )
        self.assertEqual(mini_only["verdict"], "INCOMPLETE_PENDING_MAC17_6")

        # Full 2-Mac pass -> PROMOTE.
        full_2mac = p2.evaluate_track2_holdout(
            manifest=hold_m,
            timing_cells={
                "Mac17,16:128k": pass_timing,
                "Mac17,16:256k": pass_timing,
                "Mac17,6:128k": pass_timing,
                "Mac17,6:256k": pass_timing,
            },
            oracle_cells={
                "Mac17,16:128k": pass_oracle,
                "Mac17,16:256k": pass_oracle,
                "Mac17,6:128k": pass_oracle,
                "Mac17,6:256k": pass_oracle,
            },
            needle_cells={
                "Mac17,16:128k": pass_needle,
                "Mac17,16:256k": pass_needle,
                "Mac17,6:128k": pass_needle,
                "Mac17,6:256k": pass_needle,
            },
            coding_result=coding_pass,
            capacity_cells={"4x256k": cap4_eval},
            serving_result=serving_pass,
        )
        self.assertEqual(full_2mac["verdict"], "PROMOTE")


if __name__ == "__main__":
    unittest.main()
