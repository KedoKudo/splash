#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// One head of one packed row a threadgroup: the query heads (with their gates when Gated), then the K heads, which also
// store V.
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated, class W, typename CacheElement,
          bool ValuesTokenMajor, class Epsilon = RmsEpsilon, bool GatesAfterQueries = false, bool CheckFinite = false>
inline void full_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device const SplashKvPage *page_table, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, threadgroup float *reductions, threadgroup bfloat *normalized,
    threadgroup float *maxima, uint3 group, uint thread_index, uint lane, uint simd_group,
    device atomic_uint *invalid_tensor_fault = nullptr) {
  static_assert(QHeads % KHeads == 0);
  static_assert(2 * RotaryPairs <= HeadDim, "the rotated pairs are dimensions of the head");
  static_assert(Gated || !GatesAfterQueries, "an ungated projection holds no gates");
  constexpr uint QStride = Gated && !GatesAfterQueries ? 2 * HeadDim : HeadDim;
  constexpr uint QWidth = (Gated ? 2 : 1) * QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  device atomic_uint *sequence_fault = invalid_tensor_fault ? (invalid_tensor_fault + group.z) : nullptr;
  const bool query = group.x < QHeads;
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *source =
      query ? qkv + packed * PackedStride + head_index * QStride
            : qkv + packed * PackedStride + QWidth + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;

  const bfloat raw_primary = source[thread_index];
  float element = float(raw_primary);
  const bfloat value = query ? bfloat(0.0f) : source[KWidth + thread_index];
  if constexpr (CheckFinite) {
    bool bad_primary = !splash_is_finite_bf16(raw_primary);
    if (query && Gated) {
      device const bfloat *gate_source = GatesAfterQueries
                                             ? qkv + packed * PackedStride + QHeads * HeadDim + head_index * HeadDim
                                             : source + HeadDim;
      bad_primary = bad_primary || !splash_is_finite_bf16(gate_source[thread_index]);
    }
    const uint any_primary = splash_any_fault<HeadDim>(bad_primary, reductions, lane, simd_group);
    const uint any_value =
        query ? 0u : splash_any_fault<HeadDim>(!splash_is_finite_bf16(value), reductions, lane, simd_group);
    if (any_primary || any_value) {
      if (thread_index == 0 && sequence_fault) {
        const uint bits = query ? DCBOX_FAULT_NONFINITE_Q
                                : ((any_primary ? DCBOX_FAULT_NONFINITE_K : 0u) |
                                   (any_value ? DCBOX_FAULT_NONFINITE_V : 0u));
        atomic_fetch_or_explicit(sequence_fault, bits, memory_order_relaxed);
      }
      return;
    }
  }
  const float inverse = rms_inverse_of_sums<HeadDim / 32, Epsilon>(element * element, HeadDim,
                                                                   reductions, thread_index, lane,
                                                                   simd_group);
  normalized[thread_index] =
      bfloat(element * inverse * float(weight[thread_index]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat result = normalized[thread_index];
  if constexpr (RotaryPairs != 0) {
    if (thread_index < 2 * RotaryPairs) {
      const uint pair = thread_index % RotaryPairs;
      const float first = float(normalized[pair]), second = float(normalized[pair + RotaryPairs]);
      const float cosine = rope_cos[packed * RotaryPairs + pair];
      const float sine = rope_sin[packed * RotaryPairs + pair];
      result = thread_index < RotaryPairs ? bfloat(first * cosine - second * sine)
                                          : bfloat(second * cosine + first * sine);
    }
  }
  if constexpr (CheckFinite) {
    const uint bad_prepared = splash_any_fault<HeadDim>(!splash_is_finite_bf16(result), reductions, lane, simd_group);
    if (bad_prepared) {
      if (thread_index == 0 && sequence_fault) {
        atomic_fetch_or_explicit(sequence_fault,
                                 query ? DCBOX_FAULT_NONFINITE_Q : DCBOX_FAULT_NONFINITE_K,
                                 memory_order_relaxed);
      }
      return;
    }
  }
  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    queries[((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
                 (QHeads / KHeads) +
             local_head) *
                HeadDim +
            thread_index] = result;
    return;
  }
  splash_store_kv_slot<KHeads, HeadDim, CacheElement, ValuesTokenMajor, CheckFinite>(
      page, sequence, params.kv, maxima, head_index, sequence_row, result, value, thread_index, lane, simd_group,
      reductions, sequence_fault);
}
