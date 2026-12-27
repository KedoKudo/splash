#include "metal/abi/DcBoxIndexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_table.h"

#include <metal_stdlib>

using namespace metal;

// DC-Box outward key-box builder, register-tiled GQA scorer, 3-pass 32-bit signed radix selector,
// and finite-tensor guards for 32Q / 2KV D=128 global attention layers.

constant constexpr uint kDim = DCBOX_HEAD_DIM;
constant constexpr uint kKvHeads = DCBOX_KV_HEADS;
constant constexpr uint kQueryHeads = DCBOX_QUERY_HEADS;
constant constexpr uint kGqaGroup = DCBOX_GQA_GROUP;
constant constexpr uint kSubBlock = DCBOX_SUB_BLOCK_TOKENS;
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr float kMinNormalHalf = 6.103515625e-5f; // 2^-14
// gamma_{2*D + 4} for D = 128: (260 * 2^-24) / (1 - 260 * 2^-24).
constant constexpr float kGamma2Dp4 =
    (260.0f * 5.9604644775390625e-8f) / (1.0f - 260.0f * 5.9604644775390625e-8f);
constant constexpr float kFltMaxQuarter = FLT_MAX * 0.25f;

inline bool dcbox_is_finite_f32(float x) {
  return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool dcbox_is_finite_f16(half x) {
  return (as_type<ushort>(x) & 0x7C00u) != 0x7C00u;
}

inline bool dcbox_is_finite_bf16(bfloat x) {
  return (as_type<ushort>(x) & 0x7F80u) != 0x7F80u;
}

// Normalizes -0.0f -> +0.0f and maps finite IEEE-754 float to an order-preserving uint32_t key
// in [0x00800000u, 0xFF7FFFFFu], strictly below DCBOX_MANDATORY_KEY (0xFFFFFFFFu) and above 0.
inline uint dcbox_float_to_radix_key(float x) {
  uint bits = as_type<uint>(x);
  if (bits == 0x80000000u) bits = 0u;
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline device DcBoxLayerPair *dcbox_paged_ptr(device const SplashKvPage *index_table, uint index_offset,
                                              uint box_tokens, uint box_id) {
  const uint boxes_per_page = kPageTokens / box_tokens;
  const SplashKvPage entry = index_table[box_id / boxes_per_page];
  const uint page_idx = splash_kv_page_index(entry);
  return reinterpret_cast<device DcBoxLayerPair *>(splash_kv_extent(entry, page_idx) + index_offset) +
         (ulong(page_idx) * boxes_per_page + (box_id % boxes_per_page));
}

inline device const DcBoxLayerPair *dcbox_paged_const_ptr(device const SplashKvPage *index_table,
                                                          uint index_offset, uint box_tokens, uint box_id) {
  const uint boxes_per_page = kPageTokens / box_tokens;
  const SplashKvPage entry = index_table[box_id / boxes_per_page];
  const uint page_idx = splash_kv_page_index(entry);
  return reinterpret_cast<device const DcBoxLayerPair *>(splash_kv_extent(entry, page_idx) + index_offset) +
         (ulong(page_idx) * boxes_per_page + (box_id % boxes_per_page));
}

inline float dcbox_tg_max_128(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sg_max = simd_max(value);
  if (lane == 0) scratch[sg] = sg_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = scratch[0];
  for (uint i = 1; i < 4; ++i) total = max(total, scratch[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline uint dcbox_tg_any_128(bool value, threadgroup uint *scratch, uint lane, uint sg) {
  const uint sg_any = simd_any(value) ? 1u : 0u;
  if (lane == 0) scratch[sg] = sg_any;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total = scratch[0] | scratch[1] | scratch[2] | scratch[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

template <bool IsInt8>
inline void dcbox_build_box_impl(device const bfloat *bf16_keys, device const int8_t *q8_keys,
                                 device const float *q8_scales, device const SplashKvPage *kv_page_table,
                                 device const SplashKvPage *index_page_table, device DcBoxLayerPair *boxes_out,
                                 device atomic_uint *invalid_tensor_fault, uint box_tokens, uint box_id,
                                 uint box_local, uint kv_extent_pages, uint kv_layer_offset, uint index_offset,
                                 bool use_page_table, bool values_token_major, threadgroup float *tg_max,
                                 threadgroup uint *tg_flag, uint tid, uint lane, uint sg) {
  const uint first_token = box_id * box_tokens;
  const SplashKvLayer kv_layer = {kv_extent_pages, kv_layer_offset};

  float m_head[kKvHeads];
  float M_head[kKvHeads];
  bool any_bad_local = false;

  for (uint h = 0; h < kKvHeads; ++h) {
    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    if (use_page_table) {
      if constexpr (IsInt8) {
        const SplashKvAddressing<kKvHeads, kDim, int8_t> addr(kv_layer, h);
        for (uint t = 0; t < box_tokens; ++t) {
          const uint tok = first_token + t;
          const uint page_tok = tok % kPageTokens;
          const SplashKvPageTensors<int8_t> slab = addr.page(kv_page_table[tok / kPageTokens]);
          const ulong k_idx = values_token_major
                                  ? splash_kv_block_element(0, page_tok, tid, kDim)
                                  : splash_kv_key_element(0, page_tok, tid, kDim);
          const float sc = slab.key_scales[page_tok];
          const float k = float(slab.keys[k_idx]) * sc;
          if (!dcbox_is_finite_f32(sc) || !dcbox_is_finite_f32(k)) {
            any_bad_local = true;
          } else {
            mn = min(mn, k);
            mx = max(mx, k);
          }
        }
      } else {
        const SplashKvAddressing<kKvHeads, kDim, bfloat> addr(kv_layer, h);
        for (uint t = 0; t < box_tokens; ++t) {
          const uint tok = first_token + t;
          const uint page_tok = tok % kPageTokens;
          const SplashKvPageTensors<bfloat> slab = addr.page(kv_page_table[tok / kPageTokens]);
          const bfloat raw = slab.keys[splash_kv_key_element(0, page_tok, tid, kDim)];
          if (!dcbox_is_finite_bf16(raw)) {
            any_bad_local = true;
          } else {
            const float k = float(raw);
            mn = min(mn, k);
            mx = max(mx, k);
          }
        }
      }
    } else {
      for (uint t = 0; t < box_tokens; ++t) {
        const ulong row_base = (ulong(first_token + t) * kKvHeads + h);
        if constexpr (IsInt8) {
          const float sc = q8_scales[row_base];
          const float k = float(q8_keys[row_base * kDim + tid]) * sc;
          if (!dcbox_is_finite_f32(sc) || !dcbox_is_finite_f32(k)) {
            any_bad_local = true;
          } else {
            mn = min(mn, k);
            mx = max(mx, k);
          }
        } else {
          const bfloat raw = bf16_keys[row_base * kDim + tid];
          if (!dcbox_is_finite_bf16(raw)) {
            any_bad_local = true;
          } else {
            const float k = float(raw);
            mn = min(mn, k);
            mx = max(mx, k);
          }
        }
      }
    }
    m_head[h] = mn;
    M_head[h] = mx;
  }

  // Nonfinite input faults the step and prevents index box publication.
  if (dcbox_tg_any_128(any_bad_local, tg_flag, lane, sg) != 0u) {
    if (tid == 0 && invalid_tensor_fault) {
      atomic_fetch_or_explicit(invalid_tensor_fault, DCBOX_FAULT_NONFINITE_BOX, memory_order_relaxed);
    }
    return;
  }

  device DcBoxLayerPair *dst =
      use_page_table
          ? dcbox_paged_ptr(index_page_table, index_offset, box_tokens, box_id)
          : (boxes_out + box_local);

  uint16_t flags = 0u;
  half scales[kKvHeads];

  for (uint h = 0; h < kKvHeads; ++h) {
    const float m_d = m_head[h];
    const float M_d = M_head[h];
    const float amax = dcbox_tg_max_128(max(abs(m_d), abs(M_d)), tg_max, lane, sg);

    half hs = half(0.0f);
    bool head_mandatory = false;
    if (amax > 0.0f) {
      const float raw = max(amax / 127.0f, kMinNormalHalf);
      hs = half(raw);
      while (dcbox_is_finite_f16(hs) && 127.0f * float(hs) < amax) {
        hs = as_type<half>(ushort(as_type<ushort>(hs) + 1u));
      }
      if (!dcbox_is_finite_f16(hs)) {
        head_mandatory = true;
        hs = half(0.0f);
      }
    }

    int qmin = 0;
    int qmax = 0;
    bool dim_mandatory = head_mandatory;
    if (!head_mandatory && float(hs) > 0.0f) {
      const float fhs = float(hs);
      qmin = max(-127, int(floor(m_d / fhs)));
      qmax = min(127, int(ceil(M_d / fhs)));
      // Post-division FP32 outward endpoint recheck.
      if (fhs * float(qmin) > m_d) {
        if (qmin > -127) {
          --qmin;
          if (fhs * float(qmin) > m_d) dim_mandatory = true;
        } else {
          dim_mandatory = true;
        }
      }
      if (fhs * float(qmax) < M_d) {
        if (qmax < 127) {
          ++qmax;
          if (fhs * float(qmax) < M_d) dim_mandatory = true;
        } else {
          dim_mandatory = true;
        }
      }
    }

    const bool any_mandatory = dcbox_tg_any_128(dim_mandatory, tg_flag, lane, sg) != 0u;
    if (any_mandatory) {
      flags |= uint16_t(h == 0u ? DCBOX_FLAG_MANDATORY_H0 : DCBOX_FLAG_MANDATORY_H1);
      scales[h] = half(0.0f);
      dst->b_min[h][tid] = int8_t(0);
      dst->b_max[h][tid] = int8_t(0);
    } else {
      scales[h] = hs;
      dst->b_min[h][tid] = int8_t(qmin);
      dst->b_max[h][tid] = int8_t(qmax);
    }
  }

  if (tid == 0) {
    dst->scale[0] = scales[0];
    dst->scale[1] = scales[1];
    dst->flags = flags;
    for (uint i = 0; i < 5; ++i) dst->pad[i] = 0u;
  }
}

kernel void dcbox_build_bf16(device const bfloat *keys_flat [[buffer(0)]],
                             device const SplashKvPage *kv_page_table [[buffer(1)]],
                             device const SplashKvPage *index_page_table [[buffer(2)]],
                             device DcBoxLayerPair *boxes_out [[buffer(3)]],
                             device atomic_uint *invalid_tensor_fault [[buffer(4)]],
                             constant DcBoxBuildParams &p [[buffer(5)]],
                             uint box_local [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_max[4];
  threadgroup uint tg_flag[4];
  if (box_local >= p.box_count) return;
  dcbox_build_box_impl<false>(keys_flat, nullptr, nullptr, kv_page_table, index_page_table, boxes_out,
                              invalid_tensor_fault, p.box_tokens, p.first_box + box_local, box_local,
                              p.kv_extent_pages, p.kv_layer_offset, p.index_offset, p.use_page_table != 0u,
                              p.values_token_major != 0u, tg_max, tg_flag, tid, lane, sg);
}

kernel void dcbox_build_int8(device const int8_t *keys_flat [[buffer(0)]],
                             device const float *key_scales_flat [[buffer(1)]],
                             device const SplashKvPage *kv_page_table [[buffer(2)]],
                             device const SplashKvPage *index_page_table [[buffer(3)]],
                             device DcBoxLayerPair *boxes_out [[buffer(4)]],
                             device atomic_uint *invalid_tensor_fault [[buffer(5)]],
                             constant DcBoxBuildParams &p [[buffer(6)]],
                             uint box_local [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_max[4];
  threadgroup uint tg_flag[4];
  if (box_local >= p.box_count) return;
  dcbox_build_box_impl<true>(nullptr, keys_flat, key_scales_flat, kv_page_table, index_page_table, boxes_out,
                             invalid_tensor_fault, p.box_tokens, p.first_box + box_local, box_local,
                             p.kv_extent_pages, p.kv_layer_offset, p.index_offset, p.use_page_table != 0u,
                             p.values_token_major != 0u, tg_max, tg_flag, tid, lane, sg);
}

// Register-tiled GQA scorer (32Q / 2KV, D=128): 4 simdgroups per threadgroup, 32 lanes x char4 = 128 dims.
kernel void dcbox_score_gqa(device const bfloat *queries [[buffer(0)]],
                            device const DcBoxLayerPair *boxes_flat [[buffer(1)]],
                            device const SplashKvPage *index_page_table [[buffer(2)]],
                            device uint *ub_keys_out [[buffer(3)]],
                            device uint *mid_keys_out [[buffer(4)]],
                            device atomic_uint *invalid_tensor_fault [[buffer(5)]],
                            constant DcBoxScoreParams &p [[buffer(6)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 grid_groups [[threadgroups_per_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = group.y;
  const uint layer = group.z;
  if (row >= p.rows || layer >= p.layers) return;

  threadgroup bfloat4 q_tg[kQueryHeads][32];
  threadgroup float q_abs_sum[kQueryHeads];
  threadgroup uint tg_bad[4];

  const ulong q_base = ulong(layer) * p.query_layer_stride + ulong(row) * kQueryHeads * kDim;
  bool q_bad = false;

  // Cooperatively stage all 32 query heads (8 KiB) and compute per-head L1 norms.
  for (uint qh = sg; qh < kQueryHeads; qh += 4u) {
    device const bfloat *q_ptr =
        p.query_kv_head_stride != 0u
            ? (queries + ulong(layer) * p.query_layer_stride +
               ((ulong(qh / kGqaGroup) * p.query_kv_head_stride + row) * kGqaGroup + (qh % kGqaGroup)) * kDim +
               ulong(lane) * 4u)
            : (queries + q_base + ulong(qh) * kDim + ulong(lane) * 4u);
    const bfloat4 qv(q_ptr[0], q_ptr[1], q_ptr[2], q_ptr[3]);
    q_tg[qh][lane] = qv;
    if (!dcbox_is_finite_bf16(qv.x) || !dcbox_is_finite_bf16(qv.y) ||
        !dcbox_is_finite_bf16(qv.z) || !dcbox_is_finite_bf16(qv.w)) {
      q_bad = true;
    }
    const float4 qf = float4(qv);
    const float lane_abs = abs(qf.x) + abs(qf.y) + abs(qf.z) + abs(qf.w);
    const float head_abs = simd_sum(lane_abs);
    if (lane == 0) q_abs_sum[qh] = head_abs;
  }

  if (dcbox_tg_any_128(q_bad, tg_bad, lane, sg) != 0u) {
    if (tid == 0 && invalid_tensor_fault) {
      atomic_fetch_or_explicit(invalid_tensor_fault, DCBOX_FAULT_NONFINITE_Q, memory_order_relaxed);
    }
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint causal_limit =
      p.causal_clip != 0u ? min(p.total_boxes, (p.first_query_position + row) / p.box_tokens) : p.total_boxes;
  const ulong out_base = ulong(layer) * p.score_layer_stride + ulong(row) * p.score_stride;

  const uint boxes_per_group = (p.total_boxes + grid_groups.x - 1u) / grid_groups.x;
  const uint b_start = group.x * boxes_per_group;
  const uint b_end = min(p.total_boxes, b_start + boxes_per_group);

  for (uint b = b_start + sg; b < b_end; b += 4u) {
    if (b >= causal_limit) {
      if (lane == 0) {
        ub_keys_out[out_base + b] = DCBOX_MASKED_KEY;
        mid_keys_out[out_base + b] = DCBOX_MASKED_KEY;
      }
      continue;
    }

    device const DcBoxLayerPair *box =
        p.use_page_table != 0u
            ? dcbox_paged_const_ptr(index_page_table, p.index_offset + layer * p.box_stride, p.box_tokens, b)
            : (boxes_flat + ulong(layer) * p.box_stride + b);

    const uint16_t box_flags = box->flags;
    uint best_ub_key = 0u;
    uint best_mid_key = 0u;

    for (uint h = 0; h < kKvHeads; ++h) {
      const half hs_raw = box->scale[h];
      const bool head_flag_mandatory =
          ((box_flags & (h == 0u ? DCBOX_FLAG_MANDATORY_H0 : DCBOX_FLAG_MANDATORY_H1)) != 0u) ||
          !dcbox_is_finite_f16(hs_raw);
      const float hs = head_flag_mandatory ? 0.0f : float(hs_raw);
      const float scale_bound = 127.0f * max(1.0f, hs);

      device const char4 *bmin_ptr = reinterpret_cast<device const char4 *>(box->b_min[h]);
      device const char4 *bmax_ptr = reinterpret_cast<device const char4 *>(box->b_max[h]);
      const char4 bmin_c = bmin_ptr[lane];
      const char4 bmax_c = bmax_ptr[lane];
      const float4 fmin = float4(bmin_c);
      const float4 fmax = float4(bmax_c);
      // Widen char -> int before adding so (-127) + (-127) and (+127) + (+127) never wrap.
      const float4 fmid = float4(int4(bmin_c) + int4(bmax_c));

      const uint qh_base = h * kGqaGroup;
#pragma unroll
      for (uint g = 0; g < kGqaGroup; g += 4u) {
        const float4 q0 = float4(q_tg[qh_base + g + 0u][lane]);
        const float4 q1 = float4(q_tg[qh_base + g + 1u][lane]);
        const float4 q2 = float4(q_tg[qh_base + g + 2u][lane]);
        const float4 q3 = float4(q_tg[qh_base + g + 3u][lane]);

        const float ub0 = simd_sum(dot(max(q0, 0.0f), fmax) + dot(min(q0, 0.0f), fmin));
        const float mid0 = simd_sum(dot(q0, fmid));
        const float ub1 = simd_sum(dot(max(q1, 0.0f), fmax) + dot(min(q1, 0.0f), fmin));
        const float mid1 = simd_sum(dot(q1, fmid));
        const float ub2 = simd_sum(dot(max(q2, 0.0f), fmax) + dot(min(q2, 0.0f), fmin));
        const float mid2 = simd_sum(dot(q2, fmid));
        const float ub3 = simd_sum(dot(max(q3, 0.0f), fmax) + dot(min(q3, 0.0f), fmin));
        const float mid3 = simd_sum(dot(q3, fmid));

        if (lane == 0) {
          const float ubs[4] = {ub0, ub1, ub2, ub3};
          const float mids[4] = {mid0, mid1, mid2, mid3};
#pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float abs_q = q_abs_sum[qh_base + g + k];
            const float bound = scale_bound * abs_q;
            const bool overflow = head_flag_mandatory || !dcbox_is_finite_f32(abs_q) ||
                                  !dcbox_is_finite_f32(bound) || !(bound <= kFltMaxQuarter);
            uint ub_key;
            uint mid_key;
            if (overflow) {
              ub_key = DCBOX_MANDATORY_KEY;
              mid_key = DCBOX_MANDATORY_KEY;
            } else {
              const float ub_val = hs * ubs[k] + kGamma2Dp4 * hs * 127.0f * abs_q;
              const float mid_val = 0.5f * hs * mids[k];
              ub_key = dcbox_is_finite_f32(ub_val) ? dcbox_float_to_radix_key(ub_val) : DCBOX_MANDATORY_KEY;
              mid_key = dcbox_is_finite_f32(mid_val) ? dcbox_float_to_radix_key(mid_val) : DCBOX_MANDATORY_KEY;
            }
            best_ub_key = max(best_ub_key, ub_key);
            best_mid_key = max(best_mid_key, mid_key);
          }
        }
      }
    }

    if (lane == 0) {
      ub_keys_out[out_base + b] = best_ub_key;
      mid_keys_out[out_base + b] = best_mid_key;
    }
  }
}

struct DcBoxRadixThreshold {
  uint bin;
  uint above;
  uint count;
};

struct DcBoxSelectScratch {
  atomic_uint histogram[DCBOX_RADIX_BINS];
  uint sg_counts[DCBOX_SELECT_THREADS / 32u];
  DcBoxRadixThreshold threshold;
  uint found;
  uint found_box;
};

static_assert(sizeof(DcBoxSelectScratch) <= 16384u, "select scratch fits threadgroup memory");

inline uint2 dcbox_sg_scan_1024(threadgroup uint *sg_counts, uint lane, uint sg) {
  const uint val = sg_counts[lane];
  const uint excl = simd_prefix_exclusive_sum(val);
  const uint total = simd_sum(val);
  return uint2(simd_shuffle(excl, ushort(sg)), total);
}

inline void dcbox_find_descending_bin(threadgroup DcBoxSelectScratch &x, uint bins, uint wanted, uint tid,
                                      uint lane, uint sg) {
  const uint per = (bins + DCBOX_SELECT_THREADS - 1u) / DCBOX_SELECT_THREADS;
  uint vals[2] = {0u, 0u};
  uint local = 0u;
  for (uint j = 0; j < per; ++j) {
    const uint idx = tid * per + j;
    if (idx < bins) {
      const uint c = atomic_load_explicit(&x.histogram[bins - 1u - idx], memory_order_relaxed);
      vals[j] = c;
      local += c;
    }
  }
  const uint incl = simd_prefix_inclusive_sum(local);
  if (lane == 31u) x.sg_counts[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = (incl - local) + dcbox_sg_scan_1024(x.sg_counts, lane, sg).x;
  if (above < wanted && above + local >= wanted) {
    for (uint j = 0; j < per; ++j) {
      const uint idx = tid * per + j;
      if (idx < bins && above + vals[j] >= wanted) {
        x.threshold = {bins - 1u - idx, above, vals[j]};
        break;
      }
      above += vals[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Finds the `wanted`-th largest box_id in [far_begin, far_end) matching predicate(b).
template <class Pred>
inline uint dcbox_find_kth_largest_box(uint far_begin, uint far_end, uint wanted, Pred pred,
                                       threadgroup DcBoxSelectScratch &x, uint tid, uint lane, uint sg) {
  if (tid == 0) {
    x.found = 0u;
    x.found_box = far_begin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint seen = 0u;
  for (uint chunk_end = far_end; chunk_end > far_begin;) {
    const uint chunk_len = min(DCBOX_SELECT_THREADS, chunk_end - far_begin);
    const bool active = tid < chunk_len;
    const uint b = active ? (chunk_end - 1u - tid) : 0u;
    const uint match = (active && pred(b)) ? 1u : 0u;
    const uint incl = simd_prefix_inclusive_sum(match);
    if (lane == 31u) x.sg_counts[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 scan = dcbox_sg_scan_1024(x.sg_counts, lane, sg);
    const uint sg_excl = scan.x;
    const uint total_chunk = scan.y;
    const uint total_before_sg = sg_excl;
    if (seen + total_chunk >= wanted) {
      if (match != 0u && (seen + total_before_sg + incl == wanted)) {
        x.found = 1u;
        x.found_box = b;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      return x.found_box;
    }
    seen += total_chunk;
    chunk_end -= chunk_len;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return x.found_box;
}

// Deterministic per-box hash key in [1, 0xFFFFFFFE] for the shuffled negative-control mode.
inline uint dcbox_shuffle_key(uint box_id) {
  uint h = box_id ^ 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return clamp(h, 1u, 0xFFFFFFFEu);
}

// Exact 3-pass 32-bit radix selection ([31:21], [20:10], [9:0]) with total order (key DESC, box_id DESC).
template <class KeyFn, class Eligible>
inline uint2 dcbox_radix_select_threshold(KeyFn key_fn, uint far_begin, uint far_end, uint wanted,
                                          Eligible eligible, threadgroup DcBoxSelectScratch &x, uint tid,
                                          uint lane, uint sg) {
  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint rem = wanted;

  const uint shifts[3] = {21u, 10u, 0u};
  const uint bits_arr[3] = {DCBOX_RADIX_PASS0_BITS, DCBOX_RADIX_PASS1_BITS, DCBOX_RADIX_PASS2_BITS};

  for (uint pass = 0; pass < 3u; ++pass) {
    const uint shift = shifts[pass];
    const uint bins = 1u << bits_arr[pass];
    const uint mask = bins - 1u;
    for (uint i = tid; i < bins; i += DCBOX_SELECT_THREADS) {
      atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = far_begin + tid; b < far_end; b += DCBOX_SELECT_THREADS) {
      if (eligible(b)) {
        const uint k = key_fn(b);
        if ((k & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(k >> shift) & mask], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dcbox_find_descending_bin(x, bins, rem, tid, lane, sg);
    prefix |= (x.threshold.bin << shift);
    prefix_mask |= (mask << shift);
    rem -= x.threshold.above;
  }

  const uint thresh_key = prefix;
  const uint thresh_box = dcbox_find_kth_largest_box(
      far_begin, far_end, rem, [&](uint b) { return eligible(b) && key_fn(b) == thresh_key; }, x, tid, lane, sg);
  return uint2(thresh_key, thresh_box);
}

// 3-pass 32-bit signed radix selection + 0.5 UB U 0.5 Midpoint duplicate-skipping refill + B16/B32 -> 4-tok expansion.
kernel void dcbox_select_radix(device const uint *ub_keys [[buffer(0)]],
                               device const uint *mid_keys [[buffer(1)]],
                               device uint *out_mask [[buffer(2)]],
                               device uint *out_subblocks [[buffer(3)]],
                               device uint *out_subblock_counts [[buffer(4)]],
                               device atomic_uint *mandatory_overflows [[buffer(5)]],
                               constant DcBoxSelectParams &p [[buffer(6)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = group.x;
  const uint layer = group.z;
  if (row >= p.rows || layer >= p.layers) return;

  threadgroup DcBoxSelectScratch x;

  const uint q_pos = p.first_query_position + row;
  const uint b_comp = p.causal_clip != 0u ? min(p.total_boxes, q_pos / p.box_tokens) : p.total_boxes;
  const uint far_begin = min(p.sink_boxes, b_comp);
  const uint far_end = (b_comp > p.hot_boxes) ? max(far_begin, b_comp - p.hot_boxes) : far_begin;
  const uint M = far_end - far_begin;
  const uint sub_per_box = p.box_tokens / kSubBlock;

  const ulong score_base = ulong(layer) * p.score_layer_stride + ulong(row) * p.score_stride;
  device const uint *row_ub = ub_keys + score_base;
  device const uint *row_mid = mid_keys + score_base;

  const auto is_mandatory = [&](uint b) {
    return row_ub[b] == DCBOX_MANDATORY_KEY || row_mid[b] == DCBOX_MANDATORY_KEY;
  };

  // Selection mode:
  // 0 = none (M == 0 or k_far == 0)
  // 1 = all M far boxes (M <= k_far)
  // 2 = mandatory overflow (mandatory_count > k_far -> k_far most recent mandatory boxes)
  // 3 = normal union (mandatory + k1 by UB + k2 by Midpoint skipping UB)
  uint mode = 0u;
  uint mand_thresh_box = far_end;
  uint k1 = 0u;
  uint k2 = 0u;
  uint2 ub_thresh = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
  uint2 mid_thresh = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);

  const auto primary_key = [&](uint b) -> uint {
    return p.selection_mode == DCBOX_MODE_SHUFFLED ? dcbox_shuffle_key(b) : row_ub[b];
  };

  if (M > 0u && p.selection_mode == DCBOX_MODE_ALL) {
    mode = 1u;
  } else if (M > 0u && p.k_far > 0u) {
    if (M <= p.k_far) {
      mode = 1u;
    } else {
      uint local_mand = 0u;
      for (uint b = far_begin + tid; b < far_end; b += DCBOX_SELECT_THREADS) {
        if (is_mandatory(b)) ++local_mand;
      }
      const uint sg_mand = simd_sum(local_mand);
      if (lane == 0) x.sg_counts[sg] = sg_mand;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_mand = simd_sum(x.sg_counts[lane]);
      const uint mandatory_count = simd_broadcast_first(total_mand);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (mandatory_count > p.k_far) {
        mode = 2u;
        if (tid == 0 && mandatory_overflows) {
          atomic_fetch_add_explicit(mandatory_overflows, 1u, memory_order_relaxed);
        }
        mand_thresh_box = dcbox_find_kth_largest_box(far_begin, far_end, p.k_far, is_mandatory, x, tid, lane, sg);
      } else {
        mode = 3u;
        const uint rem = p.k_far - mandatory_count;
        if (p.selection_mode == DCBOX_MODE_UB || p.selection_mode == DCBOX_MODE_SHUFFLED) {
          k1 = rem;
          k2 = 0u;
        } else if (p.selection_mode == DCBOX_MODE_MID) {
          k1 = 0u;
          k2 = rem;
        } else {
          k1 = (rem + 1u) / 2u;
          k2 = rem - k1;
        }
        if (k1 > 0u) {
          ub_thresh = dcbox_radix_select_threshold(
              primary_key, far_begin, far_end, k1, [&](uint b) { return !is_mandatory(b); }, x, tid, lane, sg);
        }
        const auto chosen_by_ub = [&](uint b) {
          if (k1 == 0u || is_mandatory(b)) return false;
          const uint uk = primary_key(b);
          return (uk > ub_thresh.x) || (uk == ub_thresh.x && b >= ub_thresh.y);
        };
        if (k2 > 0u) {
          mid_thresh = dcbox_radix_select_threshold(
              [&](uint b) { return row_mid[b]; }, far_begin, far_end, k2,
              [&](uint b) { return !is_mandatory(b) && !chosen_by_ub(b); }, x, tid, lane, sg);
        }
      }
    }
  }

  const auto far_selected = [&](uint b) -> bool {
    if (mode == 0u) return false;
    if (mode == 1u) return true;
    if (mode == 2u) return is_mandatory(b) && b >= mand_thresh_box;
    if (is_mandatory(b)) return true;
    if (k1 > 0u) {
      const uint uk = primary_key(b);
      if ((uk > ub_thresh.x) || (uk == ub_thresh.x && b >= ub_thresh.y)) return true;
    }
    if (k2 > 0u) {
      const uint mk = row_mid[b];
      if ((mk > mid_thresh.x) || (mk == mid_thresh.x && b >= mid_thresh.y)) return true;
    }
    return false;
  };

  const auto box_attended = [&](uint b) -> bool {
    if (b >= b_comp) return false;
    if (p.omit_box_plus1 != 0u && b + 1u == p.omit_box_plus1) return false;
    if (b < far_begin || b >= far_end) return true; // sink or rolling hot window
    return far_selected(b);
  };

  const bool has_open = p.include_open_box != 0u && q_pos >= b_comp * p.box_tokens;
  const uint open_sb_begin = b_comp * sub_per_box;
  const uint open_sb_end = has_open ? (q_pos / kSubBlock + 1u) : open_sb_begin;

  // 1. Emit expanded 4-token sub-block bitmap (write-only, zero RMW).
  if (p.mask_words > 0u) {
    const ulong mask_base = ulong(layer) * p.mask_layer_stride + ulong(row) * p.mask_words;
    const uint total_sgs = DCBOX_SELECT_THREADS / 32u;
    for (uint w = sg; w < p.mask_words; w += total_sgs) {
      const uint sb = w * 32u + lane;
      const uint b = sb / sub_per_box;
      const bool attended = (b < b_comp && box_attended(b)) || (sb >= open_sb_begin && sb < open_sb_end);
      const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(attended)));
      if (lane == 0) out_mask[mask_base + w] = word;
    }
  }

  // 2. Emit sorted expanded 4-token sub-block IDs (write-only, zero RMW).
  if (p.out_subblock_stride > 0u) {
    const ulong sb_base = ulong(layer) * p.subblock_layer_stride + ulong(row) * p.out_subblock_stride;
    uint out_pos = 0u;
    for (uint b_chunk = 0u; b_chunk < b_comp; b_chunk += DCBOX_SELECT_THREADS) {
      const uint b = b_chunk + tid;
      const uint sel = (b < b_comp && box_attended(b)) ? 1u : 0u;
      const uint incl = simd_prefix_inclusive_sum(sel);
      if (lane == 31u) x.sg_counts[sg] = incl;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 scan = dcbox_sg_scan_1024(x.sg_counts, lane, sg);
      const uint sg_excl = scan.x;
      const uint chunk_boxes = scan.y;
      if (sel != 0u) {
        const uint box_rank = out_pos + sg_excl + incl - 1u;
        const uint write_idx = box_rank * sub_per_box;
        const uint first_sb = b * sub_per_box;
        for (uint s = 0; s < sub_per_box; ++s) {
          if (write_idx + s < p.out_subblock_stride) {
            out_subblocks[sb_base + write_idx + s] = first_sb + s;
          }
        }
      }
      out_pos += chunk_boxes;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint total_subblocks = out_pos * sub_per_box;
    if (has_open) {
      const uint open_count = open_sb_end - open_sb_begin;
      if (tid < open_count && total_subblocks + tid < p.out_subblock_stride) {
        out_subblocks[sb_base + total_subblocks + tid] = open_sb_begin + tid;
      }
      total_subblocks += open_count;
    }
    if (tid == 0) {
      out_subblock_counts[ulong(layer) * p.rows + row] = total_subblocks;
    }
  }
}

kernel void dcbox_check_bf16_finite(device const bfloat *values [[buffer(0)]],
                                    device atomic_uint *invalid_tensor_fault [[buffer(1)]],
                                    constant DcBoxFiniteCheckParams &p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]],
                                    uint2 grid_size [[threads_per_grid]]) {
  const uint lane = gid.y;
  if (lane >= p.lanes) return;
  const uint stride = p.lane_stride != 0u ? p.lane_stride : p.elements;
  device const bfloat *lane_values = values + ulong(lane) * stride;
  bool bad = false;
  for (uint i = gid.x; i < p.elements; i += grid_size.x) {
    if (!dcbox_is_finite_bf16(lane_values[i])) {
      bad = true;
      break;
    }
  }
  if (simd_any(bad) && (gid.x % 32u == 0u || bad)) {
    if (bad) atomic_fetch_or_explicit(invalid_tensor_fault + lane, p.fault_bit, memory_order_relaxed);
  }
}

kernel void dcbox_check_f32_finite(device const float *values [[buffer(0)]],
                                   device atomic_uint *invalid_tensor_fault [[buffer(1)]],
                                   constant DcBoxFiniteCheckParams &p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]],
                                   uint2 grid_size [[threads_per_grid]]) {
  const uint lane = gid.y;
  if (lane >= p.lanes) return;
  const uint stride = p.lane_stride != 0u ? p.lane_stride : p.elements;
  device const float *lane_values = values + ulong(lane) * stride;
  bool bad = false;
  for (uint i = gid.x; i < p.elements; i += grid_size.x) {
    if (!dcbox_is_finite_f32(lane_values[i])) {
      bad = true;
      break;
    }
  }
  if (bad) atomic_fetch_or_explicit(invalid_tensor_fault + lane, p.fault_bit, memory_order_relaxed);
}

// Batched decode tree GQA scorer over staged PagedAttention fullQueries and per-lane index page tables.
kernel void dcbox_score_gqa_tree(device const bfloat *queries [[buffer(0)]],
                                 device const SplashLaneRows *lane_rows [[buffer(1)]],
                                 device uint *ub_keys_out [[buffer(2)]],
                                 device uint *mid_keys_out [[buffer(3)]],
                                 device atomic_uint *invalid_tensor_fault [[buffer(4)]],
                                 constant DcBoxTreeScoreParams &p [[buffer(5)]],
                                 constant ulong *index_tables [[buffer(6)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint3 grid_groups [[threadgroups_per_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint batch = group.z;
  const uint local_row = group.y;
  if (batch >= p.lanes) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (local_row >= lr.rows || local_row >= p.lane_cap) return;

  threadgroup bfloat4 q_tg[kQueryHeads][32];
  threadgroup float q_abs_sum[kQueryHeads];
  threadgroup uint tg_bad[4];

  const uint stage_row = p.stage_row[batch];
  const uint chunk_stride = p.chunk_stride[batch];
  bool q_bad = false;
  for (uint qh = sg; qh < kQueryHeads; qh += 4u) {
    const uint kv_h = qh / kGqaGroup;
    const uint loc_h = qh % kGqaGroup;
    device const bfloat *q_ptr =
        queries + ((ulong(stage_row) + ulong(kv_h) * chunk_stride + local_row) * kGqaGroup + loc_h) * kDim +
        ulong(lane) * 4u;
    const bfloat4 qv(q_ptr[0], q_ptr[1], q_ptr[2], q_ptr[3]);
    q_tg[qh][lane] = qv;
    if (!dcbox_is_finite_bf16(qv.x) || !dcbox_is_finite_bf16(qv.y) ||
        !dcbox_is_finite_bf16(qv.z) || !dcbox_is_finite_bf16(qv.w)) {
      q_bad = true;
    }
    const float4 qf = float4(qv);
    const float head_abs = simd_sum(abs(qf.x) + abs(qf.y) + abs(qf.z) + abs(qf.w));
    if (lane == 0) q_abs_sum[qh] = head_abs;
  }

  if (dcbox_tg_any_128(q_bad, tg_bad, lane, sg) != 0u) {
    if (tid == 0 && invalid_tensor_fault) {
      atomic_fetch_or_explicit(invalid_tensor_fault + batch, DCBOX_FAULT_NONFINITE_Q, memory_order_relaxed);
    }
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_boxes = p.first_position[batch] / p.box_tokens;
  if (total_boxes == 0u) return;
  const uint row = lr.first + local_row;
  const ulong out_base = ulong(row) * p.score_stride;
  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(index_tables, batch);

  const uint boxes_per_group = (total_boxes + grid_groups.x - 1u) / grid_groups.x;
  const uint b_start = group.x * boxes_per_group;
  const uint b_end = min(total_boxes, b_start + boxes_per_group);

  for (uint b = b_start + sg; b < b_end; b += 4u) {
    device const DcBoxLayerPair *box = dcbox_paged_const_ptr(index_table, p.index_offset, p.box_tokens, b);
    const uint16_t box_flags = box->flags;
    uint best_ub_key = 0u;
    uint best_mid_key = 0u;

    for (uint h = 0; h < kKvHeads; ++h) {
      const half hs_raw = box->scale[h];
      const bool head_flag_mandatory =
          ((box_flags & (h == 0u ? DCBOX_FLAG_MANDATORY_H0 : DCBOX_FLAG_MANDATORY_H1)) != 0u) ||
          !dcbox_is_finite_f16(hs_raw);
      const float hs = head_flag_mandatory ? 0.0f : float(hs_raw);
      const float scale_bound = 127.0f * max(1.0f, hs);

      device const char4 *bmin_ptr = reinterpret_cast<device const char4 *>(box->b_min[h]);
      device const char4 *bmax_ptr = reinterpret_cast<device const char4 *>(box->b_max[h]);
      const char4 bmin_c = bmin_ptr[lane];
      const char4 bmax_c = bmax_ptr[lane];
      const float4 fmin = float4(bmin_c);
      const float4 fmax = float4(bmax_c);
      const float4 fmid = float4(int4(bmin_c) + int4(bmax_c));

      const uint qh_base = h * kGqaGroup;
#pragma unroll
      for (uint g = 0; g < kGqaGroup; g += 4u) {
        const float4 q0 = float4(q_tg[qh_base + g + 0u][lane]);
        const float4 q1 = float4(q_tg[qh_base + g + 1u][lane]);
        const float4 q2 = float4(q_tg[qh_base + g + 2u][lane]);
        const float4 q3 = float4(q_tg[qh_base + g + 3u][lane]);

        const float ub0 = simd_sum(dot(max(q0, 0.0f), fmax) + dot(min(q0, 0.0f), fmin));
        const float mid0 = simd_sum(dot(q0, fmid));
        const float ub1 = simd_sum(dot(max(q1, 0.0f), fmax) + dot(min(q1, 0.0f), fmin));
        const float mid1 = simd_sum(dot(q1, fmid));
        const float ub2 = simd_sum(dot(max(q2, 0.0f), fmax) + dot(min(q2, 0.0f), fmin));
        const float mid2 = simd_sum(dot(q2, fmid));
        const float ub3 = simd_sum(dot(max(q3, 0.0f), fmax) + dot(min(q3, 0.0f), fmin));
        const float mid3 = simd_sum(dot(q3, fmid));

        if (lane == 0) {
          const float ubs[4] = {ub0, ub1, ub2, ub3};
          const float mids[4] = {mid0, mid1, mid2, mid3};
#pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float abs_q = q_abs_sum[qh_base + g + k];
            const float bound = scale_bound * abs_q;
            const bool overflow = head_flag_mandatory || !dcbox_is_finite_f32(abs_q) ||
                                  !dcbox_is_finite_f32(bound) || !(bound <= kFltMaxQuarter);
            uint ub_key;
            uint mid_key;
            if (overflow) {
              ub_key = DCBOX_MANDATORY_KEY;
              mid_key = DCBOX_MANDATORY_KEY;
            } else {
              const float ub_val = hs * ubs[k] + kGamma2Dp4 * hs * 127.0f * abs_q;
              const float mid_val = 0.5f * hs * mids[k];
              ub_key = dcbox_is_finite_f32(ub_val) ? dcbox_float_to_radix_key(ub_val) : DCBOX_MANDATORY_KEY;
              mid_key = dcbox_is_finite_f32(mid_val) ? dcbox_float_to_radix_key(mid_val) : DCBOX_MANDATORY_KEY;
            }
            best_ub_key = max(best_ub_key, ub_key);
            best_mid_key = max(best_mid_key, mid_key);
          }
        }
      }
    }

    if (lane == 0) {
      ub_keys_out[out_base + b] = best_ub_key;
      mid_keys_out[out_base + b] = best_mid_key;
    }
  }
}

// Batched decode tree selector: selects completed boxes < anchor / B, keeps open-box sub-blocks strictly before
// anchor / 4, and sets ancestor tree sub-blocks + row_masks[row] = tree[row].ancestors.
kernel void dcbox_select_tree_radix(device const uint *ub_keys [[buffer(0)]],
                                    device const uint *mid_keys [[buffer(1)]],
                                    device const SplashTreeRow *tree [[buffer(2)]],
                                    device const SplashLaneRows *lane_rows [[buffer(3)]],
                                    device uint *out_mask [[buffer(4)]],
                                    device uint *row_masks [[buffer(5)]],
                                    device atomic_uint *mandatory_overflows [[buffer(6)]],
                                    constant DcBoxTreeSelectParams &p [[buffer(7)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint batch = group.y;
  const uint local_row = group.x;
  if (batch >= p.lanes) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (local_row >= lr.rows || local_row >= p.lane_cap) return;

  threadgroup DcBoxSelectScratch x;

  const uint row = lr.first + local_row;
  const uint anchor = p.first_position[batch];
  const uint b_comp = anchor / p.box_tokens;
  const uint far_begin = min(p.sink_boxes, b_comp);
  const uint far_end = (b_comp > p.hot_boxes) ? max(far_begin, b_comp - p.hot_boxes) : far_begin;
  const uint M = far_end - far_begin;
  const uint sub_per_box = p.box_tokens / kSubBlock;

  const ulong score_base = ulong(row) * p.score_stride;
  device const uint *row_ub = ub_keys + score_base;
  device const uint *row_mid = mid_keys + score_base;

  const auto is_mandatory = [&](uint b) {
    return row_ub[b] == DCBOX_MANDATORY_KEY || row_mid[b] == DCBOX_MANDATORY_KEY;
  };

  uint mode = 0u;
  uint mand_thresh_box = far_end;
  uint k1 = 0u;
  uint k2 = 0u;
  uint2 ub_thresh = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
  uint2 mid_thresh = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);

  const auto primary_key = [&](uint b) -> uint {
    return p.selection_mode == DCBOX_MODE_SHUFFLED ? dcbox_shuffle_key(b) : row_ub[b];
  };

  if (M > 0u && p.selection_mode == DCBOX_MODE_ALL) {
    mode = 1u;
  } else if (M > 0u && p.k_far > 0u) {
    if (M <= p.k_far) {
      mode = 1u;
    } else {
      uint local_mand = 0u;
      for (uint b = far_begin + tid; b < far_end; b += DCBOX_SELECT_THREADS) {
        if (is_mandatory(b)) ++local_mand;
      }
      const uint sg_mand = simd_sum(local_mand);
      if (lane == 0) x.sg_counts[sg] = sg_mand;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_mand = simd_sum(x.sg_counts[lane]);
      const uint mandatory_count = simd_broadcast_first(total_mand);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (mandatory_count > p.k_far) {
        mode = 2u;
        if (tid == 0 && mandatory_overflows) {
          atomic_fetch_add_explicit(mandatory_overflows, 1u, memory_order_relaxed);
        }
        mand_thresh_box = dcbox_find_kth_largest_box(far_begin, far_end, p.k_far, is_mandatory, x, tid, lane, sg);
      } else {
        mode = 3u;
        const uint rem = p.k_far - mandatory_count;
        if (p.selection_mode == DCBOX_MODE_UB || p.selection_mode == DCBOX_MODE_SHUFFLED) {
          k1 = rem;
          k2 = 0u;
        } else if (p.selection_mode == DCBOX_MODE_MID) {
          k1 = 0u;
          k2 = rem;
        } else {
          k1 = (rem + 1u) / 2u;
          k2 = rem - k1;
        }
        if (k1 > 0u) {
          ub_thresh = dcbox_radix_select_threshold(
              primary_key, far_begin, far_end, k1, [&](uint b) { return !is_mandatory(b); }, x, tid, lane, sg);
        }
        const auto chosen_by_ub = [&](uint b) {
          if (k1 == 0u || is_mandatory(b)) return false;
          const uint uk = primary_key(b);
          return (uk > ub_thresh.x) || (uk == ub_thresh.x && b >= ub_thresh.y);
        };
        if (k2 > 0u) {
          mid_thresh = dcbox_radix_select_threshold(
              [&](uint b) { return row_mid[b]; }, far_begin, far_end, k2,
              [&](uint b) { return !is_mandatory(b) && !chosen_by_ub(b); }, x, tid, lane, sg);
        }
      }
    }
  }

  const auto far_selected = [&](uint b) -> bool {
    if (mode == 0u) return false;
    if (mode == 1u) return true;
    if (mode == 2u) return is_mandatory(b) && b >= mand_thresh_box;
    if (is_mandatory(b)) return true;
    if (k1 > 0u) {
      const uint uk = primary_key(b);
      if ((uk > ub_thresh.x) || (uk == ub_thresh.x && b >= ub_thresh.y)) return true;
    }
    if (k2 > 0u) {
      const uint mk = row_mid[b];
      if ((mk > mid_thresh.x) || (mk == mid_thresh.x && b >= mid_thresh.y)) return true;
    }
    return false;
  };

  const auto box_attended = [&](uint b) -> bool {
    if (b >= b_comp) return false;
    if (p.omit_box_plus1 != 0u && b + 1u == p.omit_box_plus1) return false;
    if (b < far_begin || b >= far_end) return true;
    return far_selected(b);
  };

  const uint open_sb_begin = b_comp * sub_per_box;
  const uint anchor_sb = anchor / kSubBlock;
  const uint ancestors = tree[row].ancestors;
  const uint history_words = min(p.mask_words, ((anchor + p.lane_cap) / kSubBlock + 32u) / 32u);
  const ulong mask_base = ulong(row) * p.mask_words;
  const uint total_sgs = DCBOX_SELECT_THREADS / 32u;
  for (uint w = sg; w < history_words; w += total_sgs) {
    const uint sb = w * 32u + lane;
    const uint b = sb / sub_per_box;
    const uint sb_lo = sb * kSubBlock;
    const uint sb_hi = sb_lo + kSubBlock;
    bool ancestor_sb = false;
    if (sb_hi > anchor) {
      const uint lo = sb_lo > anchor ? (sb_lo - anchor) : 0u;
      const uint hi = min(32u, sb_hi - anchor);
      if (lo < hi) {
        const uint hi_mask = hi == 32u ? 0xFFFFFFFFu : ((1u << hi) - 1u);
        const uint lo_mask = (1u << lo) - 1u;
        ancestor_sb = (ancestors & (hi_mask & ~lo_mask)) != 0u;
      }
    }
    const bool attended = (b < b_comp && box_attended(b)) || (sb >= open_sb_begin && sb < anchor_sb) || ancestor_sb;
    const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(attended)));
    if (lane == 0) out_mask[mask_base + w] = word;
  }

  if (tid == 0) row_masks[row] = ancestors;
}

template <bool IsInt8>
inline void dcbox_build_commit_impl(device const uint *retained_rows, device atomic_uint *invalid_tensor_fault,
                                    constant DcBoxCommitBuildParams &p, constant ulong *tables,
                                    threadgroup float *tg_max, threadgroup uint *tg_flag, uint2 group,
                                    uint tid, uint lane, uint sg) {
  const uint global_layer = group.x;
  const uint batch = group.y;
  if (global_layer >= p.global_layers || batch >= p.lanes) return;

  const uint retained = popcount(retained_rows[batch]);
  const uint first_box = p.committed[batch] / p.box_tokens;
  const uint end_box = (p.committed[batch] + retained) / p.box_tokens;
  if (first_box >= end_box) return;

  device const SplashKvPage *kv_table = splash_lane_buffer<const SplashKvPage>(tables, batch, 2, 0);
  device const SplashKvPage *index_table = splash_lane_buffer<const SplashKvPage>(tables, batch, 2, 1);
  const uint kv_offset = p.kv_layer_offset0 + global_layer * p.kv_layer_stride;
  const uint index_offset = global_layer * p.index_layer_bytes;
  for (uint box_id = first_box; box_id < end_box; ++box_id) {
    dcbox_build_box_impl<IsInt8>(nullptr, nullptr, nullptr, kv_table, index_table, nullptr,
                                 invalid_tensor_fault ? (invalid_tensor_fault + batch) : nullptr, p.box_tokens, box_id,
                                 0u, p.kv_extent_pages, kv_offset, index_offset, true, p.values_token_major != 0u,
                                 tg_max, tg_flag, tid, lane, sg);
  }
}

kernel void dcbox_build_commit_bf16(device const uint *retained_rows [[buffer(0)]],
                                    device atomic_uint *invalid_tensor_fault [[buffer(1)]],
                                    constant DcBoxCommitBuildParams &p [[buffer(2)]],
                                    constant ulong *tables [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_max[4];
  threadgroup uint tg_flag[4];
  dcbox_build_commit_impl<false>(retained_rows, invalid_tensor_fault, p, tables, tg_max, tg_flag, group, tid, lane, sg);
}

kernel void dcbox_build_commit_int8(device const uint *retained_rows [[buffer(0)]],
                                    device atomic_uint *invalid_tensor_fault [[buffer(1)]],
                                    constant DcBoxCommitBuildParams &p [[buffer(2)]],
                                    constant ulong *tables [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_max[4];
  threadgroup uint tg_flag[4];
  dcbox_build_commit_impl<true>(retained_rows, invalid_tensor_fault, p, tables, tg_max, tg_flag, group, tid, lane, sg);
}

kernel void dcbox_check_rows_bf16_finite(device const bfloat *values [[buffer(0)]],
                                         device const SplashLaneRows *lane_rows [[buffer(1)]],
                                         device atomic_uint *invalid_tensor_fault [[buffer(2)]],
                                         constant DcBoxRowFiniteCheckParams &p [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]],
                                         uint2 grid_size [[threads_per_grid]]) {
  const uint batch = gid.y;
  if (batch >= p.lanes) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (!lr.rows || ulong(lr.first) + lr.rows > p.total_rows) return;
  const ulong total = ulong(lr.rows) * p.width;
  device const bfloat *base = values + ulong(lr.first) * p.width;
  bool bad = false;
  for (ulong i = gid.x; i < total; i += grid_size.x) {
    if (!dcbox_is_finite_bf16(base[i])) {
      bad = true;
      break;
    }
  }
  if (bad) atomic_fetch_or_explicit(invalid_tensor_fault + batch, p.fault_bit, memory_order_relaxed);
}

kernel void dcbox_check_rows_f32_finite(device const float *values [[buffer(0)]],
                                        device const SplashLaneRows *lane_rows [[buffer(1)]],
                                        device atomic_uint *invalid_tensor_fault [[buffer(2)]],
                                        constant DcBoxRowFiniteCheckParams &p [[buffer(3)]],
                                        uint2 gid [[thread_position_in_grid]],
                                        uint2 grid_size [[threads_per_grid]]) {
  const uint batch = gid.y;
  if (batch >= p.lanes) return;
  const SplashLaneRows lr = lane_rows[batch];
  if (!lr.rows || ulong(lr.first) + lr.rows > p.total_rows) return;
  const ulong total = ulong(lr.rows) * p.width;
  device const float *base = values + ulong(lr.first) * p.width;
  bool bad = false;
  for (ulong i = gid.x; i < total; i += grid_size.x) {
    if (!dcbox_is_finite_f32(base[i])) {
      bad = true;
      break;
    }
  }
  if (bad) atomic_fetch_or_explicit(invalid_tensor_fault + batch, p.fault_bit, memory_order_relaxed);
}
