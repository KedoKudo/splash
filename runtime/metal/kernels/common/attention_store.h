#pragma once

#include "metal/abi/DcBoxIndexer.h"
#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_q4.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// One row's key and value of one KV head: a threadgroup of HeadDim threads, one per dimension. INT8 pages scale each
// row and head by its largest magnitude over 127.

// INT8's maxima, one per simdgroup for the keys, then the values; the other formats need none.
#define SPLASH_STORE_MAXIMA_int8_t(HeadDim) threadgroup float maxima[2 * ((HeadDim) / 32)];
#define SPLASH_STORE_MAXIMA_bfloat(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvNvfp4(HeadDim) threadgroup float *maxima = nullptr;
#define SPLASH_STORE_MAXIMA_SplashKvQ4(HeadDim) threadgroup float *maxima = nullptr;

inline bool splash_is_finite_bf16(bfloat x) {
  return (as_type<ushort>(x) & 0x7F80u) != 0x7F80u;
}

inline bool splash_is_finite_f32(float x) {
  return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

template <uint HeadDim>
inline uint splash_any_fault(bool local_fault, threadgroup float *scratch, uint simd_lane, uint simd_group) {
  constexpr uint Groups = HeadDim / 32;
  const uint sg_any = simd_any(local_fault) ? 1u : 0u;
  if (simd_lane == 0) scratch[simd_group] = float(sg_any);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any = 0u;
#pragma unroll
  for (uint group = 0; group < Groups; ++group)
    any |= (scratch[group] != 0.0f) ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return any;
}

template <uint HeadDim>
inline float2 splash_store_maxima(float key, float value, threadgroup float *maxima, uint simd_lane,
                                  uint simd_group) {
  constexpr uint Groups = HeadDim / 32;
  const float key_maximum = simd_max(abs(key)), value_maximum = simd_max(abs(value));
  if (simd_lane == 0) {
    maxima[simd_group] = key_maximum;
    maxima[Groups + simd_group] = value_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 maximum = 0.0f;
#pragma unroll
  for (uint group = 0; group < Groups; ++group)
    maximum = max(maximum, float2(maxima[group], maxima[Groups + group]));
  return maximum;
}

inline char splash_store_code(float value, float maximum) {
  return maximum == 0.0f ? char(0) : char(clamp(int(rint(value * 127.0f / maximum)), -127, 127));
}

inline SplashKvPage splash_store_page(device const SplashKvPage *page_table, constant SplashAttentionSequence &sequence,
                                      uint row) {
  return page_table[(sequence.committed_tokens + row) / SplashKvPageTokens];
}

template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor, bool CheckFinite = false>
__attribute__((always_inline)) inline void splash_store_kv_slot(
    SplashKvPage page, constant SplashAttentionSequence &sequence, SplashKvLayer kv, threadgroup float *maxima,
    uint head, uint row, bfloat key, bfloat value, uint dimension, uint simd_lane, uint simd_group,
    threadgroup float *fault_scratch = nullptr, device atomic_uint *invalid_tensor_fault = nullptr) {
  if constexpr (CheckFinite) {
    const uint bad_k = splash_any_fault<HeadDim>(!splash_is_finite_bf16(key), fault_scratch, simd_lane, simd_group);
    const uint bad_v = splash_any_fault<HeadDim>(!splash_is_finite_bf16(value), fault_scratch, simd_lane, simd_group);
    if (bad_k || bad_v) {
      if (dimension == 0 && invalid_tensor_fault) {
        const uint bits = (bad_k ? DCBOX_FAULT_NONFINITE_K : 0u) | (bad_v ? DCBOX_FAULT_NONFINITE_V : 0u);
        atomic_fetch_or_explicit(invalid_tensor_fault, bits, memory_order_relaxed);
      }
      return;
    }
  }
  const SplashKvPageTensors<CacheElement> slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(kv, head).page(page);
  const uint page_token = (sequence.committed_tokens + row) % SplashKvPageTokens;
  using Format = SplashKvFormat<CacheElement>;
  if constexpr (Format::ScaleBlock) {
    static_assert(Format::DataBits == 4, "a byte holds a pair of codes");
    static_assert(ValuesTokenMajor == is_same<CacheElement, SplashKvNvfp4>::value, "packed value order");
    const auto quantize = [](bfloat x) {
      if constexpr (is_same<CacheElement, SplashKvQ4>::value) return splash_q4_quantize_lane(x);
      else return splash_nvfp4_quantize_lane(x);
    };
    const auto k = quantize(key), v = quantize(value);
    const uint key_pair = simd_shuffle_xor(k.code, 1), value_pair = simd_shuffle_xor(v.code, 1);
    if (dimension % 2 == 0) {
      const ulong ki = splash_kv_key_index<HeadDim / 2>(page_token, dimension / 2);
      const ulong vi = splash_kv_value_index<HeadDim / 2, ValuesTokenMajor>(page_token, dimension / 2);
      slab.keys[ki] = uchar(k.code | key_pair << 4);
      slab.values[vi] = uchar(v.code | value_pair << 4);
    }
    if (dimension % Format::ScaleBlock == 0) {
      const uint scale = page_token * (HeadDim / Format::ScaleBlock) + dimension / Format::ScaleBlock;
      using Scale = typename Format::Scale;
      slab.key_scales[scale] = Scale(k.scale);
      slab.value_scales[scale] = Scale(v.scale);
    }
  } else {
    static_assert(splash_kv_element_per_dimension<CacheElement>(), "a format of one element a dimension");
    constexpr bool InBlocks = splash_kv_in_blocks<CacheElement, ValuesTokenMajor>();
    const ulong key_index = splash_kv_key_index<HeadDim, InBlocks>(page_token, dimension);
    const ulong value_index = splash_kv_value_index<HeadDim, ValuesTokenMajor, InBlocks>(page_token, dimension);
    if constexpr (!SplashKvFormat<CacheElement>::TokenScales) {
      slab.keys[key_index] = key;
      slab.values[value_index] = value;
    } else {
      const float2 maximum = splash_store_maxima<HeadDim>(float(key), float(value), maxima, simd_lane, simd_group);
      slab.keys[key_index] = splash_store_code(float(key), maximum.x);
      slab.values[value_index] = splash_store_code(float(value), maximum.y);
      if (dimension == 0) {
        slab.key_scales[page_token] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
        slab.value_scales[page_token] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
      }
    }
  }
}
