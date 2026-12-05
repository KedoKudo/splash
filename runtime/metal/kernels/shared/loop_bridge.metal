#include "metal/abi/KernelABI.h"
#include "metal/abi/LoopBridge.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// The loop bridge (metal/abi/LoopBridge.h): what a loop adapter of a Qwen4
// target runs between the passes of its loop (model/Qwen4Exp.hpp Qwen4Loop).
// The residual streams are fp32 [rows][streams][hidden]; the low-rank
// projections between these kernels read and write bf16 rows. Each kernel is
// compiled for kStreams streams of a width of HYPER_CONNECTION_NORM_WIDTHS, a
// thread holding its values of every stream, and takes every load of a row
// before the row's sums: a kernel that writes the streams it read writes
// them after every thread has read its own.

// The mean of squares over a stream's values, from every thread's sums.
template <uint kHidden>
inline void loop_bridge_means(thread float (&sums)[kStreams], threadgroup float *scratch, uint lane, uint sg) {
  reduce_streams(sums, kStreams, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) sums[s] = sums[s] / kHidden + kRmsEpsilon;
}

// Each stream's RMS norm times the norm's multipliers (1 + w), as bf16 into
// the row's values from p.column on: the input of a low-rank projection.
template <uint kHidden>
inline void loop_bridge_norm_row(device const float *streams, device const float *norm, device bfloat *normalized,
                                 constant LoopBridgeNormParams &p, uint row, uint tid, uint lane, uint sg,
                                 threadgroup float *scratch) {
  constexpr uint kValues = kHidden / kRowThreads; // per thread and stream
  static_assert(kHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  device const float *x = streams + ulong(row) * kStreams * kHidden;
  float xs[kStreams][kValues];
  float means[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      xs[s][i] = x[s * kHidden + tid + i * kRowThreads];
      means[s] += xs[s][i] * xs[s][i];
    }
  loop_bridge_means<kHidden>(means, scratch, lane, sg);
  device bfloat *out = normalized + ulong(row) * p.stride + p.column;
  for (uint s = 0; s < kStreams; ++s) {
    const float scale = rsqrt(means[s]);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      out[c] = bfloat(xs[s][i] * scale * norm[c]);
    }
  }
}

// A later pass's workspace entry of a row. Of the anchor a (the streams
// before the loop), the streams s the pass before left and the low-rank
// projection d of both, each stream of the pass starts as
//   a + blend (n rms(a) / rms(n) - a) + gain d rms(a) / rms(d),
// n the stream's RMS norm of s times the norm's multipliers, and rms(x)
// sqrt(mean(x^2) + epsilon): the pass before's stream and the projection each
// at the anchor's scale. It keeps s as the pass before's streams, which the
// pass's mixers read, and writes the pass's start over it.
template <uint kHidden>
inline void loop_bridge_entry_row(device const float *anchor, device float *streams, device float *previous,
                                  device const float *norm, device const bfloat *delta, device const float *gates,
                                  constant LoopBridgeParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kValues = kHidden / kRowThreads; // per thread and stream
  if (row >= p.rows) return;
  const uint width = kStreams * kHidden;
  const ulong base = ulong(row) * width;
  float as[kStreams][kValues], ns[kStreams][kValues], ds[kStreams][kValues];
  float anchorMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float previousMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float deltaMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      as[s][i] = anchor[base + c];
      ns[s][i] = streams[base + c];
      ds[s][i] = float(delta[base + c]);
      anchorMeans[s] += as[s][i] * as[s][i];
      previousMeans[s] += ns[s][i] * ns[s][i];
      deltaMeans[s] += ds[s][i] * ds[s][i];
    }
  loop_bridge_means<kHidden>(anchorMeans, scratch, lane, sg);
  loop_bridge_means<kHidden>(previousMeans, scratch, lane, sg);
  loop_bridge_means<kHidden>(deltaMeans, scratch, lane, sg);
  float normedMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s) {
    const float scale = rsqrt(previousMeans[s]);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      previous[base + c] = ns[s][i];
      ns[s][i] = ns[s][i] * scale * norm[c];
      normedMeans[s] += ns[s][i] * ns[s][i];
    }
  }
  loop_bridge_means<kHidden>(normedMeans, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float anchorRms = sqrt(anchorMeans[s]);
    const float normedScale = anchorRms / sqrt(normedMeans[s]), deltaScale = anchorRms / sqrt(deltaMeans[s]);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      const float a = as[s][i];
      streams[base + c] = a + gates[c] * (ns[s][i] * normedScale - a) + gates[width + c] * (ds[s][i] * deltaScale);
    }
  }
}

// A cross-pass mixer of a row: each of the pass's streams x becomes
//   scale x + gain d rms(x) / rms(d),
// d the low-rank projection of the pass before's streams, at the stream's
// own scale.
template <uint kHidden>
inline void loop_bridge_mixer_row(device float *streams, device const bfloat *delta, device const float *gates,
                                  constant LoopBridgeParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kValues = kHidden / kRowThreads; // per thread and stream
  if (row >= p.rows) return;
  const uint width = kStreams * kHidden;
  const ulong base = ulong(row) * width;
  float xs[kStreams][kValues], ds[kStreams][kValues];
  float streamMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float deltaMeans[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      xs[s][i] = streams[base + c];
      ds[s][i] = float(delta[base + c]);
      streamMeans[s] += xs[s][i] * xs[s][i];
      deltaMeans[s] += ds[s][i] * ds[s][i];
    }
  loop_bridge_means<kHidden>(streamMeans, scratch, lane, sg);
  loop_bridge_means<kHidden>(deltaMeans, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float deltaScale = sqrt(streamMeans[s]) / sqrt(deltaMeans[s]);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * kHidden + tid + i * kRowThreads;
      streams[base + c] = gates[c] * xs[s][i] + gates[width + c] * (ds[s][i] * deltaScale);
    }
  }
}

#define LOOP_BRIDGE_ROW                                                                                          \
  uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]

#define LOOP_BRIDGE_KERNELS(hidden)                                                                              \
  kernel void loop_bridge_norm_##hidden(                                                                          \
      device const float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                         \
      device bfloat *normalized [[buffer(2)]], constant LoopBridgeNormParams &p [[buffer(3)]],                    \
      LOOP_BRIDGE_ROW) {                                                                                          \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    loop_bridge_norm_row<hidden>(streams, norm, normalized, p, row, tid, lane, sg, scratch);                      \
  }                                                                                                               \
  kernel void loop_bridge_entry_##hidden(                                                                         \
      device const float *anchor [[buffer(0)]], device float *streams [[buffer(1)]],                             \
      device float *previous [[buffer(2)]], device const float *norm [[buffer(3)]],                              \
      device const bfloat *delta [[buffer(4)]], device const float *gates [[buffer(5)]],                         \
      constant LoopBridgeParams &p [[buffer(6)]], LOOP_BRIDGE_ROW) {                                              \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    loop_bridge_entry_row<hidden>(anchor, streams, previous, norm, delta, gates, p, row, tid, lane, sg,           \
                                  scratch);                                                                       \
  }                                                                                                               \
  kernel void loop_bridge_mixer_##hidden(                                                                         \
      device float *streams [[buffer(0)]], device const bfloat *delta [[buffer(1)]],                             \
      device const float *gates [[buffer(2)]], constant LoopBridgeParams &p [[buffer(3)]], LOOP_BRIDGE_ROW) {     \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    loop_bridge_mixer_row<hidden>(streams, delta, gates, p, row, tid, lane, sg, scratch);                         \
  }

HYPER_CONNECTION_NORM_WIDTHS(LOOP_BRIDGE_KERNELS)

#undef LOOP_BRIDGE_KERNELS
#undef LOOP_BRIDGE_ROW

// The anchor: a copy of the streams before the loop's first layer, which
// every later pass's entry reads.
kernel void loop_bridge_keep(device const float *streams [[buffer(0)]], device float *anchor [[buffer(1)]],
                             constant LoopBridgeParams &p [[buffer(2)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * kStreams * p.hidden + d;
  for (uint s = 0; s < kStreams; ++s) anchor[base + s * p.hidden] = streams[base + s * p.hidden];
}
