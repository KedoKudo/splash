#pragma once

// The loop bridge (kernels/shared/loop_bridge.metal): what a loop adapter of
// a Qwen4 target runs between the passes of its loop (model/Qwen4Exp.hpp
// Qwen4Loop), over the hyper-connected residual streams (ops::HyperShape):
// the anchor's copy, the norms that feed its low-rank projections, a later
// pass's workspace entry and its cross-pass mixers. The target
// (model/Qwen4ExpTarget.cpp) composes them with the projections, which are
// float projections (ops::addGgufFloat).

#include "metal/CommandGraph.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Normalization.hpp"
#include "ops/RowCopy.hpp"

#include <cstdint>

namespace splash::ops {

struct LoopBridge final {
  // anchor[r] = streams[r]: the streams before the loop's first layer.
  static void addKeep(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer anchor,
                      HyperShape shape, uint32_t rows);
  // Each stream's RMS norm times `norm` (F32 multipliers, 1 + w) of `rows`
  // rows, as bf16 into `normalized` at `to`: from to.column on of rows of
  // to.stride values.
  static void addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                      metal::MetalBuffer normalized, RowRegion to, HyperShape shape, uint32_t rows);
  // A later pass's workspace entry: of the anchor a, the streams s the pass
  // before left (`streams`) and the low-rank projection d of both (`delta`,
  // bf16), each stream of the pass starts as
  //   a + blend (n rms(a) / rms(n) - a) + gain d rms(a) / rms(d),
  // n the stream's RMS norm of s times `norm`, rms(x) sqrt(mean(x^2) +
  // epsilon), and `gates` the pass's blend then gain (F32, a value a stream
  // value each). Writes s into `previous` and the pass's start into
  // `streams`.
  static void addEntry(metal::CommandGraph &graph, metal::MetalBuffer anchor, metal::MetalBuffer streams,
                       metal::MetalBuffer previous, const NormWeights &norm, metal::MetalBuffer delta,
                       metal::MetalBuffer gates, HyperShape shape, uint32_t rows);
  // A cross-pass mixer, in place: each stream x becomes
  //   scale x + gain d rms(x) / rms(d),
  // d the low-rank projection of the pass before's streams (`delta`, bf16)
  // and `gates` the pass's scale then gain (F32).
  static void addMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                       metal::MetalBuffer gates, HyperShape shape, uint32_t rows);
};

} // namespace splash::ops
