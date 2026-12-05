#include "ops/LoopBridge.hpp"

#include "metal/abi/LoopBridge.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

// The kernels are compiled for the streams and widths the hyper-connection
// norm's are.
void requireShape(HyperShape shape, uint32_t rows) {
  if (!rows || shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no loop bridge kernel for the shape");
}

std::string kernel(const char *name, HyperShape shape) { return std::string(name) + std::to_string(shape.hidden); }

uint64_t streamBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t deltaBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(uint16_t); }
// A pass's two gates, a value a stream value each.
uint64_t gateBytes(HyperShape shape) { return uint64_t{2} * shape.width() * sizeof(float); }

void requireNorm(const NormWeights &norm, HyperShape shape) {
  if (!norm.float32) throw std::invalid_argument("the loop bridge norm is not F32");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "loop bridge norm");
}

} // namespace

void LoopBridge::addKeep(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer anchor,
                         HyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(streams, streamBytes(shape, rows), "loop bridge streams");
  requireBytes(anchor, streamBytes(shape, rows), "loop bridge anchor");
  graph.add("loop_bridge_keep", {std::move(streams), std::move(anchor)}, LoopBridgeParams{rows, shape.hidden},
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

void LoopBridge::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                         metal::MetalBuffer normalized, RowRegion to, HyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  if (to.row || uint64_t{to.column} + shape.width() > to.stride)
    throw std::invalid_argument("invalid loop bridge norm rows");
  requireNorm(norm, shape);
  requireBytes(streams, streamBytes(shape, rows), "loop bridge streams");
  requireBytes(normalized, uint64_t{rows} * to.stride * sizeof(uint16_t), "loop bridge normalized");
  graph.add(kernel("loop_bridge_norm_", shape), {std::move(streams), norm.buffer, std::move(normalized)},
            LoopBridgeNormParams{rows, to.stride, to.column}, {rows, 1, 1}, {kThreads, 1, 1});
}

void LoopBridge::addEntry(metal::CommandGraph &graph, metal::MetalBuffer anchor, metal::MetalBuffer streams,
                          metal::MetalBuffer previous, const NormWeights &norm, metal::MetalBuffer delta,
                          metal::MetalBuffer gates, HyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireNorm(norm, shape);
  requireBytes(anchor, streamBytes(shape, rows), "loop bridge anchor");
  requireBytes(streams, streamBytes(shape, rows), "loop bridge streams");
  requireBytes(previous, streamBytes(shape, rows), "loop bridge previous");
  requireBytes(delta, deltaBytes(shape, rows), "loop bridge delta");
  requireBytes(gates, gateBytes(shape), "loop bridge gates");
  graph.add(kernel("loop_bridge_entry_", shape),
            {std::move(anchor), std::move(streams), std::move(previous), norm.buffer, std::move(delta),
             std::move(gates)},
            LoopBridgeParams{rows, shape.hidden}, {rows, 1, 1}, {kThreads, 1, 1});
}

void LoopBridge::addMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                          metal::MetalBuffer gates, HyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(streams, streamBytes(shape, rows), "loop bridge streams");
  requireBytes(delta, deltaBytes(shape, rows), "loop bridge delta");
  requireBytes(gates, gateBytes(shape), "loop bridge gates");
  graph.add(kernel("loop_bridge_mixer_", shape), {std::move(streams), std::move(delta), std::move(gates)},
            LoopBridgeParams{rows, shape.hidden}, {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
