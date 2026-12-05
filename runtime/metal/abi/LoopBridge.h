#pragma once

// Parameters of the loop bridge kernels (kernels/shared/loop_bridge.metal,
// ops/LoopBridge.cpp): what a loop adapter of a Qwen4 target
// (model/Qwen4Exp.hpp Qwen4Loop) runs between the passes of its loop, over
// the residual of HYPER_CONNECTION_MAXIMUM_STREAMS fp32 streams a row
// (metal/abi/HyperConnection.h), a threadgroup of
// HYPER_CONNECTION_ROW_THREADS threads per row.
#include "metal/abi/HyperConnection.h"

// Its kernels are compiled for the widths the hyper-connection norm's are
// (HYPER_CONNECTION_NORM_WIDTHS): loop_bridge_norm_w, loop_bridge_entry_w and
// loop_bridge_mixer_w for each width w.

// The norm of `rows` rows' streams (loop_bridge_norm): each stream's RMS norm
// times the norm's multipliers, as bf16 from column `column` of rows of
// `stride` values.
struct LoopBridgeNormParams {
  uint32_t rows;
  uint32_t stride;
  uint32_t column;
};

static_assert(sizeof(LoopBridgeNormParams) == 12, "loop bridge norm parameters are 12 bytes on both sides");

// `rows` rows of streams of `hidden` values each: the anchor's copy
// (loop_bridge_keep), a pass's workspace entry (loop_bridge_entry) and a
// cross-pass mixer (loop_bridge_mixer).
struct LoopBridgeParams {
  uint32_t rows;
  uint32_t hidden;
};

static_assert(sizeof(LoopBridgeParams) == 8, "loop bridge parameters are 8 bytes on both sides");
