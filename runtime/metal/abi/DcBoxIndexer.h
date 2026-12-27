#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"

#define DCBOX_HEAD_DIM 128u
#define DCBOX_KV_HEADS 2u
#define DCBOX_QUERY_HEADS 32u
#define DCBOX_GQA_GROUP 16u
#define DCBOX_SUB_BLOCK_TOKENS 4u

#define DCBOX_FLAG_MANDATORY_H0 1u
#define DCBOX_FLAG_MANDATORY_H1 2u

#define DCBOX_FAULT_NONE 0u
#define DCBOX_FAULT_NONFINITE_Q 1u
#define DCBOX_FAULT_NONFINITE_K 2u
#define DCBOX_FAULT_NONFINITE_V 4u
#define DCBOX_FAULT_NONFINITE_OUT 8u
#define DCBOX_FAULT_NONFINITE_BOX 16u

#define DCBOX_RADIX_PASS0_BITS 11u
#define DCBOX_RADIX_PASS1_BITS 11u
#define DCBOX_RADIX_PASS2_BITS 10u
#define DCBOX_RADIX_BINS (1u << DCBOX_RADIX_PASS0_BITS)

#define DCBOX_BUILD_THREADS 128u
#define DCBOX_SCORE_THREADS 128u
#define DCBOX_SELECT_THREADS 1024u

#define DCBOX_MANDATORY_KEY 0xFFFFFFFFu
#define DCBOX_MASKED_KEY 0x00000000u

#define DCBOX_MODE_UNION 0u
#define DCBOX_MODE_UB 1u
#define DCBOX_MODE_MID 2u
#define DCBOX_MODE_SHUFFLED 3u
#define DCBOX_MODE_ALL 4u

// 528 B = 33 * 16 B: outward quantized key bounds for both KV heads of one global layer and box.
struct alignas(16) DcBoxLayerPair {
  int8_t b_min[DCBOX_KV_HEADS][DCBOX_HEAD_DIM];
  int8_t b_max[DCBOX_KV_HEADS][DCBOX_HEAD_DIM];
#ifdef __METAL_VERSION__
  half scale[DCBOX_KV_HEADS];
#else
  uint16_t scale[DCBOX_KV_HEADS];
#endif
  uint16_t flags;
  uint16_t pad[5];
};

static_assert(sizeof(DcBoxLayerPair) == 528 && alignof(DcBoxLayerPair) == 16,
              "DcBoxLayerPair is 528 bytes and 16-byte aligned on both sides");

struct DcBoxBuildParams {
  uint32_t box_tokens;
  uint32_t first_box;
  uint32_t box_count;
  uint32_t kv_extent_pages;
  uint32_t kv_layer_offset;
  uint32_t index_offset;
  uint32_t use_page_table;
  uint32_t values_token_major;
};

static_assert(sizeof(DcBoxBuildParams) == 32,
              "DcBoxBuildParams is 32 bytes on both sides");

struct DcBoxScoreParams {
  uint32_t rows;
  uint32_t total_boxes;
  uint32_t score_stride;
  uint32_t box_tokens;
  uint32_t first_query_position;
  uint32_t causal_clip;
  uint32_t index_offset;
  uint32_t use_page_table;
  uint32_t layers;
  uint32_t box_stride;
  uint32_t query_layer_stride;
  uint32_t score_layer_stride;
  // When non-zero, queries are stored in PagedAttention staged layout [kv_head][row][local_head][dim]
  // with `query_kv_head_stride` rows between KV head 0 and KV head 1; when 0, flat [row][q_head][dim].
  uint32_t query_kv_head_stride;
  uint32_t pad[3];
};

static_assert(sizeof(DcBoxScoreParams) == 64,
              "DcBoxScoreParams is 64 bytes on both sides");

struct DcBoxTreeScoreParams {
  uint32_t lanes;
  uint32_t lane_cap;
  uint32_t score_stride;
  uint32_t box_tokens;
  uint32_t index_offset;
  uint32_t pad[3];
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t stage_row[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t chunk_stride[SPLASH_MAXIMUM_BATCH_WIDTH];
};

struct DcBoxTreeSelectParams {
  uint32_t lanes;
  uint32_t lane_cap;
  uint32_t score_stride;
  uint32_t box_tokens;
  uint32_t sink_boxes;
  uint32_t hot_boxes;
  uint32_t k_far;
  uint32_t mask_words;
  uint32_t selection_mode;
  uint32_t omit_box_plus1;
  uint32_t pad[2];
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

struct DcBoxCommitBuildParams {
  uint32_t lanes;
  uint32_t global_layers;
  uint32_t box_tokens;
  uint32_t kv_extent_pages;
  uint32_t kv_layer_offset0;
  uint32_t kv_layer_stride;
  uint32_t index_layer_bytes;
  uint32_t values_token_major;
  uint32_t committed[SPLASH_MAXIMUM_BATCH_WIDTH];
};

struct DcBoxRowFiniteCheckParams {
  uint32_t width;
  uint32_t fault_bit;
  uint32_t lanes;
  uint32_t total_rows;
};

static_assert(sizeof(DcBoxRowFiniteCheckParams) == 16,
              "DcBoxRowFiniteCheckParams is 16 bytes on both sides");

struct DcBoxSelectParams {
  uint32_t rows;
  uint32_t total_boxes;
  uint32_t score_stride;
  uint32_t box_tokens;
  uint32_t first_query_position;
  uint32_t causal_clip;
  uint32_t sink_boxes;
  uint32_t hot_boxes;
  uint32_t k_far;
  uint32_t mask_words;
  uint32_t out_subblock_stride;
  uint32_t include_open_box;
  uint32_t layers;
  uint32_t score_layer_stride;
  uint32_t mask_layer_stride;
  uint32_t subblock_layer_stride;
  uint32_t selection_mode;
  uint32_t omit_box_plus1;
  uint32_t pad[2];
};

static_assert(sizeof(DcBoxSelectParams) == 80,
              "DcBoxSelectParams is 80 bytes on both sides");

struct DcBoxFiniteCheckParams {
  uint32_t elements;
  uint32_t fault_bit;
  uint32_t lanes;
  uint32_t lane_stride;
};

static_assert(sizeof(DcBoxFiniteCheckParams) == 16,
              "DcBoxFiniteCheckParams is 16 bytes on both sides");
