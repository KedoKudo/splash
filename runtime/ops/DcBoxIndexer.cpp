#include "ops/DcBoxIndexer.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/LaneRows.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

void requireValidBoxTokens(uint32_t boxTokens) {
  if (boxTokens != 16 && boxTokens != 32) {
    throw std::invalid_argument("DC-Box width must be 16 or 32 tokens");
  }
}

uint32_t scoreBoxGroups(uint32_t totalBoxes) noexcept {
  if (!totalBoxes) return 1;
  constexpr uint32_t kTargetBoxesPerGroup = 64;
  return std::max<uint32_t>(1, (totalBoxes + kTargetBoxesPerGroup - 1) / kTargetBoxesPerGroup);
}

} // namespace

std::string DcBoxIndexer::faultDescription(uint32_t faultWord) {
  if (faultWord == DCBOX_FAULT_NONE) return "none";
  std::string out;
  const auto append = [&](uint32_t bit, const char *name) {
    if ((faultWord & bit) == 0u) return;
    if (!out.empty()) out += "|";
    out += name;
  };
  append(DCBOX_FAULT_NONFINITE_Q, "nonfinite_q");
  append(DCBOX_FAULT_NONFINITE_K, "nonfinite_k");
  append(DCBOX_FAULT_NONFINITE_V, "nonfinite_v");
  append(DCBOX_FAULT_NONFINITE_OUT, "nonfinite_out");
  append(DCBOX_FAULT_NONFINITE_BOX, "nonfinite_box");
  return out.empty() ? "unknown" : out;
}

void DcBoxIndexer::addBuildBf16(metal::CommandGraph &graph, metal::MetalBuffer keysFlat,
                                metal::MetalBuffer kvPageTable, metal::MetalBuffer indexPageTable,
                                metal::MetalBuffer boxesOut, metal::MetalBuffer invalidTensorFault,
                                const DcBoxBuildRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.boxCount) return;
  requireBytes(invalidTensorFault, sizeof(uint32_t), "DC-Box invalid tensor fault");
  if (!request.usePageTable) {
    const uint64_t endTokens = uint64_t{request.firstBox + request.boxCount} * request.boxTokens;
    requireBytes(keysFlat, endTokens * DCBOX_KV_HEADS * DCBOX_HEAD_DIM * sizeof(uint16_t), "DC-Box bf16 keys");
    requireBytes(boxesOut, uint64_t{request.boxCount} * sizeof(DcBoxLayerPair), "DC-Box output");
  }
  const DcBoxBuildParams params{
      .box_tokens = request.boxTokens,
      .first_box = request.firstBox,
      .box_count = request.boxCount,
      .kv_extent_pages = request.kvExtentPages,
      .kv_layer_offset = request.kvLayerOffset,
      .index_offset = request.indexOffset,
      .use_page_table = request.usePageTable ? 1u : 0u,
      .values_token_major = request.valuesTokenMajor ? 1u : 0u,
  };
  if (!keysFlat) keysFlat = kvPageTable;
  if (!kvPageTable) kvPageTable = keysFlat;
  if (!indexPageTable) indexPageTable = boxesOut ? boxesOut : keysFlat;
  if (!boxesOut) boxesOut = indexPageTable;
  graph.add("dcbox_build_bf16",
            {std::move(keysFlat), std::move(kvPageTable), std::move(indexPageTable), std::move(boxesOut),
             std::move(invalidTensorFault)},
            params, {request.boxCount, 1, 1}, {DCBOX_BUILD_THREADS, 1, 1});
}

void DcBoxIndexer::addBuildInt8(metal::CommandGraph &graph, metal::MetalBuffer keysFlat,
                                metal::MetalBuffer keyScalesFlat, metal::MetalBuffer kvPageTable,
                                metal::MetalBuffer indexPageTable, metal::MetalBuffer boxesOut,
                                metal::MetalBuffer invalidTensorFault, const DcBoxBuildRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.boxCount) return;
  requireBytes(invalidTensorFault, sizeof(uint32_t), "DC-Box invalid tensor fault");
  if (!request.usePageTable) {
    const uint64_t endTokens = uint64_t{request.firstBox + request.boxCount} * request.boxTokens;
    requireBytes(keysFlat, endTokens * DCBOX_KV_HEADS * DCBOX_HEAD_DIM * sizeof(int8_t), "DC-Box int8 keys");
    requireBytes(keyScalesFlat, endTokens * DCBOX_KV_HEADS * sizeof(float), "DC-Box int8 key scales");
    requireBytes(boxesOut, uint64_t{request.boxCount} * sizeof(DcBoxLayerPair), "DC-Box output");
  }
  const DcBoxBuildParams params{
      .box_tokens = request.boxTokens,
      .first_box = request.firstBox,
      .box_count = request.boxCount,
      .kv_extent_pages = request.kvExtentPages,
      .kv_layer_offset = request.kvLayerOffset,
      .index_offset = request.indexOffset,
      .use_page_table = request.usePageTable ? 1u : 0u,
      .values_token_major = request.valuesTokenMajor ? 1u : 0u,
  };
  if (!keysFlat) keysFlat = kvPageTable;
  if (!keyScalesFlat) keyScalesFlat = keysFlat;
  if (!kvPageTable) kvPageTable = keysFlat;
  if (!indexPageTable) indexPageTable = boxesOut ? boxesOut : keysFlat;
  if (!boxesOut) boxesOut = indexPageTable;
  graph.add("dcbox_build_int8",
            {std::move(keysFlat), std::move(keyScalesFlat), std::move(kvPageTable), std::move(indexPageTable),
             std::move(boxesOut), std::move(invalidTensorFault)},
            params, {request.boxCount, 1, 1}, {DCBOX_BUILD_THREADS, 1, 1});
}

void DcBoxIndexer::addScore(metal::CommandGraph &graph, metal::MetalBuffer queries,
                            metal::MetalBuffer boxesFlat, metal::MetalBuffer indexPageTable,
                            metal::MetalBuffer ubKeysOut, metal::MetalBuffer midKeysOut,
                            metal::MetalBuffer invalidTensorFault, const DcBoxScoreRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.rows || !request.layers) throw std::invalid_argument("invalid DC-Box score shape");
  const uint32_t scoreStride = request.scoreStride ? request.scoreStride : request.totalBoxes;
  if (scoreStride < request.totalBoxes) {
    throw std::invalid_argument("DC-Box score stride is narrower than totalBoxes");
  }
  requireBytes(invalidTensorFault, sizeof(uint32_t), "DC-Box invalid tensor fault");
  const uint32_t queryLayerStride =
      request.queryLayerStride ? request.queryLayerStride : request.rows * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM;
  const uint32_t scoreLayerStride =
      request.scoreLayerStride ? request.scoreLayerStride : request.rows * scoreStride;
  uint32_t layerStride = 0;
  if (request.usePageTable) {
    if (request.layers > 1) {
      if (request.pagedLayerByteStride == 0 ||
          request.pagedLayerByteStride % alignof(DcBoxLayerPair) != 0 ||
          request.pagedLayerByteStride < uint64_t{request.totalBoxes} * sizeof(DcBoxLayerPair)) {
        throw std::invalid_argument(
            "DC-Box paged multi-layer score requires an explicit aligned pagedLayerByteStride");
      }
    }
    layerStride = request.pagedLayerByteStride;
  } else {
    layerStride = request.boxStride ? request.boxStride : request.totalBoxes;
    if (layerStride < request.totalBoxes) {
      throw std::invalid_argument("DC-Box flat boxStride is smaller than totalBoxes");
    }
  }

  const uint64_t requiredQueryElems =
      request.queryKvHeadStride
          ? (uint64_t{request.layers - 1} * queryLayerStride +
             (uint64_t{request.queryKvHeadStride} + request.rows) * DCBOX_GQA_GROUP * DCBOX_HEAD_DIM)
          : (uint64_t{request.layers} * queryLayerStride);
  requireBytes(queries, requiredQueryElems * sizeof(uint16_t), "DC-Box queries");
  if (!request.usePageTable && request.totalBoxes) {
    requireBytes(boxesFlat, uint64_t{request.layers} * layerStride * sizeof(DcBoxLayerPair), "DC-Box boxes");
  }
  if (scoreStride) {
    requireBytes(ubKeysOut, uint64_t{request.layers} * scoreLayerStride * sizeof(uint32_t), "DC-Box ub keys");
    requireBytes(midKeysOut, uint64_t{request.layers} * scoreLayerStride * sizeof(uint32_t), "DC-Box mid keys");
  }

  const DcBoxScoreParams params{
      .rows = request.rows,
      .total_boxes = request.totalBoxes,
      .score_stride = scoreStride,
      .box_tokens = request.boxTokens,
      .first_query_position = request.firstQueryPosition,
      .causal_clip = request.causalClip ? 1u : 0u,
      .index_offset = request.indexOffset,
      .use_page_table = request.usePageTable ? 1u : 0u,
      .layers = request.layers,
      .box_stride = layerStride,
      .query_layer_stride = queryLayerStride,
      .score_layer_stride = scoreLayerStride,
      .query_kv_head_stride = request.queryKvHeadStride,
      .pad = {0, 0, 0},
  };
  if (!boxesFlat) boxesFlat = indexPageTable ? indexPageTable : invalidTensorFault;
  if (!indexPageTable) indexPageTable = boxesFlat;
  if (!ubKeysOut) ubKeysOut = invalidTensorFault;
  if (!midKeysOut) midKeysOut = invalidTensorFault;
  graph.add("dcbox_score_gqa",
            {std::move(queries), std::move(boxesFlat), std::move(indexPageTable), std::move(ubKeysOut),
             std::move(midKeysOut), std::move(invalidTensorFault)},
            params, {scoreBoxGroups(request.totalBoxes), request.rows, request.layers},
            {DCBOX_SCORE_THREADS, 1, 1});
}

void DcBoxIndexer::addSelect(metal::CommandGraph &graph, metal::MetalBuffer ubKeys, metal::MetalBuffer midKeys,
                             metal::MetalBuffer outMask, metal::MetalBuffer outSubblocks,
                             metal::MetalBuffer outSubblockCounts, metal::MetalBuffer mandatoryOverflows,
                             const DcBoxSelectRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.rows || !request.layers) throw std::invalid_argument("invalid DC-Box select shape");
  const uint32_t scoreStride = request.scoreStride ? request.scoreStride : request.totalBoxes;
  if (scoreStride < request.totalBoxes) {
    throw std::invalid_argument("DC-Box select score stride is narrower than totalBoxes");
  }
  const uint32_t scoreLayerStride =
      request.scoreLayerStride ? request.scoreLayerStride : request.rows * scoreStride;
  const uint32_t maskLayerStride =
      request.maskLayerStride ? request.maskLayerStride : request.rows * request.maskWords;
  const uint32_t subblockLayerStride =
      request.subblockLayerStride ? request.subblockLayerStride : request.rows * request.outSubblockStride;

  requireBytes(mandatoryOverflows, sizeof(uint32_t), "DC-Box mandatory overflow counter");
  if (request.maskWords) {
    requireBytes(outMask, uint64_t{request.layers} * maskLayerStride * sizeof(uint32_t), "DC-Box mask");
  }
  if (request.outSubblockStride) {
    requireBytes(outSubblocks, uint64_t{request.layers} * subblockLayerStride * sizeof(uint32_t),
                 "DC-Box subblocks");
    requireBytes(outSubblockCounts, uint64_t{request.layers} * request.rows * sizeof(uint32_t),
                 "DC-Box subblock counts");
  }

  const DcBoxSelectParams params{
      .rows = request.rows,
      .total_boxes = request.totalBoxes,
      .score_stride = scoreStride,
      .box_tokens = request.boxTokens,
      .first_query_position = request.firstQueryPosition,
      .causal_clip = request.causalClip ? 1u : 0u,
      .sink_boxes = request.sinkBoxes,
      .hot_boxes = request.hotBoxes,
      .k_far = request.kFar,
      .mask_words = request.maskWords,
      .out_subblock_stride = request.outSubblockStride,
      .include_open_box = request.includeOpenBox ? 1u : 0u,
      .layers = request.layers,
      .score_layer_stride = scoreLayerStride,
      .mask_layer_stride = maskLayerStride,
      .subblock_layer_stride = subblockLayerStride,
      .selection_mode = request.selectionMode,
      .omit_box_plus1 = request.omitBoxPlus1,
      .pad = {0, 0},
  };
  if (!ubKeys) ubKeys = mandatoryOverflows;
  if (!midKeys) midKeys = mandatoryOverflows;
  if (!outMask) outMask = mandatoryOverflows;
  if (!outSubblocks) outSubblocks = mandatoryOverflows;
  if (!outSubblockCounts) outSubblockCounts = mandatoryOverflows;
  graph.add("dcbox_select_radix",
            {std::move(ubKeys), std::move(midKeys), std::move(outMask), std::move(outSubblocks),
             std::move(outSubblockCounts), std::move(mandatoryOverflows)},
            params, {request.rows, 1, request.layers}, {DCBOX_SELECT_THREADS, 1, 1});
}

void DcBoxIndexer::addCheckBf16Finite(metal::CommandGraph &graph, metal::MetalBuffer values, uint32_t elements,
                                      uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes,
                                      uint32_t laneStride) {
  if (!elements || !lanes) return;
  const uint32_t stride = laneStride ? laneStride : elements;
  if (stride < elements) {
    throw std::invalid_argument("DC-Box bf16 finite check lane stride must be at least elements");
  }
  const uint64_t totalElements = uint64_t{lanes - 1} * stride + elements;
  requireBytes(values, totalElements * sizeof(uint16_t), "DC-Box bf16 finite check");
  requireBytes(invalidTensorFault, uint64_t{lanes} * sizeof(uint32_t), "DC-Box invalid tensor fault");
  const uint32_t groups = std::clamp<uint32_t>((elements + 255u) / 256u, 1u, 1024u);
  graph.add("dcbox_check_bf16_finite", {std::move(values), std::move(invalidTensorFault)},
            DcBoxFiniteCheckParams{.elements = elements, .fault_bit = faultBit, .lanes = lanes, .lane_stride = stride},
            {groups, lanes, 1}, {256, 1, 1});
}

void DcBoxIndexer::addCheckF32Finite(metal::CommandGraph &graph, metal::MetalBuffer values, uint32_t elements,
                                     uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes,
                                     uint32_t laneStride) {
  if (!elements || !lanes) return;
  const uint32_t stride = laneStride ? laneStride : elements;
  if (stride < elements) {
    throw std::invalid_argument("DC-Box f32 finite check lane stride must be at least elements");
  }
  const uint64_t totalElements = uint64_t{lanes - 1} * stride + elements;
  requireBytes(values, totalElements * sizeof(float), "DC-Box f32 finite check");
  requireBytes(invalidTensorFault, uint64_t{lanes} * sizeof(uint32_t), "DC-Box invalid tensor fault");
  const uint32_t groups = std::clamp<uint32_t>((elements + 255u) / 256u, 1u, 1024u);
  graph.add("dcbox_check_f32_finite", {std::move(values), std::move(invalidTensorFault)},
            DcBoxFiniteCheckParams{.elements = elements, .fault_bit = faultBit, .lanes = lanes, .lane_stride = stride},
            {groups, lanes, 1}, {256, 1, 1});
}

void DcBoxIndexer::addScoreTree(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer laneRows,
                                const LaneTable &indexTables, metal::MetalBuffer ubKeysOut,
                                metal::MetalBuffer midKeysOut, metal::MetalBuffer invalidTensorFault,
                                const DcBoxTreeScoreRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.lanes || request.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !request.laneCap ||
      request.firstPositions.size() != request.lanes || request.stageRows.size() != request.lanes ||
      request.chunkStrides.size() != request.lanes)
    throw std::invalid_argument("invalid DC-Box tree score request");
  requireBytes(laneRows, uint64_t{request.lanes} * sizeof(SplashLaneRows), "DC-Box tree lane rows");
  requireBytes(invalidTensorFault, uint64_t{request.lanes} * sizeof(uint32_t), "DC-Box tree invalid tensor fault");
  requireLaneTable(indexTables, request.lanes, {{sizeof(SplashKvPage), "DC-Box tree index table"}});
  DcBoxTreeScoreParams params{.lanes = request.lanes,
                              .lane_cap = request.laneCap,
                              .score_stride = request.scoreStride,
                              .box_tokens = request.boxTokens,
                              .index_offset = request.indexOffset,
                              .pad = {0, 0, 0},
                              .first_position = {},
                              .stage_row = {},
                              .chunk_stride = {}};
  uint32_t maxBoxes = 0;
  for (uint32_t l = 0; l < request.lanes; ++l) {
    params.first_position[l] = request.firstPositions[l];
    params.stage_row[l] = request.stageRows[l];
    params.chunk_stride[l] = request.chunkStrides[l];
    maxBoxes = std::max(maxBoxes, request.firstPositions[l] / request.boxTokens);
  }
  if (request.scoreStride < maxBoxes)
    throw std::invalid_argument("DC-Box tree score stride is narrower than lane box count");
  graph.add("dcbox_score_gqa_tree",
            {std::move(queries), std::move(laneRows), std::move(ubKeysOut), std::move(midKeysOut),
             std::move(invalidTensorFault)},
            params, {scoreBoxGroups(maxBoxes), request.laneCap, request.lanes}, {DCBOX_SCORE_THREADS, 1, 1});
  graph.addresses(indexTables);
}

void DcBoxIndexer::addSelectTree(metal::CommandGraph &graph, metal::MetalBuffer ubKeys, metal::MetalBuffer midKeys,
                                 metal::MetalBuffer treeRows, metal::MetalBuffer laneRows, metal::MetalBuffer outMask,
                                 metal::MetalBuffer rowMasks, metal::MetalBuffer mandatoryOverflows,
                                 const DcBoxTreeSelectRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.lanes || request.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !request.laneCap || !request.maskWords ||
      request.firstPositions.size() != request.lanes)
    throw std::invalid_argument("invalid DC-Box tree select request");
  requireBytes(laneRows, uint64_t{request.lanes} * sizeof(SplashLaneRows), "DC-Box tree select lane rows");
  requireBytes(mandatoryOverflows, sizeof(uint32_t), "DC-Box tree mandatory overflow counter");
  DcBoxTreeSelectParams params{.lanes = request.lanes,
                               .lane_cap = request.laneCap,
                               .score_stride = request.scoreStride,
                               .box_tokens = request.boxTokens,
                               .sink_boxes = request.sinkBoxes,
                               .hot_boxes = request.hotBoxes,
                               .k_far = request.kFar,
                               .mask_words = request.maskWords,
                               .selection_mode = request.selectionMode,
                               .omit_box_plus1 = request.omitBoxPlus1,
                               .pad = {0, 0},
                               .first_position = {}};
  for (uint32_t l = 0; l < request.lanes; ++l) params.first_position[l] = request.firstPositions[l];
  graph.add("dcbox_select_tree_radix",
            {std::move(ubKeys), std::move(midKeys), std::move(treeRows), std::move(laneRows), std::move(outMask),
             std::move(rowMasks), std::move(mandatoryOverflows)},
            params, {request.laneCap, request.lanes, 1}, {DCBOX_SELECT_THREADS, 1, 1});
}

void DcBoxIndexer::addBuildCommit(metal::CommandGraph &graph, metal::MetalBuffer retainedRows,
                                  const LaneTable &kvAndIndexTables, metal::MetalBuffer invalidTensorFault,
                                  const DcBoxCommitBuildRequest &request) {
  requireValidBoxTokens(request.boxTokens);
  if (!request.lanes || request.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !request.globalLayers ||
      request.committed.size() != request.lanes)
    throw std::invalid_argument("invalid DC-Box commit build request");
  requireBytes(retainedRows, uint64_t{request.lanes} * sizeof(uint32_t), "DC-Box commit retained rows");
  requireBytes(invalidTensorFault, uint64_t{request.lanes} * sizeof(uint32_t), "DC-Box commit invalid tensor fault");
  requireLaneTable(kvAndIndexTables, request.lanes,
                   {{sizeof(SplashKvPage), "DC-Box commit KV page table"},
                    {sizeof(SplashKvPage), "DC-Box commit index page table"}});
  DcBoxCommitBuildParams params{.lanes = request.lanes,
                                .global_layers = request.globalLayers,
                                .box_tokens = request.boxTokens,
                                .kv_extent_pages = request.kvExtentPages,
                                .kv_layer_offset0 = request.kvLayerOffset0,
                                .kv_layer_stride = request.kvLayerStride,
                                .index_layer_bytes = request.indexLayerBytes,
                                .values_token_major = request.valuesTokenMajor ? 1u : 0u,
                                .committed = {}};
  for (uint32_t l = 0; l < request.lanes; ++l) params.committed[l] = request.committed[l];
  graph.add(request.int8Keys ? "dcbox_build_commit_int8" : "dcbox_build_commit_bf16",
            {std::move(retainedRows), std::move(invalidTensorFault)}, params,
            {request.globalLayers, request.lanes, 1}, {DCBOX_BUILD_THREADS, 1, 1});
  graph.addresses(kvAndIndexTables);
}

void DcBoxIndexer::addCheckRowsBf16Finite(metal::CommandGraph &graph, metal::MetalBuffer values,
                                          metal::MetalBuffer laneRows, uint32_t width, uint32_t totalRows,
                                          uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes) {
  if (!width || !totalRows || !lanes) return;
  requireBytes(values, uint64_t{totalRows} * width * sizeof(uint16_t), "DC-Box rows bf16 finite check");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "DC-Box rows finite check lane rows");
  requireBytes(invalidTensorFault, uint64_t{lanes} * sizeof(uint32_t), "DC-Box rows invalid tensor fault");
  const uint32_t groups = std::clamp<uint32_t>((totalRows * width + 255u) / 256u, 1u, 1024u);
  graph.add("dcbox_check_rows_bf16_finite", {std::move(values), std::move(laneRows), std::move(invalidTensorFault)},
            DcBoxRowFiniteCheckParams{.width = width, .fault_bit = faultBit, .lanes = lanes, .total_rows = totalRows},
            {groups, lanes, 1}, {256, 1, 1});
}

void DcBoxIndexer::addCheckRowsF32Finite(metal::CommandGraph &graph, metal::MetalBuffer values,
                                         metal::MetalBuffer laneRows, uint32_t width, uint32_t totalRows,
                                         uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes) {
  if (!width || !totalRows || !lanes) return;
  requireBytes(values, uint64_t{totalRows} * width * sizeof(float), "DC-Box rows f32 finite check");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "DC-Box rows finite check lane rows");
  requireBytes(invalidTensorFault, uint64_t{lanes} * sizeof(uint32_t), "DC-Box rows invalid tensor fault");
  const uint32_t groups = std::clamp<uint32_t>((totalRows * width + 255u) / 256u, 1u, 1024u);
  graph.add("dcbox_check_rows_f32_finite", {std::move(values), std::move(laneRows), std::move(invalidTensorFault)},
            DcBoxRowFiniteCheckParams{.width = width, .fault_bit = faultBit, .lanes = lanes, .total_rows = totalRows},
            {groups, lanes, 1}, {256, 1, 1});
}

} // namespace splash::ops
