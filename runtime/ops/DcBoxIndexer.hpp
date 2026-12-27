#pragma once

// DC-Box outward key-box builder, GQA scorer, 3-pass 32-bit signed radix selector,
// and pre-publication nonfinite tensor guards.

#include "metal/CommandGraph.hpp"
#include "metal/abi/DcBoxIndexer.h"
#include "ops/LaneTable.hpp"

#include <bit>
#include <cstdint>
#include <span>
#include <string>

namespace splash::ops {

struct DcBoxBuildRequest final {
  uint32_t boxTokens = 16;
  uint32_t firstBox = 0;
  uint32_t boxCount = 0;
  bool int8Keys = true;
  bool usePageTable = false;
  bool valuesTokenMajor = true;
  uint32_t kvExtentPages = 0;
  uint32_t kvLayerOffset = 0;
  uint32_t indexOffset = 0;
};

struct DcBoxScoreRequest final {
  uint32_t rows = 1;
  uint32_t totalBoxes = 0;
  uint32_t scoreStride = 0;
  uint32_t boxTokens = 16;
  uint32_t firstQueryPosition = 0;
  bool causalClip = false;
  uint32_t indexOffset = 0;
  bool usePageTable = false;
  uint32_t layers = 1;
  // Flat mode: stride in DcBoxLayerPair elements between layers (0 defaults to totalBoxes).
  uint32_t boxStride = 0;
  // Paged mode: explicit byte stride between layers in each extent's index plane (required when layers > 1).
  uint32_t pagedLayerByteStride = 0;
  uint32_t queryLayerStride = 0;
  uint32_t scoreLayerStride = 0;
  uint32_t queryKvHeadStride = 0;
};

struct DcBoxTreeScoreRequest final {
  uint32_t lanes = 0;
  uint32_t laneCap = 0;
  uint32_t scoreStride = 0;
  uint32_t boxTokens = 16;
  uint32_t indexOffset = 0;
  std::span<const uint32_t> firstPositions;
  std::span<const uint32_t> stageRows;
  std::span<const uint32_t> chunkStrides;
};

struct DcBoxTreeSelectRequest final {
  uint32_t lanes = 0;
  uint32_t laneCap = 0;
  uint32_t scoreStride = 0;
  uint32_t boxTokens = 16;
  uint32_t sinkBoxes = 4;
  uint32_t hotBoxes = 128;
  uint32_t kFar = 128;
  uint32_t maskWords = 0;
  uint32_t selectionMode = DCBOX_MODE_UNION;
  uint32_t omitBoxPlus1 = 0;
  std::span<const uint32_t> firstPositions;
};

struct DcBoxCommitBuildRequest final {
  uint32_t lanes = 0;
  uint32_t globalLayers = 0;
  uint32_t boxTokens = 16;
  bool int8Keys = true;
  bool valuesTokenMajor = true;
  uint32_t kvExtentPages = 0;
  uint32_t kvLayerOffset0 = 0;
  uint32_t kvLayerStride = 0;
  uint32_t indexLayerBytes = 0;
  std::span<const uint32_t> committed;
};

struct DcBoxSelectRequest final {
  uint32_t rows = 1;
  uint32_t totalBoxes = 0;
  uint32_t scoreStride = 0;
  uint32_t boxTokens = 16;
  uint32_t firstQueryPosition = 0;
  bool causalClip = false;
  uint32_t sinkBoxes = 4;
  uint32_t hotBoxes = 128;
  uint32_t kFar = 128;
  uint32_t maskWords = 0;
  uint32_t outSubblockStride = 0;
  bool includeOpenBox = true;
  uint32_t layers = 1;
  uint32_t scoreLayerStride = 0;
  uint32_t maskLayerStride = 0;
  uint32_t subblockLayerStride = 0;
  uint32_t selectionMode = DCBOX_MODE_UNION;
  uint32_t omitBoxPlus1 = 0;
};

struct DcBoxIndexer final {
  // Exact host-side mirror of dcbox_float_to_radix_key / inverse for tests and validation.
  [[nodiscard]] static constexpr uint32_t floatToRadixKey(float value) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if (bits == 0x80000000u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  }

  [[nodiscard]] static constexpr float radixKeyToFloat(uint32_t key) noexcept {
    const uint32_t bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    return std::bit_cast<float>(bits);
  }

  // Exact listStride formulas parameterized by F = kFar * (boxTokens / 4).
  [[nodiscard]] static constexpr uint32_t coldSubBlocksPerRow(uint32_t kFar, uint32_t boxTokens) noexcept {
    return kFar * (boxTokens / DCBOX_SUB_BLOCK_TOKENS);
  }

  static constexpr uint32_t kMaxAllSelectedContextTokens = 32'768u;

  [[nodiscard]] static constexpr uint32_t listStrideAll(uint32_t maxContextTokens) noexcept {
    const uint32_t pages = (maxContextTokens + 31u) / 32u;
    return pages * (32u / DCBOX_SUB_BLOCK_TOKENS) + 16u;
  }

  [[nodiscard]] static constexpr uint32_t listStrideR0(uint32_t boxTokens, uint32_t kFar,
                                                       uint32_t sinkTokens = 64,
                                                       uint32_t hotTokens = 2048) noexcept {
    const uint32_t nSink4 = sinkTokens / DCBOX_SUB_BLOCK_TOKENS;
    const uint32_t nHot4 = hotTokens / DCBOX_SUB_BLOCK_TOKENS;
    const uint32_t nOpen4Max = boxTokens / DCBOX_SUB_BLOCK_TOKENS;
    constexpr uint32_t kTree4Max = 5;
    const uint32_t f = coldSubBlocksPerRow(kFar, boxTokens);
    return nSink4 + (nHot4 + 5) + 4 * f + nOpen4Max + kTree4Max + 8;
  }

  // Publication gate: any nonfinite fault bit blocks KV, index, SlotFile, and checkpoint publication.
  [[nodiscard]] static constexpr bool hasInvalidTensorFault(uint32_t faultWord) noexcept {
    return faultWord != DCBOX_FAULT_NONE;
  }
  [[nodiscard]] static constexpr bool canPublish(uint32_t faultWord) noexcept {
    return faultWord == DCBOX_FAULT_NONE;
  }
  [[nodiscard]] static constexpr bool canPublish(std::span<const uint32_t> faultWords, uint32_t lane) noexcept {
    return lane < faultWords.size() && faultWords[lane] == DCBOX_FAULT_NONE;
  }
  [[nodiscard]] static std::string faultDescription(uint32_t faultWord);

  static void addBuildBf16(metal::CommandGraph &graph, metal::MetalBuffer keysFlat,
                           metal::MetalBuffer kvPageTable, metal::MetalBuffer indexPageTable,
                           metal::MetalBuffer boxesOut, metal::MetalBuffer invalidTensorFault,
                           const DcBoxBuildRequest &request);

  static void addBuildInt8(metal::CommandGraph &graph, metal::MetalBuffer keysFlat,
                           metal::MetalBuffer keyScalesFlat, metal::MetalBuffer kvPageTable,
                           metal::MetalBuffer indexPageTable, metal::MetalBuffer boxesOut,
                           metal::MetalBuffer invalidTensorFault, const DcBoxBuildRequest &request);

  static void addScore(metal::CommandGraph &graph, metal::MetalBuffer queries,
                       metal::MetalBuffer boxesFlat, metal::MetalBuffer indexPageTable,
                       metal::MetalBuffer ubKeysOut, metal::MetalBuffer midKeysOut,
                       metal::MetalBuffer invalidTensorFault, const DcBoxScoreRequest &request);

  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer ubKeys, metal::MetalBuffer midKeys,
                        metal::MetalBuffer outMask, metal::MetalBuffer outSubblocks,
                        metal::MetalBuffer outSubblockCounts, metal::MetalBuffer mandatoryOverflows,
                        const DcBoxSelectRequest &request);

  static void addCheckBf16Finite(metal::CommandGraph &graph, metal::MetalBuffer values, uint32_t elements,
                                 uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes = 1,
                                 uint32_t laneStride = 0);

  static void addCheckF32Finite(metal::CommandGraph &graph, metal::MetalBuffer values, uint32_t elements,
                                uint32_t faultBit, metal::MetalBuffer invalidTensorFault, uint32_t lanes = 1,
                                uint32_t laneStride = 0);

  static void addScoreTree(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer laneRows,
                           const LaneTable &indexTables, metal::MetalBuffer ubKeysOut, metal::MetalBuffer midKeysOut,
                           metal::MetalBuffer invalidTensorFault, const DcBoxTreeScoreRequest &request);

  static void addSelectTree(metal::CommandGraph &graph, metal::MetalBuffer ubKeys, metal::MetalBuffer midKeys,
                            metal::MetalBuffer treeRows, metal::MetalBuffer laneRows, metal::MetalBuffer outMask,
                            metal::MetalBuffer rowMasks, metal::MetalBuffer mandatoryOverflows,
                            const DcBoxTreeSelectRequest &request);

  static void addBuildCommit(metal::CommandGraph &graph, metal::MetalBuffer retainedRows,
                             const LaneTable &kvAndIndexTables, metal::MetalBuffer invalidTensorFault,
                             const DcBoxCommitBuildRequest &request);

  static void addCheckRowsBf16Finite(metal::CommandGraph &graph, metal::MetalBuffer values, metal::MetalBuffer laneRows,
                                     uint32_t width, uint32_t totalRows, uint32_t faultBit,
                                     metal::MetalBuffer invalidTensorFault, uint32_t lanes);

  static void addCheckRowsF32Finite(metal::CommandGraph &graph, metal::MetalBuffer values, metal::MetalBuffer laneRows,
                                    uint32_t width, uint32_t totalRows, uint32_t faultBit,
                                    metal::MetalBuffer invalidTensorFault, uint32_t lanes);
};

} // namespace splash::ops
