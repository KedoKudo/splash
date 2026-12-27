#include "model/MuseGlimmerTarget.hpp"

#include "Checked.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/DcBoxIndexer.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
#include <mutex>
#include <unordered_map>
#endif
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
struct DcBoxInstrumentationState final {
  uint32_t omitBoxPlus1 = 0;
  bool captureDecode = false;
  QwenTarget::DcBoxDecodeSelection capturedDecode{};
  std::optional<std::vector<std::pair<uint32_t, std::vector<uint32_t>>>> frozenDecodeRowBoxes;
};

struct DcBoxInstrumentationRegistry final {
  std::mutex mutex;
  std::unordered_map<const QwenTarget *, DcBoxInstrumentationState> entries;
};

DcBoxInstrumentationRegistry &dcBoxInstrumentationRegistry() noexcept {
  static DcBoxInstrumentationRegistry registry;
  return registry;
}

[[nodiscard]] uint32_t omitDcBoxPlus1(const QwenTarget *target) noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  const auto it = reg.entries.find(target);
  return it != reg.entries.end() ? it->second.omitBoxPlus1 : 0u;
}

[[nodiscard]] bool hasDecodeSelectionHook(const QwenTarget *target) noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  const auto it = reg.entries.find(target);
  return it != reg.entries.end() && (it->second.captureDecode || it->second.frozenDecodeRowBoxes.has_value());
}

void applyAndCaptureDecodeDcBoxMask(const QwenTarget *target, uint32_t *words, uint32_t maskWords, uint32_t rowCount,
                                    uint32_t boxTokens, uint32_t subPerBox, uint32_t farBegin, uint32_t farEnd,
                                    uint32_t bComp) {
  bool capture = false;
  std::optional<std::vector<std::pair<uint32_t, std::vector<uint32_t>>>> frozen;
  {
    auto &reg = dcBoxInstrumentationRegistry();
    std::scoped_lock lock(reg.mutex);
    const auto it = reg.entries.find(target);
    if (it == reg.entries.end()) return;
    capture = it->second.captureDecode;
    frozen = std::exchange(it->second.frozenDecodeRowBoxes, std::nullopt);
  }
  if (capture) {
    QwenTarget::DcBoxDecodeSelection sel{};
    sel.rows = rowCount;
    sel.boxTokens = boxTokens;
    sel.farBegin = farBegin;
    sel.farEnd = farEnd;
    sel.completedBoxes = bComp;
    sel.selectedFarBoxes.resize(rowCount);
    for (uint32_t r = 0; r < rowCount; ++r) {
      const uint32_t *rowWords = words + size_t(r) * maskWords;
      for (uint32_t b = farBegin; b < farEnd; ++b) {
        const uint32_t sb = b * subPerBox;
        const uint32_t w = sb / 32u;
        if (w < maskWords && ((rowWords[w] >> (sb % 32u)) & 1u) != 0u)
          sel.selectedFarBoxes[r].push_back(b);
      }
    }
    auto &reg = dcBoxInstrumentationRegistry();
    std::scoped_lock lock(reg.mutex);
    if (const auto it = reg.entries.find(target); it != reg.entries.end())
      it->second.capturedDecode = std::move(sel);
  }
  if (frozen) {
    for (const auto &[rowSlot, boxes] : *frozen) {
      if (rowSlot >= rowCount) continue;
      uint32_t *rowWords = words + size_t(rowSlot) * maskWords;
      for (uint32_t b = farBegin; b < bComp; ++b) {
        for (uint32_t off = 0; off < subPerBox; ++off) {
          const uint32_t sb = b * subPerBox + off;
          const uint32_t w = sb / 32u;
          if (w < maskWords) rowWords[w] &= ~(1u << (sb % 32u));
        }
      }
      for (const uint32_t b : boxes) {
        if (b < farBegin || b >= bComp) continue;
        for (uint32_t off = 0; off < subPerBox; ++off) {
          const uint32_t sb = b * subPerBox + off;
          const uint32_t w = sb / 32u;
          if (w < maskWords) rowWords[w] |= 1u << (sb % 32u);
        }
      }
    }
  }
}
#endif

constexpr uint32_t kPrefillRows = ExecutionLimits::prefillTokenBudget;
constexpr uint32_t kDecodeRows = ExecutionLimits::targetVerifyRows;
// Cap per-key-buffer prefill score strip to ~16 MiB (32 MiB for ub+mid) even at 1M context.
constexpr uint64_t kMaxPrefillScoreKeyEntries = 4'194'304u;

struct DcBoxLayout final {
  uint32_t maxBoxes = 0;
  uint32_t prefillScoreRows = 0;
  uint32_t maskWords = 0;
  uint32_t listStride = 0;
  uint64_t prefillUbOff = 0, prefillUbBytes = 0;
  uint64_t prefillMidOff = 0, prefillMidBytes = 0;
  uint64_t prefillMaskOff = 0, prefillMaskBytes = 0;
  uint64_t prefillListsOff = 0, prefillListsBytes = 0;
  uint64_t prefillCountsOff = 0, prefillCountsBytes = 0;
  uint64_t prefillOverflowOff = 0, prefillOverflowBytes = 0;
  uint64_t prefillBytes = 0;

  uint64_t decodeUbOff = 0, decodeUbBytes = 0;
  uint64_t decodeMidOff = 0, decodeMidBytes = 0;
  uint64_t decodeMaskOff = 0, decodeMaskBytes = 0;
  uint64_t decodeRowMasksOff = 0, decodeRowMasksBytes = 0;
  uint64_t decodeListsOff = 0, decodeListsBytes = 0;
  uint64_t decodeCountsOff = 0, decodeCountsBytes = 0;
  uint64_t decodeOverflowOff = 0, decodeOverflowBytes = 0;
  uint64_t decodeBytes = 0;
};

[[nodiscard]] uint32_t dcBoxHotTokens(const QwenTargetGeometry &g) noexcept {
  return g.slidingWindow ? g.slidingWindow : 2048u;
}

[[nodiscard]] uint32_t dcBoxSinkTokens(const QwenTargetGeometry &g) noexcept {
  return std::min<uint32_t>(64u, dcBoxHotTokens(g));
}

[[nodiscard]] DcBoxLayout dcBoxLayout(const QwenTargetGeometry &g) {
  DcBoxLayout l{};
  if (g.kvLayout.effectiveIndexKind() != kv::IndexKind::DcBox) return l;
  const uint32_t boxTokens = g.kvLayout.indexBoxTokens;
  const uint32_t context = g.dcBoxAllContextTokens ? g.dcBoxAllContextTokens : g.contextTokens();
  l.maxBoxes = std::max<uint32_t>(1u, (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / boxTokens);
  l.prefillScoreRows =
      std::clamp<uint32_t>(static_cast<uint32_t>(kMaxPrefillScoreKeyEntries / l.maxBoxes), 1u, kPrefillRows);
  l.maskWords = ((context + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / DCBOX_SUB_BLOCK_TOKENS + 1u + 31u) / 32u;
  l.listStride = g.dcBoxMode == kv::DcBoxMode::All
                     ? ops::DcBoxIndexer::listStrideAll(context)
                     : ops::DcBoxIndexer::listStrideR0(boxTokens, g.indexerTopBlocks, dcBoxSinkTokens(g),
                                                       std::max<uint32_t>(2048u, dcBoxHotTokens(g)));

  auto place = [](uint64_t &cursor, uint64_t bytes, uint64_t &off, uint64_t &outBytes) {
    off = cursor;
    outBytes = bytes;
    cursor = checkedAdd(cursor, alignUp(bytes), "DC-Box scratch");
  };
  uint64_t p = 0;
  const uint64_t prefillLists =
      uint64_t{kv::attentionLists(kPrefillRows, kv::kAttentionListRows)} + uint64_t{g.lanes} * SPLASH_SPARSE_PARTS;
  place(p, bytesFor<uint32_t>(uint64_t{l.prefillScoreRows} * l.maxBoxes), l.prefillUbOff, l.prefillUbBytes);
  place(p, bytesFor<uint32_t>(uint64_t{l.prefillScoreRows} * l.maxBoxes), l.prefillMidOff, l.prefillMidBytes);
  place(p, bytesFor<uint32_t>(uint64_t{kPrefillRows} * l.maskWords), l.prefillMaskOff, l.prefillMaskBytes);
  place(p, bytesFor<uint32_t>(prefillLists * l.listStride), l.prefillListsOff, l.prefillListsBytes);
  place(p, bytesFor<uint32_t>(prefillLists), l.prefillCountsOff, l.prefillCountsBytes);
  place(p, sizeof(uint32_t), l.prefillOverflowOff, l.prefillOverflowBytes);
  l.prefillBytes = p;

  uint64_t d = 0;
  const uint32_t decodeRows = g.stepStorageRows();
  const uint64_t decodeLists = uint64_t{g.lanes} * kv::attentionLists(kDecodeRows, kv::kAttentionListRows);
  place(d, bytesFor<uint32_t>(uint64_t{decodeRows} * l.maxBoxes), l.decodeUbOff, l.decodeUbBytes);
  place(d, bytesFor<uint32_t>(uint64_t{decodeRows} * l.maxBoxes), l.decodeMidOff, l.decodeMidBytes);
  place(d, bytesFor<uint32_t>(uint64_t{decodeRows} * l.maskWords), l.decodeMaskOff, l.decodeMaskBytes);
  place(d, bytesFor<uint32_t>(decodeRows), l.decodeRowMasksOff, l.decodeRowMasksBytes);
  place(d, bytesFor<uint32_t>(decodeLists * l.listStride), l.decodeListsOff, l.decodeListsBytes);
  place(d, bytesFor<uint32_t>(decodeLists), l.decodeCountsOff, l.decodeCountsBytes);
  place(d, sizeof(uint32_t), l.decodeOverflowOff, l.decodeOverflowBytes);
  l.decodeBytes = d;
  return l;
}

} // namespace

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  requireDraftRows(false, false);
  if (geometry_.kvLayout.effectiveIndexKind() == kv::IndexKind::DcBox) {
    const DcBoxLayout l = dcBoxLayout(geometry_);
    DcBoxScratch s;
    s.maxBoxes = l.maxBoxes;
    s.prefillScoreRows = l.prefillScoreRows;
    s.maskWords = l.maskWords;
    s.listStride = l.listStride;
    s.prefillBuffer = backend_.allocateBuffer(l.prefillBytes, metal::BufferStorage::Shared, "muse-dcbox-prefill");
    s.decodeBuffer = backend_.allocateBuffer(l.decodeBytes, metal::BufferStorage::Shared, "muse-dcbox-decode");
    s.prefillUbKeys = backend_.view(s.prefillBuffer, l.prefillUbOff, l.prefillUbBytes);
    s.prefillMidKeys = backend_.view(s.prefillBuffer, l.prefillMidOff, l.prefillMidBytes);
    s.prefillMask = backend_.view(s.prefillBuffer, l.prefillMaskOff, l.prefillMaskBytes);
    s.prefillLists = backend_.view(s.prefillBuffer, l.prefillListsOff, l.prefillListsBytes);
    s.prefillListCounts = backend_.view(s.prefillBuffer, l.prefillCountsOff, l.prefillCountsBytes);
    s.prefillOverflows = backend_.view(s.prefillBuffer, l.prefillOverflowOff, l.prefillOverflowBytes);
    s.decodeUbKeys = backend_.view(s.decodeBuffer, l.decodeUbOff, l.decodeUbBytes);
    s.decodeMidKeys = backend_.view(s.decodeBuffer, l.decodeMidOff, l.decodeMidBytes);
    s.decodeMask = backend_.view(s.decodeBuffer, l.decodeMaskOff, l.decodeMaskBytes);
    s.decodeRowMasks = backend_.view(s.decodeBuffer, l.decodeRowMasksOff, l.decodeRowMasksBytes);
    s.decodeLists = backend_.view(s.decodeBuffer, l.decodeListsOff, l.decodeListsBytes);
    s.decodeListCounts = backend_.view(s.decodeBuffer, l.decodeCountsOff, l.decodeCountsBytes);
    s.decodeOverflows = backend_.view(s.decodeBuffer, l.decodeOverflowOff, l.decodeOverflowBytes);
    dcBox_ = std::move(s);
    writeScratchConstants();
  }
}

QwenTargetScratchBytes MuseGlimmerTarget::allocatedScratchBytes() const noexcept {
  if (!dcBox_) return {};
  return {dcBox_->prefillBuffer.sizeBytes(), dcBox_->decodeBuffer.sizeBytes(), 0};
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::scratchBuffers() const {
  if (!dcBox_) return {};
  return {dcBox_->prefillBuffer, dcBox_->decodeBuffer};
}

void MuseGlimmerTarget::writeScratchConstants() {
  if (!dcBox_) return;
  std::memset(dcBox_->prefillOverflows.contents(), 0, dcBox_->prefillOverflows.sizeBytes());
  std::memset(dcBox_->decodeOverflows.contents(), 0, dcBox_->decodeOverflows.sizeBytes());
}

void MuseGlimmerTarget::resetDcBoxMandatoryOverflows(bool decode) noexcept {
  if (!dcBox_) return;
  const metal::MetalBuffer &buf = decode ? dcBox_->decodeOverflows : dcBox_->prefillOverflows;
  if (buf && buf.contents())
    std::memset(buf.contents(), 0, buf.sizeBytes());
}

uint64_t MuseGlimmerTarget::takeDcBoxMandatoryOverflows(bool decode) noexcept {
  if (!dcBox_) return 0;
  const metal::MetalBuffer &buf = decode ? dcBox_->decodeOverflows : dcBox_->prefillOverflows;
  if (!buf || !buf.contents() || buf.sizeBytes() < sizeof(uint32_t)) return 0;
  auto *word = static_cast<uint32_t *>(buf.contents());
  const uint64_t count = *word;
  *word = 0;
  return count;
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  std::vector<uint32_t> offsets;
  if (dcBox_) {
    const uint32_t globalLayers = geometry_.kvLayout.indexLayers();
    offsets.reserve(globalLayers);
    for (uint32_t g = 0; g < globalLayers; ++g) offsets.push_back(kv.indexOffset(g));
  }
  for (PrefillStep &step : steps) {
    planAttention(step);
    if (layers.first) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
    if (dcBox_) {
      step.indexOffsets = offsets;
      if (step.decode) {
        std::vector<metal::MetalBuffer> indexTables;
        indexTables.reserve(step.sequences.size());
        for (const QwenTargetPrefillSequence &sequence : step.sequences) indexTables.push_back(sequence.indexTable);
        step.indexTables = ops::laneTable({indexTables});
      }
    }
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                       const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  if (!dcBox_) return;
  const uint32_t lanes = step.lanes;
  if (buffers.kvPageTables.size() != lanes || buffers.indexTables.size() != lanes ||
      buffers.committed.size() != lanes || !buffers.invalidTensorFault)
    throw std::invalid_argument("Muse DC-Box state commit requires per-lane KV/index tables and fault buffer");
  const ops::LaneTable tables = ops::laneTable({buffers.kvPageTables, buffers.indexTables});
  ops::DcBoxIndexer::addBuildCommit(
      graph, buffers.retainedRows, tables, buffers.invalidTensorFault,
      {.lanes = lanes,
       .globalLayers = geometry_.kvLayout.indexLayers(),
       .boxTokens = geometry_.kvLayout.indexBoxTokens,
       .int8Keys = geometry_.kvLayout.format == kv::Format::Int8,
       .valuesTokenMajor = geometry_.kvLayout.valuesTokenMajor,
       .kvExtentPages = buffers.kvExtentPages,
       .kvLayerOffset0 = buffers.kvLayerOffset0,
       .kvLayerStride = buffers.kvLayerStride,
       .indexLayerBytes = buffers.indexLayerBytes,
       .committed = buffers.committed});
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

std::vector<ops::AttentionBlocks> MuseGlimmerTarget::addPrefillDcBox(PrefillStep &step, uint32_t layer,
                                                                     uint32_t globalOrdinal) const {
  const DcBoxScratch &dc = *dcBox_;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const uint32_t boxTokens = geometry_.kvLayout.indexBoxTokens;
  const uint32_t sinkBoxes = dcBoxSinkTokens(geometry_) / boxTokens;
  const uint32_t hotBoxes = dcBoxHotTokens(geometry_) / boxTokens;
  const uint32_t kFar = geometry_.indexerTopBlocks;
  const ops::CommandRows cmdRows = ops::commandRows(step.attentionSequences(), geometry_.kvLayout);
  const ops::LaneTable &kvTables = step.pageTables[geometry_.kvLayout.blockPage(layer)];
  const uint32_t indexOffset = step.indexOffsets[globalOrdinal];
  const SplashKvLayer kvLayer = step.kvLayers[layer];
  const bool int8Keys = geometry_.kvLayout.format == kv::Format::Int8;

  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  ops::AttentionBlocks lists{.lists = dc.prefillLists,
                             .counts = dc.prefillListCounts,
                             .stride = dc.listStride,
                             .list = 0,
                             .listRows = kv::kAttentionListRows};

  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const uint32_t committed = static_cast<uint32_t>(sequence.chunk.committed_tokens);
    const uint32_t firstBox = committed / boxTokens;
    const uint32_t endBox = (committed + sequence.rows) / boxTokens;
    const metal::MetalBuffer laneFault =
        backend_.view(b.invalidTensorFault, sequence.lane * sizeof(uint32_t), sizeof(uint32_t));
    if (endBox > firstBox) {
      const ops::DcBoxBuildRequest buildReq{.boxTokens = boxTokens,
                                            .firstBox = firstBox,
                                            .boxCount = endBox - firstBox,
                                            .int8Keys = int8Keys,
                                            .usePageTable = true,
                                            .valuesTokenMajor = geometry_.kvLayout.valuesTokenMajor,
                                            .kvExtentPages = kvLayer.extent_pages,
                                            .kvLayerOffset = kvLayer.offset,
                                            .indexOffset = indexOffset};
      if (int8Keys) {
        ops::DcBoxIndexer::addBuildInt8(step.graph, {}, {}, (*kvTables)[index], sequence.indexTable, {}, laneFault,
                                        buildReq);
      } else {
        ops::DcBoxIndexer::addBuildBf16(step.graph, {}, (*kvTables)[index], sequence.indexTable, {}, laneFault,
                                        buildReq);
      }
    }

    const bool sparse = geometry_.dcBoxMode == kv::DcBoxMode::All ||
                        uint64_t{committed} + sequence.rows > geometry_.indexerTokens() || step.spilled.active();
    if (!sparse) continue;

    const uint32_t unread = step.unreadRows(sequence);
    const uint32_t readRows = sequence.rows - unread;
    const uint32_t totalBoxes = (committed + sequence.rows) / boxTokens;
    const uint32_t scoreStride = std::max<uint32_t>(1u, totalBoxes);
    for (uint32_t off = 0; off < readRows; off += dc.prefillScoreRows) {
      const uint32_t strip = std::min(readRows - off, dc.prefillScoreRows);
      const uint64_t queryByteOffset =
          uint64_t{cmdRows.stageRow[index] + unread + off} * DCBOX_GQA_GROUP * DCBOX_HEAD_DIM * sizeof(uint16_t);
      const metal::MetalBuffer qSlice =
          backend_.view(b.fullQueries, queryByteOffset, b.fullQueries.sizeBytes() - queryByteOffset);
      ops::DcBoxIndexer::addScore(step.graph, qSlice, {}, sequence.indexTable, dc.prefillUbKeys, dc.prefillMidKeys,
                                  laneFault,
                                  {.rows = strip,
                                   .totalBoxes = totalBoxes,
                                   .scoreStride = scoreStride,
                                   .boxTokens = boxTokens,
                                   .firstQueryPosition = committed + unread + off,
                                   .causalClip = true,
                                   .indexOffset = indexOffset,
                                   .usePageTable = true,
                                   .layers = 1,
                                   .queryKvHeadStride = sequence.chunk.chunk_stride});
      ops::DcBoxIndexer::addSelect(
          step.graph, dc.prefillUbKeys, dc.prefillMidKeys,
          rowsOf<uint32_t>(dc.prefillMask, sequence.rowBegin + unread + off, strip, dc.maskWords), {}, {},
          dc.prefillOverflows,
          {.rows = strip,
           .totalBoxes = totalBoxes,
           .scoreStride = scoreStride,
           .boxTokens = boxTokens,
           .firstQueryPosition = committed + unread + off,
           .causalClip = true,
           .sinkBoxes = sinkBoxes,
           .hotBoxes = hotBoxes,
           .kFar = kFar,
           .maskWords = dc.maskWords,
           .outSubblockStride = 0,
           .includeOpenBox = true,
           .layers = 1,
           .selectionMode = static_cast<uint32_t>(geometry_.dcBoxMode),
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
           .omitBoxPlus1 = omitDcBoxPlus1(this)});
#else
           .omitBoxPlus1 = 0u});
#endif
    }
    lists.listRows = step.attention->sequences()[index].listRows;
    blocks[index] = lists;
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, committed, lists.list});
    lists.list += step.attention->sequences()[index].lists();
  }

  lists.list = 0;
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, dc.prefillMask, dc.maskWords, sparseRows, {b.laneRows, step.rows},
                                       lists);
  return blocks;
}

std::vector<ops::AttentionBlocks> MuseGlimmerTarget::addDecodeDcBox(PrefillStep &step, uint32_t globalOrdinal) const {
  const DcBoxScratch &dc = *dcBox_;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const uint32_t lanes = d.step.lanes;
  const uint32_t laneCap = d.step.laneCap;
  const uint32_t boxTokens = geometry_.kvLayout.indexBoxTokens;
  const uint32_t sinkBoxes = dcBoxSinkTokens(geometry_) / boxTokens;
  const uint32_t hotBoxes = dcBoxHotTokens(geometry_) / boxTokens;
  const uint32_t kFar = geometry_.indexerTopBlocks;
  const ops::CommandRows cmdRows = ops::commandRows(step.attentionSequences(), geometry_.kvLayout);

  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> stageRows{};
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> chunkStrides{};
  bool sparse = geometry_.dcBoxMode == kv::DcBoxMode::All || step.spilled.active();
  uint32_t maxBoxes = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
    stageRows[lane] = cmdRows.stageRow[lane];
    chunkStrides[lane] = step.chunks[lane].chunk_stride;
    maxBoxes = std::max(maxBoxes, firstPositions[lane] / boxTokens);
    sparse = sparse || (uint64_t{firstPositions[lane]} + laneCap > geometry_.indexerTokens());
  }
  if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {dc.decodeLists, dc.decodeListCounts, 0, 0});

  const uint32_t scoreStride = std::max<uint32_t>(1u, maxBoxes);
  ops::DcBoxIndexer::addScoreTree(step.graph, b.fullQueries, b.laneRows, step.indexTables, dc.decodeUbKeys,
                                  dc.decodeMidKeys, b.invalidTensorFault,
                                  {.lanes = lanes,
                                   .laneCap = laneCap,
                                   .scoreStride = scoreStride,
                                   .boxTokens = boxTokens,
                                   .indexOffset = step.indexOffsets[globalOrdinal],
                                   .firstPositions = std::span(firstPositions).first(lanes),
                                   .stageRows = std::span(stageRows).first(lanes),
                                   .chunkStrides = std::span(chunkStrides).first(lanes)});
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(dc.decodeRowMasks, 0, step.rows, 1);
  ops::DcBoxIndexer::addSelectTree(step.graph, dc.decodeUbKeys, dc.decodeMidKeys, d.tree, b.laneRows,
                                   rowsOf<uint32_t>(dc.decodeMask, 0, step.rows, dc.maskWords), rowMasks,
                                   dc.decodeOverflows,
                                   {.lanes = lanes,
                                    .laneCap = laneCap,
                                    .scoreStride = scoreStride,
                                    .boxTokens = boxTokens,
                                    .sinkBoxes = sinkBoxes,
                                    .hotBoxes = hotBoxes,
                                    .kFar = kFar,
                                    .maskWords = dc.maskWords,
                                    .selectionMode = static_cast<uint32_t>(geometry_.dcBoxMode),
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
                                    .omitBoxPlus1 = omitDcBoxPlus1(this),
#else
                                    .omitBoxPlus1 = 0u,
#endif
                                    .firstPositions = std::span(firstPositions).first(lanes)});

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  if (hasDecodeSelectionHook(this) && lanes == 1u) {
    const uint32_t subPerBox = boxTokens / DCBOX_SUB_BLOCK_TOKENS;
    const uint32_t bComp = firstPositions[0] / boxTokens;
    const uint32_t farBegin = sinkBoxes;
    const uint32_t farEnd = bComp > hotBoxes ? bComp - hotBoxes : farBegin;
    const metal::MetalBuffer maskBuf = dc.decodeMask;
    const uint32_t maskWords = dc.maskWords;
    const uint32_t rowCount = step.rows;
    const QwenTarget *self = this;
    step.graph.host([self, maskBuf, maskWords, rowCount, boxTokens, subPerBox, farBegin, farEnd, bComp] {
      auto *words = static_cast<uint32_t *>(maskBuf.contents());
      applyAndCaptureDecodeDcBoxMask(self, words, maskWords, rowCount, boxTokens, subPerBox, farBegin, farEnd, bComp);
    });
  }
#endif

  const ops::AttentionBlocks lists{dc.decodeLists, dc.decodeListCounts, dc.listStride, 0, {}, {}, rowMasks};
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].lists();
  }
  ops::PagedAttention::addBlockLists(step.graph, dc.decodeMask, dc.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), in place on the fp32 stream in buffers.hidden[0].
// Each post norm also writes the next sublayer's norm; the chunks of a group share scratch, so that norm is plain.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  if (dcBox_ && !geometry_.kvLayout.windowed(step.attentionLayer)) {
    const uint32_t attnLayer = step.attentionLayer;
    const uint32_t globalOrdinal = geometry_.kvLayout.globalOrdinal(attnLayer);
    const ops::AttentionVariant variant = geometry_.attentionVariant(attnLayer);
    const ops::LaneTable &pageTables = step.pageTables[geometry_.kvLayout.blockPage(attnLayer)];
    linear.add(step.graph,
               {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
                .prepared = std::move(*normalized)},
               layer.mixer.inputProjection, linear.plan(layer.mixer.inputProjection, step.rows));
    ops::PagedAttention::addProjection(step.graph, b.fullPacked, layer.mixer.queryNorm, layer.mixer.keyNorm,
                                       b.ropeCos, b.ropeSin, b.fullQueries, step.kvLayers[attnLayer], pageTables,
                                       step.attentionSequences(), step.attentionRows(false),
                                       geometry_.attentionQueryHeads, geometry_.kvLayout, variant,
                                       b.invalidTensorFault);
    const std::vector<ops::AttentionBlocks> blocks =
        step.decode ? addDecodeDcBox(step, globalOrdinal) : addPrefillDcBox(step, attnLayer, globalOrdinal);
    addPrefillMixer(step, layer.mixer, {}, BlockOutput{sublayerOutput, {}}, blocks, /*projected=*/true);
  } else {
    addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  }
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, layer.ffn.projections()));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (index + 1 < geometry_.layers)
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[index + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode ? linear.plan(weights_.layers[index + 1].mixer.inputProjection, step.rows).input()
                    : ops::LinearInput::Plain};
  else if (step.decode)
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     linear.plan(vocabularyProjection(), step.rows).input()};
  step.normalized = addPrefillPostNormedFfn(step, index, layer.ffn.projections(), ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer wrote its final norm with its FFN's post norm.
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    if (step.buffers.invalidTensorFault) {
      ops::DcBoxIndexer::addCheckRowsBf16Finite(step.graph, d->finalHidden, step.buffers.laneRows,
                                                geometry_.hiddenSize, step.rows, DCBOX_FAULT_NONFINITE_OUT,
                                                step.buffers.invalidTensorFault, d->step.lanes);
    }
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm,
            d->ranks);
  } else if (step.buffers.invalidTensorFault) {
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      const uint32_t lastRow = sequence.rowBegin + sequence.rows - 1;
      ops::DcBoxIndexer::addCheckF32Finite(
          step.graph, rowsOf<float>(step.buffers.hidden[0], lastRow, 1, geometry_.hiddenSize), geometry_.hiddenSize,
          DCBOX_FAULT_NONFINITE_OUT,
          backend_.view(step.buffers.invalidTensorFault, sequence.lane * sizeof(uint32_t), sizeof(uint32_t)));
    }
  }
  return step.buffers.hidden[0];
}

MuseGlimmerTarget::~MuseGlimmerTarget() {
#ifdef SPLASH_RUNTIME_INSTRUMENTATION
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  reg.entries.erase(this);
#endif
}

#ifdef SPLASH_RUNTIME_INSTRUMENTATION
void QwenTarget::setOmitDcBox(std::optional<uint32_t> boxId) noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  reg.entries[this].omitBoxPlus1 = boxId ? (*boxId + 1u) : 0u;
}

void QwenTarget::setCaptureDecodeDcBoxSelection(bool enabled) noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  auto &st = reg.entries[this];
  st.captureDecode = enabled;
  if (!enabled) st.capturedDecode = {};
}

QwenTarget::DcBoxDecodeSelection QwenTarget::takeDecodeDcBoxSelection() noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  const auto it = reg.entries.find(this);
  if (it == reg.entries.end()) return {};
  return std::exchange(it->second.capturedDecode, {});
}

void QwenTarget::setFrozenDecodeDcBoxSelection(
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> rowBoxes) noexcept {
  auto &reg = dcBoxInstrumentationRegistry();
  std::scoped_lock lock(reg.mutex);
  if (rowBoxes.empty()) reg.entries[this].frozenDecodeRowBoxes.reset();
  else reg.entries[this].frozenDecodeRowBoxes = std::move(rowBoxes);
}
#endif

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const MuseGlimmerLayout &, const QwenTargetGeometry &geometry, uint32_t,
                                              uint64_t) {
  const DcBoxLayout l = dcBoxLayout(geometry);
  return {l.prefillBytes, l.decodeBytes, 0};
}

} // namespace splash::model
