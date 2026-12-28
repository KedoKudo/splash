// End-to-end verification of Muse-Glimmer DC-Box R=0 component-specific attention dispatch,
// token-major V layout, located tree verification, staged prefill single/multi-split gates,
// Flags-Off / All-Selected dense parity, live-delta SSD spill replay, and per-lane GPU nonfinite faults.

#include "Bfloat16.hpp"
#include "ClaimScope.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "TargetHarness.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestModel.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "engine/Cache.hpp"
#include "engine/Engine.hpp"
#include "engine/KvPageTier.hpp"
#include "engine/KvPool.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Status.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DcBoxIndexer.h"
#include "metal/abi/PagedAttention.h"
#include "model/KvBlockCache.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SlotFile.hpp"
#include "model/SsdReaders.hpp"
#include "ops/AneFfn.hpp"
#include "ops/DcBoxIndexer.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/KvSlotFormat.hpp"
#include "ops/LaneTable.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using namespace splash;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::require;

inline float bfloat16ToFloat(uint16_t v) noexcept { return bf16ToFloat(v); }
inline uint16_t floatToBfloat16(float v) noexcept { return floatToBf16(v); }

namespace {

constexpr uint32_t kQHeads = 32;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kGqaGroup = kQHeads / kKvHeads;
constexpr uint32_t kPackedStride = (2 * kQHeads + 2 * kKvHeads) * kHeadDim; // 8704
constexpr uint32_t kPageTokens = kv::kPageTokens;
constexpr uint32_t kDcBoxDensePages = 64u;
constexpr uint32_t kDcBoxDenseTokens = kDcBoxDensePages * kPageTokens; // 2,048

// Raw FP32 logit and KL tolerance bounds at exact 40.0F reference output_norm scale (no post-softcap rescaling).
constexpr float kAllSelectedAlignedMaxLogitDiff = 1.0e-3f;
constexpr double kAllSelectedAlignedMaxKl = 1.0e-6;
constexpr float kAllSelectedIndependentMaxLogitDiff = 0.045f;
constexpr double kAllSelectedIndependentMaxKl = 2.5e-5;
constexpr float kIsolatedS16MaxLogitDiff = 1.0e-3f;
constexpr double kIsolatedS16MaxKl = 1.0e-6;
constexpr float kUnionHostileCleanSplitMaxLogitDiff = 0.045f;
constexpr double kUnionHostileCleanSplitMaxKl = 2.5e-5;
constexpr float kFullModelPairedAllExcessMaxLogitDiff = 0.025f;
constexpr double kFullModelPairedAllKlFloor = 7.0e-5;
constexpr double kFullModelPairedAllKlRatio = 1.85;
constexpr float kFullModelPairedFrozenUnionExcessMaxLogitDiff = 0.030f;
constexpr double kFullModelPairedFrozenUnionKlFloor = 1.35e-4;
constexpr double kFullModelPairedFrozenUnionKlRatio = 1.85;
constexpr float kFullModelPairedUnionExcessMaxLogitDiff = 0.100f;
constexpr double kFullModelPairedUnionKlFloor = 2.0e-4;
constexpr double kFullModelPairedUnionKlRatio = 5.5;
constexpr float kFullModelKvValMargin = 5.0e-3f;
constexpr uint32_t kFullModelKvUlpMargin = 4u;

kv::Layout museGlobalLayout(kv::Format fmt, uint32_t boxTokens = 16, uint32_t layers = 4) {
  uint64_t sliding = 0;
  for (uint32_t l = 0; l < layers; ++l)
    if (l % 4 != 3) sliding |= uint64_t{1} << l;
  return kv::Layout{.attentionLayers = layers,
                    .kvHeads = kKvHeads,
                    .headDimension = kHeadDim,
                    .format = fmt,
                    .indexDimension = 0,
                    .valuesTokenMajor = true,
                    .windowTokens = 2047,
                    .windowedLayers = sliding,
                    .reads = kv::Reads::SelectedBlocks,
                    .indexKind = kv::IndexKind::DcBox,
                    .indexBoxTokens = boxTokens};
}

float rmsNormElement(const float *x, const float *w, uint32_t d, double eps) {
  double sumSq = 0.0;
  for (uint32_t i = 0; i < kHeadDim; ++i) sumSq += double(x[i]) * double(x[i]);
  const float inv = float(1.0 / std::sqrt(sumSq / double(kHeadDim) + eps));
  return bfloat16ToFloat(floatToBfloat16(x[d] * inv * w[d]));
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Deterministic asymmetric Q, Gate, K, V packed rows where head 0 and head 1 have distinct signs/ranges.
void fillAsymmetricPackedRow(uint16_t *row, uint32_t tokenPos) {
  const float p = float(tokenPos + 1);
  // Q: [0 .. 32*128)
  for (uint32_t h = 0; h < kQHeads; ++h) {
    const float hSign = (h < kGqaGroup) ? 1.0f : -1.0f;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float val = hSign * (0.25f + 0.03f * float((h * 7 + d * 3 + tokenPos) % 19)) *
                        std::sin(0.11f * p + 0.07f * float(d) + 0.31f * float(h));
      row[h * kHeadDim + d] = floatToBfloat16(val);
    }
  }
  // Gates (GatesAfterQueries = true): [32*128 .. 64*128) with distinguishable per-head sigmoid values.
  for (uint32_t h = 0; h < kQHeads; ++h) {
    const float gateBase = -2.0f + 4.0f * float(h) / float(kQHeads - 1);
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float val = gateBase + 0.25f * std::cos(0.13f * float(d) + 0.05f * p);
      row[(kQHeads + h) * kHeadDim + d] = floatToBfloat16(val);
    }
  }
  // K: [64*128 .. 66*128) — head 0 positive-biased, head 1 negative-biased.
  for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
    const float bias = kh == 0 ? 0.6f : -0.8f;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float val = bias + 0.35f * std::cos(0.17f * p + 0.09f * float(d) + 1.1f * float(kh));
      row[(2 * kQHeads + kh) * kHeadDim + d] = floatToBfloat16(val);
    }
  }
  // V: [66*128 .. 68*128) — head 0 in [+0.4, +1.6], head 1 in [-2.2, -0.7] so any cross-head mix fails loudly.
  for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
    const float base = kh == 0 ? 1.0f : -1.45f;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float val = base + 0.5f * std::sin(0.19f * p + 0.05f * float(d) + 2.3f * float(kh));
      row[(2 * kQHeads + kKvHeads + kh) * kHeadDim + d] = floatToBfloat16(val);
    }
  }
}

void fillHostilePackedRow(uint16_t *row, float magnitude) {
  fillAsymmetricPackedRow(row, 999);
  for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float sign = ((d + kh) & 1u) ? 1.0f : -1.0f;
      row[(2 * kQHeads + kh) * kHeadDim + d] = floatToBfloat16(sign * magnitude);
      row[(2 * kQHeads + kKvHeads + kh) * kHeadDim + d] = floatToBfloat16(-sign * magnitude);
    }
  }
}

// Reads one token's dequantized K and V from PageStorage (global layer `layer`, page `page`, token `tokInPage`).
void readStoredKv(const kv::PageStorage &storage, uint32_t page, uint32_t layer, uint32_t tokInPage,
                  std::array<std::array<float, kHeadDim>, kKvHeads> &kOut,
                  std::array<std::array<float, kHeadDim>, kKvHeads> &vOut) {
  const kv::Layout layout = storage.layout();
  const auto spans = storage.layerSpans(page, layer);
  if (layout.format == kv::Format::BFloat16) {
    const auto *kPtr = reinterpret_cast<const uint16_t *>(spans[SPLASH_KV_KEYS].data());
    const auto *vPtr = reinterpret_cast<const uint16_t *>(spans[SPLASH_KV_VALUES].data());
    // Head-major [head][token][dim] for both K and plain token-major V: head 1 token 0 starts at element 4096.
    for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
      const size_t base = size_t(kh) * kPageTokens * kHeadDim + size_t(tokInPage) * kHeadDim;
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        kOut[kh][d] = bfloat16ToFloat(kPtr[base + d]);
        vOut[kh][d] = bfloat16ToFloat(vPtr[base + d]);
      }
    }
  } else {
    // INT8 blocked 4x32 token-major K and V: head h, block b=tok/4, tile t=d/32, row=tok%4, col=d%32.
    const auto *kPtr = reinterpret_cast<const int8_t *>(spans[SPLASH_KV_KEYS].data());
    const auto *ksPtr = reinterpret_cast<const float *>(spans[SPLASH_KV_KEY_SCALES].data());
    const auto *vPtr = reinterpret_cast<const int8_t *>(spans[SPLASH_KV_VALUES].data());
    const auto *vsPtr = reinterpret_cast<const float *>(spans[SPLASH_KV_VALUE_SCALES].data());
    for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
      const float ks = ksPtr[splash_kv_scale_element(kh, tokInPage)];
      const float vs = vsPtr[splash_kv_scale_element(kh, tokInPage)];
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const size_t idx = splash_kv_block_element(kh, tokInPage, d, kHeadDim);
        kOut[kh][d] = float(kPtr[idx]) * ks;
        vOut[kh][d] = float(vPtr[idx]) * vs;
      }
    }
  }
}

void runCommand(metal::MetalBackend &backend, metal::CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
}

// Test 1: Asymmetric head 0 != head 1 round-trip through QKV store, _vt path commit, SlotFormat v2, and KvBlockCache.
void testAsymmetricHeadTokenMajorRoundTrip(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout = museGlobalLayout(fmt, 16, 4);
    const uint32_t globalLayer = 3;
    const uint32_t extentPages = layout.extentAlignmentPages();
    kv::PageStorage storage(backend, governor.allocationAdmission(), layout, 2 * extentPages, extentPages);
    require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "allocate extent 0 failed");
    require(static_cast<bool>(storage.allocateExtent(1, kv::PageForm::Full)), "allocate extent 1 failed");

    // 1a. Store 64 tokens via attention_{q8,bf16}_qkv_kv2_g16_d128_vt_nope_e5_f32_checked.
    constexpr uint32_t kTokens = 64;
    auto packed = backend.allocateBuffer(kTokens * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                         "t1-packed");
    auto *pWords = static_cast<uint16_t *>(packed.contents());
    for (uint32_t t = 0; t < kTokens; ++t) fillAsymmetricPackedRow(pWords + t * kPackedStride, t);

    auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t1-qnorm");
    auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t1-knorm");
    std::fill_n(static_cast<float *>(qNormBuf.contents()), kHeadDim, model::MuseGlimmerLayout::queryScale);
    std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
    ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
    ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

    auto queries =
        backend.allocateBuffer(uint64_t{kQHeads} * kTokens * kHeadDim * sizeof(uint16_t), metal::BufferStorage::Shared,
                               "t1-queries");
    auto pageTable = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t1-pt");
    const std::array<uint32_t, 4> physPages{0, 1, 2, 3};
    storage.writeEntries(physPages, 0, pageTable);
    auto laneRows = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t1-lr");
    *static_cast<SplashLaneRows *>(laneRows.contents()) = {0, kTokens};
    auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t1-fault");
    *static_cast<uint32_t *>(fault.contents()) = 0;

    const kv::ChunkedPrefillParams seq = ops::PagedAttention::chunkParams(0, kTokens, 4);
    {
      metal::CommandGraph graph;
      ops::PagedAttention::addProjection(graph, packed, qNorm, kNorm, {}, {}, queries, storage.layers()[globalLayer],
                                         ops::laneTable({std::span(&pageTable, 1)}), std::span(&seq, 1),
                                         {laneRows, kTokens}, kQHeads, layout, {.rotated = false}, fault);
      runCommand(backend, graph);
    }
    require(*static_cast<const uint32_t *>(fault.contents()) == 0, "finite QKV projection set fault bit");

    // 1b. Verify head 0 vs head 1 physical placement (BF16 head 1 token 0 at exact element offset 4096!).
    std::vector<std::array<std::array<float, kHeadDim>, kKvHeads>> storedK(kTokens), storedV(kTokens);
    for (uint32_t t = 0; t < kTokens; ++t)
      readStoredKv(storage, physPages[t / kPageTokens], globalLayer, t % kPageTokens, storedK[t], storedV[t]);
    if (fmt == kv::Format::BFloat16) {
      const auto spans = storage.layerSpans(0, globalLayer);
      const auto *vPtr = reinterpret_cast<const uint16_t *>(spans[SPLASH_KV_VALUES].data());
      const float h0t0d0 = bfloat16ToFloat(vPtr[0]);
      const float h1t0d0 = bfloat16ToFloat(vPtr[4096]); // head 1, token 0, dim 0 = 1 * 32 * 128 = 4096!
      const float expectH0 = bfloat16ToFloat(pWords[(2 * kQHeads + kKvHeads + 0) * kHeadDim + 0]);
      const float expectH1 = bfloat16ToFloat(pWords[(2 * kQHeads + kKvHeads + 1) * kHeadDim + 0]);
      require(h0t0d0 == expectH0 && h1t0d0 == expectH1 && h0t0d0 > 0.0f && h1t0d0 < 0.0f,
              "BF16 head-major plain token-major V did not place head 1 token 0 at element 4096");
    } else {
      require(storedV[0][0][0] > 0.2f && storedV[0][1][0] < -0.5f,
              "INT8 blocked 4x32 token-major V mixed head 0 and head 1");
    }

    // 1c. Verify _vt path commit across page boundary (committed = 30, path = 0b10110 -> slots {1,2,4} to {0,1,2}).
    constexpr uint32_t kCommitted = 30;
    const auto expectSlot1K = storedK[kCommitted + 1], expectSlot1V = storedV[kCommitted + 1];
    const auto expectSlot2K = storedK[kCommitted + 2], expectSlot2V = storedV[kCommitted + 2];
    const auto expectSlot4K = storedK[kCommitted + 4], expectSlot4V = storedV[kCommitted + 4];
    auto paths = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t1-paths");
    *static_cast<uint32_t *>(paths.contents()) = 0b10110u; // accepts rows {1, 2, 4} -> compacted to {30, 31, 32}
    {
      metal::CommandGraph graph;
      const uint32_t committedArr[1] = {kCommitted};
      ops::PagedAttention::addPathCommit(graph, layout.forPage(0), layout.usedSlots(0), storage.layerExtentPages(),
                                         ops::laneTable({std::span(&pageTable, 1)}), committedArr, 8, paths);
      runCommand(backend, graph);
    }
    const std::array<std::pair<uint32_t, const std::array<std::array<float, kHeadDim>, kKvHeads> *>, 3> checkK{
        {{30, &expectSlot1K}, {31, &expectSlot2K}, {32, &expectSlot4K}}};
    const std::array<std::pair<uint32_t, const std::array<std::array<float, kHeadDim>, kKvHeads> *>, 3> checkV{
        {{30, &expectSlot1V}, {31, &expectSlot2V}, {32, &expectSlot4V}}};
    for (size_t i = 0; i < 3; ++i) {
      std::array<std::array<float, kHeadDim>, kKvHeads> gotK{}, gotV{};
      readStoredKv(storage, physPages[checkK[i].first / kPageTokens], globalLayer, checkK[i].first % kPageTokens, gotK,
                   gotV);
      for (uint32_t kh = 0; kh < kKvHeads; ++kh)
        for (uint32_t d = 0; d < kHeadDim; ++d)
          require(gotK[kh][d] == (*checkK[i].second)[kh][d] && gotV[kh][d] == (*checkV[i].second)[kh][d],
                  "kv_path_commit _vt corrupted compacted head K/V across page boundary (fmt=" +
                      std::string(kv::formatName(fmt)) + " tok=" + std::to_string(checkK[i].first) +
                      " kh=" + std::to_string(kh) + " d=" + std::to_string(d) + " gotK=" + std::to_string(gotK[kh][d]) +
                      " expK=" + std::to_string((*checkK[i].second)[kh][d]) + " gotV=" + std::to_string(gotV[kh][d]) +
                      " expV=" + std::to_string((*checkV[i].second)[kh][d]) + ")");
    }

    // 1d. Round-trip page 0 through SlotFormat v2 + SlotFile + KvBlockCache and verify both heads match identically.
    const kv::SlotFormat slotFormat(layout);
    require(slotFormat.version() == 2 && slotFormat.recordPitch() == (fmt == kv::Format::Int8 ? 2112u : 4096u),
            "unexpected SlotFormat v2 recordPitch for MuseGlimmer DC-Box");
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 26);
    auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    auto baseFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
    auto winFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
    engine::KvPageTier tier(storage, slotFormat, {baseFile, winFile}, readers);
    const auto slot = tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
    const std::array<uint32_t, 1> blk0{0};
    auto write = tier.demote(blk0, slot, kv::componentBit(kv::Component::Base), engine::WriteClass::Spill, {});
    while (!write->ready()) {
      tier.poll();
      std::this_thread::yield();
    }
    require(write->finish(), "SlotFormat v2 Base write failed");
    const std::array<uint32_t, 1> dstBlk{extentPages};
    auto restore = tier.restore(slot, kv::componentBit(kv::Component::Base), dstBlk, {});
    tier.submitRestores();
    while (!restore->ready()) {
      tier.poll();
      std::this_thread::yield();
    }
    require(restore->finish(), "SlotFormat v2 Base restore failed");
    for (uint32_t tok = 0; tok < kPageTokens; ++tok) {
      std::array<std::array<float, kHeadDim>, kKvHeads> aK{}, aV{}, bK{}, bV{};
      readStoredKv(storage, 0, globalLayer, tok, aK, aV);
      readStoredKv(storage, extentPages, globalLayer, tok, bK, bV);
      require(aK == bK && aV == bV, "SlotFormat v2 round-trip mismatch on head 0/1");
    }
  }
  std::cout << "muse_dcbox_spill_test: asymmetric head token-major round-trip (INT8 & BF16) PASS\n";
}

// Exact scalar FP32 CPU oracle for gated multi-head attention (GatesAfterQueries = true, scale = 1/sqrt(128)).
std::vector<float> cpuAttentionOracle(const uint16_t *packedRows, const float *qNormW, const kv::PageStorage &storage,
                                      uint32_t globalLayer, std::span<const uint32_t> physPages, uint32_t rowCount,
                                      const std::function<bool(uint32_t row, uint32_t keyPos)> &attends,
                                      uint32_t totalKeys) {
  std::vector<std::array<std::array<float, kHeadDim>, kKvHeads>> allK(totalKeys), allV(totalKeys);
  for (uint32_t k = 0; k < totalKeys; ++k)
    readStoredKv(storage, physPages[k / kPageTokens], globalLayer, k % kPageTokens, allK[k], allV[k]);

  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  std::vector<float> out(size_t(rowCount) * kQHeads * kHeadDim, 0.0f);
  for (uint32_t r = 0; r < rowCount; ++r) {
    const uint16_t *pRow = packedRows + size_t(r) * kPackedStride;
    for (uint32_t qh = 0; qh < kQHeads; ++qh) {
      const uint32_t kh = qh / kGqaGroup;
      std::array<float, kHeadDim> qRaw{}, qVec{}, gVec{};
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        qRaw[d] = bfloat16ToFloat(pRow[qh * kHeadDim + d]);
        gVec[d] = sigmoid(bfloat16ToFloat(pRow[(kQHeads + qh) * kHeadDim + d]));
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) qVec[d] = rmsNormElement(qRaw.data(), qNormW, d, SPLASH_RMS_EPSILON_E5);

      float maxScore = -std::numeric_limits<float>::infinity();
      std::vector<float> scores(totalKeys, -std::numeric_limits<float>::infinity());
      for (uint32_t k = 0; k < totalKeys; ++k) {
        if (!attends(r, k)) continue;
        double dot = 0.0;
        for (uint32_t d = 0; d < kHeadDim; ++d) dot += double(qVec[d]) * double(allK[k][kh][d]);
        scores[k] = float(dot) * scale;
        maxScore = std::max(maxScore, scores[k]);
      }
      double sumExp = 0.0;
      std::array<double, kHeadDim> acc{};
      for (uint32_t k = 0; k < totalKeys; ++k) {
        if (!attends(r, k)) continue;
        const double w = std::exp(double(scores[k] - maxScore));
        sumExp += w;
        for (uint32_t d = 0; d < kHeadDim; ++d) acc[d] += w * double(allV[k][kh][d]);
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float val = sumExp > 0.0 ? float(acc[d] / sumExp) * gVec[d] : 0.0f;
        out[(size_t(r) * kQHeads + qh) * kHeadDim + d] = val;
      }
    }
  }
  return out;
}

// Test 2a: Decode Located Tree Test (S=1..16 ragged trees, {0,2} excluding slot 1, pos%32 in {29,30,31},
// mixed PAGED + KvBlockCache locations) vs scalar CPU oracle + hostile sibling (+-1e3) rollback parity.
void testDecodeLocatedTreeAndHostileRollback(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);
  ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout = museGlobalLayout(fmt, 16, 4);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t globalLayer = 3;
    const uint32_t extentPages = layout.extentAlignmentPages();
    kv::PageStorage storage(backend, governor.allocationAdmission(), layout, 3 * extentPages, extentPages);
    require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "t2a extent 0 failed");
    require(static_cast<bool>(storage.allocateExtent(1, kv::PageForm::Full)), "t2a extent 1 failed");
    require(static_cast<bool>(storage.allocateExtent(2, kv::PageForm::Index)), "t2a index extent 2 failed");

    auto budget = std::make_shared<model::DiskBudget>(uint64_t{1} << 26);
    auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    auto baseFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
    auto winFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
    engine::KvPageTier tier(storage, slotFormat, {baseFile, winFile}, readers);

    model::SparseKvShape shape{.blockTokens = 16, .selectedBlocks = 8, .verifyRows = 16, .denseHistoryTokens = 128};
    model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                   {.shape = shape,
                                    .targetBytes = uint64_t{4} << 20,
                                    .readers = readers,
                                    .format = slotFormat,
                                    .lanes = 1});
    require(blockCache.reserveLane(0).granted(), "t2a blockCache reserveLane failed");

    auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2a-qnorm");
    auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2a-knorm");
    std::vector<float> qNormVec(kHeadDim, model::MuseGlimmerLayout::queryScale);
    std::copy(qNormVec.begin(), qNormVec.end(), static_cast<float *>(qNormBuf.contents()));
    std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
    ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
    ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

    // Test across pos % 32 in {29, 30, 31} (committed = 93, 94, 95 -> straddling page 2 -> page 3!).
    for (const uint32_t committed : {93u, 94u, 95u}) {
      // Populate committed prefix [0..committed) on Full pages {0, 1, 2, 3}, then spill pages 0 & 1 to SlotFile.
      const std::array<uint32_t, 4> fullPages{0, 1, 2, 3};
      auto fullPt = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2a-full-pt");
      auto fullIdx = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2a-full-idx");
      storage.writeEntries(fullPages, 0, fullPt);
      storage.writeIndexEntries(fullPages, 0, fullIdx);

      auto histPacked = backend.allocateBuffer(committed * kPackedStride * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "t2a-hist-packed");
      for (uint32_t t = 0; t < committed; ++t)
        fillAsymmetricPackedRow(static_cast<uint16_t *>(histPacked.contents()) + t * kPackedStride, t);
      auto histQ = backend.allocateBuffer(uint64_t{kQHeads} * (committed + 32) * kHeadDim * sizeof(uint16_t),
                                          metal::BufferStorage::Shared, "t2a-hist-q");
      auto histLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2a-hist-lr");
      *static_cast<SplashLaneRows *>(histLr.contents()) = {0, committed};
      auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-fault");
      *static_cast<uint32_t *>(fault.contents()) = 0;

      const kv::ChunkedPrefillParams histSeq = ops::PagedAttention::chunkParams(0, committed, 4);
      {
        metal::CommandGraph graph;
        ops::PagedAttention::addProjection(graph, histPacked, qNorm, kNorm, {}, {}, histQ,
                                           storage.layers()[globalLayer], ops::laneTable({std::span(&fullPt, 1)}),
                                           std::span(&histSeq, 1), {histLr, committed}, kQHeads, layout,
                                           {.rotated = false}, fault);
        const ops::DcBoxBuildRequest bReq{.boxTokens = 16,
                                          .firstBox = 0,
                                          .boxCount = committed / 16,
                                          .int8Keys = fmt == kv::Format::Int8,
                                          .usePageTable = true,
                                          .valuesTokenMajor = true,
                                          .kvExtentPages = storage.layers()[globalLayer].extent_pages,
                                          .kvLayerOffset = storage.layers()[globalLayer].offset,
                                          .indexOffset = storage.indexOffset(0)};
        if (fmt == kv::Format::Int8)
          ops::DcBoxIndexer::addBuildInt8(graph, {}, {}, fullPt, fullIdx, {}, fault, bReq);
        else
          ops::DcBoxIndexer::addBuildBf16(graph, {}, fullPt, fullIdx, {}, fault, bReq);
        runCommand(backend, graph);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0, "prefix build faulted");

      // Spill pages 0 and 1 to SlotFile and copy their index plane to Index pages 8 and 9!
      std::array<std::shared_ptr<engine::KvDiskSlot>, 2> diskSlots;
      for (uint32_t p = 0; p < 2; ++p) {
        diskSlots[p] = tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
        const std::array<uint32_t, 1> blk{p};
        auto wr = tier.demote(blk, diskSlots[p], kv::componentBit(kv::Component::Base), engine::WriteClass::Spill, {});
        while (!wr->ready()) {
          tier.poll();
          std::this_thread::yield();
        }
        require(wr->finish(), "t2a spill write failed");
      }
      const uint32_t idxPage0 = 2 * extentPages, idxPage1 = 2 * extentPages + 1;
      const std::array<kv::PageCopy, 2> copies{{{0, idxPage0}, {1, idxPage1}}};
      storage.copyPages(copies);

      // Mixed page table: pages 0, 1 are Index (KvBlockCache); pages 2, 3 are Full (PAGED)!
      const std::array<uint32_t, 4> mixedPages{idxPage0, idxPage1, 2, 3};
      auto mixedPt = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2a-mixed-pt");
      auto mixedIdx = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2a-mixed-idx");
      storage.writeEntries(mixedPages, 0, mixedPt);
      storage.writeIndexEntries(mixedPages, 0, mixedIdx);
      auto chunk = std::make_shared<model::KvPageSources::Chunk>();
      chunk->pages[0] = {.block = 100 + committed, .copy = tier.copy(diskSlots[0])};
      chunk->pages[1] = {.block = 200 + committed, .copy = tier.copy(diskSlots[1])};
      chunk->indexPages = 2;
      auto sources = std::make_shared<model::KvPageSources>(
          std::vector<std::shared_ptr<const model::KvPageSources::Chunk>>{chunk}, 4);

      // Run a ragged S=5 verify tree where slot 1 is a rejected sibling (path {0, 2, 4} excludes slots {1, 3}!).
      constexpr uint32_t kRows = 5;
      constexpr uint32_t kLaneCap = 16;
      auto runVerify = [&](bool hostileSlot1) {
        auto vPacked = backend.allocateBuffer(kLaneCap * kPackedStride * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "t2a-vpacked");
        std::memset(vPacked.contents(), 0, vPacked.sizeBytes());
        for (uint32_t r = 0; r < kRows; ++r) {
          uint16_t *dst = static_cast<uint16_t *>(vPacked.contents()) + r * kPackedStride;
          if (hostileSlot1 && r == 1) fillHostilePackedRow(dst, 1000.0f);
          else fillAsymmetricPackedRow(dst, committed + r);
        }
        auto vQueries = backend.allocateBuffer(uint64_t{kQHeads} * (kLaneCap + 32) * kHeadDim * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "t2a-vq");
        auto vLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2a-vlr");
        *static_cast<SplashLaneRows *>(vLr.contents()) = {0, kRows};
        auto treeBuf = backend.allocateBuffer(kLaneCap * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "t2a-tr");
        auto *tree = static_cast<SplashTreeRow *>(treeBuf.contents());
        std::memset(tree, 0, treeBuf.sizeBytes());
        // Row 0: root {0}; Row 1: sibling {0, 1}; Row 2: accepted {0, 2}; Row 3: sibling {0, 1, 3}; Row 4: {0, 2, 4}
        tree[0] = {.ancestors = 0b00001u, .depth = 0};
        tree[1] = {.ancestors = 0b00011u, .depth = 1};
        tree[2] = {.ancestors = 0b00101u, .depth = 1};
        tree[3] = {.ancestors = 0b01011u, .depth = 2};
        tree[4] = {.ancestors = 0b10101u, .depth = 2};

        const uint32_t listStride = ops::DcBoxIndexer::listStrideR0(16, 8);
        const uint32_t maskWords = 16;
        auto ubBuf = backend.allocateBuffer(kLaneCap * 16 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-ub");
        auto midBuf = backend.allocateBuffer(kLaneCap * 16 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-mid");
        auto maskBuf =
            backend.allocateBuffer(kLaneCap * maskWords * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-mask");
        auto rowMasksBuf = backend.allocateBuffer(kLaneCap * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-rm");
        auto listsBuf =
            backend.allocateBuffer(4 * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-lists");
        auto countsBuf = backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-counts");
        auto locsBuf =
            backend.allocateBuffer(4 * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-locs");
        auto ovfBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-ovf");
        *static_cast<uint32_t *>(ovfBuf.contents()) = 0;
        *static_cast<uint32_t *>(fault.contents()) = 0;

        const kv::ChunkedPrefillParams decSeq = ops::PagedAttention::chunkParams(committed, kLaneCap, 4);
        const ops::AttentionWorkspace ws{uint64_t{8} << 20, uint64_t{1} << 20};
        auto partials = backend.allocateBuffer(ws.partialsBytes, metal::BufferStorage::Shared, "t2a-part");
        auto stats = backend.allocateBuffer(ws.statisticsBytes, metal::BufferStorage::Shared, "t2a-stat");
        auto outHidden = backend.allocateBuffer(kLaneCap * kQHeads * kHeadDim * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "t2a-out");
        const ops::AttentionPlan plan =
            operators.attention(std::span(&decSeq, 1), kQHeads, layout, ws, ops::StepKind::Decode, {.selectedBlocks = 64});

        model::SpilledKvReads spilled(blockCache, {sources}, locsBuf);
        {
          metal::CommandGraph graph;
          // Store into mixedPt (pages 2, 3 are Full -> stores rows [committed..committed+5) safely!)
          ops::PagedAttention::addProjection(graph, vPacked, qNorm, kNorm, {}, {}, vQueries,
                                             storage.layers()[globalLayer], ops::laneTable({std::span(&mixedPt, 1)}),
                                             std::span(&decSeq, 1), {vLr, kLaneCap, treeBuf}, kQHeads, layout,
                                             {.rotated = false}, fault);
          const uint32_t posArr[1] = {committed}, stageArr[1] = {0}, strideArr[1] = {decSeq.chunk_stride};
          ops::DcBoxIndexer::addScoreTree(graph, vQueries, vLr, ops::laneTable({std::span(&mixedIdx, 1)}), ubBuf,
                                          midBuf, fault,
                                          {.lanes = 1,
                                           .laneCap = kLaneCap,
                                           .scoreStride = 16,
                                           .boxTokens = 16,
                                           .indexOffset = storage.indexOffset(0),
                                           .firstPositions = posArr,
                                           .stageRows = stageArr,
                                           .chunkStrides = strideArr});
          ops::DcBoxIndexer::addSelectTree(graph, ubBuf, midBuf, treeBuf, vLr, maskBuf, rowMasksBuf, ovfBuf,
                                           {.lanes = 1,
                                            .laneCap = kLaneCap,
                                            .scoreStride = 16,
                                            .boxTokens = 16,
                                            .sinkBoxes = 1,
                                            .hotBoxes = 2,
                                            .kFar = 8,
                                            .maskWords = maskWords,
                                            .firstPositions = posArr});
          const ops::AttentionBlocks blks{listsBuf, countsBuf, listStride, 0, {}, {}, rowMasksBuf};
          const ops::BlockListRows blr{0, kLaneCap, committed, 0};
          ops::PagedAttention::addBlockLists(graph, maskBuf, maskWords, std::span(&blr, 1), {vLr, kLaneCap}, blks);
          const ops::AttentionBlocks located =
              spilled.verify(graph, 0, blks, plan.sequences().front().lists());
          const ops::AttentionHistory hist{storage.layers()[globalLayer], located};
          static_cast<void>(ops::PagedAttention::addAttention(
              graph, plan, vQueries, partials, stats, std::span(&decSeq, 1), ops::laneTable({std::span(&mixedPt, 1)}),
              std::span(&hist, 1), {vLr, kLaneCap, treeBuf}, {vPacked, outHidden, ops::AttentionOutput::Every}));
          runCommand(backend, graph);
        }
        spilled.end();
        require(spilled.failures().empty() && *static_cast<const uint32_t *>(fault.contents()) == 0,
                "t2a located decode tree verify failed or faulted");

        std::vector<uint16_t> rawOut(kRows * kQHeads * kHeadDim);
        std::memcpy(rawOut.data(), outHidden.contents(), rawOut.size() * sizeof(uint16_t));
        return std::pair{rawOut, vPacked};
      };

      auto [cleanOut, cleanPacked] = runVerify(false);
      // Compare all 5 ragged tree rows against scalar FP32 CPU oracle (fullPages holds the ground-truth K/V!).
      const auto oracle = cpuAttentionOracle(
          static_cast<const uint16_t *>(cleanPacked.contents()), qNormVec.data(), storage, globalLayer, fullPages,
          kRows,
          [&](uint32_t r, uint32_t k) {
            if (k < committed) return true; // All boxes selected since kFar=8 >= 5!
            const uint32_t anc[5] = {0b00001u, 0b00011u, 0b00101u, 0b01011u, 0b10101u};
            return k < committed + kRows && ((anc[r] >> (k - committed)) & 1u) != 0u;
          },
          committed + kRows);
      float maxDiff = 0.0f;
      for (size_t i = 0; i < cleanOut.size(); ++i)
        maxDiff = std::max(maxDiff, std::abs(bfloat16ToFloat(cleanOut[i]) - oracle[i]));
      const float tol = fmt == kv::Format::BFloat16 ? 2.5e-2f : 5.0e-2f;
      require(maxDiff <= tol, "t2a located tree decode mismatch vs CPU oracle: maxDiff=" + std::to_string(maxDiff));

      // Hostile sibling (+-1e3 in rejected slot 1): accepted path {0, 2, 4} MUST be bit-for-bit identical!
      auto [hostileOut, _] = runVerify(true);
      for (const uint32_t acceptedRow : {0u, 2u, 4u}) {
        const size_t begin = size_t(acceptedRow) * kQHeads * kHeadDim;
        for (size_t i = 0; i < kQHeads * kHeadDim; ++i)
          require(hostileOut[begin + i] == cleanOut[begin + i],
                  "hostile sibling +-1e3 in rejected slot 1 altered accepted path row " + std::to_string(acceptedRow));
      }

      // Now run _vt path commit + dcbox_build_commit on accepted path {0, 2, 4} (completing box 5 = [80..95] when
      // committed = 93..95, since committed + 3 >= 96!) and verify the committed DcBoxLayerPair is NOT polluted by +-1e3!
      const uint64_t diskBytesBefore = budget->usedBytes();
      auto retainedBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2a-ret");
      *static_cast<uint32_t *>(retainedBuf.contents()) = 0b10101u; // {0, 2, 4} -> 3 retained tokens!
      {
        metal::CommandGraph graph;
        const uint32_t commArr[1] = {committed};
        ops::PagedAttention::addPathCommit(graph, layout.forPage(0), layout.usedSlots(0), storage.layerExtentPages(),
                                           ops::laneTable({std::span(&mixedPt, 1)}), commArr, kLaneCap, retainedBuf);
        ops::DcBoxIndexer::addBuildCommit(
            graph, retainedBuf, ops::laneTable({std::span(&mixedPt, 1), std::span(&mixedIdx, 1)}), fault,
            {.lanes = 1,
             .globalLayers = 1,
             .boxTokens = 16,
             .int8Keys = fmt == kv::Format::Int8,
             .valuesTokenMajor = true,
             .kvExtentPages = storage.layers()[globalLayer].extent_pages,
             .kvLayerOffset0 = storage.layers()[globalLayer].offset,
             .kvLayerStride = 0,
             .indexLayerBytes = storage.indexLayerBytes(),
             .committed = commArr});
        runCommand(backend, graph);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0 && budget->usedBytes() == diskBytesBefore,
              "dcbox_build_commit faulted or wrote rejected tokens to SlotFile");
      // Box 5 ([80..95]) lives at page 2 (full page 2), slot 1 in page 2's index span (boxes 4 and 5 are on page 2!).
      const auto idxSpans = storage.indexSpans(2);
      const auto *boxes = reinterpret_cast<const DcBoxLayerPair *>(idxSpans[0].data());
      const DcBoxLayerPair &box5 = boxes[1];
      require(box5.flags == 0, "committed box 5 was polluted into mandatory flag by hostile sibling");
      // Verify box5's dequantized upper/lower bounds are bounded near normal key magnitude (<< 100, never 1000!).
      auto halfToFloat = [](uint16_t h) {
        __fp16 f;
        std::memcpy(&f, &h, sizeof(f));
        return float(f);
      };
      for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
        const float sc = halfToFloat(box5.scale[kh]);
        require(sc > 0.0f && sc * 127.0f < 25.0f,
                "committed box 5 scale was polluted by hostile +-1e3 sibling: amax=" + std::to_string(sc * 127.0f));
      }
    }
  }
  std::cout << "muse_dcbox_spill_test: decode located tree + hostile sibling rollback (INT8 & BF16) PASS\n";
}

// Test 2a-ext: Full S=1..16 verify tree rollback for retained row counts a in {1, 3, 7, 11, 16} across
// pos % 32 in {29, 30, 31} and pos % 4 == 3 with finite hostile siblings (+-1e3), verified against a sequential
// S=1 steps (bit-identical accepted KV & DcBoxLayerPair, written_bytes == 0 for rejected rows, exact attention parity).
void testExpandedTreeRollbackS16VsSequential(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);
  ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  constexpr uint32_t kRows = 16;
  constexpr uint32_t kLaneCap = 16;
  constexpr uint32_t kGlobalLayer = 3;

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout = museGlobalLayout(fmt, 16, 4);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t extentPages = layout.extentAlignmentPages();

    auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2e-qnorm");
    auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2e-knorm");
    std::fill_n(static_cast<float *>(qNormBuf.contents()), kHeadDim, model::MuseGlimmerLayout::queryScale);
    std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
    ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
    ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

    float worstVsSequential = 0.0f;
    for (const uint32_t committed : {93u, 94u, 95u}) {
      for (const uint32_t a : {1u, 3u, 7u, 11u, 16u}) {
        // Choose `a` accepted slots within [0..15] starting at 0, interleaved with rejected siblings when a < 16.
        std::vector<uint32_t> acceptedSlots;
        acceptedSlots.reserve(a);
        if (a == 16u) {
          for (uint32_t i = 0; i < 16u; ++i) acceptedSlots.push_back(i);
        } else {
          for (uint32_t k = 0; k < a; ++k) acceptedSlots.push_back((k * 15u) / std::max(1u, a));
        }
        uint32_t retainedMask = 0u;
        for (const uint32_t slot : acceptedSlots) retainedMask |= 1u << slot;

        // Build a valid 16-row ragged tree: accepted slots form a chain; rejected slots branch off the latest
        // accepted ancestor before them (so rejected siblings never appear in any accepted slot's ancestor mask!).
        std::array<SplashTreeRow, kRows> tree{};
        uint32_t chainMask = 0u;
        uint32_t chainDepth = 0u;
        std::array<uint32_t, kRows> slotTokenIndex{};
        uint32_t nextAcceptedOrd = 0u;
        for (uint32_t s = 0; s < kRows; ++s) {
          if ((retainedMask >> s) & 1u) {
            chainMask |= 1u << s;
            tree[s] = {.ancestors = chainMask, .depth = static_cast<uint16_t>(chainDepth)};
            slotTokenIndex[s] = committed + nextAcceptedOrd;
            ++chainDepth;
            ++nextAcceptedOrd;
          } else {
            tree[s] = {.ancestors = chainMask | (1u << s), .depth = static_cast<uint16_t>(chainDepth)};
            slotTokenIndex[s] = 10000u + s;
          }
        }

        struct StorageFixture final {
          kv::PageStorage storage;
          std::shared_ptr<model::DiskBudget> budget;
          std::shared_ptr<model::SsdReaders> readers;
          std::shared_ptr<model::SlotFile> baseFile, winFile;
          engine::KvPageTier tier;
          model::KvBlockCache blockCache;
          metal::MetalBuffer mixedPt, mixedIdx;
          std::shared_ptr<model::KvPageSources> sources;
          std::array<uint32_t, 4> mixedPages{};
          std::array<std::shared_ptr<engine::KvDiskSlot>, 2> diskSlots;

          StorageFixture(metal::MetalBackend &backend, engine::MemoryGovernor &governor, const kv::Layout &layout,
                         const kv::SlotFormat &slotFormat, uint32_t extentPages, uint32_t committed,
                         const ops::NormWeights &qNorm, const ops::NormWeights &kNorm, kv::Format fmt)
              : storage(backend, governor.allocationAdmission(), layout, 3 * extentPages, extentPages),
                budget(std::make_shared<model::DiskBudget>(uint64_t{1} << 26)),
                readers(std::make_shared<model::SsdReaders>(model::kSsdReaders)),
                baseFile(std::make_shared<model::SlotFile>(
                    model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
                    model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)})),
                winFile(std::make_shared<model::SlotFile>(
                    model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
                    model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)})),
                tier(storage, slotFormat, {baseFile, winFile}, readers),
                blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                           {.shape = {.blockTokens = 16, .selectedBlocks = 8, .verifyRows = 16,
                                      .denseHistoryTokens = 128},
                            .targetBytes = uint64_t{4} << 20,
                            .readers = readers,
                            .format = slotFormat,
                            .lanes = 1}) {
            require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "t2e extent 0 failed");
            require(static_cast<bool>(storage.allocateExtent(1, kv::PageForm::Full)), "t2e extent 1 failed");
            require(static_cast<bool>(storage.allocateExtent(2, kv::PageForm::Index)), "t2e index extent 2 failed");
            require(blockCache.reserveLane(0).granted(), "t2e blockCache reserveLane failed");

            const std::array<uint32_t, 4> fullPages{0, 1, 2, 3};
            auto fullPt = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2e-fpt");
            auto fullIdx = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2e-fidx");
            storage.writeEntries(fullPages, 0, fullPt);
            storage.writeIndexEntries(fullPages, 0, fullIdx);

            auto histPacked = backend.allocateBuffer(committed * kPackedStride * sizeof(uint16_t),
                                                     metal::BufferStorage::Shared, "t2e-hp");
            for (uint32_t t = 0; t < committed; ++t)
              fillAsymmetricPackedRow(static_cast<uint16_t *>(histPacked.contents()) + t * kPackedStride, t);
            auto histQ = backend.allocateBuffer(uint64_t{kQHeads} * (committed + 32) * kHeadDim * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "t2e-hq");
            auto histLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2e-hlr");
            *static_cast<SplashLaneRows *>(histLr.contents()) = {0, committed};
            auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-hfault");
            *static_cast<uint32_t *>(fault.contents()) = 0;
            const kv::ChunkedPrefillParams histSeq = ops::PagedAttention::chunkParams(0, committed, 4);
            {
              metal::CommandGraph graph;
              ops::PagedAttention::addProjection(graph, histPacked, qNorm, kNorm, {}, {}, histQ,
                                                 storage.layers()[kGlobalLayer],
                                                 ops::laneTable({std::span(&fullPt, 1)}), std::span(&histSeq, 1),
                                                 {histLr, committed}, kQHeads, layout, {.rotated = false}, fault);
              const ops::DcBoxBuildRequest bReq{.boxTokens = 16,
                                                .firstBox = 0,
                                                .boxCount = committed / 16,
                                                .int8Keys = fmt == kv::Format::Int8,
                                                .usePageTable = true,
                                                .valuesTokenMajor = true,
                                                .kvExtentPages = storage.layers()[kGlobalLayer].extent_pages,
                                                .kvLayerOffset = storage.layers()[kGlobalLayer].offset,
                                                .indexOffset = storage.indexOffset(0)};
              if (fmt == kv::Format::Int8)
                ops::DcBoxIndexer::addBuildInt8(graph, {}, {}, fullPt, fullIdx, {}, fault, bReq);
              else
                ops::DcBoxIndexer::addBuildBf16(graph, {}, fullPt, fullIdx, {}, fault, bReq);
              runCommand(backend, graph);
            }
            require(*static_cast<const uint32_t *>(fault.contents()) == 0, "t2e prefix build faulted");

            for (uint32_t p = 0; p < 2; ++p) {
              diskSlots[p] =
                  tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
              const std::array<uint32_t, 1> blk{p};
              auto wr =
                  tier.demote(blk, diskSlots[p], kv::componentBit(kv::Component::Base), engine::WriteClass::Spill, {});
              while (!wr->ready()) {
                tier.poll();
                std::this_thread::yield();
              }
              require(wr->finish(), "t2e spill write failed");
            }
            const uint32_t idxPage0 = 2 * extentPages, idxPage1 = 2 * extentPages + 1;
            const std::array<kv::PageCopy, 2> copies{{{0, idxPage0}, {1, idxPage1}}};
            storage.copyPages(copies);

            mixedPages = {idxPage0, idxPage1, 2, 3};
            mixedPt = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2e-mpt");
            mixedIdx = backend.allocateBuffer(8 * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2e-midx");
            storage.writeEntries(mixedPages, 0, mixedPt);
            storage.writeIndexEntries(mixedPages, 0, mixedIdx);
            auto chunk = std::make_shared<model::KvPageSources::Chunk>();
            chunk->pages[0] = {.block = 300 + committed, .copy = tier.copy(diskSlots[0])};
            chunk->pages[1] = {.block = 400 + committed, .copy = tier.copy(diskSlots[1])};
            chunk->indexPages = 2;
            sources = std::make_shared<model::KvPageSources>(
                std::vector<std::shared_ptr<const model::KvPageSources::Chunk>>{chunk}, 4);
          }
        };

        auto runLocatedStep = [&](StorageFixture &fix, uint32_t stepPos, uint32_t numRows,
                                  const std::vector<uint16_t> &packedRows, std::span<const SplashTreeRow> stepTree,
                                  uint32_t commitMask) {
          const uint32_t cap = numRows == 1u ? 1u : kLaneCap;
          auto vPacked = backend.allocateBuffer(cap * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                                "t2e-vp");
          std::memset(vPacked.contents(), 0, vPacked.sizeBytes());
          std::memcpy(vPacked.contents(), packedRows.data(), packedRows.size() * sizeof(uint16_t));
          auto vQueries = backend.allocateBuffer(uint64_t{kQHeads} * (cap + 32) * kHeadDim * sizeof(uint16_t),
                                                 metal::BufferStorage::Shared, "t2e-vq");
          auto vLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2e-vlr");
          *static_cast<SplashLaneRows *>(vLr.contents()) = {0, numRows};
          auto treeBuf = backend.allocateBuffer(cap * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "t2e-tr");
          std::memset(treeBuf.contents(), 0, treeBuf.sizeBytes());
          std::memcpy(treeBuf.contents(), stepTree.data(), stepTree.size() * sizeof(SplashTreeRow));

          const uint32_t listStride = ops::DcBoxIndexer::listStrideR0(16, 8);
          const uint32_t maskWords = 16;
          auto ubBuf = backend.allocateBuffer(cap * 16 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-ub");
          auto midBuf = backend.allocateBuffer(cap * 16 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-mid");
          auto maskBuf =
              backend.allocateBuffer(cap * maskWords * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-mask");
          auto rowMasksBuf = backend.allocateBuffer(cap * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-rm");
          auto listsBuf =
              backend.allocateBuffer(8 * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-lists");
          auto countsBuf = backend.allocateBuffer(8 * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-counts");
          auto locsBuf =
              backend.allocateBuffer(8 * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-locs");
          auto ovfBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-ovf");
          auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-fault");
          *static_cast<uint32_t *>(ovfBuf.contents()) = 0;
          *static_cast<uint32_t *>(fault.contents()) = 0;

          const kv::ChunkedPrefillParams decSeq = ops::PagedAttention::chunkParams(stepPos, cap, 4);
          const ops::AttentionWorkspace ws{uint64_t{8} << 20, uint64_t{1} << 20};
          auto partials = backend.allocateBuffer(ws.partialsBytes, metal::BufferStorage::Shared, "t2e-part");
          auto stats = backend.allocateBuffer(ws.statisticsBytes, metal::BufferStorage::Shared, "t2e-stat");
          auto outHidden = backend.allocateBuffer(cap * kQHeads * kHeadDim * sizeof(uint16_t),
                                                  metal::BufferStorage::Shared, "t2e-out");
          const ops::AttentionPlan plan = operators.attention(std::span(&decSeq, 1), kQHeads, layout, ws,
                                                              ops::StepKind::Decode, {.selectedBlocks = 64});
          model::SpilledKvReads spilled(fix.blockCache, {fix.sources}, locsBuf);
          {
            metal::CommandGraph graph;
            ops::PagedAttention::addProjection(graph, vPacked, qNorm, kNorm, {}, {}, vQueries,
                                               fix.storage.layers()[kGlobalLayer],
                                               ops::laneTable({std::span(&fix.mixedPt, 1)}), std::span(&decSeq, 1),
                                               {vLr, cap, treeBuf}, kQHeads, layout, {.rotated = false}, fault);
            const uint32_t posArr[1] = {stepPos}, stageArr[1] = {0}, strideArr[1] = {decSeq.chunk_stride};
            ops::DcBoxIndexer::addScoreTree(graph, vQueries, vLr, ops::laneTable({std::span(&fix.mixedIdx, 1)}), ubBuf,
                                            midBuf, fault,
                                            {.lanes = 1,
                                             .laneCap = cap,
                                             .scoreStride = 16,
                                             .boxTokens = 16,
                                             .indexOffset = fix.storage.indexOffset(0),
                                             .firstPositions = posArr,
                                             .stageRows = stageArr,
                                             .chunkStrides = strideArr});
            ops::DcBoxIndexer::addSelectTree(graph, ubBuf, midBuf, treeBuf, vLr, maskBuf, rowMasksBuf, ovfBuf,
                                             {.lanes = 1,
                                              .laneCap = cap,
                                              .scoreStride = 16,
                                              .boxTokens = 16,
                                              .sinkBoxes = 1,
                                              .hotBoxes = 2,
                                              .kFar = 8,
                                              .maskWords = maskWords,
                                              .firstPositions = posArr});
            const ops::AttentionBlocks blks{listsBuf, countsBuf, listStride, 0, {}, {}, rowMasksBuf};
            const ops::BlockListRows blr{0, cap, stepPos, 0};
            ops::PagedAttention::addBlockLists(graph, maskBuf, maskWords, std::span(&blr, 1), {vLr, cap}, blks);
            const ops::AttentionBlocks located =
                spilled.verify(graph, 0, blks, plan.sequences().front().lists());
            const ops::AttentionHistory hist{fix.storage.layers()[kGlobalLayer], located};
            static_cast<void>(ops::PagedAttention::addAttention(
                graph, plan, vQueries, partials, stats, std::span(&decSeq, 1),
                ops::laneTable({std::span(&fix.mixedPt, 1)}), std::span(&hist, 1), {vLr, cap, treeBuf},
                {vPacked, outHidden, ops::AttentionOutput::Every}));
            runCommand(backend, graph);
          }
          spilled.end();
          require(spilled.failures().empty() && *static_cast<const uint32_t *>(fault.contents()) == 0,
                  "t2e located step failed or faulted");

          if (commitMask != 0u) {
            const uint64_t diskBefore = fix.budget->usedBytes();
            auto retBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2e-ret");
            *static_cast<uint32_t *>(retBuf.contents()) = commitMask;
            const uint32_t commArr[1] = {stepPos};
            metal::CommandGraph graph;
            ops::PagedAttention::addPathCommit(graph, layout.forPage(0), layout.usedSlots(0),
                                               fix.storage.layerExtentPages(),
                                               ops::laneTable({std::span(&fix.mixedPt, 1)}), commArr, cap, retBuf);
            ops::DcBoxIndexer::addBuildCommit(
                graph, retBuf, ops::laneTable({std::span(&fix.mixedPt, 1), std::span(&fix.mixedIdx, 1)}), fault,
                {.lanes = 1,
                 .globalLayers = 1,
                 .boxTokens = 16,
                 .int8Keys = fmt == kv::Format::Int8,
                 .valuesTokenMajor = true,
                 .kvExtentPages = fix.storage.layers()[kGlobalLayer].extent_pages,
                 .kvLayerOffset0 = fix.storage.layers()[kGlobalLayer].offset,
                 .kvLayerStride = 0,
                 .indexLayerBytes = fix.storage.indexLayerBytes(),
                 .committed = commArr});
            runCommand(backend, graph);
            require(*static_cast<const uint32_t *>(fault.contents()) == 0 && fix.budget->usedBytes() == diskBefore,
                    "t2e commit faulted or wrote rejected rows to disk");
          }

          std::vector<uint16_t> out(numRows * kQHeads * kHeadDim);
          std::memcpy(out.data(), outHidden.contents(), out.size() * sizeof(uint16_t));
          return out;
        };

        // 1. Clean S=16 tree vs hostile (+-1e3 in all 16-a rejected slots) S=16 tree + commit.
        std::vector<uint16_t> cleanPacked(kRows * kPackedStride), hostilePacked(kRows * kPackedStride);
        for (uint32_t s = 0; s < kRows; ++s) {
          fillAsymmetricPackedRow(cleanPacked.data() + s * kPackedStride, slotTokenIndex[s]);
          if ((retainedMask >> s) & 1u) {
            fillAsymmetricPackedRow(hostilePacked.data() + s * kPackedStride, slotTokenIndex[s]);
          } else {
            fillHostilePackedRow(hostilePacked.data() + s * kPackedStride, (s & 1u) ? 1000.0f : -1000.0f);
          }
        }
        StorageFixture cleanFix(backend, governor, layout, slotFormat, extentPages, committed, qNorm, kNorm, fmt);
        const auto cleanOut = runLocatedStep(cleanFix, committed, kRows, cleanPacked, tree, 0u);

        StorageFixture hostileFix(backend, governor, layout, slotFormat, extentPages, committed, qNorm, kNorm, fmt);
        const auto hostileOut = runLocatedStep(hostileFix, committed, kRows, hostilePacked, tree, retainedMask);

        for (const uint32_t slot : acceptedSlots) {
          const size_t base = size_t(slot) * kQHeads * kHeadDim;
          for (size_t i = 0; i < kQHeads * kHeadDim; ++i)
            require(hostileOut[base + i] == cleanOut[base + i],
                    "hostile +-1e3 sibling altered accepted S=16 tree row");
        }

        // 2. Compare against `a` sequential S=1 steps (same accepted tokens, one by one + commit each step!).
        StorageFixture seqFix(backend, governor, layout, slotFormat, extentPages, committed, qNorm, kNorm, fmt);
        uint32_t maxUlp = 0u;
        for (uint32_t k = 0; k < a; ++k) {
          std::vector<uint16_t> onePacked(kPackedStride);
          fillAsymmetricPackedRow(onePacked.data(), committed + k);
          const std::array<SplashTreeRow, 1> oneTree{{{.ancestors = 1u, .depth = 0}}};
          const auto seqOut = runLocatedStep(seqFix, committed + k, 1u, onePacked, oneTree, 1u);
          const size_t base = size_t(acceptedSlots[k]) * kQHeads * kHeadDim;
          for (size_t i = 0; i < kQHeads * kHeadDim; ++i) {
            const uint16_t hBits = hostileOut[base + i], sBits = seqOut[i];
            const float diff = std::abs(bfloat16ToFloat(hBits) - bfloat16ToFloat(sBits));
            const uint32_t ulp = (hBits ^ sBits) & 0x8000u
                                     ? uint32_t(hBits & 0x7FFFu) + uint32_t(sBits & 0x7FFFu)
                                     : static_cast<uint32_t>(std::abs(int32_t(hBits) - int32_t(sBits)));
            maxUlp = std::max(maxUlp, ulp);
            worstVsSequential = std::max(worstVsSequential, diff);
            // Attention output is stored as BF16 (1 ULP at 1.0 = 2^-7 = 0.0078125).
            // Contiguous a=16 (or a=1) has matched reduction order -> 0.0 bit-identical (0 ULP);
            // non-contiguous ragged slots shift tile boundaries -> <= 2 BF16 ULP.
            const uint32_t ulpTol = (a == 1u || a == 16u) ? 0u : 2u;
            require(ulp <= ulpTol,
                    "S=16 tree accepted row diverged from sequential S=1 step (" +
                        std::string(kv::formatName(fmt)) + " committed=" + std::to_string(committed) +
                        " a=" + std::to_string(a) + " k=" + std::to_string(k) +
                        "): diff=" + std::to_string(diff) + " ulp=" + std::to_string(ulp));
          }
        }
        if (committed == 95u)
          std::cout << "    [S=16 vs seq S=1] " << kv::formatName(fmt) << " committed=95 a=" << a
                    << " maxUlp=" << maxUlp << '\n';

        // 3. Committed DcBoxLayerPair for every completed box [0 .. (committed + a) / 16) MUST be bit-identical
        //    between the S=16 hostile-sibling rollback commit and `a` sequential S=1 commits!
        const uint32_t completedBoxes = (committed + a) / 16u;
        for (uint32_t box = 4u; box < completedBoxes; ++box) {
          const uint32_t page = box / 2u;
          const uint32_t slotInPage = box % 2u;
          const auto hSpans = hostileFix.storage.indexSpans(page);
          const auto sSpans = seqFix.storage.indexSpans(page);
          const auto *hBox = reinterpret_cast<const DcBoxLayerPair *>(hSpans[0].data()) + slotInPage;
          const auto *sBox = reinterpret_cast<const DcBoxLayerPair *>(sSpans[0].data()) + slotInPage;
          require(std::memcmp(hBox, sBox, sizeof(DcBoxLayerPair)) == 0,
                  "S=16 hostile rollback committed DcBoxLayerPair differed from sequential S=1 commits (box=" +
                      std::to_string(box) + " committed=" + std::to_string(committed) + " a=" + std::to_string(a) +
                      ")");
        }
      }
    }
    std::cout << "  expanded S=16 rollback vs sequential S=1 (" << kv::formatName(fmt)
              << ", a in {1,3,7,11,16}, pos%32 in {29,30,31}, pos%4==3): worstDiff=" << worstVsSequential << '\n';
  }
  std::cout << "muse_dcbox_spill_test: expanded S=1..16 rollback vs a sequential S=1 steps PASS\n";
}

// Test 2c: Multi-lane competitive tree CPU-oracle test for dcbox_score_gqa_tree + dcbox_select_tree_radix (M > K_far,
// exact score ties with (key DESC, box_id DESC), 0.5 UB U 0.5 Mid dedup refill, mandatoryCount > K_far recency
// overflow, ragged trees, and open-box sub-blocks across B=16 & B=32).
void testMultiLaneCompetitiveTreeOracle(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);

  constexpr uint32_t kLanes = 3;
  constexpr uint32_t kLaneCap = 16;
  constexpr std::array<uint32_t, kLanes> kRows{5u, 11u, 16u};
  constexpr uint32_t kSinkBoxes = 2u;
  constexpr uint32_t kHotBoxes = 4u;
  constexpr uint32_t kKFar = 10u;

  auto floatToHalf = [](float v) {
    const __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
  };
  auto halfToFloat = [](uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return float(h);
  };

  for (const uint32_t boxTokens : {16u, 32u}) {
    const kv::Layout layout = museGlobalLayout(kv::Format::BFloat16, boxTokens, 4);
    const uint32_t extentPages = std::max<uint32_t>(32u, layout.extentAlignmentPages());
    // 3 lanes × 64 pages = 192 pages -> allocate enough Index extents.
    const uint32_t lanePages = 64u;
    const uint32_t neededExtents = (kLanes * lanePages + extentPages - 1u) / extentPages;
    kv::PageStorage storage(backend, governor.allocationAdmission(), layout, neededExtents * extentPages, extentPages);
    for (uint32_t e = 0; e < neededExtents; ++e)
      require(static_cast<bool>(storage.allocateExtent(e, kv::PageForm::Index)), "t2c index extent failed");

    const std::array<uint32_t, kLanes> bComp{48u, 56u, 44u};
    const std::array<uint32_t, kLanes> anchors{bComp[0] * boxTokens + 7u, bComp[1] * boxTokens + 11u,
                                               bComp[2] * boxTokens + 3u};
    const uint32_t scoreStride = 64u;
    const uint32_t maskWords = ((anchors[1] + kLaneCap) / 4u + 64u) / 32u;
    const uint32_t boxesPerPage = kPageTokens / boxTokens;

    std::array<metal::MetalBuffer, kLanes> idxTables;
    std::array<std::vector<DcBoxLayerPair>, kLanes> cpuBoxes;
    for (uint32_t l = 0; l < kLanes; ++l) {
      std::vector<uint32_t> pages(lanePages);
      std::iota(pages.begin(), pages.end(), l * lanePages);
      idxTables[l] = backend.allocateBuffer(lanePages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2c-idx");
      storage.writeIndexEntries(pages, 0, idxTables[l]);
      cpuBoxes[l].resize(bComp[l]);
      for (uint32_t b = 0; b < bComp[l]; ++b) {
        DcBoxLayerPair pair{};
        const uint32_t farBegin = kSinkBoxes;
        const uint32_t farEnd = bComp[l] - kHotBoxes;
        float sc0 = 0.02f, sc1 = 0.02f;
        int8_t lo = -10, hi = 10;
        if (l == 0 && b >= farBegin && b < farEnd) {
          // Lane 0: exact score ties in groups of 4 boxes across both UB and Mid thresholds -> tests (key DESC, box_id DESC)!
          const uint32_t tier = (b - farBegin) / 4u;
          lo = static_cast<int8_t>(-20 + int32_t((tier * 7u) % 35u));
          hi = static_cast<int8_t>(lo + 20 + int32_t((tier * 5u) % 40u));
          sc0 = 0.01f * float(1u + (tier % 7u));
          sc1 = sc0;
        } else if (l == 1 && b >= farBegin && b < farEnd) {
          // Lane 1: top-12 boxes have strong overlapping UB & Mid, plus distinct high-Mid narrow boxes vs wide-UB
          // boxes -> exercises 0.5 UB U 0.5 Mid duplicate-skipping refill!
          const uint32_t idx = b - farBegin;
          if (idx < 8u) {
            // Huge UB AND huge Mid -> top-k1 UB wins 5 of these, leaving 3 for Mid refill + more!
            lo = 60;
            hi = 100;
            sc0 = 0.05f + 0.005f * float(idx);
            sc1 = sc0;
          } else if (idx < 16u) {
            // Wide box (high UB, low Mid around 0)
            lo = -90;
            hi = 90;
            sc0 = 0.04f + 0.002f * float(idx - 8u);
            sc1 = sc0;
          } else {
            // Narrow positive box (moderate UB, high Mid)
            lo = 40;
            hi = 45;
            sc0 = 0.02f + 0.001f * float(idx - 16u);
            sc1 = sc0;
          }
        } else if (l == 2 && b >= farBegin && b < farEnd) {
          // Lane 2: 15 > kKFar=10 mandatory far boxes -> exercises mandatoryCount > K_far recency overflow (box_id DESC)!
          const uint32_t idx = b - farBegin;
          if (idx % 2u == 0u && idx < 30u) pair.flags = DCBOX_FLAG_MANDATORY_H0;
          lo = -15;
          hi = 25;
          sc0 = 0.03f;
          sc1 = 0.03f;
        }
        pair.scale[0] = floatToHalf(sc0);
        pair.scale[1] = floatToHalf(sc1);
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          pair.b_min[0][d] = lo;
          pair.b_max[0][d] = hi;
          pair.b_min[1][d] = static_cast<int8_t>(std::max<int32_t>(-127, lo - 2));
          pair.b_max[1][d] = static_cast<int8_t>(std::min<int32_t>(127, hi + 2));
        }
        cpuBoxes[l][b] = pair;
        const uint32_t page = l * lanePages + b / boxesPerPage;
        const uint32_t slotInPage = b % boxesPerPage;
        const auto spans = storage.indexSpans(page);
        std::memcpy(spans[0].data() + slotInPage * sizeof(DcBoxLayerPair), &pair, sizeof(DcBoxLayerPair));
      }
    }

    // Build deterministic per-lane queries, laneRows, and ragged trees.
    const uint32_t totalRows = kRows[0] + kRows[1] + kRows[2];
    const uint32_t chunkStride = totalRows + 16u;
    auto qBuf = backend.allocateBuffer(uint64_t{kKvHeads} * chunkStride * kGqaGroup * kHeadDim * sizeof(uint16_t),
                                       metal::BufferStorage::Shared, "t2c-q");
    std::memset(qBuf.contents(), 0, qBuf.sizeBytes());
    auto *qPtr = static_cast<uint16_t *>(qBuf.contents());
    auto lrBuf = backend.allocateBuffer(kLanes * sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2c-lr");
    auto *lr = static_cast<SplashLaneRows *>(lrBuf.contents());
    auto treeBuf = backend.allocateBuffer(totalRows * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "t2c-tr");
    auto *tree = static_cast<SplashTreeRow *>(treeBuf.contents());
    std::array<uint32_t, kLanes> stageRows{}, chunkStrides{};
    uint32_t rowCursor = 0u;
    for (uint32_t l = 0; l < kLanes; ++l) {
      lr[l] = {rowCursor, kRows[l]};
      stageRows[l] = rowCursor;
      chunkStrides[l] = chunkStride;
      for (uint32_t r = 0; r < kRows[l]; ++r) {
        const uint32_t row = rowCursor + r;
        // Ragged tree masks: every row includes bit 0 and itself, plus alternating ancestors.
        uint32_t anc = 1u | (1u << r);
        if (r >= 2u) anc |= 1u << (r - 2u);
        tree[row] = {.ancestors = anc, .depth = static_cast<uint16_t>(r)};
        for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
          for (uint32_t g = 0; g < kGqaGroup; ++g) {
            const uint64_t base =
                (uint64_t(row + kh * chunkStride) * kGqaGroup + g) * kHeadDim;
            for (uint32_t d = 0; d < kHeadDim; ++d) {
              const float v = 0.05f * std::sin(float((row + 1u) * 13u + kh * 7u + g * 5u + d * 3u)) +
                              (l == 1 ? 0.08f : 0.03f);
              qPtr[base + d] = floatToBfloat16(v);
            }
          }
        }
      }
      rowCursor += kRows[l];
    }

    auto ubBuf = backend.allocateBuffer(uint64_t{totalRows} * scoreStride * sizeof(uint32_t),
                                        metal::BufferStorage::Shared, "t2c-ub");
    auto midBuf = backend.allocateBuffer(uint64_t{totalRows} * scoreStride * sizeof(uint32_t),
                                         metal::BufferStorage::Shared, "t2c-mid");
    auto maskBuf = backend.allocateBuffer(uint64_t{totalRows} * maskWords * sizeof(uint32_t),
                                          metal::BufferStorage::Shared, "t2c-mask");
    std::memset(maskBuf.contents(), 0, maskBuf.sizeBytes());
    auto rowMasksBuf = backend.allocateBuffer(totalRows * sizeof(uint32_t), metal::BufferStorage::Shared, "t2c-rm");
    auto ovfBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2c-ovf");
    auto fault = backend.allocateBuffer(kLanes * sizeof(uint32_t), metal::BufferStorage::Shared, "t2c-fault");
    *static_cast<uint32_t *>(ovfBuf.contents()) = 0;
    std::memset(fault.contents(), 0, fault.sizeBytes());

    {
      metal::CommandGraph graph;
      ops::DcBoxIndexer::addScoreTree(graph, qBuf, lrBuf, ops::laneTable({std::span(idxTables)}), ubBuf, midBuf, fault,
                                      {.lanes = kLanes,
                                       .laneCap = kLaneCap,
                                       .scoreStride = scoreStride,
                                       .boxTokens = boxTokens,
                                       .indexOffset = storage.indexOffset(0),
                                       .firstPositions = anchors,
                                       .stageRows = stageRows,
                                       .chunkStrides = chunkStrides});
      ops::DcBoxIndexer::addSelectTree(graph, ubBuf, midBuf, treeBuf, lrBuf, maskBuf, rowMasksBuf, ovfBuf,
                                       {.lanes = kLanes,
                                        .laneCap = kLaneCap,
                                        .scoreStride = scoreStride,
                                        .boxTokens = boxTokens,
                                        .sinkBoxes = kSinkBoxes,
                                        .hotBoxes = kHotBoxes,
                                        .kFar = kKFar,
                                        .maskWords = maskWords,
                                        .firstPositions = anchors});
      runCommand(backend, graph);
    }

    const auto *faultWords = static_cast<const uint32_t *>(fault.contents());
    for (uint32_t l = 0; l < kLanes; ++l) require(faultWords[l] == 0u, "t2c score faulted");
    const uint32_t gotOverflows = *static_cast<const uint32_t *>(ovfBuf.contents());
    require(gotOverflows == kRows[2],
            "t2c mandatory overflow count mismatch: got=" + std::to_string(gotOverflows) +
                " expected=" + std::to_string(kRows[2]));

    // Independent CPU oracle matching dcbox_select_tree_radix exactly on the GPU-scored (ub, mid) keys AND verifying
    // GPU-scored (ub, mid) keys against CPU FP32 scoring!
    const auto *gotUb = static_cast<const uint32_t *>(ubBuf.contents());
    const auto *gotMid = static_cast<const uint32_t *>(midBuf.contents());
    const auto *gotMask = static_cast<const uint32_t *>(maskBuf.contents());
    const auto *gotRowMasks = static_cast<const uint32_t *>(rowMasksBuf.contents());
    const uint32_t subPerBox = boxTokens / 4u;
    constexpr float kGamma2Dp4 = 2.0f * (128.0f + 4.0f) * 5.960464477539063e-8f;

    for (uint32_t l = 0; l < kLanes; ++l) {
      const uint32_t anchor = anchors[l];
      const uint32_t bc = bComp[l];
      const uint32_t farBegin = std::min(kSinkBoxes, bc);
      const uint32_t farEnd = bc > kHotBoxes ? std::max(farBegin, bc - kHotBoxes) : farBegin;
      for (uint32_t r = 0; r < kRows[l]; ++r) {
        const uint32_t row = lr[l].first + r;
        require(gotRowMasks[row] == tree[row].ancestors, "t2c row_masks mismatch");

        // Verify CPU-scored keys match GPU-scored keys tightly (and exact mandatory flags!).
        for (uint32_t b = 0; b < bc; ++b) {
          const DcBoxLayerPair &bp = cpuBoxes[l][b];
          uint32_t cpuBestUb = 0u, cpuBestMid = 0u;
          for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
            const bool mand = (bp.flags & (kh == 0u ? DCBOX_FLAG_MANDATORY_H0 : DCBOX_FLAG_MANDATORY_H1)) != 0u;
            const float hs = halfToFloat(bp.scale[kh]);
            for (uint32_t g = 0; g < kGqaGroup; ++g) {
              const uint64_t base = (uint64_t(row + kh * chunkStride) * kGqaGroup + g) * kHeadDim;
              float ub = 0.0f, mid = 0.0f, absQ = 0.0f;
              for (uint32_t d = 0; d < kHeadDim; ++d) {
                const float q = bfloat16ToFloat(qPtr[base + d]);
                absQ += std::abs(q);
                const float fmin = float(bp.b_min[kh][d]);
                const float fmax = float(bp.b_max[kh][d]);
                ub += std::max(q, 0.0f) * fmax + std::min(q, 0.0f) * fmin;
                mid += q * (fmin + fmax);
              }
              const uint32_t uk =
                  mand ? DCBOX_MANDATORY_KEY : ops::DcBoxIndexer::floatToRadixKey(hs * ub + kGamma2Dp4 * hs * 127.0f * absQ);
              const uint32_t mk = mand ? DCBOX_MANDATORY_KEY : ops::DcBoxIndexer::floatToRadixKey(0.5f * hs * mid);
              cpuBestUb = std::max(cpuBestUb, uk);
              cpuBestMid = std::max(cpuBestMid, mk);
            }
          }
          const uint32_t gpuUb = gotUb[uint64_t(row) * scoreStride + b];
          const uint32_t gpuMid = gotMid[uint64_t(row) * scoreStride + b];
          if (cpuBestUb == DCBOX_MANDATORY_KEY) {
            require(gpuUb == DCBOX_MANDATORY_KEY && gpuMid == DCBOX_MANDATORY_KEY, "t2c mandatory key mismatch");
          } else {
            const float ubDiff = std::abs(ops::DcBoxIndexer::radixKeyToFloat(gpuUb) -
                                          ops::DcBoxIndexer::radixKeyToFloat(cpuBestUb));
            const float midDiff = std::abs(ops::DcBoxIndexer::radixKeyToFloat(gpuMid) -
                                           ops::DcBoxIndexer::radixKeyToFloat(cpuBestMid));
            require(ubDiff <= 1e-4f && midDiff <= 1e-4f, "t2c score key mismatch vs CPU oracle");
          }
        }

        // Exact CPU selection oracle on the row's (ub, mid) keys:
        std::vector<bool> farSel(bc, false);
        const auto isMand = [&](uint32_t b) {
          return gotUb[uint64_t(row) * scoreStride + b] == DCBOX_MANDATORY_KEY ||
                 gotMid[uint64_t(row) * scoreStride + b] == DCBOX_MANDATORY_KEY;
        };
        std::vector<uint32_t> mandBoxes, nonMandBoxes;
        for (uint32_t b = farBegin; b < farEnd; ++b) {
          if (isMand(b)) mandBoxes.push_back(b);
          else nonMandBoxes.push_back(b);
        }
        if (mandBoxes.size() > kKFar) {
          // Mode 2: k_far most recent mandatory boxes (box_id DESC).
          std::sort(mandBoxes.begin(), mandBoxes.end(), std::greater<uint32_t>{});
          for (uint32_t i = 0; i < kKFar; ++i) farSel[mandBoxes[i]] = true;
        } else {
          for (const uint32_t b : mandBoxes) farSel[b] = true;
          const uint32_t rem = kKFar - static_cast<uint32_t>(mandBoxes.size());
          const uint32_t k1 = (rem + 1u) / 2u;
          const uint32_t k2 = rem - k1;
          auto byUb = nonMandBoxes;
          std::sort(byUb.begin(), byUb.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ka = gotUb[uint64_t(row) * scoreStride + a];
            const uint32_t kb = gotUb[uint64_t(row) * scoreStride + b];
            return ka != kb ? ka > kb : a > b;
          });
          for (uint32_t i = 0; i < std::min<uint32_t>(k1, static_cast<uint32_t>(byUb.size())); ++i)
            farSel[byUb[i]] = true;
          std::vector<uint32_t> midPool;
          for (const uint32_t b : nonMandBoxes)
            if (!farSel[b]) midPool.push_back(b);
          std::sort(midPool.begin(), midPool.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ka = gotMid[uint64_t(row) * scoreStride + a];
            const uint32_t kb = gotMid[uint64_t(row) * scoreStride + b];
            return ka != kb ? ka > kb : a > b;
          });
          for (uint32_t i = 0; i < std::min<uint32_t>(k2, static_cast<uint32_t>(midPool.size())); ++i)
            farSel[midPool[i]] = true;
        }

        // Verify exact count of selected far boxes == kKFar!
        uint32_t selCount = 0u;
        for (uint32_t b = farBegin; b < farEnd; ++b) selCount += farSel[b] ? 1u : 0u;
        require(selCount == kKFar, "CPU oracle far count != kKFar");

        const uint32_t openSbBegin = bc * subPerBox;
        const uint32_t anchorSb = anchor / 4u;
        const uint32_t histWords = std::min(maskWords, ((anchor + kLaneCap) / 4u + 32u) / 32u);
        for (uint32_t w = 0; w < histWords; ++w) {
          uint32_t expectedWord = 0u;
          for (uint32_t bit = 0; bit < 32u; ++bit) {
            const uint32_t sb = w * 32u + bit;
            const uint32_t b = sb / subPerBox;
            const uint32_t sbLo = sb * 4u, sbHi = sbLo + 4u;
            bool ancSb = false;
            if (sbHi > anchor) {
              const uint32_t lo = sbLo > anchor ? (sbLo - anchor) : 0u;
              const uint32_t hi = std::min(32u, sbHi - anchor);
              if (lo < hi) {
                const uint32_t hiMask = hi == 32u ? 0xFFFFFFFFu : ((1u << hi) - 1u);
                const uint32_t loMask = (1u << lo) - 1u;
                ancSb = (tree[row].ancestors & (hiMask & ~loMask)) != 0u;
              }
            }
            const bool boxAtt = b < bc && (b < farBegin || b >= farEnd || farSel[b]);
            if (boxAtt || (sb >= openSbBegin && sb < anchorSb) || ancSb) expectedWord |= 1u << bit;
          }
          const uint32_t gotWord = gotMask[uint64_t(row) * maskWords + w];
          require(gotWord == expectedWord,
                  "t2c out_mask mismatch (B=" + std::to_string(boxTokens) + " lane=" + std::to_string(l) +
                      " row=" + std::to_string(r) + " word=" + std::to_string(w) + ")");
        }
      }
    }
  }
  std::cout << "muse_dcbox_spill_test: multi-lane competitive tree CPU oracle (M>K_far, ties, refill, overflow) PASS\n";
}

// Test 2b: Forced staged-prefill direct writer (splits == 1) and multi-split reducer (splits > 1) with
// GatesAfterQueries = true and distinguishable per-head sigmoid gates, vs scalar CPU oracle (no tree, no locations).
void testStagedPrefillSingleAndMultiSplitGates(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);
  ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout = museGlobalLayout(fmt, 16, 4);
    const uint32_t globalLayer = 3;
    const uint32_t extentPages = std::max<uint32_t>(64u, layout.extentAlignmentPages());
    const uint32_t totalStoragePages = 2 * extentPages;
    kv::PageStorage storage(backend, governor.allocationAdmission(), layout, totalStoragePages, extentPages);
    require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "t2b extent 0 failed");
    require(static_cast<bool>(storage.allocateExtent(1, kv::PageForm::Full)), "t2b extent 1 failed");

    auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2b-qnorm");
    auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t2b-knorm");
    std::vector<float> qNormVec(kHeadDim, model::MuseGlimmerLayout::queryScale);
    std::copy(qNormVec.begin(), qNormVec.end(), static_cast<float *>(qNormBuf.contents()));
    std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
    ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
    ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

    // Case 1 (splits == 1): 64 history + 16 query rows; Case 2 (splits > 1): 2048 history + 16 query rows.
    for (const bool multiSplit : {false, true}) {
      const uint32_t history = multiSplit ? 2048u : 64u;
      const uint32_t rows = 16u;
      const uint32_t totalTokens = history + rows;
      const uint32_t totalPages = kv::pagesOf(totalTokens);
      std::vector<uint32_t> physPages(totalPages);
      std::iota(physPages.begin(), physPages.end(), 0u);
      auto ptBuf = backend.allocateBuffer(totalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t2b-pt");
      storage.writeEntries(physPages, 0, ptBuf);

      // Populate history in chunks of <= 1024 tokens.
      auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t2b-fault");
      *static_cast<uint32_t *>(fault.contents()) = 0;
      for (uint32_t pos = 0; pos < history; pos += 512) {
        const uint32_t chunk = std::min(512u, history - pos);
        auto hp = backend.allocateBuffer(chunk * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                         "t2b-hp");
        for (uint32_t r = 0; r < chunk; ++r)
          fillAsymmetricPackedRow(static_cast<uint16_t *>(hp.contents()) + r * kPackedStride, pos + r);
        auto hq = backend.allocateBuffer(uint64_t{kQHeads} * (chunk + 32) * kHeadDim * sizeof(uint16_t),
                                         metal::BufferStorage::Shared, "t2b-hq");
        auto hlr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2b-hlr");
        *static_cast<SplashLaneRows *>(hlr.contents()) = {0, chunk};
        const kv::ChunkedPrefillParams hseq = ops::PagedAttention::chunkParams(pos, chunk, totalPages);
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, hp, qNorm, kNorm, {}, {}, hq, storage.layers()[globalLayer],
                                           ops::laneTable({std::span(&ptBuf, 1)}), std::span(&hseq, 1), {hlr, chunk},
                                           kQHeads, layout, {.rotated = false}, fault);
        runCommand(backend, g);
      }

      // Now run staged Prefill on `rows` rows with dense/all-block list over [0..totalTokens).
      auto packed = backend.allocateBuffer(rows * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                           "t2b-packed");
      for (uint32_t r = 0; r < rows; ++r)
        fillAsymmetricPackedRow(static_cast<uint16_t *>(packed.contents()) + r * kPackedStride, history + r);
      auto queries = backend.allocateBuffer(uint64_t{kQHeads} * (rows + 32) * kHeadDim * sizeof(uint16_t),
                                            metal::BufferStorage::Shared, "t2b-q");
      auto lr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t2b-lr");
      *static_cast<SplashLaneRows *>(lr.contents()) = {0, rows};

      const kv::ChunkedPrefillParams seq = ops::PagedAttention::chunkParams(history, rows, totalPages);
      const ops::AttentionWorkspace ws{uint64_t{32} << 20, uint64_t{4} << 20};
      auto partials = backend.allocateBuffer(ws.partialsBytes, metal::BufferStorage::Shared, "t2b-part");
      auto stats = backend.allocateBuffer(ws.statisticsBytes, metal::BufferStorage::Shared, "t2b-stat");
      auto outHidden = backend.allocateBuffer(rows * kQHeads * kHeadDim * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "t2b-out");
      const ops::AttentionPlan plan = operators.attention(std::span(&seq, 1), kQHeads, layout, ws,
                                                          ops::StepKind::Prefill, {.selectedBlocks = 516});
      require(plan.chunk, "t2b did not select staged chunk prefill kernel");
      if (multiSplit)
        require(plan.sequences().front().splits > 1, "t2b multi-split prefill case had splits == 1");
      else
        require(plan.sequences().front().splits == 1, "t2b single-split prefill case had splits > 1");

      // Build explicit causal all-block masks covering [0..history+r] for each row r, then addBlockLists.
      const uint32_t totalBlocks = (totalTokens + 3) / 4;
      const uint32_t maskWords = (totalBlocks + 31) / 32;
      const uint32_t listStride = totalBlocks + 16;
      const uint32_t numLists = plan.sequences().front().lists();
      auto maskBuf =
          backend.allocateBuffer(rows * maskWords * sizeof(uint32_t), metal::BufferStorage::Shared, "t2b-mask");
      auto *mPtr = static_cast<uint32_t *>(maskBuf.contents());
      std::memset(mPtr, 0, maskBuf.sizeBytes());
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t rowBlocks = (history + r) / 4 + 1;
        for (uint32_t b = 0; b < rowBlocks; ++b) mPtr[r * maskWords + b / 32] |= 1u << (b % 32);
      }
      auto listsBuf = backend.allocateBuffer(numLists * listStride * sizeof(uint32_t), metal::BufferStorage::Shared,
                                             "t2b-lists");
      auto countsBuf = backend.allocateBuffer(numLists * sizeof(uint32_t), metal::BufferStorage::Shared, "t2b-counts");
      {
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, packed, qNorm, kNorm, {}, {}, queries, storage.layers()[globalLayer],
                                           ops::laneTable({std::span(&ptBuf, 1)}), std::span(&seq, 1), {lr, rows},
                                           kQHeads, layout, {.rotated = false}, fault);
        const ops::AttentionBlocks blks{listsBuf, countsBuf, listStride, 0, {}, {}, {},
                                        plan.sequences().front().listRows};
        const ops::BlockListRows blr{0, rows, history, 0};
        ops::PagedAttention::addBlockLists(g, maskBuf, maskWords, std::span(&blr, 1), {lr, rows}, blks);
        const ops::AttentionHistory hist{storage.layers()[globalLayer], blks};
        static_cast<void>(ops::PagedAttention::addAttention(
            g, plan, queries, partials, stats, std::span(&seq, 1), ops::laneTable({std::span(&ptBuf, 1)}),
            std::span(&hist, 1), {lr, rows}, {packed, outHidden, ops::AttentionOutput::Every}));
        runCommand(backend, g);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0, "t2b prefill projection faulted");

      const auto oracle = cpuAttentionOracle(
          static_cast<const uint16_t *>(packed.contents()), qNormVec.data(), storage, globalLayer, physPages, rows,
          [&](uint32_t r, uint32_t k) { return k <= history + r; }, totalTokens);
      const auto *got = static_cast<const uint16_t *>(outHidden.contents());
      float maxDiff = 0.0f;
      for (size_t i = 0; i < oracle.size(); ++i)
        maxDiff = std::max(maxDiff, std::abs(bfloat16ToFloat(got[i]) - oracle[i]));
      const float tol = fmt == kv::Format::BFloat16 ? 2.5e-2f : 5.0e-2f;
      require(maxDiff <= tol, std::string("t2b staged prefill ") + (multiSplit ? "multi-split" : "single-split") +
                                  " mismatch vs CPU oracle: maxDiff=" + std::to_string(maxDiff));
    }
  }
  std::cout << "muse_dcbox_spill_test: staged prefill single-split & multi-split GatesAfterQueries PASS\n";
}

// Builds a synthetic MuseGlimmer GGUF + draft on disk.
struct SyntheticMuseOptions final {
  uint32_t layers = 4;
  uint32_t hiddenSize = 512;
  uint32_t vocabularySize = 256;
  uint32_t intermediateSize = 1024;
  bool normalizedQ4K = false;
  bool mandatoryOverflow = false;
  bool alignedGlobalQk = false;
  bool singleRetrievalHeadPerKvGroup = false;
  std::optional<uint32_t> nanTokenId = std::nullopt;
  std::optional<uint32_t> hostileTokenId = std::nullopt;
  float outputNormScale = 1.5F;
};

// Realistic 1/sqrt(fan_in) Q4_K weights with reference Q/K=1/128 scale (muse_glimmer_target_test.mm) and configurable
// output_norm scale so strict All-Selected thresholds (1e-3 / 1e-6) are tested alongside logit range & sensitivity.
std::vector<gguf_fixtures::Tensor> normalizedMuseTensors(const model::MuseGlimmerLayout &layout, uint32_t seed,
                                                         float outputNormScale) {
  constexpr float kQ4KMin = 7.5F, kQ4KSize = 258.0F;
  gguf_fixtures::TensorTypes types;
  for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight",
                           "token_embd.weight"})
    types[name] = gguf_fixtures::kQ4_K;
  std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::museGlimmerTable(layout, types);
  const auto sizeOf = [&](std::string_view name) {
    for (const auto &[tensor, size] :
         {std::pair{"token_embd.weight", 0.25F}, std::pair{"attn_q.weight", 1.0F / 128},
          std::pair{"attn_k.weight", 1.0F / 128}, std::pair{"attn_v.weight", 1.0F / 16},
          std::pair{"attn_output.weight", 1.0F / 16}, std::pair{"ffn_up.weight", 1.0F / 16},
          std::pair{"ffn_down.weight", 1.0F / 16}, std::pair{"post_attention_norm.weight", 0.25F},
          std::pair{"post_ffw_norm.weight", 0.25F}, std::pair{"output_norm.weight", outputNormScale}})
      if (name.ends_with(tensor)) return size;
    return 1.0F;
  };
  for (gguf_fixtures::Tensor &tensor : tensors) {
    const uint64_t inputs = tensor.dims[0], rows = tensor.dims.size() > 1 ? tensor.dims[1] : 1;
    const float size = sizeOf(tensor.name);
    std::mt19937 rng(++seed);
    if (tensor.type == gguf_fixtures::kQ4_K) {
      tensor.data = gguf_fixtures::fixture(gguf_reference::Q4K, uint32_t(rows), uint32_t(inputs), seed);
      const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
      const float targetRms = size / std::sqrt(float(inputs));
      for (uint64_t at = 0; at < tensor.data.size(); at += blockBytes) {
        const float d = (0.75F + 0.5F * float(rng() >> 8) * 0x1p-24F) * targetRms / kQ4KSize;
        const std::array<uint16_t, 2> scales{gguf_reference::f2h(d), gguf_reference::f2h(kQ4KMin * d)};
        std::memcpy(tensor.data.data() + at, scales.data(), sizeof scales);
      }
      continue;
    }
    tensor.data = gguf_fixtures::floatValues(inputs, seed);
    const bool query = tensor.name.ends_with("attn_q_norm.weight"), key = tensor.name.ends_with("attn_k_norm.weight");
    for (uint64_t i = 0; i < inputs; ++i) {
      float value;
      std::memcpy(&value, tensor.data.data() + i * 4, 4);
      value = query ? model::MuseGlimmerLayout::queryScale : key ? 1.0F : value * size;
      std::memcpy(tensor.data.data() + i * 4, &value, 4);
    }
  }
  return tensors;
}

struct SyntheticMuseModel final {
  std::filesystem::path root;
  model::MuseGlimmerLayout baseLayout;
  model::ModelDescriptor baseDescriptor;

  explicit SyntheticMuseModel(std::optional<uint32_t> nanTokenId = std::nullopt)
      : SyntheticMuseModel(SyntheticMuseOptions{.nanTokenId = nanTokenId}) {}

  explicit SyntheticMuseModel(const SyntheticMuseOptions &opts) {
    std::string dirName = (std::filesystem::temp_directory_path() / "splash-muse-dcbox-XXXXXX").string();
    require(::mkdtemp(dirName.data()) != nullptr, "temp dir failed");
    root = dirName;
    baseLayout = gguf_fixtures::museGlimmerLayout(opts.hiddenSize, opts.vocabularySize, opts.intermediateSize);
    baseLayout.layers = opts.layers;
    baseLayout.slidingLayers = 0;
    baseLayout.unrotatedLayers = 0;
    for (uint32_t l = 0; l < opts.layers; ++l) {
      if (l % 4 == 3) baseLayout.unrotatedLayers |= uint64_t{1} << l;
      else baseLayout.slidingLayers |= uint64_t{1} << l;
    }
    std::vector<gguf_fixtures::Tensor> tensors =
        opts.normalizedQ4K
            ? normalizedMuseTensors(baseLayout, 8191, opts.outputNormScale)
            : gguf_fixtures::museGlimmerRandomTensors(baseLayout, gguf_fixtures::museGlimmerTypes(), 8191);
    if (opts.mandatoryOverflow) {
      // Scale global-layer K to ~1e7 (finite in BF16/INT8, overflows FP16 DC-Box scale -> DCBOX_FLAG_MANDATORY)
      // while scaling Q by 1e-7 so Q*K^T stays ~O(1) and completely finite with zero InvalidTensorFault.
      for (auto &t : tensors) {
        const bool isGlobalK = t.name.ends_with(".attn_k_norm.weight") &&
                               t.name.starts_with("blk.") && (std::stoul(t.name.substr(4)) % 4 == 3);
        const bool isGlobalQ = t.name.ends_with(".attn_q_norm.weight") &&
                               t.name.starts_with("blk.") && (std::stoul(t.name.substr(4)) % 4 == 3);
        if (!isGlobalK && !isGlobalQ) continue;
        const float fill = isGlobalK ? 1.0e7F : 1.0e-7F;
        for (size_t at = 0; at < t.data.size(); at += sizeof(float))
          std::memcpy(t.data.data() + at, &fill, sizeof(fill));
      }
    }
    if (opts.alignedGlobalQk || opts.singleRetrievalHeadPerKvGroup) {
      // When alignedGlobalQk is true, align all global layer 3 Q heads with their KV heads.
      // When singleRetrievalHeadPerKvGroup is true (with alignedGlobalQk == false), keep 30 of 32 Q heads (15 of 16
      // per KV group) completely independent random Q4_K weights and align only head 0 per KV group so omitting a
      // single attended far box produces an unmistakable retrieval-peak divergence under genuinely unaligned heads.
      const gguf_fixtures::Tensor *kTensor = nullptr;
      for (const auto &t : tensors)
        if (t.name == "blk.3.attn_k.weight") kTensor = &t;
      if (kTensor) {
        const size_t headBytes = kTensor->data.size() / baseLayout.attentionKvHeads;
        for (auto &t : tensors) {
          if (t.name != "blk.3.attn_q.weight") continue;
          const uint32_t gqa = baseLayout.attentionQueryHeads / baseLayout.attentionKvHeads;
          for (uint32_t h = 0; h < baseLayout.attentionQueryHeads; ++h) {
            if (!opts.alignedGlobalQk && (h % gqa) != 0u) continue;
            const uint32_t kvH = h / gqa;
            std::memcpy(t.data.data() + size_t(h) * headBytes, kTensor->data.data() + size_t(kvH) * headBytes,
                        headBytes);
          }
        }
      }
    }
    if (opts.hostileTokenId) {
      for (auto &t : tensors) {
        if (t.name != "token_embd.weight") continue;
        // Large finite hostile scale (~1e3) on the rejected-sibling token row so any leak corrupts logits visibly.
        const uint16_t fp16Big = gguf_reference::f2h(4.0F);
        if (t.type == gguf_fixtures::kQ4_K) {
          const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
          const uint64_t blocksPerRow = baseLayout.hiddenSize / 256;
          for (uint64_t blk = 0; blk < blocksPerRow; ++blk) {
            const uint64_t off = (uint64_t(*opts.hostileTokenId) * blocksPerRow + blk) * blockBytes;
            const std::array<uint16_t, 2> scales{fp16Big, gguf_reference::f2h(30.0F)};
            std::memcpy(t.data.data() + off, scales.data(), sizeof scales);
          }
        }
      }
    }
    if (opts.nanTokenId) {
      for (auto &t : tensors) {
        if (t.name != "token_embd.weight") continue;
        const uint16_t fp16Nan = 0x7E00u;
        if (t.type == gguf_fixtures::kQ8_0) {
          const uint64_t blocksPerRow = baseLayout.hiddenSize / 32;
          const uint64_t blockOffset = uint64_t(*opts.nanTokenId) * blocksPerRow * 34;
          std::memcpy(t.data.data() + blockOffset, &fp16Nan, sizeof(fp16Nan));
        } else if (t.type == gguf_fixtures::kQ4_K) {
          const uint64_t blockBytes = kQuantFormats[gguf_reference::Q4K].block_bytes;
          const uint64_t blocksPerRow = baseLayout.hiddenSize / 256;
          const uint64_t blockOffset = uint64_t(*opts.nanTokenId) * blocksPerRow * blockBytes;
          std::memcpy(t.data.data() + blockOffset, &fp16Nan, sizeof(fp16Nan));
        }
      }
    }
    std::filesystem::create_directories(root / "target");
    gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "model.gguf", tensors, baseLayout);
    constexpr std::array<uint32_t, 2> draftReads{1, 3};
    const model::DFlashDraftLayout draft = model::draftLayout(
        baseLayout.hiddenSize, baseLayout.vocabularySize, 1, 256, baseLayout.rotaryTheta, draftReads, {},
        baseLayout.rmsEpsilon);
    test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draft));
    baseDescriptor = model::makeModelDescriptor(
        "muse-mini", baseLayout, draft, ops::visionLayout(baseLayout.visionTower, baseLayout.hiddenSize),
        model::TargetSource::Gguf, model::VisionSource::None);
    baseDescriptor.sourceIdentity = "synthetic-muse-dcbox";
    require(baseDescriptor.valid(), "synthetic MuseGlimmer descriptor is invalid");
  }

  ~SyntheticMuseModel() {
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
  }
};

double klDivergence(std::span<const float> pLogits, std::span<const float> qLogits) {
  auto softmax = [](std::span<const float> l) {
    const float m = *std::max_element(l.begin(), l.end());
    std::vector<double> p(l.size());
    double s = 0.0;
    for (size_t i = 0; i < l.size(); ++i) {
      p[i] = std::exp(double(l[i] - m));
      s += p[i];
    }
    for (double &v : p) v /= s;
    return p;
  };
  const auto p = softmax(pLogits), q = softmax(qLogits);
  double kl = 0.0;
  for (size_t i = 0; i < p.size(); ++i)
    if (p[i] > 1e-12) kl += p[i] * std::log(p[i] / std::max(q[i], 1e-30));
  return kl;
}

class MuseDcBoxHarness final : public test::TargetHarness {
public:
  MuseDcBoxHarness(metal::MetalBackend &backend, model::LoadedModel &model, uint32_t lanes, uint32_t promptRows,
                   kv::Format format)
      : TargetHarness(backend, model, lanes, promptRows, format, ops::Int8Activations::Off) {}

  using TargetHarness::context;
  using TargetHarness::windowed;
  [[nodiscard]] std::span<const uint32_t> pageTable() const { return pageTable_; }
  [[nodiscard]] kv::PageStorage &pages() { return *pages_; }
  [[nodiscard]] std::span<const uint32_t> windowOffsets() const { return windowOffsets_; }

  std::vector<test::LaneLogits> run(const std::vector<std::vector<uint32_t>> &prompts) {
    model::Runtime executor(context());
    return runLanes(executor, prompts);
  }

  // Multi-chunk prefill (e.g. 2,560 tokens = 2048 + 512) + 1 decode step (S=1 or S=16) for M > 0 far-box parity.
  struct ChunkedRunResult final {
    uint32_t firstToken = 0;
    std::vector<float> prompt;
    std::vector<float> step1;
    std::vector<float> step16;
  };

  ChunkedRunResult runChunked(const std::vector<uint32_t> &prompt,
                              std::optional<uint32_t> omitDcBoxId = std::nullopt,
                              bool alsoRunS16 = false) {
    ChunkedRunResult out;
    auto runOnce = [&](uint32_t stepRows, std::vector<float> &outStep, bool capturePrompt) {
      @autoreleasepool {
        model::RuntimeContext ctx = context();
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime executor(ctx);
      model::RuntimeInstrumentation::captureTargetLogits(executor, true);
      model::RuntimeInstrumentation::forceStepRows(executor, stepRows);
      if (omitDcBoxId) model::RuntimeInstrumentation::omitDcBox(executor, omitDcBoxId);
      engine::EngineRequest req;
      req.id = ++id_;
      req.prompt = prompt;
      req.maxNewTokens = stepRows + 2u;
      req.flags = RequestIgnoreEndOfSequence;
      executor.beginColdRequest(req.modelView(), 0);
      const std::vector<uint32_t> pt = laneTable(0);
      constexpr uint32_t kMaxChunk = model::ExecutionLimits::prefillTokenBudget;
      uint32_t firstTok = 0;
      for (uint32_t pos = 0; pos < prompt.size();) {
        const uint32_t take = std::min<uint32_t>(kMaxChunk, static_cast<uint32_t>(prompt.size()) - pos);
        BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
        prefill.items.push_back({req.id, take, 0});
        std::vector<ModelBatchItem> items;
        items.push_back(windowed({req.id, pos, take, pt, 1}));
        items.back().inputTokens = std::span(prompt).subspan(pos, take);
        const auto res = executor.prefill(prefill, items);
        require(res.size() == 1u && res[0].failure.empty(), "chunked prefill failed");
        pos += take;
        if (pos == prompt.size()) {
          require(res[0].firstToken.has_value(), "final prefill chunk produced no firstToken");
          firstTok = *res[0].firstToken;
          const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
          require(captured.size() == 1u && captured[0].size() == vocabulary_, "missing prefill logits");
          if (capturePrompt) {
            out.firstToken = firstTok;
            out.prompt = captured[0];
          }
        }
      }
      if (stepRows > 1u) {
        std::vector<SplashTreeRow> tree(stepRows);
        std::vector<uint32_t> toks(stepRows);
        for (uint32_t r = 0; r < stepRows; ++r) {
          tree[r] = {.ancestors = (1u << (r + 1u)) - 1u,
                     .parent = static_cast<uint16_t>(r ? r - 1u : 0u),
                     .depth = static_cast<uint16_t>(r)};
          toks[r] = r == 0u ? firstTok : (1u + (r * 17u + 3u) % 200u);
        }
        model::RuntimeInstrumentation::replaceVerifyTree(executor, req.id, tree, toks);
      }
      BatchPlan decode{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
      decode.items.push_back({req.id, 0});
      std::vector<ModelBatchItem> steps;
      steps.push_back(windowed({req.id, static_cast<uint32_t>(prompt.size()), 0, pt, 1}));
      const auto dec = executor.decode(decode, steps);
      require(dec.size() == 1u && dec[0].failure.empty(), "chunked decode step failed");
      const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
      require(captured.size() == 1u && captured[0].size() == size_t(stepRows) * vocabulary_, "missing decode logits");
      // Compare anchor row 0 logits (and for S=16 full stepRows * vocabulary_).
        outStep = captured[0];
        executor.end(req.id);
      }
    };
    runOnce(1u, out.step1, true);
    if (alsoRunS16) runOnce(16u, out.step16, false);
    return out;
  }
};

// Test 3: Flags-Off determinism (0.0 diff), All-Selected Dense Parity beyond 2,112 tokens (M > 0 populated far boxes,
// Test 3: Flags-Off 0.0 bit-identical baseline, All-Selected (DcBoxMode::All) M > 0 parity above densePages = 64
// (4,608 tokens -> 144 pages = 64 dense + 16 spilled middle pages [64..79] + 64 window; exact 40.0F reference scale;
// alignQk=1 strict <=1e-3 / <=1e-6 across prefill, S=1, and S=16 + true located-list box-omission sensitivity control
// without KV mutation; plus alignQk=0 independent Q heads raw logit/KL bounds), and dynamic 32K All-Selected sizing.
void testFlagsOffAndAllSelectedDenseParity(metal::MetalBackend &backend) {
  SyntheticMuseModel synthAligned(
      SyntheticMuseOptions{.normalizedQ4K = true, .alignedGlobalQk = true, .outputNormScale = 40.0F});

  // 3a. Dynamic All-Selected 32K sizing & slot validation (listStride = P*8 + 16 = 8,208; >= 65,537 [69,632] slots).
  for (const uint32_t boxTokens : {16u, 32u}) {
    const model::ModelDescriptor desc32k =
        model::withDcBox(synthAligned.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 32'768u);
    require(desc32k.capabilities.sparseKv.has_value(), "All-Selected 32K descriptor missing sparseKv");
    const model::SparseKvShape &shape = *desc32k.capabilities.sparseKv;
    const uint64_t extentSlots = uint64_t{512u} << SPLASH_ATTENTION_LOCATION_BLOCK_BITS; // 4,096 slots/extent at E=512
    const uint64_t alignedSlots = ((shape.requiredSlots(1) + extentSlots - 1u) / extentSlots) * extentSlots;
    require(shape.listStride() == 8208u && shape.minimumSlots(1) == 65537u && alignedSlots == 69632u,
            "All-Selected 32K sizing mismatch: listStride=" + std::to_string(shape.listStride()) +
                " minSlots=" + std::to_string(shape.minimumSlots(1)) + " aligned=" + std::to_string(alignedSlots));
    require(shape.denseHistoryTokens == kDcBoxDenseTokens, "DC-Box denseHistoryTokens != 2048");
    require(ops::DcBoxIndexer::listStrideAll(32'768u) == 8208u, "listStrideAll(32768) != 8208");
  }
  test::rejects(
      [&] { static_cast<void>(model::withDcBox(synthAligned.baseDescriptor, 16u, 0, kv::DcBoxMode::All, 65'536u)); },
      "32768", "All-Selected above 32K was not rejected");

  // 3b. alignQk=1 at exact 40.0F reference scale (4,608 tokens = 144 pages -> 16 spilled middle pages [64..79]
  // above densePages=64 + windowPages=64 -> M = 156 B=16 / M = 78 B=32 populated far boxes!).
  // Place BOTH the decode anchor token AND the final prefill query token EXCLUSIVELY inside far box on page 65
  // ([2080..2080+B), strictly inside the spilled middle range [64..79]!) so omitting that box from prefill and decode
  // located block lists (with ZERO KV mutation!) causes unmistakable divergence in BOTH prefill and decode!
  constexpr uint32_t kPromptTokens = 4608u;
  constexpr uint32_t kOmitTokenBase = 2080u; // page 65, strictly inside middle pages [64..79]
  std::vector<uint32_t> basePrompt(kPromptTokens);
  for (uint32_t i = 0; i < kPromptTokens; ++i) basePrompt[i] = 1 + (i * 13 + 5) % 235;
  const uint32_t prefillTailToken = 242u;
  basePrompt.back() = prefillTailToken;
  uint32_t anchorToken = 0u;
  {
    model::LoadedModel probeLoaded = model::loadModel(backend, synthAligned.root, synthAligned.baseDescriptor);
    MuseDcBoxHarness hProbe(backend, probeLoaded, 1, kPromptTokens + 32u, kv::Format::BFloat16);
    anchorToken = hProbe.runChunked(basePrompt).firstToken;
  }
  std::vector<uint32_t> cleanPrompt(kPromptTokens);
  for (uint32_t i = 0; i < kPromptTokens; ++i) {
    uint32_t tok = 1 + (i * 13 + 5) % 235;
    if (tok == anchorToken) tok = (tok % 234u) + 1u;
    if (tok == anchorToken) tok = 241u;
    cleanPrompt[i] = tok;
  }
  cleanPrompt.back() = prefillTailToken;

  const uint32_t vocab = synthAligned.baseLayout.vocabularySize;
  auto maxLogitDiff = [](std::span<const float> a, std::span<const float> b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
  };
  auto maxRowKl = [&](std::span<const float> a, std::span<const float> b, uint32_t rows) {
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; ++r)
      worst = std::max(worst, klDivergence(a.subspan(size_t(r) * vocab, vocab), b.subspan(size_t(r) * vocab, vocab)));
    return worst;
  };

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) @autoreleasepool {
    model::LoadedModel denseLoaded = model::loadModel(backend, synthAligned.root, synthAligned.baseDescriptor);

    for (const uint32_t boxTokens : {16u, 32u}) @autoreleasepool {
      const uint32_t omitBox = kOmitTokenBase / boxTokens; // 130 for B=16, 65 for B=32 (both on page 65!)
      std::vector<uint32_t> prompt = cleanPrompt;
      const uint32_t halfBox = boxTokens / 2u;
      for (uint32_t t = omitBox * boxTokens; t < omitBox * boxTokens + halfBox; ++t) prompt[t] = anchorToken;
      for (uint32_t t = omitBox * boxTokens + halfBox; t < (omitBox + 1u) * boxTokens; ++t)
        prompt[t] = prefillTailToken;

      MuseDcBoxHarness hDense1(backend, denseLoaded, 1, kPromptTokens + 32u, fmt);
      MuseDcBoxHarness hDense2(backend, denseLoaded, 1, kPromptTokens + 32u, fmt);
      const auto dense1 = hDense1.runChunked(prompt, std::nullopt, true);
      const auto dense2 = hDense2.runChunked(prompt, std::nullopt, true);
      require(dense1.firstToken == dense2.firstToken && dense1.prompt == dense2.prompt &&
                  dense1.step1 == dense2.step1 && dense1.step16 == dense2.step16,
              "Flags-Off MuseGlimmer 4,608-tok runs were not 0.0 bit-identical");

      const uint32_t mFar = (kPromptTokens - 2112u) / boxTokens; // 156 for B=16, 78 for B=32
      require(mFar > 0u, "expected M > 0 populated far boxes");
      const model::ModelDescriptor dcAllDesc =
          model::withDcBox(synthAligned.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 8192u);
      model::LoadedModel dcLoaded = model::loadModel(backend, synthAligned.root, dcAllDesc);
      MuseDcBoxHarness hDc(backend, dcLoaded, 1, kPromptTokens + 32u, fmt);
      const auto dc = hDc.runChunked(prompt, std::nullopt, true);

      const float maxPromptDiff = maxLogitDiff(dense1.prompt, dc.prompt);
      const float maxStep1Diff = maxLogitDiff(dense1.step1, dc.step1);
      const float maxStep16Diff = maxLogitDiff(dense1.step16, dc.step16);
      const double klPrompt = klDivergence(dense1.prompt, dc.prompt);
      const double klStep1 = klDivergence(dense1.step1, dc.step1);
      const double klStep16 = maxRowKl(dense1.step16, dc.step16, 16u);
      require(dense1.firstToken == dc.firstToken, "All-Selected DC-Box first token diverged from Flags-Off");

      // True located-block-list box-omission sensitivity control: omit middle-band box on page 65 directly from BOTH
      // prefill chunk block lists AND decode located block lists with ZERO KV edits!
      MuseDcBoxHarness hOmit(backend, dcLoaded, 1, kPromptTokens + 32u, fmt);
      const auto omitted = hOmit.runChunked(prompt, omitBox, false);
      const float omitPromptDiff = maxLogitDiff(dc.prompt, omitted.prompt);
      const double omitPromptKl = klDivergence(dc.prompt, omitted.prompt);
      const float omitStepDiff = maxLogitDiff(dc.step1, omitted.step1);
      const double omitStepKl = klDivergence(dc.step1, omitted.step1);

      const auto [minP, maxP] = std::minmax_element(dense1.prompt.begin(), dense1.prompt.end());
      const auto [minS, maxS] = std::minmax_element(dense1.step1.begin(), dense1.step1.end());
      std::cout << "  All-Selected parity alignQk=1 (" << kv::formatName(fmt) << " B=" << boxTokens
                << " tokens=" << kPromptTokens << " M=" << mFar << " promptRange=[" << *minP << "," << *maxP
                << "] stepRange=[" << *minS << "," << *maxS << "]): prefill=" << maxPromptDiff << "(KL=" << klPrompt
                << ") S1=" << maxStep1Diff << "(KL=" << klStep1 << ") S16=" << maxStep16Diff << "(KL=" << klStep16
                << ") | listOmitBox" << omitBox << ": prefill=" << omitPromptDiff << "(KL=" << omitPromptKl
                << ") decode=" << omitStepDiff << "(KL=" << omitStepKl << ")\n";
      require(maxPromptDiff <= kAllSelectedAlignedMaxLogitDiff && maxStep1Diff <= kAllSelectedAlignedMaxLogitDiff &&
                  maxStep16Diff <= kAllSelectedAlignedMaxLogitDiff && klPrompt <= kAllSelectedAlignedMaxKl &&
                  klStep1 <= kAllSelectedAlignedMaxKl && klStep16 <= kAllSelectedAlignedMaxKl,
              "All-Selected alignQk=1 parity failed (" + std::string(kv::formatName(fmt)) + " B=" +
                  std::to_string(boxTokens) + ")");
      require(omitPromptDiff > 5.0e-2f && omitPromptKl > 1.0e-4 && omitStepDiff > 5.0e-2f && omitStepKl > 1.0e-4,
              "Located-list box-omission sensitivity control failed (" + std::string(kv::formatName(fmt)) + " B=" +
                  std::to_string(boxTokens) + "): prefill=" + std::to_string(omitPromptDiff) +
                  " decode=" + std::to_string(omitStepDiff));
    }
  }

  // 3c. alignQk=0 (independent diverse Q heads) at exact 40.0F reference scale across all 4 (BF16/INT8 x B=16/32)
  // configs at 4,608 tokens (densePages=64, M > 0 populated far boxes): explicit raw FP32 logit and KL bounds,
  // plus a genuine independent-head (30/32 unaligned Q heads, 1 retrieval head per KV group) list-omission sensitivity
  // control proving a dropped attended far box exceeds 0.045f / 2.5e-5 by >2x!
  SyntheticMuseModel synthDiverse(
      SyntheticMuseOptions{.normalizedQ4K = true, .alignedGlobalQk = false, .outputNormScale = 40.0F});
  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) @autoreleasepool {
    model::LoadedModel denseLoaded = model::loadModel(backend, synthDiverse.root, synthDiverse.baseDescriptor);
    for (const uint32_t boxTokens : {16u, 32u}) @autoreleasepool {
      const uint32_t mFar = (kPromptTokens - 2112u) / boxTokens;
      MuseDcBoxHarness hDense(backend, denseLoaded, 1, kPromptTokens + 32u, fmt);
      const auto dense = hDense.runChunked(basePrompt, std::nullopt, true);
      const model::ModelDescriptor dcAllDesc =
          model::withDcBox(synthDiverse.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 8192u);
      model::LoadedModel dcLoaded = model::loadModel(backend, synthDiverse.root, dcAllDesc);
      MuseDcBoxHarness hDc(backend, dcLoaded, 1, kPromptTokens + 32u, fmt);
      const auto dc = hDc.runChunked(basePrompt, std::nullopt, true);

      const float maxPromptDiff = maxLogitDiff(dense.prompt, dc.prompt);
      const float maxStep1Diff = maxLogitDiff(dense.step1, dc.step1);
      const float maxStep16Diff = maxLogitDiff(dense.step16, dc.step16);
      const double klPrompt = klDivergence(dense.prompt, dc.prompt);
      const double klStep1 = klDivergence(dense.step1, dc.step1);
      const double klStep16 = maxRowKl(dense.step16, dc.step16, 16u);
      const auto [minP, maxP] = std::minmax_element(dense.prompt.begin(), dense.prompt.end());
      const auto [minS, maxS] = std::minmax_element(dense.step1.begin(), dense.step1.end());
      std::cout << "  All-Selected parity alignQk=0 (" << kv::formatName(fmt) << " B=" << boxTokens
                << " tokens=" << kPromptTokens << " M=" << mFar << " promptRange=[" << *minP << "," << *maxP
                << "] stepRange=[" << *minS << "," << *maxS << "]): prefill=" << maxPromptDiff << "(KL=" << klPrompt
                << ") S1=" << maxStep1Diff << "(KL=" << klStep1 << ") S16=" << maxStep16Diff << "(KL=" << klStep16
                << ")\n";
      require(maxPromptDiff <= kAllSelectedIndependentMaxLogitDiff &&
                  maxStep1Diff <= kAllSelectedIndependentMaxLogitDiff &&
                  maxStep16Diff <= kAllSelectedIndependentMaxLogitDiff && klPrompt <= kAllSelectedIndependentMaxKl &&
                  klStep1 <= kAllSelectedIndependentMaxKl && klStep16 <= kAllSelectedIndependentMaxKl,
              "All-Selected alignQk=0 parity exceeded raw 40.0F bound (" + std::string(kv::formatName(fmt)) +
                  " B=" + std::to_string(boxTokens) + ")");
    }
  }

  // 3d. Independent-head (alignedGlobalQk=false, 30/32 unaligned Q heads + 1 retrieval head per KV group)
  // list-omission sensitivity control at 4,608 tokens: All-Selected vs Flags-Off stays <= 0.045f / 2.5e-5, while
  // omitting 1 attended far box on page 65 (b=130 for B=16, b=65 for B=32) shifts logits >> 0.045f and KL >> 2.5e-5!
  {
    SyntheticMuseModel synthIndSens(SyntheticMuseOptions{.normalizedQ4K = true,
                                                         .alignedGlobalQk = false,
                                                         .singleRetrievalHeadPerKvGroup = true,
                                                         .outputNormScale = 40.0F});
    uint32_t indAnchor = 0u;
    {
      model::LoadedModel probeLoaded = model::loadModel(backend, synthIndSens.root, synthIndSens.baseDescriptor);
      MuseDcBoxHarness hProbe(backend, probeLoaded, 1, kPromptTokens + 32u, kv::Format::BFloat16);
      indAnchor = hProbe.runChunked(basePrompt).firstToken;
    }
    std::vector<uint32_t> indClean(kPromptTokens);
    for (uint32_t i = 0; i < kPromptTokens; ++i) {
      uint32_t tok = 1 + (i * 13 + 5) % 235;
      if (tok == indAnchor) tok = (tok % 234u) + 1u;
      if (tok == indAnchor) tok = 241u;
      indClean[i] = tok;
    }
    indClean.back() = prefillTailToken;
    for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) @autoreleasepool {
      model::LoadedModel denseLoaded = model::loadModel(backend, synthIndSens.root, synthIndSens.baseDescriptor);
      for (const uint32_t boxTokens : {16u, 32u}) @autoreleasepool {
        const uint32_t omitBox = kOmitTokenBase / boxTokens;
        std::vector<uint32_t> prompt = indClean;
        const uint32_t halfBox = boxTokens / 2u;
        for (uint32_t t = omitBox * boxTokens; t < omitBox * boxTokens + halfBox; ++t) prompt[t] = indAnchor;
        for (uint32_t t = omitBox * boxTokens + halfBox; t < (omitBox + 1u) * boxTokens; ++t)
          prompt[t] = prefillTailToken;

        MuseDcBoxHarness hDense(backend, denseLoaded, 1, kPromptTokens + 32u, fmt);
        const auto dense = hDense.runChunked(prompt, std::nullopt, false);
        const model::ModelDescriptor dcAllDesc =
            model::withDcBox(synthIndSens.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 8192u);
        model::LoadedModel dcLoaded = model::loadModel(backend, synthIndSens.root, dcAllDesc);
        MuseDcBoxHarness hDc(backend, dcLoaded, 1, kPromptTokens + 32u, fmt);
        const auto dc = hDc.runChunked(prompt, std::nullopt, false);
        MuseDcBoxHarness hOmit(backend, dcLoaded, 1, kPromptTokens + 32u, fmt);
        const auto omitted = hOmit.runChunked(prompt, omitBox, false);

        const float pDiff = maxLogitDiff(dense.prompt, dc.prompt);
        const float s1Diff = maxLogitDiff(dense.step1, dc.step1);
        const double pKl = klDivergence(dense.prompt, dc.prompt);
        const double s1Kl = klDivergence(dense.step1, dc.step1);
        const float omitP = maxLogitDiff(dc.prompt, omitted.prompt);
        const double omitPKl = klDivergence(dc.prompt, omitted.prompt);
        const float omitS = maxLogitDiff(dc.step1, omitted.step1);
        const double omitSKl = klDivergence(dc.step1, omitted.step1);
        std::cout << "  All-Selected sensitivity alignQk=0 (" << kv::formatName(fmt) << " B=" << boxTokens
                  << " 30/32_unaligned): parity prefill=" << pDiff << "(KL=" << pKl << ") S1=" << s1Diff
                  << "(KL=" << s1Kl << ") | listOmitBox" << omitBox << ": prefill=" << omitP << "(KL=" << omitPKl
                  << ") decode=" << omitS << "(KL=" << omitSKl << ")\n";
        require(pDiff <= kAllSelectedIndependentMaxLogitDiff && s1Diff <= kAllSelectedIndependentMaxLogitDiff &&
                    pKl <= kAllSelectedIndependentMaxKl && s1Kl <= kAllSelectedIndependentMaxKl,
                "alignQk=0 sensitivity model All-Selected parity exceeded 0.045f / 2.5e-5");
        require(omitP > 0.10f && omitPKl > kAllSelectedIndependentMaxKl && omitS > 0.10f &&
                    omitSKl > kAllSelectedIndependentMaxKl,
                "alignQk=0 list-omission sensitivity control failed: prefill=" + std::to_string(omitP) +
                    " decode=" + std::to_string(omitS));
      }
    }
  }
  std::cout << "muse_dcbox_spill_test: Flags-Off (0.0 diff), All-Selected M>0 parity (alignQk=1 & alignQk=0), "
               "32K stride & located-list omission sensitivity (alignQk=1 & alignQk=0) PASS\n";
}

// Test 3b: Verify all 5 DC-Box selection modes (union, ub, mid, shuffled, all) against exact CPU oracle in both
// dcbox_select_radix and dcbox_select_tree_radix, plus distinct SemanticPolicy fingerprints & persistent namespaces.
void testDcBoxSelectionModesAndNamespaces(metal::MetalBackend &backend) {
  auto shuffleKeyCpu = [](uint32_t boxId) -> uint32_t {
    uint32_t h = boxId ^ 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return std::clamp(h, 1u, 0xFFFFFFFEu);
  };

  constexpr uint32_t kTotalBoxes = 46u, kSink = 2u, kHot = 4u, kKFar = 10u; // M = 40 > kKFar = 10
  constexpr uint32_t kFarBegin = kSink, kFarEnd = kTotalBoxes - kHot;
  std::vector<uint32_t> ubKeys(kTotalBoxes), midKeys(kTotalBoxes);
  for (uint32_t b = 0; b < kTotalBoxes; ++b) {
    // Disjoint peaks: UB peaks in lower far boxes [2..15], Mid peaks in upper far boxes [28..41].
    const float ubVal = (b >= 2u && b < 16u) ? (100.0f - float(b)) : float(b) * 0.1f;
    const float midVal = (b >= 28u && b < 42u) ? (100.0f - float(42u - b)) : float(kTotalBoxes - b) * 0.1f;
    ubKeys[b] = ops::DcBoxIndexer::floatToRadixKey(ubVal);
    midKeys[b] = ops::DcBoxIndexer::floatToRadixKey(midVal);
  }

  for (const uint32_t boxTokens : {16u, 32u}) {
    const uint32_t subPerBox = boxTokens / DCBOX_SUB_BLOCK_TOKENS;
    const uint32_t anchor = kTotalBoxes * boxTokens;
    const uint32_t maskWords = ((anchor + 16u) / DCBOX_SUB_BLOCK_TOKENS + 32u) / 32u;
    auto ubBuf = backend.allocateBuffer(kTotalBoxes * sizeof(uint32_t), metal::BufferStorage::Shared, "mode-ub");
    auto midBuf = backend.allocateBuffer(kTotalBoxes * sizeof(uint32_t), metal::BufferStorage::Shared, "mode-mid");
    auto maskBuf = backend.allocateBuffer(maskWords * sizeof(uint32_t), metal::BufferStorage::Shared, "mode-mask");
    auto ovBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "mode-ov");
    auto treeBuf = backend.allocateBuffer(sizeof(SplashTreeRow), metal::BufferStorage::Shared, "mode-tree");
    auto lrBuf = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "mode-lr");
    auto rowMaskBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "mode-rm");
    std::memcpy(ubBuf.contents(), ubKeys.data(), kTotalBoxes * sizeof(uint32_t));
    std::memcpy(midBuf.contents(), midKeys.data(), kTotalBoxes * sizeof(uint32_t));
    *static_cast<SplashTreeRow *>(treeBuf.contents()) = {.ancestors = 1u, .depth = 0};
    *static_cast<SplashLaneRows *>(lrBuf.contents()) = {.first = 0u, .rows = 1u};

    std::array<std::vector<uint32_t>, 5> modeMasks;
    for (uint32_t mode = 0; mode < 5u; ++mode) {
      // CPU reference selection for this mode.
      std::vector<uint8_t> sel(kTotalBoxes, 0);
      for (uint32_t b = 0; b < kTotalBoxes; ++b)
        if (b < kFarBegin || b >= kFarEnd) sel[b] = 1;
      if (mode == DCBOX_MODE_ALL) {
        for (uint32_t b = kFarBegin; b < kFarEnd; ++b) sel[b] = 1;
      } else {
        std::vector<uint32_t> cand;
        for (uint32_t b = kFarBegin; b < kFarEnd; ++b) cand.push_back(b);
        auto pickTop = [&](uint32_t k, auto keyFn) {
          std::vector<uint32_t> avail;
          for (uint32_t b : cand) if (!sel[b]) avail.push_back(b);
          std::ranges::sort(avail, [&](uint32_t a, uint32_t b) {
            const uint32_t ka = keyFn(a), kb = keyFn(b);
            return ka != kb ? ka > kb : a > b;
          });
          for (uint32_t i = 0; i < std::min<uint32_t>(k, avail.size()); ++i) sel[avail[i]] = 1;
        };
        if (mode == DCBOX_MODE_UB) pickTop(kKFar, [&](uint32_t b) { return ubKeys[b]; });
        else if (mode == DCBOX_MODE_MID) pickTop(kKFar, [&](uint32_t b) { return midKeys[b]; });
        else if (mode == DCBOX_MODE_SHUFFLED) pickTop(kKFar, shuffleKeyCpu);
        else {
          const uint32_t k1 = (kKFar + 1u) / 2u, k2 = kKFar - k1;
          pickTop(k1, [&](uint32_t b) { return ubKeys[b]; });
          pickTop(k2, [&](uint32_t b) { return midKeys[b]; });
        }
      }
      std::vector<uint32_t> expectedMask(maskWords, 0);
      for (uint32_t sb = 0; sb < maskWords * 32u; ++sb) {
        const uint32_t b = sb / subPerBox;
        const bool att = (b < kTotalBoxes && sel[b]) || (sb == kTotalBoxes * subPerBox);
        if (att) expectedMask[sb / 32u] |= 1u << (sb % 32u);
      }
      modeMasks[mode] = expectedMask;

      // 1. Prefill dcbox_select_radix
      std::memset(maskBuf.contents(), 0, maskWords * sizeof(uint32_t));
      *static_cast<uint32_t *>(ovBuf.contents()) = 0u;
      {
        metal::CommandGraph graph;
        ops::DcBoxIndexer::addSelect(graph, ubBuf, midBuf, maskBuf, {}, {}, ovBuf,
                                     {.rows = 1, .totalBoxes = kTotalBoxes, .scoreStride = kTotalBoxes,
                                      .boxTokens = boxTokens, .firstQueryPosition = anchor, .causalClip = true,
                                      .sinkBoxes = kSink, .hotBoxes = kHot, .kFar = kKFar, .maskWords = maskWords,
                                      .includeOpenBox = true, .layers = 1, .selectionMode = mode});
        runCommand(backend, graph);
      }
      require(std::memcmp(maskBuf.contents(), expectedMask.data(), maskWords * sizeof(uint32_t)) == 0,
              "dcbox_select_radix mismatch for mode " + std::to_string(mode));

      // 2. Decode dcbox_select_tree_radix
      std::memset(maskBuf.contents(), 0, maskWords * sizeof(uint32_t));
      *static_cast<uint32_t *>(ovBuf.contents()) = 0u;
      const uint32_t anchorArr[1] = {anchor};
      {
        metal::CommandGraph graph;
        ops::DcBoxIndexer::addSelectTree(graph, ubBuf, midBuf, treeBuf, lrBuf, maskBuf, rowMaskBuf, ovBuf,
                                         {.lanes = 1, .laneCap = 1, .scoreStride = kTotalBoxes,
                                          .boxTokens = boxTokens, .sinkBoxes = kSink, .hotBoxes = kHot,
                                          .kFar = kKFar, .maskWords = maskWords, .selectionMode = mode,
                                          .firstPositions = anchorArr});
        runCommand(backend, graph);
      }
      require(std::memcmp(maskBuf.contents(), expectedMask.data(), maskWords * sizeof(uint32_t)) == 0,
              "dcbox_select_tree_radix mismatch for mode " + std::to_string(mode));
    }
    // Verify all 5 modes produce pairwise-distinct masks on this competitive fixture!
    for (uint32_t a = 0; a < 5u; ++a)
      for (uint32_t b = a + 1u; b < 5u; ++b)
        require(modeMasks[a] != modeMasks[b], "DC-Box modes " + std::to_string(a) + " and " + std::to_string(b) +
                                                  " produced identical selection masks");
  }

  // Verify distinct SemanticPolicy fingerprints & persistentCacheNamespace strings across all 5 modes!
  const model::MuseGlimmerLayout fullLayout;
  const kv::Layout dcLayout = [&] {
    model::MuseGlimmerLayout l = fullLayout;
    l.indexKind = kv::IndexKind::DcBox;
    l.indexerBlockTokens = 16;
    l.indexerTopBlocks = 128;
    kv::Layout kv = l.kvLayout();
    kv.format = kv::Format::Int8;
    return kv;
  }();
  const model::CompositeStateLayout stateLayout{fullLayout.gdnStateLayout(), {}};
  const kv::SlotFormat slotFormat(dcLayout);
  const std::string sha(64, 'a');
  std::vector<std::pair<uint64_t, uint64_t>> fps;
  std::vector<std::string> namespaces;
  for (const kv::DcBoxMode mode :
       {kv::DcBoxMode::Union, kv::DcBoxMode::Ub, kv::DcBoxMode::Mid, kv::DcBoxMode::Shuffled, kv::DcBoxMode::All}) {
    engine::RuntimeCacheIdentity id =
        engine::makeRuntimeCacheIdentity(sha, sha, "test-build", dcLayout, {});
    id.semanticPolicy = {.indexKind = kv::IndexKind::DcBox,
                         .boxTokens = 16,
                         .kFar = 128,
                         .scorerMode = static_cast<uint32_t>(mode),
                         .recordPitch = slotFormat.recordPitch()};
    fps.push_back(id.semanticPolicy.fingerprint());
    namespaces.push_back(engine::persistentCacheNamespace(id, stateLayout, slotFormat));
  }
  for (size_t i = 0; i < fps.size(); ++i)
    for (size_t j = i + 1; j < fps.size(); ++j) {
      require(fps[i] != fps[j], "SemanticPolicy fingerprints collided across DC-Box modes");
      require(namespaces[i] != namespaces[j], "persistentCacheNamespace collided across DC-Box modes");
    }
  std::cout << "muse_dcbox_spill_test: all 5 DC-Box modes (union/ub/mid/shuffled/all) & namespace isolation PASS\n";
}

// Test 4: End-to-End Live-Delta Spill Replay (INT8 & BF16, B=16 & B=32) proving PageForm::Index, positive
// KvBlockCache read & read_bytes deltas after flush, and bit-identical fp32 logits RAM vs SSD DC-Box R=0!
void testLiveDeltaSpillReplayBitIdentical(metal::MetalBackend &backend) {
  SyntheticMuseModel synth;
  // 256-token prompt = 8 pages (pages 0..7). With kFar=2 (B=16 -> denseHistory=32 -> densePages=1) or kFar=1
  // (B=32 -> denseHistory=32 -> densePages=1), pages 1..4 spill to PageForm::Index on real SlotFile!
  std::vector<uint32_t> prompt(256);
  for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + (i * 17 + 3) % 240;

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    for (const uint32_t boxTokens : {16u, 32u}) {
      const uint32_t kFar = boxTokens == 16 ? 2u : 1u;
      const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, boxTokens, kFar);
      model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);

      // 4a. Reference RAM-resident DC-Box R=0 run (all pages Full, zero spill).
      MuseDcBoxHarness ramHarness(backend, loaded, 1, static_cast<uint32_t>(prompt.size()), fmt);
      const auto ramResult = ramHarness.run({prompt});

      // 4b. Spilled SSD DC-Box R=0 run through real Cache + KvPool + KvPageTier + SlotFile + KvBlockCache +
      // KvHistoryStream + Runtime!
      engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                      engine::queryHostMemory, 0);
      test::ClaimScope claim(governor, engine::ClaimClass::Floor);
      ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

      const kv::Layout layout = loaded.targetKvLayout(fmt);
      const kv::SlotFormat slotFormat(layout);
      const uint32_t extentPages = layout.extentAlignmentPages();
      kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, 12 * extentPages, extentPages);
      engine::KvPool kvPool(kvPages, 4 * extentPages);
      auto budget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);

      // Policy: densePages = 1, spillWindow = 2, always = true; windowPages = 64, unitPages = 3.
      engine::Cache cache(kvPool, &kvTier, budget, engine::CacheSpillPolicy{1, 2, true},
                          engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
      require(static_cast<bool>(kvPool.fillRunway(kv::PageForm::Index)), "Index runway allocation failed");

      model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      // Tight R=0 KvBlockCache: 1 + S * F slots!
      model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                     {.shape = *dcDesc.capabilities.sparseKv,
                                      .targetBytes = uint64_t{4} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 1});
      model::KvHistoryStream historyStream(backend, governor.allocationAdmission(), layout, extentPages, readers,
                                           slotFormat, 1);

      model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
      ctx.blockCache = &blockCache;
      ctx.historyStream = &historyStream;
      ctx.lanes = 1;
      model::Runtime executor(ctx);

      engine::EngineRequest req;
      req.id = 42;
      req.prompt = prompt;
      req.maxNewTokens = 2;
      cache.beginRequest(req.id, engine::KvMode::Spill);
      require(cache.commitSpill(req.id, 16) && cache.ensureTokens(req.id, prompt.size() + 32).granted(),
              "spilled MuseGlimmer admission failed");
      executor.beginColdRequest(req.modelView(), 0);

      // Run prefill on Full pages, publish committed blocks, spill pages [1..5] to PageForm::Index on SlotFile!
      const auto makeItem = [&](uint32_t pos, uint32_t count, const engine::PageTableView &view) {
        ModelBatchItem item{req.id, pos, count, view.pages, view.revision};
        item.windowTables = view.windows;
        item.pageSources = view.sources;
        if (count) item.inputTokens = std::span(prompt).subspan(pos, count);
        return item;
      };
      {
        const engine::PageTableView view = cache.cutPageTable(req.id);
        BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
        plan.items.push_back({req.id, static_cast<uint32_t>(prompt.size()), 0});
        const std::array<ModelBatchItem, 1> items{makeItem(0, static_cast<uint32_t>(prompt.size()), view)};
        const auto preRes = executor.prefill(plan, items);
        require(preRes.size() == 1 && preRes[0].failure.empty() && preRes[0].firstToken == ramResult[0].firstToken,
                "spilled Muse prefill failed or diverged from RAM");
      }

      cache.publishCommittedBlocks(req.id, prompt, static_cast<uint32_t>(prompt.size()), {});
      while (cache.writeThrough() || cache.writesInFlight() || cache.transfersInFlight()) {
        kvTier.poll();
        static_cast<void>(cache.pollTransfers());
        std::this_thread::yield();
      }
      require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "spillWritten failed");
      const engine::PageTableView spilledView = cache.cutPageTable(req.id);
      require(spilledView.sources && spilledView.sources->indexPages() >= 4,
              "MuseGlimmer global pages did not spill to PageForm::Index");
      // Verify hot-tail pages remain Full (M_mand_index == 0 in trailing hot window!).
      for (uint32_t p = 6; p < 8; ++p)
        require(kvPool.form(spilledView.pages[p]) == kv::PageForm::Full,
                "hot-tail page was unexpectedly in Index form");

      // Reserve fresh cold KvBlockCache lane so cold Index reads MUST hit real SlotFile on SSD!
      require(blockCache.reserveLane(0).granted(), "blockCache reserveLane failed");
      const model::KvBlockCacheStats statsBefore = blockCache.stats();

      {
        BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
        plan.items.push_back({req.id, 0});
        const std::array<ModelBatchItem, 1> items{makeItem(static_cast<uint32_t>(prompt.size()), 0, spilledView)};
        const auto decRes = executor.decode(plan, items);
        require(decRes.size() == 1 && decRes[0].failure.empty() && decRes[0].canPublish(),
                "spilled Muse decode failed: " + (decRes.empty() ? "empty" : decRes[0].failure));
      }

      const model::KvBlockCacheStats statsAfter = blockCache.stats();
      require(statsAfter.reads.misses > statsBefore.reads.misses &&
                  statsAfter.reads.readBytes > statsBefore.reads.readBytes &&
                  statsAfter.read.count > statsBefore.read.count,
              "spilled Muse decode did not record positive KvBlockCache read & read_bytes deltas");

      const std::span<const float> spilledLogits = model::RuntimeInstrumentation::lastLogits(executor, 0);
      require(spilledLogits.size() >= ramResult[0].step.size(), "missing spilled decode logits");
      for (size_t i = 0; i < ramResult[0].step.size(); ++i)
        require(spilledLogits[i] == ramResult[0].step[i],
                "RAM vs SSD DC-Box R=0 decode logits were not bit-identical at index " + std::to_string(i));

      executor.end(req.id);
      cache.endRequest(req.id);
    }
  }
  std::cout << "muse_dcbox_spill_test: live-delta SSD spill replay bit-identical (INT8 & BF16, B=16 & B=32) PASS\n";
}

// Test 5: Real 2-lane GPU nonfinite fault readback into ModelStepResult::invalidTensorFault (INT8 & BF16).
// Lane 0 has finite tokens; Lane 1 includes token 250 whose token_embd row is NaN -> GPU checked QKV detects NaN
// ONLY on Lane 1, fails ONLY Lane 1 with invalidTensorFault != 0, blocks all publication on Lane 1, while Lane 0
// completes cleanly with bit-identical logits to a solo healthy run!
void testTwoLaneGpuNonfiniteFaultReadback(metal::MetalBackend &backend) {
  constexpr uint32_t kNanToken = 250;
  SyntheticMuseModel synth(kNanToken);
  std::vector<uint32_t> healthyPrompt(64);
  for (uint32_t i = 0; i < healthyPrompt.size(); ++i) healthyPrompt[i] = 1 + (i * 11 + 7) % 200;
  std::vector<uint32_t> faultyPrompt = healthyPrompt;
  faultyPrompt[10] = kNanToken; // triggers NaN in GPU checked QKV on Lane 1 ONLY!

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, 16, 4);
    model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);

    // Solo healthy reference logits AND matched 2-lane healthy reference logits (exact same 128-row batch schedule).
    MuseDcBoxHarness soloHarness(backend, loaded, 1, static_cast<uint32_t>(healthyPrompt.size()), fmt);
    const auto solo = soloHarness.run({healthyPrompt});
    MuseDcBoxHarness ref2Harness(backend, loaded, 2, static_cast<uint32_t>(healthyPrompt.size()), fmt);
    const auto ref2 = ref2Harness.run({healthyPrompt, healthyPrompt});

    // Co-scheduled 2-lane prefill in ONE GPU command buffer: Lane 0 healthy, Lane 1 poisoned with kNanToken.
    engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                    engine::queryHostMemory, 0);
    test::ClaimScope claim(governor, engine::ClaimClass::Floor);
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    const kv::Layout layout = loaded.targetKvLayout(fmt);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t extentPages = layout.extentAlignmentPages();
    kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, 12 * extentPages, extentPages);
    engine::KvPool kvPool(kvPages, 6 * extentPages);
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
    auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    auto baseFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
    auto winFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
    engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
    engine::Cache cache(kvPool, &kvTier, budget, engine::CacheSpillPolicy{1, 2, true},
                        engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
    model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                   loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
    model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
    ctx.lanes = 2;
    model::Runtime executor(ctx);

    engine::EngineRequest r0{.id = 101, .prompt = healthyPrompt, .maxNewTokens = 2};
    engine::EngineRequest r1{.id = 102, .prompt = faultyPrompt, .maxNewTokens = 2};
    cache.beginRequest(r0.id, engine::KvMode::Spill);
    cache.beginRequest(r1.id, engine::KvMode::Spill);
    require(cache.commitSpill(r0.id, 8) && cache.ensureTokens(r0.id, 96).granted() &&
                cache.commitSpill(r1.id, 8) && cache.ensureTokens(r1.id, 96).granted(),
            "2-lane fault test admission failed");
    executor.beginColdRequest(r0.modelView(), 0);
    executor.beginColdRequest(r1.modelView(), 1);

    const engine::PageTableView v0 = cache.cutPageTable(r0.id);
    const engine::PageTableView v1 = cache.cutPageTable(r1.id);
    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
    plan.items.push_back({r0.id, static_cast<uint32_t>(healthyPrompt.size()), 0});
    plan.items.push_back({r1.id, static_cast<uint32_t>(faultyPrompt.size()), 0});
    std::array<ModelBatchItem, 2> items{
        ModelBatchItem{r0.id, 0, static_cast<uint32_t>(healthyPrompt.size()), v0.pages, v0.revision},
        ModelBatchItem{r1.id, 0, static_cast<uint32_t>(faultyPrompt.size()), v1.pages, v1.revision}};
    items[0].windowTables = v0.windows;
    items[0].inputTokens = healthyPrompt;
    items[1].windowTables = v1.windows;
    items[1].inputTokens = faultyPrompt;

    const auto results = executor.prefill(plan, items);
    require(results.size() == 2, "2-lane fault prefill returned wrong result count");
    // Lane 0 (healthy): zero fault, canPublish() == true, bit-identical logits to matched 2-lane healthy run
    // (and tight parity with 1-lane solo run)!
    require(results[0].canPublish() && results[0].invalidTensorFault == DCBOX_FAULT_NONE &&
                results[0].failure.empty() && results[0].firstToken == solo[0].firstToken,
            "co-scheduled healthy Lane 0 was corrupted by Lane 1 nonfinite fault");
    const std::span<const float> lane0Logits = model::RuntimeInstrumentation::lastLogits(executor, 0);
    for (size_t i = 0; i < ref2[0].prompt.size(); ++i) {
      require(std::isfinite(lane0Logits[i]) && lane0Logits[i] == ref2[0].prompt[i],
              "healthy Lane 0 logits diverged from matched 2-lane healthy run");
    }

    // Lane 1 (faulty): real GPU nonfinite fault readback into ModelStepResult::invalidTensorFault!
    require(!results[1].canPublish() && results[1].invalidTensorFault != DCBOX_FAULT_NONE &&
                !results[1].failure.empty(),
            "faulty Lane 1 did not propagate real GPU invalidTensorFault into ModelStepResult");

    // Apply publication gate exactly as Engine does: Lane 1 blocked, Lane 0 publishes normally!
    cache.markInvalidTensorFault(r1.id);
    cache.publishCommittedBlocks(r0.id, healthyPrompt, static_cast<uint32_t>(healthyPrompt.size()), {});
    cache.publishCommittedBlocks(r1.id, faultyPrompt, static_cast<uint32_t>(faultyPrompt.size()), {});
    // Cache::lookup leaves at least 1 suffix token uncached; probe with +1 token to inspect all published blocks.
    std::vector<uint32_t> healthyProbe = healthyPrompt;
    healthyProbe.push_back(1);
    std::vector<uint32_t> faultyProbe = faultyPrompt;
    faultyProbe.push_back(1);
    require(cache.lookup(healthyProbe, {}).kvBoundary == healthyPrompt.size(),
            "healthy Lane 0 did not publish into prefix cache");
    require(cache.lookup(faultyProbe, {}).kvBoundary == 0,
            "faulty Lane 1 leaked into prefix cache despite invalidTensorFault gate");

    executor.end(r0.id);
    executor.end(r1.id);
    cache.endRequest(r0.id);
    cache.endRequest(r1.id);
  }
  std::cout << "muse_dcbox_spill_test: 2-lane GPU nonfinite fault readback & isolation (INT8 & BF16) PASS\n";
}

// Test 6: ANE failed-pass GPU retry fault-word preservation & multi-pass fault survival.
// (A) Single-pass 2-lane prefill with ANE evaluation 1 poisoned with +inf: Lane 0 is clean (poisoned ONLY during the
//     aborted ANE pass), while Lane 1 has a real NaN token. On GPU retry, Runtime restores pre-pass fault words so
//     Lane 0 clears the aborted ANE pass fault bit (0.0 bit-identical to pure GPU) while Lane 1 still fails.
// (B) Two-pass 2-lane prefill (passes=2): Pass 0 records a fault bit on Lane 1; Pass 1 preserves it while Lane 0
//     completes cleanly.
void testAneFailedPassRetryPreservesEarlierFaults(metal::MetalBackend &backend) {
  constexpr uint32_t kNanToken = 250;
  SyntheticMuseModel synth(SyntheticMuseOptions{.layers = 8, .hiddenSize = 1024, .vocabularySize = 256,
                                                .intermediateSize = 1024, .normalizedQ4K = true,
                                                .nanTokenId = kNanToken});
  const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, 16, 4);
  model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);

  std::vector<uint32_t> prompt0(256), prompt1Clean(256);
  for (uint32_t i = 0; i < 256; ++i) {
    prompt0[i] = 1 + (i * 7 + 3) % 240;
    prompt1Clean[i] = 1 + (i * 11 + 5) % 240;
  }
  std::vector<uint32_t> prompt1Nan = prompt1Clean;
  prompt1Nan[17] = kNanToken;

  // Reference pure-GPU 2-lane run for Lane 0 bit-exact check.
  MuseDcBoxHarness refHarness(backend, loaded, 2, 256, kv::Format::BFloat16);
  const auto refOut = refHarness.run({prompt0, prompt1Clean});

  // Subcase A: ANE evaluation 1 poisons Lane 0 row 0 with +inf during aborted pass -> GPU retry must clear Lane 0's
  // aborted-pass fault bit and match pure GPU 0.0 bit-identically, while Lane 1's real NaN still faults.
  {
    engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                    engine::queryHostMemory, 0);
    test::ClaimScope claim(governor, engine::ClaimClass::Floor);
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    const kv::Layout layout = loaded.targetKvLayout(kv::Format::BFloat16);
    const uint32_t extentPages = layout.extentAlignmentPages();
    kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, 24 * extentPages, extentPages);
    engine::KvPool kvPool(kvPages, 24 * extentPages);
    engine::Cache cache(kvPool, nullptr, nullptr, {},
                        engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
    model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                   loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);

    ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
    ops::AneFfn ane(backend, operators.linear(), model::aneFfnLayers(loaded), {1, 1},
                    {ops::AneFfn::kMinimumRows, ops::AneFfn::kTwoStepRows}, nullptr, std::nullopt,
                    ops::AneFfn::End::PostNorm);

    model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
    ctx.lanes = 2;
    ctx.aneFfn = &ane;
    model::Runtime executor(ctx);

    engine::EngineRequest r0{.id = 201, .prompt = prompt0, .maxNewTokens = 2};
    engine::EngineRequest r1{.id = 202, .prompt = prompt1Nan, .maxNewTokens = 2};
    cache.beginRequest(r0.id);
    cache.beginRequest(r1.id);
    require(cache.ensureTokens(r0.id, 288).granted() && cache.ensureTokens(r1.id, 288).granted(),
            "ANE retry test admission failed");
    executor.beginColdRequest(r0.modelView(), 0);
    executor.beginColdRequest(r1.modelView(), 1);

    const engine::PageTableView v0 = cache.cutPageTable(r0.id);
    const engine::PageTableView v1 = cache.cutPageTable(r1.id);
    std::array<ModelBatchItem, 2> items{
        ModelBatchItem{r0.id, 0, static_cast<uint32_t>(prompt0.size()), v0.pages, v0.revision},
        ModelBatchItem{r1.id, 0, static_cast<uint32_t>(prompt1Nan.size()), v1.pages, v1.revision}};
    items[0].windowTables = v0.windows;
    items[0].inputTokens = prompt0;
    items[1].windowTables = v1.windows;
    items[1].inputTokens = prompt1Nan;

    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular, .passes = 1};
    plan.items.push_back({r0.id, static_cast<uint32_t>(prompt0.size()), 0});
    plan.items.push_back({r1.id, static_cast<uint32_t>(prompt1Nan.size()), 0});
    const auto res = executor.prefill(plan, items);
    require(res.size() == 2 && ane.retired() && executor.telemetry().aneFfnReruns == 1,
            "ANE poisoned pass did not trigger GPU retry");
    require(res[0].invalidTensorFault == DCBOX_FAULT_NONE && res[0].canPublish() && res[0].failure.empty() &&
                res[0].firstToken == refOut[0].firstToken,
            "clean GPU retry on Lane 0 inherited aborted ANE pass fault or diverged");
    const std::span<const float> got0 = model::RuntimeInstrumentation::lastLogits(executor, 0);
    for (size_t i = 0; i < refOut[0].prompt.size(); ++i)
      require(got0[i] == refOut[0].prompt[i], "ANE retry Lane 0 logits were not 0.0 bit-identical to pure GPU");
    require(res[1].invalidTensorFault != DCBOX_FAULT_NONE && !res[1].canPublish() && !res[1].failure.empty(),
            "Lane 1 real nonfinite fault was lost across ANE GPU retry");

    executor.end(r0.id);
    executor.end(r1.id);
    cache.endRequest(r0.id);
    cache.endRequest(r1.id);
  }

  // Subcase B: Two-pass prefill preserves earlier-pass fault words into Pass 1 without tainting co-scheduled Lane 0.
  {
    MuseDcBoxHarness harness(backend, loaded, 2, 512, kv::Format::BFloat16);
    model::Runtime executor(harness.context());
    engine::EngineRequest r0{.id = 211, .prompt = prompt0, .maxNewTokens = 2};
    engine::EngineRequest r1{.id = 212, .prompt = prompt1Clean, .maxNewTokens = 2};
    executor.beginColdRequest(r0.modelView(), 0);
    executor.beginColdRequest(r1.modelView(), 1);
    const auto pages = harness.pageTable();
    const uint32_t halfPages = static_cast<uint32_t>(pages.size() / 2);
    std::array<ModelBatchItem, 2> items{
        harness.windowed(ModelBatchItem{r0.id, 0, static_cast<uint32_t>(prompt0.size()), pages.subspan(0, halfPages), 1}),
        harness.windowed(ModelBatchItem{r1.id, 0, static_cast<uint32_t>(prompt1Clean.size()),
                                        pages.subspan(halfPages, halfPages), 1})};
    items[0].inputTokens = prompt0;
    items[1].inputTokens = prompt1Clean;

    BatchPlan pass0{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular, .passes = 2};
    pass0.items.push_back({r0.id, static_cast<uint32_t>(prompt0.size()), 0});
    pass0.items.push_back({r1.id, static_cast<uint32_t>(prompt1Clean.size()), 0});
    const auto res0 = executor.prefill(pass0, items);
    require(res0.size() == 2 && res0[0].failure.empty() && res0[1].failure.empty(), "pass 0 failed");

    const std::span<uint32_t> faultWords = model::RuntimeInstrumentation::prefillInvalidTensorFault(executor);
    require(faultWords.size() >= 2 && faultWords[0] == DCBOX_FAULT_NONE && faultWords[1] == DCBOX_FAULT_NONE,
            "prefill fault words were not clean after pass 0");
    faultWords[1] = DCBOX_FAULT_NONFINITE_BOX;

    const BatchPlan pass1 = followingPass(pass0, executor.commandLimits().layers);
    const auto res1 = executor.prefill(pass1, items);
    require(res1.size() == 2 && res1[0].invalidTensorFault == DCBOX_FAULT_NONE && res1[0].canPublish() &&
                res1[0].firstToken == refOut[0].firstToken,
            "pass 1 corrupted clean Lane 0");
    require(res1[1].invalidTensorFault == DCBOX_FAULT_NONFINITE_BOX && !res1[1].canPublish() &&
                !res1[1].failure.empty(),
            "pass 1 lost earlier-pass fault bit on Lane 1");

    executor.end(r0.id);
    executor.end(r1.id);
  }
  std::cout << "muse_dcbox_spill_test: ANE failed-pass GPU retry & multi-pass fault preservation PASS\n";
}

// Test 7: DC-Box mandatory overflow readback into ModelTelemetry and /status JSON (kv_spill.dcbox_mandatory_overflows).
void testDcBoxMandatoryOverflowsInStatusJson(metal::MetalBackend &backend) {
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true, .mandatoryOverflow = true});
  // 2240 tokens -> 140 completed boxes (B=16): sink=4, hot=128 -> M=8 > kFar=4.
  // All 8 far boxes carry DCBOX_FLAG_MANDATORY -> mandatoryCount=8 > kFar=4 in both prefill and decode!
  std::vector<uint32_t> prompt(2240);
  for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + (i * 19 + 7) % 240;

  const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, 16, 4);
  model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);

  MuseDcBoxHarness harness(backend, loaded, 1, static_cast<uint32_t>(prompt.size()), kv::Format::BFloat16);
  model::Runtime executor(harness.context());
  engine::EngineRequest req{.id = 301, .prompt = prompt, .maxNewTokens = 2};
  executor.beginColdRequest(req.modelView(), 0);
  const auto pages = harness.pageTable();

  // Prefill in 2 chunks (2048 + 192) matching prefillTokenBudget.
  for (uint32_t pos = 0; pos < prompt.size();) {
    const uint32_t count = std::min<uint32_t>(2048, static_cast<uint32_t>(prompt.size()) - pos);
    BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
    plan.items.push_back({req.id, count, pos});
    ModelBatchItem item = harness.windowed(ModelBatchItem{req.id, pos, count, pages, 1});
    item.inputTokens = std::span(prompt).subspan(pos, count);
    const auto res = executor.prefill(plan, std::span(&item, 1));
    require(res.size() == 1 && res[0].failure.empty() && res[0].canPublish(),
            "mandatory-overflow prefill failed: " + (res.empty() ? "empty" : res[0].failure));
    pos += count;
  }
  const uint64_t afterPrefill = executor.telemetry().dcboxMandatoryOverflows;
  require(afterPrefill > 0, "prefill did not accumulate dcboxMandatoryOverflows");

  {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    plan.items.push_back({req.id, 0});
    ModelBatchItem item = harness.windowed(ModelBatchItem{req.id, static_cast<uint32_t>(prompt.size()), 0, pages, 1});
    const auto res = executor.decode(plan, std::span(&item, 1));
    require(res.size() == 1 && res[0].failure.empty() && res[0].canPublish(),
            "mandatory-overflow decode failed: " + (res.empty() ? "empty" : res[0].failure));
  }
  const uint64_t afterDecode = executor.telemetry().dcboxMandatoryOverflows;
  require(afterDecode > afterPrefill, "decode did not accumulate dcboxMandatoryOverflows");

  // Feed executor.telemetry() into StatusSample::KvSpill through StreamedMemoryPlan -> EngineMemoryPlan ->
  // runtimeStatusJson exactly as Bootstrap.mm does and verify /status JSON!
  DeviceCapabilities device = backend.capabilities();
  engine::ModelMemoryProfile profile = test::modelMemoryProfile(uint64_t{64} << 20, uint64_t{16} << 20, 0);
  profile.targetKvLayout = loaded.targetKvLayout(kv::Format::BFloat16);
  const kv::SlotFormat sf7(profile.targetKvLayout);
  engine::StreamedMemoryInputs sIn{};
  sIn.hardBudgetBytes = engine::EngineMemoryPolicy::hardBudgetBytes(
      device.recommendedMaxWorkingSetBytes, 0, device.recommendedMaxWorkingSetBytes);
  sIn.fixedBytes = uint64_t{256} << 20;
  sIn.kvLayout = profile.targetKvLayout;
  sIn.lanes = 1;
  sIn.windowTokens = 8192;
  sIn.requestedContextTokens = 8192;
  sIn.groupPages = 16;
  sIn.tierWritable = true;
  sIn.activeLimitBytes = uint64_t{4} << 30;
  sIn.kvSlotBytes = model::SlotFile::slotBytesFor(sf7.payloadBytes(kv::Component::Base));
  sIn.kvWindowSlotBytes = model::SlotFile::slotBytesFor(sf7.payloadBytes(kv::Component::Window));
  sIn.stateSlotBytes = 4096;
  sIn.sparseKv = dcDesc.capabilities.sparseKv;
  const engine::StreamedMemoryResult sPlanRes = engine::planStreamedMemory(sIn);
  require(sPlanRes.plan.has_value() && sPlanRes.plan->spill.enabled, "Test 7 StreamedMemoryPlan did not enable spill");
  profile.spill = sPlanRes.plan->spill;
  const engine::EngineMemoryPlan memPlan = test::requireMemoryPlan(device, profile);
  engine::StatusSample sample;
  sample.telemetry = executor.telemetry();
  sample.kvSpill = engine::StatusSample::KvSpill{.dcboxMandatoryOverflows = sample.telemetry.dcboxMandatoryOverflows};
  engine::RuntimeCacheIdentity identity;
  identity.kvLayout = profile.targetKvLayout;
  identity.semanticPolicy = {.indexKind = kv::IndexKind::DcBox,
                             .boxTokens = 16,
                             .kFar = 4,
                             .scorerMode = static_cast<uint32_t>(kv::DcBoxMode::Union),
                             .recordPitch = sf7.recordPitch()};
  const engine::WarmupReport warmup{};
  const engine::MemoryAuditResult memoryAudit{};
  const std::string json = engine::runtimeStatusJson(
      {.plan = memPlan, .cacheIdentity = identity, .warmup = warmup, .memoryAudit = memoryAudit}, sample);
  const std::string expectedField = "\"dcbox_mandatory_overflows\":" + std::to_string(afterDecode);
  require(json.find(expectedField) != std::string::npos, "Status JSON missing " + expectedField);
  require(json.find("\"dense_pages\":64") != std::string::npos, "Status JSON missing dense_pages:64");
  require(json.find("\"dcbox_mode\":\"union\"") != std::string::npos, "Status JSON missing dcbox_mode:union");
  require(json.find("\"dcbox_far_boxes\":4") != std::string::npos, "Status JSON missing dcbox_far_boxes:4");

  executor.end(req.id);
  std::cout << "muse_dcbox_spill_test: DC-Box mandatory overflows telemetry & /status JSON ("
            << afterPrefill << " -> " << afterDecode << ") PASS\n";
}

// Lightweight EngineEventSink for driving full engine::Engine with real model::Runtime.
struct SimpleEngineEvents final : public engine::EngineEventSink {
  void batchCompleted(const engine::CompletedBatch &) override {}
  void started(uint64_t id, const engine::StartFound &found, uint32_t) override {
    startIds.push_back(id);
    starts[id] = found.matchedPromptTokens;
  }
  void promptProgress(uint64_t id, uint32_t processed) override { progress[id] = processed; }
  void tokens(uint64_t id, std::span<const uint32_t> values) override {
    auto &out = outputs[id];
    out.insert(out.end(), values.begin(), values.end());
  }
  void firstTokenParts(uint64_t, const engine::TtftParts &) override {}
  void maskRequested(const ModelMaskRequest &req) override { maskRequests.push_back(req); }
  void pixelsRequested(uint64_t, std::span<const uint32_t>) override {}
  void completed(uint64_t id, engine::EngineFinishReason reason, bool, uint32_t, uint32_t, uint32_t,
                 std::span<const float>, const engine::SpeculativeCounts &) override {
    ++completedCount;
    completedIds.push_back(id);
    reasons[id] = reason;
  }
  void failed(uint64_t id, engine::LaneOutcome outcome, std::string message, uint32_t,
              engine::CapacityShortfall) override {
    ++failedCount;
    failedIds.push_back(id);
    failureMessages[id] = std::move(message);
    failureOutcomes[id] = outcome;
  }

  uint32_t completedCount = 0;
  uint32_t failedCount = 0;
  std::vector<uint64_t> startIds;
  std::vector<uint64_t> completedIds;
  std::vector<uint64_t> failedIds;
  std::vector<ModelMaskRequest> maskRequests;
  std::unordered_map<uint64_t, uint32_t> starts;
  std::unordered_map<uint64_t, uint32_t> progress;
  std::unordered_map<uint64_t, std::vector<uint32_t>> outputs;
  std::unordered_map<uint64_t, engine::EngineFinishReason> reasons;
  std::unordered_map<uint64_t, std::string> failureMessages;
  std::unordered_map<uint64_t, engine::LaneOutcome> failureOutcomes;
};

template <typename Pred>
void pumpEngineUntil(engine::Engine &eng, engine::KvPageTier *tier, Pred &&done, const std::string &what,
                     double timeoutMs = 60000.0) {
  const auto t0 = std::chrono::steady_clock::now();
  while (!done()) {
    if (tier) tier->poll();
    const double nowMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static_cast<void>(eng.tick(nowMs));
    if (nowMs > timeoutMs) throw std::runtime_error("engine timeout waiting for: " + what);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// Drives a Turn-1 prefill through standard public Engine::tick() + KvPageTier::poll() (ZERO direct
// cache.pollTransfers() calls): Engine schedules background SlotFile write-throughs asynchronously on completed prefix
// pages while the request remains live, so holding Turn 1 open briefly at an unfulfilled ConstraintMode::TokenMask
// initial mask lets Cache's own internal transfer-completion path finish persisting all prefix pages while
// !eng.commandInFlight(), then releases Turn 1 cleanly to idle. Turn 2 in Test 10c runs through normal unpaused
// completion and Engine teardown.
void runEngineTurn1AndDrainWrites(engine::Engine &eng, engine::KvPageTier &tier, engine::Cache &cache,
                                  SimpleEngineEvents &ev, uint64_t reqId, const std::vector<uint32_t> &prompt,
                                  uint32_t vocab, uint32_t minWriteThroughPages, const std::string &what) {
  const uint32_t beforeDone = ev.completedCount + ev.failedCount;
  eng.submit(engine::EngineRequest{.id = reqId,
                                   .prompt = prompt,
                                   .maxNewTokens = 1u,
                                   .constraint = ConstraintMode::TokenMask,
                                   .deadlineMilliseconds = 1e9,
                                   .flags = RequestIgnoreEndOfSequence});
  pumpEngineUntil(
      eng, &tier,
      [&] {
        if (ev.failedCount > 0u) return true;
        const bool masked =
            std::ranges::any_of(ev.maskRequests, [&](const ModelMaskRequest &m) { return m.requestId == reqId; });
        return masked && !eng.commandInFlight() && cache.spillSnapshot().writeThroughPages >= minWriteThroughPages &&
               cache.writesInFlight() == 0u && cache.transfersInFlight() == 0u;
      },
      what + " write-through");
  require(ev.failedCount == 0u,
          what + " failed: " + (ev.failureMessages.empty() ? "unknown" : ev.failureMessages.begin()->second));
  const std::vector<uint32_t> allMask((vocab + 31u) / 32u, std::numeric_limits<uint32_t>::max());
  eng.provideMask(reqId, allMask, {});
  pumpEngineUntil(
      eng, &tier,
      [&] {
        return ev.completedCount + ev.failedCount >= beforeDone + 1u && eng.idle() && !eng.commandInFlight() &&
               cache.writesInFlight() == 0u && cache.transfersInFlight() == 0u;
      },
      what + " finish");
  require(ev.completedCount == beforeDone + 1u && ev.failedCount == 0u, what + " did not complete cleanly");
}

// Test 8: Full-Engine multi-turn second-chunk prefill & competitive M > K_far (> 4,224 tokens) RAM-vs-SSD 0.0
// bit-identical replay (INT8 & BF16, B=16 K_far=128 & B=32 K_far=64), plus 52-layer g in [0..12] global-ordinal check.
void testFullEngineMultiTurnSpillReplayCompetitive(metal::MetalBackend &backend) {
  // 8a. Verify full 52-layer MuseGlimmerLayout (39 sliding + 13 global NoPE layers, g in [0..12]) global-ordinal
  // indexOffset, SlotFormat Base/Window separation, and KvPageSources layout.
  {
    const model::MuseGlimmerLayout full52;
    require(full52.layers == 52u, "MuseGlimmerLayout default layers != 52");
    uint32_t slidingCount = 0u, globalCount = 0u;
    for (uint32_t l = 0; l < full52.layers; ++l) {
      if ((full52.slidingLayers >> l) & 1ull) ++slidingCount;
      else ++globalCount;
    }
    require(slidingCount == 39u && globalCount == 13u, "MuseGlimmer 52-layer split is not 39 sliding + 13 global");
    for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
      for (const uint32_t boxTokens : {16u, 32u}) {
        const kv::Layout layout52{.attentionLayers = 52u,
                                  .kvHeads = kKvHeads,
                                  .headDimension = kHeadDim,
                                  .format = fmt,
                                  .indexDimension = 0,
                                  .valuesTokenMajor = true,
                                  .windowTokens = 2047u,
                                  .windowedLayers = full52.slidingLayers,
                                  .reads = kv::Reads::SelectedBlocks,
                                  .indexKind = kv::IndexKind::DcBox,
                                  .indexBoxTokens = boxTokens};
        require(layout52.indexLayers() == 13u, "52-layer MuseGlimmer indexLayers != 13");
        const kv::SlotFormat sf(layout52);
        require(sf.payloadBytes(kv::Component::Base) > 0 && sf.payloadBytes(kv::Component::Window) > 0,
                "52-layer MuseGlimmer SlotFormat missing Base or Window payload");
        engine::MemoryGovernor gov52(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                     engine::queryHostMemory, 0);
        test::ClaimScope claim52(gov52, engine::ClaimClass::Floor);
        const uint32_t extPages = layout52.extentAlignmentPages();
        kv::PageStorage ps52(backend, gov52.allocationAdmission(), layout52, 2 * extPages, extPages);
        require(static_cast<bool>(ps52.allocateExtent(0, kv::PageForm::Index)), "52-layer Index extent failed");
        for (uint32_t g = 0; g < 13u; ++g) {
          require(ps52.indexOffset(g) == g * ps52.indexLayerBytes(),
                  "52-layer global ordinal g=" + std::to_string(g) + " indexOffset mismatch");
        }
      }
    }
  }

  // 8b. Full Engine multi-turn second-chunk prefill at densePages = 64 (P = 160 pages = 5,120 tokens -> M > K_far
  // competitive far-box pruning!):
  // Turn 1: 4,993 tokens (156*32 + 1 -> publishes 156 full blocks [0..155] -> 28 middle pages [64..91] spill to
  // PageForm::Index on SlotFile via normal Engine::tick() without direct cache.pollTransfers()!).
  // Flush KvBlockCache completely, then Turn 2: extends prefix to 5,120 tokens (160 pages -> M = 188 > K_far = 128
  // for B=16, M = 94 > K_far = 64 for B=32!) -> second prefill chunk reads via KvHistoryStream and multi-step decode
  // reads cold spilled blocks via KvBlockCache -> 0.0 bit-identical full-vocab FP32 logits!
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true});
  constexpr uint32_t kTurn1Tokens = 4993u; // 156 full pages + 1 token -> 28 spilled middle pages [64..91]
  constexpr uint32_t kTurn2Tokens = 5120u; // 160 pages (P = 160) -> M = 188 > 128 (B=16), M = 94 > 64 (B=32)
  std::vector<uint32_t> prompt2(kTurn2Tokens);
  for (uint32_t i = 0; i < kTurn2Tokens; ++i) prompt2[i] = 1 + (i * 29 + 11) % 240;
  std::vector<uint32_t> prompt1(prompt2.begin(), prompt2.begin() + kTurn1Tokens);

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    for (const uint32_t boxTokens : {16u, 32u}) {
      const uint32_t kFar = boxTokens == 16u ? 128u : 64u; // K_far * B = 2,048 -> 2,112 + 2,048 = 4,160 < 4,608!
      const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, boxTokens, kFar);
      model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);
      const kv::Layout layout = loaded.targetKvLayout(fmt);
      const kv::SlotFormat slotFormat(layout);
      const uint32_t extentPages = layout.extentAlignmentPages();

      // Step A: RAM-resident DC-Box R=0 Engine reference (all pages Full, zero spill).
      std::vector<uint32_t> ramTokens;
      std::vector<std::vector<float>> ramCapturedLogits;
      {
        engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                        engine::queryHostMemory, 0);
        test::ClaimScope claim(governor, engine::ClaimClass::Floor);
        ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
        // 4,608 tokens = 144 global pages + 64 window pages + extent alignment headroom -> 512 pages.
        const uint32_t totalPages = ((512u + extentPages - 1u) / extentPages) * extentPages;
        kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, totalPages, extentPages);
        engine::KvPool kvPool(kvPages, totalPages);
        engine::Cache cache(kvPool, nullptr, nullptr, {},
                            engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
        model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                       loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
        model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
        ctx.lanes = 1;
        ctx.verifyRows = model::VerifyRows::All;
        model::Runtime executor(ctx);
        model::RuntimeInstrumentation::captureTargetLogits(executor, true);
        model::RuntimeInstrumentation::forceStepRows(executor, 1u);

        engine::EngineConfig cfg;
        cfg.maxContext = 8192;
        cfg.vocabularySize = synth.baseLayout.vocabularySize;
        cfg.governor = &governor;
        SimpleEngineEvents events;
        engine::Engine eng(cfg, cache, executor, events);

        // Run identical Turn 1 (4,993 tok) -> Turn 2 (5,120 tok) on RAM-only Engine so Turn 2 chunk geometry
        // ([4992..5120) = 128 rows) matches SSD Turn 2 identically across all 4 output commands!
        eng.submit(engine::EngineRequest{.id = 1, .prompt = prompt1, .maxNewTokens = 1,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, nullptr, [&] { return events.completedCount + events.failedCount >= 1u && eng.idle(); },
            "RAM Turn 1 Engine");
        require(events.completedCount == 1u && events.failedCount == 0u, "RAM Turn 1 failed");
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(executor));

        // Turn 2: S=1 competitive M>K_far (4,608 tok).
        eng.submit(engine::EngineRequest{.id = 2, .prompt = prompt2, .maxNewTokens = 4,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, nullptr, [&] { return events.completedCount + events.failedCount >= 2u && eng.idle(); },
            "RAM Turn 2 Engine");
        require(events.completedCount == 2u && events.failedCount == 0u,
                "RAM Engine reference failed: " +
                    (events.failureMessages.empty() ? "unknown" : events.failureMessages.begin()->second));
        require(events.starts.at(2) >= kTurn1Tokens - 32u && events.starts.at(2) < kTurn2Tokens,
                "RAM Turn 2 did not reuse Turn 1 prefix");
        ramTokens = events.outputs.at(2);
        ramCapturedLogits.clear();
        const auto ramHist = model::RuntimeInstrumentation::takeTargetLogitHistory(executor);
        for (const auto &cmd : ramHist) {
          require(cmd.size() == 1u && cmd[0].size() == synth.baseLayout.vocabularySize,
                  "RAM reference captured empty or wrong-sized full-vocab logits");
          ramCapturedLogits.push_back(cmd[0]);
        }
        require(ramTokens.size() == 4u && ramCapturedLogits.size() == 4u,
                "RAM reference did not capture all 4 output commands: got " +
                    std::to_string(ramCapturedLogits.size()));
      }

      // Build deterministic S=4 ragged verify tree (3 accepted chain rows + 1 rejected sibling) from ramTokens!
      const uint32_t rejectedTok = (ramTokens[1] % 235u) + 1u == ramTokens[1] ? 236u : (ramTokens[1] % 235u) + 1u;
      const std::vector<SplashTreeRow> tree4{
          {.ancestors = 0b0001u, .parent = 0u, .depth = 0u},
          {.ancestors = 0b0011u, .parent = 0u, .depth = 1u},
          {.ancestors = 0b0111u, .parent = 1u, .depth = 2u},
          {.ancestors = 0b1001u, .parent = 0u, .depth = 1u},
      };
      const std::vector<uint32_t> tree4Tokens{ramTokens[0], ramTokens[1], ramTokens[2], rejectedTok};

      // Step A2: RAM-resident S=4 multi-row verify-tree competitive M>K_far Engine reference.
      auto runTurn2ForcedS4 = [&](engine::Engine &e, engine::KvPageTier *t, SimpleEngineEvents &ev, uint64_t reqId) {
        const uint32_t before = ev.completedCount + ev.failedCount;
        const uint32_t mWords = (synth.baseLayout.vocabularySize + 31u) / 32u;
        const auto singleMask = [&](uint32_t tok) {
          std::vector<uint32_t> m(mWords, 0u);
          m[tok / 32u] = 1u << (tok % 32u);
          return m;
        };
        const auto appendRow = [&](std::vector<uint32_t> &dst, std::optional<uint32_t> tok) {
          const size_t base = dst.size();
          dst.resize(base + mWords, tok ? 0u : std::numeric_limits<uint32_t>::max());
          if (tok) dst[base + (*tok / 32u)] = 1u << (*tok % 32u);
        };
        e.submit(engine::EngineRequest{.id = reqId,
                                       .prompt = prompt2,
                                       .maxNewTokens = 4,
                                       .constraint = ConstraintMode::TokenMask,
                                       .deadlineMilliseconds = 1e9,
                                       .flags = RequestIgnoreEndOfSequence});
        size_t handledMasks = ev.maskRequests.size();
        bool sentInit = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (!(ev.completedCount + ev.failedCount >= before + 1u && e.idle())) {
          if (t) t->poll();
          const double nowMs =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          static_cast<void>(e.tick(nowMs));
          while (handledMasks < ev.maskRequests.size()) {
            const auto &mr = ev.maskRequests[handledMasks++];
            if (mr.requestId != reqId) continue;
            if (!sentInit) {
              sentInit = true;
              e.provideMask(reqId, singleMask(ramTokens[0]), {});
            } else {
              std::vector<uint32_t> vm;
              vm.reserve(5u * mWords);
              appendRow(vm, ramTokens[0]); // anchor
              appendRow(vm, ramTokens[1]); // row 0 -> accepts row 1
              appendRow(vm, ramTokens[2]); // row 1 -> accepts row 2
              appendRow(vm, ramTokens[3]); // row 2 -> emits 4th token
              appendRow(vm, std::nullopt); // row 3 (rejected sibling)
              e.provideMask(reqId, vm, {});
            }
          }
          if (nowMs > 60000.0) throw std::runtime_error("engine timeout waiting for: S4 Turn 2");
          std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
      };

      std::vector<uint32_t> ramS4Tokens;
      std::vector<std::vector<float>> ramS4Logits;
      {
        engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                        engine::queryHostMemory, 0);
        test::ClaimScope claim(governor, engine::ClaimClass::Floor);
        ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
        const uint32_t totalPages = ((512u + extentPages - 1u) / extentPages) * extentPages;
        kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, totalPages, extentPages);
        engine::KvPool kvPool(kvPages, totalPages);
        engine::Cache cache(kvPool, nullptr, nullptr, {},
                            engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
        model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                       loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
        model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
        ctx.lanes = 1;
        ctx.verifyRows = model::VerifyRows::All;
        model::Runtime executor(ctx);
        model::RuntimeInstrumentation::captureTargetLogits(executor, true);
        model::RuntimeInstrumentation::forceStepRows(executor, 1u);

        engine::EngineConfig cfg;
        cfg.maxContext = 8192;
        cfg.vocabularySize = synth.baseLayout.vocabularySize;
        cfg.governor = &governor;
        SimpleEngineEvents events;
        engine::Engine eng(cfg, cache, executor, events);
        eng.submit(engine::EngineRequest{.id = 1, .prompt = prompt1, .maxNewTokens = 1,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, nullptr, [&] { return events.completedCount + events.failedCount >= 1u && eng.idle(); },
            "RAM S4 Turn 1");
        require(events.completedCount == 1u && events.failedCount == 0u, "RAM S4 Turn 1 failed");
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(executor));

        model::RuntimeInstrumentation::forceStepRows(executor, 4u);
        model::RuntimeInstrumentation::replaceVerifyTree(executor, 2, tree4, tree4Tokens);
        runTurn2ForcedS4(eng, nullptr, events, 2);
        require(events.completedCount == 2u && events.failedCount == 0u, "RAM S4 Turn 2 failed");
        require(model::RuntimeInstrumentation::lastRetainedRows(executor, 0) == 0b0111u,
                "RAM S4 Turn 2 did not accept exact 3-row chain 0b0111");
        ramS4Tokens = events.outputs.at(2);
        const auto hist = model::RuntimeInstrumentation::takeTargetLogitHistory(executor);
        require(hist.size() == 2u && hist[0].size() == 1u && hist[1].size() == 1u &&
                    hist[0][0].size() == synth.baseLayout.vocabularySize &&
                    hist[1][0].size() == 4u * synth.baseLayout.vocabularySize,
                "RAM S4 Turn 2 did not capture prefill + full 4-row verify-tree logits");
        ramS4Logits = {hist[0][0], hist[1][0]};
      }

      // Step B: SSD-spilled DC-Box R=0 Engine multi-turn run (Turn 1 prefills & spills -> flush KvBlockCache ->
      // Turn 2 S=1 competitive M>K_far replay -> flush KvBlockCache -> Turn 3 S=4 verify-tree competitive M>K_far!).
      {
        engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                        engine::queryHostMemory, 0);
        test::ClaimScope claim(governor, engine::ClaimClass::Floor);
        ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

        const uint32_t fullExtents = (512u + extentPages - 1u) / extentPages;
        const uint32_t totalPages = (fullExtents + 8u) * extentPages;
        kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, totalPages, extentPages);
        engine::KvPool kvPool(kvPages, fullExtents * extentPages);
        auto budget = std::make_shared<model::DiskBudget>(uint64_t{256} << 20);
        auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
        auto baseFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
        auto winFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
        engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);

        const uint32_t densePages = kDcBoxDensePages; // 64 dense prefix pages = 2,048 tokens
        const uint32_t spillWindow = layout.windowPages(); // 64 hot pages = 2,048 hot tokens
        engine::Cache cache(kvPool, &kvTier, budget, engine::CacheSpillPolicy{densePages, spillWindow, true},
                            engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
        require(static_cast<bool>(kvPool.fillRunway(kv::PageForm::Index)), "Engine spill Index runway failed");

        model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                       loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
        model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                       {.shape = *dcDesc.capabilities.sparseKv,
                                        .targetBytes = uint64_t{8} << 20,
                                        .readers = readers,
                                        .format = slotFormat,
                                        .lanes = 1});
        model::KvHistoryStream historyStream(backend, governor.allocationAdmission(), layout, extentPages, readers,
                                             slotFormat, 1);

        model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
        ctx.blockCache = &blockCache;
        ctx.historyStream = &historyStream;
        ctx.lanes = 1;
        ctx.verifyRows = model::VerifyRows::All;
        model::Runtime executor(ctx);
        model::RuntimeInstrumentation::captureTargetLogits(executor, true);
        model::RuntimeInstrumentation::forceStepRows(executor, 1u);

        engine::EngineConfig cfg;
        cfg.maxContext = 8192;
        cfg.vocabularySize = synth.baseLayout.vocabularySize;
        cfg.governor = &governor;
        cfg.spill = {.capable = true,
                     .always = true,
                     .denseTokens = densePages * kv::kPageTokens,
                     .geometry = {.fullPageBytes = kvPages.extentBytes(kv::PageForm::Full) / extentPages,
                                  .indexPageBytes = kvPages.extentBytes(kv::PageForm::Index) / extentPages,
                                  .slotBytes = slotFormat.payloadBytes(kv::Component::Base),
                                  .residentTokens = kDcBoxDenseTokens,
                                  .densePages = densePages,
                                  .windowPages = spillWindow,
                                  .groupPages = 16}};
        SimpleEngineEvents events;
        engine::Engine eng(cfg, cache, executor, events);

        // Turn 1: 4,993 tokens -> prefills through Engine, drains all 156 write-through pages purely via
        // Engine::tick() + kvTier.poll() (ZERO direct cache.pollTransfers()), then spills [64..91] to PageForm::Index!
        runEngineTurn1AndDrainWrites(eng, kvTier, cache, events, 10, prompt1, synth.baseLayout.vocabularySize, 156u,
                                     "Turn 1 Engine spill");
        require(eng.idle() && !eng.commandInFlight(), "Turn 1 Engine not idle before spillWritten");
        require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "Turn 1 spillWritten failed");
        const uint32_t indexPagesAfterT1 = cache.spillSnapshot().spilledPages;
        require(indexPagesAfterT1 >= 24u,
                "Turn 1 did not spill enough global pages to PageForm::Index: count=" +
                    std::to_string(indexPagesAfterT1));

        // Flush KvBlockCache completely so Turn 2 decode MUST perform cold SSD reads from SlotFile!
        while (blockCache.releaseAboveFloor() > 0) {}
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(executor));
        const model::KvHistoryStreamStats streamBefore = historyStream.stats();
        const model::KvBlockCacheStats blockBefore = blockCache.stats();

        // Turn 2: extend prefix by 128 tokens (4,608 total -> M = 156 > 128 for B=16, M = 78 > 64 for B=32!).
        eng.submit(engine::EngineRequest{.id = 20, .prompt = prompt2, .maxNewTokens = 4,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, &kvTier, [&] { return events.completedCount + events.failedCount >= 2u && eng.idle(); },
            "Turn 2 Engine second-chunk prefill + decode");
        require(events.completedCount == 2u && events.failedCount == 0u,
                "Turn 2 failed: " + (events.failureMessages.empty() ? "" : events.failureMessages.begin()->second));
        require(events.starts.at(20) >= kTurn1Tokens - 32u && events.starts.at(20) < kTurn2Tokens,
                "Turn 2 did not reuse Turn 1 prefix: matched=" + std::to_string(events.starts.at(20)));

        const model::KvHistoryStreamStats streamAfter = historyStream.stats();
        const model::KvBlockCacheStats blockAfter = blockCache.stats();
        const uint64_t streamPagesDelta = streamAfter.pages - streamBefore.pages;
        const uint64_t streamBytesDelta = streamAfter.bytes - streamBefore.bytes;
        const uint64_t blockReadDelta = blockAfter.read.count - blockBefore.read.count;
        const uint64_t blockMissDelta = blockAfter.reads.misses - blockBefore.reads.misses;
        const uint64_t blockBytesDelta = blockAfter.reads.readBytes - blockBefore.reads.readBytes;
        require(streamPagesDelta > 0 && streamBytesDelta > 0,
                "Turn 2 second prefill chunk did not record positive KvHistoryStream read deltas");
        require(blockReadDelta > 0 && blockMissDelta > 0 && blockBytesDelta > 0,
                "Turn 2 decode after KvBlockCache flush did not record positive kv_spill.block_cache.read & read_bytes "
                "deltas");

        const auto &ssdTokens = events.outputs.at(20);
        const auto ssdHist = model::RuntimeInstrumentation::takeTargetLogitHistory(executor);
        require(ssdTokens == ramTokens, "Turn 2 SSD DC-Box R=0 generated tokens diverged from RAM reference");
        require(ssdHist.size() == 4u && ssdHist.size() == ramCapturedLogits.size(),
                "Turn 2 SSD captured logit command count differed from 4: got " + std::to_string(ssdHist.size()));
        for (size_t step = 0; step < ramCapturedLogits.size(); ++step) {
          require(ssdHist[step].size() == 1u && ssdHist[step][0].size() == ramCapturedLogits[step].size(),
                  "Turn 2 logit vector size mismatch at step " + std::to_string(step));
          for (size_t i = 0; i < ramCapturedLogits[step].size(); ++i)
            require(ssdHist[step][0][i] == ramCapturedLogits[step][i],
                    "Turn 2 SSD vs RAM DC-Box R=0 full-vocab FP32 logits differed at step " + std::to_string(step) +
                        " idx " + std::to_string(i));
        }

        // Step B2: Separate SSD-spilled Engine run executing S=4 multi-row verify-tree competitive M>K_far decode
        // over cold spilled PageForm::Index pages (after KvBlockCache flush), verifying 0.0 bit-identical FP32 logits
        // across prefill AND all 4 rows of the verify-tree decode step!
        uint64_t s4BlockReadDelta = 0, s4BlockMissDelta = 0, s4BlockBytesDelta = 0;
        {
          engine::MemoryGovernor govS4(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                       engine::queryHostMemory, 0);
          test::ClaimScope claimS4(govS4, engine::ClaimClass::Floor);
          kv::PageStorage kvS4(backend, govS4.allocationAdmission(), layout, totalPages, extentPages);
          engine::KvPool poolS4(kvS4, fullExtents * extentPages);
          auto budgetS4 = std::make_shared<model::DiskBudget>(uint64_t{256} << 20);
          auto readersS4 = std::make_shared<model::SsdReaders>(model::kSsdReaders);
          auto baseS4 = std::make_shared<model::SlotFile>(
              model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budgetS4,
              model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
          auto winS4 = std::make_shared<model::SlotFile>(
              model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budgetS4,
              model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
          engine::KvPageTier tierS4(kvS4, slotFormat, {baseS4, winS4}, readersS4);
          engine::Cache cacheS4(poolS4, &tierS4, budgetS4, engine::CacheSpillPolicy{densePages, spillWindow, true},
                                engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
          require(static_cast<bool>(poolS4.fillRunway(kv::PageForm::Index)), "S4 spill Index runway failed");
          model::QwenStateStorage statesS4(backend, govS4.allocationAdmission(),
                                           loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
          model::KvBlockCache bcS4(backend, govS4.allocationAdmission(), layout, extentPages,
                                   {.shape = *dcDesc.capabilities.sparseKv,
                                    .targetBytes = uint64_t{8} << 20,
                                    .readers = readersS4,
                                    .format = slotFormat,
                                    .lanes = 1});
          model::KvHistoryStream hsS4(backend, govS4.allocationAdmission(), layout, extentPages, readersS4, slotFormat,
                                      1);
          model::RuntimeContext ctxS4{backend, loaded, kvS4, statesS4, operators};
          ctxS4.blockCache = &bcS4;
          ctxS4.historyStream = &hsS4;
          ctxS4.lanes = 1;
          ctxS4.verifyRows = model::VerifyRows::All;
          model::Runtime execS4(ctxS4);
          model::RuntimeInstrumentation::captureTargetLogits(execS4, true);
          model::RuntimeInstrumentation::forceStepRows(execS4, 1u);
          engine::EngineConfig cfgS4 = cfg;
          cfgS4.governor = &govS4;
          SimpleEngineEvents evS4;
          engine::Engine engS4(cfgS4, cacheS4, execS4, evS4);
          runEngineTurn1AndDrainWrites(engS4, tierS4, cacheS4, evS4, 10, prompt1, synth.baseLayout.vocabularySize,
                                       156u, "SSD S4 Turn 1");
          require(engS4.idle() && !engS4.commandInFlight(), "SSD S4 Engine not idle before spillWritten");
          require(cacheS4.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "SSD S4 spillWritten failed");
          require(cacheS4.spillSnapshot().spilledPages >= 24u, "SSD S4 did not spill M>0 pages to PageForm::Index");
          while (bcS4.releaseAboveFloor() > 0) {}
          static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(execS4));
          const model::KvBlockCacheStats bcBefore = bcS4.stats();

          model::RuntimeInstrumentation::forceStepRows(execS4, 4u);
          model::RuntimeInstrumentation::replaceVerifyTree(execS4, 20, tree4, tree4Tokens);
          runTurn2ForcedS4(engS4, &tierS4, evS4, 20);
          require(evS4.completedCount == 2u && evS4.failedCount == 0u, "SSD S4 Turn 2 failed");
          require(model::RuntimeInstrumentation::lastRetainedRows(execS4, 0) == 0b0111u,
                  "SSD S4 Turn 2 retained rows mismatch");
          const model::KvBlockCacheStats bcAfter = bcS4.stats();
          s4BlockReadDelta = bcAfter.read.count - bcBefore.read.count;
          s4BlockMissDelta = bcAfter.reads.misses - bcBefore.reads.misses;
          s4BlockBytesDelta = bcAfter.reads.readBytes - bcBefore.reads.readBytes;
          require(s4BlockReadDelta > 0 && s4BlockMissDelta > 0 && s4BlockBytesDelta > 0,
                  "SSD S4 verify-tree decode did not record positive cold KvBlockCache read deltas");
          require(evS4.outputs.at(20) == ramS4Tokens, "SSD S4 output tokens diverged from RAM S4");
          const auto ssdS4Hist = model::RuntimeInstrumentation::takeTargetLogitHistory(execS4);
          require(ssdS4Hist.size() == 2u && ssdS4Hist[0][0] == ramS4Logits[0] && ssdS4Hist[1][0] == ramS4Logits[1],
                  "SSD S4 multi-row verify-tree competitive M>K_far logits differed from RAM S4");
        }

        const uint32_t mFar = kTurn2Tokens / boxTokens - (64u / boxTokens) - (2048u / boxTokens);
        std::cout << "  Engine Turn-2 replay (" << kv::formatName(fmt) << " B=" << boxTokens
                  << " M=" << mFar << ">K_far=" << kFar << " indexPages=" << indexPagesAfterT1
                  << "): S=1 streamPages=" << streamPagesDelta << " (" << streamBytesDelta
                  << " B), blockCache.read=" << blockReadDelta << " misses=" << blockMissDelta
                  << " (" << blockBytesDelta << " B), maxLogitDiff=0.0 (4 cmds)"
                  << " | S=4 verify-tree: blockCache.read=" << s4BlockReadDelta
                  << " misses=" << s4BlockMissDelta << " (" << s4BlockBytesDelta
                  << " B), retained=0b0111, maxLogitDiff=0.0 (all 4 rows)\n";
      }
    }
  }
  std::cout << "muse_dcbox_spill_test: full Engine multi-turn second-chunk prefill & competitive M>K_far (S=1 & S=4) "
               "replay PASS\n";
}

// Test 8c: Live Metal Engine/Runtime execution under DcBoxMode::All at near-32K context (30,784 tokens = 962 pages:
// 64 Full prefix + 832 spilled PageForm::Index pages + 64 Full window = 1,664 B=16 / 832 B=32 far boxes = 6,656
// located 4-token blocks across the 8,208-stride 32K list and 69,631-usable-slot KvBlockCache at E=512) for BOTH
// alignedGlobalQk = false (independent heads) and alignedGlobalQk = true! Note: the strict 1e-3 / 1e-6 single/low-split
// aligned-head retrieval-peak bound is scoped to Test 3 at 4,608 tokens; near-32K multi-split All-Selected asserts
// vsRamAll == 0.0 bit-identical FP32 and vsFlagsOff <= 0.045f / 2.5e-5.
void testLiveMetal32kAllSelectedSpilled(metal::MetalBackend &backend) {
  constexpr uint32_t kTurn1Tokens = 30721u; // 960 full pages + 1 -> 64 dense + 832 spilled Index + 64 window
  constexpr uint32_t kTurn2Tokens = 30784u; // 962 pages -> streams + cold-reads all 832 spilled Index pages!
  std::vector<uint32_t> prompt2(kTurn2Tokens);
  for (uint32_t i = 0; i < kTurn2Tokens; ++i) prompt2[i] = 1 + (i * 23 + 7) % 240;
  std::vector<uint32_t> prompt1(prompt2.begin(), prompt2.begin() + kTurn1Tokens);

  for (const bool alignedQk : {false, true}) @autoreleasepool {
    SyntheticMuseModel synth(
        SyntheticMuseOptions{.normalizedQ4K = true, .alignedGlobalQk = alignedQk, .outputNormScale = 40.0F});
    for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) @autoreleasepool {
    // Reference Flags-Off RAM Engine run for Turn 2 logits.
    model::LoadedModel denseLoaded = model::loadModel(backend, synth.root, synth.baseDescriptor);
    const kv::Layout denseLayout = denseLoaded.targetKvLayout(fmt);
    std::vector<uint32_t> denseTokens;
    std::vector<std::vector<float>> denseLogits;
    {
      engine::MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                 engine::queryHostMemory, 0);
      test::ClaimScope claim(gov, engine::ClaimClass::Floor);
      ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
      const uint32_t ext = denseLayout.extentAlignmentPages();
      const uint32_t totalPages = ((1536u + ext - 1u) / ext) * ext;
      kv::PageStorage kvPages(backend, gov.allocationAdmission(), denseLayout, totalPages, ext);
      engine::KvPool pool(kvPages, totalPages);
      engine::Cache cache(pool, nullptr, nullptr, {},
                          engine::CacheWindowPolicy{denseLayout.windowPages(), denseLayout.windowUnitPages()});
      model::QwenStateStorage states(backend, gov.allocationAdmission(),
                                     denseLoaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::RuntimeContext ctx{backend, denseLoaded, kvPages, states, operators};
      ctx.lanes = 1;
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime exec(ctx);
      model::RuntimeInstrumentation::captureTargetLogits(exec, true);
      model::RuntimeInstrumentation::forceStepRows(exec, 1u);
      engine::EngineConfig cfg;
      cfg.maxContext = 32'768u;
      cfg.vocabularySize = synth.baseLayout.vocabularySize;
      cfg.governor = &gov;
      SimpleEngineEvents ev;
      engine::Engine eng(cfg, cache, exec, ev);
      eng.submit(engine::EngineRequest{.id = 1, .prompt = prompt1, .maxNewTokens = 1,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      pumpEngineUntil(eng, nullptr, [&] { return ev.completedCount + ev.failedCount >= 1u && eng.idle(); },
                      "32K dense Turn 1");
      require(ev.completedCount == 1u && ev.failedCount == 0u,
              "32K dense Turn 1 failed: " + (ev.failureMessages.empty() ? "" : ev.failureMessages.begin()->second));
      static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(exec));
      eng.submit(engine::EngineRequest{.id = 2, .prompt = prompt2, .maxNewTokens = 3,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      pumpEngineUntil(eng, nullptr, [&] { return ev.completedCount + ev.failedCount >= 2u && eng.idle(); },
                      "32K dense Turn 2");
      require(ev.completedCount == 2u && ev.failedCount == 0u,
              "32K dense reference failed: " + (ev.failureMessages.empty() ? "" : ev.failureMessages.begin()->second));
      denseTokens = ev.outputs.at(2);
      for (const auto &cmd : model::RuntimeInstrumentation::takeTargetLogitHistory(exec)) denseLogits.push_back(cmd[0]);
      require(denseLogits.size() == 3u, "32K dense reference expected 3 logit captures");
    }

    for (const uint32_t boxTokens : {16u, 32u}) @autoreleasepool {
      const model::ModelDescriptor desc32k =
          model::withDcBox(synth.baseDescriptor, boxTokens, 0u, kv::DcBoxMode::All, 32'768u);
      require(desc32k.capabilities.sparseKv->listStride() == 8208u, "32K All-Selected listStride != 8208");
      model::LoadedModel loaded = model::loadModel(backend, synth.root, desc32k);
      const kv::Layout layout = loaded.targetKvLayout(fmt);
      const kv::SlotFormat slotFormat(layout);
      // Use E = 512 extent alignment so KvBlockCache allocates the exact 69,632-slot (69,631 usable) 32K floor!
      constexpr uint32_t kExtentPages = 512u;
      require(kExtentPages % layout.extentAlignmentPages() == 0u, "512 must align to layout extentAlignmentPages");

      engine::MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                 engine::queryHostMemory, 0);
      test::ClaimScope claim(gov, engine::ClaimClass::Floor);
      ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
      kv::PageStorage kvPages(backend, gov.allocationAdmission(), layout, 5u * kExtentPages, kExtentPages);
      engine::KvPool pool(kvPages, 3u * kExtentPages);
      auto budget = std::make_shared<model::DiskBudget>(uint64_t{1024} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
      engine::Cache cache(pool, &kvTier, budget,
                          engine::CacheSpillPolicy{kDcBoxDensePages, layout.windowPages(), true},
                          engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
      require(static_cast<bool>(pool.fillRunway(kv::PageForm::Index)), "32K Index runway failed");

      model::QwenStateStorage states(backend, gov.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::KvBlockCache blockCache(backend, gov.allocationAdmission(), layout, kExtentPages,
                                     {.shape = *desc32k.capabilities.sparseKv,
                                      .targetBytes = uint64_t{512} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 1});
      model::KvHistoryStream historyStream(backend, gov.allocationAdmission(), layout, kExtentPages, readers,
                                           slotFormat, 1);

      model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
      ctx.blockCache = &blockCache;
      ctx.historyStream = &historyStream;
      ctx.lanes = 1;
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime exec(ctx);
      model::RuntimeInstrumentation::captureTargetLogits(exec, true);
      model::RuntimeInstrumentation::forceStepRows(exec, 1u);

      engine::EngineConfig cfg;
      cfg.maxContext = 32'768u;
      cfg.vocabularySize = synth.baseLayout.vocabularySize;
      cfg.governor = &gov;
      cfg.spill = {.capable = true,
                   .always = true,
                   .denseTokens = kDcBoxDenseTokens,
                   .geometry = {.fullPageBytes = kvPages.extentBytes(kv::PageForm::Full) / kExtentPages,
                                .indexPageBytes = kvPages.extentBytes(kv::PageForm::Index) / kExtentPages,
                                .slotBytes = slotFormat.payloadBytes(kv::Component::Base),
                                .residentTokens = kDcBoxDenseTokens,
                                .densePages = kDcBoxDensePages,
                                .windowPages = layout.windowPages(),
                                .groupPages = 16u}};
      SimpleEngineEvents ev;
      engine::Engine eng(cfg, cache, exec, ev);

      // Turn 1: prefill 30,721 tok (960 full pages), drain all 960 write-through SlotFile copies purely via
      // Engine::tick() + kvTier.poll() (ZERO direct cache.pollTransfers() calls!), then spill 832 middle pages!
      runEngineTurn1AndDrainWrites(eng, kvTier, cache, ev, 10, prompt1, synth.baseLayout.vocabularySize, 960u,
                                   "32K All-Selected Turn 1");
      require(eng.idle() && !eng.commandInFlight(), "32K All-Selected Engine not idle before spillWritten");
      require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "32K All-Selected spillWritten failed");
      const uint32_t spilledPages = cache.spillSnapshot().spilledPages;
      require(spilledPages >= 800u, "32K All-Selected Turn 1 did not spill >=800 far pages to PageForm::Index: got " +
                                        std::to_string(spilledPages));

      while (blockCache.releaseAboveFloor() > 0) {}
      static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(exec));
      const model::KvHistoryStreamStats hsBefore = historyStream.stats();
      const model::KvBlockCacheStats bcBefore = blockCache.stats();

      eng.submit(engine::EngineRequest{.id = 20, .prompt = prompt2, .maxNewTokens = 3,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      pumpEngineUntil(eng, &kvTier, [&] { return ev.completedCount + ev.failedCount >= 2u && eng.idle(); },
                      "32K All-Selected Turn 2");
      require(ev.completedCount == 2u && ev.failedCount == 0u, "32K All-Selected Turn 2 failed");
      require(blockCache.usableSlots() == 69631u,
              "32K All-Selected KvBlockCache usableSlots != 69631 (69,632 total - quarantine 0): got " +
                  std::to_string(blockCache.usableSlots()));

      const model::KvHistoryStreamStats hsAfter = historyStream.stats();
      const model::KvBlockCacheStats bcAfter = blockCache.stats();
      require(hsAfter.pages > hsBefore.pages && bcAfter.read.count > bcBefore.read.count &&
                  bcAfter.reads.misses > bcBefore.reads.misses && bcAfter.reads.readBytes > bcBefore.reads.readBytes,
              "32K All-Selected spilled Turn 2 did not record positive KvHistoryStream & KvBlockCache cold SSD reads");
      require(ev.outputs.at(20) == denseTokens, "32K All-Selected spilled tokens diverged from Flags-Off");

      // Also run matched RAM-resident 32K All-Selected Engine to verify exact 0.0 bit-identical RAM-vs-SSD parity
      // alongside Flags-Off dense parity!
      std::vector<std::vector<float>> ramAllLogits;
      {
        engine::MemoryGovernor rGov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                    engine::queryHostMemory, 0);
        test::ClaimScope rClaim(rGov, engine::ClaimClass::Floor);
        ops::ExecutionPlans rOps(backend.capabilities(), ops::Int8Activations::Off);
        kv::PageStorage rKv(backend, rGov.allocationAdmission(), layout, 3u * kExtentPages, kExtentPages);
        engine::KvPool rPool(rKv, 3u * kExtentPages);
        engine::Cache rCache(rPool, nullptr, nullptr, {},
                             engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
        model::QwenStateStorage rStates(backend, rGov.allocationAdmission(),
                                        loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
        model::RuntimeContext rCtx{backend, loaded, rKv, rStates, rOps};
        rCtx.lanes = 1;
        rCtx.verifyRows = model::VerifyRows::All;
        model::Runtime rExec(rCtx);
        model::RuntimeInstrumentation::captureTargetLogits(rExec, true);
        model::RuntimeInstrumentation::forceStepRows(rExec, 1u);
        engine::EngineConfig rCfg;
        rCfg.maxContext = 32'768u;
        rCfg.vocabularySize = synth.baseLayout.vocabularySize;
        rCfg.governor = &rGov;
        SimpleEngineEvents rEv;
        engine::Engine rEng(rCfg, rCache, rExec, rEv);
        rEng.submit(engine::EngineRequest{.id = 1, .prompt = prompt1, .maxNewTokens = 1,
                                          .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(rEng, nullptr, [&] { return rEv.completedCount + rEv.failedCount >= 1u && rEng.idle(); },
                        "32K RAM All-Selected Turn 1");
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(rExec));
        rEng.submit(engine::EngineRequest{.id = 2, .prompt = prompt2, .maxNewTokens = 3,
                                          .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(rEng, nullptr, [&] { return rEv.completedCount + rEv.failedCount >= 2u && rEng.idle(); },
                        "32K RAM All-Selected Turn 2");
        require(rEv.completedCount == 2u && rEv.failedCount == 0u, "32K RAM All-Selected reference failed");
        for (const auto &cmd : model::RuntimeInstrumentation::takeTargetLogitHistory(rExec))
          ramAllLogits.push_back(cmd[0]);
      }

      const auto allHist = model::RuntimeInstrumentation::takeTargetLogitHistory(exec);
      require(allHist.size() == denseLogits.size() && allHist.size() == ramAllLogits.size(),
              "32K All-Selected logit capture count mismatch");
      float maxDiff = 0.0f;
      double maxKl = 0.0;
      for (size_t s = 0; s < denseLogits.size(); ++s) {
        require(allHist[s][0] == ramAllLogits[s],
                "32K All-Selected spilled vs RAM Metal Engine was not 0.0 bit-identical at step " + std::to_string(s));
        for (size_t i = 0; i < denseLogits[s].size(); ++i)
          maxDiff = std::max(maxDiff, std::abs(denseLogits[s][i] - allHist[s][0][i]));
        maxKl = std::max(maxKl, klDivergence(denseLogits[s], allHist[s][0]));
      }
      require(maxDiff <= kAllSelectedIndependentMaxLogitDiff && maxKl <= kAllSelectedIndependentMaxKl,
              "32K All-Selected spilled Metal Engine diverged from Flags-Off: maxDiff=" + std::to_string(maxDiff) +
                  " maxKl=" + std::to_string(maxKl));
      const uint32_t spilledFarBoxes = (spilledPages * kPageTokens) / boxTokens;
      const uint32_t locatedSubBlocks = spilledPages * (kPageTokens / DCBOX_SUB_BLOCK_TOKENS);
      std::cout << "  Live Metal near-32K All-Selected spilled (alignQk=" << (alignedQk ? 1 : 0) << " "
                << kv::formatName(fmt) << " B=" << boxTokens << " tokens=" << kTurn2Tokens
                << " listStride=8208 usableSlots=" << blockCache.usableSlots() << " spilledPages=" << spilledPages
                << " farBoxes=" << spilledFarBoxes << " locatedSubBlocks=" << locatedSubBlocks
                << "): streamPages=" << (hsAfter.pages - hsBefore.pages)
                << " blockCache.read=" << (bcAfter.read.count - bcBefore.read.count) << " misses="
                << (bcAfter.reads.misses - bcBefore.reads.misses) << " ("
                << (bcAfter.reads.readBytes - bcBefore.reads.readBytes) << " B)"
                << " vsRamAll=0.0, vsFlagsOff maxDiff=" << maxDiff << " maxKL=" << maxKl << '\n';
    }
  }
  }
  std::cout << "muse_dcbox_spill_test: live Metal near-32K All-Selected (alignQk=0 & alignQk=1) PASS\n";
}

// Test 9: 2-lane DECODE GPU nonfinite fault readback driven through full engine::Engine (Engine::apply, zero manual
// cache.markInvalidTensorFault calls!). Prefill succeeds cleanly on both lanes; decode step 0 poisons ONLY Lane 1
// via token_embd[t1] = NaN -> Engine::apply fails ONLY Lane 1, blocks all KV/index/SlotFile/checkpoint publication
// on Lane 1, and completes + publishes Lane 0 with 0.0 bit-identical logits!
void testTwoLaneDecodeGpuNonfiniteFaultThroughEngine(metal::MetalBackend &backend) {
  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    // 1. Probe clean model to find two 31-token prompts (31 < 32 -> zero full blocks published in prefill!) whose
    //    sampled firstTokens satisfy t0 != t1 and neither prompt contains t1.
    std::vector<uint32_t> prompt0(31), prompt1(31);
    uint32_t t0 = 0, t1 = 0;
    {
      SyntheticMuseModel cleanSynth(SyntheticMuseOptions{.normalizedQ4K = true});
      const model::ModelDescriptor dcDesc = model::withDcBox(cleanSynth.baseDescriptor, 16, 4);
      model::LoadedModel loaded = model::loadModel(backend, cleanSynth.root, dcDesc);
      MuseDcBoxHarness probeHarness(backend, loaded, 2, 64, fmt);
      for (uint32_t i = 0; i < 31u; ++i) prompt0[i] = 1 + (i * 7 + 3) % 180;
      bool found = false;
      for (uint32_t salt = 1u; salt < 64u && !found; ++salt) {
        for (uint32_t i = 0; i < 31u; ++i) prompt1[i] = 1 + (i * (11 + salt) + salt * 13) % 180;
        const auto res = probeHarness.run({prompt0, prompt1});
        t0 = res[0].firstToken;
        t1 = res[1].firstToken;
        if (t0 != t1 && std::ranges::find(prompt0, t1) == prompt0.end() &&
            std::ranges::find(prompt1, t1) == prompt1.end()) {
          found = true;
        }
      }
      require(found, "could not find distinct decode firstTokens for 2-lane decode fault test");
    }

    // 2. Poison ONLY row t1 in token_embd.weight -> prefill is 100% finite on both lanes; decode step 0 embeds t1
    //    on Lane 1 and triggers GPU checked QKV nonfinite fault ONLY on Lane 1!
    SyntheticMuseModel poisonedSynth(SyntheticMuseOptions{.normalizedQ4K = true, .nanTokenId = t1});
    const model::ModelDescriptor dcDesc = model::withDcBox(poisonedSynth.baseDescriptor, 16, 4);
    model::LoadedModel loaded = model::loadModel(backend, poisonedSynth.root, dcDesc);
    const kv::Layout layout = loaded.targetKvLayout(fmt);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t extentPages = layout.extentAlignmentPages();

    // 3. Matched 2-lane healthy Engine reference ({prompt0, prompt0}, maxNewTokens=2) so prefill and decode step 0
    //    run the exact same 2-lane batch width -> exact 0.0 bit-identical full-vocabulary FP32 logits on Lane 0!
    std::vector<uint32_t> refTokens;
    std::vector<float> refLane0Logits;
    {
      engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                      engine::queryHostMemory, 0);
      test::ClaimScope claim(governor, engine::ClaimClass::Floor);
      ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
      kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, 16 * extentPages, extentPages);
      engine::KvPool kvPool(kvPages, 16 * extentPages);
      engine::Cache cache(kvPool, nullptr, nullptr, {},
                          engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
      model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
      ctx.lanes = 2;
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime executor(ctx);
      model::RuntimeInstrumentation::captureTargetLogits(executor, true);

      engine::EngineConfig cfg;
      cfg.maxContext = 1024;
      cfg.vocabularySize = poisonedSynth.baseLayout.vocabularySize;
      cfg.governor = &governor;
      SimpleEngineEvents events;
      engine::Engine eng(cfg, cache, executor, events);
      eng.submit(engine::EngineRequest{.id = 1, .prompt = prompt0, .maxNewTokens = 2,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      eng.submit(engine::EngineRequest{.id = 2, .prompt = prompt0, .maxNewTokens = 2,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      pumpEngineUntil(
          eng, nullptr, [&] { return events.completedCount + events.failedCount >= 2u && eng.idle(); },
          "matched 2-lane healthy decode reference");
      require(events.completedCount == 2u && events.failedCount == 0u,
              "matched 2-lane healthy decode reference failed: " +
                  (events.failureMessages.empty() ? "unknown" : events.failureMessages.begin()->second));
      refTokens = events.outputs.at(1);
      const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
      require(captured.size() == 2u, "matched 2-lane healthy reference missing Lane 0 decode logits");
      refLane0Logits = captured[0];
    }

    // 4. Co-scheduled 2-lane Engine with Spill enabled (ZERO manual cache.markInvalidTensorFault!).
    {
      engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                      engine::queryHostMemory, 0);
      test::ClaimScope claim(governor, engine::ClaimClass::Floor);
      ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
      kv::PageStorage kvPages(backend, governor.allocationAdmission(), layout, 16 * extentPages, extentPages);
      engine::KvPool kvPool(kvPages, 12 * extentPages);
      auto budget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
      engine::Cache cache(kvPool, &kvTier, budget, engine::CacheSpillPolicy{1, 2, true},
                          engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
      require(static_cast<bool>(kvPool.fillRunway(kv::PageForm::Index)), "2-lane decode fault Index runway failed");
      model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                     {.shape = *dcDesc.capabilities.sparseKv,
                                      .targetBytes = uint64_t{4} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 2});
      model::KvHistoryStream historyStream(backend, governor.allocationAdmission(), layout, extentPages, readers,
                                           slotFormat, 2);

      model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
      ctx.blockCache = &blockCache;
      ctx.historyStream = &historyStream;
      ctx.lanes = 2;
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime executor(ctx);
      model::RuntimeInstrumentation::captureTargetLogits(executor, true);

      engine::EngineConfig cfg;
      cfg.maxContext = 1024;
      cfg.vocabularySize = poisonedSynth.baseLayout.vocabularySize;
      cfg.governor = &governor;
      cfg.spill = {.capable = true,
                   .always = true,
                   .denseTokens = 32,
                   .geometry = {.fullPageBytes = kvPages.extentBytes(kv::PageForm::Full) / extentPages,
                                .indexPageBytes = kvPages.extentBytes(kv::PageForm::Index) / extentPages,
                                .slotBytes = slotFormat.payloadBytes(kv::Component::Base),
                                .residentTokens = 64,
                                .densePages = 1,
                                .windowPages = 2,
                                .groupPages = 4}};
      SimpleEngineEvents events;
      engine::Engine eng(cfg, cache, executor, events);

      eng.submit(engine::EngineRequest{.id = 501, .prompt = prompt0, .maxNewTokens = 2,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      eng.submit(engine::EngineRequest{.id = 502, .prompt = prompt1, .maxNewTokens = 2,
                                       .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
      pumpEngineUntil(
          eng, &kvTier, [&] { return events.completedCount + events.failedCount >= 2u && eng.idle(); },
          "2-lane decode GPU nonfinite fault through Engine");

      // Both lanes MUST have completed prefill cleanly (emitting firstToken t0 / t1), then ONLY Lane 1 (502) failed
      // in co-scheduled decode step 0 when embedding t1!
      require(events.startIds.size() == 2u && events.outputs.contains(501u) && events.outputs.contains(502u) &&
                  events.outputs.at(502u) == std::vector<uint32_t>{t1},
              "both lanes should have finished prefill cleanly and emitted t0/t1 before decode fault");
      require(events.completedCount == 1u && events.completedIds == std::vector<uint64_t>{501u},
              "healthy Lane 0 (501) did not complete cleanly");
      require(events.failedCount == 1u && events.failedIds == std::vector<uint64_t>{502u},
              "faulty Lane 1 (502) did not fail through Engine::apply");
      require(events.failureMessages.at(502).find("nonfinite") != std::string::npos ||
                  events.failureMessages.at(502).find("non-finite") != std::string::npos,
              "Lane 1 failure did not report nonfinite GPU fault: " + events.failureMessages.at(502));
      require(events.outputs.at(501) == refTokens,
              "healthy Lane 0 generated tokens diverged from solo reference");

      // Verify Lane 0 logits match solo reference cleanly and Lane 1 published ZERO blocks/checkpoints!
      std::vector<uint32_t> healthyProbe = prompt0;
      healthyProbe.insert(healthyProbe.end(), refTokens.begin(), refTokens.end());
      healthyProbe.push_back(1u);
      std::vector<uint32_t> faultyProbe = prompt1;
      faultyProbe.push_back(t1);
      faultyProbe.push_back(1u);
      pumpEngineUntil(
          eng, &kvTier,
          [&] {
            return eng.idle() && !eng.commandInFlight() && cache.writesInFlight() == 0u &&
                   cache.transfersInFlight() == 0u;
          },
          "Test 9 drain");
      require(cache.lookup(healthyProbe, {}).kvBoundary >= 32u,
              "healthy Lane 0 did not publish completed decode block into prefix cache");
      require(cache.lookup(faultyProbe, {}).kvBoundary == 0u,
              "faulty Lane 1 leaked decode block into prefix cache despite Engine::apply fault gate");
      require(cache.spillSnapshot().writeThroughPages == 1u,
              "expected exactly 1 SlotFile write-through page (Lane 0 only), got " +
                  std::to_string(cache.spillSnapshot().writeThroughPages));
      // Verify Lane 0's co-scheduled decode step 0 full-vocabulary FP32 logits are 0.0 bit-identical to the matched
      // 2-lane healthy Engine reference!
      const auto engLogits = model::RuntimeInstrumentation::takeTargetLogits(executor);
      require(engLogits.size() == 2u, "missing co-scheduled 2-lane decode logits");
      const auto &gotLane0 = engLogits[0];
      require(gotLane0.size() == refLane0Logits.size(), "decode logit size mismatch");
      for (size_t i = 0; i < refLane0Logits.size(); ++i)
        require(gotLane0[i] == refLane0Logits[i],
                "healthy Lane 0 decode logits diverged from matched 2-lane healthy Engine run at idx " +
                    std::to_string(i));
    }
  }
  std::cout << "muse_dcbox_spill_test: 2-lane decode GPU nonfinite fault through Engine::apply (INT8 & BF16) PASS\n";
}

// Exact per-token byte extractor using KvExtent.h ABI helpers for both Base (token-major / INT8 4x32 blocks)
// and Window (dim-major). layerSpans(page, attnLayer) returns [KEYS, KEY_SCALES, VALUES, VALUE_SCALES].
std::vector<std::byte> extractKvTokenBytes(const kv::PageStorage &pages, uint32_t physPage, uint32_t attnLayer,
                                           uint32_t tok, bool isBase) {
  const kv::Layout l = pages.layout();
  const bool isInt8 = l.format == kv::Format::Int8;
  const bool vTokenMajor = isBase && l.valuesTokenMajor;
  const bool inBlocks = vTokenMajor && isInt8;
  const uint32_t kvHeads = l.kvHeads;
  const uint32_t headDim = l.headDimension;
  const size_t elemBytes = isInt8 ? 1u : 2u;
  const auto spans = pages.layerSpans(physPage, attnLayer);
  std::vector<std::byte> out;
  auto append = [&](const std::byte *ptr, size_t n) { out.insert(out.end(), ptr, ptr + n); };
  const std::byte *kBase = spans[SPLASH_KV_KEYS].data();
  const std::byte *vBase = spans[SPLASH_KV_VALUES].data();
  for (uint32_t h = 0; h < kvHeads; ++h) {
    for (uint32_t d = 0; d < headDim; ++d) {
      const uint64_t kIdx =
          inBlocks ? splash_kv_block_element(h, tok, d, headDim) : splash_kv_key_element(h, tok, d, headDim);
      const uint64_t vIdx = vTokenMajor ? kIdx : splash_kv_value_element(h, tok, d, headDim);
      append(kBase + kIdx * elemBytes, elemBytes);
      append(vBase + vIdx * elemBytes, elemBytes);
    }
    if (isInt8) {
      const uint64_t sIdx = splash_kv_scale_element(h, tok);
      append(spans[SPLASH_KV_KEY_SCALES].data() + sIdx * sizeof(float), sizeof(float));
      append(spans[SPLASH_KV_VALUE_SCALES].data() + sIdx * sizeof(float), sizeof(float));
    }
  }
  return out;
}

// Quantized ULP / dequantized / byte-diff helper between two extracted per-token KV records of the same layout.
struct KvStorageDiff final {
  uint32_t maxCodeUlp = 0;
  float maxValDiff = 0.0f;
  uint32_t diffBytes = 0;
};

KvStorageDiff compareKvTokenBytes(std::span<const std::byte> a, std::span<const std::byte> b, bool isInt8,
                                  uint32_t kvHeads, uint32_t headDim) {
  require(a.size() == b.size(), "KV token byte size mismatch");
  KvStorageDiff out{};
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) ++out.diffBytes;
  size_t off = 0;
  for (uint32_t h = 0; h < kvHeads; ++h) {
    if (!isInt8) {
      for (uint32_t i = 0; i < 2u * headDim; ++i) {
        uint16_t ba = 0, bb = 0;
        std::memcpy(&ba, a.data() + off, 2u);
        std::memcpy(&bb, b.data() + off, 2u);
        off += 2u;
        const uint32_t ulp = (ba ^ bb) & 0x8000u ? uint32_t(ba & 0x7FFFu) + uint32_t(bb & 0x7FFFu)
                                                 : static_cast<uint32_t>(std::abs(int32_t(ba) - int32_t(bb)));
        out.maxCodeUlp = std::max(out.maxCodeUlp, ulp);
        out.maxValDiff = std::max(out.maxValDiff, std::abs(bfloat16ToFloat(ba) - bfloat16ToFloat(bb)));
      }
    } else {
      const size_t qOff = off;
      off += 2u * headDim;
      float ka = 0.0f, va = 0.0f, kb = 0.0f, vb = 0.0f;
      std::memcpy(&ka, a.data() + off, 4u);
      std::memcpy(&va, a.data() + off + 4u, 4u);
      std::memcpy(&kb, b.data() + off, 4u);
      std::memcpy(&vb, b.data() + off + 4u, 4u);
      off += 8u;
      for (uint32_t d = 0; d < headDim; ++d) {
        const int8_t qka = static_cast<int8_t>(a[qOff + 2u * d]);
        const int8_t qva = static_cast<int8_t>(a[qOff + 2u * d + 1u]);
        const int8_t qkb = static_cast<int8_t>(b[qOff + 2u * d]);
        const int8_t qvb = static_cast<int8_t>(b[qOff + 2u * d + 1u]);
        out.maxCodeUlp = std::max<uint32_t>(
            out.maxCodeUlp,
            std::max<uint32_t>(static_cast<uint32_t>(std::abs(int32_t(qka) - int32_t(qkb))),
                               static_cast<uint32_t>(std::abs(int32_t(qva) - int32_t(qvb)))));
        out.maxValDiff =
            std::max(out.maxValDiff, std::max(std::abs(float(qka) * ka - float(qkb) * kb),
                                              std::abs(float(qva) * va - float(qvb) * vb)));
      }
    }
  }
  return out;
}

// Test 10-pre: Frozen-list / frozen-split competitive 4-row rejected-only box perturbation isolation (INT8 & BF16,
// B=16 & B=32, splits > 1, mixed PAGED + KvBlockCache located entries):
//  - Single 4-row attention_block_lists group holds retained rows {0, 2} and rejected rows {1, 3}.
//  - Retained rows {0, 2} select far boxes F_ret; rejected rows {1, 3} exclusively select disjoint far boxes F_rej
//    (spanning BOTH Full PAGED pages {11,13,15,17} and spilled PageForm::Index KvBlockCache pages {65,67,69,71}).
//  - Freeze per-row bitmaps, packed 4-row list entries `(block4_id << 8) | row_mask_4bit`, list order/count, and splits.
//  - Perturbing ONLY K/V inside rejected-only boxes F_rej with adversarial +-1e3 values:
//    (1) Produces EXACT 0.0 bit-identical attention outputs on all retained rows {0, 2}, proving zero value leakage
//        through per-row masking (`sparse_attention_tile.h:209`).
//    (2) Shifts rejected rows {1, 3} by > 0.1f (positive control proving the perturbed boxes were genuinely fetched
//        and attended when their row_mask bits are enabled!).
void testFrozenListRejectedOnlyBoxPerturbationIsolation(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);
  ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  constexpr uint32_t kRows = 4u;
  constexpr uint32_t kGlobalLayer = 3u;
  constexpr uint32_t kCommitted = 4608u; // 144 pages = 64 dense + 16 spilled [64..79] + 64 window
  constexpr uint32_t kTotalPages = 148u;

  auto fillCleanRow = [](uint16_t *dst, uint32_t seed) {
    for (uint32_t i = 0; i < kQHeads * kHeadDim; ++i) {
      dst[i] = floatToBfloat16(0.15f * std::sin(float((seed + 1u) * 19u + i * 7u)));
      dst[kQHeads * kHeadDim + i] = floatToBfloat16(0.4f * std::cos(float((seed + 1u) * 13u + i * 5u)));
    }
    const uint32_t kvBase = 2u * kQHeads * kHeadDim;
    for (uint32_t i = 0; i < kKvHeads * kHeadDim; ++i) {
      dst[kvBase + i] = floatToBfloat16(0.12f * std::cos(float((seed + 1u) * 17u + i * 11u)));
      dst[kvBase + kKvHeads * kHeadDim + i] = floatToBfloat16(0.08f * std::sin(float((seed + 1u) * 23u + i * 3u)));
    }
  };

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) @autoreleasepool {
    for (const uint32_t boxTokens : {16u, 32u}) @autoreleasepool {
      const kv::Layout layout = museGlobalLayout(fmt, boxTokens, 4u);
      const kv::SlotFormat slotFormat(layout);
      const uint32_t extentPages = std::max<uint32_t>(64u, layout.extentAlignmentPages());
      const uint32_t fullExtents = (kTotalPages + extentPages - 1u) / extentPages;
      const uint32_t idxExtent = fullExtents;
      kv::PageStorage storage(backend, governor.allocationAdmission(), layout, (idxExtent + 1u) * extentPages,
                              extentPages);
      for (uint32_t e = 0; e < fullExtents; ++e)
        require(static_cast<bool>(storage.allocateExtent(e, kv::PageForm::Full)), "t10pre full extent failed");
      require(static_cast<bool>(storage.allocateExtent(idxExtent, kv::PageForm::Index)), "t10pre index extent failed");

      auto budget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier tier(storage, slotFormat, {baseFile, winFile}, readers);
      model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                     {.shape = {.blockTokens = boxTokens,
                                                .selectedBlocks = 32u,
                                                .verifyRows = 16u,
                                                .denseHistoryTokens = kDcBoxDenseTokens},
                                      .targetBytes = uint64_t{16} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 1});
      require(blockCache.reserveLane(0).granted(), "t10pre blockCache reserveLane failed");

      auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t10pre-qn");
      auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t10pre-kn");
      std::fill_n(static_cast<float *>(qNormBuf.contents()), kHeadDim, model::MuseGlimmerLayout::queryScale);
      std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
      ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
      ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

      std::vector<uint32_t> fullPages(kTotalPages);
      std::iota(fullPages.begin(), fullPages.end(), 0u);
      auto fullPt = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10pre-pt");
      storage.writeEntries(fullPages, 0, fullPt);
      auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t10pre-f");
      *static_cast<uint32_t *>(fault.contents()) = 0;

      // Populate clean history [0..4608).
      for (uint32_t pos = 0; pos < kCommitted; pos += 512u) {
        const uint32_t chunk = std::min(512u, kCommitted - pos);
        auto hp = backend.allocateBuffer(chunk * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                         "t10pre-hp");
        for (uint32_t r = 0; r < chunk; ++r)
          fillCleanRow(static_cast<uint16_t *>(hp.contents()) + r * kPackedStride, pos + r);
        auto hq = backend.allocateBuffer(uint64_t{kQHeads} * (chunk + 32u) * kHeadDim * sizeof(uint16_t),
                                         metal::BufferStorage::Shared, "t10pre-hq");
        auto hlr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t10pre-hlr");
        *static_cast<SplashLaneRows *>(hlr.contents()) = {0, chunk};
        const kv::ChunkedPrefillParams hseq = ops::PagedAttention::chunkParams(pos, chunk, kTotalPages);
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, hp, qNorm, kNorm, {}, {}, hq, storage.layers()[kGlobalLayer],
                                           ops::laneTable({std::span(&fullPt, 1)}), std::span(&hseq, 1),
                                           {hlr, chunk}, kQHeads, layout, {.rotated = false}, fault);
        runCommand(backend, g);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0u, "t10pre prefix projection faulted");

      // Spill pages [64..79] to SlotFile + PageForm::Index.
      std::vector<std::shared_ptr<engine::KvDiskSlot>> diskSlots(16u);
      std::vector<uint32_t> mixedPages = fullPages;
      auto chunkSrc = std::make_shared<model::KvPageSources::Chunk>();
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t pg = kDcBoxDensePages + i;
        diskSlots[i] =
            tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
        auto wr = tier.demote(std::span(&pg, 1), diskSlots[i], kv::componentBit(kv::Component::Base),
                              engine::WriteClass::Spill, {});
        while (!wr->ready()) {
          tier.poll();
          std::this_thread::yield();
        }
        require(wr->finish(), "t10pre clean demote failed");
        const uint32_t idxPg = idxExtent * extentPages + i;
        const std::array<kv::PageCopy, 1> cp{{{pg, idxPg}}};
        storage.copyPages(cp);
        mixedPages[pg] = idxPg;
        chunkSrc->pages[pg] = {.block = 2000u + pg, .copy = tier.copy(diskSlots[i])};
      }
      chunkSrc->indexPages = 16u;
      auto makeSources = [&](const std::shared_ptr<model::KvPageSources::Chunk> &ch) {
        return std::make_shared<model::KvPageSources>(
            std::vector<std::shared_ptr<const model::KvPageSources::Chunk>>{ch}, kTotalPages);
      };

      auto mixedPt = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10pre-mp");
      storage.writeEntries(mixedPages, 0, mixedPt);

      // Build ONE frozen 4-row mask & unioned block list:
      //  - Retained rows {0, 2}: disjoint far pages {10, 12, 14, 16} (PAGED Full) + {64, 66, 68, 70} (spilled Index).
      //  - Rejected rows {1, 3}: disjoint far pages {11, 13, 15, 17} (PAGED Full) + {65, 67, 69, 71} (spilled Index).
      const uint32_t maskWords = ((kTotalPages * kPageTokens) / DCBOX_SUB_BLOCK_TOKENS + 64u) / 32u;
      const uint32_t listStride = ops::DcBoxIndexer::listStrideR0(boxTokens, 32u);
      auto maskBuf = backend.allocateBuffer(uint64_t{kRows} * maskWords * sizeof(uint32_t),
                                            metal::BufferStorage::Shared, "t10pre-msk");
      std::memset(maskBuf.contents(), 0, maskBuf.sizeBytes());
      auto *mPtr = static_cast<uint32_t *>(maskBuf.contents());
      auto setPageSubBlocks = [&](uint32_t row, uint32_t pg) {
        const uint32_t sbBegin = pg * (kPageTokens / DCBOX_SUB_BLOCK_TOKENS);
        const uint32_t sbEnd = sbBegin + (kPageTokens / DCBOX_SUB_BLOCK_TOKENS);
        for (uint32_t sb = sbBegin; sb < sbEnd; ++sb)
          mPtr[row * maskWords + sb / 32u] |= 1u << (sb % 32u);
      };
      const std::array<uint32_t, 8> retFarPages{10u, 12u, 14u, 16u, 64u, 66u, 68u, 70u};
      const std::array<uint32_t, 8> rejFarPages{11u, 13u, 15u, 17u, 65u, 67u, 69u, 71u};
      for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t pg = 0; pg < 2u; ++pg) setPageSubBlocks(r, pg);             // sink [0..64)
        for (uint32_t pg = 80u; pg < 144u; ++pg) setPageSubBlocks(r, pg);         // hot [2560..4608)
        setPageSubBlocks(r, 144u);                                                // tree page 144
        const bool isRetained = (r == 0u || r == 2u);
        for (uint32_t pg : (isRetained ? retFarPages : rejFarPages)) setPageSubBlocks(r, pg);
      }

      auto vPacked = backend.allocateBuffer(kRows * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                            "t10pre-vp");
      for (uint32_t r = 0; r < kRows; ++r)
        fillCleanRow(static_cast<uint16_t *>(vPacked.contents()) + r * kPackedStride, kCommitted + r);
      auto vQueries = backend.allocateBuffer(uint64_t{kQHeads} * (kRows + 32u) * kHeadDim * sizeof(uint16_t),
                                             metal::BufferStorage::Shared, "t10pre-vq");
      auto vLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t10pre-vlr");
      *static_cast<SplashLaneRows *>(vLr.contents()) = {0, kRows};
      const std::array<SplashTreeRow, kRows> tree{{{.ancestors = 0b0001u, .parent = 0u, .depth = 0u},
                                                   {.ancestors = 0b0011u, .parent = 0u, .depth = 1u},
                                                   {.ancestors = 0b0101u, .parent = 0u, .depth = 1u},
                                                   {.ancestors = 0b1001u, .parent = 0u, .depth = 1u}}};
      auto treeBuf = backend.allocateBuffer(kRows * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "t10pre-tr");
      std::memcpy(treeBuf.contents(), tree.data(), sizeof(tree));
      auto rowMasksBuf = backend.allocateBuffer(kRows * sizeof(uint32_t), metal::BufferStorage::Shared, "t10pre-rm");
      for (uint32_t r = 0; r < kRows; ++r) static_cast<uint32_t *>(rowMasksBuf.contents())[r] = tree[r].ancestors;

      auto listsBuf = backend.allocateBuffer(4u * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t10pre-l");
      auto countsBuf = backend.allocateBuffer(4u * sizeof(uint32_t), metal::BufferStorage::Shared, "t10pre-c");
      auto locsBuf = backend.allocateBuffer(4u * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "t10pre-lo");

      const kv::ChunkedPrefillParams decSeq = ops::PagedAttention::chunkParams(kCommitted, kRows, kTotalPages);
      const ops::AttentionWorkspace ws{uint64_t{16} << 20, uint64_t{2} << 20};
      auto partials = backend.allocateBuffer(ws.partialsBytes, metal::BufferStorage::Shared, "t10pre-p");
      auto stats = backend.allocateBuffer(ws.statisticsBytes, metal::BufferStorage::Shared, "t10pre-s");
      const ops::AttentionPlan plan = operators.attention(std::span(&decSeq, 1), kQHeads, layout, ws,
                                                          ops::StepKind::Decode, {.selectedBlocks = 1024});
      const uint32_t frozenSplits = plan.sequences().front().splits;
      require(frozenSplits > 1u, "t10pre expected multi-split decode attention (splits > 1)");

      const ops::AttentionBlocks frozenBlks{listsBuf, countsBuf, listStride, 0, {}, {}, rowMasksBuf};
      {
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, vPacked, qNorm, kNorm, {}, {}, vQueries, storage.layers()[kGlobalLayer],
                                           ops::laneTable({std::span(&mixedPt, 1)}), std::span(&decSeq, 1),
                                           {vLr, kRows, treeBuf}, kQHeads, layout, {.rotated = false}, fault);
        const ops::BlockListRows blr{0, kRows, kCommitted, 0};
        ops::PagedAttention::addBlockLists(g, maskBuf, maskWords, std::span(&blr, 1), {vLr, kRows}, frozenBlks);
        runCommand(backend, g);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0u, "t10pre frozen list build faulted");
      const uint32_t frozenCount = *static_cast<const uint32_t *>(countsBuf.contents());
      require(frozenCount > 0u, "t10pre frozen list is empty");

      auto runFrozenAttention = [&](const std::shared_ptr<model::KvPageSources> &src) {
        auto outHidden = backend.allocateBuffer(kRows * kQHeads * kHeadDim * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "t10pre-out");
        model::SpilledKvReads spilled(blockCache, {src}, locsBuf);
        {
          metal::CommandGraph g;
          const ops::AttentionBlocks located = spilled.verify(g, 0, frozenBlks, plan.sequences().front().lists());
          const ops::AttentionHistory hist{storage.layers()[kGlobalLayer], located};
          static_cast<void>(ops::PagedAttention::addAttention(
              g, plan, vQueries, partials, stats, std::span(&decSeq, 1), ops::laneTable({std::span(&mixedPt, 1)}),
              std::span(&hist, 1), {vLr, kRows, treeBuf}, {vPacked, outHidden, ops::AttentionOutput::Every}));
          runCommand(backend, g);
        }
        spilled.end();
        require(spilled.failures().empty(), "t10pre frozen attention spilled read failed");
        std::vector<uint16_t> out(kRows * kQHeads * kHeadDim);
        std::memcpy(out.data(), outHidden.contents(), out.size() * sizeof(uint16_t));
        return out;
      };

      // 1. Clean baseline on frozen list & frozen splits.
      const auto cleanOut = runFrozenAttention(makeSources(chunkSrc));

      // 2. Perturb ONLY the K/V contents inside rejected-only boxes F_rej ({11,13,15,17} Full + {65,67,69,71} Index)
      //    with adversarial +-1e3 values, re-demote the 4 spilled F_rej pages into fresh SlotFile slots, flush
      //    KvBlockCache, and re-run the EXACT SAME frozen listsBuf/countsBuf/plan!
      auto hostChunk = backend.allocateBuffer(kPageTokens * kPackedStride * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "t10pre-adv");
      for (uint32_t r = 0; r < kPageTokens; ++r)
        fillHostilePackedRow(static_cast<uint16_t *>(hostChunk.contents()) + r * kPackedStride,
                             (r & 1u) ? 1000.0f : -1000.0f);
      auto advQ = backend.allocateBuffer(uint64_t{kQHeads} * (kPageTokens + 32u) * kHeadDim * sizeof(uint16_t),
                                         metal::BufferStorage::Shared, "t10pre-advq");
      auto advLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t10pre-advlr");
      *static_cast<SplashLaneRows *>(advLr.contents()) = {0, kPageTokens};
      for (const uint32_t pg : rejFarPages) {
        const kv::ChunkedPrefillParams pseq = ops::PagedAttention::chunkParams(pg * kPageTokens, kPageTokens, kTotalPages);
        metal::CommandGraph g;
        ops::PagedAttention::addProjection(g, hostChunk, qNorm, kNorm, {}, {}, advQ, storage.layers()[kGlobalLayer],
                                           ops::laneTable({std::span(&fullPt, 1)}), std::span(&pseq, 1),
                                           {advLr, kPageTokens}, kQHeads, layout, {.rotated = false}, fault);
        runCommand(backend, g);
      }
      auto pertChunk = std::make_shared<model::KvPageSources::Chunk>(*chunkSrc);
      std::vector<std::shared_ptr<engine::KvDiskSlot>> pertSlots;
      for (const uint32_t pg : {65u, 67u, 69u, 71u}) {
        auto sl = tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
        auto wr = tier.demote(std::span(&pg, 1), sl, kv::componentBit(kv::Component::Base), engine::WriteClass::Spill,
                              {});
        while (!wr->ready()) {
          tier.poll();
          std::this_thread::yield();
        }
        require(wr->finish(), "t10pre perturbed demote failed");
        pertChunk->pages[pg] = {.block = 3000u + pg, .copy = tier.copy(sl)};
        pertSlots.push_back(std::move(sl));
      }
      while (blockCache.releaseAboveFloor() > 0) {}

      const auto pertOut = runFrozenAttention(makeSources(pertChunk));
      require(*static_cast<const uint32_t *>(countsBuf.contents()) == frozenCount, "t10pre frozen list count mutated");

      float maxRetainedDiff = 0.0f;
      for (const uint32_t r : {0u, 2u}) {
        const size_t base = size_t(r) * kQHeads * kHeadDim;
        for (size_t i = 0; i < kQHeads * kHeadDim; ++i) {
          require(pertOut[base + i] == cleanOut[base + i],
                  "t10pre rejected-only +-1e3 box perturbation leaked into retained row " + std::to_string(r));
          maxRetainedDiff =
              std::max(maxRetainedDiff, std::abs(bfloat16ToFloat(pertOut[base + i]) - bfloat16ToFloat(cleanOut[base + i])));
        }
      }
      float rej1Diff = 0.0f, rej3Diff = 0.0f;
      for (size_t i = 0; i < kQHeads * kHeadDim; ++i) {
        rej1Diff = std::max(rej1Diff,
                            std::abs(bfloat16ToFloat(pertOut[size_t(1u) * kQHeads * kHeadDim + i]) -
                                     bfloat16ToFloat(cleanOut[size_t(1u) * kQHeads * kHeadDim + i])));
        rej3Diff = std::max(rej3Diff,
                            std::abs(bfloat16ToFloat(pertOut[size_t(3u) * kQHeads * kHeadDim + i]) -
                                     bfloat16ToFloat(cleanOut[size_t(3u) * kQHeads * kHeadDim + i])));
      }
      require(maxRetainedDiff == 0.0f && rej1Diff > 0.1f && rej3Diff > 0.1f,
              "t10pre isolation or positive control failed: retained=" + std::to_string(maxRetainedDiff) +
                  " rej1=" + std::to_string(rej1Diff) + " rej3=" + std::to_string(rej3Diff));
      std::cout << "  Frozen-list 4-row isolation (" << kv::formatName(fmt) << " B=" << boxTokens
                << " splits=" << frozenSplits << " frozenCount=" << frozenCount
                << " PAGED+KvBlockCache): retained{0,2}_maxDiff=" << maxRetainedDiff
                << " (exact 0.0) | positiveCtrl rejected{1,3}_maxDiff=(" << rej1Diff << ", " << rej3Diff << ")\n";
    }
  }
  std::cout << "muse_dcbox_spill_test: frozen-list/frozen-split 4-row rejected-only box isolation (INT8 & BF16) PASS\n";
}

// Test 10a: Isolated Attention + DC-Box S=16 vs sequential S=1 tile-reduction check with identical pre-attention QKV
// inputs at 40.0F reference scale (2,560-token range committed in {2557,2558,2559}, M=27 populated far boxes, a in
// {1,3,7,11,16}, INT8 & BF16, direct unnormalized +-1e3 hostile siblings in all 16-a rejected slots):
//  - Strict max |dlogit| <= 0.001 and mean KL <= 1e-6 after 40.0F reference final-norm projection!
//  - Exact 0-byte physical PageStorage equality across [committed - 32, committed + a) covering newly accepted Base
//    K/V/scales, Window K/V/scales, unfinished open boxes, and completed DcBoxLayerPair records!
void testIsolatedAttentionDcBoxS16VsSequentialAt40F(metal::MetalBackend &backend) {
  engine::MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                  engine::queryHostMemory, 0);
  test::ClaimScope claim(governor, engine::ClaimClass::Floor);
  ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);

  constexpr uint32_t kRows = 16u;
  constexpr uint32_t kLaneCap = 16u;
  constexpr uint32_t kGlobalLayer = 3u;
  constexpr uint32_t kBoxTokens = 16u;
  constexpr uint32_t kHidden = 512u;
  constexpr uint32_t kVocab = 256u;

  // Deterministic reference projection matching normalizedMuseTensors (attn_output 1/16 -> post_attn_norm 0.25 ->
  // residual 0.25 -> output_norm 40.0F -> lm_head 1/sqrt(512)) so we test S=16 vs S=1 attention/DC-Box reduction
  // directly at exact 40.0F logit scale without 52-layer Q4_K sgmatrix-vs-column GEMM schedule switching.
  std::mt19937 prng(12345u);
  std::normal_distribution<float> normDist(0.0f, 1.0f);
  std::vector<float> oProj(size_t(kHidden) * (kQHeads * kHeadDim));
  for (float &w : oProj) w = normDist(prng) * ((1.0f / 16.0f) / std::sqrt(float(kQHeads * kHeadDim)));
  std::vector<float> lmHead(size_t(kVocab) * kHidden);
  for (float &w : lmHead) w = normDist(prng) * (1.0f / std::sqrt(float(kHidden)));
  std::vector<float> baseResidual(kHidden);
  for (float &x : baseResidual) x = normDist(prng);

  auto projectTo40FLogits = [&](const uint16_t *attnOutBf16, uint32_t posSeed) -> std::vector<float> {
    std::array<float, kHidden> branch{};
    for (uint32_t o = 0; o < kHidden; ++o) {
      float acc = 0.0f;
      const float *rowW = oProj.data() + size_t(o) * (kQHeads * kHeadDim);
      for (uint32_t i = 0; i < kQHeads * kHeadDim; ++i) acc += rowW[i] * bfloat16ToFloat(attnOutBf16[i]);
      branch[o] = acc;
    }
    float bSq = 0.0f;
    for (float v : branch) bSq += v * v;
    const float bInvRms = 1.0f / std::sqrt(bSq / float(kHidden) + SPLASH_RMS_EPSILON_E5);
    std::array<float, kHidden> hidden{};
    for (uint32_t o = 0; o < kHidden; ++o) {
      const float r = baseResidual[o] + 0.03f * std::sin(float(posSeed * 7u + o));
      hidden[o] = r + (branch[o] * bInvRms) * 0.25f;
    }
    float hSq = 0.0f;
    for (float v : hidden) hSq += v * v;
    const float hInvRms = 1.0f / std::sqrt(hSq / float(kHidden) + SPLASH_RMS_EPSILON_E5);
    std::vector<float> logits(kVocab);
    for (uint32_t v = 0; v < kVocab; ++v) {
      float acc = 0.0f;
      const float *lw = lmHead.data() + size_t(v) * kHidden;
      for (uint32_t o = 0; o < kHidden; ++o) acc += lw[o] * (hidden[o] * hInvRms * 40.0f);
      logits[v] = acc;
    }
    return logits;
  };

  auto fillRefScalePackedRow = [](uint16_t *dst, uint32_t tokenSeed) {
    // Realistic Q/K & V magnitudes with a NoPE retrieval key in spilled far box b=130 ([2080..2096), page 65,
    // strictly inside middle spilled pages [64..79] above densePages=64!) so softmax has realistic peak concentration.
    const bool needleKey = (tokenSeed >= 2080u && tokenSeed < 2096u);
    const bool queryRow = (tokenSeed >= 4605u && tokenSeed < 4650u);
    for (uint32_t i = 0; i < kQHeads * kHeadDim; ++i) {
      const uint32_t d = i % kHeadDim;
      const float q = queryRow ? (0.4f * std::cos(float(d * 3u)) + 0.02f * std::sin(float((tokenSeed + 1u) * 19u + i)))
                               : 0.04f * std::sin(float((tokenSeed + 1u) * 19u + i * 7u));
      const float g = 0.4f * std::cos(float((tokenSeed + 1u) * 13u + i * 5u));
      dst[i] = floatToBfloat16(q);
      dst[kQHeads * kHeadDim + i] = floatToBfloat16(g);
    }
    const uint32_t kvBase = 2u * kQHeads * kHeadDim;
    for (uint32_t i = 0; i < kKvHeads * kHeadDim; ++i) {
      const uint32_t d = i % kHeadDim;
      const float k = needleKey ? (0.4f * std::cos(float(d * 3u)))
                                : (0.04f * std::cos(float((tokenSeed + 1u) * 17u + i * 11u)) + 0.02f * std::sin(float(i * 5u)));
      const float v = 0.05f * std::sin(float((tokenSeed + 1u) * 23u + i * 3u)) + 0.04f * std::cos(float(i * 7u));
      dst[kvBase + i] = floatToBfloat16(k);
      dst[kvBase + kKvHeads * kHeadDim + i] = floatToBfloat16(v);
    }
  };

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout = museGlobalLayout(fmt, kBoxTokens, 4u);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t extentPages = std::max<uint32_t>(64u, layout.extentAlignmentPages());
    const uint32_t kTotalPages = 148u; // 4,736 tokens (> 4,607 + 16; 64 dense + 16 spilled [64..79] + 64 window)
    const uint32_t fullExtents = (kTotalPages + extentPages - 1u) / extentPages;

    auto qNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t10a-qn");
    auto kNormBuf = backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "t10a-kn");
    std::fill_n(static_cast<float *>(qNormBuf.contents()), kHeadDim, model::MuseGlimmerLayout::queryScale);
    std::fill_n(static_cast<float *>(kNormBuf.contents()), kHeadDim, 1.0f);
    ops::NormWeights qNorm{qNormBuf, true, SPLASH_RMS_EPSILON_E5};
    ops::NormWeights kNorm{kNormBuf, true, SPLASH_RMS_EPSILON_E5};

    float worstLogitDiff = 0.0f;
    double worstKl = 0.0;
    uint32_t casesChecked = 0u;

    for (const uint32_t committed : {4605u, 4606u, 4607u}) {
      // Allocate separate Full extents for Base (pages [0..147]) and Window (pages [winBase..winBase+147]), matching
      // PageStorage's mixed() layout where Base and Window occupy distinct physical pages, plus 1 Index extent!
      const uint32_t winBase = fullExtents * extentPages;
      const uint32_t idxExtent = 2u * fullExtents;
      kv::PageStorage storage(backend, governor.allocationAdmission(), layout, (idxExtent + 1u) * extentPages,
                              extentPages);
      for (uint32_t e = 0; e < idxExtent; ++e)
        require(static_cast<bool>(storage.allocateExtent(e, kv::PageForm::Full)), "t10a full extent failed");
      require(static_cast<bool>(storage.allocateExtent(idxExtent, kv::PageForm::Index)), "t10a index extent failed");

      auto budget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier tier(storage, slotFormat, {baseFile, winFile}, readers);
      model::KvBlockCache blockCache(backend, governor.allocationAdmission(), layout, extentPages,
                                     {.shape = {.blockTokens = kBoxTokens, .selectedBlocks = 160u, .verifyRows = 16,
                                                .denseHistoryTokens = kDcBoxDenseTokens},
                                      .targetBytes = uint64_t{16} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 1});
      require(blockCache.reserveLane(0).granted(), "t10a blockCache reserveLane failed");

      std::vector<uint32_t> fullPages(kTotalPages), winPages(kTotalPages);
      std::iota(fullPages.begin(), fullPages.end(), 0u);
      std::iota(winPages.begin(), winPages.end(), winBase);
      auto fullPt = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10a-fpt");
      auto winPt = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10a-wpt");
      auto fullIdx = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10a-fi");
      storage.writeEntries(fullPages, 0, fullPt);
      storage.writeEntries(winPages, 0, winPt);
      storage.writeIndexEntries(fullPages, 0, fullIdx);

      // Identity RoPE tables (cos=1, sin=0) for sliding layers 0..2 (rotated=true, windowTokens=2047).
      const uint32_t ropeElems = kTotalPages * kv::kPageTokens * (kHeadDim / 2u);
      auto ropeCos = backend.allocateBuffer(ropeElems * sizeof(float), metal::BufferStorage::Shared, "t10a-rcos");
      auto ropeSin = backend.allocateBuffer(ropeElems * sizeof(float), metal::BufferStorage::Shared, "t10a-rsin");
      std::fill_n(static_cast<float *>(ropeCos.contents()), ropeElems, 1.0f);
      std::fill_n(static_cast<float *>(ropeSin.contents()), ropeElems, 0.0f);

      // Populate prefix [0..committed) across ALL 4 layers (Window 0..2 into winPt + Global Base 3 into fullPt) + DC-Box!
      auto fault = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t10a-hf");
      *static_cast<uint32_t *>(fault.contents()) = 0;
      for (uint32_t pos = 0; pos < committed; pos += 512u) {
        const uint32_t chunk = std::min(512u, committed - pos);
        auto hp = backend.allocateBuffer(chunk * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared,
                                         "t10a-hp");
        for (uint32_t r = 0; r < chunk; ++r)
          fillRefScalePackedRow(static_cast<uint16_t *>(hp.contents()) + r * kPackedStride, pos + r);
        auto hq = backend.allocateBuffer(uint64_t{kQHeads} * (chunk + 32u) * kHeadDim * sizeof(uint16_t),
                                         metal::BufferStorage::Shared, "t10a-hq");
        auto hlr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t10a-hlr");
        *static_cast<SplashLaneRows *>(hlr.contents()) = {0, chunk};
        const kv::ChunkedPrefillParams hseq = ops::PagedAttention::chunkParams(pos, chunk, kTotalPages);
        metal::CommandGraph g;
        for (uint32_t wl = 0; wl < 3u; ++wl) {
          ops::PagedAttention::addProjection(g, hp, qNorm, kNorm, ropeCos, ropeSin, hq, storage.layers()[wl],
                                             ops::laneTable({std::span(&winPt, 1)}), std::span(&hseq, 1),
                                             {hlr, chunk}, kQHeads, layout,
                                             {.rotated = true, .windowTokens = layout.windowTokens}, fault);
        }
        ops::PagedAttention::addProjection(g, hp, qNorm, kNorm, {}, {}, hq, storage.layers()[kGlobalLayer],
                                           ops::laneTable({std::span(&fullPt, 1)}), std::span(&hseq, 1),
                                           {hlr, chunk}, kQHeads, layout, {.rotated = false}, fault);
        runCommand(backend, g);
      }
      {
        metal::CommandGraph g;
        const ops::DcBoxBuildRequest bReq{.boxTokens = kBoxTokens,
                                          .firstBox = 0,
                                          .boxCount = committed / kBoxTokens,
                                          .int8Keys = fmt == kv::Format::Int8,
                                          .usePageTable = true,
                                          .valuesTokenMajor = true,
                                          .kvExtentPages = storage.layers()[kGlobalLayer].extent_pages,
                                          .kvLayerOffset = storage.layers()[kGlobalLayer].offset,
                                          .indexOffset = storage.indexOffset(0)};
        if (fmt == kv::Format::Int8) ops::DcBoxIndexer::addBuildInt8(g, {}, {}, fullPt, fullIdx, {}, fault, bReq);
        else ops::DcBoxIndexer::addBuildBf16(g, {}, fullPt, fullIdx, {}, fault, bReq);
        runCommand(backend, g);
      }
      require(*static_cast<const uint32_t *>(fault.contents()) == 0u, "t10a prefix build faulted");

      // Spill middle far pages [64..79] (16 pages = 32 boxes above densePages=64!) to SlotFile + PageForm::Index!
      std::vector<std::shared_ptr<engine::KvDiskSlot>> diskSlots(16u);
      std::vector<uint32_t> mixedPages = fullPages;
      auto chunkSrc = std::make_shared<model::KvPageSources::Chunk>();
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t pg = kDcBoxDensePages + i;
        diskSlots[i] =
            tier.acquireSlot(kv::componentBit(kv::Component::Base), model::DiskBudget::Draw::Cache, nullptr);
        auto wr = tier.demote(std::span(&pg, 1), diskSlots[i], kv::componentBit(kv::Component::Base),
                              engine::WriteClass::Spill, {});
        while (!wr->ready()) {
          tier.poll();
          std::this_thread::yield();
        }
        require(wr->finish(), "t10a spill demote failed");
        const uint32_t idxPg = idxExtent * extentPages + i;
        const std::array<kv::PageCopy, 1> cp{{{pg, idxPg}}};
        storage.copyPages(cp);
        mixedPages[pg] = idxPg;
        chunkSrc->pages[pg] = {.block = 1000u + pg, .copy = tier.copy(diskSlots[i])};
      }
      chunkSrc->indexPages = 16u;
      auto sources = std::make_shared<model::KvPageSources>(
          std::vector<std::shared_ptr<const model::KvPageSources::Chunk>>{chunkSrc}, kTotalPages);

      auto mixedPt = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10a-mpt");
      auto mixedIdx = backend.allocateBuffer(kTotalPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "t10a-mi");
      storage.writeEntries(mixedPages, 0, mixedPt);
      storage.writeIndexEntries(mixedPages, 0, mixedIdx);

      // Snapshot raw tail pages [142..145] (Window on winBase+pg, Base & index on pg) so each `a` resets cleanly!
      struct TailSnap final {
        std::vector<std::vector<std::vector<std::byte>>> layers;
        std::vector<std::vector<std::byte>> index;
      };
      constexpr uint32_t kTailStart = 142u, kTailEnd = 145u;
      auto captureTail = [&]() {
        TailSnap s;
        s.layers.resize(4u);
        for (uint32_t pg = kTailStart; pg <= kTailEnd; ++pg) {
          for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t phys = l < 3u ? (winBase + pg) : pg;
            for (const auto &sp : storage.layerSpans(phys, l)) {
              s.layers[l].emplace_back(sp.begin(), sp.end());
            }
          }
          const auto isp = storage.indexSpans(pg);
          s.index.emplace_back(isp[0].begin(), isp[0].end());
        }
        return s;
      };
      auto restoreTail = [&](const TailSnap &s) {
        size_t idx = 0;
        for (uint32_t pg = kTailStart; pg <= kTailEnd; ++pg) {
          for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t phys = l < 3u ? (winBase + pg) : pg;
            const auto spans = storage.layerSpans(phys, l);
            for (size_t k = 0; k < spans.size(); ++k) {
              const auto &src = s.layers[l][(pg - kTailStart) * spans.size() + k];
              if (!src.empty()) std::memcpy(spans[k].data(), src.data(), src.size());
            }
          }
          const auto isp = storage.indexSpans(pg);
          std::memcpy(isp[0].data(), s.index[idx].data(), s.index[idx].size());
          ++idx;
        }
      };
      const TailSnap cleanPrefixTail = captureTail();

      const uint32_t listStride = ops::DcBoxIndexer::listStrideR0(kBoxTokens, 160u);
      const uint32_t maskWords = ((kTotalPages * kv::kPageTokens) / 4u + 64u) / 32u;
      const uint32_t scoreStride = (kTotalPages * kv::kPageTokens) / kBoxTokens;

      auto runStep = [&](uint32_t stepPos, uint32_t numRows, const std::vector<uint16_t> &packedRows,
                         std::span<const SplashTreeRow> stepTree, uint32_t commitMask) {
        const uint32_t cap = numRows == 1u ? 1u : kLaneCap;
        auto vPacked =
            backend.allocateBuffer(cap * kPackedStride * sizeof(uint16_t), metal::BufferStorage::Shared, "t10a-vp");
        std::memset(vPacked.contents(), 0, vPacked.sizeBytes());
        std::memcpy(vPacked.contents(), packedRows.data(), packedRows.size() * sizeof(uint16_t));
        auto vQueries = backend.allocateBuffer(uint64_t{kQHeads} * (cap + 32u) * kHeadDim * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "t10a-vq");
        auto vLr = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "t10a-vlr");
        *static_cast<SplashLaneRows *>(vLr.contents()) = {0, numRows};
        auto treeBuf = backend.allocateBuffer(cap * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "t10a-tr");
        std::memset(treeBuf.contents(), 0, treeBuf.sizeBytes());
        std::memcpy(treeBuf.contents(), stepTree.data(), stepTree.size() * sizeof(SplashTreeRow));

        auto ubBuf =
            backend.allocateBuffer(uint64_t{cap} * scoreStride * sizeof(uint32_t), metal::BufferStorage::Shared, "ub");
        auto midBuf =
            backend.allocateBuffer(uint64_t{cap} * scoreStride * sizeof(uint32_t), metal::BufferStorage::Shared, "mid");
        auto maskBuf =
            backend.allocateBuffer(uint64_t{cap} * maskWords * sizeof(uint32_t), metal::BufferStorage::Shared, "msk");
        auto rowMasksBuf = backend.allocateBuffer(cap * sizeof(uint32_t), metal::BufferStorage::Shared, "rm");
        auto listsBuf =
            backend.allocateBuffer(8u * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "lst");
        auto countsBuf = backend.allocateBuffer(8u * sizeof(uint32_t), metal::BufferStorage::Shared, "cnt");
        auto locsBuf =
            backend.allocateBuffer(8u * listStride * sizeof(uint32_t), metal::BufferStorage::Shared, "loc");
        auto ovfBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "ovf");
        *static_cast<uint32_t *>(ovfBuf.contents()) = 0;
        *static_cast<uint32_t *>(fault.contents()) = 0;

        const kv::ChunkedPrefillParams decSeq = ops::PagedAttention::chunkParams(stepPos, cap, kTotalPages);
        const ops::AttentionWorkspace ws{uint64_t{16} << 20, uint64_t{2} << 20};
        auto partials = backend.allocateBuffer(ws.partialsBytes, metal::BufferStorage::Shared, "t10a-p");
        auto stats = backend.allocateBuffer(ws.statisticsBytes, metal::BufferStorage::Shared, "t10a-s");
        auto outHidden = backend.allocateBuffer(cap * kQHeads * kHeadDim * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "t10a-o");
        const ops::AttentionPlan plan = operators.attention(std::span(&decSeq, 1), kQHeads, layout, ws,
                                                            ops::StepKind::Decode, {.selectedBlocks = 1024});
        model::SpilledKvReads spilled(blockCache, {sources}, locsBuf);
        {
          metal::CommandGraph graph;
          // Project Window layers 0..2 into winPt (separate Full pages) and Global Base layer 3 into mixedPt!
          for (uint32_t wl = 0; wl < 3u; ++wl) {
            ops::PagedAttention::addProjection(graph, vPacked, qNorm, kNorm, ropeCos, ropeSin, vQueries,
                                               storage.layers()[wl], ops::laneTable({std::span(&winPt, 1)}),
                                               std::span(&decSeq, 1), {vLr, cap, treeBuf}, kQHeads, layout,
                                               {.rotated = true, .windowTokens = layout.windowTokens}, fault);
          }
          ops::PagedAttention::addProjection(graph, vPacked, qNorm, kNorm, {}, {}, vQueries,
                                             storage.layers()[kGlobalLayer], ops::laneTable({std::span(&mixedPt, 1)}),
                                             std::span(&decSeq, 1), {vLr, cap, treeBuf}, kQHeads, layout,
                                             {.rotated = false}, fault);
          const uint32_t posArr[1] = {stepPos}, stageArr[1] = {0}, strideArr[1] = {decSeq.chunk_stride};
          ops::DcBoxIndexer::addScoreTree(graph, vQueries, vLr, ops::laneTable({std::span(&mixedIdx, 1)}), ubBuf,
                                          midBuf, fault,
                                          {.lanes = 1,
                                           .laneCap = cap,
                                           .scoreStride = scoreStride,
                                           .boxTokens = kBoxTokens,
                                           .indexOffset = storage.indexOffset(0),
                                           .firstPositions = posArr,
                                           .stageRows = stageArr,
                                           .chunkStrides = strideArr});
          ops::DcBoxIndexer::addSelectTree(graph, ubBuf, midBuf, treeBuf, vLr, maskBuf, rowMasksBuf, ovfBuf,
                                           {.lanes = 1,
                                            .laneCap = cap,
                                            .scoreStride = scoreStride,
                                            .boxTokens = kBoxTokens,
                                            .sinkBoxes = 4u,
                                            .hotBoxes = 128u,
                                            .kFar = 160u,
                                            .maskWords = maskWords,
                                            .firstPositions = posArr});
          const ops::AttentionBlocks blks{listsBuf, countsBuf, listStride, 0, {}, {}, rowMasksBuf};
          const ops::BlockListRows blr{0, cap, stepPos, 0};
          ops::PagedAttention::addBlockLists(graph, maskBuf, maskWords, std::span(&blr, 1), {vLr, cap}, blks);
          const ops::AttentionBlocks located = spilled.verify(graph, 0, blks, plan.sequences().front().lists());
          const ops::AttentionHistory hist{storage.layers()[kGlobalLayer], located};
          static_cast<void>(ops::PagedAttention::addAttention(
              graph, plan, vQueries, partials, stats, std::span(&decSeq, 1), ops::laneTable({std::span(&mixedPt, 1)}),
              std::span(&hist, 1), {vLr, cap, treeBuf}, {vPacked, outHidden, ops::AttentionOutput::Every}));
          runCommand(backend, graph);
        }
        spilled.end();
        require(spilled.failures().empty() && *static_cast<const uint32_t *>(fault.contents()) == 0u,
                "t10a located step failed or faulted");

        if (commitMask != 0u) {
          auto retBuf = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "t10a-ret");
          *static_cast<uint32_t *>(retBuf.contents()) = commitMask;
          const uint32_t commArr[1] = {stepPos};
          metal::CommandGraph graph;
          // Commit BOTH Window (blockPage 1 -> winPt) AND Base (blockPage 0 -> mixedPt) + DcBoxLayerPair!
          ops::PagedAttention::addPathCommit(graph, layout.forPage(1), layout.usedSlots(1), storage.layerExtentPages(),
                                             ops::laneTable({std::span(&winPt, 1)}), commArr, cap, retBuf);
          ops::PagedAttention::addPathCommit(graph, layout.forPage(0), layout.usedSlots(0), storage.layerExtentPages(),
                                             ops::laneTable({std::span(&mixedPt, 1)}), commArr, cap, retBuf);
          ops::DcBoxIndexer::addBuildCommit(
              graph, retBuf, ops::laneTable({std::span(&mixedPt, 1), std::span(&mixedIdx, 1)}), fault,
              {.lanes = 1,
               .globalLayers = 1,
               .boxTokens = kBoxTokens,
               .int8Keys = fmt == kv::Format::Int8,
               .valuesTokenMajor = true,
               .kvExtentPages = storage.layers()[kGlobalLayer].extent_pages,
               .kvLayerOffset0 = storage.layers()[kGlobalLayer].offset,
               .kvLayerStride = 0,
               .indexLayerBytes = storage.indexLayerBytes(),
               .committed = commArr});
          runCommand(backend, graph);
          require(*static_cast<const uint32_t *>(fault.contents()) == 0u, "t10a commit faulted");
        }
        std::vector<uint16_t> out(numRows * kQHeads * kHeadDim);
        std::memcpy(out.data(), outHidden.contents(), out.size() * sizeof(uint16_t));
        return out;
      };

      for (const uint32_t a : {1u, 3u, 7u, 11u, 16u}) {
        std::vector<uint32_t> acceptedSlots;
        if (a == 1u) acceptedSlots = {0u};
        else if (a == 3u) acceptedSlots = {0u, 5u, 12u};
        else if (a == 7u) acceptedSlots = {0u, 2u, 4u, 7u, 9u, 13u, 15u};
        else if (a == 11u) acceptedSlots = {0u, 1u, 3u, 4u, 6u, 8u, 10u, 11u, 13u, 14u, 15u};
        else {
          acceptedSlots.resize(16u);
          std::iota(acceptedSlots.begin(), acceptedSlots.end(), 0u);
        }
        uint32_t retainedMask = 0u;
        for (uint32_t s : acceptedSlots) retainedMask |= 1u << s;
        std::array<SplashTreeRow, kRows> tree{};
        uint32_t anc = 0u;
        std::array<uint32_t, kRows> slotSeed{};
        for (uint32_t k = 0; k < a; ++k) {
          const uint32_t s = acceptedSlots[k];
          anc |= 1u << s;
          tree[s] = {.ancestors = anc,
                     .parent = static_cast<uint16_t>(k ? acceptedSlots[k - 1u] : 0u),
                     .depth = static_cast<uint16_t>(k)};
          slotSeed[s] = committed + k;
        }
        for (uint32_t s = 0; s < kRows; ++s) {
          if ((retainedMask >> s) & 1u) continue;
          tree[s] = {.ancestors = 1u | (1u << s), .parent = 0u, .depth = 1u};
          slotSeed[s] = 90000u + s;
        }
        std::vector<uint16_t> cleanPacked(kRows * kPackedStride), hostilePacked(kRows * kPackedStride);
        for (uint32_t s = 0; s < kRows; ++s) {
          fillRefScalePackedRow(cleanPacked.data() + s * kPackedStride, slotSeed[s]);
          if ((retainedMask >> s) & 1u) fillRefScalePackedRow(hostilePacked.data() + s * kPackedStride, slotSeed[s]);
          else fillHostilePackedRow(hostilePacked.data() + s * kPackedStride, (s & 1u) ? 1000.0f : -1000.0f);
        }

        // 1. Clean S=16
        restoreTail(cleanPrefixTail);
        const auto cleanOut = runStep(committed, kRows, cleanPacked, tree, 0u);
        // 2. Hostile +-1e3 S=16 + commit
        restoreTail(cleanPrefixTail);
        const auto hostileOut = runStep(committed, kRows, hostilePacked, tree, retainedMask);
        for (uint32_t s : acceptedSlots) {
          const size_t base = size_t(s) * kQHeads * kHeadDim;
          for (size_t i = 0; i < kQHeads * kHeadDim; ++i)
            require(hostileOut[base + i] == cleanOut[base + i],
                    "t10a hostile +-1e3 sibling altered accepted S=16 attention output");
        }
        // Snapshot committed Base + Window + DcBoxLayerPair across [committed - 32, committed + a) from hostile S=16.
        std::vector<std::vector<std::byte>> hostileBaseBytes, hostileWinBytes;
        for (uint32_t pos = committed - kv::kPageTokens; pos < committed + a; ++pos) {
          const uint32_t pg = pos / kv::kPageTokens, tok = pos % kv::kPageTokens;
          hostileBaseBytes.push_back(extractKvTokenBytes(storage, pg, kGlobalLayer, tok, true));
          for (uint32_t wl = 0; wl < 3u; ++wl)
            hostileWinBytes.push_back(extractKvTokenBytes(storage, winBase + pg, wl, tok, false));
        }
        const uint32_t boxBegin = committed / kBoxTokens, boxEnd = (committed + a) / kBoxTokens;
        std::vector<DcBoxLayerPair> hostileBoxes;
        for (uint32_t b = boxBegin; b < boxEnd; ++b) {
          const auto *p = reinterpret_cast<const DcBoxLayerPair *>(storage.indexSpans(b / 2u)[0].data()) + (b % 2u);
          hostileBoxes.push_back(*p);
        }

        // 3. `a` sequential S=1 steps with identical pre-attention QKV!
        restoreTail(cleanPrefixTail);
        for (uint32_t k = 0; k < a; ++k) {
          std::vector<uint16_t> onePacked(kPackedStride);
          fillRefScalePackedRow(onePacked.data(), committed + k);
          const std::array<SplashTreeRow, 1> oneTree{{{.ancestors = 1u, .depth = 0u}}};
          const auto seqOut = runStep(committed + k, 1u, onePacked, oneTree, 1u);
          const auto seqLogits = projectTo40FLogits(seqOut.data(), committed + k);
          const auto treeLogits =
              projectTo40FLogits(hostileOut.data() + size_t(acceptedSlots[k]) * kQHeads * kHeadDim, committed + k);
          float maxDiff = 0.0f;
          for (uint32_t v = 0; v < kVocab; ++v) maxDiff = std::max(maxDiff, std::abs(seqLogits[v] - treeLogits[v]));
          const double kl = klDivergence(seqLogits, treeLogits);
          worstLogitDiff = std::max(worstLogitDiff, maxDiff);
          worstKl = std::max(worstKl, kl);
          require(maxDiff <= kIsolatedS16MaxLogitDiff && kl <= kIsolatedS16MaxKl,
                  "t10a isolated S=16 vs S=1 exceeded 0.001 / 1e-6 at 40.0F (" + std::string(kv::formatName(fmt)) +
                      " committed=" + std::to_string(committed) + " a=" + std::to_string(a) +
                      " k=" + std::to_string(k) + "): maxDiff=" + std::to_string(maxDiff) +
                      " kl=" + std::to_string(kl));
        }

        // Exact 0-byte physical PageStorage equality across [committed - 32, committed + a) (Base, Window, open box,
        // AND completed DcBoxLayerPair)!
        size_t bIdx = 0, wIdx = 0;
        for (uint32_t pos = committed - kv::kPageTokens; pos < committed + a; ++pos) {
          const uint32_t pg = pos / kv::kPageTokens, tok = pos % kv::kPageTokens;
          require(extractKvTokenBytes(storage, pg, kGlobalLayer, tok, true) == hostileBaseBytes[bIdx++],
                  "t10a Base KV/scale bytes differed between hostile S=16 and seq S=1 at pos " + std::to_string(pos));
          for (uint32_t wl = 0; wl < 3u; ++wl)
            require(extractKvTokenBytes(storage, winBase + pg, wl, tok, false) == hostileWinBytes[wIdx++],
                    "t10a Window KV/scale bytes differed between hostile S=16 and seq S=1 at layer " +
                        std::to_string(wl) + " pos " + std::to_string(pos));
        }
        for (uint32_t b = boxBegin; b < boxEnd; ++b) {
          const auto *p = reinterpret_cast<const DcBoxLayerPair *>(storage.indexSpans(b / 2u)[0].data()) + (b % 2u);
          require(std::memcmp(p, &hostileBoxes[b - boxBegin], sizeof(DcBoxLayerPair)) == 0,
                  "t10a completed DcBoxLayerPair differed between hostile S=16 and seq S=1 at box " +
                      std::to_string(b));
        }
        ++casesChecked;
      }
    }
    std::cout << "  Test 10a isolated QKV S=16 vs S=1 at 40.0F (" << kv::formatName(fmt) << ", " << casesChecked
              << " cases, 16 spilled pages [64..79] above densePages=64, direct +-1e3 hostile): worstMaxDiff="
              << worstLogitDiff << " (<=0.001) worstKL=" << worstKl
              << " (<=1e-6), PageStorage [committed-32,committed+a)=0-byte diff\n";
  }
  std::cout << "muse_dcbox_spill_test: Test 10a isolated attention+DC-Box S=16 vs S=1 at 40.0F (0-byte KV) PASS\n";
}

// Test 10b: Unfiltered independent-head (alignedGlobalQk = false) full MuseGlimmerTarget rollback & paired stock
// Flags-Off control at exact 40.0F reference scale across all 30 cases (a in {1,3,7,11,16}, committed in
// {4157,4158,4159} crossing page 129->130 above densePages=64, INT8 & BF16, M=127 populated far boxes > K_far=32):
//  - ZERO top-2 margin filter and ZERO prompt salt search: every single case executes deterministically on identical
//    forced retained paths via ConstraintMode::TokenMask (while RuntimeInstrumentation::captureTargetLogits copies
//    100% unmodified raw pre-mask FP32 logits BEFORE sampling/masking!).
//  - Counts exact changed selected far-box IDs (`S=16` vs `S=1`) per retained row and runs BOTH live-selection
//    `unionHostileTree16` AND frozen-selection `unionFrozenTree16` (injecting `unionSeq`'s exact per-row attended
//    completed boxes via `#ifdef SPLASH_RUNTIME_INSTRUMENTATION`) to separate GEMM/split rounding from cutoff swaps!
//  - NOTE (4-layer KV scope): In this 4-layer fixture (layers 0..2 sliding, layer 3 sole global layer last), layer 3's
//    attention output does not feed a later layer's stored K/V; thus the 0 B [committed-32, committed) and
//    unionKv == stockKv [committed, committed+a) checks establish KV rollback and path-commit integrity for this
//    4-layer fixture.
//  - NOTE (hostile sibling scope): Test 10b perturbs rejected-sibling token IDs through normalized MuseGlimmerTarget
//    embeddings (`tokenNorm` in MuseGlimmerTarget.cpp), complementing direct unnormalized +-1e3 K/V sibling injection
//    in Tests 2, 2a-ext, 10-pre, and 10a!
void testFullModelS16RollbackVsSequential(metal::MetalBackend &backend) {
  constexpr uint32_t kHostileToken = 250u;
  constexpr uint32_t kStopMaskToken = 245u;
  constexpr uint32_t kBoxTokens = 16u;
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true,
                                                .alignedGlobalQk = false,
                                                .hostileTokenId = kHostileToken,
                                                .outputNormScale = 40.0F});
  const model::ModelDescriptor dcUnionDesc =
      model::withDcBox(synth.baseDescriptor, kBoxTokens, 32u, kv::DcBoxMode::Union);
  const model::ModelDescriptor dcAllDesc =
      model::withDcBox(synth.baseDescriptor, kBoxTokens, 0u, kv::DcBoxMode::All, 8192u);
  const uint32_t vocab = synth.baseLayout.vocabularySize;
  const uint32_t maskWords = (vocab + 31u) / 32u;

  auto singleTokenMaskRow = [&](uint32_t token) {
    std::vector<uint32_t> row(maskWords, 0u);
    row[token / 32u] = 1u << (token % 32u);
    return row;
  };
  auto appendMaskRow = [&](std::vector<uint32_t> &dst, std::optional<uint32_t> onlyToken) {
    const size_t base = dst.size();
    dst.resize(base + maskWords, onlyToken ? 0u : std::numeric_limits<uint32_t>::max());
    if (onlyToken) dst[base + (*onlyToken / 32u)] = 1u << (*onlyToken % 32u);
  };

  struct SeqSnapshot final {
    std::vector<std::vector<std::byte>> baseBytes;
    std::vector<std::vector<std::byte>> winBytes;
    std::vector<DcBoxLayerPair> boxes;
  };
  struct SeqChainResult final {
    std::vector<uint32_t> acceptedTokens; // length 16 (anchor + 15 next tokens)
    std::vector<std::vector<float>> logits; // length 16 (raw pre-mask FP32 logits)
    std::vector<model::RuntimeInstrumentation::DcBoxDecodeSelection> selections; // length 16 when captureSel=true
    std::unordered_map<uint32_t, SeqSnapshot> snaps; // keyed by a in {1,3,7,11,16}
  };

  auto captureSnap = [](MuseDcBoxHarness &h, uint32_t committed, uint32_t a, bool hasIndex) {
    SeqSnapshot snap;
    const auto pt = h.pageTable();
    const auto winOff = h.windowOffsets();
    const kv::Layout l = h.pages().layout();
    for (uint32_t pos = committed - kv::kPageTokens; pos < committed + a; ++pos) {
      const uint32_t pg = pos / kv::kPageTokens, tok = pos % kv::kPageTokens;
      snap.baseBytes.push_back(extractKvTokenBytes(h.pages(), pt[pg], 3u, tok, true));
      for (uint32_t wl = 0; wl < 3u; ++wl) {
        const uint32_t bp = l.blockPage(wl);
        snap.winBytes.push_back(extractKvTokenBytes(h.pages(), pt[pg] + winOff[bp - 1u], wl, tok, false));
      }
    }
    if (hasIndex) {
      for (uint32_t box = committed / kBoxTokens; box < (committed + a) / kBoxTokens; ++box) {
        const uint32_t pg = box / 2u, slot = box % 2u;
        const auto *p = reinterpret_cast<const DcBoxLayerPair *>(h.pages().indexSpans(pt[pg])[0].data()) + slot;
        snap.boxes.push_back(*p);
      }
    }
    return snap;
  };

  auto runConstrainedStep = [&](model::Runtime &executor, uint64_t reqId, const BatchPlan &dec,
                                std::span<const ModelBatchItem> items, std::span<const uint32_t> verifyMasks) {
    auto ticket = executor.submit(dec, items, nullptr);
    bool supplied = false;
    while (true) {
      ticket->advance();
      const auto asked = ticket->takeMaskRequests();
      if (!asked.empty()) {
        require(!supplied, "t10b duplicate mask request");
        const auto err = executor.provideMask(reqId, verifyMasks, {});
        require(!err.has_value(), "t10b provideMask verify failed: " + err.value_or(""));
        supplied = true;
        ticket->advance();
      }
      if (ticket->ready()) break;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const auto res = ticket->wait();
    require(res.size() == 1u && res[0].failure.empty(),
            "t10b constrained decode step failed: " + (res.empty() ? "empty" : res[0].failure));
    return res;
  };

  auto runSeqChain = [&](model::LoadedModel &loaded, kv::Format fmt, const std::vector<uint32_t> &prompt,
                         bool hasIndex, const std::vector<uint32_t> *forcedChain,
                         bool captureSel = false) -> SeqChainResult {
    const uint32_t committed = static_cast<uint32_t>(prompt.size());
    MuseDcBoxHarness h(backend, loaded, 1, committed + 32u, fmt);
    model::RuntimeContext ctx = h.context();
    ctx.lanes = 1;
    ctx.verifyRows = model::VerifyRows::All;
    model::Runtime executor(ctx);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    if (captureSel) model::RuntimeInstrumentation::captureDecodeDcBoxSelection(executor, true);
    model::RuntimeInstrumentation::forceStepRows(executor, 1u);

    engine::EngineRequest req{.id = 1,
                              .prompt = prompt,
                              .maxNewTokens = 18u,
                              .constraint = forcedChain ? ConstraintMode::TokenMask : ConstraintMode::None,
                              .flags = RequestIgnoreEndOfSequence};
    executor.beginColdRequest(req.modelView(), 0);
    const std::vector<uint32_t> pt(h.pageTable().begin(), h.pageTable().end());
    uint32_t anchorToken = 0;
    for (uint32_t pos = 0; pos < committed;) {
      const uint32_t take = std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, committed - pos);
      BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
      prefill.items.push_back({req.id, take, 0});
      std::vector<ModelBatchItem> items;
      items.push_back(h.windowed({req.id, pos, take, pt, 1}));
      items.back().inputTokens = std::span(prompt).subspan(pos, take);
      const auto res = executor.prefill(prefill, items);
      require(res.size() == 1u && res[0].failure.empty(), "t10b seq prefill failed");
      pos += take;
      if (pos == committed && !forcedChain) anchorToken = *res[0].firstToken;
    }
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    if (forcedChain) {
      anchorToken = (*forcedChain)[0];
      const auto initMask = singleTokenMaskRow(anchorToken);
      const auto err = executor.provideMask(req.id, initMask, {});
      require(!err.has_value(), "t10b seq initial provideMask failed: " + err.value_or(""));
      BatchPlan initPlan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::ApplyInitialMask};
      initPlan.items.push_back({req.id, 0});
      std::vector<ModelBatchItem> initItems;
      initItems.push_back(h.windowed({req.id, committed, 0, pt, 1}));
      const auto initRes = executor.decode(initPlan, initItems);
      require(initRes.size() == 1u && initRes[0].failure.empty(), "t10b seq initial selection failed");
      static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    }

    SeqChainResult out;
    out.acceptedTokens.push_back(anchorToken);
    for (uint32_t k = 0; k < 16u; ++k) {
      BatchPlan dec{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
      dec.items.push_back({req.id, 0});
      std::vector<ModelBatchItem> items;
      items.push_back(h.windowed({req.id, committed + k, 0, pt, 1}));
      if (forcedChain) {
        std::vector<uint32_t> verifyMasks;
        verifyMasks.reserve(2u * maskWords);
        appendMaskRow(verifyMasks, (*forcedChain)[k]);
        appendMaskRow(verifyMasks, k + 1u < 16u ? std::optional<uint32_t>((*forcedChain)[k + 1u]) : std::nullopt);
        static_cast<void>(runConstrainedStep(executor, req.id, dec, items, verifyMasks));
      } else {
        const auto res = executor.decode(dec, items);
        require(res.size() == 1u && res[0].failure.empty(), "t10b seq S=1 step failed");
      }
      const auto cap = model::RuntimeInstrumentation::takeTargetLogits(executor);
      require(cap.size() == 1u && cap[0].size() == vocab, "t10b missing seq S=1 logits");
      out.logits.push_back(cap[0]);
      if (captureSel) out.selections.push_back(model::RuntimeInstrumentation::takeDecodeDcBoxSelection(executor));
      if (k + 1u < 16u) {
        const uint32_t nextTok =
            forcedChain ? (*forcedChain)[k + 1u]
                        : static_cast<uint32_t>(std::max_element(cap[0].begin(), cap[0].end()) - cap[0].begin());
        out.acceptedTokens.push_back(nextTok);
      }
      const uint32_t aDone = k + 1u;
      if (aDone == 1u || aDone == 3u || aDone == 7u || aDone == 11u || aDone == 16u)
        out.snaps[aDone] = captureSnap(h, committed, aDone, hasIndex);
    }
    executor.end(req.id);
    return out;
  };

  struct Tree16Result final {
    std::vector<float> logits;
    SeqSnapshot snap;
    model::RuntimeInstrumentation::DcBoxDecodeSelection selection;
  };
  auto runTree16 = [&](model::LoadedModel &loaded, kv::Format fmt, const std::vector<uint32_t> &prompt, uint32_t a,
                       const std::vector<uint32_t> &acceptedSlots, const std::vector<uint32_t> &forcedChain,
                       const std::vector<SplashTreeRow> &treeRows, const std::vector<uint32_t> &treeTokens,
                       uint32_t expectedRetainedMask, bool hasIndex, bool captureSel = false,
                       const std::vector<std::pair<uint32_t, std::vector<uint32_t>>> *frozenRowBoxes = nullptr) {
    const uint32_t committed = static_cast<uint32_t>(prompt.size());
    MuseDcBoxHarness h(backend, loaded, 1, committed + 32u, fmt);
    model::RuntimeContext ctx = h.context();
    ctx.lanes = 1;
    ctx.verifyRows = model::VerifyRows::All;
    model::Runtime executor(ctx);
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    if (captureSel) model::RuntimeInstrumentation::captureDecodeDcBoxSelection(executor, true);
    model::RuntimeInstrumentation::forceStepRows(executor, 16u);
    engine::EngineRequest req{.id = 2,
                              .prompt = prompt,
                              .maxNewTokens = a + 2u,
                              .constraint = ConstraintMode::TokenMask,
                              .flags = RequestIgnoreEndOfSequence};
    executor.beginColdRequest(req.modelView(), 0);
    const std::vector<uint32_t> pt(h.pageTable().begin(), h.pageTable().end());
    for (uint32_t pos = 0; pos < committed;) {
      const uint32_t take = std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, committed - pos);
      BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
      prefill.items.push_back({req.id, take, 0});
      std::vector<ModelBatchItem> items;
      items.push_back(h.windowed({req.id, pos, take, pt, 1}));
      items.back().inputTokens = std::span(prompt).subspan(pos, take);
      const auto res = executor.prefill(prefill, items);
      require(res.size() == 1u && res[0].failure.empty(), "t10b tree prefill failed");
      pos += take;
    }
    static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    const auto initMask = singleTokenMaskRow(forcedChain[0]);
    const auto initErr = executor.provideMask(req.id, initMask, {});
    require(!initErr.has_value(), "t10b tree initial provideMask failed: " + initErr.value_or(""));
    {
      BatchPlan initPlan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::ApplyInitialMask};
      initPlan.items.push_back({req.id, 0});
      std::vector<ModelBatchItem> initItems;
      initItems.push_back(h.windowed({req.id, committed, 0, pt, 1}));
      const auto initRes = executor.decode(initPlan, initItems);
      require(initRes.size() == 1u && initRes[0].failure.empty(), "t10b tree initial selection failed");
      static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
    }

    // Force exact acceptance of `acceptedSlots[0..a-1]` via post-capture verify masks (raw target logits are captured
    // BEFORE sampling/masking!).
    std::vector<uint32_t> verifyMasks;
    verifyMasks.reserve(17u * maskWords);
    appendMaskRow(verifyMasks, forcedChain[0]); // row 0: anchor check
    std::array<std::optional<uint32_t>, 16u> rowForced{};
    for (uint32_t k = 0; k < a; ++k) {
      const uint32_t slot = acceptedSlots[k];
      rowForced[slot] = (k + 1u < a) ? forcedChain[k + 1u] : kStopMaskToken;
    }
    for (uint32_t s = 0; s < 16u; ++s) appendMaskRow(verifyMasks, rowForced[s]);

    model::RuntimeInstrumentation::replaceVerifyTree(executor, req.id, treeRows, treeTokens);
    if (frozenRowBoxes) model::RuntimeInstrumentation::freezeDecodeDcBoxSelection(executor, *frozenRowBoxes);
    BatchPlan dec{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    dec.items.push_back({req.id, 0});
    std::vector<ModelBatchItem> items;
    items.push_back(h.windowed({req.id, committed, 0, pt, 1}));
    static_cast<void>(runConstrainedStep(executor, req.id, dec, items, verifyMasks));
    const uint32_t gotRetained = model::RuntimeInstrumentation::lastRetainedRows(executor, 0);
    require(gotRetained == expectedRetainedMask,
            "t10b S=16 verify acceptance mask mismatch (fmt=" + std::string(kv::formatName(fmt)) +
                " committed=" + std::to_string(committed) + " a=" + std::to_string(a) +
                " hasIndex=" + std::to_string(hasIndex) + " got=" + std::to_string(gotRetained) +
                " expected=" + std::to_string(expectedRetainedMask) + ")");
    const auto cap = model::RuntimeInstrumentation::takeTargetLogits(executor);
    require(cap.size() == 1u && cap[0].size() == 16u * vocab, "t10b missing S=16 logits");
    SeqSnapshot snap = captureSnap(h, committed, a, hasIndex);
    auto sel = captureSel ? model::RuntimeInstrumentation::takeDecodeDcBoxSelection(executor)
                          : model::RuntimeInstrumentation::DcBoxDecodeSelection{};
    executor.end(req.id);
    return Tree16Result{cap[0], std::move(snap), std::move(sel)};
  };

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    const bool isInt8 = fmt == kv::Format::Int8;
    model::LoadedModel stockLoaded = model::loadModel(backend, synth.root, synth.baseDescriptor);
    model::LoadedModel allLoaded = model::loadModel(backend, synth.root, dcAllDesc);
    model::LoadedModel unionLoaded = model::loadModel(backend, synth.root, dcUnionDesc);

    float minStockDiff = 1e9f, maxStockDiff = 0.0f;
    double minStockKl = 1e9, maxStockKl = 0.0;
    float worstAllVsStockS1 = 0.0f, worstAllVsStockS16 = 0.0f;
    double worstAllVsStockKl = 0.0;
    float worstAllDiff = 0.0f, worstFrozenUnionDiff = 0.0f, worstUnionDiff = 0.0f;
    float worstAllExcessDiff = 0.0f, worstFrozenUnionExcessDiff = 0.0f, worstUnionExcessDiff = 0.0f;
    double worstAllKl = 0.0, worstFrozenUnionKl = 0.0, worstUnionKl = 0.0;
    uint32_t maxSwappedFarBoxes = 0u, maxHotDropRows = 0u;
    float worstUnionHcDiff = 0.0f;
    double worstUnionHcKl = 0.0;
    uint32_t maxStockKvUlp = 0u, maxUnionKvUlp = 0u, maxStockKvBytes = 0u, maxUnionKvBytes = 0u;
    float maxStockKvVal = 0.0f, maxUnionKvVal = 0.0f, maxBoxBoundDiff = 0.0f;
    uint32_t totalVerifiedCases = 0u;

    for (const uint32_t committed : {4157u, 4158u, 4159u}) {
      // Unfiltered fixed deterministic prompt (ZERO top-2 margin filter, ZERO prompt salt search!).
      std::vector<uint32_t> prompt(committed);
      for (uint32_t i = 0; i < committed; ++i) prompt[i] = 1 + (i * 19u + 7u) % 240u;
      const SeqChainResult stockSeq = runSeqChain(stockLoaded, fmt, prompt, false, nullptr, false);
      const SeqChainResult allSeq = runSeqChain(allLoaded, fmt, prompt, true, &stockSeq.acceptedTokens, false);
      const SeqChainResult unionSeq = runSeqChain(unionLoaded, fmt, prompt, true, &stockSeq.acceptedTokens, true);
      require(stockSeq.acceptedTokens == allSeq.acceptedTokens && stockSeq.acceptedTokens == unionSeq.acceptedTokens,
              "t10b forced sequential S=1 chain mismatch");
      require(unionSeq.selections.size() == 16u, "t10b unionSeq missing decode DC-Box selections");

      for (const uint32_t a : {1u, 3u, 7u, 11u, 16u}) @autoreleasepool {
        std::vector<uint32_t> acceptedSlots;
        if (a == 1u) acceptedSlots = {0u};
        else if (a == 3u) acceptedSlots = {0u, 5u, 12u};
        else if (a == 7u) acceptedSlots = {0u, 2u, 4u, 7u, 9u, 13u, 15u};
        else if (a == 11u) acceptedSlots = {0u, 1u, 3u, 4u, 6u, 8u, 10u, 11u, 13u, 14u, 15u};
        else {
          acceptedSlots.resize(16u);
          std::iota(acceptedSlots.begin(), acceptedSlots.end(), 0u);
        }
        uint32_t expectedRetainedMask = 0u;
        for (uint32_t s : acceptedSlots) expectedRetainedMask |= 1u << s;

        std::vector<SplashTreeRow> treeRows(16u);
        std::vector<uint32_t> hostileTokens(16u, kHostileToken), cleanTokens(16u, 1u);
        uint32_t anc = 0u;
        for (uint32_t k = 0; k < a; ++k) {
          const uint32_t slot = acceptedSlots[k];
          anc |= 1u << slot;
          treeRows[slot] = {.ancestors = anc,
                            .parent = static_cast<uint16_t>(k ? acceptedSlots[k - 1u] : 0u),
                            .depth = static_cast<uint16_t>(k)};
          hostileTokens[slot] = stockSeq.acceptedTokens[k];
          cleanTokens[slot] = stockSeq.acceptedTokens[k];
        }
        for (uint32_t s = 0; s < 16u; ++s) {
          if ((expectedRetainedMask >> s) & 1u) continue;
          treeRows[s] = {.ancestors = 1u | (1u << s), .parent = 0u, .depth = 1u};
          hostileTokens[s] = kHostileToken;
          uint32_t benign = 1u + (s * 7u + 3u) % 200u;
          if (benign == stockSeq.acceptedTokens[0] || (a > 1u && benign == stockSeq.acceptedTokens[1]) ||
              benign == kStopMaskToken)
            benign = 205u + s;
          cleanTokens[s] = benign;
        }

        const auto stockTreeRes = runTree16(stockLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens,
                                            treeRows, hostileTokens, expectedRetainedMask, false);
        const auto &stockTreeLogits = stockTreeRes.logits;
        const auto &stockTreeSnap = stockTreeRes.snap;
        const auto allCleanRes = runTree16(allLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens, treeRows,
                                           cleanTokens, expectedRetainedMask, true);
        const auto &allCleanLogits = allCleanRes.logits;
        const auto &allCleanSnap = allCleanRes.snap;
        const auto allTreeRes = runTree16(allLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens, treeRows,
                                          hostileTokens, expectedRetainedMask, true);
        const auto &allTreeLogits = allTreeRes.logits;
        const auto &allTreeSnap = allTreeRes.snap;
        const auto unionCleanRes = runTree16(unionLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens,
                                             treeRows, cleanTokens, expectedRetainedMask, true, /*captureSel=*/true);
        const auto &unionCleanLogits = unionCleanRes.logits;
        const auto &unionCleanSnap = unionCleanRes.snap;
        const auto unionHostileRes = runTree16(unionLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens,
                                               treeRows, hostileTokens, expectedRetainedMask, true);
        const auto &unionHostileLogits = unionHostileRes.logits;
        const auto &unionHostileSnap = unionHostileRes.snap;

        // Count exact changed selected far-box IDs (S=16 vs S=1) per retained row and build exact frozen-selection
        // override reproducing unionSeq's attended completed boxes [farBegin, bComp_tree) for retained rows 0..a-1!
        const auto &treeSel = unionCleanRes.selection;
        require(treeSel.rows == 16u && treeSel.selectedFarBoxes.size() == 16u,
                "t10b unionCleanTree16 missing captured decode DC-Box selections");
        uint32_t caseSwappedFarMax = 0u, caseSwappedFarSum = 0u, caseHotDropRows = 0u;
        std::vector<std::pair<uint32_t, std::vector<uint32_t>>> frozenRowBoxes;
        frozenRowBoxes.reserve(a);
        for (uint32_t r = 0; r < a; ++r) {
          const uint32_t slot = acceptedSlots[r];
          const auto &s1Sel = unionSeq.selections[r];
          require(s1Sel.rows == 1u && s1Sel.selectedFarBoxes.size() == 1u, "t10b unionSeq step missing selection");
          const auto &s1Far = s1Sel.selectedFarBoxes[0];
          const auto &s16Far = treeSel.selectedFarBoxes[slot];
          uint32_t swapped = 0u;
          for (const uint32_t b : s16Far) {
            if (!std::ranges::binary_search(s1Far, b)) ++swapped;
          }
          caseSwappedFarMax = std::max(caseSwappedFarMax, swapped);
          caseSwappedFarSum += swapped;
          if (s1Sel.farEnd > treeSel.farEnd) {
            for (uint32_t hb = treeSel.farEnd; hb < s1Sel.farEnd; ++hb)
              if (!std::ranges::binary_search(s1Far, hb)) ++caseHotDropRows;
          }
          // Frozen attended completed boxes in [treeSel.farBegin, treeSel.completedBoxes) matching S=1 step r.
          std::vector<uint32_t> frozenBoxes;
          for (const uint32_t b : s1Far)
            if (b >= treeSel.farBegin && b < treeSel.completedBoxes) frozenBoxes.push_back(b);
          for (uint32_t b = s1Sel.farEnd; b < treeSel.completedBoxes; ++b) frozenBoxes.push_back(b);
          frozenRowBoxes.emplace_back(slot, std::move(frozenBoxes));
        }
        maxSwappedFarBoxes = std::max(maxSwappedFarBoxes, caseSwappedFarMax);
        maxHotDropRows = std::max(maxHotDropRows, caseHotDropRows);

        const auto unionFrozenRes = runTree16(unionLoaded, fmt, prompt, a, acceptedSlots, stockSeq.acceptedTokens,
                                              treeRows, cleanTokens, expectedRetainedMask, true, /*captureSel=*/false,
                                              &frozenRowBoxes);
        const auto &unionFrozenLogits = unionFrozenRes.logits;

        // 1. Hostile S=16 vs Clean S=16:
        //    - DcBoxMode::All (identical 4-row block list): exact 0.0 logit diff, 0.0 KL, 0-byte PageStorage diff!
        //    - DcBoxMode::Union (K_far=32 < M=127): exact 0-byte PageStorage diff, and tiny multi-split tile-boundary
        //      rounding only when rejected siblings alter the 4-row unioned list length `count`.
        float caseAllHostileCleanDiff = 0.0f, caseUnionHostileCleanDiff = 0.0f;
        double caseAllHostileCleanKl = 0.0, caseUnionHostileCleanKl = 0.0;
        for (uint32_t r = 0; r < a; ++r) {
          const uint32_t slot = acceptedSlots[r];
          const std::span<const float> ahL(allTreeLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> acL(allCleanLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> uhL(unionHostileLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> ucL(unionCleanLogits.data() + size_t(slot) * vocab, vocab);
          for (uint32_t v = 0; v < vocab; ++v) {
            caseAllHostileCleanDiff = std::max(caseAllHostileCleanDiff, std::abs(ahL[v] - acL[v]));
            caseUnionHostileCleanDiff = std::max(caseUnionHostileCleanDiff, std::abs(uhL[v] - ucL[v]));
          }
          caseAllHostileCleanKl = std::max(caseAllHostileCleanKl, klDivergence(acL, ahL));
          caseUnionHostileCleanKl = std::max(caseUnionHostileCleanKl, klDivergence(ucL, uhL));
        }
        require(caseAllHostileCleanDiff == 0.0f && caseAllHostileCleanKl == 0.0 &&
                    allTreeSnap.baseBytes == allCleanSnap.baseBytes && allTreeSnap.winBytes == allCleanSnap.winBytes,
                "t10b All hostile S=16 altered clean S=16 logit or PageStorage");
        require(caseUnionHostileCleanDiff <= kUnionHostileCleanSplitMaxLogitDiff &&
                    caseUnionHostileCleanKl <= kUnionHostileCleanSplitMaxKl,
                "t10b Union hostile vs clean S=16 exceeded multi-split tile-boundary rounding bound");
        if (a == 16u)
          require(caseUnionHostileCleanDiff == 0.0f && caseUnionHostileCleanKl == 0.0,
                  "t10b Union a=16 (no rejected siblings) must have 0.0 hostile vs clean diff");
        worstUnionHcDiff = std::max(worstUnionHcDiff, caseUnionHostileCleanDiff);
        worstUnionHcKl = std::max(worstUnionHcKl, caseUnionHostileCleanKl);
        require(unionHostileSnap.baseBytes == unionCleanSnap.baseBytes &&
                    unionHostileSnap.winBytes == unionCleanSnap.winBytes &&
                    unionHostileSnap.boxes.size() == unionCleanSnap.boxes.size(),
                "t10b Union hostile vs clean S=16 PageStorage diff != 0 bytes");
        for (size_t i = 0; i < unionHostileSnap.boxes.size(); ++i)
          require(std::memcmp(&unionHostileSnap.boxes[i], &unionCleanSnap.boxes[i], sizeof(DcBoxLayerPair)) == 0,
                  "t10b Union hostile vs clean S=16 DcBoxLayerPair diff != 0 bytes");

        // 2. Matched S=1 & S=16 DcBoxMode::All vs stock Flags-Off + paired S=16 vs S=1 controls (live & frozen)!
        float caseStockDiff = 0.0f, caseAllDiff = 0.0f, caseFrozenUnionDiff = 0.0f, caseUnionDiff = 0.0f;
        double caseStockKl = 0.0, caseAllKl = 0.0, caseFrozenUnionKl = 0.0, caseUnionKl = 0.0;
        float caseAllVsStockS1 = 0.0f, caseAllVsStockS16 = 0.0f;
        double caseAllVsStockKl = 0.0;
        for (uint32_t r = 0; r < a; ++r) {
          float ds1 = 0.0f;
          for (uint32_t v = 0; v < vocab; ++v)
            ds1 = std::max(ds1, std::abs(stockSeq.logits[r][v] - allSeq.logits[r][v]));
          const double klAllS1 = klDivergence(stockSeq.logits[r], allSeq.logits[r]);
          caseAllVsStockS1 = std::max(caseAllVsStockS1, ds1);
          caseAllVsStockKl = std::max(caseAllVsStockKl, klAllS1);
          const uint32_t slot = acceptedSlots[r];
          const std::span<const float> s16(stockTreeLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> a16(allTreeLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> f16(unionFrozenLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> u16(unionHostileLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> s1(stockSeq.logits[r]);
          const std::span<const float> a1(allSeq.logits[r]);
          const std::span<const float> u1(unionSeq.logits[r]);

          float dAllVsStock = 0.0f, dStock = 0.0f, dAll = 0.0f, dFrozen = 0.0f, dUnion = 0.0f;
          for (uint32_t v = 0; v < vocab; ++v) {
            dAllVsStock = std::max(dAllVsStock, std::abs(s16[v] - a16[v]));
            dStock = std::max(dStock, std::abs(s16[v] - s1[v]));
            dAll = std::max(dAll, std::abs(a16[v] - a1[v]));
            dFrozen = std::max(dFrozen, std::abs(f16[v] - u1[v]));
            dUnion = std::max(dUnion, std::abs(u16[v] - u1[v]));
          }
          const double klAllVsStock = klDivergence(s16, a16);
          const double klStock = klDivergence(s1, s16);
          const double klAll = klDivergence(a1, a16);
          const double klFrozen = klDivergence(u1, f16);
          const double klUnion = klDivergence(u1, u16);

          caseAllVsStockS16 = std::max(caseAllVsStockS16, dAllVsStock);
          caseAllVsStockKl = std::max(caseAllVsStockKl, klAllVsStock);
          worstAllVsStockS1 = std::max(worstAllVsStockS1, ds1);
          worstAllVsStockS16 = std::max(worstAllVsStockS16, dAllVsStock);
          worstAllVsStockKl = std::max(worstAllVsStockKl, std::max(klAllS1, klAllVsStock));

          caseStockDiff = std::max(caseStockDiff, dStock);
          caseAllDiff = std::max(caseAllDiff, dAll);
          caseFrozenUnionDiff = std::max(caseFrozenUnionDiff, dFrozen);
          caseUnionDiff = std::max(caseUnionDiff, dUnion);
          caseStockKl = std::max(caseStockKl, klStock);
          caseAllKl = std::max(caseAllKl, klAll);
          caseFrozenUnionKl = std::max(caseFrozenUnionKl, klFrozen);
          caseUnionKl = std::max(caseUnionKl, klUnion);
        }
        const float caseAllExcess = caseAllDiff - caseStockDiff;
        const float caseFrozenExcess = caseFrozenUnionDiff - caseStockDiff;
        const float caseUnionExcess = caseUnionDiff - caseStockDiff;
        minStockDiff = std::min(minStockDiff, caseStockDiff);
        maxStockDiff = std::max(maxStockDiff, caseStockDiff);
        minStockKl = std::min(minStockKl, caseStockKl);
        maxStockKl = std::max(maxStockKl, caseStockKl);
        worstAllDiff = std::max(worstAllDiff, caseAllDiff);
        worstFrozenUnionDiff = std::max(worstFrozenUnionDiff, caseFrozenUnionDiff);
        worstUnionDiff = std::max(worstUnionDiff, caseUnionDiff);
        worstAllExcessDiff = std::max(worstAllExcessDiff, std::max(0.0f, caseAllExcess));
        worstFrozenUnionExcessDiff = std::max(worstFrozenUnionExcessDiff, std::max(0.0f, caseFrozenExcess));
        worstUnionExcessDiff = std::max(worstUnionExcessDiff, std::max(0.0f, caseUnionExcess));
        worstAllKl = std::max(worstAllKl, caseAllKl);
        worstFrozenUnionKl = std::max(worstFrozenUnionKl, caseFrozenUnionKl);
        worstUnionKl = std::max(worstUnionKl, caseUnionKl);

        // 3. Physical PageStorage [committed - 32, committed + a) vs sequential S=1:
        //    - [committed - 32, committed): exact 0-byte diff for stock, All, and Union!
        //    - [committed, committed + a): bounded by paired stock Flags-Off S=16 vs S=1 QKV GEMM ULP/val diff!
        const SeqSnapshot &stockSeqSnap = stockSeq.snaps.at(a);
        const SeqSnapshot &allSeqSnap = allSeq.snaps.at(a);
        const SeqSnapshot &unionSeqSnap = unionSeq.snaps.at(a);
        for (uint32_t i = 0; i < kv::kPageTokens; ++i) {
          require(stockTreeSnap.baseBytes[i] == stockSeqSnap.baseBytes[i] &&
                      allTreeSnap.baseBytes[i] == allSeqSnap.baseBytes[i] &&
                      unionHostileSnap.baseBytes[i] == unionSeqSnap.baseBytes[i],
                  "t10b pre-existing [committed-32,committed) Base KV altered by S=16");
          for (uint32_t wl = 0; wl < 3u; ++wl) {
            const size_t wi = size_t(i) * 3u + wl;
            require(stockTreeSnap.winBytes[wi] == stockSeqSnap.winBytes[wi] &&
                        allTreeSnap.winBytes[wi] == allSeqSnap.winBytes[wi] &&
                        unionHostileSnap.winBytes[wi] == unionSeqSnap.winBytes[wi],
                    "t10b pre-existing [committed-32,committed) Window KV altered by S=16");
          }
        }
        uint32_t caseStockUlp = 0u, caseUnionUlp = 0u, caseStockBytes = 0u, caseUnionBytes = 0u;
        float caseStockVal = 0.0f, caseUnionVal = 0.0f;
        for (uint32_t k = 0; k < a; ++k) {
          const size_t bi = kv::kPageTokens + k;
          const auto sdB =
              compareKvTokenBytes(stockTreeSnap.baseBytes[bi], stockSeqSnap.baseBytes[bi], isInt8, kKvHeads, kHeadDim);
          const auto udB = compareKvTokenBytes(unionHostileSnap.baseBytes[bi], unionSeqSnap.baseBytes[bi], isInt8,
                                               kKvHeads, kHeadDim);
          caseStockUlp = std::max(caseStockUlp, sdB.maxCodeUlp);
          caseStockVal = std::max(caseStockVal, sdB.maxValDiff);
          caseStockBytes += sdB.diffBytes;
          caseUnionUlp = std::max(caseUnionUlp, udB.maxCodeUlp);
          caseUnionVal = std::max(caseUnionVal, udB.maxValDiff);
          caseUnionBytes += udB.diffBytes;
          for (uint32_t wl = 0; wl < 3u; ++wl) {
            const size_t wi = size_t(bi) * 3u + wl;
            const auto sdW =
                compareKvTokenBytes(stockTreeSnap.winBytes[wi], stockSeqSnap.winBytes[wi], isInt8, kKvHeads, kHeadDim);
            const auto udW = compareKvTokenBytes(unionHostileSnap.winBytes[wi], unionSeqSnap.winBytes[wi], isInt8,
                                                 kKvHeads, kHeadDim);
            caseStockUlp = std::max(caseStockUlp, sdW.maxCodeUlp);
            caseStockVal = std::max(caseStockVal, sdW.maxValDiff);
            caseStockBytes += sdW.diffBytes;
            caseUnionUlp = std::max(caseUnionUlp, udW.maxCodeUlp);
            caseUnionVal = std::max(caseUnionVal, udW.maxValDiff);
            caseUnionBytes += udW.diffBytes;
          }
        }
        maxStockKvUlp = std::max(maxStockKvUlp, caseStockUlp);
        maxUnionKvUlp = std::max(maxUnionKvUlp, caseUnionUlp);
        maxStockKvVal = std::max(maxStockKvVal, caseStockVal);
        maxUnionKvVal = std::max(maxUnionKvVal, caseUnionVal);
        maxStockKvBytes = std::max(maxStockKvBytes, caseStockBytes);
        maxUnionKvBytes = std::max(maxUnionKvBytes, caseUnionBytes);

        // Compare completed DcBoxLayerPair records against sequential S=1 (exact flags match + tight bound diff).
        require(unionHostileSnap.boxes.size() == unionSeqSnap.boxes.size(), "t10b DcBoxLayerPair count mismatch");
        auto halfToFloat = [](uint16_t h) {
          __fp16 f;
          std::memcpy(&f, &h, sizeof(f));
          return float(f);
        };
        float caseBoxBoundDiff = 0.0f, caseBoxScale = 0.0f;
        for (size_t i = 0; i < unionHostileSnap.boxes.size(); ++i) {
          const DcBoxLayerPair &hb = unionHostileSnap.boxes[i], &sb = unionSeqSnap.boxes[i];
          require(hb.flags == sb.flags, "t10b completed DcBoxLayerPair flags diverged vs seq S=1");
          for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
            const float hs = halfToFloat(hb.scale[kh]), ss = halfToFloat(sb.scale[kh]);
            caseBoxScale = std::max(caseBoxScale, std::max(hs, ss));
            for (uint32_t d = 0; d < kHeadDim; ++d) {
              caseBoxBoundDiff =
                  std::max(caseBoxBoundDiff, std::abs(float(hb.b_min[kh][d]) * hs - float(sb.b_min[kh][d]) * ss));
              caseBoxBoundDiff =
                  std::max(caseBoxBoundDiff, std::abs(float(hb.b_max[kh][d]) * hs - float(sb.b_max[kh][d]) * ss));
            }
          }
        }
        maxBoxBoundDiff = std::max(maxBoxBoundDiff, caseBoxBoundDiff);

        std::cout << "  T10B_CASE fmt=" << kv::formatName(fmt) << " committed=" << committed << " a=" << a
                  << " allHC=" << caseAllHostileCleanDiff << "/0B"
                  << " unionHC=" << caseUnionHostileCleanDiff << "/KL=" << caseUnionHostileCleanKl << "/0B"
                  << " swappedFar=" << caseSwappedFarMax << "(sum=" << caseSwappedFarSum << ")/32"
                  << " hotDropRows=" << caseHotDropRows
                  << " stockS16vS1=" << caseStockDiff << " stockKL=" << caseStockKl
                  << " allS16vS1=" << caseAllDiff << " allExcess=" << caseAllExcess << " allKL=" << caseAllKl
                  << " frozenS16vS1=" << caseFrozenUnionDiff << " frozenExcess=" << caseFrozenExcess
                  << " frozenKL=" << caseFrozenUnionKl
                  << " unionS16vS1=" << caseUnionDiff << " unionExcess=" << caseUnionExcess << " unionKL=" << caseUnionKl
                  << " allVsStockS1=" << caseAllVsStockS1 << " allVsStockS16=" << caseAllVsStockS16
                  << " allVsStockKL=" << caseAllVsStockKl
                  << " stockKv=" << caseStockVal << "/ulp=" << caseStockUlp << "/diffB=" << caseStockBytes
                  << " unionKv=" << caseUnionVal << "/ulp=" << caseUnionUlp << "/diffB=" << caseUnionBytes
                  << " boxBoundDiff=" << caseBoxBoundDiff << '\n';

        require(caseAllVsStockS1 <= kAllSelectedIndependentMaxLogitDiff &&
                    caseAllVsStockS16 <= kAllSelectedIndependentMaxLogitDiff &&
                    caseAllVsStockKl <= kAllSelectedIndependentMaxKl,
                "t10b All vs Flags-Off exceeded raw bound");
        require(caseAllDiff <= caseStockDiff + kFullModelPairedAllExcessMaxLogitDiff &&
                    caseAllKl <= std::max(kFullModelPairedAllKlFloor, kFullModelPairedAllKlRatio * caseStockKl),
                "t10b All S=16 vs S=1 exceeded paired stock Flags-Off raw envelope");
        require(caseFrozenUnionDiff <= caseStockDiff + kFullModelPairedFrozenUnionExcessMaxLogitDiff &&
                    caseFrozenUnionKl <=
                        std::max(kFullModelPairedFrozenUnionKlFloor, kFullModelPairedFrozenUnionKlRatio * caseStockKl),
                "t10b Frozen-Selection Union S=16 vs S=1 exceeded paired stock Flags-Off raw envelope");
        require(caseUnionDiff <= caseStockDiff + kFullModelPairedUnionExcessMaxLogitDiff &&
                    caseUnionKl <= std::max(kFullModelPairedUnionKlFloor, kFullModelPairedUnionKlRatio * caseStockKl),
                "t10b Union S=16 vs S=1 exceeded paired stock Flags-Off raw envelope");
        require(caseUnionVal <= caseStockVal + kFullModelKvValMargin &&
                    caseUnionUlp <= caseStockUlp + kFullModelKvUlpMargin,
                "t10b newly accepted [committed,committed+a) Union KV diff exceeded paired stock Flags-Off QKV GEMM "
                "envelope");
        require(caseBoxBoundDiff <= caseStockVal + 2.0f * caseBoxScale + 1.0e-3f,
                "t10b completed DcBoxLayerPair bound diff exceeded stock QKV GEMM + outward-INT8 envelope");
        ++totalVerifiedCases;
      }
    }
    std::cout << "  Test 10b unfiltered independent-head 40.0F (" << kv::formatName(fmt) << ", " << totalVerifiedCases
              << " cases, M=127>K_far=32): allHC=0.0/0B unionHC<=" << worstUnionHcDiff << "(KL<=" << worstUnionHcKl
              << ")/0B | swappedFarMax=" << maxSwappedFarBoxes << "/32 hotDropRowsMax=" << maxHotDropRows
              << " | AllVsFlagsOff(S1=" << worstAllVsStockS1
              << ",S16=" << worstAllVsStockS16 << ",KL=" << worstAllVsStockKl << ") | pairedFlagsOff S16vsS1=["
              << minStockDiff << "," << maxStockDiff << "] KL=[" << minStockKl << "," << maxStockKl
              << "] | worstAll=" << worstAllDiff << "(excess=" << worstAllExcessDiff << ",KL=" << worstAllKl
              << ") worstFrozenUnion=" << worstFrozenUnionDiff << "(excess=" << worstFrozenUnionExcessDiff
              << ",KL=" << worstFrozenUnionKl << ") worstLiveUnion=" << worstUnionDiff
              << "(excess=" << worstUnionExcessDiff << ",KL=" << worstUnionKl
              << ") | KV val(stock=" << maxStockKvVal << "/ulp=" << maxStockKvUlp << "/diffB=" << maxStockKvBytes
              << ", union=" << maxUnionKvVal << "/ulp=" << maxUnionKvUlp << "/diffB=" << maxUnionKvBytes
              << ", boxBoundDiff=" << maxBoxBoundDiff << ")\n";
  }
  std::cout << "muse_dcbox_spill_test: Test 10b unfiltered independent-head 40.0F rollback & paired Flags-Off PASS\n";
}

// Test 10c: Real engine::Engine + Cache + SlotFile + DiskBudget page-boundary (p = 4159 -> 4160, page 129 -> 130,
// above densePages = 64 + windowPages = 64 = 128 pages!) rejected-write proof with ZERO test-only cache.pollTransfers()
// calls during Turn 1 or Turn 2 execution/teardown:
//  - Turn 1 prefills 4,129 tokens (publishes 129 full pages [0..128], draining write-through purely through
//    Engine::tick() + kvTier.poll(), then spills page 64 to PageForm::Index -> spilledPages >= 1!).
//  - Turn 2 runs normal Engine::tick() + kvTier.poll() (ZERO test-only cache.pollTransfers() drain; S=16 uses
//    ConstraintMode::TokenMask to force the exact accepted chain) at committed in {4157, 4158, 4159}:
//    * When committed + a < 4160: DiskBudget::writtenBytes() delta == 0 (even though 16-a hostile rejected rows cross
//      4160 into page 130!).
//    * When committed + a >= 4160: DiskBudget::writtenBytes() delta > 0 and equals sequential S=1 to the exact byte
//      (rejected_written_bytes == 0)!
void testEnginePageBoundaryRejectedWriteProof(metal::MetalBackend &backend) {
  constexpr uint32_t kHostileToken = 250u;
  constexpr uint32_t kBoxTokens = 16u;
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true,
                                                .alignedGlobalQk = true,
                                                .hostileTokenId = kHostileToken,
                                                .outputNormScale = 40.0F});
  const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, kBoxTokens, 32u, kv::DcBoxMode::Union);

  struct Case final {
    uint32_t committed;
    uint32_t a;
  };
  // Non-crossing: (4157,1)->4158, (4158,1)->4159; Crossing: (4159,1)->4160, (4157,3)->4160, (4159,11)->4170.
  const std::array<Case, 5> cases{{{4157u, 1u}, {4158u, 1u}, {4159u, 1u}, {4157u, 3u}, {4159u, 11u}}};

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);
    const kv::Layout layout = loaded.targetKvLayout(fmt);
    const kv::SlotFormat slotFormat(layout);
    const uint32_t extentPages = layout.extentAlignmentPages();

    for (const Case c : cases) @autoreleasepool {
      std::vector<uint32_t> prompt2(c.committed);
      for (uint32_t i = 0; i < c.committed; ++i) prompt2[i] = 1 + (i * 19 + 7) % 240;
      // 4,129 tokens = 129*32 + 1 -> publishes all 129 full blocks [0..128] + state at 4,128 (page 64 spills!).
      std::vector<uint32_t> prompt1(prompt2.begin(), prompt2.begin() + 4129u);

      auto runEngineCase = [&](bool useS16, std::vector<uint32_t> *outGreedyChain,
                               const std::vector<uint32_t> *acceptedChain) -> uint64_t {
        engine::MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                   engine::queryHostMemory, 0);
        test::ClaimScope claim(gov, engine::ClaimClass::Floor);
        ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
        const uint32_t fullExtents = (512u + extentPages - 1u) / extentPages;
        const uint32_t totalPages = (fullExtents + 4u) * extentPages;
        kv::PageStorage kvPages(backend, gov.allocationAdmission(), layout, totalPages, extentPages);
        engine::KvPool pool(kvPages, fullExtents * extentPages);
        auto budget = std::make_shared<model::DiskBudget>(uint64_t{256} << 20);
        auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
        auto baseFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
        auto winFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
        engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
        engine::Cache cache(pool, &kvTier, budget,
                            engine::CacheSpillPolicy{kDcBoxDensePages, layout.windowPages(), true},
                            engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
        require(static_cast<bool>(pool.fillRunway(kv::PageForm::Index)), "t10c Index runway failed");
        model::QwenStateStorage states(backend, gov.allocationAdmission(),
                                       loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
        model::KvBlockCache blockCache(backend, gov.allocationAdmission(), layout, extentPages,
                                       {.shape = *dcDesc.capabilities.sparseKv,
                                        .targetBytes = uint64_t{8} << 20,
                                        .readers = readers,
                                        .format = slotFormat,
                                        .lanes = 1});
        model::KvHistoryStream historyStream(backend, gov.allocationAdmission(), layout, extentPages, readers,
                                             slotFormat, 1);
        model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
        ctx.blockCache = &blockCache;
        ctx.historyStream = &historyStream;
        ctx.lanes = 1;
        ctx.verifyRows = model::VerifyRows::All;
        model::Runtime exec(ctx);
        model::RuntimeInstrumentation::forceStepRows(exec, 1u);

        engine::EngineConfig cfg;
        cfg.maxContext = 8192u;
        cfg.vocabularySize = synth.baseLayout.vocabularySize;
        cfg.governor = &gov;
        cfg.spill = {.capable = true,
                     .always = true,
                     .denseTokens = kDcBoxDenseTokens,
                     .geometry = {.fullPageBytes = kvPages.extentBytes(kv::PageForm::Full) / extentPages,
                                  .indexPageBytes = kvPages.extentBytes(kv::PageForm::Index) / extentPages,
                                  .slotBytes = slotFormat.payloadBytes(kv::Component::Base),
                                  .residentTokens = kDcBoxDenseTokens,
                                  .densePages = kDcBoxDensePages,
                                  .windowPages = layout.windowPages(),
                                  .groupPages = 16u}};
        SimpleEngineEvents ev;
        engine::Engine eng(cfg, cache, exec, ev);

        // Turn 1: prefill 4,129 tokens (129 full pages [0..128]), drain all 129 write-throughs purely through
        // Engine::tick() + kvTier.poll() (ZERO direct cache.pollTransfers() calls!), then spill page 64 to Index!
        runEngineTurn1AndDrainWrites(eng, kvTier, cache, ev, 1, prompt1, synth.baseLayout.vocabularySize, 129u,
                                     "t10c Turn 1");
        require(eng.idle() && !eng.commandInFlight(), "t10c Engine not idle after Turn 1");
        require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "t10c Turn 1 spillWritten failed");
        require(cache.spillSnapshot().spilledPages >= 1u,
                "t10c Turn 1 did not spill page 64 to PageForm::Index above densePages=64");
        require(cache.spillSnapshot().writeThroughPages == 129u,
                "t10c Turn 1 did not finish writing all 129 prefix pages [0..128] to SlotFile: got " +
                    std::to_string(cache.spillSnapshot().writeThroughPages));
        const auto snapBefore = cache.spillSnapshot();
        const uint64_t bytesBeforeTurn2 = budget->writtenBytes();

        // Turn 2: normal Engine::tick() + kvTier.poll() (ZERO direct cache.pollTransfers()!) extending to
        // c.committed (4157..4159) + decoding c.a tokens across p = 4159 -> 4160!
        constexpr uint32_t kStopMaskToken = 245u;
        uint32_t expectedMask = 0u;
        std::vector<uint32_t> slots;
        if (useS16) {
          require(acceptedChain && acceptedChain->size() >= c.a, "missing accepted chain for S=16");
          if (c.a == 1u) slots = {0u};
          else if (c.a == 3u) slots = {0u, 5u, 12u};
          else slots = {0u, 1u, 3u, 4u, 6u, 8u, 10u, 11u, 13u, 14u, 15u};
          for (uint32_t s : slots) expectedMask |= 1u << s;
          std::vector<SplashTreeRow> rows(16u);
          std::vector<uint32_t> toks(16u, kHostileToken);
          uint32_t anc = 0u;
          for (uint32_t k = 0; k < c.a; ++k) {
            const uint32_t s = slots[k];
            anc |= 1u << s;
            rows[s] = {.ancestors = anc,
                       .parent = static_cast<uint16_t>(k ? slots[k - 1u] : 0u),
                       .depth = static_cast<uint16_t>(k)};
            toks[s] = (*acceptedChain)[k];
          }
          for (uint32_t s = 0; s < 16u; ++s) {
            if ((expectedMask >> s) & 1u) continue;
            rows[s] = {.ancestors = 1u | (1u << s), .parent = 0u, .depth = 1u};
            toks[s] = kHostileToken;
          }
          model::RuntimeInstrumentation::forceStepRows(exec, 16u);
          model::RuntimeInstrumentation::replaceVerifyTree(exec, 2, rows, toks);
        } else {
          model::RuntimeInstrumentation::forceStepRows(exec, 1u);
        }

        eng.submit(engine::EngineRequest{.id = 2,
                                         .prompt = prompt2,
                                         .maxNewTokens = c.a + 1u,
                                         .constraint = useS16 ? ConstraintMode::TokenMask : ConstraintMode::None,
                                         .deadlineMilliseconds = 1e9,
                                         .flags = RequestIgnoreEndOfSequence});
        const uint32_t mWords = (synth.baseLayout.vocabularySize + 31u) / 32u;
        size_t handledMasks = ev.maskRequests.size();
        bool sentInit = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (!(ev.completedCount + ev.failedCount >= 2u && eng.idle() && !eng.commandInFlight() &&
                 cache.writesInFlight() == 0u && cache.transfersInFlight() == 0u)) {
          kvTier.poll();
          const double nowMs =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          static_cast<void>(eng.tick(nowMs));
          while (useS16 && handledMasks < ev.maskRequests.size()) {
            const auto &mr = ev.maskRequests[handledMasks++];
            if (mr.requestId != 2u) continue;
            if (!sentInit) {
              sentInit = true;
              std::vector<uint32_t> im(mWords, 0u);
              im[(*acceptedChain)[0] / 32u] = 1u << ((*acceptedChain)[0] % 32u);
              eng.provideMask(2u, im, {});
            } else {
              std::vector<uint32_t> vm;
              vm.reserve(17u * mWords);
              auto appendRow = [&](std::optional<uint32_t> tok) {
                const size_t base = vm.size();
                vm.resize(base + mWords, tok ? 0u : std::numeric_limits<uint32_t>::max());
                if (tok) vm[base + (*tok / 32u)] = 1u << (*tok % 32u);
              };
              appendRow((*acceptedChain)[0]); // anchor
              std::array<std::optional<uint32_t>, 16u> rowForced{};
              for (uint32_t k = 0; k < c.a; ++k)
                rowForced[slots[k]] = (k + 1u < c.a) ? (*acceptedChain)[k + 1u] : kStopMaskToken;
              for (uint32_t s = 0; s < 16u; ++s) appendRow(rowForced[s]);
              eng.provideMask(2u, vm, {});
            }
          }
          if (nowMs > 60000.0) throw std::runtime_error("engine timeout waiting for: t10c Turn 2");
          std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        require(ev.completedCount == 2u && ev.failedCount == 0u,
                "t10c Turn 2 failed: " + (ev.failureMessages.empty() ? "" : ev.failureMessages.begin()->second));
        if (useS16) {
          require(model::RuntimeInstrumentation::lastRetainedRows(exec, 0) == expectedMask,
                  "t10c Engine S=16 verify retained mask mismatch");
        } else if (outGreedyChain) {
          *outGreedyChain = ev.outputs.at(2); // [firstToken, dec0, dec1, ...] (length c.a + 1)
        }
        const auto snapAfter = cache.spillSnapshot();
        require(ev.starts.at(2) == 4128u && snapAfter.rewrites == snapBefore.rewrites,
                "t10c Turn 2 did not match exact 4,128-token prefix without rewrites: matched=" +
                    std::to_string(ev.starts.at(2)) + " rewrites=" + std::to_string(snapAfter.rewrites));
        return budget->writtenBytes() - bytesBeforeTurn2;
      };

      std::vector<uint32_t> s1Outputs;
      const uint64_t s1Delta = runEngineCase(false, &s1Outputs, nullptr);
      const uint64_t s16Delta = runEngineCase(true, nullptr, &s1Outputs);
      if (c.committed + c.a < 4160u) {
        require(s1Delta == 0u && s16Delta == 0u,
                "t10c Engine wrote SlotFile bytes when committed+a < 4160 (fmt=" + std::string(kv::formatName(fmt)) +
                    " committed=" + std::to_string(c.committed) + " a=" + std::to_string(c.a) +
                    "): s1Delta=" + std::to_string(s1Delta) + " s16Delta=" + std::to_string(s16Delta));
      } else {
        require(s1Delta > 0u && s16Delta == s1Delta,
                "t10c Engine SlotFile writtenBytes mismatch across page 129->130 boundary (fmt=" +
                    std::string(kv::formatName(fmt)) + " committed=" + std::to_string(c.committed) +
                    " a=" + std::to_string(c.a) + "): s1Delta=" + std::to_string(s1Delta) +
                    " s16Delta=" + std::to_string(s16Delta));
      }
      std::cout << "  Test 10c Engine boundary (" << kv::formatName(fmt) << " committed=" << c.committed
                << " a=" << c.a << " end=" << (c.committed + c.a) << "): s1WrittenDelta=" << s1Delta
                << " B, s16HostileWrittenDelta=" << s16Delta << " B (rejected_written_bytes=0, drain_free=true)\n";
    }
  }
  std::cout << "muse_dcbox_spill_test: Test 10c drain-free Engine+Cache+SlotFile page-boundary proof PASS\n";
}

void testAneSpilledKvPrefillAboveChunkBudget(metal::MetalBackend &backend) {
  constexpr uint32_t kTurn1Tokens = 4993u;
  constexpr uint32_t kPrompt13k = 13440u; // 4,992 reused + 8,448 uncached (> 8,192 grouped prefill budget)
  constexpr uint32_t kPrompt16k = 16384u; // 4,992 reused + 11,392 uncached (> 8,192 grouped prefill budget)
  constexpr uint32_t kMaxCtx = 20480u;
  constexpr uint32_t kChunkRows = model::ExecutionLimits::prefillTokenBudget;
  constexpr uint32_t kGroupRows = 4u * kChunkRows;
  SyntheticMuseModel synth(SyntheticMuseOptions{.layers = 8,
                                                .hiddenSize = 1024,
                                                .vocabularySize = 256,
                                                .intermediateSize = 1024,
                                                .normalizedQ4K = true});
  const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, 16, 128);
  model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);
  const kv::Layout layout = loaded.targetKvLayout(kv::Format::Int8);
  const kv::SlotFormat slotFormat(layout);
  const uint32_t extentPages = layout.extentAlignmentPages();

  std::vector<uint32_t> prompt16k(kPrompt16k);
  for (uint32_t i = 0; i < kPrompt16k; ++i) prompt16k[i] = 1u + (i * 17u + 5u) % 240u;
  const std::vector<uint32_t> prompt13k(prompt16k.begin(), prompt16k.begin() + kPrompt13k);

  auto runSpilledEngine = [&](const std::vector<uint32_t> &prompt, ops::AneFfn *ane, bool retireFirst,
                              uint32_t expectedCommandRows, uint32_t *outAneCommands,
                              uint64_t *outStreamPages) -> std::vector<uint32_t> {
    engine::MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                               engine::queryHostMemory, 0);
    test::ClaimScope claim(gov, engine::ClaimClass::Floor);
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    const uint32_t fullExtents =
        ((kMaxCtx / kv::kPageTokens + 256u) * layout.blockPages() + extentPages - 1u) / extentPages;
    const uint32_t totalPages = (fullExtents + 4u) * extentPages;
    kv::PageStorage kvPages(backend, gov.allocationAdmission(), layout, totalPages, extentPages);
    engine::KvPool pool(kvPages, fullExtents * extentPages);
    auto budget = std::make_shared<model::DiskBudget>(uint64_t{512} << 20);
    auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    auto baseFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
    auto winFile = std::make_shared<model::SlotFile>(
        model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
        model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
    engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
    engine::Cache cache(pool, &kvTier, budget,
                        engine::CacheSpillPolicy{kDcBoxDensePages, layout.windowPages(), true},
                        engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
    require(static_cast<bool>(pool.fillRunway(kv::PageForm::Index)), "ANE spill test Index runway failed");
    model::QwenStateStorage states(backend, gov.allocationAdmission(),
                                   loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
    model::KvBlockCache blockCache(backend, gov.allocationAdmission(), layout, extentPages,
                                   {.shape = *dcDesc.capabilities.sparseKv,
                                    .targetBytes = uint64_t{16} << 20,
                                    .readers = readers,
                                    .format = slotFormat,
                                    .lanes = 1});
    model::KvHistoryStream historyStream(backend, gov.allocationAdmission(), layout, extentPages, readers, slotFormat,
                                         2);
    model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
    ctx.blockCache = &blockCache;
    ctx.historyStream = &historyStream;
    ctx.aneFfn = ane;
    ctx.lanes = 1;
    ctx.verifyRows = model::VerifyRows::All;
    model::Runtime exec(ctx);

    if (retireFirst) {
      require(ane != nullptr, "retireFirst requires non-null AneFfn");
      const std::vector<uint32_t> probe(ops::AneFfn::kMinimumRows, 7u);
      engine::EngineRequest rp{.id = 999, .prompt = probe, .maxNewTokens = 1};
      cache.beginRequest(rp.id);
      require(cache.ensureTokens(rp.id, static_cast<uint32_t>(probe.size()) + 32u).granted(),
              "retire probe admission failed");
      exec.beginColdRequest(rp.modelView(), 0);
      const engine::PageTableView vp = cache.cutPageTable(rp.id);
      ModelBatchItem item{rp.id, 0, static_cast<uint32_t>(probe.size()), vp.pages, vp.revision};
      item.windowTables = vp.windows;
      item.inputTokens = probe;
      BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular, .passes = 1};
      plan.items.push_back({rp.id, static_cast<uint32_t>(probe.size()), 0});
      const auto r = exec.prefill(plan, std::span(&item, 1));
      require(r.size() == 1 && r[0].failure.empty() && ane->retired(), "failed to retire AneFfn cleanly");
      exec.end(rp.id);
      cache.endRequest(rp.id);
    }

    require(exec.commandLimits().commandRows == expectedCommandRows,
            "unexpected commandLimits().commandRows: got " + std::to_string(exec.commandLimits().commandRows) +
                " expected " + std::to_string(expectedCommandRows));
    if (retireFirst) {
      require(exec.commandLimits().minimumUnitRows == 1u,
              "retired AneFfn must reset minimumUnitRows to 1");
    }

    engine::EngineConfig cfg;
    cfg.maxContext = kMaxCtx;
    cfg.vocabularySize = synth.baseLayout.vocabularySize;
    cfg.governor = &gov;
    cfg.spill = {.capable = true,
                 .always = true,
                 .denseTokens = kDcBoxDenseTokens,
                 .geometry = {.fullPageBytes = kvPages.extentBytes(kv::PageForm::Full) / extentPages,
                              .indexPageBytes = kvPages.extentBytes(kv::PageForm::Index) / extentPages,
                              .slotBytes = slotFormat.payloadBytes(kv::Component::Base),
                              .residentTokens = kDcBoxDenseTokens,
                              .densePages = kDcBoxDensePages,
                              .windowPages = layout.windowPages(),
                              .groupPages = 16u}};
    SimpleEngineEvents ev;
    engine::Engine eng(cfg, cache, exec, ev);

    // Turn 1: prefill 4,993 tokens and spill cold pages to PageForm::Index so Turn 2 exercises live KvHistoryStream.
    const std::vector<uint32_t> turn1(prompt.begin(), prompt.begin() + kTurn1Tokens);
    runEngineTurn1AndDrainWrites(eng, kvTier, cache, ev, 1, turn1, synth.baseLayout.vocabularySize, 156u,
                                 "ANE spill Turn 1");
    require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "ANE spill Turn 1 spillWritten failed");
    require(cache.spillSnapshot().spilledPages >= 24u, "ANE spill Turn 1 did not spill pages to Index");

    // Turn 2: full prompt (> 8,192 uncached tokens) + 4-token decode with live KvHistoryStream + DC-Box.
    const uint64_t aneBefore = ane ? ane->served().commands : 0u;
    const uint64_t streamBefore = historyStream.stats().pages;
    engine::EngineRequest req{.id = 2,
                              .prompt = prompt,
                              .maxNewTokens = 4,
                              .sampling = {.temperature = 0.0f},
                              .deadlineMilliseconds = 1e9,
                              .flags = RequestIgnoreEndOfSequence};
    eng.submit(req);
    pumpEngineUntil(
        eng, &kvTier, [&] { return ev.completedCount + ev.failedCount >= 2u && eng.idle(); }, "ANE spill Turn 2");
    require(ev.completedCount == 2u && ev.failedCount == 0u,
            "ANE spill Turn 2 failed: " + (ev.failureMessages.empty() ? "" : ev.failureMessages.begin()->second));
    const uint32_t reused = ev.starts.at(2);
    require(reused >= kTurn1Tokens - 32u && prompt.size() - reused > kGroupRows,
            "ANE spill Turn 2 did not prefill > 8,192 uncached tokens over spilled prefix: reused=" +
                std::to_string(reused) + " total=" + std::to_string(prompt.size()));
    if (outAneCommands) *outAneCommands = static_cast<uint32_t>((ane ? ane->served().commands : 0u) - aneBefore);
    if (outStreamPages) *outStreamPages = historyStream.stats().pages - streamBefore;
    return ev.outputs.at(2);
  };

  // Pure-GPU references (commandRows == 8192) for 13K and 16K spilled-KV prompts (> 8,192 uncached tokens).
  uint64_t refStream13k = 0, refStream16k = 0;
  const std::vector<uint32_t> refOut13k =
      runSpilledEngine(prompt13k, nullptr, false, kGroupRows, nullptr, &refStream13k);
  const std::vector<uint32_t> refOut16k =
      runSpilledEngine(prompt16k, nullptr, false, kGroupRows, nullptr, &refStream16k);
  require(refOut13k.size() == 4u && refOut16k.size() == 4u, "pure-GPU reference decode output length mismatch");
  require(refStream13k > 0u && refStream16k > 0u, "pure-GPU reference did not exercise KvHistoryStream");

  // Subtest A: Active Steps::Two AneFfn + Engine + KvHistoryStream on 13,440-token spilled prompt (> 8,192 uncached).
  {
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    ops::AneFfn aneTwo(backend, operators.linear(), model::aneFfnLayers(loaded), {1, 1},
                       {ops::AneFfn::kMinimumRows, ops::AneFfn::kTwoStepRows}, nullptr, std::nullopt,
                       ops::AneFfn::End::PostNorm);
    uint32_t aneCmds = 0;
    uint64_t streamPages = 0;
    const std::vector<uint32_t> outTwo =
        runSpilledEngine(prompt13k, &aneTwo, false, kChunkRows, &aneCmds, &streamPages);
    require(!aneTwo.retired(), "Steps::Two AneFfn retired unexpectedly on >8K spilled prefill");
    require(aneCmds >= 4u, "Steps::Two AneFfn did not run across >8K spilled prefill: cmds=" + std::to_string(aneCmds));
    require(streamPages > 0u, "Steps::Two AneFfn >8K run did not read KvHistoryStream");
    require(outTwo.size() == 4u, "Steps::Two AneFfn >8K decode output length mismatch");

    // Subtest B: Direct Runtime::prefill with rows = 8,192 (> kPrefillRows = 2048) while AneFfn is active!
    // Before the fix, Runtime.cpp:1754 passed 8192 to aneFfn->firstStepRows(8192) -> chunk_tokens_out_of_range.
    auto runDirect8192 = [&](ops::AneFfn *anePtr, std::vector<float> &outLogits) {
      engine::MemoryGovernor gov(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1,
                                 engine::queryHostMemory, 0);
      test::ClaimScope claim(gov, engine::ClaimClass::Floor);
      const uint32_t fullExtents =
          ((kMaxCtx / kv::kPageTokens + 256u) * layout.blockPages() + extentPages - 1u) / extentPages;
      const uint32_t totalPages = (fullExtents + 4u) * extentPages;
      kv::PageStorage kvPages(backend, gov.allocationAdmission(), layout, totalPages, extentPages);
      engine::KvPool pool(kvPages, fullExtents * extentPages);
      auto budget = std::make_shared<model::DiskBudget>(uint64_t{512} << 20);
      auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      auto baseFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
      auto winFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), budget,
          model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
      engine::KvPageTier kvTier(kvPages, slotFormat, {baseFile, winFile}, readers);
      engine::Cache cache(pool, &kvTier, budget,
                          engine::CacheSpillPolicy{kDcBoxDensePages, layout.windowPages(), true},
                          engine::CacheWindowPolicy{layout.windowPages(), layout.windowUnitPages()});
      require(static_cast<bool>(pool.fillRunway(kv::PageForm::Index)), "direct 8192 Index runway failed");
      model::QwenStateStorage states(backend, gov.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::KvBlockCache blockCache(backend, gov.allocationAdmission(), layout, extentPages,
                                     {.shape = *dcDesc.capabilities.sparseKv,
                                      .targetBytes = uint64_t{16} << 20,
                                      .readers = readers,
                                      .format = slotFormat,
                                      .lanes = 1});
      model::KvHistoryStream historyStream(backend, gov.allocationAdmission(), layout, extentPages, readers,
                                           slotFormat, 2);
      model::RuntimeContext ctx{backend, loaded, kvPages, states, operators};
      ctx.blockCache = &blockCache;
      ctx.historyStream = &historyStream;
      ctx.aneFfn = anePtr;
      ctx.lanes = 1;
      model::Runtime exec(ctx);

      const std::vector<uint32_t> p8192(prompt16k.begin(), prompt16k.begin() + 8192u);
      engine::EngineRequest req{.id = 777, .prompt = p8192, .maxNewTokens = 2};
      cache.beginRequest(req.id);
      require(cache.ensureTokens(req.id, 8192u + 32u).granted(), "direct 8192 cache admission failed");
      exec.beginColdRequest(req.modelView(), 0);
      const engine::PageTableView v = cache.cutPageTable(req.id);
      ModelBatchItem item{req.id, 0, 8192u, v.pages, v.revision};
      item.windowTables = v.windows;
      item.inputTokens = p8192;
      BatchPlan plan{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular, .passes = 1};
      plan.items.push_back({req.id, 8192u, 0});
      const uint64_t beforeCmds = anePtr ? anePtr->served().commands : 0u;
      const auto res = exec.prefill(plan, std::span(&item, 1));
      require(res.size() == 1 && res[0].consumedPromptTokens == 8192u && res[0].failure.empty() && res[0].canPublish(),
              "direct 8192-row prefill failed: " + (res.empty() ? "empty" : res[0].failure));
      if (anePtr) {
        require(!anePtr->retired(), "direct 8192-row GPU-fallback retired active AneFfn");
        require(anePtr->served().commands == beforeCmds,
                "direct 8192-row prefill unexpectedly invoked AneFfn past kMaximumRows");
      }
      const auto logits = model::RuntimeInstrumentation::lastLogits(exec, 0);
      outLogits.assign(logits.begin(), logits.end());
      for (const float lv : outLogits) require(std::isfinite(lv), "direct 8192-row prefill emitted non-finite logit");
      exec.end(req.id);
      cache.endRequest(req.id);
    };

    std::vector<float> ref8192Logits, ane8192Logits;
    runDirect8192(nullptr, ref8192Logits);
    runDirect8192(&aneTwo, ane8192Logits);
    require(ref8192Logits.size() == ane8192Logits.size() && !ref8192Logits.empty(), "direct 8192 logits size mismatch");
    for (size_t i = 0; i < ref8192Logits.size(); ++i) {
      require(ref8192Logits[i] == ane8192Logits[i],
              "direct 8192-row prefill with active AneFfn was not 0.0 bit-identical to pure GPU fallback");
    }
  }

  // Subtest C: Active Steps::One-only AneFfn + Engine + KvHistoryStream on 13,440-token spilled prompt.
  {
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    ops::AneFfn aneOne(backend, operators.linear(), model::aneFfnLayers(loaded), {1, 0},
                       {ops::AneFfn::kMinimumRows, 0}, nullptr, std::nullopt, ops::AneFfn::End::PostNorm);
    uint32_t aneCmds = 0;
    uint64_t streamPages = 0;
    const std::vector<uint32_t> outOne =
        runSpilledEngine(prompt13k, &aneOne, false, kChunkRows, &aneCmds, &streamPages);
    require(!aneOne.retired(), "Steps::One AneFfn retired unexpectedly on >8K spilled prefill");
    require(aneCmds >= 4u, "Steps::One AneFfn did not run across >8K spilled prefill: cmds=" + std::to_string(aneCmds));
    require(streamPages > 0u, "Steps::One AneFfn >8K run did not read KvHistoryStream");
    require(outOne.size() == 4u, "Steps::One AneFfn >8K decode output length mismatch");
  }

  // Subtest D: Retired AneFfn (non-null pointer, splits(...) == false) -> Engine dispatches 8,192-row grouped commands
  // on a 16,384-token spilled prompt and matches pure-GPU reference bit-identically with zero exceptions.
  {
    ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
    ane::ProgramInstrumentation::arm({.poisonedEvaluation = 1});
    ops::AneFfn aneRet(backend, operators.linear(), model::aneFfnLayers(loaded), {1, 1},
                       {ops::AneFfn::kMinimumRows, ops::AneFfn::kTwoStepRows}, nullptr, std::nullopt,
                       ops::AneFfn::End::PostNorm);
    uint32_t aneCmds = 0;
    uint64_t streamPages = 0;
    const std::vector<uint32_t> outRet =
        runSpilledEngine(prompt16k, &aneRet, true, kGroupRows, &aneCmds, &streamPages);
    require(aneRet.retired() && aneCmds == 0u, "retired AneFfn still executed commands");
    require(streamPages > 0u, "retired AneFfn 16K run did not read KvHistoryStream");
    require(outRet == refOut16k, "retired AneFfn 16K spilled-KV output diverged from pure-GPU reference");
  }

  std::cout << "muse_dcbox_spill_test: ANE + spilled-KV >8192 prefill (Steps::Two, direct 8192, Steps::One, retired 16K) PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <splash.metallib>\n";
    return 1;
  }
  @autoreleasepool {
    try {
      metal::MetalBackend backend(argv[1]);
      @autoreleasepool { testAsymmetricHeadTokenMajorRoundTrip(backend); }
      @autoreleasepool { testDecodeLocatedTreeAndHostileRollback(backend); }
      @autoreleasepool { testExpandedTreeRollbackS16VsSequential(backend); }
      @autoreleasepool { testMultiLaneCompetitiveTreeOracle(backend); }
      @autoreleasepool { testStagedPrefillSingleAndMultiSplitGates(backend); }
      @autoreleasepool { testFlagsOffAndAllSelectedDenseParity(backend); }
      @autoreleasepool { testDcBoxSelectionModesAndNamespaces(backend); }
      @autoreleasepool { testLiveDeltaSpillReplayBitIdentical(backend); }
      @autoreleasepool { testTwoLaneGpuNonfiniteFaultReadback(backend); }
      @autoreleasepool { testAneFailedPassRetryPreservesEarlierFaults(backend); }
      @autoreleasepool { testDcBoxMandatoryOverflowsInStatusJson(backend); }
      @autoreleasepool { testFullEngineMultiTurnSpillReplayCompetitive(backend); }
      @autoreleasepool { testLiveMetal32kAllSelectedSpilled(backend); }
      @autoreleasepool { testTwoLaneDecodeGpuNonfiniteFaultThroughEngine(backend); }
      @autoreleasepool { testFrozenListRejectedOnlyBoxPerturbationIsolation(backend); }
      @autoreleasepool { testIsolatedAttentionDcBoxS16VsSequentialAt40F(backend); }
      @autoreleasepool { testFullModelS16RollbackVsSequential(backend); }
      @autoreleasepool { testEnginePageBoundaryRejectedWriteProof(backend); }
      @autoreleasepool { testAneSpilledKvPrefillAboveChunkBudget(backend); }
      std::cout << "muse_dcbox_spill_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "muse_dcbox_spill_test failed: " << error.what() << '\n';
      return 1;
    }
  }
}
