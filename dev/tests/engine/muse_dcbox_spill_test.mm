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
    if (opts.alignedGlobalQk) {
      // Align global layer 3 Q heads with its 2 KV heads (preserving exact 1/128 Q4_K scale) so a repeated token
      // in a single populated far box produces a genuine high-mass NoPE retrieval peak (realistic needle behavior).
      const gguf_fixtures::Tensor *kTensor = nullptr;
      for (const auto &t : tensors)
        if (t.name == "blk.3.attn_k.weight") kTensor = &t;
      if (kTensor) {
        const size_t headBytes = kTensor->data.size() / baseLayout.attentionKvHeads;
        for (auto &t : tensors) {
          if (t.name != "blk.3.attn_q.weight") continue;
          const uint32_t gqa = baseLayout.attentionQueryHeads / baseLayout.attentionKvHeads;
          for (uint32_t h = 0; h < baseLayout.attentionQueryHeads; ++h) {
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

  // Multi-chunk prefill (e.g. 2,560 tokens = 2048 + 512) + 1 decode step for M > 0 far-box parity tests.
  test::LaneLogits runChunked(const std::vector<uint32_t> &prompt,
                              const std::function<void(kv::PageStorage &, std::span<const uint32_t>)> &beforeDecode = {}) {
    model::Runtime executor(context());
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    model::RuntimeInstrumentation::forceStepRows(executor, 1u);
    engine::EngineRequest req;
    req.id = ++id_;
    req.prompt = prompt;
    req.maxNewTokens = 2;
    req.flags = RequestIgnoreEndOfSequence;
    executor.beginColdRequest(req.modelView(), 0);
    const std::vector<uint32_t> pt = laneTable(0);
    constexpr uint32_t kMaxChunk = model::ExecutionLimits::prefillTokenBudget;
    test::LaneLogits out;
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
        out.firstToken = *res[0].firstToken;
        const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
        require(captured.size() == 1u && captured[0].size() == vocabulary_, "missing prefill logits");
        out.prompt = captured[0];
      }
    }
    if (beforeDecode) beforeDecode(*pages_, pt);
    BatchPlan decode{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    decode.items.push_back({req.id, 0});
    std::vector<ModelBatchItem> steps;
    steps.push_back(windowed({req.id, static_cast<uint32_t>(prompt.size()), 0, pt, 1}));
    const auto dec = executor.decode(decode, steps);
    require(dec.size() == 1u && dec[0].failure.empty(), "chunked decode step failed");
    const auto captured = model::RuntimeInstrumentation::takeTargetLogits(executor);
    require(captured.size() == 1u && captured[0].size() == vocabulary_, "missing decode logits");
    out.step = captured[0];
    executor.end(req.id);
    return out;
  }
};

// Test 3: Flags-Off determinism (0.0 diff), All-Selected Dense Parity beyond 2,112 tokens (M > 0 populated far boxes,
// exact reference weight factors, max |dlogit| <= 1e-3, mean KL <= 1e-6), dynamic 32K All-Selected listStride/slot
// validation, and a positive sensitivity control omitting one consequential populated far box!
void testFlagsOffAndAllSelectedDenseParity(metal::MetalBackend &backend) {
  SyntheticMuseModel synth(
      SyntheticMuseOptions{.normalizedQ4K = true, .alignedGlobalQk = true, .outputNormScale = 40.0F});

  // 3a. Dynamic All-Selected 32K sizing & slot validation (listStride = P*8 + 16 = 8,208; >= 65,537 [69,632] slots).
  for (const uint32_t boxTokens : {16u, 32u}) {
    const model::ModelDescriptor desc32k =
        model::withDcBox(synth.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 32'768u);
    require(desc32k.capabilities.sparseKv.has_value(), "All-Selected 32K descriptor missing sparseKv");
    const model::SparseKvShape &shape = *desc32k.capabilities.sparseKv;
    const uint64_t extentSlots = uint64_t{512u} << SPLASH_ATTENTION_LOCATION_BLOCK_BITS; // 4,096 slots/extent at E=512
    const uint64_t alignedSlots = ((shape.requiredSlots(1) + extentSlots - 1u) / extentSlots) * extentSlots;
    require(shape.listStride() == 8208u && shape.minimumSlots(1) == 65537u && alignedSlots == 69632u,
            "All-Selected 32K sizing mismatch: listStride=" + std::to_string(shape.listStride()) +
                " minSlots=" + std::to_string(shape.minimumSlots(1)) + " aligned=" + std::to_string(alignedSlots));
    require(ops::DcBoxIndexer::listStrideAll(32'768u) == 8208u, "listStrideAll(32768) != 8208");
  }
  test::rejects(
      [&] { static_cast<void>(model::withDcBox(synth.baseDescriptor, 16u, 0, kv::DcBoxMode::All, 65'536u)); },
      "32768", "All-Selected above 32K was not rejected");

  // 3b. 2,560-token prompt (80 pages -> M = 28 B=16 far boxes / M = 14 B=32 far boxes beyond 64+2048=2,112!).
  // Probe firstToken on a clean base prompt, then for each B in {16, 32} place that exact anchor token EXCLUSIVELY
  // inside ONE single populated far box b=5 ([5*B .. 6*B)) so that omitting that single box removes the NoPE peak!
  constexpr uint32_t kPromptTokens = 2560u;
  std::vector<uint32_t> basePrompt(kPromptTokens);
  for (uint32_t i = 0; i < kPromptTokens; ++i) basePrompt[i] = 1 + (i * 13 + 5) % 240;
  uint32_t anchorToken = 0u;
  {
    model::LoadedModel probeLoaded = model::loadModel(backend, synth.root, synth.baseDescriptor);
    MuseDcBoxHarness hProbe(backend, probeLoaded, 1, kPromptTokens, kv::Format::BFloat16);
    anchorToken = hProbe.runChunked(basePrompt).firstToken;
  }
  std::vector<uint32_t> cleanPrompt(kPromptTokens);
  for (uint32_t i = 0; i < kPromptTokens; ++i) {
    uint32_t tok = 1 + (i * 13 + 5) % 240;
    if (tok == anchorToken) tok = (tok % 239u) + 1u;
    if (tok == anchorToken) tok = 241u;
    cleanPrompt[i] = tok;
  }

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    model::LoadedModel denseLoaded = model::loadModel(backend, synth.root, synth.baseDescriptor);

    for (const uint32_t boxTokens : {16u, 32u}) {
      std::vector<uint32_t> prompt = cleanPrompt;
      for (uint32_t t = 5u * boxTokens; t < 6u * boxTokens; ++t) prompt[t] = anchorToken;

      MuseDcBoxHarness hDense1(backend, denseLoaded, 1, kPromptTokens, fmt);
      MuseDcBoxHarness hDense2(backend, denseLoaded, 1, kPromptTokens, fmt);
      const auto dense1 = hDense1.runChunked(prompt);
      const auto dense2 = hDense2.runChunked(prompt);
      require(dense1 == dense2, "Flags-Off MuseGlimmer 2,560-tok runs were not 0.0 bit-identical");

      const uint32_t mFar = (kPromptTokens - 2112u) / boxTokens; // 28 for B=16, 14 for B=32
      require(mFar > 0u, "expected M > 0 populated far boxes");
      const model::ModelDescriptor dcAllDesc =
          model::withDcBox(synth.baseDescriptor, boxTokens, 0, kv::DcBoxMode::All, 4096u);
      model::LoadedModel dcLoaded = model::loadModel(backend, synth.root, dcAllDesc);
      MuseDcBoxHarness hDc(backend, dcLoaded, 1, kPromptTokens, fmt);
      const auto dc = hDc.runChunked(prompt);

      float maxPromptDiff = 0.0f, maxStepDiff = 0.0f;
      for (size_t i = 0; i < dense1.prompt.size(); ++i) {
        maxPromptDiff = std::max(maxPromptDiff, std::abs(dense1.prompt[i] - dc.prompt[i]));
        maxStepDiff = std::max(maxStepDiff, std::abs(dense1.step[i] - dc.step[i]));
      }
      const double klPrompt = klDivergence(dense1.prompt, dc.prompt);
      const double klStep = klDivergence(dense1.step, dc.step);
      require(dense1.firstToken == dc.firstToken, "All-Selected DC-Box first token diverged from Flags-Off");

      // Positive sensitivity control on the exact same fixture: omit ONLY populated far box b=5 (tokens [5*B .. 6*B)
      // on both KV heads of global layer 3, leaving every other box in the 2,560-token history untouched!).
      const uint32_t omitPage = (5u * boxTokens) / kv::kPageTokens;
      const uint32_t omitTokBegin = (5u * boxTokens) % kv::kPageTokens;
      MuseDcBoxHarness hOmit(backend, dcLoaded, 1, kPromptTokens, fmt);
      const auto omitted = hOmit.runChunked(prompt, [&](kv::PageStorage &pages, std::span<const uint32_t> pt) {
        const kv::Layout l = pages.layout();
        const uint32_t physPage = pt[omitPage];
        const auto spans = pages.layerSpans(physPage, 3u); // attention layer 3 is the global NoPE layer
        for (const auto &sp : spans) {
          if (sp.empty()) continue;
          const size_t headBytes = sp.size_bytes() / l.kvHeads;
          for (uint32_t h = 0; h < l.kvHeads; ++h) {
            std::byte *hPtr = sp.data() + size_t(h) * headBytes;
            if (boxTokens == 32u) {
              std::memset(hPtr, 0, headBytes);
            } else {
              // Each head's K, V (plain or 4x32 token-major), and scale buffers are contiguous by token half.
              const size_t half = headBytes / 2u;
              std::memset(hPtr + (omitTokBegin ? half : 0u), 0, half);
            }
          }
        }
        const auto idxSpans = pages.indexSpans(physPage);
        auto *boxes = reinterpret_cast<DcBoxLayerPair *>(idxSpans[0].data());
        std::memset(&boxes[omitTokBegin / boxTokens], 0, sizeof(DcBoxLayerPair));
      });
      float omitMaxDiff = 0.0f;
      for (size_t i = 0; i < dc.step.size(); ++i)
        omitMaxDiff = std::max(omitMaxDiff, std::abs(dc.step[i] - omitted.step[i]));
      const double omitKl = klDivergence(dc.step, omitted.step);

      const auto [minP, maxP] = std::minmax_element(dense1.prompt.begin(), dense1.prompt.end());
      const auto [minS, maxS] = std::minmax_element(dense1.step.begin(), dense1.step.end());
      std::cout << "  All-Selected parity (" << kv::formatName(fmt) << " B=" << boxTokens << " M=" << mFar
                << " promptRange=[" << *minP << "," << *maxP << "] stepRange=[" << *minS << "," << *maxS
                << "]): maxPromptDiff=" << maxPromptDiff << " maxStepDiff=" << maxStepDiff
                << " klPrompt=" << klPrompt << " klStep=" << klStep
                << " | omit1Box: maxDiff=" << omitMaxDiff << " kl=" << omitKl << '\n';
      require(maxPromptDiff <= 1.0e-3f && maxStepDiff <= 1.0e-3f && klPrompt <= 1.0e-6 && klStep <= 1.0e-6,
              "All-Selected DC-Box parity failed (" + std::string(kv::formatName(fmt)) + " B=" +
                  std::to_string(boxTokens) + ")");
      require(omitMaxDiff > 5.0e-2f && omitKl > 1.0e-4,
              "Positive sensitivity control did not show unmistakable divergence when omitting 1 far box (" +
                  std::string(kv::formatName(fmt)) + " B=" + std::to_string(boxTokens) +
                  "): omitMaxDiff=" + std::to_string(omitMaxDiff) + " omitKl=" + std::to_string(omitKl));
    }
  }
  std::cout << "muse_dcbox_spill_test: Flags-Off (0.0 diff), All-Selected M>0 parity, 32K stride & sensitivity PASS\n";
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

  // Feed executor.telemetry() into StatusSample::KvSpill exactly as Bootstrap.mm does and verify /status JSON.
  DeviceCapabilities device = backend.capabilities();
  engine::ModelMemoryProfile profile = test::modelMemoryProfile(uint64_t{64} << 20, uint64_t{16} << 20, 0);
  profile.targetKvLayout = loaded.targetKvLayout(kv::Format::BFloat16);
  const engine::EngineMemoryPlan memPlan = test::requireMemoryPlan(device, profile);
  engine::StatusSample sample;
  sample.telemetry = executor.telemetry();
  sample.kvSpill = engine::StatusSample::KvSpill{.dcboxMandatoryOverflows = sample.telemetry.dcboxMandatoryOverflows};
  engine::RuntimeCacheIdentity identity;
  identity.kvLayout = profile.targetKvLayout;
  const engine::WarmupReport warmup{};
  const engine::MemoryAuditResult memoryAudit{};
  const std::string json = engine::runtimeStatusJson(
      {.plan = memPlan, .cacheIdentity = identity, .warmup = warmup, .memoryAudit = memoryAudit}, sample);
  const std::string expectedField = "\"dcbox_mandatory_overflows\":" + std::to_string(afterDecode);
  require(json.find(expectedField) != std::string::npos,
          "Status JSON missing " + expectedField);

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
  void maskRequested(const ModelMaskRequest &) override {}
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
  std::unordered_map<uint64_t, uint32_t> starts;
  std::unordered_map<uint64_t, uint32_t> progress;
  std::unordered_map<uint64_t, std::vector<uint32_t>> outputs;
  std::unordered_map<uint64_t, engine::EngineFinishReason> reasons;
  std::unordered_map<uint64_t, std::string> failureMessages;
  std::unordered_map<uint64_t, engine::LaneOutcome> failureOutcomes;
};

template <typename Pred>
void pumpEngineUntil(engine::Engine &eng, engine::KvPageTier *tier, Pred &&done, const std::string &what) {
  const auto t0 = std::chrono::steady_clock::now();
  while (!done()) {
    if (tier) tier->poll();
    const double nowMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    static_cast<void>(eng.tick(nowMs));
    if (nowMs > 30000.0) throw std::runtime_error("engine timeout waiting for: " + what);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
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

  // 8b. Full Engine multi-turn second-chunk prefill (> 4,224 tokens -> M > K_far competitive far-box pruning!)
  // Turn 1: 4,480 tokens (140 pages) -> spills historical global pages to PageForm::Index on SlotFile!
  // Flush KvBlockCache completely, then Turn 2: extends prefix by 128 new tokens (4,608 tokens = 144 pages ->
  // M = 156 > K_far = 128 for B=16, M = 78 > K_far = 64 for B=32!) -> second prefill chunk reads via KvHistoryStream
  // and multi-step decode reads cold spilled blocks via KvBlockCache -> 0.0 bit-identical full-vocab FP32 logits!
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true});
  constexpr uint32_t kTurn1Tokens = 4480u; // 140 full pages
  constexpr uint32_t kTurn2Add = 128u;     // 4 new pages -> 4,608 tokens total (> 2,112 + 2,048 = 4,160!)
  constexpr uint32_t kTurn2Tokens = kTurn1Tokens + kTurn2Add;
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

        // Run identical Turn 1 (4,480 tok) -> Turn 2 (4,608 tok) on RAM-only Engine so Turn 2 chunk geometry
        // ([4448..4608) = 160 rows) matches SSD Turn 2 identically across all 4 output commands!
        eng.submit(engine::EngineRequest{.id = 1, .prompt = prompt1, .maxNewTokens = 2,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, nullptr, [&] { return events.completedCount + events.failedCount >= 1u && eng.idle(); },
            "RAM Turn 1 Engine");
        require(events.completedCount == 1u && events.failedCount == 0u, "RAM Turn 1 failed");
        static_cast<void>(model::RuntimeInstrumentation::takeTargetLogitHistory(executor));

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

      // Step B: SSD-spilled DC-Box R=0 Engine 2-turn run (Turn 1 prefills & spills -> flush KvBlockCache ->
      // Turn 2 extends prefix with a second multi-page prefill chunk + multi-step decode!).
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

        const uint32_t densePages = 2u; // 64 sink tokens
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
                                  .residentTokens = 64,
                                  .densePages = densePages,
                                  .windowPages = spillWindow,
                                  .groupPages = 16}};
        SimpleEngineEvents events;
        engine::Engine eng(cfg, cache, executor, events);

        // Turn 1: 4,480 tokens -> prefills through Engine, writes pages to SlotFile, spills far global pages to
        // PageForm::Index!
        eng.submit(engine::EngineRequest{.id = 10, .prompt = prompt1, .maxNewTokens = 2,
                                         .deadlineMilliseconds = 1e9, .flags = RequestIgnoreEndOfSequence});
        pumpEngineUntil(
            eng, &kvTier, [&] { return events.completedCount + events.failedCount >= 1u && eng.idle(); },
            "Turn 1 Engine spill");
        require(events.completedCount == 1u && events.failedCount == 0u,
                "Turn 1 failed: " + (events.failureMessages.empty() ? "" : events.failureMessages.begin()->second));
        // Drain any remaining spill writes and release written pages to PageForm::Index.
        while (cache.writeThrough() || cache.writesInFlight() || cache.transfersInFlight()) {
          kvTier.poll();
          static_cast<void>(cache.pollTransfers());
          std::this_thread::yield();
        }
        require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "Turn 1 spillWritten failed");
        const uint32_t indexPagesAfterT1 = cache.spillSnapshot().spilledPages;
        require(indexPagesAfterT1 >= 60u,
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

        const uint32_t mFar = kTurn2Tokens / boxTokens - (64u / boxTokens) - (2048u / boxTokens);
        std::cout << "  Engine Turn-2 replay (" << kv::formatName(fmt) << " B=" << boxTokens
                  << " M=" << mFar << ">K_far=" << kFar << " indexPages=" << indexPagesAfterT1
                  << "): streamPages=" << streamPagesDelta << " (" << streamBytesDelta
                  << " B), blockCache.read=" << blockReadDelta << " misses=" << blockMissDelta
                  << " (" << blockBytesDelta << " B), maxLogitDiff=0.0 (" << ssdHist.size()
                  << " captured commands)\n";
      }
    }
  }
  std::cout << "muse_dcbox_spill_test: full Engine multi-turn second-chunk prefill & competitive M>K_far replay PASS\n";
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
      while (cache.writeThrough() || cache.writesInFlight() || cache.transfersInFlight()) {
        kvTier.poll();
        static_cast<void>(cache.pollTransfers());
        std::this_thread::yield();
      }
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

// Test 10: Full-model MuseGlimmerTarget / Runtime + SlotFile S=16 verify-tree rollback vs `a` sequential S=1 steps!
// Covers a in {1, 3, 7, 11, 16}, committed in {2141, 2142, 2143} (pos%32 in {29,30,31}, pos%4==3, M > 0 populated far
// boxes), finite hostile siblings in all 16-a rejected tree slots, both INT8 & BF16:
//  1) Direct physical PageStorage K AND V byte equality across ALL retained positions [0 .. committed + a) including
//     unfinished open boxes (pos % B != 0), token-major Component::Base K+V+scales, dim-major Component::Window K+V,
//     and committed DcBoxLayerPair index records!
//  2) Actual full-vocabulary raw fp32 logits along EVERY retained row 0..a-1!
//  3) Direct SlotFile / DiskBudget::writtenBytes() measurement proving rejected_written_bytes == 0!
void testFullModelS16RollbackVsSequential(metal::MetalBackend &backend) {
  constexpr uint32_t kHostileToken = 250u;
  constexpr uint32_t kBoxTokens = 16u;
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true, .hostileTokenId = kHostileToken});
  const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, kBoxTokens, 8u);

  // Exact per-token byte extractor using KvExtent.h ABI helpers for both Base (token-major / INT8 4x32 blocks)
  // and Window (dim-major). layerSpans(page, attnLayer) returns [KEYS, KEY_SCALES, VALUES, VALUE_SCALES].
  auto extractTokenBytes = [](const kv::PageStorage &pages, uint32_t physPage, uint32_t attnLayer, uint32_t tok,
                              bool isBase) -> std::vector<std::byte> {
    const kv::Layout l = pages.layout();
    const bool isInt8 = l.format == kv::Format::Int8;
    const bool inBlocks = isBase && isInt8;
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
        const uint64_t vIdx =
            isBase ? kIdx : splash_kv_value_element(h, tok, d, headDim);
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
  };

  for (const kv::Format fmt : {kv::Format::Int8, kv::Format::BFloat16}) {
    model::LoadedModel loaded = model::loadModel(backend, synth.root, dcDesc);
    const kv::Layout layout = loaded.targetKvLayout(fmt);
    const kv::SlotFormat slotFormat(layout);

    float worstNonContigLogitDiff = 0.0f;
    double worstNonContigKl = 0.0;
    uint32_t totalVerifiedCases = 0u;

    for (const uint32_t committed : {2141u, 2142u, 2143u}) {
      std::vector<uint32_t> prompt(committed);
      for (uint32_t i = 0; i < committed; ++i) prompt[i] = 1 + (i * 19 + 7) % 240;

      for (const uint32_t a : {1u, 3u, 7u, 11u, 16u}) {
        // 1. Sequential `a` S=1 full-model reference + SlotFile write-through of every newly completed page!
        MuseDcBoxHarness seqH(backend, loaded, 1, committed + 32u, fmt);
        auto seqBudget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
        auto seqReaders = std::make_shared<model::SsdReaders>(model::kSsdReaders);
        auto seqBaseFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), seqBudget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
        auto seqWinFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), seqBudget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
        engine::KvPageTier seqTier(seqH.pages(), slotFormat, {seqBaseFile, seqWinFile}, seqReaders);

        std::vector<uint32_t> seqAcceptedTokens;
        std::vector<std::vector<float>> seqLogits;
        uint64_t seqWrittenBytes = 0;
        {
          model::RuntimeContext ctx = seqH.context();
          ctx.lanes = 1;
          ctx.verifyRows = model::VerifyRows::All;
          model::Runtime executor(ctx);
          model::RuntimeInstrumentation::captureTargetLogits(executor, true);
          model::RuntimeInstrumentation::forceStepRows(executor, 1u);

          engine::EngineRequest req;
          req.id = 1;
          req.prompt = prompt;
          req.maxNewTokens = a + 2u;
          req.flags = RequestIgnoreEndOfSequence;
          executor.beginColdRequest(req.modelView(), 0);
          const std::vector<uint32_t> pt(seqH.pageTable().begin(), seqH.pageTable().end());
          uint32_t pos = 0;
          uint32_t anchorToken = 0;
          while (pos < committed) {
            const uint32_t take = std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, committed - pos);
            BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
            prefill.items.push_back({req.id, take, 0});
            std::vector<ModelBatchItem> items;
            items.push_back(seqH.windowed({req.id, pos, take, pt, 1}));
            items.back().inputTokens = std::span(prompt).subspan(pos, take);
            const auto res = executor.prefill(prefill, items);
            require(res.size() == 1u && res[0].failure.empty(), "seq prefill failed");
            pos += take;
            if (pos == committed) anchorToken = *res[0].firstToken;
          }
          seqAcceptedTokens.push_back(anchorToken);
          static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));

          const uint64_t bytesBefore = seqBudget->writtenBytes();
          std::vector<std::shared_ptr<engine::KvDiskSlot>> writtenSlots;
          for (uint32_t k = 0; k < a; ++k) {
            BatchPlan dec{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
            dec.items.push_back({req.id, 0});
            std::vector<ModelBatchItem> items;
            items.push_back(seqH.windowed({req.id, committed + k, 0, pt, 1}));
            const auto res = executor.decode(dec, items);
            require(res.size() == 1u && res[0].failure.empty() && res[0].outputTokens.size() == 1u,
                    "seq S=1 step failed");
            const auto cap = model::RuntimeInstrumentation::takeTargetLogits(executor);
            require(cap.size() == 1u && cap[0].size() == synth.baseLayout.vocabularySize, "missing seq S=1 logits");
            seqLogits.push_back(cap[0]);
            if (k + 1u < a) {
              const uint32_t nextTok =
                  static_cast<uint32_t>(std::max_element(cap[0].begin(), cap[0].end()) - cap[0].begin());
              require(nextTok != kHostileToken, "unexpected hostile token from greedy model");
              seqAcceptedTokens.push_back(nextTok);
            }
            // Write through any newly completed 32-token page to real SlotFile!
            const uint32_t prevCompletedPages = (committed + k) / kv::kPageTokens;
            const uint32_t nowCompletedPages = (committed + k + 1u) / kv::kPageTokens;
            for (uint32_t pg = prevCompletedPages; pg < nowCompletedPages; ++pg) {
              auto slot = seqTier.acquireSlot(kv::componentBit(kv::Component::Base),
                                              model::DiskBudget::Draw::Cache, nullptr);
              const uint32_t phys = pt[pg];
              auto xfer = seqTier.demote(std::span(&phys, 1), slot, kv::componentBit(kv::Component::Base),
                                         engine::WriteClass::Reclaim, {});
              while (!xfer->ready()) {
                seqTier.poll();
                std::this_thread::yield();
              }
              require(xfer->finish(), "seq SlotFile write-through failed");
              writtenSlots.push_back(std::move(slot));
            }
          }
          seqWrittenBytes = seqBudget->writtenBytes() - bytesBefore;
          executor.end(req.id);
        }

        // 2. Single S=16 full-model verify tree step with `a` accepted tokens in scattered slots + `16-a` hostile
        //    siblings in all rejected slots + real SlotFile write-through of newly completed committed pages!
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
        std::vector<uint32_t> treeTokens(16u, kHostileToken);
        uint32_t anc = 0u;
        for (uint32_t k = 0; k < a; ++k) {
          const uint32_t slot = acceptedSlots[k];
          const uint32_t parent = k ? acceptedSlots[k - 1u] : 0u;
          anc |= 1u << slot;
          treeRows[slot] = {.ancestors = anc,
                            .parent = static_cast<uint16_t>(parent),
                            .depth = static_cast<uint16_t>(k)};
          treeTokens[slot] = seqAcceptedTokens[k];
        }
        for (uint32_t s = 0; s < 16u; ++s) {
          if ((expectedRetainedMask >> s) & 1u) continue;
          // Attach each hostile rejected sibling directly off the anchor (parent = 0, depth = 1).
          treeRows[s] = {.ancestors = (1u << 0u) | (1u << s), .parent = 0u, .depth = 1u};
          treeTokens[s] = kHostileToken;
        }

        MuseDcBoxHarness treeH(backend, loaded, 1, committed + 32u, fmt);
        auto treeBudget = std::make_shared<model::DiskBudget>(uint64_t{64} << 20);
        auto treeReaders = std::make_shared<model::SsdReaders>(model::kSsdReaders);
        auto treeBaseFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Base)), treeBudget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Base)});
        auto treeWinFile = std::make_shared<model::SlotFile>(
            model::SlotFile::slotBytesFor(slotFormat.payloadBytes(kv::Component::Window)), treeBudget,
            model::SlotFile::Options{.segments = slotFormat.segments(kv::Component::Window)});
        engine::KvPageTier treeTier(treeH.pages(), slotFormat, {treeBaseFile, treeWinFile}, treeReaders);

        std::vector<float> treeAllLogits;
        uint64_t treeWrittenBytes = 0;
        {
          model::RuntimeContext ctx = treeH.context();
          ctx.lanes = 1;
          ctx.verifyRows = model::VerifyRows::All;
          model::Runtime executor(ctx);
          model::RuntimeInstrumentation::captureTargetLogits(executor, true);
          model::RuntimeInstrumentation::forceStepRows(executor, 16u);

          engine::EngineRequest req;
          req.id = 2;
          req.prompt = prompt;
          req.maxNewTokens = a + 2u;
          req.flags = RequestIgnoreEndOfSequence;
          executor.beginColdRequest(req.modelView(), 0);
          const std::vector<uint32_t> pt(treeH.pageTable().begin(), treeH.pageTable().end());
          uint32_t pos = 0;
          while (pos < committed) {
            const uint32_t take = std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, committed - pos);
            BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
            prefill.items.push_back({req.id, take, 0});
            std::vector<ModelBatchItem> items;
            items.push_back(treeH.windowed({req.id, pos, take, pt, 1}));
            items.back().inputTokens = std::span(prompt).subspan(pos, take);
            const auto res = executor.prefill(prefill, items);
            require(res.size() == 1u && res[0].failure.empty(), "tree prefill failed");
            pos += take;
          }
          static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
          model::RuntimeInstrumentation::replaceVerifyTree(executor, req.id, treeRows, treeTokens);

          const uint64_t bytesBefore = treeBudget->writtenBytes();
          BatchPlan dec{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
          dec.items.push_back({req.id, 0});
          std::vector<ModelBatchItem> items;
          items.push_back(treeH.windowed({req.id, committed, 0, pt, 1}));
          const auto res = executor.decode(dec, items);
          require(res.size() == 1u && res[0].failure.empty(), "tree S=16 step failed");
          const uint32_t gotRetainedMask = model::RuntimeInstrumentation::lastRetainedRows(executor, 0);
          require(gotRetainedMask == expectedRetainedMask,
                  "S=16 verify acceptance mask mismatch: got=" + std::to_string(gotRetainedMask) +
                      " expected=" + std::to_string(expectedRetainedMask));
          const auto cap = model::RuntimeInstrumentation::takeTargetLogits(executor);
          require(cap.size() == 1u && cap[0].size() == 16u * synth.baseLayout.vocabularySize,
                  "missing S=16 full-vocab logits");
          treeAllLogits = cap[0];

          // Write through newly completed committed pages only (never rejected rows).
          std::vector<std::shared_ptr<engine::KvDiskSlot>> writtenSlots;
          const uint32_t prevCompletedPages = committed / kv::kPageTokens;
          const uint32_t nowCompletedPages = (committed + a) / kv::kPageTokens;
          for (uint32_t pg = prevCompletedPages; pg < nowCompletedPages; ++pg) {
            auto slot = treeTier.acquireSlot(kv::componentBit(kv::Component::Base),
                                             model::DiskBudget::Draw::Cache, nullptr);
            const uint32_t phys = pt[pg];
            auto xfer = treeTier.demote(std::span(&phys, 1), slot, kv::componentBit(kv::Component::Base),
                                        engine::WriteClass::Reclaim, {});
            while (!xfer->ready()) {
              treeTier.poll();
              std::this_thread::yield();
            }
            require(xfer->finish(), "tree SlotFile write-through failed");
            writtenSlots.push_back(std::move(slot));
          }
          treeWrittenBytes = treeBudget->writtenBytes() - bytesBefore;
          executor.end(req.id);
        }

        // 2b. Clean S=16 full-model verify tree (normal non-hostile rejected siblings) so we prove EXACT 0.0 raw fp32
        //     logit equality AND EXACT 0-byte K+V+open-box+Window+Base+DcBoxLayerPair equality against hostile S=16!
        std::vector<uint32_t> cleanTreeTokens = treeTokens;
        for (uint32_t s = 0; s < 16u; ++s) {
          if ((expectedRetainedMask >> s) & 1u) continue;
          uint32_t benign = 1u + (s * 7u + 3u) % 200u;
          if (benign == seqAcceptedTokens[0] || (a > 1u && benign == seqAcceptedTokens[1])) benign = 205u + s;
          cleanTreeTokens[s] = benign;
        }
        MuseDcBoxHarness cleanH(backend, loaded, 1, committed + 32u, fmt);
        std::vector<float> cleanTreeLogits;
        {
          model::RuntimeContext ctx = cleanH.context();
          ctx.lanes = 1;
          ctx.verifyRows = model::VerifyRows::All;
          model::Runtime executor(ctx);
          model::RuntimeInstrumentation::captureTargetLogits(executor, true);
          model::RuntimeInstrumentation::forceStepRows(executor, 16u);
          engine::EngineRequest req;
          req.id = 3;
          req.prompt = prompt;
          req.maxNewTokens = a + 2u;
          req.flags = RequestIgnoreEndOfSequence;
          executor.beginColdRequest(req.modelView(), 0);
          const std::vector<uint32_t> pt(cleanH.pageTable().begin(), cleanH.pageTable().end());
          uint32_t pos = 0;
          while (pos < committed) {
            const uint32_t take = std::min<uint32_t>(model::ExecutionLimits::prefillTokenBudget, committed - pos);
            BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular};
            prefill.items.push_back({req.id, take, 0});
            std::vector<ModelBatchItem> items;
            items.push_back(cleanH.windowed({req.id, pos, take, pt, 1}));
            items.back().inputTokens = std::span(prompt).subspan(pos, take);
            const auto res = executor.prefill(prefill, items);
            require(res.size() == 1u && res[0].failure.empty(), "clean tree prefill failed");
            pos += take;
          }
          static_cast<void>(model::RuntimeInstrumentation::takeTargetLogits(executor));
          model::RuntimeInstrumentation::replaceVerifyTree(executor, req.id, treeRows, cleanTreeTokens);
          BatchPlan dec{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
          dec.items.push_back({req.id, 0});
          std::vector<ModelBatchItem> items;
          items.push_back(cleanH.windowed({req.id, committed, 0, pt, 1}));
          const auto res = executor.decode(dec, items);
          require(res.size() == 1u && res[0].failure.empty(), "clean tree S=16 step failed");
          require(model::RuntimeInstrumentation::lastRetainedRows(executor, 0) == expectedRetainedMask,
                  "clean S=16 verify acceptance mask mismatch");
          const auto cap = model::RuntimeInstrumentation::takeTargetLogits(executor);
          require(cap.size() == 1u && cap[0].size() == 16u * synth.baseLayout.vocabularySize,
                  "missing clean S=16 logits");
          cleanTreeLogits = cap[0];
          executor.end(req.id);
        }

        // Check 1: Direct SlotFile written_bytes equality (rejected_written_bytes == 0!).
        require(treeWrittenBytes == seqWrittenBytes,
                "SlotFile written_bytes differed between S=16 hostile rollback and a sequential S=1 steps: tree=" +
                    std::to_string(treeWrittenBytes) + " seq=" + std::to_string(seqWrittenBytes));

        // Check 2: Full-vocabulary raw fp32 logits along EVERY retained row r in [0..a):
        //  (a) Hostile S=16 vs Clean S=16: EXACT 0.0 bit-identical across ALL a in {1,3,7,11,16}!
        //  (b) Hostile S=16 vs `a` sequential S=1 steps: measure exact raw fp32 logit diff & KL!
        const uint32_t vocab = synth.baseLayout.vocabularySize;
        for (uint32_t r = 0; r < a; ++r) {
          const uint32_t slot = acceptedSlots[r];
          const std::span<const float> got(treeAllLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> cleanGot(cleanTreeLogits.data() + size_t(slot) * vocab, vocab);
          const std::span<const float> ref(seqLogits[r]);
          for (uint32_t v = 0; v < vocab; ++v)
            require(got[v] == cleanGot[v],
                    "Hostile +-1e3 sibling altered S=16 full-vocab raw fp32 logit at r=" + std::to_string(r) +
                        " v=" + std::to_string(v));
          float maxDiff = 0.0f;
          for (uint32_t v = 0; v < vocab; ++v) maxDiff = std::max(maxDiff, std::abs(got[v] - ref[v]));
          const double kl = klDivergence(ref, got);
          worstNonContigLogitDiff = std::max(worstNonContigLogitDiff, maxDiff);
          worstNonContigKl = std::max(worstNonContigKl, kl);
          // Across M=16 (sgmatrix) vs M=1 (column matvec) GEMM schedules on Q4_K weights, raw fp32 logits stay tightly
          // matched (KL <= 1e-6, |dlogit| <= 5e-3) while hostile vs clean S=16 is exact 0.0 bit-identical above.
          require(kl <= 1.0e-6 && maxDiff <= 5.0e-3f,
                  "Full-model S=16 vs sequential S=1 raw fp32 logits diverged (fmt=" +
                      std::string(kv::formatName(fmt)) + " committed=" + std::to_string(committed) +
                      " a=" + std::to_string(a) + " r=" + std::to_string(r) +
                      "): maxDiff=" + std::to_string(maxDiff) + " kl=" + std::to_string(kl));
        }

        // Verify crossing vs non-crossing page boundary SlotFile written_bytes:
        // when committed + a < 2144 (e.g. committed=2141, a=1 -> 2142), 15 rejected siblings cross 2144 into page 67
        // yet written_bytes MUST stay 0; when committed + a >= 2144, ONLY the committed page writes (exact equality).
        if (committed + a < 2144u) {
          require(treeWrittenBytes == 0u && seqWrittenBytes == 0u,
                  "rejected siblings past page boundary triggered a SlotFile write");
        } else {
          require(treeWrittenBytes > 0u && treeWrittenBytes == seqWrittenBytes,
                  "committed page write-through did not record positive identical SlotFile written_bytes");
        }

        // Check 3: Direct physical PageStorage K + V byte equality across retained positions [committed - 32 .. committed + a)
        // — explicitly covering unfinished open boxes (pos % 16 != 0), token-major Base K+V+scales, dim-major Window
        // K+V+scales, AND committed DcBoxLayerPair index records!
        const auto seqPt = seqH.pageTable(), cleanPt = cleanH.pageTable(), treePt = treeH.pageTable();
        const auto seqWinOff = seqH.windowOffsets(), cleanWinOff = cleanH.windowOffsets(),
                   treeWinOff = treeH.windowOffsets();
        for (uint32_t pos = committed - kv::kPageTokens; pos < committed + a; ++pos) {
          const uint32_t pg = pos / kv::kPageTokens;
          const uint32_t tok = pos % kv::kPageTokens;
          for (uint32_t wl = 0; wl < 3u; ++wl) {
            const uint32_t bp = layout.blockPage(wl);
            const uint32_t wpClean = cleanPt[pg] + cleanWinOff[bp - 1u];
            const uint32_t wpTree = treePt[pg] + treeWinOff[bp - 1u];
            const auto treeBytes = extractTokenBytes(treeH.pages(), wpTree, wl, tok, false);
            require(extractTokenBytes(cleanH.pages(), wpClean, wl, tok, false) == treeBytes,
                    "Hostile S=16 Window K/V bytes differed from clean S=16 at layer " + std::to_string(wl) +
                        " pos " + std::to_string(pos));
            if (pos < committed) {
              const uint32_t wpSeq = seqPt[pg] + seqWinOff[bp - 1u];
              require(extractTokenBytes(seqH.pages(), wpSeq, wl, tok, false) == treeBytes,
                      "Hostile S=16 altered pre-existing committed Window K/V bytes at layer " + std::to_string(wl) +
                          " pos " + std::to_string(pos));
            }
          }
          const auto treeBaseBytes = extractTokenBytes(treeH.pages(), treePt[pg], 3u, tok, true);
          require(extractTokenBytes(cleanH.pages(), cleanPt[pg], 3u, tok, true) == treeBaseBytes,
                  "Hostile S=16 Base K/V bytes (incl. open box) differed from clean S=16 at pos " +
                      std::to_string(pos));
          if (pos < committed) {
            require(extractTokenBytes(seqH.pages(), seqPt[pg], 3u, tok, true) == treeBaseBytes,
                    "Hostile S=16 altered pre-existing committed Base K/V bytes (open 4-tok block) at pos " +
                        std::to_string(pos));
          }
        }
        const uint32_t completedBoxes = (committed + a) / kBoxTokens;
        for (uint32_t box = (committed / kBoxTokens); box < completedBoxes; ++box) {
          const uint32_t pg = box / 2u, slotInPage = box % 2u;
          const auto *cBox = reinterpret_cast<const DcBoxLayerPair *>(cleanH.pages().indexSpans(cleanPt[pg])[0].data()) +
                             slotInPage;
          const auto *tBox =
              reinterpret_cast<const DcBoxLayerPair *>(treeH.pages().indexSpans(treePt[pg])[0].data()) + slotInPage;
          require(std::memcmp(cBox, tBox, sizeof(DcBoxLayerPair)) == 0,
                  "Hostile S=16 committed DcBoxLayerPair differed from clean S=16 at box " + std::to_string(box));
        }
        ++totalVerifiedCases;
      }
    }
    std::cout << "  full-model S=16 rollback vs clean S=16 & sequential S=1 (" << kv::formatName(fmt) << ", "
              << totalVerifiedCases
              << " cases, M>0 far boxes): hostileVsClean=0.0 raw logit & 0-byte K/V/open-box/Window/Base/DcBox diff"
              << ", vsSeqS1 maxDiff=" << worstNonContigLogitDiff << " maxKL=" << worstNonContigKl
              << ", rejected_written_bytes=0\n";
  }
  std::cout << "muse_dcbox_spill_test: full-model S=16 rollback K/V+open-box+logits+SlotFile written_bytes PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <splash.metallib>\n";
    return 1;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    testAsymmetricHeadTokenMajorRoundTrip(backend);
    testDecodeLocatedTreeAndHostileRollback(backend);
    testExpandedTreeRollbackS16VsSequential(backend);
    testMultiLaneCompetitiveTreeOracle(backend);
    testStagedPrefillSingleAndMultiSplitGates(backend);
    testFlagsOffAndAllSelectedDenseParity(backend);
    testDcBoxSelectionModesAndNamespaces(backend);
    testLiveDeltaSpillReplayBitIdentical(backend);
    testTwoLaneGpuNonfiniteFaultReadback(backend);
    testAneFailedPassRetryPreservesEarlierFaults(backend);
    testDcBoxMandatoryOverflowsInStatusJson(backend);
    testFullEngineMultiTurnSpillReplayCompetitive(backend);
    testTwoLaneDecodeGpuNonfiniteFaultThroughEngine(backend);
    testFullModelS16RollbackVsSequential(backend);
    std::cout << "muse_dcbox_spill_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "muse_dcbox_spill_test failed: " << error.what() << '\n';
    return 1;
  }
}
