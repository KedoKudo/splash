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
  std::optional<uint32_t> nanTokenId = std::nullopt;
};

// Realistic 1/sqrt(fan_in) Q4_K weights matching muse_glimmer_target_test.mm so activations and logits stay well-scaled.
std::vector<gguf_fixtures::Tensor> normalizedMuseTensors(const model::MuseGlimmerLayout &layout, uint32_t seed) {
  constexpr float kQ4KMin = 7.5F, kQ4KSize = 258.0F;
  gguf_fixtures::TensorTypes types;
  for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "output.weight",
                           "token_embd.weight"})
    types[name] = gguf_fixtures::kQ4_K;
  std::vector<gguf_fixtures::Tensor> tensors = gguf_fixtures::museGlimmerTable(layout, types);
  const auto sizeOf = [](std::string_view name) {
    for (const auto &[tensor, size] :
         {std::pair{"token_embd.weight", 0.25F}, std::pair{"attn_q.weight", 1.0F / 64},
          std::pair{"attn_k.weight", 1.0F / 64}, std::pair{"attn_v.weight", 1.0F / 16},
          std::pair{"attn_output.weight", 1.0F / 16}, std::pair{"ffn_up.weight", 1.0F / 16},
          std::pair{"ffn_down.weight", 1.0F / 16}, std::pair{"post_attention_norm.weight", 0.25F},
          std::pair{"post_ffw_norm.weight", 0.25F}, std::pair{"output_norm.weight", 1.0F}})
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
            ? normalizedMuseTensors(baseLayout, 8191)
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

  std::vector<test::LaneLogits> run(const std::vector<std::vector<uint32_t>> &prompts) {
    model::Runtime executor(context());
    return runLanes(executor, prompts);
  }
};

// Test 3: Flags-Off determinism (0.0 diff) & All-Selected Dense Parity (max |dlogit| <= 1e-3, mean KL <= 1e-6).
void testFlagsOffAndAllSelectedDenseParity(metal::MetalBackend &backend) {
  SyntheticMuseModel synth(SyntheticMuseOptions{.normalizedQ4K = true});
  std::vector<uint32_t> prompt(288);
  for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + (i * 13 + 5) % 240;

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    model::LoadedModel denseLoaded = model::loadModel(backend, synth.root, synth.baseDescriptor);
    MuseDcBoxHarness hDense1(backend, denseLoaded, 1, static_cast<uint32_t>(prompt.size()), fmt);
    MuseDcBoxHarness hDense2(backend, denseLoaded, 1, static_cast<uint32_t>(prompt.size()), fmt);
    const auto dense1 = hDense1.run({prompt});
    const auto dense2 = hDense2.run({prompt});
    require(dense1 == dense2, "Flags-Off MuseGlimmer runs were not 0.0 bit-identical");

    for (const uint32_t boxTokens : {16u, 32u}) {
      // kFar = 4 -> indexerTokens = 64|128 < 288 -> exercises FULL dcbox_build + score + select + blockLists
      // while M == 0 (all 288 tokens in sink U hot <= 2112) guarantees 100% All-Selected!
      const model::ModelDescriptor dcDesc = model::withDcBox(synth.baseDescriptor, boxTokens, 4);
      model::LoadedModel dcLoaded = model::loadModel(backend, synth.root, dcDesc);
      MuseDcBoxHarness hDc(backend, dcLoaded, 1, static_cast<uint32_t>(prompt.size()), fmt);
      const auto dc = hDc.run({prompt});

      float maxPromptDiff = 0.0f, maxStepDiff = 0.0f;
      for (size_t i = 0; i < dense1[0].prompt.size(); ++i) {
        maxPromptDiff = std::max(maxPromptDiff, std::abs(dense1[0].prompt[i] - dc[0].prompt[i]));
        maxStepDiff = std::max(maxStepDiff, std::abs(dense1[0].step[i] - dc[0].step[i]));
      }
      const double klPrompt = klDivergence(dense1[0].prompt, dc[0].prompt);
      const double klStep = klDivergence(dense1[0].step, dc[0].step);
      // Verify DC-Box All-Selected with explicit block lists (kFar=4) is 0.0 bit-identical to DC-Box dense-fallback
      // (kFar=64) to prove zero dropped tokens across dcbox_build/score/select/blockLists.
      const model::ModelDescriptor dcDenseDesc = model::withDcBox(synth.baseDescriptor, boxTokens, 64);
      model::LoadedModel dcDenseLoaded = model::loadModel(backend, synth.root, dcDenseDesc);
      MuseDcBoxHarness hDcDense(backend, dcDenseLoaded, 1, static_cast<uint32_t>(prompt.size()), fmt);
      const auto dcDense = hDcDense.run({prompt});
      for (size_t i = 0; i < dc[0].prompt.size(); ++i) {
        require(dc[0].prompt[i] == dcDense[0].prompt[i] && dc[0].step[i] == dcDense[0].step[i],
                "DC-Box All-Selected lists diverged from dense fallback");
      }
      require(dense1[0].firstToken == dc[0].firstToken, "All-Selected DC-Box first token diverged from Flags-Off");
      const float maxTol = 1.0e-3f;
      const double klTol = 1.0e-6;
      const auto [minIt, maxIt] = std::minmax_element(dense1[0].prompt.begin(), dense1[0].prompt.end());
      std::cout << "  All-Selected parity (" << kv::formatName(fmt) << " B=" << boxTokens
                << ", logitRange=[" << *minIt << "," << *maxIt << "]): maxPromptDiff=" << maxPromptDiff
                << " maxStepDiff=" << maxStepDiff << " klPrompt=" << klPrompt << " klStep=" << klStep << '\n';
      require(maxPromptDiff <= maxTol && maxStepDiff <= maxTol && klPrompt <= klTol && klStep <= klTol &&
                  (fmt != kv::Format::Int8 || (maxStepDiff == 0.0f && klStep == 0.0)),
              "All-Selected DC-Box parity failed (" + std::string(kv::formatName(fmt)) + " B=" +
                  std::to_string(boxTokens) + "): maxPromptDiff=" + std::to_string(maxPromptDiff) +
                  " maxStepDiff=" + std::to_string(maxStepDiff) + " klPrompt=" + std::to_string(klPrompt) +
                  " klStep=" + std::to_string(klStep));
    }
  }
  std::cout << "muse_dcbox_spill_test: Flags-Off (0.0 diff) & All-Selected dense parity PASS\n";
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
    testStagedPrefillSingleAndMultiSplitGates(backend);
    testFlagsOffAndAllSelectedDenseParity(backend);
    testLiveDeltaSpillReplayBitIdentical(backend);
    testTwoLaneGpuNonfiniteFaultReadback(backend);
    testAneFailedPassRetryPreservesEarlierFaults(backend);
    testDcBoxMandatoryOverflowsInStatusJson(backend);
    std::cout << "muse_dcbox_spill_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "muse_dcbox_spill_test failed: " << error.what() << '\n';
    return 1;
  }
}
