#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestModel.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/Status.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DcBoxIndexer.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"
#include "ops/DcBoxIndexer.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedKv.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::DcBoxBuildRequest;
using ops::DcBoxIndexer;
using ops::DcBoxScoreRequest;
using ops::DcBoxSelectRequest;
using test::require;
using test::sharedBuffer;

constexpr uint64_t kGiB = 1024ull * 1024 * 1024;

metal::CommandTiming runGraph(MetalBackend &backend, const CommandGraph &graph) {
  return backend.submitCommandAsync(graph.command()).wait();
}

uint16_t floatToBf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    // Preserve NaN/Inf.
    const uint16_t top = static_cast<uint16_t>(bits >> 16);
    return (bits & 0x007FFFFFu) != 0 ? static_cast<uint16_t>(top | 0x0040u) : top;
  }
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float bf16ToFloat(uint16_t bits) {
  return std::bit_cast<float>(uint32_t{bits} << 16);
}

float fp16ToFloat(uint16_t h) {
  const uint32_t sign = (uint32_t{h} & 0x8000u) << 16;
  const uint32_t exp = (uint32_t{h} >> 10) & 0x1Fu;
  const uint32_t mant = uint32_t{h} & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return std::bit_cast<float>(sign);
    float v = std::ldexp(static_cast<float>(mant), -24);
    return sign ? -v : v;
  }
  if (exp == 31) {
    return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  }
  const uint32_t fBits = sign | ((exp + 112u) << 23) | (mant << 13);
  return std::bit_cast<float>(fBits);
}

void writeZeroU32(const MetalBuffer &buf) {
  std::memset(buf.contents(), 0, buf.sizeBytes());
}

uint32_t readU32(const MetalBuffer &buf, size_t idx = 0) {
  return static_cast<const uint32_t *>(buf.contents())[idx];
}

// Reference CPU oracle for 3-pass 32-bit signed radix selection + 0.5 UB U 0.5 Mid dedup refill.
struct CpuSelectResult final {
  std::vector<uint32_t> subblocks;
  uint32_t mandatoryOverflow = 0;
};

CpuSelectResult cpuSelectOracle(const std::vector<uint32_t> &ubKeys, const std::vector<uint32_t> &midKeys,
                                uint32_t rowOffset, uint32_t qPos, const DcBoxSelectRequest &req) {
  const uint32_t bComp =
      req.causalClip ? std::min(req.totalBoxes, qPos / req.boxTokens) : req.totalBoxes;
  const uint32_t farBegin = std::min(req.sinkBoxes, bComp);
  const uint32_t farEnd = (bComp > req.hotBoxes) ? std::max(farBegin, bComp - req.hotBoxes) : farBegin;
  const uint32_t M = farEnd - farBegin;
  const uint32_t subPerBox = req.boxTokens / DCBOX_SUB_BLOCK_TOKENS;

  std::set<uint32_t> selectedFar;
  uint32_t overflow = 0;

  const auto isMandatory = [&](uint32_t b) {
    return ubKeys[rowOffset + b] == DCBOX_MANDATORY_KEY || midKeys[rowOffset + b] == DCBOX_MANDATORY_KEY;
  };

  if (M > 0 && req.kFar > 0) {
    if (M <= req.kFar) {
      for (uint32_t b = farBegin; b < farEnd; ++b) selectedFar.insert(b);
    } else {
      std::vector<uint32_t> mand;
      std::vector<uint32_t> rest;
      for (uint32_t b = farBegin; b < farEnd; ++b) {
        if (isMandatory(b)) mand.push_back(b);
        else rest.push_back(b);
      }
      if (mand.size() > req.kFar) {
        overflow = 1;
        std::sort(mand.begin(), mand.end(), std::greater<uint32_t>{});
        for (uint32_t i = 0; i < req.kFar; ++i) selectedFar.insert(mand[i]);
      } else {
        for (uint32_t b : mand) selectedFar.insert(b);
        const uint32_t rem = req.kFar - static_cast<uint32_t>(mand.size());
        const uint32_t k1 = (rem + 1) / 2;
        const uint32_t k2 = rem - k1;
        std::vector<uint32_t> byUb = rest;
        std::sort(byUb.begin(), byUb.end(), [&](uint32_t a, uint32_t b) {
          const uint32_t ka = ubKeys[rowOffset + a], kb = ubKeys[rowOffset + b];
          return ka != kb ? ka > kb : a > b;
        });
        std::set<uint32_t> chosenUb;
        for (uint32_t i = 0; i < k1; ++i) {
          chosenUb.insert(byUb[i]);
          selectedFar.insert(byUb[i]);
        }
        std::vector<uint32_t> byMid;
        for (uint32_t b : rest) {
          if (!chosenUb.contains(b)) byMid.push_back(b);
        }
        std::sort(byMid.begin(), byMid.end(), [&](uint32_t a, uint32_t b) {
          const uint32_t ka = midKeys[rowOffset + a], kb = midKeys[rowOffset + b];
          return ka != kb ? ka > kb : a > b;
        });
        for (uint32_t i = 0; i < k2; ++i) selectedFar.insert(byMid[i]);
      }
    }
  }

  std::vector<uint32_t> subblocks;
  for (uint32_t b = 0; b < bComp; ++b) {
    if (b < farBegin || b >= farEnd || selectedFar.contains(b)) {
      for (uint32_t s = 0; s < subPerBox; ++s) subblocks.push_back(b * subPerBox + s);
    }
  }
  if (req.includeOpenBox && qPos >= bComp * req.boxTokens) {
    for (uint32_t sb = bComp * subPerBox; sb <= qPos / DCBOX_SUB_BLOCK_TOKENS; ++sb) {
      subblocks.push_back(sb);
    }
  }
  return {std::move(subblocks), overflow};
}

void testAbiAndRadixKeyMapping() {
  static_assert(sizeof(DcBoxLayerPair) == 528 && alignof(DcBoxLayerPair) == 16);
  require(DcBoxIndexer::listStrideR0(16, 128) == 2598, "R=0 listStride(B=16, K_far=128) mismatch");
  require(DcBoxIndexer::listStrideR0(32, 64) == 2602, "R=0 listStride(B=32, K_far=64) mismatch");
  require(DcBoxIndexer::listStrideR0(16, 1024) == 16934, "R=0 listStride(B=16, F=4096) mismatch");

  require(DcBoxIndexer::floatToRadixKey(-0.0f) == DcBoxIndexer::floatToRadixKey(+0.0f),
          "-0.0f and +0.0f did not map to identical radix key");
  require(DcBoxIndexer::floatToRadixKey(0.0f) == 0x80000000u, "+0.0f radix key mismatch");

  const std::vector<float> ordered = {
      -std::numeric_limits<float>::max(),
      -1e10f,
      -1.0f,
      std::nextafter(-1.0f, 0.0f),
      -std::numeric_limits<float>::min(),
      -std::numeric_limits<float>::denorm_min(),
      0.0f,
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::min(),
      std::nextafter(1.0f, 0.0f),
      1.0f,
      1e10f,
      std::numeric_limits<float>::max(),
  };
  uint32_t prev = DCBOX_MASKED_KEY;
  for (float v : ordered) {
    const uint32_t k = DcBoxIndexer::floatToRadixKey(v);
    require(k > prev && k < DCBOX_MANDATORY_KEY, "radix key monotonicity violated");
    require(std::bit_cast<uint32_t>(DcBoxIndexer::radixKeyToFloat(k)) == std::bit_cast<uint32_t>(v),
            "radix key inverse did not round-trip finite float");
    prev = k;
  }
}

// Empirical outward enclosure over > 10^6 (query_head, box) pairs for both BF16 and INT8 dot-then-scale.
void testEmpiricalOutwardEnclosure(MetalBackend &backend) {
  constexpr uint32_t kBoxTokens = 16;
  constexpr uint32_t kBoxes = 1024;
  constexpr uint32_t kTokens = kBoxes * kBoxTokens;
  constexpr uint32_t kRows = 32; // 32 rows * 32 Q heads * 1024 boxes = 1,048,576 (> 10^6) evaluations!

  std::mt19937 rng(20260420u);
  std::uniform_real_distribution<float> logMag(-6.0f, 4.0f); // 10^-6 .. 10^4
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);

  // Build queries [kRows][32][128] in bfloat16 with varied magnitudes across [1e-6, 1e4].
  std::vector<uint16_t> qBf16(size_t{kRows} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM);
  std::vector<float> qFloat(qBf16.size());
  std::vector<float> qNorm2(size_t{kRows} * DCBOX_QUERY_HEADS, 0.0f);
  for (uint32_t r = 0; r < kRows; ++r) {
    for (uint32_t qh = 0; qh < DCBOX_QUERY_HEADS; ++qh) {
      const float scale = std::pow(10.0f, logMag(rng));
      double sumSq = 0.0;
      for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
        const float raw = unit(rng) * scale;
        const uint16_t bf = floatToBf16(raw);
        const float exact = bf16ToFloat(bf);
        const size_t idx = (size_t{r} * DCBOX_QUERY_HEADS + qh) * DCBOX_HEAD_DIM + d;
        qBf16[idx] = bf;
        qFloat[idx] = exact;
        sumSq += double(exact) * double(exact);
      }
      qNorm2[size_t{r} * DCBOX_QUERY_HEADS + qh] = static_cast<float>(std::sqrt(sumSq));
    }
  }

  MetalBuffer qBuf = sharedBuffer(backend, qBf16.size() * sizeof(uint16_t));
  std::memcpy(qBuf.contents(), qBf16.data(), qBf16.size() * sizeof(uint16_t));
  MetalBuffer dummyTable = sharedBuffer(backend, sizeof(SplashKvPage));
  MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
  MetalBuffer boxesBuf = sharedBuffer(backend, size_t{kBoxes} * sizeof(DcBoxLayerPair));
  MetalBuffer ubBuf = sharedBuffer(backend, size_t{kRows} * kBoxes * sizeof(uint32_t));
  MetalBuffer midBuf = sharedBuffer(backend, size_t{kRows} * kBoxes * sizeof(uint32_t));

  for (const bool isInt8 : {false, true}) {
    std::vector<uint16_t> kBf16(size_t{kTokens} * DCBOX_KV_HEADS * DCBOX_HEAD_DIM);
    std::vector<int8_t> kInt8(size_t{kTokens} * DCBOX_KV_HEADS * DCBOX_HEAD_DIM);
    std::vector<float> kScales(size_t{kTokens} * DCBOX_KV_HEADS);
    std::vector<float> kNorm2(size_t{kTokens} * DCBOX_KV_HEADS, 0.0f);

    for (uint32_t b = 0; b < kBoxes; ++b) {
      // Include all-zero box (b==0), tiny box (b==1), large box (b==2), and random boxes across [1e-6, 1e4].
      const float boxScale = (b == 0) ? 0.0f : (b == 1) ? 1e-6f : (b == 2) ? 1e4f : std::pow(10.0f, logMag(rng));
      for (uint32_t t = 0; t < kBoxTokens; ++t) {
        const uint32_t tok = b * kBoxTokens + t;
        for (uint32_t h = 0; h < DCBOX_KV_HEADS; ++h) {
          float raw[DCBOX_HEAD_DIM];
          float amax = 0.0f;
          for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
            raw[d] = (b == 0) ? 0.0f : unit(rng) * boxScale;
            amax = std::max(amax, std::fabs(raw[d]));
          }
          const size_t rowBase = size_t{tok} * DCBOX_KV_HEADS + h;
          const float tokScale = amax == 0.0f ? 0.0f : amax / 127.0f;
          kScales[rowBase] = tokScale;
          double sumSq = 0.0;
          for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
            if (isInt8) {
              const int8_t code = amax == 0.0f ? int8_t{0}
                                               : static_cast<int8_t>(std::clamp<int>(
                                                     static_cast<int>(std::rint(raw[d] * 127.0f / amax)), -127, 127));
              kInt8[rowBase * DCBOX_HEAD_DIM + d] = code;
              const float recon = static_cast<float>(code) * tokScale;
              sumSq += double(recon) * double(recon);
            } else {
              const uint16_t bf = floatToBf16(raw[d]);
              kBf16[rowBase * DCBOX_HEAD_DIM + d] = bf;
              const float recon = bf16ToFloat(bf);
              sumSq += double(recon) * double(recon);
            }
          }
          kNorm2[rowBase] = static_cast<float>(std::sqrt(sumSq));
        }
      }
    }

    writeZeroU32(faultBuf);
    CommandGraph graph;
    if (isInt8) {
      MetalBuffer kBuf = sharedBuffer(backend, kInt8.size() * sizeof(int8_t));
      MetalBuffer sBuf = sharedBuffer(backend, kScales.size() * sizeof(float));
      std::memcpy(kBuf.contents(), kInt8.data(), kInt8.size());
      std::memcpy(sBuf.contents(), kScales.data(), kScales.size() * sizeof(float));
      DcBoxIndexer::addBuildInt8(graph, kBuf, sBuf, dummyTable, dummyTable, boxesBuf, faultBuf,
                                 {.boxTokens = kBoxTokens, .firstBox = 0, .boxCount = kBoxes, .int8Keys = true});
      DcBoxIndexer::addScore(graph, qBuf, boxesBuf, dummyTable, ubBuf, midBuf, faultBuf,
                             {.rows = kRows, .totalBoxes = kBoxes, .boxTokens = kBoxTokens});
      static_cast<void>(runGraph(backend, graph));
    } else {
      MetalBuffer kBuf = sharedBuffer(backend, kBf16.size() * sizeof(uint16_t));
      std::memcpy(kBuf.contents(), kBf16.data(), kBf16.size() * sizeof(uint16_t));
      DcBoxIndexer::addBuildBf16(graph, kBuf, dummyTable, dummyTable, boxesBuf, faultBuf,
                                 {.boxTokens = kBoxTokens, .firstBox = 0, .boxCount = kBoxes, .int8Keys = false});
      DcBoxIndexer::addScore(graph, qBuf, boxesBuf, dummyTable, ubBuf, midBuf, faultBuf,
                             {.rows = kRows, .totalBoxes = kBoxes, .boxTokens = kBoxTokens});
      static_cast<void>(runGraph(backend, graph));
    }

    require(readU32(faultBuf) == DCBOX_FAULT_NONE, "unexpected nonfinite fault in normal-range enclosure test");

    // 1. Verify exact endpoint outward enclosure on every built box.
    const auto *boxes = static_cast<const DcBoxLayerPair *>(boxesBuf.contents());
    for (uint32_t b = 0; b < kBoxes; ++b) {
      require(boxes[b].flags == 0u, "unexpected mandatory flag on normal-range box");
      if (b == 0) {
        require(boxes[b].scale[0] == 0 && boxes[b].scale[1] == 0, "all-zero box did not have scale 0.0h");
      }
      for (uint32_t h = 0; h < DCBOX_KV_HEADS; ++h) {
        const float hs = fp16ToFloat(boxes[b].scale[h]);
        for (uint32_t t = 0; t < kBoxTokens; ++t) {
          const size_t rowBase = size_t{b * kBoxTokens + t} * DCBOX_KV_HEADS + h;
          for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
            const float kv = isInt8 ? static_cast<float>(kInt8[rowBase * DCBOX_HEAD_DIM + d]) * kScales[rowBase]
                                    : bf16ToFloat(kBf16[rowBase * DCBOX_HEAD_DIM + d]);
            const float lo = hs * static_cast<float>(boxes[b].b_min[h][d]);
            const float hi = hs * static_cast<float>(boxes[b].b_max[h][d]);
            require(lo <= kv && kv <= hi, "outward endpoint enclosure violated on built DcBoxLayerPair");
          }
        }
      }
    }

    // 2. Verify UB_box >= exact dot-product (within 1e-5 * ||q||_2 * ||k||_2) across all > 10^6 vectors.
    const auto *ubKeys = static_cast<const uint32_t *>(ubBuf.contents());
    uint64_t violations = 0;
    uint64_t evaluatedPairs = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t b = 0; b < kBoxes; ++b) {
        const uint32_t gpuUbKey = ubKeys[size_t{r} * kBoxes + b];
        require(gpuUbKey != DCBOX_MANDATORY_KEY && gpuUbKey != DCBOX_MASKED_KEY,
                "unexpected sentinel key in normal-range enclosure test");
        const float gpuUb = DcBoxIndexer::radixKeyToFloat(gpuUbKey);
        for (uint32_t h = 0; h < DCBOX_KV_HEADS; ++h) {
          for (uint32_t g = 0; g < DCBOX_GQA_GROUP; ++g) {
            const uint32_t qh = h * DCBOX_GQA_GROUP + g;
            const float *qp = &qFloat[(size_t{r} * DCBOX_QUERY_HEADS + qh) * DCBOX_HEAD_DIM];
            const float qn = qNorm2[size_t{r} * DCBOX_QUERY_HEADS + qh];
            ++evaluatedPairs;
            for (uint32_t t = 0; t < kBoxTokens; ++t) {
              const size_t rowBase = size_t{b * kBoxTokens + t} * DCBOX_KV_HEADS + h;
              float exactDot = 0.0f;
              if (isInt8) {
                float rawDot = 0.0f;
                const int8_t *kp = &kInt8[rowBase * DCBOX_HEAD_DIM];
                for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) rawDot += qp[d] * static_cast<float>(kp[d]);
                exactDot = rawDot * kScales[rowBase];
              } else {
                const uint16_t *kp = &kBf16[rowBase * DCBOX_HEAD_DIM];
                for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) exactDot += qp[d] * bf16ToFloat(kp[d]);
              }
              const float tol = 1e-5f * qn * kNorm2[rowBase];
              if (gpuUb + tol < exactDot) ++violations;
            }
          }
        }
      }
    }
    require(evaluatedPairs >= 1'000'000, "enclosure test evaluated fewer than 10^6 query-head x box pairs");
    require(violations == 0,
            std::string("outward UB_box violated empirical bound on ") + (isInt8 ? "INT8" : "BF16") + ": " +
                std::to_string(violations));
  }
}

// Combined unscaled+scaled overflow guard, fp16 scale overflow, char+char midpoint non-wrap,
// mandatoryCount > K_far recency & counter, and /status JSON emission.
void testOverflowMidpointAndMandatoryRecency(MetalBackend &backend) {
  constexpr uint32_t kBoxTokens = 16;
  constexpr uint32_t kBoxes = 4;
  constexpr uint32_t kTokens = kBoxes * kBoxTokens;

  // Box 0: k_0 = 127 * 2^-14 (hs = 2^-14) — trips unscaled overflow when q_0 = -2^122!
  // Box 1: k_0 = 1e7f on KV head 1 — trips fp16 scale overflow (DCBOX_FLAG_MANDATORY_H1)!
  // Box 2: all k_d = +127.0f — tests char(+127) + char(+127) == +254 (never wraps to -2)!
  // Box 3: all k_d = -127.0f — tests char(-127) + char(-127) == -254 (never wraps to +2)!
  std::vector<uint16_t> kBf16(size_t{kTokens} * DCBOX_KV_HEADS * DCBOX_HEAD_DIM, floatToBf16(0.0f));
  for (uint32_t t = 0; t < kBoxTokens; ++t) {
    // Box 0, head 0, dim 0 = 127 * 2^-14
    kBf16[(size_t{0 * kBoxTokens + t} * DCBOX_KV_HEADS + 0) * DCBOX_HEAD_DIM + 0] =
        floatToBf16(127.0f * 6.103515625e-5f);
    // Box 1, head 1, dim 0 = 1e7f (> 127 * 65504)
    kBf16[(size_t{1 * kBoxTokens + t} * DCBOX_KV_HEADS + 1) * DCBOX_HEAD_DIM + 0] = floatToBf16(1e7f);
    for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
      kBf16[(size_t{2 * kBoxTokens + t} * DCBOX_KV_HEADS + 0) * DCBOX_HEAD_DIM + d] = floatToBf16(127.0f);
      kBf16[(size_t{3 * kBoxTokens + t} * DCBOX_KV_HEADS + 0) * DCBOX_HEAD_DIM + d] = floatToBf16(-127.0f);
    }
  }

  MetalBuffer kBuf = sharedBuffer(backend, kBf16.size() * sizeof(uint16_t));
  std::memcpy(kBuf.contents(), kBf16.data(), kBf16.size() * sizeof(uint16_t));
  MetalBuffer dummyTable = sharedBuffer(backend, sizeof(SplashKvPage));
  MetalBuffer boxesBuf = sharedBuffer(backend, kBoxes * sizeof(DcBoxLayerPair));
  MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
  writeZeroU32(faultBuf);

  {
    CommandGraph graph;
    DcBoxIndexer::addBuildBf16(graph, kBuf, dummyTable, dummyTable, boxesBuf, faultBuf,
                               {.boxTokens = kBoxTokens, .firstBox = 0, .boxCount = kBoxes, .int8Keys = false});
    static_cast<void>(runGraph(backend, graph));
  }
  require(readU32(faultBuf) == DCBOX_FAULT_NONE, "finite overflow boxes falsely tripped nonfinite fault");

  const auto *boxes = static_cast<const DcBoxLayerPair *>(boxesBuf.contents());
  require(boxes[0].flags == 0u && boxes[0].scale[0] == 0x0400u && boxes[0].b_max[0][0] == 127,
          "Box 0 did not produce hs=2^-14 and b_max=127");
  require(boxes[1].flags == DCBOX_FLAG_MANDATORY_H1 && boxes[1].scale[1] == 0u,
          "Box 1 did not set DCBOX_FLAG_MANDATORY_H1 with scale=0.0h on fp16 scale overflow");
  require(boxes[2].flags == 0u && boxes[2].b_min[0][0] == 127 && boxes[2].b_max[0][0] == 127,
          "Box 2 did not produce b_min=b_max=+127");
  require(boxes[3].flags == 0u && boxes[3].b_min[0][0] == -127 && boxes[3].b_max[0][0] == -127,
          "Box 3 did not produce b_min=b_max=-127");

  // Row 0: q_0 = -2^122 on head 0 (exact power of 2 in bf16) -> trips combined unscaled+scaled overflow guard!
  // Row 1: q_d = +1.0f on head 0 (0 on head 16..31) -> tests midpoint non-wrap on Box 2 (+16256) and Box 3 (-16256)!
  std::vector<uint16_t> qBf16(size_t{2} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM, floatToBf16(0.0f));
  const float qOverflow = -std::ldexp(1.0f, 122);
  qBf16[(0 * DCBOX_QUERY_HEADS + 0) * DCBOX_HEAD_DIM + 0] = floatToBf16(qOverflow);
  for (uint32_t d = 0; d < DCBOX_HEAD_DIM; ++d) {
    qBf16[(1 * DCBOX_QUERY_HEADS + 0) * DCBOX_HEAD_DIM + d] = floatToBf16(1.0f);
  }

  MetalBuffer qBuf = sharedBuffer(backend, qBf16.size() * sizeof(uint16_t));
  std::memcpy(qBuf.contents(), qBf16.data(), qBf16.size() * sizeof(uint16_t));
  MetalBuffer ubBuf = sharedBuffer(backend, size_t{2} * kBoxes * sizeof(uint32_t));
  MetalBuffer midBuf = sharedBuffer(backend, size_t{2} * kBoxes * sizeof(uint32_t));
  writeZeroU32(faultBuf);

  {
    CommandGraph graph;
    DcBoxIndexer::addScore(graph, qBuf, boxesBuf, dummyTable, ubBuf, midBuf, faultBuf,
                           {.rows = 2, .totalBoxes = kBoxes, .boxTokens = kBoxTokens});
    static_cast<void>(runGraph(backend, graph));
  }
  require(readU32(faultBuf) == DCBOX_FAULT_NONE, "finite overflow score falsely tripped nonfinite fault");
  const auto *ub = static_cast<const uint32_t *>(ubBuf.contents());
  const auto *mid = static_cast<const uint32_t *>(midBuf.contents());

  // Row 0, Box 0: unscaled q_0 * 127 = -6.75e38 overflows FP32 even though hs * 127 * |q_0| < FLT_MAX/4!
  require(ub[0] == DCBOX_MANDATORY_KEY && mid[0] == DCBOX_MANDATORY_KEY,
          "combined unscaled+scaled overflow guard did not route q=-2^122, hs=2^-14 to 0xFFFFFFFFu");
  // Row 1, Box 1: DCBOX_FLAG_MANDATORY_H1 must propagate to 0xFFFFFFFFu BEFORE head reduction even with q_h1=0!
  require(ub[1 * kBoxes + 1] == DCBOX_MANDATORY_KEY && mid[1 * kBoxes + 1] == DCBOX_MANDATORY_KEY,
          "DCBOX_FLAG_MANDATORY_H1 did not route to 0xFFFFFFFFu before head reduction");
  // Row 1, Box 2: char(+127)+char(+127) widened in int -> mid = +16256.0f (NOT wrapped -128.0f)!
  const float midPos = DcBoxIndexer::radixKeyToFloat(mid[1 * kBoxes + 2]);
  require(std::fabs(midPos - 16256.0f) < 1.0f,
          "Box 2 (+127,+127) midpoint wrapped: got " + std::to_string(midPos));
  // Row 1, Box 3: head 0 has -16256, heads 1..31 have 0.0 -> set all 16 heads of h=0 and h=1 to +1.0f to verify -16256!
  {
    std::vector<uint16_t> qNeg(size_t{1} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM, floatToBf16(1.0f));
    // Also populate head 1 of Box 3 with -127.0f so max over all 32 Q heads is -16256.0f.
    auto *boxesMut = static_cast<DcBoxLayerPair *>(boxesBuf.contents());
    boxesMut[3].scale[1] = boxesMut[3].scale[0];
    std::memset(boxesMut[3].b_min[1], -127, DCBOX_HEAD_DIM);
    std::memset(boxesMut[3].b_max[1], -127, DCBOX_HEAD_DIM);
    MetalBuffer qNegBuf = sharedBuffer(backend, qNeg.size() * sizeof(uint16_t));
    std::memcpy(qNegBuf.contents(), qNeg.data(), qNeg.size() * sizeof(uint16_t));
    CommandGraph graph;
    DcBoxIndexer::addScore(graph, qNegBuf, boxesBuf, dummyTable, ubBuf, midBuf, faultBuf,
                           {.rows = 1, .totalBoxes = kBoxes, .boxTokens = kBoxTokens});
    static_cast<void>(runGraph(backend, graph));
    const float midNeg = DcBoxIndexer::radixKeyToFloat(static_cast<const uint32_t *>(midBuf.contents())[3]);
    require(std::fabs(midNeg - (-16256.0f)) < 1.0f,
            "Box 3 (-127,-127) midpoint wrapped: got " + std::to_string(midNeg));
  }

  // Test mandatoryCount > K_far: 13 mandatory boxes scattered in [4, 200), K_far = 8 -> 8 most recent (box_id DESC) + counter!
  constexpr uint32_t kTotal = 260;
  constexpr uint32_t kSink = 4, kHot = 60, kFar = 8;
  std::vector<uint32_t> ubArr(kTotal, DcBoxIndexer::floatToRadixKey(1.0f));
  std::vector<uint32_t> midArr(kTotal, DcBoxIndexer::floatToRadixKey(1.0f));
  const std::vector<uint32_t> mandIds = {5, 11, 22, 33, 44, 55, 66, 77, 88, 99, 120, 150, 195};
  for (uint32_t b : mandIds) {
    ubArr[b] = DCBOX_MANDATORY_KEY;
    midArr[b] = DCBOX_MANDATORY_KEY;
  }

  MetalBuffer ubSel = sharedBuffer(backend, kTotal * sizeof(uint32_t));
  MetalBuffer midSel = sharedBuffer(backend, kTotal * sizeof(uint32_t));
  std::memcpy(ubSel.contents(), ubArr.data(), kTotal * sizeof(uint32_t));
  std::memcpy(midSel.contents(), midArr.data(), kTotal * sizeof(uint32_t));
  const uint32_t maskWords = (kTotal * 4 + 31) / 32;
  const uint32_t subStride = (kSink + kHot + kFar) * 4 + 8;
  MetalBuffer maskOut = sharedBuffer(backend, maskWords * sizeof(uint32_t));
  MetalBuffer sbOut = sharedBuffer(backend, subStride * sizeof(uint32_t));
  MetalBuffer sbCnt = sharedBuffer(backend, sizeof(uint32_t));
  MetalBuffer overflowCnt = sharedBuffer(backend, sizeof(uint32_t));
  writeZeroU32(overflowCnt);

  const DcBoxSelectRequest selReq{.rows = 1,
                                  .totalBoxes = kTotal,
                                  .scoreStride = kTotal,
                                  .boxTokens = 16,
                                  .firstQueryPosition = 0,
                                  .causalClip = false,
                                  .sinkBoxes = kSink,
                                  .hotBoxes = kHot,
                                  .kFar = kFar,
                                  .maskWords = maskWords,
                                  .outSubblockStride = subStride,
                                  .includeOpenBox = false};
  {
    CommandGraph graph;
    DcBoxIndexer::addSelect(graph, ubSel, midSel, maskOut, sbOut, sbCnt, overflowCnt, selReq);
    static_cast<void>(runGraph(backend, graph));
  }
  require(readU32(overflowCnt) == 1u, "mandatoryCount > K_far did not increment mandatory_overflows counter");
  const CpuSelectResult expected = cpuSelectOracle(ubArr, midArr, 0, 0, selReq);
  require(expected.mandatoryOverflow == 1u, "CPU oracle mismatch");
  const uint32_t gotCount = readU32(sbCnt);
  require(gotCount == expected.subblocks.size(), "mandatory overflow subblock count mismatch");
  const auto *gotSb = static_cast<const uint32_t *>(sbOut.contents());
  for (uint32_t i = 0; i < gotCount; ++i) {
    require(gotSb[i] == expected.subblocks[i], "mandatory overflow did not pick K_far most recent boxes");
  }

  // Verify kv_spill.dcbox_mandatory_overflows emits in /status JSON.
  {
    DeviceCapabilities dev;
    dev.deviceName = "test";
    dev.appleGpuFamily = 9;
    dev.macosMajor = 26;
    dev.macosMinor = 4;
    dev.physicalMemoryBytes = 32 * kGiB;
    dev.recommendedMaxWorkingSetBytes = 24 * kGiB;
    dev.maxBufferLengthBytes = 16 * kGiB;
    dev.maxThreadgroupMemoryBytes = 32768;
    dev.maxThreadgroupWidth = 1024;
    dev.hasUnifiedMemory = true;
    engine::ModelMemoryProfile prof = test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB);
    prof.targetKvLayout = kv::Layout{13, 2, 128, kv::Format::Int8, 0, true, 0, 0, kv::Reads::SelectedBlocks,
                                     kv::IndexKind::DcBox, 16};
    const engine::EngineMemoryPlan plan = test::requireMemoryPlan(dev, prof);
    engine::StatusSample sample{};
    sample.kvSpill = engine::StatusSample::KvSpill{.dcboxMandatoryOverflows = readU32(overflowCnt)};
    const std::string json = engine::runtimeStatusJson({.plan = plan,
                                                        .cacheIdentity = engine::RuntimeCacheIdentity{},
                                                        .warmup = engine::WarmupReport{},
                                                        .memoryAudit = engine::MemoryAuditResult{}},
                                                       sample);
    require(json.find("\"dcbox_mandatory_overflows\":1") != std::string::npos,
            "Status JSON did not emit kv_spill.dcbox_mandatory_overflows");
  }
}

// Pre-quantization/pre-use nonfinite NaN/Inf faults inside:
// (a) unfinished open box (pos < B, 0 completed boxes),
// (b) unscored hot-only row (0 eligible far boxes),
// (c) direct dcbox_build nonfinite key/scale rejection.
void testPreQuantNonfiniteFaultsBlockPublication(MetalBackend &backend) {
  constexpr uint32_t kQHeads = 32, kKvHeads = 2, kDim = 128;
  constexpr uint32_t kQWidth = 2 * kQHeads * kDim; // Gated, GatesAfterQueries=true
  constexpr uint32_t kKWidth = kKvHeads * kDim;
  constexpr uint32_t kPackedStride = kQWidth + 2 * kKWidth;
  const kv::Layout layout{1, kKvHeads, kDim, kv::Format::Int8, 0, true, 0, 0, kv::Reads::SelectedBlocks,
                          kv::IndexKind::DcBox, 16};
  const uint32_t kExtentPages = layout.extentAlignmentPages();
  kv::PageStorage storage(backend, test::admitAll, layout, kExtentPages, kExtentPages);
  require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "allocate Full extent failed");

  std::vector<uint32_t> pages(4);
  std::iota(pages.begin(), pages.end(), 0u);
  MetalBuffer pageTable =
      backend.allocateBuffer(pages.size() * sizeof(SplashKvPage), metal::BufferStorage::Shared, "dcbox-pt",
                             metal::BufferReach::Addressed);
  storage.writeEntries(pages, 0, pageTable);
  const auto pageTables = std::make_shared<std::vector<MetalBuffer>>(std::vector<MetalBuffer>{pageTable});

  MetalBuffer qNorm = sharedBuffer(backend, kDim * sizeof(float));
  MetalBuffer kNorm = sharedBuffer(backend, kDim * sizeof(float));
  for (uint32_t d = 0; d < kDim; ++d) {
    static_cast<float *>(qNorm.contents())[d] = 1.0f;
    static_cast<float *>(kNorm.contents())[d] = 1.0f;
  }

  const auto runCheckedQkv = [&](uint32_t committedTokens, uint32_t rows, uint32_t badRow, int badKind) -> uint32_t {
    // badKind: 0=clean, 1=NaN K, 2=+Inf V, 3=NaN Q, 4=-Inf Gate
    // Fill target KV page with sentinel byte 0x5A so we can verify zero KV writes on faulted row.
    const uint32_t targetPage = (committedTokens + badRow) / kv::kPageTokens;
    for (const auto span : storage.spans(targetPage)) {
      std::memset(span.data(), 0x5A, span.size());
    }

    std::vector<uint16_t> qkv(size_t{rows} * kPackedStride, floatToBf16(0.5f));
    const uint16_t kNanBf16 = 0x7FC0u;
    const uint16_t kPosInfBf16 = 0x7F80u;
    const uint16_t kNegInfBf16 = 0xFF80u;
    const size_t base = size_t{badRow} * kPackedStride;
    if (badKind == 1) qkv[base + kQWidth + 13] = kNanBf16;                      // K head 0, dim 13
    if (badKind == 2) qkv[base + kQWidth + kKWidth + kDim + 7] = kPosInfBf16;   // V head 1, dim 7
    if (badKind == 3) qkv[base + 5 * kDim + 3] = kNanBf16;                      // Q head 5, dim 3
    if (badKind == 4) qkv[base + kQHeads * kDim + 2 * kDim + 11] = kNegInfBf16; // Gate head 2, dim 11

    const uint32_t chunkStride = ((rows + kv::kPageTokens - 1) / kv::kPageTokens) * kv::kPageTokens;
    MetalBuffer qkvBuf = sharedBuffer(backend, qkv.size() * sizeof(uint16_t));
    std::memcpy(qkvBuf.contents(), qkv.data(), qkv.size() * sizeof(uint16_t));
    MetalBuffer queriesBuf = sharedBuffer(backend, size_t{chunkStride} * kQHeads * kDim * sizeof(uint16_t));
    std::memset(queriesBuf.contents(), 0x33, queriesBuf.sizeBytes());
    MetalBuffer layoutBuf = sharedBuffer(backend, sizeof(SplashLaneRows));
    *static_cast<SplashLaneRows *>(layoutBuf.contents()) = SplashLaneRows{.first = 0, .rows = rows};
    MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(faultBuf);

    SplashAttentionParams params{};
    params.sequences = 1;
    params.rows = rows;
    params.kv = storage.layers()[0];
    params.sequence[0].committed_tokens = committedTokens;
    params.sequence[0].row_bound = rows;
    params.sequence[0].chunk_stride = chunkStride;
    params.sequence[0].stage_row = 0;
    params.sequence[0].page_table_entries = static_cast<uint32_t>(pages.size());

    CommandGraph graph;
    graph.add("attention_q8_qkv_kv2_g16_d128_nope_e5_vt_f32_checked",
              {qkvBuf, qNorm, kNorm, queriesBuf, layoutBuf, faultBuf}, params,
              {kQHeads + kKvHeads, rows, 1}, {kDim, 1, 1});
    graph.addresses(pageTables, false);
    static_cast<void>(runGraph(backend, graph));
    const uint32_t fault = readU32(faultBuf);

    // On faulted K/V head, verify zero KV scale bytes were written for that (head, token).
    if (badKind == 1 || badKind == 2) {
      const uint32_t faultHead = badKind == 1 ? 0u : 1u;
      const uint32_t tokInPage = (committedTokens + badRow) % kv::kPageTokens;
      const auto spans = storage.spans(targetPage);
      // spans[1] is key_scales, spans[3] is value_scales.
      const auto *kScales = reinterpret_cast<const uint32_t *>(spans[1].data());
      const auto *vScales = reinterpret_cast<const uint32_t *>(spans[3].data());
      const uint32_t scaleIdx = faultHead * kv::kPageTokens + tokInPage;
      require(kScales[scaleIdx] == 0x5A5A5A5Au && vScales[scaleIdx] == 0x5A5A5A5Au,
              "nonfinite K/V row still published scales into KV page");
    }
    return fault;
  };

  // (a) Unfinished open box: pos = 5 < B=16 (0 completed boxes!).
  require(DcBoxIndexer::canPublish(runCheckedQkv(0, 8, 5, 0)), "clean open-box QKV tripped fault");
  {
    const uint32_t fK = runCheckedQkv(0, 8, 5, 1);
    require((fK & DCBOX_FAULT_NONFINITE_K) != 0 && !DcBoxIndexer::canPublish(fK),
            "NaN K in unfinished open box (pos<B) did not set fault & block publication");
    const uint32_t fV = runCheckedQkv(0, 8, 3, 2);
    require((fV & DCBOX_FAULT_NONFINITE_V) != 0 && !DcBoxIndexer::canPublish(fV),
            "+Inf V in unfinished open box (pos<B) did not set fault & block publication");
    const uint32_t fQ = runCheckedQkv(0, 8, 2, 3);
    require((fQ & DCBOX_FAULT_NONFINITE_Q) != 0 && !DcBoxIndexer::canPublish(fQ),
            "NaN Q in unfinished open box (pos<B) did not set fault & block publication");
    const uint32_t fG = runCheckedQkv(0, 8, 4, 4);
    require((fG & DCBOX_FAULT_NONFINITE_Q) != 0 && !DcBoxIndexer::canPublish(fG),
            "-Inf gate in unfinished open box (pos<B) did not set fault & block publication");
  }

  // (b) Unscored hot-only row: committedTokens = 32 (2 completed boxes, sink=4, hot=128 -> 0 eligible far boxes!).
  {
    const uint32_t fHotK = runCheckedQkv(32, 4, 1, 1);
    require((fHotK & DCBOX_FAULT_NONFINITE_K) != 0 && !DcBoxIndexer::canPublish(fHotK),
            "NaN K in unscored hot-only row (0 far boxes) did not fault");

    // Also test attention output finiteness guard (dcbox_check_bf16_finite / dcbox_check_f32_finite).
    MetalBuffer outBf16 = sharedBuffer(backend, 256 * sizeof(uint16_t));
    for (uint32_t i = 0; i < 256; ++i) static_cast<uint16_t *>(outBf16.contents())[i] = floatToBf16(1.25f);
    static_cast<uint16_t *>(outBf16.contents())[199] = 0x7FC0u; // NaN output
    MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(faultBuf);
    CommandGraph graph;
    DcBoxIndexer::addCheckBf16Finite(graph, outBf16, 256, DCBOX_FAULT_NONFINITE_OUT, faultBuf);
    static_cast<void>(runGraph(backend, graph));
    const uint32_t fOut = readU32(faultBuf);
    require((fOut & DCBOX_FAULT_NONFINITE_OUT) != 0 && !DcBoxIndexer::canPublish(fOut),
            "NaN attention output did not set DCBOX_FAULT_NONFINITE_OUT");
  }

  // (c) Direct dcbox_build_bf16 / dcbox_build_int8 nonfinite rejection leaves destination untouched.
  {
    MetalBuffer dummyTable = sharedBuffer(backend, sizeof(SplashKvPage));
    MetalBuffer boxOut = sharedBuffer(backend, sizeof(DcBoxLayerPair));
    std::memset(boxOut.contents(), 0xA5, sizeof(DcBoxLayerPair));
    MetalBuffer kBuf = sharedBuffer(backend, 16 * kKvHeads * kDim * sizeof(uint16_t));
    for (size_t i = 0; i < 16 * kKvHeads * kDim; ++i)
      static_cast<uint16_t *>(kBuf.contents())[i] = floatToBf16(0.25f);
    static_cast<uint16_t *>(kBuf.contents())[7 * kKvHeads * kDim + 99] = 0x7F80u; // +Inf
    MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(faultBuf);
    CommandGraph graph;
    DcBoxIndexer::addBuildBf16(graph, kBuf, dummyTable, dummyTable, boxOut, faultBuf,
                               {.boxTokens = 16, .firstBox = 0, .boxCount = 1, .int8Keys = false});
    static_cast<void>(runGraph(backend, graph));
    require((readU32(faultBuf) & DCBOX_FAULT_NONFINITE_BOX) != 0, "dcbox_build_bf16 did not fault on +Inf key");
    const auto *bytes = static_cast<const uint8_t *>(boxOut.contents());
    for (size_t i = 0; i < sizeof(DcBoxLayerPair); ++i) {
      require(bytes[i] == 0xA5, "dcbox_build_bf16 published into boxOut despite nonfinite key");
    }

    // INT8 nonfinite scale rejection.
    std::memset(boxOut.contents(), 0xA5, sizeof(DcBoxLayerPair));
    MetalBuffer q8Buf = sharedBuffer(backend, 16 * kKvHeads * kDim * sizeof(int8_t));
    std::memset(q8Buf.contents(), 12, q8Buf.sizeBytes());
    MetalBuffer sBuf = sharedBuffer(backend, 16 * kKvHeads * sizeof(float));
    for (size_t i = 0; i < 16 * kKvHeads; ++i) static_cast<float *>(sBuf.contents())[i] = 0.05f;
    static_cast<float *>(sBuf.contents())[5] = std::numeric_limits<float>::quiet_NaN();
    writeZeroU32(faultBuf);
    CommandGraph graph2;
    DcBoxIndexer::addBuildInt8(graph2, q8Buf, sBuf, dummyTable, dummyTable, boxOut, faultBuf,
                               {.boxTokens = 16, .firstBox = 0, .boxCount = 1, .int8Keys = true});
    static_cast<void>(runGraph(backend, graph2));
    require((readU32(faultBuf) & DCBOX_FAULT_NONFINITE_BOX) != 0, "dcbox_build_int8 did not fault on NaN scale");
    for (size_t i = 0; i < sizeof(DcBoxLayerPair); ++i) {
      require(bytes[i] == 0xA5, "dcbox_build_int8 published into boxOut despite nonfinite scale");
    }
  }

  // (d) Batched 2-lane per-sequence fault isolation in a SINGLE Metal dispatch:
  // Lane 0 carries a nonfinite K/V (and in a second dispatch, nonfinite Q), while Lane 1 is completely finite.
  // Verify faultWords[0] faults (canPublish == false), faultWords[1] stays clean (canPublish == true), and
  // Lane 1 still stores valid quantized KV while Lane 0's KV page stays untouched.
  for (const bool badQ : {false, true}) {
    const uint32_t lane0Page = 0, lane1Page = 1;
    for (const uint32_t p : {lane0Page, lane1Page}) {
      for (const auto span : storage.spans(p)) std::memset(span.data(), 0x5A, span.size());
    }
    const uint32_t rowsPerLane = 4;
    const uint32_t totalRows = 2 * rowsPerLane;
    const uint32_t chunkStride = kv::kPageTokens;
    std::vector<uint16_t> qkv(size_t{totalRows} * kPackedStride, floatToBf16(0.5f));
    const size_t lane0RowBase = size_t{1} * kPackedStride;
    if (badQ) {
      qkv[lane0RowBase + 3 * kDim + 9] = 0x7FC0u; // NaN Q on Lane 0 only
    } else {
      qkv[lane0RowBase + kQWidth + 11] = 0x7FC0u; // NaN K on Lane 0 head 0 only
    }
    MetalBuffer qkvBuf = sharedBuffer(backend, qkv.size() * sizeof(uint16_t));
    std::memcpy(qkvBuf.contents(), qkv.data(), qkv.size() * sizeof(uint16_t));
    MetalBuffer queriesBuf = sharedBuffer(backend, size_t{2 * chunkStride} * kQHeads * kDim * sizeof(uint16_t));
    std::memset(queriesBuf.contents(), 0x33, queriesBuf.sizeBytes());
    MetalBuffer layoutBuf = sharedBuffer(backend, 2 * sizeof(SplashLaneRows));
    auto *laneRows = static_cast<SplashLaneRows *>(layoutBuf.contents());
    laneRows[0] = SplashLaneRows{.first = 0, .rows = rowsPerLane};
    laneRows[1] = SplashLaneRows{.first = rowsPerLane, .rows = rowsPerLane};
    MetalBuffer faultBuf = sharedBuffer(backend, 2 * sizeof(uint32_t));
    std::memset(faultBuf.contents(), 0, 2 * sizeof(uint32_t));

    // Separate page tables for Lane 0 (page 0) and Lane 1 (page 1).
    MetalBuffer pt0 = backend.allocateBuffer(sizeof(SplashKvPage), metal::BufferStorage::Shared, "dcbox-pt0",
                                             metal::BufferReach::Addressed);
    MetalBuffer pt1 = backend.allocateBuffer(sizeof(SplashKvPage), metal::BufferStorage::Shared, "dcbox-pt1",
                                             metal::BufferReach::Addressed);
    const std::array<uint32_t, 1> p0{lane0Page}, p1{lane1Page};
    storage.writeEntries(p0, 0, pt0);
    storage.writeEntries(p1, 0, pt1);
    const auto twoPts = std::make_shared<std::vector<MetalBuffer>>(std::vector<MetalBuffer>{pt0, pt1});

    SplashAttentionParams params{};
    params.sequences = 2;
    params.rows = totalRows;
    params.kv = storage.layers()[0];
    for (uint32_t seq = 0; seq < 2; ++seq) {
      params.sequence[seq].committed_tokens = 0;
      params.sequence[seq].row_bound = rowsPerLane;
      params.sequence[seq].chunk_stride = chunkStride;
      params.sequence[seq].stage_row = seq * chunkStride;
      params.sequence[seq].page_table_entries = 1;
    }

    CommandGraph graph;
    graph.add("attention_q8_qkv_kv2_g16_d128_nope_e5_vt_f32_checked",
              {qkvBuf, qNorm, kNorm, queriesBuf, layoutBuf, faultBuf}, params,
              {kQHeads + kKvHeads, rowsPerLane, 2}, {kDim, 1, 1});
    graph.addresses(twoPts, false);
    static_cast<void>(runGraph(backend, graph));

    const auto *faultPtr = static_cast<const uint32_t *>(faultBuf.contents());
    const std::span<const uint32_t> faultWords(faultPtr, 2);
    const uint32_t wantBit = badQ ? DCBOX_FAULT_NONFINITE_Q : DCBOX_FAULT_NONFINITE_K;
    require((faultWords[0] & wantBit) != 0 && !DcBoxIndexer::canPublish(faultWords, 0),
            "batched 2-lane QKV check did not isolate fault to Lane 0");
    require(faultWords[1] == DCBOX_FAULT_NONE && DcBoxIndexer::canPublish(faultWords, 1),
            "batched 2-lane QKV check leaked Lane 0 fault into healthy Lane 1");
    if (!badQ) {
      const auto spans0 = storage.spans(lane0Page);
      const auto spans1 = storage.spans(lane1Page);
      const auto *kScales0 = reinterpret_cast<const uint32_t *>(spans0[1].data());
      const auto *kScales1 = reinterpret_cast<const uint32_t *>(spans1[1].data());
      require(kScales0[1] == 0x5A5A5A5Au, "faulted Lane 0 wrote KV scales into page 0");
      require(kScales1[1] != 0x5A5A5A5Au, "healthy Lane 1 failed to store KV scales into page 1");
    }
  }

  // (e) Batched 2-lane dcbox_check_bf16_finite & dcbox_check_f32_finite in single dispatches.
  {
    MetalBuffer bf16Buf = sharedBuffer(backend, 2 * 256 * sizeof(uint16_t));
    auto *bPtr = static_cast<uint16_t *>(bf16Buf.contents());
    for (uint32_t i = 0; i < 512; ++i) bPtr[i] = floatToBf16(1.5f);
    bPtr[73] = 0x7F80u; // +Inf in Lane 0 only; Lane 1 [256..511] is finite.
    MetalBuffer faultBuf = sharedBuffer(backend, 2 * sizeof(uint32_t));
    std::memset(faultBuf.contents(), 0, 2 * sizeof(uint32_t));
    CommandGraph g1;
    DcBoxIndexer::addCheckBf16Finite(g1, bf16Buf, 256, DCBOX_FAULT_NONFINITE_OUT, faultBuf, 2, 256);
    static_cast<void>(runGraph(backend, g1));
    const std::span<const uint32_t> f1(static_cast<const uint32_t *>(faultBuf.contents()), 2);
    require((f1[0] & DCBOX_FAULT_NONFINITE_OUT) != 0 && !DcBoxIndexer::canPublish(f1, 0) &&
                f1[1] == DCBOX_FAULT_NONE && DcBoxIndexer::canPublish(f1, 1),
            "batched 2-lane dcbox_check_bf16_finite did not isolate fault to Lane 0");

    MetalBuffer f32Buf = sharedBuffer(backend, 2 * 256 * sizeof(float));
    auto *fPtr = static_cast<float *>(f32Buf.contents());
    for (uint32_t i = 0; i < 512; ++i) fPtr[i] = -2.0f;
    fPtr[256 + 17] = std::numeric_limits<float>::quiet_NaN(); // NaN in Lane 1 only; Lane 0 is finite.
    std::memset(faultBuf.contents(), 0, 2 * sizeof(uint32_t));
    CommandGraph g2;
    DcBoxIndexer::addCheckF32Finite(g2, f32Buf, 256, DCBOX_FAULT_NONFINITE_OUT, faultBuf, 2, 256);
    static_cast<void>(runGraph(backend, g2));
    const std::span<const uint32_t> f2(static_cast<const uint32_t *>(faultBuf.contents()), 2);
    require(f2[0] == DCBOX_FAULT_NONE && DcBoxIndexer::canPublish(f2, 0) &&
                (f2[1] & DCBOX_FAULT_NONFINITE_OUT) != 0 && !DcBoxIndexer::canPublish(f2, 1),
            "batched 2-lane dcbox_check_f32_finite did not isolate fault to Lane 1");
  }
}

// 3-pass 32-bit signed radix exactness, 0.5 UB U 0.5 Mid dedup refill, B16->4 / B32->8 expansion,
// per-query causal prefill clipping, and paged PageStorage indexPlane round-trip.
void testRadixUnionExpansionCausalAndPaged(MetalBackend &backend) {
  // 1. 32-bit signed radix exactness + 0.5 UB U 0.5 Mid duplicate-skipping refill for both B=16 and B=32.
  for (const uint32_t boxTokens : {16u, 32u}) {
    constexpr uint32_t kTotal = 400;
    const uint32_t sink = boxTokens == 16 ? 4u : 2u;
    const uint32_t hot = boxTokens == 16 ? 32u : 16u;
    const uint32_t kFar = 37; // odd K_far tests ceil/floor split (k1=19, k2=18)

    std::vector<uint32_t> ubArr(kTotal);
    std::vector<uint32_t> midArr(kTotal);
    std::mt19937 rng(boxTokens * 1009u);
    std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
    for (uint32_t b = 0; b < kTotal; ++b) {
      ubArr[b] = DcBoxIndexer::floatToRadixKey(dist(rng));
      midArr[b] = DcBoxIndexer::floatToRadixKey(dist(rng));
    }
    // Inject tricky signed-float edge cases, 1-ULP neighbors, subnormals, -0.0f == +0.0f ties,
    // heavy UB/Mid overlap (forces duplicate-skipping refill!), and 3 mandatory boxes.
    ubArr[20] = DcBoxIndexer::floatToRadixKey(-0.0f);
    ubArr[21] = DcBoxIndexer::floatToRadixKey(+0.0f);
    ubArr[22] = DcBoxIndexer::floatToRadixKey(-std::numeric_limits<float>::denorm_min());
    ubArr[23] = DcBoxIndexer::floatToRadixKey(+std::numeric_limits<float>::denorm_min());
    ubArr[24] = DcBoxIndexer::floatToRadixKey(-1.0f);
    ubArr[25] = DcBoxIndexer::floatToRadixKey(std::nextafter(-1.0f, 0.0f));
    ubArr[26] = DcBoxIndexer::floatToRadixKey(1.0f);
    ubArr[27] = DcBoxIndexer::floatToRadixKey(std::nextafter(1.0f, 2.0f));
    // Create exact-tie cluster across pass 2 (low 10 bits) and box_id DESC tie-break.
    for (uint32_t b = 40; b < 60; ++b) ubArr[b] = DcBoxIndexer::floatToRadixKey(42.0f);
    // Make top UB boxes ALSO top Mid boxes to force duplicate-skipping refill in Pass B!
    for (uint32_t b = 100; b < 130; ++b) {
      ubArr[b] = DcBoxIndexer::floatToRadixKey(100.0f + float(b));
      midArr[b] = DcBoxIndexer::floatToRadixKey(500.0f + float(b));
    }
    // 3 mandatory boxes (< K_far)
    ubArr[12] = DCBOX_MANDATORY_KEY;
    ubArr[75] = DCBOX_MANDATORY_KEY;
    midArr[180] = DCBOX_MANDATORY_KEY;

    const uint32_t subPerBox = boxTokens / DCBOX_SUB_BLOCK_TOKENS;
    const uint32_t maskWords = (kTotal * subPerBox + 31) / 32;
    const uint32_t subStride = (sink + hot + kFar + 2) * subPerBox;
    MetalBuffer ubBuf = sharedBuffer(backend, kTotal * sizeof(uint32_t));
    MetalBuffer midBuf = sharedBuffer(backend, kTotal * sizeof(uint32_t));
    std::memcpy(ubBuf.contents(), ubArr.data(), kTotal * sizeof(uint32_t));
    std::memcpy(midBuf.contents(), midArr.data(), kTotal * sizeof(uint32_t));
    MetalBuffer maskOut = sharedBuffer(backend, maskWords * sizeof(uint32_t));
    MetalBuffer sbOut = sharedBuffer(backend, subStride * sizeof(uint32_t));
    MetalBuffer sbCnt = sharedBuffer(backend, sizeof(uint32_t));
    MetalBuffer overflowCnt = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(overflowCnt);

    const DcBoxSelectRequest req{.rows = 1,
                                 .totalBoxes = kTotal,
                                 .scoreStride = kTotal,
                                 .boxTokens = boxTokens,
                                 .firstQueryPosition = kTotal * boxTokens + 5,
                                 .causalClip = false,
                                 .sinkBoxes = sink,
                                 .hotBoxes = hot,
                                 .kFar = kFar,
                                 .maskWords = maskWords,
                                 .outSubblockStride = subStride,
                                 .includeOpenBox = true};
    {
      CommandGraph graph;
      DcBoxIndexer::addSelect(graph, ubBuf, midBuf, maskOut, sbOut, sbCnt, overflowCnt, req);
      static_cast<void>(runGraph(backend, graph));
    }

    require(readU32(overflowCnt) == 0u, "unexpected mandatory overflow");
    const CpuSelectResult oracle = cpuSelectOracle(ubArr, midArr, 0, req.firstQueryPosition, req);
    const uint32_t gotCount = readU32(sbCnt);
    require(gotCount == oracle.subblocks.size(),
            "radix select subblock count mismatch for B=" + std::to_string(boxTokens));
    const auto *gotSb = static_cast<const uint32_t *>(sbOut.contents());
    const auto *gotMask = static_cast<const uint32_t *>(maskOut.contents());
    for (uint32_t i = 0; i < gotCount; ++i) {
      require(gotSb[i] == oracle.subblocks[i],
              "radix select subblock ID mismatch at " + std::to_string(i));
      const uint32_t sb = gotSb[i];
      if (sb / 32 < maskWords) {
        require(((gotMask[sb / 32] >> (sb % 32)) & 1u) == 1u, "bitmap missing selected subblock");
      }
    }
    // Check bitmap has exact same popcount as emitted subblocks within maskWords range.
    uint32_t bitPop = 0;
    for (uint32_t w = 0; w < maskWords; ++w) bitPop += static_cast<uint32_t>(std::popcount(gotMask[w]));
    uint32_t expectedInMask = 0;
    for (uint32_t sb : oracle.subblocks) {
      if (sb / 32 < maskWords) ++expectedInMask;
    }
    require(bitPop == expectedInMask, "bitmap popcount does not match expanded subblock list");
  }

  // 2. Per-query causal prefill clipping (b < floor(t / B)) across 32 consecutive prefill query rows.
  {
    constexpr uint32_t kBoxTokens = 16;
    constexpr uint32_t kRows = 32;
    constexpr uint32_t kFirstPos = 512; // starts at box 32; row 31 is at pos 543 (box 33)
    constexpr uint32_t kTotalBoxes = 36; // includes future boxes 32..35 with huge scores!
    constexpr uint32_t kSink = 4, kHot = 8, kFar = 6;

    std::vector<uint32_t> ubArr(size_t{kRows} * kTotalBoxes);
    std::vector<uint32_t> midArr(size_t{kRows} * kTotalBoxes);
    for (uint32_t r = 0; r < kRows; ++r) {
      for (uint32_t b = 0; b < kTotalBoxes; ++b) {
        // Give future/open boxes huge scores (+1000 + b) to catch any causal leak!
        const float score = (b >= 32) ? (1000.0f + float(b)) : float((b * 17 + r * 5) % 29);
        ubArr[size_t{r} * kTotalBoxes + b] = DcBoxIndexer::floatToRadixKey(score);
        midArr[size_t{r} * kTotalBoxes + b] = DcBoxIndexer::floatToRadixKey(score * 0.5f);
      }
    }

    const uint32_t maskWords = (kTotalBoxes * 4 + 31) / 32;
    const uint32_t subStride = (kSink + kHot + kFar + 2) * 4;
    MetalBuffer ubBuf = sharedBuffer(backend, ubArr.size() * sizeof(uint32_t));
    MetalBuffer midBuf = sharedBuffer(backend, midArr.size() * sizeof(uint32_t));
    std::memcpy(ubBuf.contents(), ubArr.data(), ubArr.size() * sizeof(uint32_t));
    std::memcpy(midBuf.contents(), midArr.data(), midArr.size() * sizeof(uint32_t));
    MetalBuffer maskOut = sharedBuffer(backend, size_t{kRows} * maskWords * sizeof(uint32_t));
    MetalBuffer sbOut = sharedBuffer(backend, size_t{kRows} * subStride * sizeof(uint32_t));
    MetalBuffer sbCnt = sharedBuffer(backend, kRows * sizeof(uint32_t));
    MetalBuffer overflowCnt = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(overflowCnt);

    const DcBoxSelectRequest req{.rows = kRows,
                                 .totalBoxes = kTotalBoxes,
                                 .scoreStride = kTotalBoxes,
                                 .boxTokens = kBoxTokens,
                                 .firstQueryPosition = kFirstPos,
                                 .causalClip = true,
                                 .sinkBoxes = kSink,
                                 .hotBoxes = kHot,
                                 .kFar = kFar,
                                 .maskWords = maskWords,
                                 .outSubblockStride = subStride,
                                 .includeOpenBox = true};
    {
      CommandGraph graph;
      DcBoxIndexer::addSelect(graph, ubBuf, midBuf, maskOut, sbOut, sbCnt, overflowCnt, req);
      static_cast<void>(runGraph(backend, graph));
    }

    const auto *gotCnt = static_cast<const uint32_t *>(sbCnt.contents());
    const auto *gotSb = static_cast<const uint32_t *>(sbOut.contents());
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint32_t qPos = kFirstPos + r;
      const CpuSelectResult oracle = cpuSelectOracle(ubArr, midArr, r * kTotalBoxes, qPos, req);
      require(gotCnt[r] == oracle.subblocks.size(), "causal prefill row subblock count mismatch");
      for (uint32_t i = 0; i < gotCnt[r]; ++i) {
        const uint32_t sb = gotSb[size_t{r} * subStride + i];
        require(sb == oracle.subblocks[i], "causal prefill row subblock mismatch");
        require(sb <= qPos / DCBOX_SUB_BLOCK_TOKENS, "causal prefill leaked future subblock past floor(t/4)");
      }
    }
  }

  // 3. Paged PageStorage 13-layer parity (usePageTable = true with explicit pagedLayerByteStride) vs flat build+score!
  {
    constexpr uint32_t kBoxTokens = 16;
    constexpr uint32_t kPages = 8;
    constexpr uint32_t kBoxes = kPages * 2;
    constexpr uint32_t kLayers = 13;
    constexpr uint32_t kExtentPages = 512;
    const kv::Layout layout{kLayers, 2, 128, kv::Format::Int8, 0, true, 0, 0, kv::Reads::SelectedBlocks,
                            kv::IndexKind::DcBox, kBoxTokens};
    kv::PageStorage storage(backend, test::admitAll, layout, kExtentPages, kExtentPages);
    require(static_cast<bool>(storage.allocateExtent(0, kv::PageForm::Full)), "allocate MuseGlimmer INT8 extent failed");

    std::vector<uint32_t> pages(kPages);
    std::iota(pages.begin(), pages.end(), 0u);
    MetalBuffer kvTable = sharedBuffer(backend, kPages * sizeof(SplashKvPage));
    MetalBuffer idxTable = sharedBuffer(backend, kPages * sizeof(SplashKvPage));
    storage.writeEntries(pages, 0, kvTable);
    storage.writeIndexEntries(pages, 0, idxTable);

    // Populate ALL 13 global layers with distinct INT8 keys in both PageStorage (blocked 4x32) and flat buffers.
    std::mt19937 rng(777u);
    std::uniform_int_distribution<int> codeDist(-120, 120);
    std::uniform_real_distribution<float> scaleDist(0.01f, 0.5f);
    MetalBuffer boxesFlatAll = sharedBuffer(backend, size_t{kLayers} * kBoxes * sizeof(DcBoxLayerPair));
    MetalBuffer qAllBuf =
        sharedBuffer(backend, size_t{kLayers} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM * sizeof(uint16_t));
    for (size_t i = 0; i < size_t{kLayers} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM; ++i) {
      static_cast<uint16_t *>(qAllBuf.contents())[i] = floatToBf16(static_cast<float>(codeDist(rng)) * 0.01f);
    }
    MetalBuffer ubFlat = sharedBuffer(backend, size_t{kLayers} * kBoxes * sizeof(uint32_t));
    MetalBuffer midFlat = sharedBuffer(backend, size_t{kLayers} * kBoxes * sizeof(uint32_t));
    MetalBuffer ubPaged = sharedBuffer(backend, size_t{kLayers} * kBoxes * sizeof(uint32_t));
    MetalBuffer midPaged = sharedBuffer(backend, size_t{kLayers} * kBoxes * sizeof(uint32_t));
    MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
    writeZeroU32(faultBuf);

    // Verify paged multi-layer addScore rejects missing or undersized pagedLayerByteStride!
    {
      bool rejectedZero = false;
      try {
        CommandGraph bad;
        DcBoxIndexer::addScore(bad, qAllBuf, boxesFlatAll, idxTable, ubPaged, midPaged, faultBuf,
                               {.rows = 1, .totalBoxes = kBoxes, .boxTokens = kBoxTokens, .usePageTable = true,
                                .layers = kLayers, .pagedLayerByteStride = 0});
      } catch (const std::invalid_argument &) {
        rejectedZero = true;
      }
      require(rejectedZero, "paged multi-layer addScore accepted zero pagedLayerByteStride");
      bool rejectedSmall = false;
      try {
        CommandGraph bad;
        DcBoxIndexer::addScore(bad, qAllBuf, boxesFlatAll, idxTable, ubPaged, midPaged, faultBuf,
                               {.rows = 1, .totalBoxes = kBoxes, .boxTokens = kBoxTokens, .usePageTable = true,
                                .layers = kLayers, .pagedLayerByteStride = kBoxes});
      } catch (const std::invalid_argument &) {
        rejectedSmall = true;
      }
      require(rejectedSmall, "paged multi-layer addScore accepted box count instead of byte stride");
    }

    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      std::vector<int8_t> kFlat(size_t{kPages} * kv::kPageTokens * 2 * 128);
      std::vector<float> sFlat(size_t{kPages} * kv::kPageTokens * 2);
      for (uint32_t p = 0; p < kPages; ++p) {
        const auto spans = storage.spans(p);
        auto *pageKeys = reinterpret_cast<int8_t *>(spans[size_t{layer} * 4 + 0].data());
        auto *pageScales = reinterpret_cast<float *>(spans[size_t{layer} * 4 + 1].data());
        for (uint32_t t = 0; t < kv::kPageTokens; ++t) {
          for (uint32_t h = 0; h < 2; ++h) {
            const float sc = scaleDist(rng);
            const size_t flatRow = size_t{p * kv::kPageTokens + t} * 2 + h;
            sFlat[flatRow] = sc;
            pageScales[splash_kv_scale_element(h, t)] = sc;
            for (uint32_t d = 0; d < 128; ++d) {
              const int8_t c = static_cast<int8_t>(codeDist(rng));
              kFlat[flatRow * 128 + d] = c;
              pageKeys[splash_kv_block_element(h, t, d, 128)] = c;
            }
          }
        }
      }
      MetalBuffer kFlatBuf = sharedBuffer(backend, kFlat.size());
      MetalBuffer sFlatBuf = sharedBuffer(backend, sFlat.size() * sizeof(float));
      std::memcpy(kFlatBuf.contents(), kFlat.data(), kFlat.size());
      std::memcpy(sFlatBuf.contents(), sFlat.data(), sFlat.size() * sizeof(float));
      MetalBuffer layerBoxesFlat =
          backend.view(boxesFlatAll, uint64_t{layer} * kBoxes * sizeof(DcBoxLayerPair),
                       uint64_t{kBoxes} * sizeof(DcBoxLayerPair));
      const SplashKvLayer kvLayer = storage.layers()[layer];
      const uint32_t idxOff = storage.indexOffset(layer);
      CommandGraph buildGraph;
      DcBoxIndexer::addBuildInt8(buildGraph, kFlatBuf, sFlatBuf, kvTable, idxTable, layerBoxesFlat, faultBuf,
                                 {.boxTokens = kBoxTokens, .firstBox = 0, .boxCount = kBoxes, .int8Keys = true,
                                  .usePageTable = false});
      DcBoxIndexer::addBuildInt8(buildGraph, kFlatBuf, sFlatBuf, kvTable, idxTable, layerBoxesFlat, faultBuf,
                                 {.boxTokens = kBoxTokens, .firstBox = 0, .boxCount = kBoxes, .int8Keys = true,
                                  .usePageTable = true, .valuesTokenMajor = true,
                                  .kvExtentPages = kvLayer.extent_pages, .kvLayerOffset = kvLayer.offset,
                                  .indexOffset = idxOff});
      static_cast<void>(runGraph(backend, buildGraph));
    }

    CommandGraph scoreGraph;
    DcBoxIndexer::addScore(scoreGraph, qAllBuf, boxesFlatAll, idxTable, ubFlat, midFlat, faultBuf,
                           {.rows = 1, .totalBoxes = kBoxes, .boxTokens = kBoxTokens, .usePageTable = false,
                            .layers = kLayers, .boxStride = kBoxes});
    DcBoxIndexer::addScore(scoreGraph, qAllBuf, boxesFlatAll, idxTable, ubPaged, midPaged, faultBuf,
                           {.rows = 1, .totalBoxes = kBoxes, .boxTokens = kBoxTokens,
                            .indexOffset = storage.indexOffset(0), .usePageTable = true, .layers = kLayers,
                            .pagedLayerByteStride = storage.indexLayerBytes()});
    static_cast<void>(runGraph(backend, scoreGraph));

    require(readU32(faultBuf) == DCBOX_FAULT_NONE, "13-layer paged PageStorage round-trip tripped nonfinite fault");
    require(std::memcmp(ubFlat.contents(), ubPaged.contents(), size_t{kLayers} * kBoxes * sizeof(uint32_t)) == 0 &&
                std::memcmp(midFlat.contents(), midPaged.contents(), size_t{kLayers} * kBoxes * sizeof(uint32_t)) == 0,
            "13-layer paged PageStorage DcBox build+score did not match flat mode bit-for-bit across all 13 layers");
  }
}

// Fast 1M-token (13 global layers, 32Q/2KV, D=128) M5 Max dcbox_score_gqa latency measurement (< 1s wall).
void benchmark1MScoreLatency(MetalBackend &backend) {
  constexpr uint32_t kLayers = 13;
  constexpr uint32_t kContextTokens = 1u << 20; // 1,048,576
  MetalBuffer qBuf = sharedBuffer(backend, size_t{kLayers} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM * sizeof(uint16_t));
  for (size_t i = 0; i < size_t{kLayers} * DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM; ++i) {
    static_cast<uint16_t *>(qBuf.contents())[i] = floatToBf16(0.125f);
  }
  MetalBuffer dummyTable = sharedBuffer(backend, sizeof(SplashKvPage));
  MetalBuffer faultBuf = sharedBuffer(backend, sizeof(uint32_t));
  writeZeroU32(faultBuf);

  const auto measure = [&](uint32_t boxTokens) -> double {
    const uint32_t boxesPerLayer = kContextTokens / boxTokens;
    MetalBuffer boxesBuf = sharedBuffer(backend, uint64_t{kLayers} * boxesPerLayer * sizeof(DcBoxLayerPair));
    // Fill with non-zero finite scales (1.0h = 0x3C00) and valid int8 bounds.
    std::memset(boxesBuf.contents(), 0, boxesBuf.sizeBytes());
    auto *pairs = static_cast<DcBoxLayerPair *>(boxesBuf.contents());
    for (uint64_t i = 0; i < uint64_t{kLayers} * boxesPerLayer; i += 64) {
      pairs[i].scale[0] = 0x3C00u;
      pairs[i].scale[1] = 0x3C00u;
      pairs[i].b_min[0][0] = -42;
      pairs[i].b_max[0][0] = 42;
    }
    MetalBuffer ubBuf = sharedBuffer(backend, uint64_t{kLayers} * boxesPerLayer * sizeof(uint32_t));
    MetalBuffer midBuf = sharedBuffer(backend, uint64_t{kLayers} * boxesPerLayer * sizeof(uint32_t));

    const DcBoxScoreRequest req{.rows = 1,
                                .totalBoxes = boxesPerLayer,
                                .scoreStride = boxesPerLayer,
                                .boxTokens = boxTokens,
                                .layers = kLayers,
                                .boxStride = boxesPerLayer,
                                .queryLayerStride = DCBOX_QUERY_HEADS * DCBOX_HEAD_DIM,
                                .scoreLayerStride = boxesPerLayer};
    // 1 warmup + 3 timed runs (< 100 ms total GPU time).
    auto runOnce = [&]() -> double {
      CommandGraph graph;
      DcBoxIndexer::addScore(graph, qBuf, boxesBuf, dummyTable, ubBuf, midBuf, faultBuf, req);
      const auto timing = runGraph(backend, graph);
      return timing.gpuSeconds > 0.0 ? timing.gpuSeconds * 1000.0 : timing.wallSeconds * 1000.0;
    };
    static_cast<void>(runOnce());
    std::array<double, 3> samples = {runOnce(), runOnce(), runOnce()};
    std::sort(samples.begin(), samples.end());
    require(readU32(faultBuf) == DCBOX_FAULT_NONE, "1M score benchmark tripped nonfinite fault");
    return samples[1];
  };

  const double msB16 = measure(16);
  const double msB32 = measure(32);
  std::cout << std::fixed << std::setprecision(3)
            << "dcbox_score_gqa 1M (13 layers, 32Q/2KV, D=128): B=16 " << msB16
            << " ms, B=32 " << msB32 << " ms\n";
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::cerr << "usage: dcbox-indexer <metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      testAbiAndRadixKeyMapping();
      testEmpiricalOutwardEnclosure(backend);
      testOverflowMidpointAndMandatoryRecency(backend);
      testPreQuantNonfiniteFaultsBlockPublication(backend);
      testRadixUnionExpansionCausalAndPaged(backend);
      benchmark1MScoreLatency(backend);
      std::cout << "dcbox_indexer_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "dcbox_indexer_test: FAIL: " << error.what() << "\n";
      return 1;
    }
  }
}
