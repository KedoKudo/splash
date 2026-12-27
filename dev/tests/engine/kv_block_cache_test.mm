#include "AttentionFixture.hpp"
#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestKvTier.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/KvBlockCache.hpp"
#include "model/ModelPools.hpp"
#include "model/MuseGlimmer.hpp"
#include "model/SlotFile.hpp"
#include "ops/DcBoxIndexer.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using namespace splash;
using metal::MetalBackend;
using metal::MetalBuffer;
using model::KvBlockCache;
using model::KvPageSource;
using model::KvPageSources;
using model::KvReadFailure;
using model::KvReadStats;
using test::rejects;
using test::require;
using test::sourcesOf;
using test::TestKvCopy;

constexpr uint32_t kExtentPages = 256, kPlaces = 8;
constexpr uint32_t kExtentSlots = kExtentPages * kPlaces;
// A lane of 16 rows selects 1,024 slots, more than the 512 that the floors keep spare.
constexpr uint32_t kSelectedBlocks = 64;

constexpr model::SparseKvShape shapeOf(uint32_t selectedBlocks) {
  return {.blockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, .selectedBlocks = selectedBlocks,
          .verifyRows = SPLASH_TARGET_VERIFY_ROWS, .denseHistoryTokens = 0};
}

constexpr kv::Layout layoutOf(kv::Format format) {
  return {2, 2, 256, format, 128, true, 0, 0, kv::Reads::SelectedBlocks};
}

uint64_t extentBytes(kv::Layout layout) { return uint64_t{kExtentPages} * layout.kvBytesPerModelPage(); }

KvBlockCache makeCache(MetalBackend &backend, kv::Layout layout, uint32_t targetExtents,
                       metal::AllocationAdmission admission = test::admitAll,
                       uint32_t selectedBlocks = kSelectedBlocks) {
  return KvBlockCache(backend, std::move(admission), layout, kExtentPages,
                      {.shape = shapeOf(selectedBlocks),
                       .targetBytes = targetExtents * extentBytes(layout),
                       .readers = std::make_shared<model::SsdReaders>(8),
                       .format = kv::SlotFormat(layout)});
}

std::shared_ptr<TestKvCopy> copyOf(kv::Layout layout) {
  return std::make_shared<TestKvCopy>(std::vector<std::byte>(kv::SlotFormat(layout).payloadBytes(), std::byte{7}));
}

std::vector<uint32_t> blocksOf(uint32_t first, uint32_t end) {
  std::vector<uint32_t> blocks;
  for (uint32_t block = first * kPlaces; block < end * kPlaces; ++block) blocks.push_back(block);
  return blocks;
}

using Lanes = std::vector<std::shared_ptr<const KvPageSources>>;

// Every row of a lane's first list selects its `blocks`; the command makes the lists first, as QSA does.
std::vector<std::vector<uint32_t>> resolve(MetalBackend &backend, KvBlockCache &cache, uint32_t layer,
                                           const Lanes &lanes, const std::vector<std::vector<uint32_t>> &blocks,
                                           const std::shared_ptr<KvReadStats> &stats) {
  constexpr uint32_t kRows = kv::kAttentionListRows;
  uint32_t history = 0;
  for (const std::vector<uint32_t> &list : blocks)
    if (!list.empty()) history = std::max(history, (list.back() + 1) * SPLASH_ATTENTION_BLOCK_TOKENS);
  const uint32_t stride = history / SPLASH_ATTENTION_BLOCK_TOKENS + kRows,
                 words = (history + kRows) / SPLASH_ATTENTION_BLOCK_TOKENS / 32 + 1;
  constexpr uint32_t kLaneLists = SPLASH_SPARSE_PARTS;
  const uint64_t entries = uint64_t{stride} * lanes.size() * kLaneLists;
  const MetalBuffer masks = test::sharedBuffer(backend, lanes.size() * kRows * words * sizeof(uint32_t)),
                    lists = test::sharedBuffer(backend, entries * sizeof(uint32_t)),
                    counts = test::sharedBuffer(backend, lanes.size() * kLaneLists * sizeof(uint32_t)),
                    locations = test::sharedBuffer(backend, entries * sizeof(uint32_t)),
                    layout = test::sharedBuffer(backend, lanes.size() * sizeof(SplashLaneRows));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  std::memset(counts.contents(), 0xff, counts.sizeBytes());
  std::memset(locations.contents(), 0xfe, locations.sizeBytes());
  std::vector<ops::BlockListRows> sequences;
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    for (uint32_t row = 0; row < kRows; ++row)
      for (const uint32_t block : blocks[lane])
        static_cast<uint32_t *>(masks.contents())[(lane * kRows + row) * words + block / 32] |= 1u << (block % 32);
    static_cast<SplashLaneRows *>(layout.contents())[lane] = {lane * kRows, kRows};
    sequences.push_back({lane, kRows, history, lane * kLaneLists});
  }
  metal::CommandGraph graph;
  const ops::AttentionBlocks lanesBlocks{lists, counts, stride, 0};
  ops::PagedAttention::addBlockLists(graph, masks, words, sequences,
                                     {layout, static_cast<uint32_t>(lanes.size()) * kRows}, lanesBlocks);
  const ops::AttentionBlocks located =
      cache.addResolve(graph, layer, lanes, lanesBlocks, kLaneLists, locations, stats);
  require(located.locations.sameView(locations) && located.locationPages && located.lists.sameView(lists) &&
              located.stride == stride,
          "a resolve did not hand its lists on with their locations");
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  std::vector<std::vector<uint32_t>> result(lanes.size());
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    const auto *at = static_cast<const uint32_t *>(locations.contents()) + lane * kLaneLists * stride;
    result[lane].assign(at, at + blocks[lane].size());
  }
  return result;
}

void resolvesEntries(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted() &&
              cache.stats().slotsPerLayer == 2 * kExtentSlots && cache.stats().lanes == 2,
          "two lanes' floors are not two extents");
  // Lane 0's pages 2-37 hold only their index; lane 1 shares its pages 2-19 and holds its own pages 20-29.
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  std::vector<KvPageSource> first(40), second(40);
  for (uint32_t page = 2; page < 38; ++page) {
    copies.push_back(copyOf(layout));
    first[page] = {1000 + page, copies.back()};
    if (page < 20) second[page] = first[page];
    else if (page < 30) {
      copies.push_back(copyOf(layout));
      second[page] = {2000 + page, copies.back()};
    }
  }
  const Lanes lanes{sourcesOf(first), sourcesOf(second)};
  const std::vector<std::vector<uint32_t>> blocks{blocksOf(0, 40), blocksOf(10, 30)};
  auto stats = std::make_shared<KvReadStats>();
  const auto located = resolve(backend, cache, 0, lanes, blocks, stats);
  std::set<uint32_t> slots;
  for (uint32_t entry = 0; entry < blocks[0].size(); ++entry) {
    const uint32_t page = blocks[0][entry] / kPlaces;
    if (page < 2 || page >= 38) {
      require(located[0][entry] == SPLASH_ATTENTION_PAGED, "a block of a Full page was given a slot");
      continue;
    }
    require(located[0][entry] >= 1 && located[0][entry] < 2 * kExtentSlots && slots.insert(located[0][entry]).second,
            "a lane's blocks share a slot, used sentinel slot 0, or lie past the cache");
  }
  for (uint32_t entry = 0; entry < blocks[1].size(); ++entry) {
    const uint32_t block = blocks[1][entry];
    if (block < 20 * kPlaces)
      require(located[1][entry] == located[0][block], "two lanes listing one block were given two slots");
    else
      require(slots.insert(located[1][entry]).second, "a lane's own block shares another's slot");
  }
  require(stats->resolves == 1 && stats->entries == 480 && stats->paged == 32 && stats->misses == 368 &&
              stats->hits == 80 && stats->readBytes == 46 * kv::SlotFormat(layout).layerRange(0).bytes &&
              !stats->readFailures,
          "a resolve's counts are off");
  for (const auto &copy : copies) require(copy->reads() == 1, "a page's missed blocks were not one read");
  auto again = std::make_shared<KvReadStats>();
  require(resolve(backend, cache, 0, lanes, blocks, again) == located && !again->misses && again->hits == 448,
          "a block the cache holds moved or was read again");
  // Each layer has slots of its own.
  auto other = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 1, lanes, blocks, other));
  require(other->misses == 368, "a layer found another layer's blocks");
  cache.mergeStats(*stats);
  cache.mergeStats(*again);
  const model::KvBlockCacheStats totals = cache.stats();
  require(totals.reads.resolves == 2 && totals.reads.misses == 368 && totals.reads.hits == 528 &&
              totals.resolve.count == 3 && totals.read.count == 2 && totals.work.count == 3 &&
              totals.bytes == 2 * extentBytes(layout),
          "the cache's totals are not its commands' counts");
  require(cache.takeFailures().empty(), "a resolve that read every block failed one");
  // A page whose source names no block reads through its table too.
  std::vector<KvPageSource> unnamed(4);
  unnamed[1] = {0, copies.front()};
  const auto paged = resolve(backend, cache, 0, {nullptr, sourcesOf(unnamed)}, {blocksOf(0, 4), blocksOf(0, 4)},
                             std::make_shared<KvReadStats>());
  for (const auto &lane : paged)
    require(std::ranges::all_of(lane, [](uint32_t location) { return location == SPLASH_ATTENTION_PAGED; }),
            "a block of a lane without Index pages was given a slot");
  std::cout << "kv_block_cache_test: resolves PASS\n";
}

// A refused resolve fails its backend, so each has its own.
void refusesWhatItCannotPlace(const char *metallib) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  std::vector<KvPageSource> pages(300);
  for (uint32_t page = 0; page < pages.size(); ++page) pages[page] = {1 + page, copyOf(layout)};
  const Lanes lanes{sourcesOf(pages)};
  {
    MetalBackend backend(metallib);
    KvBlockCache cache = makeCache(backend, layout, 1);
    require(cache.reserveLane(0).granted(), "a lane's floor was refused");
    std::vector<KvPageSource> copyless(4);
    copyless[2] = {3000, nullptr};
    rejects([&] { static_cast<void>(resolve(backend, cache, 0, {sourcesOf(copyless)}, {blocksOf(0, 4)},
                                            std::make_shared<KvReadStats>())); },
            "has no tier copy", "a resolve read a page that holds only its index without its copy");
  }
  {
    MetalBackend backend(metallib);
    KvBlockCache cache = makeCache(backend, layout, 1);
    rejects([&] { static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 1)},
                                            std::make_shared<KvReadStats>())); },
            "misses more blocks", "a resolve placed a block in a cache without a floor");
  }
  MetalBackend backend(metallib);
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted() && cache.stats().slotsPerLayer == kExtentSlots &&
              cache.usableSlots() == kExtentSlots - 1,
          "a lane's floor is not one extent with kQuarantineZeroSlot = 0 reserved");
  auto stats = std::make_shared<KvReadStats>();
  std::vector<uint32_t> full = blocksOf(0, 256);
  full.pop_back(); // kExtentSlots - 1 usable tenant slots
  static_cast<void>(resolve(backend, cache, 0, lanes, {full}, stats));
  require(stats->misses == kExtentSlots - 1, "a resolve did not fill all usable tenant slots");
  std::vector<uint32_t> past = blocksOf(0, 256); // kExtentSlots distinct blocks > kExtentSlots - 1 usable
  rejects([&] { static_cast<void>(resolve(backend, cache, 0, lanes, {past}, std::make_shared<KvReadStats>())); },
          "misses more blocks", "a resolve placed more blocks than its cache's usable tenant slots");
  std::cout << "kv_block_cache_test: refusals PASS\n";
}

// From the first miss to the last, the records between included, across Int8 v1 and compact NVFP4 v2.
void readsAPagesMissesAtOnce(MetalBackend &backend) {
  for (const kv::Format kvFormat : {kv::Format::Int8, kv::Format::Nvfp4}) {
    const kv::Layout layout = layoutOf(kvFormat);
    const kv::SlotFormat format(layout);
    if (kvFormat == kv::Format::Nvfp4)
      require(format.version() == 2 && format.recordBytes() == 2304 && format.recordPitch() == 2304,
              "NVFP4 block cache test did not use compact v2 2,304 B pitch");
    KvBlockCache cache = makeCache(backend, layout, 1);
    require(cache.reserveLane(0).granted(), "the floor was refused");
    std::vector<std::shared_ptr<TestKvCopy>> copies;
    std::vector<KvPageSource> pages(4);
    for (uint32_t page = 0; page < pages.size(); ++page) {
      copies.push_back(copyOf(layout));
      pages[page] = {1 + page, copies.back()};
    }
    const Lanes lanes{sourcesOf(pages)};
    // Page 0's blocks 1 and 4, page 1's block 7, every block of page 2.
    std::vector<uint32_t> blocks{1, 4, kPlaces + 7};
    for (uint32_t place = 0; place < kPlaces; ++place) blocks.push_back(2 * kPlaces + place);
    const auto span = [&](uint32_t first, uint32_t last) {
      return format.recordRange(1, last).offset + format.recordBytes() - format.recordRange(1, first).offset;
    };
    auto stats = std::make_shared<KvReadStats>();
    static_cast<void>(resolve(backend, cache, 1, lanes, {blocks}, stats));
    require(stats->misses == 11 && stats->readBytes == span(1, 4) + span(7, 7) + span(0, 7) &&
                copies[0]->reads() == 1 && copies[1]->reads() == 1 && copies[2]->reads() == 1 && !copies[3]->reads(),
            "a page's missed blocks were not one read across them");
    // Page 0's blocks 2 and 6 miss, around a block it holds.
    auto next = std::make_shared<KvReadStats>();
    static_cast<void>(resolve(backend, cache, 1, lanes, {{2, 4, 6}}, next));
    require(next->hits == 1 && next->misses == 2 && next->readBytes == span(2, 6) && copies[0]->reads() == 2,
            "a page's misses around a block the cache holds were not one read");
  }
  std::cout << "kv_block_cache_test: a page's misses in one read (int8 + nvfp4 v2) PASS\n";
}

void growsAndReleases(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  bool refuse = false;
  const metal::AllocationAdmission admit = [&](uint64_t bytes, const std::function<void()> &allocate) {
    if (refuse) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
    return test::admitAll(bytes, allocate);
  };
  KvBlockCache cache = makeCache(backend, layout, 4, admit);
  require(cache.stats().bytes == 0 && cache.growTowardTarget(admit) && cache.stats().bytes == 0,
          "a cache without floors took memory");
  refuse = true;
  const model::ModelMemoryAdmission refused = cache.reserveLane(0);
  require(!refused.granted() && refused.allocationFailure == metal::AllocationFailure::EngineBudget &&
              cache.stats().bytes == 0 && cache.stats().lanes == 0 && !cache.holdsLane(0),
          "a refused floor changed the cache");
  refuse = false;
  require(cache.reserveLane(0).granted() && cache.holdsLane(0) && cache.stats().bytes == extent &&
              cache.stats().floorBytes == extent && cache.stats().targetBytes == 4 * extent,
          "one lane's floor is not one extent");
  std::vector<KvPageSource> pages(256);
  for (uint32_t page = 0; page < pages.size(); ++page) pages[page] = {1 + page, copyOf(layout)};
  const Lanes lanes{sourcesOf(pages)};
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 200)}, std::make_shared<KvReadStats>()));
  // Toward the target an extent at a time; the blocks stay.
  for (uint32_t extents = 2; extents <= 4; ++extents)
    require(cache.growTowardTarget(admit) && cache.stats().bytes == extents * extent,
            "growth toward the target is not an extent at a time");
  require(cache.growTowardTarget(admit) && cache.stats().bytes == 4 * extent, "the cache grew past its target");
  auto grown = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 256)}, grown));
  require(grown->hits == 200 * kPlaces && grown->misses == 56 * kPlaces, "growing lost the cache's blocks");
  // holdsLane() is the lane's own floor, not room the cache has for one.
  require(!cache.holdsLane(1), "a lane held a floor it was not granted");
  require(cache.reserveLane(1).granted() && cache.holdsLane(1) && cache.stats().bytes == 4 * extent &&
              cache.stats().floorBytes == 2 * extent,
          "a second lane's floor is not two lanes' extents");
  // An idle reclaim gives back one extent above the floors a call.
  require(cache.releaseAboveFloor() == extent && cache.stats().slotsPerLayer == 3 * kExtentSlots &&
              cache.releaseAboveFloor() == extent && cache.stats().slotsPerLayer == 2 * kExtentSlots,
          "an idle reclaim did not give back an extent above the floors at a time");
  cache.releaseLane(1);
  require(!cache.holdsLane(1) && cache.holdsLane(0), "a released floor was still held");
  require(cache.releaseAboveFloor() == extent && cache.stats().bytes == extent && cache.stats().lanes == 1,
          "an idle reclaim kept a released lane's floor");
  auto shrunk = std::make_shared<KvReadStats>();
  std::vector<uint32_t> fullUsable = blocksOf(0, 256);
  fullUsable.pop_back();
  static_cast<void>(resolve(backend, cache, 0, lanes, {fullUsable}, shrunk));
  require(shrunk->misses + shrunk->hits == kExtentSlots - 1 && shrunk->hits < kExtentSlots - 1 && shrunk->misses,
          "the slots an idle reclaim gave back kept their blocks");
  // All or nothing: two lanes need a second extent, which is refused.
  refuse = true;
  require(!cache.reserveLane(1).granted() && cache.stats().bytes == extent && cache.stats().lanes == 1,
          "a refused floor kept its extent");
  require(!cache.growTowardTarget(admit) && cache.stats().bytes == extent, "a refused growth changed the cache");
  refuse = false;
  cache.releaseLane(0);
  require(cache.growTowardTarget(admit) && cache.stats().bytes == extent,
          "a cache whose lanes released their floors grew");
  require(cache.releaseAboveFloor() == extent && cache.stats().bytes == 0,
          "an idle reclaim kept a cache no lane needs");
  rejects([&] { static_cast<void>(cache.reserveLane(model::ExecutionLimits::maximumBatchWidth)); }, "no such lane",
          "a floor past the lanes was reserved");
  // Refused with room for one and a half, it keeps neither.
  uint64_t room = extent + extent / 2;
  std::vector<uint64_t> asked;
  KvBlockCache wide = makeCache(
      backend, layout, 2,
      [&](uint64_t bytes, const std::function<void()> &allocate) {
        asked.push_back(bytes);
        if (bytes > room) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
        room -= bytes;
        return test::admitAll(bytes, allocate);
      },
      2 * kSelectedBlocks);
  require(!wide.reserveLane(0).granted() && wide.stats().bytes == 0 && wide.stats().lanes == 0,
          "a refused floor of two extents kept one");
  require(!asked.empty() && asked.back() == 2 * extent,
          "a refused floor of two extents asked its admission for " +
              std::to_string(asked.empty() ? 0 : asked.back() / extent) + " extent(s) at once, not the 2 it lacks");
  room = 2 * extent;
  asked.clear();
  require(wide.reserveLane(0).granted() && asked.size() == 1 && asked.front() == 2 * extent &&
              wide.stats().bytes == 2 * extent && wide.stats().floorBytes == 2 * extent,
          "a floor of two extents was not one admission of both");
  std::cout << "kv_block_cache_test: growth and release PASS\n";
}

void growsAsAPool(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  uint64_t allocated = 0;
  bool refuse = false;
  KvBlockCache cache = makeCache(backend, layout, 4, [&](uint64_t bytes, const std::function<void()> &allocate) {
    if (refuse) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
    allocated += bytes;
    return test::admitAll(bytes, allocate);
  });
  require(cache.extentBytes() == extent, "the cache's extent is not the pool's");
  // Three lanes that wait lack two extents together, not one each.
  require(cache.lanesShortfallBytes(3) == 2 * extent && !cache.lanesShortfallBytes(0),
          "the floors of lanes waiting together were not counted once in whole extents");
  for (const uint32_t lane : {0u, 1u, 2u}) {
    const uint64_t shortfall = cache.lanesShortfallBytes(1);
    allocated = 0;
    require(shortfall == (lane == 2 ? 0 : extent) && cache.reserveLane(lane).granted() && allocated == shortfall,
            "lane " + std::to_string(lane) + "'s floor did not allocate its shortfall");
  }
  require(cache.lanesShortfallBytes(1) == extent, "a fourth lane's floor lacks no extent");
  model::HotBlocksPool pool(cache);
  model::PoolState state = pool.state();
  require(state.name == "hot_kv" && state.floorBytes == 2 * extent && state.currentBytes == 2 * extent &&
              state.capBytes == 4 * extent && !state.releaseUnitBytes && state.growUnitBytes == extent &&
              !state.rebuildOnly,
          "the pool's state at its floors is not the cache's");
  // A passed admission decides growth, whatever the cache's own says.
  refuse = true;
  const auto granting = [&](uint64_t bytes, const std::function<void()> &allocate) {
    return test::admitAll(bytes, allocate);
  };
  require(static_cast<bool>(pool.grow(granting)) && cache.stats().bytes == 3 * extent,
          "growth under a granting admission was refused by the cache's");
  refuse = false;
  const auto refusing = [](uint64_t, const std::function<void()> &) {
    return metal::AllocationResult(metal::AllocationFailure::HostPressure);
  };
  require(pool.grow(refusing).failure == metal::AllocationFailure::HostPressure && cache.stats().bytes == 3 * extent,
          "a refused growth under a passed admission changed the cache");
  require(static_cast<bool>(pool.grow(test::admitAll)) && cache.stats().bytes == 4 * extent &&
              !pool.state().growUnitBytes && static_cast<bool>(pool.grow(test::admitAll)) &&
              cache.stats().bytes == 4 * extent,
          "the pool grew past its target");
  // Half the blocks are used again, the others evicted as ghosts and claimed again.
  cache.releaseLane(1);
  cache.releaseLane(2);
  require(pool.release(UINT64_MAX) == 3 * extent && cache.stats().bytes == extent && !pool.state().releaseUnitBytes,
          "everything above the floor did not go at once");
  std::vector<KvPageSource> first(256), second(256);
  for (uint32_t page = 0; page < 256; ++page) {
    first[page] = {1 + page, copyOf(layout)};
    second[page] = {1001 + page, copyOf(layout)};
  }
  const struct {
    const std::vector<KvPageSource> &pages;
    uint32_t first, end;
  } turns[] = {{first, 0, 255}, {first, 0, 128}, {second, 0, 128}, {first, 128, 255}};
  for (const auto &turn : turns) {
    const auto stats = std::make_shared<KvReadStats>();
    static_cast<void>(resolve(backend, cache, 0, {sourcesOf(turn.pages)}, {blocksOf(turn.first, turn.end)}, stats));
    cache.mergeStats(*stats);
  }
  require(static_cast<bool>(pool.grow(test::admitAll)) && static_cast<bool>(pool.grow(test::admitAll)) &&
              pool.state().releaseUnitBytes == extent && pool.release(1) == extent &&
              cache.stats().bytes == 2 * extent,
          "a release of one unit did not give back an extent");
  // Without lanes nothing reads the extents left: they cost only their rebuild, and the floor is nothing.
  cache.releaseLane(0);
  state = pool.state();
  require(state.rebuildOnly && !state.floorBytes && state.releaseUnitBytes == extent,
          "the extents no lane reads are not a pool unit that costs only its rebuild");
  // A Start may take those extents, so a lane that waits lacks the whole floor, though reserveLane() allocates nothing.
  allocated = 0;
  require(cache.lanesShortfallBytes(1) == extent && cache.reserveLane(0).granted() && !allocated,
          "a waiting lane's floor counted on extents a Start may take");
  require(!cache.floorBytes(0) && cache.floorBytes(1) == extent && cache.floorBytes(3) == 2 * extent,
          "the floors of 0, 1 and 3 lanes are not 0, 1 and 2 extents");
  std::cout << "kv_block_cache_test: shortfall, admitted growth and the pool PASS\n";
}

// No lane reads above its floor then.
void aTargetAtTheFloorsIsRebuildOnly(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  KvBlockCache cache = makeCache(backend, layout, 1);
  model::HotBlocksPool pool(cache);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted() && cache.stats().bytes == 2 * extent,
          "two lanes' floors are not two extents");
  model::PoolState state = pool.state();
  require(state.rebuildOnly && !state.releaseUnitBytes && state.floorBytes == 2 * extent,
          "the floors at a target no larger are not rebuild-only, or gave a unit");
  cache.releaseLane(1);
  state = pool.state();
  require(state.rebuildOnly && state.releaseUnitBytes == extent && state.floorBytes == extent &&
              cache.floorBytes(1) == extent,
          "the extent a released floor left at a target no larger is not rebuild-only");
  require(cache.lanesShortfallBytes(1) == extent && cache.reserveLane(1).granted() &&
              cache.stats().bytes == 2 * extent,
          "a waiting lane's floor counted on the extent a Start may take");
  std::cout << "kv_block_cache_test: a target at the floors PASS\n";
}

void failsTheLanesOfUnreadBlocks(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted(), "the floors were refused");
  std::vector<KvPageSource> pages(8);
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  for (uint32_t page = 0; page < pages.size(); ++page) {
    copies.push_back(copyOf(layout));
    pages[page] = {1 + page, copies.back()};
  }
  const Lanes lanes{sourcesOf(pages), sourcesOf(pages)};
  copies[5]->failAll = true;
  // A transient error: the read is tried once more.
  copies[3]->failNext = 1;
  auto stats = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 8), blocksOf(4, 6)}, stats));
  require(stats->misses == 64 && stats->readFailures == kPlaces, "a page's failed reads are not counted");
  const std::vector<KvReadFailure> failures = cache.takeFailures();
  require(failures.size() == 2 * kPlaces && std::ranges::count(failures, KvReadFailure{0, 6}) == kPlaces &&
              std::ranges::count(failures, KvReadFailure{1, 6}) == kPlaces,
          "a block that could not be read did not fail each lane that listed it");
  require(cache.takeFailures().empty(), "failures were taken twice");
  // Their slots were freed, so the next resolve reads them again.
  copies[5]->failAll = false;
  auto again = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 8), {}}, again));
  require(again->misses == kPlaces && again->hits == 56 && cache.takeFailures().empty(),
          "a block that could not be read was not read again");
  std::cout << "kv_block_cache_test: read failures PASS\n";
}

// Its tokens of each tensor, head by head: keys, key scales, values, value scales (works for Int8, BF16, and NVFP4).
std::vector<std::byte> recordOfLayout(const test::AttentionFixture &fixture, uint32_t lane, uint32_t block) {
  constexpr uint32_t tokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const kv::Layout layout = fixture.plan().poolLayout();
  const uint32_t layer = fixture.plan().geometry.layer;
  const uint32_t firstToken = block * tokens;
  const uint32_t pageId = fixture.page(lane, firstToken);
  const uint32_t pageToken = firstToken % kv::kPageTokens;
  std::vector<std::byte> record;
  for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
    const uint64_t width = tensor % 2 ? layout.scaleBytesPerTokenHead() : layout.dataBytesPerTokenHead();
    if (!width) continue;
    for (uint32_t head = 0; head < layout.kvHeads; ++head) {
      const std::byte *from = fixture.pool().row<std::byte>(layer, tensor, pageId, head, pageToken);
      record.insert(record.end(), from, from + tokens * width);
    }
  }
  return record;
}

void overwriteLayout(const test::AttentionFixture &fixture, uint32_t lane, uint32_t page) {
  const kv::Layout layout = fixture.plan().poolLayout();
  const uint32_t layer = fixture.plan().geometry.layer;
  const uint32_t pageId = fixture.page(lane, page * kv::kPageTokens);
  for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
    const uint64_t width = tensor % 2 ? layout.scaleBytesPerTokenHead() : layout.dataBytesPerTokenHead();
    if (!width) continue;
    for (uint32_t head = 0; head < layout.kvHeads; ++head) {
      std::byte *dst = fixture.pool().row<std::byte>(layer, tensor, pageId, head, 0);
      std::memset(dst, tensor % 2 ? 0x3f : 0x5a, kv::kPageTokens * width);
    }
  }
}

struct SlotFileKvCopy final : model::KvCopy {
  SlotFileKvCopy(std::shared_ptr<model::SlotFile::Slot> held, std::shared_ptr<const model::SlotFile> owner)
      : slot(std::move(held)), file(std::move(owner)) {}
  [[nodiscard]] uint64_t id() const noexcept override { return slot->id(); }
  [[nodiscard]] std::optional<std::span<const std::byte>>
  readAt(uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept override {
    return file->readAt(*slot, offset, bytes, buffer);
  }
  std::shared_ptr<model::SlotFile::Slot> slot;
  std::shared_ptr<const model::SlotFile> file;
};

// Each lane takes `cap` rows' lists after the lanes before it. When `useSlotFile` is set, cold pages
// are served through a real F_NOCACHE SlotFile -> KvCopyRead -> KvBlockCache path.
void attendsThroughLocations(MetalBackend &backend, kv::Format format, uint32_t rows, uint32_t cap,
                             bool useSlotFile = false) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kLayer = 1, kTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const uint32_t kQueryHeads = format == kv::Format::Nvfp4 ? 16u : 24u;
  const uint32_t laneLists = kv::attentionLists(cap, kv::kAttentionListRows);
  const kv::Layout layout = layoutOf(format);
  const test::AttentionShape shape{kQueryHeads, layout.kvHeads, layout.headDimension, format, true};
  const test::AttentionFixturePlan::Histories histories{1503, 1219};
  constexpr uint32_t lanes = 2;
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, lanes, rows, histories,
      ops::PagedAttention::workspace(lanes * kv::kAttentionMaximumSplits, kQueryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = kLayer, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-test");
  fixture.fill();
  const auto chunks = fixture.sequences();
  const ops::AttentionPlan verify =
      ops::PagedAttention::plan(std::span(chunks).first(lanes), kQueryHeads, plan.layout(),
                                test::onCores(ops::kApple10Attention, 32),
                                ops::Int8Activations::On, fixture.workspace(), ops::StepKind::Decode);
  // Lane 0 every other block and its own; lane 1 blocks 1, 2 and 5 of each page, so that a read passes over records.
  const uint32_t visible = std::max(histories[0], histories[1]) + rows, words = visible / kTokens / 32 + 1;
  const MetalBuffer masks = test::sharedBuffer(backend, uint64_t{lanes} * rows * words * sizeof(uint32_t));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  std::vector<ops::BlockListRows> sequences;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (uint32_t row = 0; row < rows; ++row) {
      uint32_t *bits = static_cast<uint32_t *>(masks.contents()) + (uint64_t{lane} * rows + row) * words;
      const uint32_t own = (histories[lane] + row) / kTokens;
      for (uint32_t block = 0; block <= own; ++block) {
        const uint32_t place = block % kPlaces;
        if (block == own || (lane ? place == 1 || place == 2 || place == 5 : (block + row) % 2 == 0))
          bits[block / 32] |= 1u << (block % 32);
      }
    }
    sequences.push_back({lane, cap, histories[lane], lane * laneLists});
  }
  // A count the lists leave unwritten names entries past every page.
  const uint32_t stride = visible / kTokens + 1, lists = lanes * laneLists;
  const ops::AttentionBlocks blocks{test::sharedBuffer(backend, uint64_t{lists} * stride * sizeof(uint32_t)),
                                    test::sharedBuffer(backend, lists * sizeof(uint32_t)), stride, 0};
  const auto attend = [&](KvBlockCache *cache, const Lanes &sources, const std::shared_ptr<KvReadStats> &stats) {
    std::memset(blocks.lists.contents(), 0xff, blocks.lists.sizeBytes());
    std::memset(blocks.counts.contents(), 0xff, blocks.counts.sizeBytes());
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, sequences, fixture.rows(), blocks);
    const MetalBuffer locations = test::sharedBuffer(backend, uint64_t{lists} * stride * sizeof(uint32_t));
    fixture.addGraph(graph, verify,
                     cache ? cache->addResolve(graph, kLayer, sources, blocks, laneLists, locations, stats) : blocks,
                     laneLists);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *output = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(output, output + fixture.buffer(Tensor::Output).sizeBytes() / sizeof(uint16_t));
  };
  const std::vector<uint16_t> resident = attend(nullptr, {}, nullptr);
  // The cache first read other copies of the same blocks, so only the copy's key tells them apart.
  const kv::SlotFormat slots(layout);
  const uint64_t slotFileBytes = model::SlotFile::slotBytesFor(slots.payloadBytes());
  std::shared_ptr<model::DiskBudget> diskBudget;
  std::shared_ptr<model::SlotFile> slotFile;
  if (useSlotFile) {
    diskBudget = std::make_shared<model::DiskBudget>(256 * slotFileBytes);
    slotFile = std::make_shared<model::SlotFile>(slotFileBytes, diskBudget,
                                                 model::SlotFile::Options{.segments = slots.segments()});
  }
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted(), "the floors were refused");
  Lanes sources, earlier;
  uint32_t indexed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    std::vector<KvPageSource> pages(plan.pages[lane]), stale(plan.pages[lane]);
    for (uint32_t page = 0; page < histories[lane] / kv::kPageTokens; ++page) {
      if (page % 3 == 0) continue;
      std::vector<std::byte> payload(slots.payloadBytes());
      for (uint32_t place = 0; place < kPlaces; ++place) {
        const std::vector<std::byte> record = recordOfLayout(fixture, lane, page * kPlaces + place);
        const kv::SlotRange range = slots.recordRange(kLayer, place);
        require(record.size() == range.bytes, "a block's record has another size than its format's");
        std::ranges::copy(record, payload.begin() + range.offset);
      }
      std::shared_ptr<const model::KvCopy> copy;
      if (useSlotFile) {
        auto diskSlot = slotFile->acquire();
        require(diskSlot && slotFile->write(diskSlot, {payload}, {})->wait(),
                "SlotFile write for located attention failed");
        copy = std::make_shared<SlotFileKvCopy>(std::move(diskSlot), slotFile);
      } else {
        copy = std::make_shared<TestKvCopy>(std::move(payload));
      }
      pages[page] = {1 + lane * 1000 + page, std::move(copy)};
      stale[page] = {pages[page].block, copyOf(layout)};
      overwriteLayout(fixture, lane, page);
      ++indexed;
    }
    sources.push_back(sourcesOf(pages));
    earlier.push_back(sourcesOf(stale));
  }
  auto read = std::make_shared<KvReadStats>();
  require(attend(&cache, earlier, read) != resident, "attention through other copies' bytes did not differ");
  auto stats = std::make_shared<KvReadStats>();
  require(attend(&cache, sources, stats) == resident, "attention through the resolve's locations differs");
  // A block that two of a lane's lists hold is read once, the second a hit.
  require(stats->misses == read->misses && stats->hits == read->hits,
          "the resolve found blocks of the copies before");
  auto again = std::make_shared<KvReadStats>();
  require(attend(&cache, sources, again) == resident && again->hits == stats->misses + stats->hits &&
              !again->misses,
          "attention through cached blocks differs");
  require(stats->misses > indexed && stats->paged && cache.takeFailures().empty(),
          "the located attention read no block or left none to the page table");
  std::cout << "kv_block_cache_test: located attention " << kv::formatName(format) << ", lanes of " << rows
            << " rows at a cap of " << cap << ", " << stats->misses << " blocks read, " << stats->paged
            << " paged PASS\n";
}

// Under R = 0, a lane's 4 row-parts can list the same missing blocks; deduplicating before the
// miss-limit check avoids falsely rejecting when raw misses > usable slots but distinct misses <= usable slots.
void deduplicatesFourRowPartsBeforeMissLimit(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted() && cache.usableSlots() == kExtentSlots - 1,
          "single-extent cache usable slots mismatch");
  constexpr uint32_t kPages = 150; // 1,200 distinct blocks; 4 parts * 1,200 = 4,800 raw misses > 2,047 usable.
  constexpr uint32_t kDistinct = kPages * kPlaces;
  constexpr uint32_t kParts = 4;
  constexpr uint32_t kStride = kDistinct + 8;
  std::vector<KvPageSource> pages(kPages);
  for (uint32_t p = 0; p < kPages; ++p) pages[p] = {100 + p, copyOf(layout)};
  const MetalBuffer lists = test::sharedBuffer(backend, uint64_t{kParts} * kStride * sizeof(uint32_t));
  const MetalBuffer counts = test::sharedBuffer(backend, kParts * sizeof(uint32_t));
  const MetalBuffer locations = test::sharedBuffer(backend, uint64_t{kParts} * kStride * sizeof(uint32_t));
  const MetalBuffer masks = test::sharedBuffer(backend, 16 * ((kDistinct + 31) / 32 + 1) * sizeof(uint32_t));
  const MetalBuffer laneLayout = test::sharedBuffer(backend, sizeof(SplashLaneRows));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  const uint32_t words = (kDistinct + 31) / 32 + 1;
  for (uint32_t row = 0; row < 16; ++row)
    for (uint32_t b = 0; b < kDistinct; ++b)
      static_cast<uint32_t *>(masks.contents())[row * words + b / 32] |= 1u << (b % 32);
  static_cast<SplashLaneRows *>(laneLayout.contents())[0] = {0, 16};
  metal::CommandGraph graph;
  const ops::AttentionBlocks blocks{lists, counts, kStride, 0};
  const std::vector<ops::BlockListRows> seqs{{0, 16, kDistinct * SPLASH_ATTENTION_BLOCK_TOKENS, 0}};
  ops::PagedAttention::addBlockLists(graph, masks, words, seqs, {laneLayout, 16}, blocks);
  auto stats = std::make_shared<KvReadStats>();
  const Lanes singleLane{sourcesOf(pages)};
  static_cast<void>(cache.addResolve(graph, 0, singleLane, blocks, kParts, locations, stats));
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  require(stats->misses == kDistinct && stats->hits == (kParts - 1) * kDistinct,
          "4-part deduplication did not count distinct misses once and repeated references as hits");
  const auto *locPtr = static_cast<const uint32_t *>(locations.contents());
  for (uint32_t b = 0; b < kDistinct; ++b) {
    const uint32_t slot = locPtr[b];
    require(slot >= 1 && slot < kExtentSlots, "deduped miss claimed sentinel slot 0 or out-of-range slot");
    for (uint32_t part = 1; part < kParts; ++part)
      require(locPtr[part * kStride + b] == slot, "4 row-parts did not resolve to the same slot");
  }
  std::cout << "kv_block_cache_test: 4-part pre-limit deduplication PASS\n";
}

// White-box GPU proof: even if physical slot 0 is seeded with non-zero canary tenant data,
// setting counts[part] = 0 suppresses all cold reads so the attention output is strictly zero.
void whiteBoxCountsZeroSuppressesCanarySlot0(MetalBackend &backend) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kLayer = 0, kQueryHeads = 24, kRows = 4, kLaneLists = SPLASH_SPARSE_PARTS;
  const kv::Layout layout = layoutOf(kv::Format::BFloat16);
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionShape shape{kQueryHeads, layout.kvHeads, layout.headDimension, kv::Format::BFloat16, true};
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, 1, kRows, {64}, ops::PagedAttention::workspace(kv::kAttentionMaximumSplits, kQueryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = kLayer, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-canary");
  fixture.fill();
  // Seed physical cache page 0, place 0 (slot 0) with strong non-zero BF16 canary keys and values.
  kv::Layout cacheLayout = layout;
  cacheLayout.indexDimension = 0;
  kv::PageStorage canaryPages(backend, test::admitAll, cacheLayout, kExtentPages, kExtentPages);
  static_cast<void>(canaryPages.allocateExtent(0, kv::PageForm::Full, test::admitAll));
  const MetalBuffer locationPages = test::sharedBuffer(backend, kExtentPages * sizeof(SplashKvPage));
  std::vector<uint32_t> ids(kExtentPages);
  std::iota(ids.begin(), ids.end(), 0u);
  canaryPages.writeEntries(ids, 0, locationPages);
  const kv::SlotFormat slotFormat(layout);
  std::vector<std::byte> canaryRecord(slotFormat.recordBytes());
  auto *bf16 = reinterpret_cast<uint16_t *>(canaryRecord.data());
  std::fill(bf16, bf16 + canaryRecord.size() / sizeof(uint16_t), uint16_t{0x3f80}); // +1.0bf
  slotFormat.scatterRecord(canaryRecord, canaryPages.layerSpans(0, kLayer), KvBlockCache::kQuarantineZeroSlot);
  const auto chunks = fixture.sequences();
  const ops::AttentionPlan verify =
      ops::PagedAttention::plan(std::span(chunks).first(1), kQueryHeads, plan.layout(),
                                test::onCores(ops::kApple10Attention, 32), ops::Int8Activations::On,
                                fixture.workspace(), ops::StepKind::Decode);
  constexpr uint32_t kStride = 32;
  const MetalBuffer lists = test::sharedBuffer(backend, kLaneLists * kStride * sizeof(uint32_t));
  const MetalBuffer counts = test::sharedBuffer(backend, kLaneLists * sizeof(uint32_t));
  const MetalBuffer locations = test::sharedBuffer(backend, kLaneLists * kStride * sizeof(uint32_t));
  const auto runWithCount = [&](uint32_t count) {
    std::memset(lists.contents(), 0, lists.sizeBytes());
    std::memset(counts.contents(), 0, counts.sizeBytes());
    std::memset(locations.contents(), 0, locations.sizeBytes());
    auto *listPtr = static_cast<uint32_t *>(lists.contents());
    auto *countPtr = static_cast<uint32_t *>(counts.contents());
    auto *locPtr = static_cast<uint32_t *>(locations.contents());
    // Entry points to logical block 0 active for all 4 rows, mapped to physical slot 0 (canary!).
    listPtr[0] = (0u << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 0xFu;
    locPtr[0] = KvBlockCache::kQuarantineZeroSlot;
    countPtr[0] = count;
    std::memset(fixture.buffer(Tensor::Output).contents(), 0x55, fixture.buffer(Tensor::Output).sizeBytes());
    metal::CommandGraph graph;
    ops::AttentionBlocks blocks{lists, counts, kStride, 0, locations, locationPages};
    fixture.addGraph(graph, verify, blocks, kLaneLists);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(out, out + fixture.buffer(Tensor::Output).sizeBytes() / sizeof(uint16_t));
  };
  const std::vector<uint16_t> withCanary = runWithCount(1);
  require(std::ranges::any_of(withCanary, [](uint16_t v) { return v != 0; }),
          "white-box canary control did not produce non-zero output when reading slot 0");
  const std::vector<uint16_t> suppressed = runWithCount(0);
  require(std::ranges::all_of(suppressed, [](uint16_t v) { return v == 0; }),
          "counts[part] == 0 suppression still read non-zero canary data from slot 0");
  std::cout << "kv_block_cache_test: white-box counts==0 canary suppression PASS\n";
}

// End-to-end GPU-safe all-layer owner quarantine + kQuarantineZeroSlot = 0 + late callback retirement.
void quarantinesFailingOwnerAndUnwindsStagedOnLateRetirement(MetalBackend &backend) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kQueryHeads = 24, kRows = 4, kLaneLists = SPLASH_SPARSE_PARTS, kLanes = 2;
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const kv::SlotFormat slotFormat(layout);
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionShape shape{kQueryHeads, layout.kvHeads, layout.headDimension, kv::Format::Int8, true};
  const test::AttentionFixturePlan::Histories histories{256, 256};
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, kLanes, kRows, histories,
      ops::PagedAttention::workspace(kLanes * kv::kAttentionMaximumSplits, kQueryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = 0, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-quarantine");
  fixture.fill();
  const auto chunks = fixture.sequences();
  const ops::AttentionPlan verify =
      ops::PagedAttention::plan(std::span(chunks).first(kLanes), kQueryHeads, plan.layout(),
                                test::onCores(ops::kApple10Attention, 32), ops::Int8Activations::On,
                                fixture.workspace(), ops::StepKind::Decode);
  // Build real payloads for pages 1..3 of lane 0 (healthy tenant) and a shared CoW page 1; lane 1 fails on page 2.
  const auto makePayloadForLane0 = [&](uint32_t page) {
    std::vector<std::byte> payload(slotFormat.payloadBytes());
    for (uint32_t place = 0; place < kPlaces; ++place) {
      const std::vector<std::byte> rec = recordOfLayout(fixture, 0, page * kPlaces + place);
      const kv::SlotRange range = slotFormat.recordRange(0, place);
      std::ranges::copy(rec, payload.begin() + range.offset);
    }
    return std::make_shared<TestKvCopy>(std::move(payload));
  };
  const auto sharedCopy = makePayloadForLane0(1);
  const auto healthyCopy = makePayloadForLane0(2);
  const auto failingCopy = std::make_shared<TestKvCopy>(std::vector<std::byte>(slotFormat.payloadBytes(), std::byte{9}));
  failingCopy->failAll = true;
  const auto lane1Layer1HealthyCopy = copyOf(layout);
  // Compute resident reference for lane 0 before overwriting its indexed pages in the pool.
  constexpr uint32_t kStride = 64, kLists = kLanes * kLaneLists;
  const MetalBuffer lists0 = test::sharedBuffer(backend, kLists * kStride * sizeof(uint32_t));
  const MetalBuffer counts0 = test::sharedBuffer(backend, kLists * sizeof(uint32_t));
  const MetalBuffer locs0 = test::sharedBuffer(backend, kLists * kStride * sizeof(uint32_t));
  const auto fillLists = [&](const MetalBuffer &lBuf, const MetalBuffer &cBuf, uint32_t lane0Page,
                             uint32_t lane1Page) {
    std::memset(lBuf.contents(), 0, lBuf.sizeBytes());
    std::memset(cBuf.contents(), 0, cBuf.sizeBytes());
    auto *lp = static_cast<uint32_t *>(lBuf.contents());
    auto *cp = static_cast<uint32_t *>(cBuf.contents());
    // Lane 0 list 0: shared page 1 block 0 + lane0Page block 0.
    cp[0] = 2;
    lp[0] = ((1u * kPlaces + 0u) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 0xFu;
    lp[1] = ((lane0Page * kPlaces + 0u) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 0xFu;
    // Lane 1 list 0: shared page 1 block 0 + lane1Page block 0.
    cp[kLaneLists] = 2;
    lp[kLaneLists * kStride + 0] = ((1u * kPlaces + 0u) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 0xFu;
    lp[kLaneLists * kStride + 1] = ((lane1Page * kPlaces + 0u) << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 0xFu;
  };
  fillLists(lists0, counts0, 2, 2);
  std::vector<uint16_t> lane0Resident;
  {
    metal::CommandGraph graph;
    fixture.addGraph(graph, verify, {lists0, counts0, kStride, 0}, kLaneLists);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    const size_t laneElems = fixture.buffer(Tensor::Output).sizeBytes() / sizeof(uint16_t) / kLanes;
    lane0Resident.assign(out, out + laneElems);
  }
  // Overwrite lane 0's pool pages 1 and 2 so lane 0 MUST read them from KvBlockCache.
  overwriteLayout(fixture, 0, 1);
  overwriteLayout(fixture, 0, 2);

  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted(), "floors were refused");
  // Pre-warm sharedCopy block 0 into the cache: it MUST occupy slot >= 1 (slot 1, never kQuarantineZeroSlot = 0).
  std::vector<KvPageSource> lane0Sources(plan.pages[0]), lane1Sources(plan.pages[1]);
  lane0Sources[1] = {101, sharedCopy};
  lane0Sources[2] = {102, healthyCopy};
  lane1Sources[1] = {101, sharedCopy};
  lane1Sources[2] = {202, failingCopy};
  lane1Sources[3] = {203, lane1Layer1HealthyCopy};
  {
    const auto warmLoc = resolve(backend, cache, 0, {sourcesOf(lane0Sources)}, {{1u * kPlaces}},
                                 std::make_shared<KvReadStats>());
    require(warmLoc[0][0] >= 1 && warmLoc[0][0] < 2 * kExtentSlots,
            "first live tenant block occupied kQuarantineZeroSlot = 0");
  }
  // Now run a 2-layer command: layer 0 (lane 1 fails page 2, lane 0 healthy) + layer 1 (lane 1 lists healthy page 3).
  const MetalBuffer lists1 = test::sharedBuffer(backend, kLists * kStride * sizeof(uint32_t));
  const MetalBuffer counts1 = test::sharedBuffer(backend, kLists * sizeof(uint32_t));
  const MetalBuffer locs1 = test::sharedBuffer(backend, kLists * kStride * sizeof(uint32_t));
  fillLists(lists0, counts0, 2, 2);
  fillLists(lists1, counts1, 2, 3);
  std::memset(locs0.contents(), 0xee, locs0.sizeBytes());
  std::memset(locs1.contents(), 0xee, locs1.sizeBytes());
  auto session = cache.beginResolve();
  auto stats = std::make_shared<KvReadStats>();
  const Lanes commandLanes{sourcesOf(lane0Sources), sourcesOf(lane1Sources)};
  {
    metal::CommandGraph graph;
    const ops::AttentionBlocks located0 =
        cache.addResolve(graph, 0, commandLanes, {lists0, counts0, kStride, 0}, kLaneLists, locs0, stats, session);
    fixture.addGraph(graph, verify, located0, kLaneLists);
    static_cast<void>(
        cache.addResolve(graph, 1, commandLanes, {lists1, counts1, kStride, 0}, kLaneLists, locs1, stats, session));
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }
  // Verify layer-0 quarantine and healthy lane 0 output bit-identity.
  const auto *c0 = static_cast<const uint32_t *>(counts0.contents());
  const auto *l0 = static_cast<const uint32_t *>(locs0.contents());
  const auto *c1 = static_cast<const uint32_t *>(counts1.contents());
  const auto *l1 = static_cast<const uint32_t *>(locs1.contents());
  require(c0[0] == 2 && l0[0] >= 1 && l0[1] >= 1, "healthy lane 0 layer-0 counts/locations were corrupted");
  require(c0[kLaneLists] == 0 && l0[kLaneLists * kStride + 0] == KvBlockCache::kQuarantineZeroSlot &&
              l0[kLaneLists * kStride + 1] == KvBlockCache::kQuarantineZeroSlot,
          "failing lane 1 was not quarantined to count=0 and kQuarantineZeroSlot on layer 0");
  require(c1[0] == 2 && l1[0] >= 1 && l1[1] >= 1, "healthy lane 0 layer-1 counts/locations were corrupted");
  require(c1[kLaneLists] == 0 && l1[kLaneLists * kStride + 0] == KvBlockCache::kQuarantineZeroSlot &&
              l1[kLaneLists * kStride + 1] == KvBlockCache::kQuarantineZeroSlot,
          "quarantined lane 1 was not skipped and zeroed on layer 1");
  require(lane1Layer1HealthyCopy->reads() == 0,
          "quarantined lane 1 still issued SSD reads on layer 1 after failing on layer 0");
  const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
  const size_t laneElems = fixture.buffer(Tensor::Output).sizeBytes() / sizeof(uint16_t) / kLanes;
  const std::vector<uint16_t> lane0Out(out, out + laneElems);
  const std::vector<uint16_t> lane1Out(out + laneElems, out + 2 * laneElems);
  require(lane0Out == lane0Resident, "healthy co-scheduled lane 0 output differed after lane 1 quarantined");
  require(std::ranges::all_of(lane1Out, [](uint16_t v) { return v == 0; }),
          "quarantined lane 1 produced non-zero attention output");
  require(session->quarantinedLanes() == (uint64_t{1} << 1), "quarantinedLanes mask mismatch");
  const std::vector<KvReadFailure> failures = cache.takeFailures();
  require(failures.size() == 1 && failures[0] == KvReadFailure{1, 202},
          "failures did not isolate lane 1 block 202");
  // Staged refs stay held across both layers until session->retire(), preventing extent release.
  require(session->stagedCount() == 4, "stagedCount did not hold lane 0's 4 staged slots across layers 0 and 1");
  cache.releaseLane(0);
  cache.releaseLane(1);
  model::HotBlocksPool pool(cache);
  require(cache.releaseAboveFloor() < 2 * extentBytes(layout) || pool.state().floorBytes > 0,
          "staged slots did not protect their extent from releaseAboveFloor / HotBlocksPool");
  session->retire();
  require(session->stagedCount() == 0, "retire() did not unwind stagedRef_ to 0");
  require(pool.release(UINT64_MAX) > 0 && cache.stats().bytes == 0,
          "after retire(), extents did not become releasable");

  // Reverse retirement order (late callback): retire() called while GPU command + callback are still held in flight.
  require(cache.reserveLane(0).granted(), "re-reserve lane 0 failed");
  auto lateSession = cache.beginResolve();
  auto lateStats = std::make_shared<KvReadStats>();
  fillLists(lists0, counts0, 2, 2);
  metal::CommandGraph heldGraph;
  const Lanes lateLanes{sourcesOf(lane0Sources), nullptr};
  const ops::AttentionBlocks heldLocated =
      cache.addResolve(heldGraph, 0, lateLanes, {lists0, counts0, kStride, 0},
                       kLaneLists, locs0, lateStats, lateSession);
  heldGraph.hold();
  fixture.addGraph(heldGraph, verify, heldLocated, kLaneLists);
  metal::CommandTicket ticket = backend.submitCommandAsync(heldGraph.command());
  // Wait briefly until the host resolve step has executed and staged its slots, while the command is still held.
  while (lateSession->stagedCount() == 0) {}
  lateSession->retire(); // Command marked retired BEFORE the held GPU/callback completes!
  require(lateSession->stagedCount() > 0,
          "stagedRef_ unwound prematurely before the in-flight host callback retired");
  ticket.proceed();
  static_cast<void>(ticket.wait());
  require(lateSession->stagedCount() == 0,
          "stagedRef_ did not unwind once the late callback retired");
  std::cout << "kv_block_cache_test: all-layer quarantine & late callback retirement PASS\n";
}

// 52-layer MuseGlimmer layout (39 sliding-window + 13 global NoPE layers, DcBox B=16, SlotFormat v2):
// verifies KvBlockCache maps strictly over the 13 spillable global layers without indexing layer 13 out of bounds.
void museGlimmer52LayerWindowedGlobalMapping(MetalBackend &backend) {
  const kv::Layout muse{52, 2, 128, kv::Format::Int8, 0, true, 2047, model::kMuseGlimmerSlidingLayers,
                        kv::Reads::SelectedBlocks, kv::IndexKind::DcBox, 16};
  const uint32_t extentPages = muse.minimumExtentPages(); // 512
  const model::SparseKvShape shape{.blockTokens = 16, .selectedBlocks = 128, .verifyRows = 16,
                                   .denseHistoryTokens = 2048};
  const kv::SlotFormat format(muse);
  require(format.version() == 2 && format.recordPitch() == 2112, "MuseGlimmer SlotFormat v2 mismatch");
  KvBlockCache cache(backend, test::admitAll, muse, extentPages,
                     {.shape = shape,
                      .targetBytes = 3 * uint64_t{extentPages} * muse.globalOnly().kvBytesPerModelPage(),
                      .readers = std::make_shared<model::SsdReaders>(4),
                      .format = format,
                      .lanes = 1});
  require(cache.reserveLane(0).granted(), "MuseGlimmer 52-layer reserveLane(0) failed");
  require(cache.usableSlots() >= shape.minimumSlots(1) - 1, "MuseGlimmer usableSlots below F-parameterized floor");

  // Resolve across all 13 global layers (0..12) and verify layer 13 is rejected cleanly.
  constexpr uint32_t kStride = 8, kLaneLists = 1;
  MetalBuffer lists = test::sharedBuffer(backend, kStride * sizeof(uint32_t));
  MetalBuffer counts = test::sharedBuffer(backend, sizeof(uint32_t));
  MetalBuffer locs = test::sharedBuffer(backend, kStride * sizeof(uint32_t));
  static_cast<uint32_t *>(lists.contents())[0] = (0u << SPLASH_ATTENTION_BLOCK_ROW_BITS) | 1u;
  static_cast<uint32_t *>(counts.contents())[0] = 1u;

  auto copy = std::make_shared<TestKvCopy>(std::vector<std::byte>(format.payloadBytes(kv::Component::Base),
                                                                  std::byte{0x2A}));
  std::vector<KvPageSource> sources = {{1, copy}};
  const std::array<std::shared_ptr<const KvPageSources>, 1> lanes{sourcesOf(sources)};
  auto session = cache.beginResolve();
  auto stats = std::make_shared<KvReadStats>();
  metal::CommandGraph graph;
  for (uint32_t g = 0; g < 13; ++g) {
    static_cast<void>(cache.addResolve(graph, g, lanes, {lists, counts, kStride, 0}, kLaneLists, locs, stats, session));
  }
  rejects([&] {
    static_cast<void>(
        cache.addResolve(graph, 13, lanes, {lists, counts, kStride, 0}, kLaneLists, locs, stats, session));
  }, "invalid hot block cache resolve", "layer 13 on 13-global-layer MuseGlimmer layout was not rejected");
  // Need at least one GPU dispatch beside host steps.
  MetalBuffer dummy = test::sharedBuffer(backend, 256);
  MetalBuffer fault = test::sharedBuffer(backend, sizeof(uint32_t));
  std::memset(dummy.contents(), 0, 256);
  std::memset(fault.contents(), 0, sizeof(uint32_t));
  ops::DcBoxIndexer::addCheckBf16Finite(graph, dummy, 128, 1u, fault);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  session->retire();
  require(stats->misses == 13 && stats->readFailures == 0 && session->stagedCount() == 0 &&
              static_cast<const uint32_t *>(locs.contents())[0] != KvBlockCache::kQuarantineZeroSlot,
          "MuseGlimmer 13-of-52 global resolve did not read all 13 global layers cleanly");
  std::cout << "kv_block_cache_test: MuseGlimmer 52-layer (13 global) mapping PASS\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: kv_block_cache_test METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      resolvesEntries(backend);
      readsAPagesMissesAtOnce(backend);
      growsAndReleases(backend);
      growsAsAPool(backend);
      aTargetAtTheFloorsIsRebuildOnly(backend);
      failsTheLanesOfUnreadBlocks(backend);
      deduplicatesFourRowPartsBeforeMissLimit(backend);
      whiteBoxCountsZeroSuppressesCanarySlot0(backend);
      quarantinesFailingOwnerAndUnwindsStagedOnLateRetirement(backend);
      museGlimmer52LayerWindowedGlobalMapping(backend);
      attendsThroughLocations(backend, kv::Format::Int8, 8, 8);
      attendsThroughLocations(backend, kv::Format::Int8, 12, 16);
      attendsThroughLocations(backend, kv::Format::BFloat16, 12, 16);
      attendsThroughLocations(backend, kv::Format::BFloat16, 5, 16);
      attendsThroughLocations(backend, kv::Format::Nvfp4, 12, 16, true);
      attendsThroughLocations(backend, kv::Format::Nvfp4, 5, 16, true);
      refusesWhatItCannotPlace(argv[1]);
      std::cout << "kv_block_cache_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "kv_block_cache_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
