#include "model/KvBlockCache.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/PagedAttention.h"
#include "model/KvCopyRead.hpp"
#include "model/SlotRecycler.hpp"
#include "ops/PageStorage.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

constexpr uint32_t kPlaceBits = SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
constexpr uint32_t kPlaceMask = (1u << kPlaceBits) - 1;
constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
constexpr uint32_t kNoStagedSlot = UINT32_MAX;

uint64_t nanosecondsSince(AwakeClock::time_point start) noexcept {
  return static_cast<uint64_t>((AwakeClock::now() - start).count());
}

uint64_t nanoseconds(double seconds) noexcept { return static_cast<uint64_t>(seconds * 1e9); }

const KvBlockCacheOptions &checked(const kv::Layout &layout, uint32_t extentPages,
                                   const KvBlockCacheOptions &options) {
  if (!layout.spillable()) throw std::invalid_argument("the hot block cache needs a layout that can spill");
  if (options.format.layout() != layout)
    throw std::invalid_argument("the hot block cache's slot format is another layout's");
  if (!options.readers || !options.shape.laneSlots() || !extentPages)
    throw std::invalid_argument("the hot block cache needs readers, lane slots and extents");
  return options;
}

kv::Layout withoutIndex(kv::Layout layout) {
  layout = layout.globalOnly();
  layout.indexDimension = 0;
  layout.indexKind = kv::IndexKind::None;
  layout.indexBoxTokens = 0;
  return layout;
}

} // namespace

struct KvBlockCache::ResolveSession::State final {
  explicit State(std::shared_ptr<KvBlockCache::Impl> owner, bool autoRetire) noexcept
      : cache(std::move(owner)), commandRetired(autoRetire) {}

  std::shared_ptr<KvBlockCache::Impl> cache;
  // Protected by cache->mutex.
  uint64_t quarantinedLanes = 0;
  std::vector<std::pair<uint32_t, uint32_t>> stagedSlots;
  uint32_t pendingSteps = 0;
  bool commandRetired = false;
  bool unwound = false;
};

struct KvBlockCache::Impl {
  struct Miss final {
    uint64_t key = 0;
    const KvPageSource *source = nullptr;
    uint32_t place = 0;
    uint32_t lane = 0;
    uint32_t *location = nullptr;
  };
  struct Read final {
    const KvPageSource *source = nullptr;
    uint32_t place = 0;
    uint32_t slot = 0;
    uint64_t lanes = 0;
    size_t stageIndex = 0;
  };
  static_assert(kLanes <= std::numeric_limits<decltype(Read::lanes)>::digits, "a read has a bit for each lane");
  // One read of a page's missed blocks, reads [first, end) in place order, with
  // the records between.
  struct Span final {
    uint32_t first = 0;
    uint32_t end = 0;
  };
  struct Resolve final {
    metal::MetalBuffer lists, counts, locations;
    uint32_t stride = 0;
    uint32_t list = 0;
    uint32_t laneLists = 0;
    std::vector<std::shared_ptr<const KvPageSources>> sources;
  };

  Impl(metal::MetalBackend &backend, metal::AllocationAdmission admission, const kv::Layout &layout,
       uint32_t extentPages, const KvBlockCacheOptions &options);

  [[nodiscard]] uint32_t floorLanes() const noexcept {
    return static_cast<uint32_t>(std::ranges::count(floors, true));
  }
  [[nodiscard]] uint32_t floorExtents(uint32_t lanes) const noexcept {
    return KvBlockCache::floorExtents(lanes, shape, pages.extentPages());
  }
  [[nodiscard]] uint32_t protectedExtentsLocked() const noexcept {
    uint32_t maxSlot = 0;
    bool any = false;
    for (const SlotRecycler &layer : directory) {
      if (const std::optional<uint32_t> high = layer.highestProtectedSlot()) {
        maxSlot = std::max(maxSlot, *high);
        any = true;
      }
    }
    return any ? maxSlot / extentSlots + 1 : 0;
  }
  [[nodiscard]] uint32_t effectiveFloorExtentsLocked() const noexcept {
    return std::max(floorExtents(floorLanes()), protectedExtentsLocked());
  }
  void tryUnwindLocked(ResolveSession::State &state) noexcept {
    if (state.unwound || !state.commandRetired || state.pendingSteps != 0) return;
    state.unwound = true;
    for (const auto &[stagedLayer, slot] : state.stagedSlots) {
      if (slot == kNoStagedSlot) continue;
      if (stagedLayer < directory.size() && slot < directory[stagedLayer].size())
        directory[stagedLayer].releaseStagedRef(slot);
    }
    state.stagedSlots.clear();
  }
  // To `held` extents under one admission, or none of them.
  [[nodiscard]] metal::AllocationResult grow(uint32_t held, const metal::AllocationAdmission &admit);
  void place(uint32_t held);
  // A command's GPU work reads the slots, so none may move while one is in
  // flight.
  void requireNoCommand() const {
    if (backend.commandInFlight()) throw std::logic_error("the hot block cache resizes while a command is in flight");
  }
  void resolve(uint32_t layer, const Resolve &resolve, KvReadStats &stats,
               const std::shared_ptr<ResolveSession::State> &session);
  [[nodiscard]] kv::SlotRange spanRange(uint32_t layer, const Span &span) const;
  void readSpan(uint32_t layer, const Span &span) const;

  metal::MetalBackend &backend;
  const metal::AllocationAdmission admission;
  const kv::SlotFormat format;
  const std::shared_ptr<SsdReaders> readers;
  const SparseKvShape shape;
  const uint32_t extentSlots;
  const uint32_t targetExtents;
  kv::PageStorage pages;
  const metal::MetalBuffer locationPages;
  // Of zeros, for the quarantine zero sentinel and failed reads.
  const uint64_t recordBytes;
  const std::vector<std::byte> zeros;

  // The engine thread's.
  std::array<bool, kLanes> floors{};
  uint32_t extents = 0;
  KvReadStats totals;

  // Shared by the command's host steps and the engine thread, under `mutex`.
  std::mutex mutex;
  std::vector<SlotRecycler> directory;
  uint64_t resolves = 0;
  std::vector<uint32_t> hitSlots;
  std::vector<Miss> misses;
  std::vector<Read> reads;
  std::vector<Span> spans;
  std::vector<KvReadFailure> failures;

  LatencyHistogram resolveTimes, readTimes, pickup, work, resume;
};

KvBlockCache::Impl::Impl(metal::MetalBackend &backend, metal::AllocationAdmission admission,
                         const kv::Layout &layout, uint32_t extentPages, const KvBlockCacheOptions &options)
    : backend(backend), admission(admission), format(checked(layout, extentPages, options).format),
      readers(options.readers), shape(options.shape), extentSlots(extentPages << kPlaceBits),
      targetExtents(KvBlockCache::targetExtents(layout, extentPages, options.targetBytes)),
      pages(backend, std::move(admission), withoutIndex(layout),
            static_cast<uint32_t>(KvBlockCache::mostPages(layout, extentPages, options.shape, options.targetBytes,
                                                                  options.lanes)),
            extentPages),
      locationPages(backend.allocateBuffer(tableBytes(layout, options.shape, options.targetBytes, options.lanes),
                                           metal::BufferStorage::Shared, "kv-block-cache/location-pages")),
      recordBytes(format.recordBytes()), zeros(recordBytes),
      directory(layout.attentionLayers, SlotRecycler(0, 1)) {}

metal::AllocationResult KvBlockCache::Impl::grow(uint32_t held, const metal::AllocationAdmission &admit) {
  requireNoCommand();
  // One admission, so that a refusal asks for every extent it lacks.
  uint32_t allocated = extents;
  const metal::AllocationResult result = admit(uint64_t{held - extents} * pages.extentBytes(), [&] {
    try {
      for (; allocated < held; ++allocated)
        static_cast<void>(pages.allocateExtent(allocated, kv::PageForm::Full, metal::admittedWithin));
    } catch (const metal::MetalAllocationError &) {
      while (allocated > extents) pages.releaseExtent(--allocated);
      throw;
    }
  });
  if (!result) return result;
  place(held);
  return {};
}

void KvBlockCache::Impl::place(uint32_t held) {
  const std::lock_guard lock(mutex);
  const uint32_t previous = extents;
  const uint32_t slots = held * extentSlots;
  for (SlotRecycler &layer : directory) layer.resize(slots);
  if (!previous && held) {
    for (uint32_t layer = 0; layer < directory.size(); ++layer)
      format.scatterRecord(zeros, pages.layerSpans(0, layer), kQuarantineZeroSlot);
  }
  std::vector<uint32_t> cachePages(uint64_t{held} * pages.extentPages());
  std::iota(cachePages.begin(), cachePages.end(), 0u);
  pages.writeEntries(cachePages, 0, locationPages);
  extents = held;
}

kv::SlotRange KvBlockCache::Impl::spanRange(uint32_t layer, const Span &span) const {
  const kv::SlotRange first = format.recordRange(layer, reads[span.first].place);
  const kv::SlotRange last = format.recordRange(layer, reads[span.end - 1].place);
  return {first.offset, last.offset + last.bytes - first.offset};
}

void KvBlockCache::Impl::readSpan(uint32_t layer, const Span &span) const {
  const kv::SlotRange range = spanRange(layer, span);
  const std::optional<std::span<const std::byte>> bytes = readKvCopy(*reads[span.first].source->copy, range);
  // The lanes' attention reads the zeros before the lanes fail.
  for (uint32_t index = span.first; index < span.end; ++index) {
    const Read &read = reads[index];
    const std::span<const std::byte> record =
        bytes ? bytes->subspan(format.recordRange(layer, read.place).offset - range.offset, recordBytes)
              : std::span<const std::byte>(zeros);
    format.scatterRecord(record, pages.layerSpans(read.slot >> kPlaceBits, layer), read.slot & kPlaceMask);
  }
  if (!bytes) throw std::runtime_error("a spilled K/V block could not be read");
}

// Pins every block the resolve holds first, deduplicates misses before checking limits,
// claims one slot per distinct miss, reads each page's misses in one span, and quarantines
// any lane dependent on a failed span across this and all remaining layers of the command.
void KvBlockCache::Impl::resolve(uint32_t layer, const Resolve &resolve, KvReadStats &stats,
                                 const std::shared_ptr<ResolveSession::State> &session) {
  const AwakeClock::time_point start = AwakeClock::now();
  const std::lock_guard lock(mutex);
  SlotRecycler &slots = directory[layer];
  const uint64_t load = ++resolves;
  const auto *lists = static_cast<const uint32_t *>(resolve.lists.contents());
  auto *counts = static_cast<uint32_t *>(resolve.counts.contents());
  auto *locations = static_cast<uint32_t *>(resolve.locations.contents());
  const auto quarantineLane = [&](uint32_t lane) {
    for (uint32_t tile = 0; tile < resolve.laneLists; ++tile) {
      const uint64_t list = resolve.list + uint64_t{lane} * resolve.laneLists + tile;
      const uint32_t entries = std::min(counts[list], resolve.stride);
      uint32_t *location = locations + list * resolve.stride;
      std::fill_n(location, entries, kQuarantineZeroSlot);
      counts[list] = 0u;
    }
  };
  ++stats.resolves;
  hitSlots.clear();
  misses.clear();
  uint32_t newlyProtected = 0;
  for (uint32_t lane = 0; lane < resolve.sources.size(); ++lane) {
    if ((session->quarantinedLanes >> lane) & 1u) {
      quarantineLane(lane);
      continue;
    }
    const KvPageSources *sources = resolve.sources[lane].get();
    for (uint32_t tile = 0; tile < resolve.laneLists; ++tile) {
      const uint64_t list = resolve.list + uint64_t{lane} * resolve.laneLists + tile;
      const uint32_t entries = std::min(counts[list], resolve.stride);
      const uint32_t *entry = lists + list * resolve.stride;
      uint32_t *location = locations + list * resolve.stride;
      stats.entries += entries;
      for (uint32_t index = 0; index < entries; ++index) {
        const uint32_t block = entry[index] >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        const KvPageSource *source = sources ? &(*sources)[block >> kPlaceBits] : nullptr;
        if (!source || !source->indexed()) {
          location[index] = SPLASH_ATTENTION_PAGED;
          ++stats.paged;
          continue;
        }
        if (!source->copy) throw std::logic_error("a page that holds only its index has no tier copy");
        const uint64_t key = source->copy->id() << kPlaceBits | (block & kPlaceMask);
        if (const std::optional<uint32_t> slot = slots.find(key)) {
          const bool firstInLoad = !slots.pinned(*slot, load);
          const bool wasProtected = slots.isProtected(*slot, load);
          slots.touch(*slot, load, false);
          if (!wasProtected) ++newlyProtected;
          if (firstInLoad) hitSlots.push_back(*slot);
          location[index] = *slot;
          ++stats.hits;
        } else {
          misses.push_back({key, source, block & kPlaceMask, lane, &location[index]});
        }
      }
    }
  }
  // Deduplicate misses across all 4 row-parts and lanes before checking slot limits and claiming.
  std::ranges::sort(misses, {}, &Miss::key);
  uint64_t distinctMisses = 0;
  for (size_t i = 0; i < misses.size(); ++i)
    if (i == 0 || misses[i].key != misses[i - 1].key) ++distinctMisses;
  const uint32_t protectedTotal = slots.persistentlyProtected() + newlyProtected;
  const uint32_t claimable = slots.usableSize() > protectedTotal ? slots.usableSize() - protectedTotal : 0;
  if (distinctMisses > claimable)
    throw std::logic_error("a resolve misses more blocks than the hot block cache has slots it does not use");
  for (const uint32_t slot : hitSlots) {
    slots.addStagedRef(slot);
    session->stagedSlots.emplace_back(layer, slot);
  }
  reads.clear();
  const uint64_t ghostHits = slots.ghostHits();
  for (size_t begin = 0; begin < misses.size();) {
    size_t end = begin + 1;
    while (end < misses.size() && misses[end].key == misses[begin].key) ++end;
    const Miss &first = misses[begin];
    const uint32_t slot = slots.claim(first.key, load, false);
    slots.addStagedRef(slot);
    const size_t stageIndex = session->stagedSlots.size();
    session->stagedSlots.emplace_back(layer, slot);
    uint64_t laneMask = 0;
    for (size_t at = begin; at < end; ++at) {
      laneMask |= uint64_t{1} << misses[at].lane;
      *misses[at].location = slot;
      if (at > begin) ++stats.hits;
    }
    reads.push_back({first.source, first.place, slot, laneMask, stageIndex});
    begin = end;
  }
  stats.misses += reads.size();
  stats.ghostHits += slots.ghostHits() - ghostHits;
  if (!reads.empty()) {
    spans.clear();
    for (uint32_t index = 0; index < reads.size(); ++index)
      if (!index || reads[index].source->copy->id() != reads[index - 1].source->copy->id())
        spans.push_back({index, index + 1});
      else
        spans.back().end = index + 1;
    // A failed read quarantines only the lanes dependent on that span across all remaining layers.
    const AwakeClock::time_point reading = AwakeClock::now();
    const std::shared_ptr<SsdReaders::Batch> batch =
        readers->runBatch(spans.size(), [this, layer](size_t index) { readSpan(layer, spans[index]); });
    readTimes.add(nanosecondsSince(reading));
    uint64_t failedLanes = 0;
    for (size_t index = 0; index < spans.size(); ++index) {
      const Span &span = spans[index];
      if (!batch->failed(index)) {
        stats.readBytes += spanRange(layer, span).bytes;
        continue;
      }
      stats.readFailures += span.end - span.first;
      for (uint32_t at = span.first; at < span.end; ++at) {
        const Read &read = reads[at];
        failedLanes |= read.lanes;
        slots.releaseStagedRef(read.slot);
        session->stagedSlots[read.stageIndex].second = kNoStagedSlot;
        slots.free(read.slot);
        for (uint32_t lane = 0; lane < kLanes; ++lane)
          if (read.lanes >> lane & 1) failures.push_back({lane, read.source->block});
      }
    }
    if (failedLanes) {
      session->quarantinedLanes |= failedLanes;
      for (uint32_t lane = 0; lane < resolve.sources.size(); ++lane)
        if (failedLanes >> lane & 1) quarantineLane(lane);
    }
  }
  resolveTimes.add(nanosecondsSince(start));
}

KvBlockCache::ResolveSession::ResolveSession(std::shared_ptr<State> state) noexcept : state_(std::move(state)) {}

KvBlockCache::ResolveSession::~ResolveSession() { retire(); }

void KvBlockCache::ResolveSession::retire() noexcept {
  if (!state_) return;
  Impl &impl = *state_->cache;
  const std::lock_guard lock(impl.mutex);
  state_->commandRetired = true;
  impl.tryUnwindLocked(*state_);
}

uint64_t KvBlockCache::ResolveSession::stagedCount() const noexcept {
  if (!state_) return 0;
  Impl &impl = *state_->cache;
  const std::lock_guard lock(impl.mutex);
  uint64_t count = 0;
  for (const auto &[stagedLayer, slot] : state_->stagedSlots) {
    (void)stagedLayer;
    if (slot != kNoStagedSlot) ++count;
  }
  return count;
}

uint64_t KvBlockCache::ResolveSession::quarantinedLanes() const noexcept {
  if (!state_) return 0;
  Impl &impl = *state_->cache;
  const std::lock_guard lock(impl.mutex);
  return state_->quarantinedLanes;
}

KvBlockCache::KvBlockCache(metal::MetalBackend &backend, metal::AllocationAdmission admission,
                           const kv::Layout &layout, uint32_t extentPages, KvBlockCacheOptions options)
    : impl_(std::make_shared<Impl>(backend, std::move(admission), layout, extentPages, options)) {}

KvBlockCache::~KvBlockCache() = default;

ModelMemoryAdmission KvBlockCache::reserveLane(uint32_t stateLane) {
  Impl &impl = *impl_;
  if (stateLane >= kLanes) throw std::out_of_range("the hot block cache has no such lane");
  if (holdsLane(stateLane)) return {};
  if (const uint32_t held = impl.floorExtents(impl.floorLanes() + 1); held > impl.extents)
    if (const metal::AllocationResult result = impl.grow(held, impl.admission); !result)
      return {result.failure};
  impl.floors[stateLane] = true;
  return {};
}

bool KvBlockCache::holdsLane(uint32_t stateLane) const { return impl_->floors.at(stateLane); }

bool KvBlockCache::readsAboveFloor() const noexcept {
  const Impl &impl = *impl_;
  return impl.floorLanes() && impl.targetExtents > impl.floorExtents(impl.floorLanes());
}

uint64_t KvBlockCache::lanesShortfallBytes(uint32_t lanes) const {
  const Impl &impl = *impl_;
  if (!lanes) return 0;
  // Unread extents above the floors are a Start's to take.
  const uint32_t kept = readsAboveFloor() ? impl.extents : impl.floorExtents(impl.floorLanes());
  const uint32_t held = impl.floorExtents(impl.floorLanes() + lanes);
  return held > kept ? uint64_t{held - kept} * impl.pages.extentBytes() : 0;
}

void KvBlockCache::releaseLane(uint32_t stateLane) noexcept {
  if (stateLane < kLanes) impl_->floors[stateLane] = false;
}

metal::AllocationResult KvBlockCache::growTowardTarget(const metal::AllocationAdmission &admit) {
  Impl &impl = *impl_;
  if (!impl.floorLanes() || impl.extents >= impl.targetExtents) return {};
  return impl.grow(impl.extents + 1, admit);
}

uint64_t KvBlockCache::releaseAboveFloor() {
  Impl &impl = *impl_;
  uint32_t minExtents = 0;
  {
    const std::lock_guard lock(impl.mutex);
    minExtents = impl.effectiveFloorExtentsLocked();
  }
  const uint32_t held = impl.extents;
  if (held <= minExtents) return 0;
  impl.requireNoCommand();
  impl.place(held - 1);
  impl.pages.releaseExtent(held - 1);
  return impl.pages.extentBytes();
}

uint64_t KvBlockCache::extentBytes() const noexcept { return impl_->pages.extentBytes(); }

uint64_t KvBlockCache::floorBytes(uint32_t lanes) const noexcept {
  return uint64_t{impl_->floorExtents(lanes)} * impl_->pages.extentBytes();
}

uint32_t KvBlockCache::usableSlots() const noexcept {
  const uint32_t total = impl_->extents * impl_->extentSlots;
  return total ? total - 1 : 0;
}

std::shared_ptr<KvBlockCache::ResolveSession> KvBlockCache::beginResolve() {
  auto state = std::make_shared<ResolveSession::State>(impl_, /*autoRetire=*/false);
  return std::shared_ptr<ResolveSession>(new ResolveSession(std::move(state)));
}

ops::AttentionBlocks KvBlockCache::addResolve(metal::CommandGraph &graph, uint32_t layer,
                                              std::span<const std::shared_ptr<const KvPageSources>> lanes,
                                              const ops::AttentionBlocks &blocks, uint32_t laneLists,
                                              const metal::MetalBuffer &locations,
                                              std::shared_ptr<KvReadStats> stats,
                                              std::shared_ptr<ResolveSession> session) {
  const Impl &impl = *impl_;
  const uint64_t lists = blocks.list + uint64_t{laneLists} * lanes.size(), entries = lists * blocks.stride;
  if (layer >= impl.format.layout().attentionLayers || lanes.empty() || lanes.size() > kLanes || !laneLists ||
      !blocks.stride || !stats)
    throw std::invalid_argument("invalid hot block cache resolve");
  if (!blocks.lists.contents() || !blocks.counts.contents() || !locations.contents() ||
      blocks.lists.sizeBytes() < entries * sizeof(uint32_t) || locations.sizeBytes() < entries * sizeof(uint32_t) ||
      blocks.counts.sizeBytes() < lists * sizeof(uint32_t))
    throw std::invalid_argument("a resolve's lists, counts and locations are not CPU-visible or too small");
  std::shared_ptr<ResolveSession::State> sessionState =
      session ? session->state_ : std::make_shared<ResolveSession::State>(impl_, /*autoRetire=*/true);
  {
    const std::lock_guard lock(impl_->mutex);
    ++sessionState->pendingSteps;
  }
  struct StepGuard final {
    explicit StepGuard(std::shared_ptr<ResolveSession::State> s) noexcept : state(std::move(s)) {}
    StepGuard(const StepGuard &) = delete;
    StepGuard &operator=(const StepGuard &) = delete;
    std::shared_ptr<ResolveSession::State> state;
    bool finished = false;
    void finish() noexcept {
      if (!state) return;
      Impl &owner = *state->cache;
      const std::lock_guard lock(owner.mutex);
      if (finished) return;
      finished = true;
      if (state->pendingSteps) --state->pendingSteps;
      owner.tryUnwindLocked(*state);
    }
    ~StepGuard() { finish(); }
  };
  auto guard = std::make_shared<StepGuard>(sessionState);
  Impl::Resolve resolve{blocks.lists, blocks.counts, locations, blocks.stride, blocks.list, laneLists,
                        {lanes.begin(), lanes.end()}};
  // Awake: most resolves end before an idle GPU would be back at speed.
  graph.host(
      [impl = impl_, layer, resolve = std::move(resolve), stats = std::move(stats), sessionState,
       guard]() {
        impl->resolve(layer, resolve, *stats, sessionState);
      },
      [impl = impl_, guard = std::move(guard)](const metal::HostStepTiming &timing) {
        impl->pickup.add(nanoseconds(timing.pickupSeconds));
        impl->work.add(nanoseconds(timing.workSeconds));
        impl->resume.add(nanoseconds(timing.resumeSeconds));
        guard->finish();
      },
      metal::HostStepGpu::Awake);
  ops::AttentionBlocks located = blocks;
  located.locations = locations;
  located.locationPages = impl.locationPages;
  return located;
}

std::vector<KvReadFailure> KvBlockCache::takeFailures() {
  const std::lock_guard lock(impl_->mutex);
  return std::exchange(impl_->failures, {});
}

uint64_t KvBlockCache::mergeStats(const KvReadStats &stats) {
  // A dropped command's host steps can still be counting.
  const std::lock_guard lock(impl_->mutex);
  impl_->totals += stats;
  return stats.readBytes;
}

KvBlockCacheStats KvBlockCache::stats() const {
  Impl &impl = *impl_;
  const uint64_t extentBytes = impl.pages.extentBytes();
  uint32_t floorExt = 0;
  {
    const std::lock_guard lock(impl.mutex);
    floorExt = impl.effectiveFloorExtentsLocked();
  }
  return {.bytes = impl.extents * extentBytes,
          .tableBytes = impl.locationPages.sizeBytes(),
          .targetBytes = impl.targetExtents * extentBytes,
          .floorBytes = floorExt * extentBytes,
          .slotsPerLayer = impl.extents * impl.extentSlots,
          .lanes = impl.floorLanes(),
          .reads = impl.totals,
          .resolve = impl.resolveTimes.snapshot(),
          .read = impl.readTimes.snapshot(),
          .pickup = impl.pickup.snapshot(),
          .work = impl.work.snapshot(),
          .resume = impl.resume.snapshot()};
}

} // namespace splash::model
