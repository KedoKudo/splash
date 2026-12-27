#include "Checked.hpp"
#include "EngineTestSupport.hpp"
#include "TestChecks.hpp"
#include "TestMetalMemory.hpp"
#include "TestStderr.hpp"
#include "model/SlotFile.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Interposes pwrite so tests can target payload chunk writes for ENOSPC/EDQUOT, recoverable short writes,
// and fatal partial writes without interfering with sidecar record writes.
enum class PwriteFaultMode : int {
  None = 0,
  FailAfterCalls = 1,
  CapShortWrites = 2,
  ShortThenZero = 3,
  ShortThenErrno = 4
};

static std::atomic<int> pwriteMode{static_cast<int>(PwriteFaultMode::None)};
static std::atomic<int> pwriteFailErrno{0};
static std::atomic<int> pwriteSkipCalls{0};
static std::atomic<size_t> pwriteShortBytes{0};
static std::atomic<size_t> pwriteMinBytes{0};
static std::atomic<int> pwriteShortStage{0};

extern "C" ssize_t pwrite(int descriptor, const void *data, size_t bytes, off_t offset) {
  using WriteFn = ssize_t (*)(int, const void *, size_t, off_t);
  static const auto next = reinterpret_cast<WriteFn>(::dlsym(RTLD_NEXT, "pwrite"));

  const auto mode = static_cast<PwriteFaultMode>(pwriteMode.load(std::memory_order_relaxed));
  const size_t minBytes = pwriteMinBytes.load(std::memory_order_relaxed);
  if (mode == PwriteFaultMode::None || bytes < minBytes)
    return next(descriptor, data, bytes, offset);

  if (mode == PwriteFaultMode::FailAfterCalls) {
    if (pwriteSkipCalls.fetch_sub(1, std::memory_order_relaxed) <= 0) {
      errno = pwriteFailErrno.load(std::memory_order_relaxed);
      return -1;
    }
    return next(descriptor, data, bytes, offset);
  }
  if (mode == PwriteFaultMode::CapShortWrites) {
    const size_t cap = std::min<size_t>(bytes, pwriteShortBytes.load(std::memory_order_relaxed));
    return next(descriptor, data, cap, offset);
  }
  if (mode == PwriteFaultMode::ShortThenZero || mode == PwriteFaultMode::ShortThenErrno) {
    const int stage = pwriteShortStage.fetch_add(1, std::memory_order_relaxed);
    if (stage == 0) {
      const size_t cap = std::min<size_t>(bytes, pwriteShortBytes.load(std::memory_order_relaxed));
      return next(descriptor, data, cap, offset);
    }
    if (mode == PwriteFaultMode::ShortThenZero)
      return 0;
    errno = pwriteFailErrno.load(std::memory_order_relaxed);
    return -1;
  }
  return next(descriptor, data, bytes, offset);
}

using splash::kHostPageBytes;
using splash::kSlotReadAlignmentBytes;
using splash::engine::CapacityLimit;
using splash::engine::KvCache;
using splash::engine::SpillGate;
using splash::model::DiskBudget;
using splash::model::SlotFile;
using splash::model::SlotRecord;
using splash::test::capturedStderr;
using splash::test::require;

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr double kMinuteMs = 60'000.0;
constexpr double kHourMs = 60.0 * kMinuteMs;
constexpr double kDayMs = 24.0 * kHourMs;

uint64_t sizeOf(const std::filesystem::path &path) {
  return static_cast<uint64_t>(std::filesystem::file_size(path));
}

void flipByte(const std::filesystem::path &path, off_t offset) {
  const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
  require(fd >= 0, "could not open file to flip byte");
  uint8_t value = 0;
  require(::pread(fd, &value, 1, offset) == 1, "could not read byte to flip");
  value ^= 0x01u;
  require(::pwrite(fd, &value, 1, offset) == 1, "could not write flipped byte");
  ::close(fd);
}

std::vector<std::byte> readFileSlice(const std::filesystem::path &path, off_t offset, size_t bytes) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "could not open file for slice read");
  std::vector<std::byte> data(bytes);
  const ssize_t got = ::pread(fd, data.data(), bytes, offset);
  const int savedErrno = errno;
  ::close(fd);
  require(got >= 0, "pread failed while inspecting sidecar file (errno=" + std::to_string(savedErrno) + ")");
  data.resize(static_cast<size_t>(got));
  return data;
}

class FaultResetGuard final {
public:
  ~FaultResetGuard() {
    pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
    pwriteFailErrno.store(0, std::memory_order_relaxed);
    pwriteSkipCalls.store(0, std::memory_order_relaxed);
    pwriteShortBytes.store(0, std::memory_order_relaxed);
    pwriteMinBytes.store(0, std::memory_order_relaxed);
    pwriteShortStage.store(0, std::memory_order_relaxed);
  }
};

class TempDirectory final {
public:
  TempDirectory() {
    std::string pattern = (std::filesystem::temp_directory_path() / "splash-budget-fault-XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "could not create temporary test directory");
    path_ = pattern;
  }
  ~TempDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  TempDirectory(const TempDirectory &) = delete;
  TempDirectory &operator=(const TempDirectory &) = delete;

  [[nodiscard]] std::filesystem::path slots() const { return path_ / "slots.bin"; }
  [[nodiscard]] std::filesystem::path records() const { return path_ / "records.bin"; }
  [[nodiscard]] SlotFile::Persistence persistence(std::string_view tag = "budget-fault") const {
    return {.slots = slots(),
            .records = records(),
            .tag = {reinterpret_cast<const std::byte *>(tag.data()),
                    reinterpret_cast<const std::byte *>(tag.data()) + tag.size()},
            .labelBytes = sizeof(uint64_t)};
  }

private:
  std::filesystem::path path_;
};

class AlignedBuffer final {
public:
  explicit AlignedBuffer(size_t bytes) : bytes_(bytes) {
    void *ptr = nullptr;
    require(::posix_memalign(&ptr, kSlotReadAlignmentBytes, bytes) == 0 && ptr != nullptr,
            "aligned buffer allocation failed");
    ptr_.reset(static_cast<std::byte *>(ptr));
  }
  [[nodiscard]] std::span<std::byte> span() const noexcept { return {ptr_.get(), bytes_}; }

private:
  struct Deleter {
    void operator()(std::byte *p) const noexcept { std::free(p); }
  };
  std::unique_ptr<std::byte, Deleter> ptr_;
  size_t bytes_;
};

std::vector<std::byte> labelOf(uint64_t id) {
  std::vector<std::byte> bytes(sizeof(id));
  std::memcpy(bytes.data(), &id, sizeof(id));
  return bytes;
}

std::vector<std::byte> patterned(size_t bytes, uint32_t seed) {
  std::vector<std::byte> data(bytes);
  uint32_t state = seed;
  for (std::byte &value : data) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<std::byte>(state >> 24);
  }
  return data;
}

// Real SlotFile-backed KvTier so Engine, Cache, and SlotFile share one DiskBudget and perform real writes.
class RealSlotFileTier final : public splash::engine::KvTier {
public:
  struct DiskSlot final : splash::engine::KvDiskSlot {
    std::shared_ptr<SlotFile::Slot> slot;
    Presence state = Presence::None;
    [[nodiscard]] uint64_t bytes() const noexcept override { return slot ? slot->bytes() : 0; }
    [[nodiscard]] uint64_t bytes(splash::kv::Component part) const noexcept override {
      return part == splash::kv::Component::Base ? bytes() : 0;
    }
    [[nodiscard]] Presence presence(splash::kv::Component part) const noexcept override {
      return part == splash::kv::Component::Base ? state : Presence::None;
    }
  };
  struct Transfer final : splash::engine::KvTransfer {
    std::shared_ptr<SlotFile::Operation> op;
    std::shared_ptr<DiskSlot> disk;
    bool ready() const noexcept override { return !op || op->ready(); }
    bool finish() override {
      const bool ok = !op || op->wait();
      if (ok && disk) disk->state = splash::engine::KvDiskSlot::Presence::Landed;
      return ok;
    }
  };

  explicit RealSlotFileTier(std::shared_ptr<SlotFile> file)
      : file_(std::move(file)), payload_(kHostPageBytes, std::byte{0x22}) {}

  bool allowSpillWrites = true;
  uint64_t spillWritesStarted = 0;

  splash::kv::Components components() const noexcept override {
    return splash::kv::componentBit(splash::kv::Component::Base);
  }
  uint64_t slotBytes(splash::kv::Components parts) const override {
    return (parts & splash::kv::componentBit(splash::kv::Component::Base)) ? file_->slotBytes() : 0;
  }
  bool writable() const noexcept override { return file_->writable(); }
  bool persistent() const noexcept override { return file_->persistent(); }
  void label(const std::shared_ptr<splash::engine::KvDiskSlot> &, splash::kv::Components,
             std::vector<std::byte>) override {}
  bool canDemote(splash::engine::WriteClass write) const noexcept override {
    return writable() && (write != splash::engine::WriteClass::Spill || allowSpillWrites);
  }
  bool canRestore() const noexcept override { return true; }
  std::shared_ptr<splash::engine::KvDiskSlot>
  acquireSlot(splash::kv::Components, DiskBudget::Draw draw,
              std::shared_ptr<splash::engine::KvDiskSlot> into) override {
    auto slot = file_->acquire(draw);
    if (!slot) return {};
    auto disk = into ? std::static_pointer_cast<DiskSlot>(into) : std::make_shared<DiskSlot>();
    disk->slot = std::move(slot);
    disk->state = splash::engine::KvDiskSlot::Presence::Writing;
    return disk;
  }
  std::unique_ptr<splash::engine::KvTransfer>
  demote(std::span<const uint32_t>, const std::shared_ptr<splash::engine::KvDiskSlot> &copy,
         splash::kv::Components, splash::engine::WriteClass write, std::function<void()> completion) override {
    if (!canDemote(write)) return {};
    auto disk = std::static_pointer_cast<DiskSlot>(copy);
    auto op = file_->write(disk->slot, {payload_}, std::move(completion));
    if (!op) return {};
    if (write == splash::engine::WriteClass::Spill) ++spillWritesStarted;
    require(op->wait(), "RealSlotFileTier write failed");
    auto transfer = std::make_unique<Transfer>();
    transfer->op = std::move(op);
    transfer->disk = std::move(disk);
    return transfer;
  }
  std::unique_ptr<splash::engine::KvTransfer>
  restore(const std::shared_ptr<splash::engine::KvDiskSlot> &, splash::kv::Components,
          std::span<const uint32_t>, std::function<void()>) override {
    return std::make_unique<Transfer>();
  }
  void giveUp(const std::shared_ptr<splash::engine::KvDiskSlot> &copy, splash::kv::Components) override {
    auto disk = std::static_pointer_cast<DiskSlot>(copy);
    disk->slot.reset();
    disk->state = splash::engine::KvDiskSlot::Presence::None;
  }
  void submitRestores() override {}
  std::shared_ptr<const splash::model::KvCopy>
  copy(const std::shared_ptr<splash::engine::KvDiskSlot> &) const override {
    return {};
  }
  void poll() override {}

private:
  std::shared_ptr<SlotFile> file_;
  std::vector<std::byte> payload_;
};

// Engine fixture sharing one DiskBudget across Engine, Cache, and a real SlotFile of kHostPageBytes slots.
struct PageSizedSpillFixture final {
  explicit PageSizedSpillFixture(uint32_t quotaSlots)
      : storage(256, kHostPageBytes, 4, 1024),
        budget(std::make_shared<DiskBudget>(uint64_t{quotaSlots} * kHostPageBytes, [this] { return now; })),
        slotFile(std::make_shared<SlotFile>(kHostPageBytes, budget)),
        tier(slotFile),
        cache(pool, &tier, budget, splash::engine::CacheSpillPolicy{1, 1, true}),
        engine(makeConfig(host), cache, model, events) {
    require(static_cast<bool>(pool.fillRunway(splash::kv::PageForm::Index)), "Index runway allocation failed");
    splash::test::guardReleases(storage, engine);
    model.decodeFinishes = false;
  }

  static splash::engine::EngineConfig makeConfig(splash::test::GovernedHost &host) {
    splash::engine::EngineConfig cfg = host.connect({});
    cfg.spill = {.capable = true,
                 .always = true,
                 .denseTokens = KvCache::pageTokens,
                 .geometry = {.fullPageBytes = kHostPageBytes,
                              .indexPageBytes = 1024,
                              .slotBytes = kHostPageBytes,
                              .residentTokens = KvCache::pageTokens,
                              .densePages = 1,
                              .windowPages = 1,
                              .groupPages = 4}};
    return cfg;
  }

  static splash::engine::EngineRequest prompt(uint64_t id, uint32_t token, uint32_t pages, uint32_t output,
                                              double deadlineMs) {
    auto req = splash::test::request(id, std::vector<uint32_t>(pages * KvCache::pageTokens + 1, token));
    req.maxNewTokens = output;
    req.deadlineMilliseconds = deadlineMs;
    return req;
  }

  void runUntil(const std::function<bool()> &done, const char *message) {
    for (uint32_t step = 0; step < 2000 && !done(); ++step)
      static_cast<void>(engine.tick(now++));
    require(done(), message);
  }

  double now = 0.0;
  splash::test::TestKvStorage storage;
  splash::engine::KvPool pool{storage, 0};
  std::shared_ptr<DiskBudget> budget;
  std::shared_ptr<SlotFile> slotFile;
  RealSlotFileTier tier;
  splash::engine::Cache cache;
  splash::test::GovernedHost host;
  splash::test::Executor model;
  splash::test::Events events;
  splash::engine::Engine engine;
};

// Verifies default unlimited write budget (refillPerMillisecond_ == 0) and accurate hourly/daily rate tracking.
void testDefaultUnlimitedBudgetAndSlidingWindowRate() {
  constexpr uint64_t kSlot = kHostPageBytes;
  double now = 2.0 * kDayMs + 13.0 * kMinuteMs;
  auto budget = std::make_shared<DiskBudget>(16 * kSlot, [&now] { return now; });
  SlotFile file(kSlot, budget);

  require(budget->admits() && budget->admitsSpill(uint64_t{1} << 50) &&
              !budget->admitsSpillAt(uint64_t{1} << 50).has_value() && budget->writeBudgetBytes() == 0 &&
              file.takesWrite(),
          "default unlimited DiskBudget did not admit all writes");

  const std::vector<std::byte> partial(kSlot / 3, std::byte{0x33});
  const auto writeOnce = [&] {
    auto slot = file.acquire();
    require(slot && file.write(slot, {partial}, {})->wait(), "unlimited write failed");
  };

  writeOnce();
  require(budget->writeRate().hourBytes == kSlot && budget->writeRate().dayBytes == kSlot,
          "partial host-page write did not charge one host page to hourly/daily rate");

  now += 59.0 * kMinuteMs;
  require(budget->writeRate().hourBytes == kSlot && budget->writeRate().dayBytes == kSlot,
          "write at 59 minutes dropped out of hourly window early");
  writeOnce();
  require(budget->writeRate().hourBytes == 2 * kSlot && budget->writeRate().dayBytes == 2 * kSlot,
          "second write did not accumulate in hourly window");

  now += 1.0 * kMinuteMs;
  require(budget->writeRate().hourBytes == kSlot && budget->writeRate().dayBytes == 2 * kSlot,
          "60-minute-old write did not expire from hourly window");

  now += 23.0 * kHourMs;
  require(budget->writeRate().hourBytes == 0 && budget->writeRate().dayBytes == kSlot,
          "24-hour-old write did not expire from daily window while 23h01m write remained");

  now += 1.0 * kHourMs;
  require(budget->writeRate().hourBytes == 0 && budget->writeRate().dayBytes == 0,
          "24-hour-old second write did not expire from daily window");
}

// Single shared DiskBudget proof driven exclusively through real Engine + Cache::writeThrough() Spill demotions:
// active WriteClass::Spill continues writing past zero balance via Cache/RealSlotFileTier, a new spilling start
// is simultaneously refused with kv_write_budget + exact Retry-After while real engine commitments remain held,
// advancing the clock alone reopens admission, and committedBytes returns to 0 once idle.
void testSingleBudgetOverdrawRefusalAndClockReopen() {
  PageSizedSpillFixture fixture(64);
  // 32 slots/day => burst = 8 slots.
  fixture.budget->setWriteBudget(32 * kHostPageBytes);

  // Drain 7 slots via prior Cache draws so remaining balance = +1 slot before Request 1 starts.
  const std::vector<std::byte> page(kHostPageBytes, std::byte{0x11});
  for (int i = 0; i < 7; ++i) {
    auto slot = fixture.slotFile->acquire();
    require(slot && fixture.slotFile->write(slot, {page}, {})->wait(), "initial budget drain write failed");
  }
  require(fixture.budget->writeBudgetBytes() == static_cast<int64_t>(kHostPageBytes) &&
              fixture.cache.spillGate() == SpillGate::Open,
          "expected +1 slot balance and open SpillGate before Request 1");

  // Keep engine WriteClass::Spill writes enabled (no bypassing Cache!) and submit Request 1:
  // 5 prompt pages + 127 output tokens => 9 projected pages committed, 5 prompt pages demoted immediately
  // through Cache::writeThrough -> RealSlotFileTier::demote(WriteClass::Spill) -> SlotFile::write.
  fixture.tier.allowSpillWrites = true;
  fixture.engine.submit(PageSizedSpillFixture::prompt(1, 1, 5, 127, 1e9));
  fixture.runUntil(
      [&] {
        return fixture.events.outputs.contains(1) && fixture.tier.spillWritesStarted >= 3 &&
               !fixture.budget->admits();
      },
      "engine WriteClass::Spill demotions did not drive shared DiskBudget negative during active Request 1");

  // Verify real engine Spill demotions crossed zero balance and continued while real commitments remain held.
  const uint64_t heldCommitted = fixture.budget->committedBytes();
  require(fixture.tier.spillWritesStarted >= 3 && heldCommitted >= kHostPageBytes &&
              heldCommitted <= 8 * kHostPageBytes && !fixture.budget->admits() &&
              fixture.cache.spillGate() == SpillGate::WriteBudget,
          "engine Spill demotions did not leave negative balance with active held commitments and closed SpillGate");

  // While Request 1 is active and holds real engine commitments on negative balance, Request 2 is refused with kv_write_budget.
  const std::optional<double> admitAt = fixture.budget->admitsSpillAt(heldCommitted);
  require(admitAt.has_value() && *admitAt > fixture.now,
          "negative shared DiskBudget did not compute future admitsSpillAt");
  const double refusalNow = fixture.now;
  fixture.engine.submit(PageSizedSpillFixture::prompt(2, 2, 1, 31, refusalNow + 10'000.0));
  fixture.runUntil([&] { return fixture.events.failedCount == 1; },
                   "new spilling start was not refused on negative shared DiskBudget");
  require(fixture.events.failures == std::vector<std::string>{"kv_write_budget"} &&
              fixture.events.failureDetails.front().second &&
              fixture.engine.snapshot().spill.refusedWriteBudget == 1,
          "new spilling refusal did not report retryable kv_write_budget");
  const uint32_t retryAfter = fixture.events.retryAfters.front();
  const double expectedSeconds = (*admitAt - refusalNow) / 1000.0;
  require(retryAfter > 0 && std::abs(static_cast<double>(retryAfter) - expectedSeconds) <= 5.0,
          "Retry-After did not match admitsSpillAt on shared negative DiskBudget");

  // Verify real engine commitment is still held and test exact clock-driven reopening boundary.
  const uint64_t currentCommitted = fixture.budget->committedBytes();
  require(currentCommitted >= kHostPageBytes, "active request released commitment before clock boundary test");
  const double exactReopenMs = *fixture.budget->admitsSpillAt(currentCommitted);
  fixture.now = exactReopenMs - 2000.0;
  require(fixture.cache.spillGate() == SpillGate::WriteBudget,
          "SpillGate reopened before balance refilled above outstandingBytes");

  // Advance clock past exactReopenMs without cancelling Request 1: clock refill alone reopens SpillGate.
  fixture.now = exactReopenMs + 2000.0;
  require(fixture.budget->committedBytes() == currentCommitted && fixture.cache.spillGate() == SpillGate::Open,
          "SpillGate did not reopen purely from clock refill while active engine commitment remained held");

  fixture.engine.submit(PageSizedSpillFixture::prompt(3, 3, 1, 15, fixture.now + 10'000.0));
  fixture.runUntil([&] { return fixture.events.outputs.contains(3); },
                   "Request 3 was not admitted after clock-driven reopen while Request 1 remained active");

  // Clean up both active requests and assert committedBytes drains cleanly to 0 (zero double-return or leak).
  fixture.engine.cancel(1, fixture.now);
  fixture.engine.cancel(3, fixture.now);
  fixture.runUntil([&] { return splash::test::idle(fixture.engine); }, "engine did not drain to idle");
  require(fixture.budget->committedBytes() == 0 && fixture.tier.spillWritesStarted >= 3,
          "engine did not cleanly return committedBytes to 0 once idle");
}

// Verifies SlotFile and Engine enforce maxDiskBytes disk-quota exhaustion cleanly without leaking or corrupting slots.
void testDiskQuotaExhaustionRefusal() {
  PageSizedSpillFixture fixture(3);
  // Direct SlotFile quota check: 3 slots succeed, 4th returns nullptr.
  std::vector<std::shared_ptr<SlotFile::Slot>> held;
  for (int i = 0; i < 3; ++i) {
    held.push_back(fixture.slotFile->acquire());
    require(held.back() != nullptr, "SlotFile refused slot within quota");
  }
  require(fixture.slotFile->acquire() == nullptr && fixture.budget->usedBytes() == 3 * kHostPageBytes,
          "SlotFile exceeded maxDiskBytes quota");
  held.clear();
  require(fixture.budget->usedBytes() == 0, "released slots did not return quota");

  // Engine disk-quota refusal: prompt needs 5 pages (> 3-slot maxDiskBytes quota) => KvDiskQuota refusal.
  fixture.engine.submit(PageSizedSpillFixture::prompt(10, 7, 5, 1, 10'000.0));
  fixture.runUntil([&] { return fixture.events.failedCount == 1; },
                   "request exceeding maxDiskBytes quota was not refused");
  require(fixture.events.failures == std::vector<std::string>{"kv_disk_quota"} &&
              fixture.engine.snapshot().spill.refusedQuota == 1 &&
              fixture.events.capacities.front().limit == CapacityLimit::DiskQuota &&
              fixture.budget->committedBytes() == 0 && fixture.budget->usedBytes() == 0,
          "disk quota exhaustion did not fail cleanly with kv_disk_quota and zero leaked quota");
}

// Verifies mid-slot ENOSPC/EDQUOT faults on targeted payload writes: baseline label is synced first,
// on-disk records are inspected BEFORE retry to prove zero premature publication, and recovery succeeds.
void testMidSlotEnospcAndEdquotFaults() {
  constexpr uint64_t kSlot = 2 * kMiB;
  const std::vector<std::byte> firstPayload = patterned(kSlot, 11);
  const std::vector<std::byte> failingPayload = patterned(kSlot, 22);
  const std::vector<std::byte> retryPayload = patterned(kSlot, 33);
  const AlignedBuffer readBuf(kSlot);

  for (const int injectedErrno : {ENOSPC, EDQUOT}) {
    TempDirectory dir;
    {
      FaultResetGuard reset;
      auto budget = std::make_shared<DiskBudget>(4 * kSlot);
      SlotFile file(kSlot, budget, dir.persistence("enospc"));
      file.finishAdoption();

      auto good = file.acquire();
      require(file.write(good, {firstPayload}, {})->wait(), "initial baseline slot write failed");
      file.label(good, labelOf(1));
      // Flush baseline label write to disk BEFORE arming payload fault injection so no async label consumes the fault.
      require(file.synchronize()->wait(), "baseline label synchronize failed");

      auto doomed = file.acquire();
      // Target only >= 1 MiB payload chunk writes; let chunk 0 succeed and fail chunk 1 with ENOSPC/EDQUOT.
      pwriteMinBytes.store(kMiB, std::memory_order_relaxed);
      pwriteFailErrno.store(injectedErrno, std::memory_order_relaxed);
      pwriteSkipCalls.store(1, std::memory_order_relaxed);
      pwriteMode.store(static_cast<int>(PwriteFaultMode::FailAfterCalls), std::memory_order_relaxed);
      const bool ok = file.write(doomed, {failingPayload}, {})->wait();
      pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
      pwriteMinBytes.store(0, std::memory_order_relaxed);

      // Queue label behind failed write and synchronize BEFORE any retry; verify on-disk record 1 stays absent/zero.
      file.label(doomed, labelOf(2));
      require(file.synchronize()->wait(), "sync after failed write and queued label failed");
      require(!ok && budget->fullReported() && budget->takeFullReport() && !budget->fullReported(),
              "mid-slot ENOSPC/EDQUOT did not fail the write and set fullReported once");
      require(file.writable() && !budget->writesStopped(),
              "transient ENOSPC/EDQUOT permanently disabled SlotFile writes");

      // Inspect sidecar record 1 on disk BEFORE retry: must be unwritten (empty past EOF or all zeros).
      const std::vector<std::byte> slot1Record = readFileSlice(dir.records(), 4096 + 64, 64);
      require(std::ranges::all_of(slot1Record, [](std::byte b) { return b == std::byte{0}; }),
              "failed ENOSPC/EDQUOT slot published a non-zero sidecar record before retry");

      std::vector<std::byte> out(kSlot);
      require(!file.read(doomed, {out}, {})->wait() && !file.readAt(*doomed, 0, kHostPageBytes, readBuf.span()),
              "slot failed mid-write with ENOSPC/EDQUOT was readable");
      require(file.read(good, {out}, {})->wait() && out == firstPayload,
              "previously landed slot was corrupted after ENOSPC/EDQUOT");

      // Retry after volume space recovers must succeed cleanly.
      require(file.write(doomed, {retryPayload}, {})->wait() && file.read(doomed, {out}, {})->wait() &&
                  out == retryPayload,
              "retry write after transient ENOSPC/EDQUOT did not land cleanly");
      file.label(doomed, labelOf(3));
      require(file.synchronize()->wait(), "sync failed after ENOSPC/EDQUOT recovery");
      file.seal();
    }
    SlotFile reopened(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("enospc"));
    require(reopened.records().size() == 2 && reopened.records()[0].label == labelOf(1) &&
                reopened.records()[1].label == labelOf(3),
            "reopened persistent file after ENOSPC/EDQUOT did not preserve exactly the landed records");
  }
}

// Verifies recoverable short pwrite counts loop cleanly, while short write + EOF/EIO stops writes without exposing partial data.
void testPartialWritesRecoverableAndFatal() {
  constexpr uint64_t kSlot = 2 * kMiB;
  const std::vector<std::byte> baseline = patterned(kSlot, 41);
  const std::vector<std::byte> recovered = patterned(kSlot, 42);
  const std::vector<std::byte> broken = patterned(kSlot, 43);
  const AlignedBuffer readBuf(kSlot);

  // Case A: recoverable short positive pwrite returns (capped at 64 KiB per syscall).
  {
    FaultResetGuard reset;
    auto budget = std::make_shared<DiskBudget>(2 * kSlot);
    SlotFile file(kSlot, budget);
    auto slot = file.acquire();
    pwriteMinBytes.store(kHostPageBytes, std::memory_order_relaxed);
    pwriteShortBytes.store(64 * 1024, std::memory_order_relaxed);
    pwriteMode.store(static_cast<int>(PwriteFaultMode::CapShortWrites), std::memory_order_relaxed);
    const bool landed = file.write(slot, {recovered}, {})->wait();
    pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
    pwriteMinBytes.store(0, std::memory_order_relaxed);
    std::vector<std::byte> out(kSlot);
    require(landed && file.writable() && file.read(slot, {out}, {})->wait() && out == recovered,
            "SlotFile did not recover transparently from short positive pwrite returns");
  }

  // Case B: short positive write followed by 0 (EOF -> EIO) or -1 (EIO) fails closed and publishes nothing.
  for (const PwriteFaultMode mode : {PwriteFaultMode::ShortThenZero, PwriteFaultMode::ShortThenErrno}) {
    TempDirectory dir;
    {
      FaultResetGuard reset;
      auto budget = std::make_shared<DiskBudget>(4 * kSlot);
      SlotFile file(kSlot, budget, dir.persistence("partial"));
      file.finishAdoption();

      auto good = file.acquire();
      require(file.write(good, {baseline}, {})->wait(), "baseline write before partial-write fault failed");
      file.label(good, labelOf(10));
      require(file.synchronize()->wait(), "baseline sync failed");

      auto bad = file.acquire();
      const uint64_t writtenBefore = budget->writtenBytes();
      pwriteMinBytes.store(kHostPageBytes, std::memory_order_relaxed);
      pwriteShortBytes.store(8192, std::memory_order_relaxed);
      pwriteShortStage.store(0, std::memory_order_relaxed);
      pwriteFailErrno.store(EIO, std::memory_order_relaxed);
      pwriteMode.store(static_cast<int>(mode), std::memory_order_relaxed);
      bool ok = false;
      const std::string log = capturedStderr([&] { ok = file.write(bad, {broken}, {})->wait(); });
      pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
      pwriteMinBytes.store(0, std::memory_order_relaxed);

      file.label(bad, labelOf(11));
      require(file.synchronize()->wait(), "sync after fatal partial write failed");
      require(!ok && !file.writable() && budget->writesStopped() && !budget->fullReported(),
              "fatal partial write did not disable writes without misreporting full volume");
      require(budget->writtenBytes() == writtenBefore + 8192,
              "partial write byte counter did not record exact partial bytes transferred");
      require(log.find("takes no more writes") != std::string::npos,
              "fatal partial write did not emit log diagnostic");

      std::vector<std::byte> out(kSlot);
      require(!file.read(bad, {out}, {})->wait() && !file.readAt(*bad, 0, kHostPageBytes, readBuf.span()),
              "partially written failed slot was readable");
      require(file.write(bad, {broken}, {}) == nullptr, "closed SlotFile accepted a further write");
      require(file.read(good, {out}, {})->wait() && out == baseline,
              "previously landed slot became unreadable after fatal partial write");
      file.seal();
    }
    SlotFile reopened(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("partial"));
    require(reopened.records().size() == 1 && reopened.records()[0].label == labelOf(10),
            "failed partial-write slot leaked a persistent record on reopen");
  }
}

// Verifies corrupt CRC-32C payload segments, damaged sidecar records, and damaged sidecar headers fail closed.
void testCorruptCrcAndSidecarRejection() {
  const std::vector<uint64_t> segments{20480, 2304, 2304, 2304, 2304};
  constexpr uint64_t kPayload = 20480 + 4 * 2304;
  constexpr uint64_t kSlot = SlotFile::slotBytesFor(kPayload);
  const SlotFile::Options options{.segments = segments};
  const std::vector<std::byte> p0 = patterned(kPayload, 101);
  const std::vector<std::byte> p1 = patterned(kPayload, 102);
  const std::vector<std::byte> p2 = patterned(kPayload, 103);
  const AlignedBuffer readBuf(kSlot);

  const auto writeThree = [&](const TempDirectory &dir) {
    SlotFile file(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("crc"), options);
    file.finishAdoption();
    const std::vector<std::pair<const std::vector<std::byte> *, uint64_t>> items{{&p0, 1}, {&p1, 2}, {&p2, 3}};
    std::vector<std::shared_ptr<SlotFile::Slot>> held;
    for (const auto &[payload, id] : items) {
      held.push_back(file.acquire());
      require(file.write(held.back(), {*payload}, {})->wait(), "segmented write failed");
      file.label(held.back(), labelOf(id));
    }
    require(file.synchronize()->wait(), "segmented sync failed");
    file.seal();
  };

  // 1. Corrupt 1 bit inside segment 2 (record 1) of slot 1: only reads touching that segment fail.
  {
    TempDirectory dir;
    writeThree(dir);
    flipByte(dir.slots(), static_cast<off_t>(kSlot + 20480 + 2304 + 17));
    SlotFile file(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("crc"), options);
    require(file.records().size() == 3, "expected 3 records before payload CRC check");
    auto s0 = file.adopt(file.records()[0]);
    auto s1 = file.adopt(file.records()[1]);
    auto s2 = file.adopt(file.records()[2]);
    file.finishAdoption();

    const std::string log = capturedStderr([&] {
      require(file.readAt(*s1, 0, 20480, readBuf.span()).has_value(), "intact segment 0 failed");
      require(file.readAt(*s1, 20480, 2304, readBuf.span()).has_value(), "intact segment 1 failed");
      require(!file.readAt(*s1, 20480 + 2304, 2304, readBuf.span()).has_value(),
              "corrupted segment 2 passed CRC-32C check");
      require(file.readAt(*s1, 20480 + 2 * 2304, 2304, readBuf.span()).has_value(), "intact segment 3 failed");
      std::vector<std::byte> whole(kPayload);
      require(!file.read(s1, {whole}, {})->wait(), "whole read of slot with corrupted segment passed");
      require(file.read(s0, {whole}, {})->wait() && whole == p0, "intact sibling slot 0 failed");
      require(file.read(s2, {whole}, {})->wait() && whole == p2, "intact sibling slot 2 failed");
    });
    require(log.find("fails its checksum") != std::string::npos, "segment CRC failure was not logged");
  }

  // 2. Corrupt 1 bit inside sidecar record 1 (past the 4096 B header; each 5-segment record is 64 B aligned).
  {
    TempDirectory dir;
    writeThree(dir);
    flipByte(dir.records(), 4096 + 64 + 8);
    SlotFile file(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("crc"), options);
    require(file.records().size() == 2 && file.records()[0].label == labelOf(1) &&
                file.records()[1].label == labelOf(3),
            "damaged sidecar record was not rejected cleanly while preserving intact siblings");
  }

  // 3. Corrupt 1 bit inside sidecar header: entire file resets cleanly with 0 adopted records.
  {
    TempDirectory dir;
    writeThree(dir);
    flipByte(dir.records(), 10);
    SlotFile file(kSlot, std::make_shared<DiskBudget>(4 * kSlot), dir.persistence("crc"), options);
    require(file.records().empty() && sizeOf(dir.slots()) == 0,
            "damaged sidecar header did not fail closed and reset the slot file");
  }
}

} // namespace

int main() {
  try {
    testDefaultUnlimitedBudgetAndSlidingWindowRate();
    testSingleBudgetOverdrawRefusalAndClockReopen();
    testDiskQuotaExhaustionRefusal();
    testMidSlotEnospcAndEdquotFaults();
    testPartialWritesRecoverableAndFatal();
    testCorruptCrcAndSidecarRejection();
  } catch (const std::exception &error) {
    std::cerr << "disk_budget_fault_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "disk_budget_fault_test: PASS\n";
  return 0;
}
