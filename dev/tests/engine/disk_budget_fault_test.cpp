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
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Interposes pwrite so tests can inject mid-slot ENOSPC/EDQUOT, recoverable short writes, and fatal partial writes.
enum class PwriteFaultMode : int { None = 0, FailAfterCalls = 1, CapShortWrites = 2, ShortThenZero = 3, ShortThenErrno = 4 };

static std::atomic<int> pwriteMode{static_cast<int>(PwriteFaultMode::None)};
static std::atomic<int> pwriteFailErrno{0};
static std::atomic<int> pwriteSkipCalls{0};
static std::atomic<size_t> pwriteShortBytes{0};
static std::atomic<int> pwriteTargetFd{-1};
static std::atomic<int> pwriteShortStage{0};

extern "C" ssize_t pwrite(int descriptor, const void *data, size_t bytes, off_t offset) {
  using WriteFn = ssize_t (*)(int, const void *, size_t, off_t);
  static const auto next = reinterpret_cast<WriteFn>(::dlsym(RTLD_NEXT, "pwrite"));

  const int target = pwriteTargetFd.load(std::memory_order_relaxed);
  const auto mode = static_cast<PwriteFaultMode>(pwriteMode.load(std::memory_order_relaxed));
  if (mode == PwriteFaultMode::None || (target >= 0 && descriptor != target))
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
using splash::engine::KvCache;
using splash::engine::SpillGate;
using splash::model::DiskBudget;
using splash::model::SlotFile;
using splash::model::SlotRecord;
using splash::test::capturedStderr;
using splash::test::require;
using splash::test::Spilling;

namespace {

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

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr double kMinuteMs = 60'000.0;
constexpr double kHourMs = 60.0 * kMinuteMs;
constexpr double kDayMs = 24.0 * kHourMs;

class FaultResetGuard final {
public:
  ~FaultResetGuard() {
    pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
    pwriteFailErrno.store(0, std::memory_order_relaxed);
    pwriteSkipCalls.store(0, std::memory_order_relaxed);
    pwriteShortBytes.store(0, std::memory_order_relaxed);
    pwriteTargetFd.store(-1, std::memory_order_relaxed);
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

// Verifies that an already-admitted active WriteClass::Spill request continues writing past zero balance,
// while new spilling starts are refused with kv_write_budget + Retry-After until balance refills above outstandingBytes.
void testActiveSpillContinuationVsNewStartRefusal() {
  // Every request spills, none fits in memory alone.
  Spilling spill(64, true, 100'000, KvCache::pageTokens);
  // 1,600 bytes/day => 400 bytes burst (4 slots of 100 B each).
  spill.budget->setWriteBudget(1'600);

  // Request 1 commits 8 pages (800 B) and holds its writes until we drain the write budget.
  spill.allowSpillWrites(false);
  spill.engine.submit(Spilling::prompt(1, 1, 2, 191));
  spill.runUntil([&] { return spill.events.outputs.contains(1); }, "active spilling request did not start decoding");
  require(spill.committedSlots() == 8 && spill.cache.spillGate() == SpillGate::WriteBudget,
          "expected 8 committed slots to exceed initial 400 B burst and close SpillGate::WriteBudget");

  // Overdraw the write budget strictly below zero using real SlotFile writes against the shared DiskBudget.
  {
    auto extra = std::make_shared<DiskBudget>(16 * kHostPageBytes, [&] { return spill.now; });
    extra->setWriteBudget(4 * kHostPageBytes);
    SlotFile directFile(kHostPageBytes, extra);
    const std::vector<std::byte> page(kHostPageBytes, std::byte{0x11});
    // Burst is 1 page; writing 2 pages overdraws balance to -1 page.
    auto s1 = directFile.acquire();
    auto s2 = directFile.acquire();
    require(directFile.write(s1, {page}, {})->wait() && directFile.write(s2, {page}, {})->wait(),
            "overdrawing direct SlotFile writes failed");
    require(!extra->admits() && !extra->admitsSpill(0) && extra->admitsSpillAt(0).has_value() &&
                extra->admitsSpillAt(kHostPageBytes).has_value() &&
                *extra->admitsSpillAt(kHostPageBytes) > *extra->admitsSpillAt(0),
            "overdrawn budget did not compute monotonically increasing admitsSpillAt");
    // An already-committed draw still acquires its slot and writes even while balance < 0.
    require(extra->commit(kHostPageBytes, 0), "commitment failed within active limit");
    auto committedSlot = directFile.acquire(DiskBudget::Draw::Commitment);
    require(committedSlot && directFile.write(committedSlot, {page}, {})->wait(),
            "active committed Spill write failed while write budget was overdrawn");
  }

  // Request 2 tries to start spilling while Request 1 holds 800 B committed (> 400 B balance): refused with 503 kv_write_budget + Retry-After.
  spill.engine.submit(Spilling::prompt(2, 2, 1, 31));
  spill.runUntil([&] { return spill.events.failedCount == 1; }, "new spilling start was not refused under spent write budget");
  require(spill.events.failures == std::vector<std::string>{"kv_write_budget"} &&
              spill.events.failureDetails.front().second &&
              spill.events.retryAfters == std::vector<uint32_t>{21'600} &&
              spill.engine.snapshot().spill.refusedWriteBudget == 1,
          "new spilling refusal did not report retryable kv_write_budget with expected 21600s Retry-After");

  // Allow Request 1's already-admitted WriteClass::Spill writes to proceed and complete all output tokens.
  spill.allowSpillWrites(true);
  spill.runUntil([&] { return spill.events.completedCount == 1; },
                 "already-admitted spilling request did not complete its committed writes");
  require(spill.events.usage.at(1).second == 191 && spill.committedSlots() == 0,
          "already-admitted spilling request did not finish all 191 tokens or release its commitment");

  // Once the clock refills (and Request 1 released its commitment), Request 3 is admitted and completes.
  spill.now += kDayMs / 4.0 + 1000.0;
  require(spill.cache.spillGate() == SpillGate::Open, "SpillGate did not reopen after refill and commitment release");
  auto req3 = Spilling::prompt(3, 3, 1, 15);
  req3.deadlineMilliseconds = spill.now + 10'000.0;
  spill.engine.submit(std::move(req3));
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.usage.at(3).second == 15,
          "spilling start after refill did not complete");
}

// Verifies mid-slot ENOSPC and EDQUOT faults report volume-full without closing the file or publishing corrupt slots.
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

      auto doomed = file.acquire();
      // Let chunk 0 (1 MiB) succeed and fail chunk 1 (1 MiB) with ENOSPC/EDQUOT.
      pwriteFailErrno.store(injectedErrno, std::memory_order_relaxed);
      pwriteSkipCalls.store(1, std::memory_order_relaxed);
      pwriteMode.store(static_cast<int>(PwriteFaultMode::FailAfterCalls), std::memory_order_relaxed);
      const bool ok = file.write(doomed, {failingPayload}, {})->wait();
      pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);

      // Queue a label behind the failed write: SlotFile must refuse to publish a record for an unwritten slot.
      file.label(doomed, labelOf(2));
      require(!ok && budget->fullReported() && budget->takeFullReport() && !budget->fullReported(),
              "mid-slot ENOSPC/EDQUOT did not fail the write and set fullReported once");
      require(file.writable() && !budget->writesStopped(),
              "transient ENOSPC/EDQUOT permanently disabled SlotFile writes");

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
    // Reopen persistent file and confirm only valid landed labels exist (never label 2).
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
    pwriteShortBytes.store(64 * 1024, std::memory_order_relaxed);
    pwriteMode.store(static_cast<int>(PwriteFaultMode::CapShortWrites), std::memory_order_relaxed);
    const bool landed = file.write(slot, {recovered}, {})->wait();
    pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);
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
      pwriteShortBytes.store(8192, std::memory_order_relaxed);
      pwriteShortStage.store(0, std::memory_order_relaxed);
      pwriteFailErrno.store(EIO, std::memory_order_relaxed);
      pwriteMode.store(static_cast<int>(mode), std::memory_order_relaxed);
      bool ok = false;
      const std::string log = capturedStderr([&] { ok = file.write(bad, {broken}, {})->wait(); });
      pwriteMode.store(static_cast<int>(PwriteFaultMode::None), std::memory_order_relaxed);

      file.label(bad, labelOf(11));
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
      require(file.synchronize()->wait(), "sync failed after fatal partial write");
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
    // Record size for 5 segments + 8 B label: 16 (head) + 16 (4 extra CRCs) + 8 (label) + 4 (CRC) = 44 -> 64 B.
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
    testActiveSpillContinuationVsNewStartRefusal();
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
