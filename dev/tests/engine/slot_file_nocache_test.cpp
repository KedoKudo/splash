#include "Checked.hpp"
#include "TestChecks.hpp"
#include "model/SlotFile.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <libproc.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// Interposes fcntl so the unit tests can verify F_NOCACHE calls and inject failures.
static std::atomic<int> failNoCacheErrno{0};
static std::atomic<uint64_t> noCacheCalls{0};
static std::atomic<int> lastNoCacheFd{-1};
static std::atomic<int> lastNoCacheValue{-1};

extern "C" int fcntl(int descriptor, int command, ...) {
  using Control = int (*)(int, int, ...);
  static const auto next = reinterpret_cast<Control>(::dlsym(RTLD_NEXT, "fcntl"));

  // Inspect command before extracting variadic arguments to match macOS ARM64 ABI without UB.
  switch (command) {
  case F_GETFD:
  case F_GETFL:
  case F_GETOWN:
  case F_FULLFSYNC:
  case F_BARRIERFSYNC:
    return next(descriptor, command);

  case F_NOCACHE: {
    va_list arguments;
    va_start(arguments, command);
    const int flag = va_arg(arguments, int);
    va_end(arguments);
    noCacheCalls.fetch_add(1, std::memory_order_relaxed);
    lastNoCacheFd.store(descriptor, std::memory_order_relaxed);
    lastNoCacheValue.store(flag, std::memory_order_relaxed);
    if (const int error = failNoCacheErrno.load(std::memory_order_relaxed)) {
      errno = error;
      return -1;
    }
    return next(descriptor, command, flag);
  }

  case F_DUPFD:
  case F_DUPFD_CLOEXEC:
  case F_SETFD:
  case F_SETFL:
  case F_SETOWN:
  case F_RDAHEAD:
  case F_GLOBAL_NOCACHE:
  case F_SINGLE_WRITER: {
    va_list arguments;
    va_start(arguments, command);
    const int value = va_arg(arguments, int);
    va_end(arguments);
    return next(descriptor, command, value);
  }

  default: {
    va_list arguments;
    va_start(arguments, command);
    void *const pointer = va_arg(arguments, void *);
    va_end(arguments);
    return next(descriptor, command, pointer);
  }
  }
}

using splash::kHostPageBytes;
using splash::kSlotReadAlignmentBytes;
using splash::model::DiskBudget;
using splash::model::SlotFile;
using splash::test::require;

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kGiB = uint64_t{1} << 30;

class TempDirectory final {
public:
  TempDirectory() {
    std::string pattern = (std::filesystem::temp_directory_path() / "splash-nocache-test-XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "could not create temporary test directory");
    path_ = pattern;
  }
  ~TempDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  TempDirectory(const TempDirectory &) = delete;
  TempDirectory &operator=(const TempDirectory &) = delete;

  [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }
  [[nodiscard]] SlotFile::Persistence persistence(std::string_view tag = "nocache") const {
    return {.slots = path_ / "slots.bin",
            .records = path_ / "records.bin",
            .tag = {reinterpret_cast<const std::byte *>(tag.data()),
                    reinterpret_cast<const std::byte *>(tag.data()) + tag.size()},
            .labelBytes = sizeof(uint64_t)};
  }

private:
  std::filesystem::path path_;
};

// Scans a bounded fd window to detect descriptor leaks and inspect FD_CLOEXEC flags.
std::set<int> openDescriptors() {
  std::set<int> result;
  for (int fd = 3; fd < 512; ++fd) {
    if (::fcntl(fd, F_GETFD) >= 0)
      result.insert(fd);
  }
  return result;
}

bool hasCloseOnExec(int fd) {
  const int flags = ::fcntl(fd, F_GETFD);
  return flags >= 0 && (flags & FD_CLOEXEC) != 0;
}

// Verifies that temporary and persistent SlotFiles invoke F_NOCACHE=1, propagate EIO/EINVAL failures,
// and leak zero descriptors on failure.
void testNoCacheInvocationAndFaultInjection() {
  constexpr uint64_t slotBytes = kHostPageBytes;
  {
    const std::set<int> before = openDescriptors();
    noCacheCalls.store(0);
    lastNoCacheFd.store(-1);
    lastNoCacheValue.store(-1);
    auto budget = std::make_shared<DiskBudget>(2 * slotBytes);
    SlotFile temp(slotBytes, budget);
    require(noCacheCalls.load() == 1 && lastNoCacheValue.load() == 1 && lastNoCacheFd.load() >= 0,
            "temporary SlotFile did not invoke fcntl(F_NOCACHE, 1)");
    const std::set<int> during = openDescriptors();
    bool sawNew = false;
    for (const int fd : during) {
      if (!before.contains(fd)) {
        sawNew = true;
        require(hasCloseOnExec(fd), "temporary SlotFile opened a descriptor without O_CLOEXEC");
      }
    }
    require(sawNew, "temporary SlotFile did not hold an open descriptor");
  }
  {
    TempDirectory dir;
    const std::set<int> before = openDescriptors();
    noCacheCalls.store(0);
    lastNoCacheFd.store(-1);
    lastNoCacheValue.store(-1);
    auto budget = std::make_shared<DiskBudget>(2 * slotBytes);
    SlotFile persistent(slotBytes, budget, dir.persistence());
    persistent.finishAdoption();
    require(noCacheCalls.load() == 1 && lastNoCacheValue.load() == 1 && lastNoCacheFd.load() >= 0,
            "persistent SlotFile did not invoke fcntl(F_NOCACHE, 1)");
    const std::set<int> during = openDescriptors();
    uint32_t opened = 0;
    for (const int fd : during) {
      if (!before.contains(fd)) {
        ++opened;
        require(hasCloseOnExec(fd), "persistent SlotFile opened a descriptor without O_CLOEXEC");
      }
    }
    require(opened >= 2, "persistent SlotFile did not hold open slots and records descriptors");
  }
  for (const int injected : {EIO, EINVAL}) {
    const std::set<int> beforeTemp = openDescriptors();
    failNoCacheErrno.store(injected);
    bool caughtTemp = false;
    try {
      SlotFile temp(slotBytes, std::make_shared<DiskBudget>(2 * slotBytes));
    } catch (const std::system_error &error) {
      caughtTemp = error.code().value() == injected;
    }
    failNoCacheErrno.store(0);
    require(caughtTemp, "temporary SlotFile did not propagate F_NOCACHE failure errno");
    require(openDescriptors() == beforeTemp, "temporary SlotFile leaked a descriptor on F_NOCACHE failure");

    TempDirectory dir;
    const std::set<int> beforePers = openDescriptors();
    failNoCacheErrno.store(injected);
    bool caughtPers = false;
    try {
      SlotFile persistent(slotBytes, std::make_shared<DiskBudget>(2 * slotBytes), dir.persistence());
    } catch (const std::system_error &error) {
      caughtPers = error.code().value() == injected;
    }
    failNoCacheErrno.store(0);
    require(caughtPers, "persistent SlotFile did not propagate F_NOCACHE failure errno");
    require(openDescriptors() == beforePers, "persistent SlotFile leaked a descriptor on F_NOCACHE failure");
  }
}

// Verifies 0600 permissions on temporary (unlinked) and persistent files, st_nlink == 0 on temp,
// and O_NOFOLLOW symlink refusal on both slots and records paths.
void testPermissionsAndNoFollow() {
  constexpr uint64_t slotBytes = kHostPageBytes;
  // Unlinked temporary SlotFile: verify mode 0600 under umask(0) and st_nlink == 0 via fstat.
  {
    lastNoCacheFd.store(-1);
    const mode_t oldMask = ::umask(0);
    SlotFile temp(slotBytes, std::make_shared<DiskBudget>(2 * slotBytes));
    ::umask(oldMask);
    const int fd = lastNoCacheFd.load();
    require(fd >= 0, "temporary SlotFile descriptor was not captured");
    struct stat st {};
    require(::fstat(fd, &st) == 0, "fstat on temporary SlotFile descriptor failed");
    require((st.st_mode & 0777) == 0600, "temporary SlotFile permissions were not 0600");
    require(st.st_nlink == 0, "temporary SlotFile link count was not 0 after unlink");
  }
  {
    TempDirectory dir;
    const mode_t oldMask = ::umask(0);
    SlotFile persistent(slotBytes, std::make_shared<DiskBudget>(2 * slotBytes), dir.persistence());
    ::umask(oldMask);
    persistent.finishAdoption();
    for (const std::filesystem::path &file : {dir.path() / "slots.bin", dir.path() / "records.bin"}) {
      struct stat st {};
      require(::lstat(file.c_str(), &st) == 0, "persistent SlotFile output missing on disk");
      require((st.st_mode & 0777) == 0600, "persistent SlotFile permissions were not 0600");
    }
  }
  for (const bool symlinkRecords : {false, true}) {
    TempDirectory dir;
    const std::filesystem::path target = dir.path() / "target.txt";
    const int targetFd = ::open(target.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    require(targetFd >= 0, "could not create symlink target");
    const char sentinel[] = "untouched";
    require(::write(targetFd, sentinel, sizeof(sentinel) - 1) == static_cast<ssize_t>(sizeof(sentinel) - 1),
            "could not write symlink sentinel");
    ::close(targetFd);

    const std::filesystem::path linkPath = symlinkRecords ? (dir.path() / "records.bin") : (dir.path() / "slots.bin");
    require(::symlink(target.c_str(), linkPath.c_str()) == 0, "could not create symlink");

    bool refused = false;
    try {
      SlotFile persistent(slotBytes, std::make_shared<DiskBudget>(2 * slotBytes), dir.persistence());
    } catch (const std::system_error &error) {
      refused = error.code().value() == ELOOP;
    }
    require(refused, "persistent SlotFile did not refuse a symlink with ELOOP (O_NOFOLLOW)");

    struct stat st {};
    require(::stat(target.c_str(), &st) == 0 && st.st_size == static_cast<off_t>(sizeof(sentinel) - 1),
            "symlink target was modified despite O_NOFOLLOW refusal");
  }
}

// Verifies that temporary SlotFiles unlink splash-cache-* immediately and leave zero files after SIGKILL.
void testUnlinkedTempCleanupOnSigkill() {
  TempDirectory childTmp;
  int readyPipe[2]{-1, -1};
  require(::pipe(readyPipe) == 0, "could not create synchronization pipe");
  const pid_t child = ::fork();
  require(child >= 0, "could not fork cleanup child");
  if (child == 0) {
    ::close(readyPipe[0]);
    if (::setenv("TMPDIR", childTmp.path().c_str(), 1) != 0)
      _exit(2);
    try {
      constexpr uint64_t slotBytes = kMiB;
      auto budget = std::make_shared<DiskBudget>(4 * slotBytes);
      SlotFile file(slotBytes, budget);
      std::vector<std::byte> payload(slotBytes, std::byte{0x5a});
      std::vector<std::shared_ptr<SlotFile::Slot>> held;
      for (int i = 0; i < 4; ++i) {
        held.push_back(file.acquire());
        if (!held.back() || !file.write(held.back(), {payload}, {})->wait())
          _exit(3);
      }
      if (!std::filesystem::is_empty(childTmp.path()))
        _exit(4);
      const char ok = '1';
      if (::write(readyPipe[1], &ok, 1) != 1)
        _exit(5);
      ::close(readyPipe[1]);
      for (;;)
        ::pause();
    } catch (...) {
      _exit(6);
    }
  }
  ::close(readyPipe[1]);
  char signalByte = 0;
  const ssize_t readCount = ::read(readyPipe[0], &signalByte, 1);
  ::close(readyPipe[0]);
  require(readCount == 1 && signalByte == '1', "temporary SlotFile child failed before SIGKILL");
  require(std::filesystem::is_empty(childTmp.path()),
          "temporary SlotFile left a visible splash-cache-* entry while alive");
  require(::kill(child, SIGKILL) == 0, "could not send SIGKILL to child");
  int status = 0;
  require(::waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
          "child did not terminate with SIGKILL");
  require(std::filesystem::is_empty(childTmp.path()),
          "temporary SlotFile left files behind in TMPDIR after SIGKILL");
}

struct MemorySnapshot final {
  int64_t externalBytes = 0;
  uint64_t diskReadBytes = 0;
  uint64_t diskWrittenBytes = 0;
  uint64_t physFootprint = 0;
};

int64_t sampleVmStatExternalBytes() {
  // Spawn /usr/bin/vm_stat so each sample gets a fresh kernel VM snapshot.
  FILE *pipe = ::popen("/usr/bin/vm_stat", "r");
  require(pipe != nullptr, "popen(/usr/bin/vm_stat) failed");
  uint64_t pageSize = kHostPageBytes;
  bool foundExternal = false;
  uint64_t externalPages = 0;
  char line[512];
  while (std::fgets(line, sizeof(line), pipe) != nullptr) {
    const std::string_view sv(line);
    if (const size_t pos = sv.find("page size of "); pos != std::string_view::npos) {
      pageSize = std::strtoull(line + pos + 13, nullptr, 10);
    } else if (sv.starts_with("File-backed pages:")) {
      const char *p = line + std::strlen("File-backed pages:");
      while (*p == ' ' || *p == '\t')
        ++p;
      externalPages = std::strtoull(p, nullptr, 10);
      foundExternal = true;
    }
  }
  const int status = ::pclose(pipe);
  require(status == 0 && foundExternal && pageSize > 0, "could not parse File-backed pages from /usr/bin/vm_stat");
  return static_cast<int64_t>(externalPages) * static_cast<int64_t>(pageSize);
}

MemorySnapshot sampleMemory() {
  MemorySnapshot snapshot;
  snapshot.externalBytes = sampleVmStatExternalBytes();

  rusage_info_v4 ri{};
  require(::proc_pid_rusage(::getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&ri)) == 0,
          "proc_pid_rusage(RUSAGE_INFO_V4) failed");
  snapshot.diskReadBytes = ri.ri_diskio_bytesread;
  snapshot.diskWrittenBytes = ri.ri_diskio_byteswritten;
  snapshot.physFootprint = ri.ri_phys_footprint;
  return snapshot;
}

// One-sided 95% Student-t critical value t_{0.95, df} for df in [1, 30].
double studentT95(size_t n) {
  static constexpr double kTable[] = {
      0.0,     6.31375, 2.91999, 2.35336, 2.13185, 2.01505, 1.94318, 1.89458, 1.85955, 1.83311, 1.81246,
      1.79588, 1.78229, 1.77093, 1.76131, 1.75305, 1.74588, 1.73961, 1.73406, 1.72913, 1.72472, 1.72074,
      1.71714, 1.71387, 1.71088, 1.70814, 1.70562, 1.70329, 1.70113, 1.69913, 1.69726};
  require(n >= 2, "need at least 2 trials for confidence interval");
  const size_t df = std::min<size_t>(n - 1, 30);
  return kTable[df];
}

struct PairedStats final {
  double mean = 0.0;
  double sd = 0.0;
  double upper95 = 0.0;
  double lower95 = 0.0;
};

PairedStats summarize(const std::vector<double> &values) {
  require(values.size() >= 2, "need at least 2 observations");
  double sum = 0.0;
  for (const double v : values)
    sum += v;
  const double mean = sum / static_cast<double>(values.size());
  double sq = 0.0;
  for (const double v : values) {
    const double diff = v - mean;
    sq += diff * diff;
  }
  const double sd = std::sqrt(sq / static_cast<double>(values.size() - 1));
  const double half = studentT95(values.size()) * sd / std::sqrt(static_cast<double>(values.size()));
  return {mean, sd, mean + half, mean - half};
}

class AlignedBuffer final {
public:
  explicit AlignedBuffer(size_t bytes) : bytes_(bytes) {
    void *ptr = nullptr;
    require(::posix_memalign(&ptr, kHostPageBytes, bytes) == 0 && ptr != nullptr, "aligned allocation failed");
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

void fillPattern(std::span<std::byte> buffer, uint32_t seed) {
  auto *words = reinterpret_cast<uint32_t *>(buffer.data());
  const size_t count = buffer.size() / sizeof(uint32_t);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    words[i] = state;
  }
}

struct RandomOp final {
  uint32_t slotIndex = 0;
  uint64_t offsetInSlot = 0;
};

// Shared exact I/O trace executed identically by F_NOCACHE=1 and F_NOCACHE=0 arms (both temp and persistent).
struct IoTrace final {
  uint64_t slotBytes = kMiB;
  uint32_t slotCount = 0;
  std::vector<RandomOp> randomReads;
};

IoTrace buildTrace(uint64_t totalBytes, uint32_t seed) {
  constexpr uint64_t kSlotBytes = kMiB;
  const uint32_t slotCount = static_cast<uint32_t>(totalBytes / kSlotBytes);
  require(slotCount > 0 && slotCount * kSlotBytes == totalBytes, "pass size must be a whole multiple of 1 MiB");
  IoTrace trace{.slotBytes = kSlotBytes, .slotCount = slotCount};
  trace.randomReads.reserve(128);
  uint32_t rng = seed * 2654435761u + 1u;
  for (uint32_t r = 0; r < 128; ++r) {
    rng = rng * 1664525u + 1013904223u;
    const uint32_t slot = rng % slotCount;
    const uint64_t offset = ((rng >> 8) % (kSlotBytes / kSlotReadAlignmentBytes)) * kSlotReadAlignmentBytes;
    trace.randomReads.push_back({slot, offset});
  }
  return trace;
}

struct PassMetrics final {
  int64_t deltaExternalBytes = 0;
  uint64_t deltaDiskWrittenBytes = 0;
  uint64_t deltaDiskReadBytes = 0;
  int64_t deltaFootprintBytes = 0;
  double elapsedMs = 0.0;
};

// Executes the exact trace (full sequential write + full sequential read + random 4 KiB reads) on SlotFile (F_NOCACHE=1).
PassMetrics runSlotFilePass(bool persistent, const IoTrace &trace, const AlignedBuffer &writeBuf,
                            const AlignedBuffer &readBuf) {
  const uint64_t totalBytes = uint64_t{trace.slotCount} * trace.slotBytes;
  std::unique_ptr<TempDirectory> dir;
  if (persistent)
    dir = std::make_unique<TempDirectory>();

  const auto start = std::chrono::steady_clock::now();
  const MemorySnapshot before = sampleMemory();

  auto budget = std::make_shared<DiskBudget>(totalBytes + trace.slotBytes);
  std::unique_ptr<SlotFile> file =
      persistent ? std::make_unique<SlotFile>(trace.slotBytes, budget, dir->persistence("ubc"))
                 : std::make_unique<SlotFile>(trace.slotBytes, budget);
  if (persistent)
    file->finishAdoption();

  std::vector<std::shared_ptr<SlotFile::Slot>> slots;
  slots.reserve(trace.slotCount);
  for (uint32_t i = 0; i < trace.slotCount; ++i) {
    auto slot = file->acquire();
    require(slot != nullptr, "SlotFile::acquire failed during UBC pass");
    require(file->write(slot, {writeBuf.span()}, {})->wait(), "SlotFile::write failed during UBC pass");
    slots.push_back(std::move(slot));
  }
  // Full sequential read coverage across every slot (100% of written bytes) plus matched random reads.
  for (uint32_t i = 0; i < trace.slotCount; ++i) {
    const auto bytes = file->readAt(*slots[i], 0, trace.slotBytes, readBuf.span());
    require(bytes && bytes->size() == trace.slotBytes, "sequential readAt failed during UBC pass");
  }
  for (const RandomOp &op : trace.randomReads) {
    const auto bytes = file->readAt(*slots[op.slotIndex], op.offsetInSlot, kSlotReadAlignmentBytes, readBuf.span());
    require(bytes && bytes->size() == kSlotReadAlignmentBytes, "random readAt failed during UBC pass");
  }

  const MemorySnapshot after = sampleMemory();
  const auto end = std::chrono::steady_clock::now();

  slots.clear();
  file.reset();
  dir.reset();

  return {.deltaExternalBytes = after.externalBytes - before.externalBytes,
          .deltaDiskWrittenBytes = after.diskWrittenBytes - before.diskWrittenBytes,
          .deltaDiskReadBytes = after.diskReadBytes - before.diskReadBytes,
          .deltaFootprintBytes =
              static_cast<int64_t>(after.physFootprint) - static_cast<int64_t>(before.physFootprint),
          .elapsedMs = std::chrono::duration<double, std::milli>(end - start).count()};
}

// Positive control: executes the IDENTICAL trace with F_NOCACHE=0 for either an unlinked temp file or a persistent file.
PassMetrics runCachedControlPass(bool persistent, const IoTrace &trace, const AlignedBuffer &writeBuf,
                                 const AlignedBuffer &readBuf) {
  TempDirectory dir;
  const std::filesystem::path path = dir.path() / (persistent ? "cached-pers.bin" : "cached-temp.bin");

  const auto start = std::chrono::steady_clock::now();
  const MemorySnapshot before = sampleMemory();

  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  require(fd >= 0, "could not open cached positive-control file");
  if (!persistent)
    require(::unlink(path.c_str()) == 0, "could not unlink cached temp positive-control file");
  require(::fcntl(fd, F_NOCACHE, 0) == 0, "could not clear F_NOCACHE on positive-control file");

  for (uint32_t i = 0; i < trace.slotCount; ++i) {
    const off_t offset = static_cast<off_t>(uint64_t{i} * trace.slotBytes);
    const ssize_t written = ::pwrite(fd, writeBuf.span().data(), trace.slotBytes, offset);
    require(written == static_cast<ssize_t>(trace.slotBytes), "positive-control pwrite failed");
  }
  for (uint32_t i = 0; i < trace.slotCount; ++i) {
    const off_t offset = static_cast<off_t>(uint64_t{i} * trace.slotBytes);
    const ssize_t got = ::pread(fd, readBuf.span().data(), trace.slotBytes, offset);
    require(got == static_cast<ssize_t>(trace.slotBytes), "positive-control sequential pread failed");
  }
  for (const RandomOp &op : trace.randomReads) {
    const off_t offset = static_cast<off_t>(uint64_t{op.slotIndex} * trace.slotBytes + op.offsetInSlot);
    const ssize_t got = ::pread(fd, readBuf.span().data(), kSlotReadAlignmentBytes, offset);
    require(got == static_cast<ssize_t>(kSlotReadAlignmentBytes), "positive-control random pread failed");
  }

  // Sample BEFORE closing and unlinking so UBC retains the cached file-backed pages.
  const MemorySnapshot after = sampleMemory();
  const auto end = std::chrono::steady_clock::now();

  ::close(fd);
  if (persistent)
    ::unlink(path.c_str());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  return {.deltaExternalBytes = after.externalBytes - before.externalBytes,
          .deltaDiskWrittenBytes = after.diskWrittenBytes - before.diskWrittenBytes,
          .deltaDiskReadBytes = after.diskReadBytes - before.diskReadBytes,
          .deltaFootprintBytes =
              static_cast<int64_t>(after.physFootprint) - static_cast<int64_t>(before.physFootprint),
          .elapsedMs = std::chrono::duration<double, std::milli>(end - start).count()};
}

PassMetrics runIdlePass(double matchedMs) {
  const auto start = std::chrono::steady_clock::now();
  const MemorySnapshot before = sampleMemory();
  const int waitMs = std::clamp(static_cast<int>(std::lround(matchedMs)), 10, 2000);
  std::this_thread::sleep_for(std::chrono::milliseconds(waitMs));
  const MemorySnapshot after = sampleMemory();
  const auto end = std::chrono::steady_clock::now();
  return {.deltaExternalBytes = after.externalBytes - before.externalBytes,
          .deltaDiskWrittenBytes = after.diskWrittenBytes - before.diskWrittenBytes,
          .deltaDiskReadBytes = after.diskReadBytes - before.diskReadBytes,
          .deltaFootprintBytes =
              static_cast<int64_t>(after.physFootprint) - static_cast<int64_t>(before.physFootprint),
          .elapsedMs = std::chrono::duration<double, std::milli>(end - start).count()};
}

// Matched one-sided excess-growth UBC test varying F_NOCACHE (1 vs 0) across identical write+read traces.
void testOneSidedExcessGrowthUbc(bool full1GiB) {
  const uint32_t trials = full1GiB ? 10u : 4u;
  const uint64_t passBytes = full1GiB ? kGiB : (32 * kMiB);
  const double maxExcessBytes = full1GiB ? static_cast<double>(32 * kMiB) : static_cast<double>(16 * kMiB);
  const double minPosControlBytes = full1GiB ? static_cast<double>(512 * kMiB) : static_cast<double>(16 * kMiB);

  AlignedBuffer writeBuf(kMiB);
  AlignedBuffer readBuf(kMiB);

  std::vector<double> diffNoCacheTemp;
  std::vector<double> diffNoCachePers;
  std::vector<double> diffCachedTemp;
  std::vector<double> diffCachedPers;
  diffNoCacheTemp.reserve(trials);
  diffNoCachePers.reserve(trials);
  diffCachedTemp.reserve(trials);
  diffCachedPers.reserve(trials);

  uint64_t totalNoCacheTempWr = 0;
  uint64_t totalNoCachePersWr = 0;
  uint64_t totalNoCacheTempRd = 0;
  uint64_t totalNoCachePersRd = 0;

  for (uint32_t trial = 0; trial < trials; ++trial) {
    fillPattern(writeBuf.span(), trial + 101u);
    const IoTrace trace = buildTrace(passBytes, trial + 1u);

    PassMetrics idle{};
    PassMetrics ncTemp{};
    PassMetrics ncPers{};
    PassMetrics cTemp{};
    PassMetrics cPers{};
    if (trial % 2 == 0) {
      ncTemp = runSlotFilePass(false, trace, writeBuf, readBuf);
      idle = runIdlePass(ncTemp.elapsedMs);
      ncPers = runSlotFilePass(true, trace, writeBuf, readBuf);
      cTemp = runCachedControlPass(false, trace, writeBuf, readBuf);
      cPers = runCachedControlPass(true, trace, writeBuf, readBuf);
    } else {
      cPers = runCachedControlPass(true, trace, writeBuf, readBuf);
      cTemp = runCachedControlPass(false, trace, writeBuf, readBuf);
      ncPers = runSlotFilePass(true, trace, writeBuf, readBuf);
      idle = runIdlePass(ncPers.elapsedMs);
      ncTemp = runSlotFilePass(false, trace, writeBuf, readBuf);
    }

    diffNoCacheTemp.push_back(static_cast<double>(ncTemp.deltaExternalBytes - idle.deltaExternalBytes));
    diffNoCachePers.push_back(static_cast<double>(ncPers.deltaExternalBytes - idle.deltaExternalBytes));
    diffCachedTemp.push_back(static_cast<double>(cTemp.deltaExternalBytes - idle.deltaExternalBytes));
    diffCachedPers.push_back(static_cast<double>(cPers.deltaExternalBytes - idle.deltaExternalBytes));

    totalNoCacheTempWr += ncTemp.deltaDiskWrittenBytes;
    totalNoCachePersWr += ncPers.deltaDiskWrittenBytes;
    totalNoCacheTempRd += ncTemp.deltaDiskReadBytes;
    totalNoCachePersRd += ncPers.deltaDiskReadBytes;

    if (full1GiB) {
      std::cout << std::fixed << std::setprecision(2) << "trial " << (trial + 1) << "/" << trials
                << ": nc_temp=" << (diffNoCacheTemp.back() / kMiB) << " MiB"
                << " nc_pers=" << (diffNoCachePers.back() / kMiB) << " MiB"
                << " pos_temp=" << (diffCachedTemp.back() / kMiB) << " MiB"
                << " pos_pers=" << (diffCachedPers.back() / kMiB) << " MiB"
                << " idle=" << (static_cast<double>(idle.deltaExternalBytes) / kMiB) << " MiB"
                << " (" << static_cast<int>(idle.elapsedMs) << " ms)\n";
    }
  }

  const PairedStats ncTempStats = summarize(diffNoCacheTemp);
  const PairedStats ncPersStats = summarize(diffNoCachePers);
  const PairedStats cTempStats = summarize(diffCachedTemp);
  const PairedStats cPersStats = summarize(diffCachedPers);

  std::cout << std::fixed << std::setprecision(2) << "UBC matched-trace one-sided excess-growth (" << trials
            << " x " << (passBytes / kMiB) << " MiB write + " << (passBytes / kMiB) << " MiB read):\n"
            << "  F_NOCACHE=1 temp      : mean=" << (ncTempStats.mean / kMiB)
            << " MiB, sd=" << (ncTempStats.sd / kMiB) << " MiB, upper_95=" << (ncTempStats.upper95 / kMiB)
            << " MiB (bound <= " << (maxExcessBytes / kMiB) << " MiB)\n"
            << "  F_NOCACHE=1 persistent: mean=" << (ncPersStats.mean / kMiB)
            << " MiB, sd=" << (ncPersStats.sd / kMiB) << " MiB, upper_95=" << (ncPersStats.upper95 / kMiB)
            << " MiB (bound <= " << (maxExcessBytes / kMiB) << " MiB)\n"
            << "  F_NOCACHE=0 temp ctrl : mean=" << (cTempStats.mean / kMiB)
            << " MiB, sd=" << (cTempStats.sd / kMiB) << " MiB, lower_95=" << (cTempStats.lower95 / kMiB)
            << " MiB (bound >= " << (minPosControlBytes / kMiB) << " MiB)\n"
            << "  F_NOCACHE=0 pers ctrl : mean=" << (cPersStats.mean / kMiB)
            << " MiB, sd=" << (cPersStats.sd / kMiB) << " MiB, lower_95=" << (cPersStats.lower95 / kMiB)
            << " MiB (bound >= " << (minPosControlBytes / kMiB) << " MiB)\n"
            << "  rusage diskio (temp/pers): wr=" << (static_cast<double>(totalNoCacheTempWr) / kMiB) << "/"
            << (static_cast<double>(totalNoCachePersWr) / kMiB)
            << " MiB, rd=" << (static_cast<double>(totalNoCacheTempRd) / kMiB) << "/"
            << (static_cast<double>(totalNoCachePersRd) / kMiB) << " MiB\n";

  require(ncTempStats.upper95 <= maxExcessBytes,
          "F_NOCACHE=1 temp SlotFile exceeded the one-sided 95% UBC excess-growth bound");
  require(ncPersStats.upper95 <= maxExcessBytes,
          "F_NOCACHE=1 persistent SlotFile exceeded the one-sided 95% UBC excess-growth bound");
  require(cTempStats.lower95 >= minPosControlBytes,
          "F_NOCACHE=0 temp positive control did not exhibit expected UBC page-cache growth");
  require(cPersStats.lower95 >= minPosControlBytes,
          "F_NOCACHE=0 persistent positive control did not exhibit expected UBC page-cache growth");
}

} // namespace

int main(int argc, char **argv) {
  bool full1GiB = false;
  bool skipUbc = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--full-1gib-ubc")
      full1GiB = true;
    else if (arg == "--unit-only")
      skipUbc = true;
    else {
      std::cerr << "usage: " << argv[0] << " [--full-1gib-ubc | --unit-only]\n";
      return 2;
    }
  }
  try {
    testNoCacheInvocationAndFaultInjection();
    testPermissionsAndNoFollow();
    testUnlinkedTempCleanupOnSigkill();
    if (!skipUbc)
      testOneSidedExcessGrowthUbc(full1GiB);
  } catch (const std::exception &error) {
    std::cerr << "slot_file_nocache_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "slot_file_nocache_test: PASS\n";
  return 0;
}
