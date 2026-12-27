// The KV tier over host-memory pages, for the sanitizers; kv_page_tier_test covers the GPU side.
#include "HostKvPages.hpp"
#include "TestChecks.hpp"
#include "engine/Cache.hpp"
#include "engine/DiskLabels.hpp"
#include "engine/KvPageTier.hpp"
#include "engine/KvPool.hpp"
#include "model/SlotFile.hpp"
#include "model/SsdReaders.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

using namespace splash;
using engine::KvTransfer;
using engine::WriteClass;
using model::DiskBudget;
using model::SlotFile;
using splash::test::require;

namespace {

using Tier = engine::BasicKvPageTier<test::HostKvPages>;

constexpr auto cached = DiskBudget::Draw::Cache;

// Each component's file has `slots` slots; together they share a budget of `slots` whole copies.
std::vector<std::shared_ptr<SlotFile>> slotFiles(const kv::SlotFormat &format, uint32_t slots,
                                                 std::shared_ptr<DiskBudget> &budget) {
  uint64_t copyBytes = 0;
  for (const kv::Component part : kv::kAllComponents)
    if (format.layout().components() & kv::componentBit(part))
      copyBytes += SlotFile::slotBytesFor(format.payloadBytes(part));
  budget = std::make_shared<DiskBudget>(slots * copyBytes);
  std::vector<std::shared_ptr<SlotFile>> files;
  for (const kv::Component part : kv::kAllComponents)
    if (format.layout().components() & kv::componentBit(part))
      files.push_back(std::make_shared<SlotFile>(SlotFile::slotBytesFor(format.payloadBytes(part)), budget,
                                                 SlotFile::Options{.segments = format.segments(part)}));
  return files;
}

// As the engine does.
void runUntilReady(Tier &tier, std::span<const std::unique_ptr<KvTransfer>> transfers) {
  tier.submitRestores();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  for (;;) {
    tier.poll();
    bool ready = true;
    for (const std::unique_ptr<KvTransfer> &transfer : transfers)
      ready = ready && transfer->ready();
    if (ready)
      return;
    if (std::chrono::steady_clock::now() > deadline)
      throw std::runtime_error("KV transfers did not complete");
    std::this_thread::yield();
  }
}

// Base page first.
std::vector<uint32_t> blockOf(const kv::Layout &layout, uint32_t block) {
  std::vector<uint32_t> pages(layout.blockPages());
  std::iota(pages.begin(), pages.end(), block * layout.blockPages());
  return pages;
}

// In its slot's order.
std::vector<std::byte> contentOf(const test::HostKvPages &pages, uint32_t block) {
  std::vector<std::byte> bytes;
  for (const std::span<std::byte> span : pages.blockSpans(blockOf(pages.layout(), block)))
    bytes.insert(bytes.end(), span.begin(), span.end());
  return bytes;
}

void fillBlock(test::HostKvPages &pages, uint32_t block, uint32_t seed) {
  for (const uint32_t page : blockOf(pages.layout(), block))
    pages.fill(page, seed + 7919 * page);
}

std::vector<std::byte> indexOf(const test::HostKvPages &pages, uint32_t page) {
  std::vector<std::byte> bytes;
  for (const std::span<std::byte> span : pages.indexSpans(page))
    bytes.insert(bytes.end(), span.begin(), span.end());
  return bytes;
}

void roundTrips(const std::shared_ptr<model::SsdReaders> &readers, kv::Layout layout) {
  constexpr uint32_t kPages = 48;
  test::HostKvPages pages(layout, (2 * kPages + 1) * layout.blockPages());
  const kv::SlotFormat format(layout);
  std::shared_ptr<DiskBudget> budget;
  Tier tier(pages, format, slotFiles(format, kPages + 1, budget), readers);
  const kv::Components all = layout.components();
  std::vector<std::shared_ptr<engine::KvDiskSlot>> slots;
  std::vector<std::unique_ptr<KvTransfer>> writes;
  for (uint32_t page = 0; page < kPages; ++page) {
    fillBlock(pages, page, page + 1);
    slots.push_back(tier.acquireSlot(all, cached, nullptr));
    writes.push_back(tier.demote(blockOf(layout, page), slots.back(), all, WriteClass::Reclaim, {}));
    require(writes.back() != nullptr, "a write within the tier's bound was refused");
  }
  runUntilReady(tier, writes);
  for (const std::unique_ptr<KvTransfer> &write : writes)
    require(write->finish(), "a write failed");

  std::atomic<uint32_t> wakes{0};
  std::vector<std::unique_ptr<KvTransfer>> restores;
  for (uint32_t page = 0; page < kPages; ++page) {
    if (layout.spillable() && page % 2)
      pages.setForm(kPages + page, kv::PageForm::Index);
    restores.push_back(
        tier.restore(slots[page], all, blockOf(layout, kPages + page), [&wakes] { wakes.fetch_add(1); }));
  }
  test::rejects([&] { static_cast<void>(tier.restore(tier.acquireSlot(all, cached, nullptr), all, blockOf(layout, 2 * kPages), {})); },
                "not as the tier's call needs", "a copy never written was restored");
  runUntilReady(tier, restores);
  for (uint32_t page = 0; page < kPages; ++page) {
    const uint32_t into = kPages + page;
    const bool index = pages.form(into) == kv::PageForm::Index;
    require(restores[page]->finish() &&
                (index ? indexOf(pages, into) == indexOf(pages, page) : contentOf(pages, into) == contentOf(pages, page)),
            "a block did not come back from its slot byte for byte");
  }
  require(wakes.load() == (layout.spillable() ? 2u : 1u), "a batch of restores did not wake the engine once");
  std::cout << "round trips " << kv::formatName(layout.format) << " slot format v" << format.version() << '\n';
}

// Each part comes back from its own file's record; a part whose record a crash lost leaves the other's alone. A record
// covers whole segments, so a restore's buffer holds the slot.
void adoptedCopiesRestore(const std::shared_ptr<model::SsdReaders> &readers, kv::Layout layout) {
  std::string name = (std::filesystem::temp_directory_path() / "splash-kv-tier-XXXXXX").string();
  require(::mkdtemp(name.data()) != nullptr, "temporary directory could not be made");
  const std::filesystem::path directory = name;
  const kv::SlotFormat format(layout);
  const kv::Components all = layout.components();
  const auto records = [&](size_t part) { return directory / ("records." + std::to_string(part)); };
  const auto open = [&] {
    const auto budget = std::make_shared<DiskBudget>(uint64_t{1} << 30);
    std::vector<std::shared_ptr<SlotFile>> files;
    for (const kv::Component part : kv::kAllComponents) {
      if (!(all & kv::componentBit(part)))
        continue;
      const size_t index = files.size();
      files.push_back(std::make_shared<SlotFile>(
          SlotFile::slotBytesFor(format.payloadBytes(part)), budget,
          SlotFile::Persistence{directory / ("slots." + std::to_string(index)), records(index), {std::byte{1}}, 8},
          SlotFile::Options{.segments = format.segments(part)}));
    }
    return files;
  };
  test::HostKvPages pages(layout, 2 * layout.blockPages());
  fillBlock(pages, 0, 7);
  {
    const std::vector<std::shared_ptr<SlotFile>> files = open();
    for (const auto &file : files)
      file->finishAdoption();
    Tier tier(pages, format, files, readers);
    const std::shared_ptr<engine::KvDiskSlot> slot = tier.acquireSlot(all, cached, nullptr);
    std::vector<std::unique_ptr<KvTransfer>> write;
    write.push_back(tier.demote(blockOf(layout, 0), slot, all, WriteClass::Reclaim, {}));
    tier.label(slot, all, std::vector<std::byte>(8, std::byte{2}));
    runUntilReady(tier, write);
    require(write.back()->finish() && slot->landed(all), "the block's copy was not written");
    for (const auto &file : files) {
      require(file->synchronize()->wait(), "a part's file was not synchronized");
      file->seal();
    }
  }
  {
    const std::vector<std::shared_ptr<SlotFile>> files = open();
    Tier tier(pages, format, files, readers);
    std::shared_ptr<engine::KvDiskSlot> slot;
    for (size_t index = 0; index < files.size(); ++index) {
      require(files[index]->records().size() == 1 &&
                  files[index]->records()[0].label == std::vector<std::byte>(8, std::byte{2}),
              "a part's record did not come back with the copy's label");
      slot = tier.adopt(files[index]->records()[0], kv::kAllComponents[index], slot);
    }
    for (const auto &file : files)
      file->finishAdoption();
    require(slot->landed(all), "a copy taken back has a part that did not land");
    std::vector<std::unique_ptr<KvTransfer>> restore;
    restore.push_back(tier.restore(slot, all, blockOf(layout, 1), {}));
    runUntilReady(tier, restore);
    require(restore.back()->finish() && contentOf(pages, 1) == contentOf(pages, 0),
            "the next process did not restore a block from its copy");
    for (const auto &file : files)
      file->seal();
  }
  if (all != kv::componentBit(kv::Component::Base)) {
    std::filesystem::remove(records(1));
    const std::vector<std::shared_ptr<SlotFile>> files = open();
    require(files[0]->records().size() == 1 && files[1]->records().empty(),
            "a part's record depends on the other part's file");
  }
  std::filesystem::remove_all(directory);
  std::cout << "adopted copies restore " << kv::formatName(layout.format) << '\n';
}

// Each part has its own file, bytes of the quota and presence. 5 windowed layers leave one slot of 3 pages unused.
void windowedCopiesAreTwoParts(const std::shared_ptr<model::SsdReaders> &readers, kv::Format kvFormat) {
  const kv::Layout layout{7, 2, 256, kvFormat, 0, false, 512, 0b1110110};
  const kv::SlotFormat format(layout);
  constexpr auto base = kv::componentBit(kv::Component::Base), window = kv::componentBit(kv::Component::Window);
  require(layout.pageSlots() == 2 && layout.windowUnitPages() == 3 && layout.components() == (base | window) &&
              format.payloadBytes(kv::Component::Base) == 2 * layout.bytesPerLayerPage() &&
              format.payloadBytes(kv::Component::Window) == 5 * layout.bytesPerLayerPage(),
          "a windowed block's parts do not hold their layers alone");
  double now = 0;
  const uint64_t baseBytes = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Base));
  const uint64_t windowBytes = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Window));
  const auto budget = std::make_shared<DiskBudget>(2 * (baseBytes + windowBytes), [&] { return now; });
  budget->setWriteBudget(uint64_t{1} << 40);
  const std::vector<std::shared_ptr<SlotFile>> files{std::make_shared<SlotFile>(baseBytes, budget),
                                                     std::make_shared<SlotFile>(windowBytes, budget)};
  test::HostKvPages pages(layout, 3 * layout.blockPages());
  fillBlock(pages, 0, 11);
  Tier tier(pages, format, files, readers);
  require(tier.slotBytes(base) == baseBytes && tier.slotBytes(window) == windowBytes &&
              tier.slotBytes(base | window) == baseBytes + windowBytes,
          "a copy's quota is not its parts'");
  const std::shared_ptr<engine::KvDiskSlot> copy = tier.acquireSlot(base | window, cached, nullptr);
  require(copy && copy->bytes(kv::Component::Base) == tier.slotBytes(base) &&
              copy->bytes(kv::Component::Window) == tier.slotBytes(window) &&
              budget->usedBytes() == copy->bytes() && copy->bytes() == tier.slotBytes(base | window) &&
              copy->presence(kv::Component::Window) == engine::KvDiskSlot::Presence::Writing,
          "a copy's parts did not each take their own quota");
  const int64_t before = budget->writeBudgetBytes();
  std::vector<std::unique_ptr<KvTransfer>> write;
  write.push_back(tier.demote(blockOf(layout, 0), copy, base | window, WriteClass::Reclaim, {}));
  require(before - budget->writeBudgetBytes() == static_cast<int64_t>(copy->bytes()),
          "a copy's write did not charge each part's bytes to the write budget");
  runUntilReady(tier, write);
  require(write.back()->finish() && copy->landed(base | window), "a copy's write did not land both parts");

  // A budget that holds one more base part but no window part takes neither.
  const std::shared_ptr<engine::KvDiskSlot> second = tier.acquireSlot(base | window, cached, nullptr);
  budget->setLimitBytes(budget->usedBytes() + tier.slotBytes(base));
  require(second && !tier.acquireSlot(base | window, cached, nullptr) &&
              budget->usedBytes() == copy->bytes() + second->bytes(),
          "a copy took a part without the other");

  // The base alone leaves the window unit as it was.
  std::vector<std::unique_ptr<KvTransfer>> restore;
  restore.push_back(tier.restore(copy, base, blockOf(layout, 1), {}));
  runUntilReady(tier, restore);
  const std::vector<uint32_t> source = blockOf(layout, 0), into = blockOf(layout, 1);
  require(restore.back()->finish() && std::ranges::equal(pages.page(into[0]), pages.page(source[0])) &&
              std::ranges::all_of(pages.page(into[1]), [](std::byte value) { return value == std::byte{0}; }),
          "a base restore did not read the base part alone");
  restore.push_back(tier.restore(copy, base | window, blockOf(layout, 2), {}));
  runUntilReady(tier, restore);
  require(restore.back()->finish() && contentOf(pages, 2) == contentOf(pages, 0),
          "a restore of both parts did not bring the block back");

  // A part given up returns its bytes, and the copy keeps the other.
  tier.giveUp(copy, window);
  require(copy->parts() == base && copy->landed(base) &&
              budget->usedBytes() == tier.slotBytes(base) + second->bytes(),
          "a window part given up did not return exactly its bytes");
  test::rejects([&] { tier.giveUp(copy, window); }, "lacks or writes", "a part was given up twice");
  std::cout << "windowed copies are two parts " << kv::formatName(kvFormat) << '\n';
}

// A part that fails fails its copy, and both parts' bytes stay counted while the copy is held. A file whose write
// failed takes no more, so the tier takes none.
void aPartThatFailsFailsItsCopy(const std::shared_ptr<model::SsdReaders> &readers, kv::Format kvFormat) {
  const kv::Layout layout{7, 2, 256, kvFormat, 0, false, 512, 0b1110110};
  const kv::SlotFormat format(layout);
  constexpr auto all = kv::componentBit(kv::Component::Base) | kv::componentBit(kv::Component::Window);
  const uint64_t baseBytes = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Base));
  const uint64_t windowBytes = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Window));
  test::HostKvPages pages(layout, 3 * layout.blockPages());
  fillBlock(pages, 0, 5);
  {
    double now = 0;
    const auto budget = std::make_shared<DiskBudget>(4 * (baseBytes + windowBytes), [&] { return now; });
    budget->setWriteBudget(uint64_t{1} << 40);
    const std::vector<std::shared_ptr<SlotFile>> files{std::make_shared<SlotFile>(baseBytes, budget),
                                                       std::make_shared<SlotFile>(windowBytes, budget)};
    Tier tier(pages, format, files, readers);
    std::vector<std::unique_ptr<KvTransfer>> writes;
    const std::shared_ptr<engine::KvDiskSlot> first = tier.acquireSlot(all, cached, nullptr);
    writes.push_back(tier.demote(blockOf(layout, 0), first, all, WriteClass::Reclaim, {}));
    runUntilReady(tier, writes);
    require(writes.back()->finish(), "the first copy was not written");
    // Each file is one slot long: the next base part ends at two base slots, the window part past them.
    rlimit original{};
    require(::getrlimit(RLIMIT_FSIZE, &original) == 0, "file limit unavailable");
    rlimit limited = original;
    limited.rlim_cur = 2 * baseBytes;
    std::shared_ptr<engine::KvDiskSlot> copy = tier.acquireSlot(all, cached, nullptr);
    const int64_t before = budget->writeBudgetBytes();
    require(::setrlimit(RLIMIT_FSIZE, &limited) == 0, "file limit could not be set");
    writes.push_back(tier.demote(blockOf(layout, 0), copy, all, WriteClass::Reclaim, {}));
    runUntilReady(tier, writes);
    require(::setrlimit(RLIMIT_FSIZE, &original) == 0, "file limit restore failed");
    require(!writes.back()->finish() && copy->landed(kv::componentBit(kv::Component::Base)) &&
                copy->presence(kv::Component::Window) == engine::KvDiskSlot::Presence::Writing &&
                before - budget->writeBudgetBytes() == static_cast<int64_t>(copy->bytes()) &&
                budget->usedBytes() == first->bytes() + copy->bytes(),
            "a write whose window part failed did not fail, or did not count both parts");
    copy.reset();
    require(budget->usedBytes() == first->bytes(), "a failed copy's parts did not return their bytes");
    require(files[0]->writable() && !files[1]->writable() && !tier.writable() &&
                !tier.canDemote(WriteClass::Reclaim) &&
                !tier.demote(blockOf(layout, 0), tier.acquireSlot(all, cached, nullptr), all, WriteClass::Reclaim, {}),
            "a tier whose window file stopped taking writes took one");
  }
  std::string name = (std::filesystem::temp_directory_path() / "splash-kv-tier-XXXXXX").string();
  require(::mkdtemp(name.data()) != nullptr, "temporary directory could not be made");
  const std::filesystem::path directory = name;
  const auto open = [&] {
    const auto budget = std::make_shared<DiskBudget>(uint64_t{1} << 30);
    std::vector<std::shared_ptr<SlotFile>> files;
    for (const kv::Component part : kv::kAllComponents) {
      const std::string index = std::to_string(static_cast<int>(part));
      files.push_back(std::make_shared<SlotFile>(
          SlotFile::slotBytesFor(format.payloadBytes(part)), budget,
          SlotFile::Persistence{directory / ("slots." + index), directory / ("records." + index), {std::byte{1}}, 8},
          SlotFile::Options{.segments = format.segments(part)}));
    }
    return files;
  };
  {
    const std::vector<std::shared_ptr<SlotFile>> files = open();
    for (const auto &file : files)
      file->finishAdoption();
    Tier tier(pages, format, files, readers);
    const std::shared_ptr<engine::KvDiskSlot> copy = tier.acquireSlot(all, cached, nullptr);
    std::vector<std::unique_ptr<KvTransfer>> write;
    write.push_back(tier.demote(blockOf(layout, 0), copy, all, WriteClass::Reclaim, {}));
    tier.label(copy, all, std::vector<std::byte>(8, std::byte{3}));
    runUntilReady(tier, write);
    require(write.back()->finish(), "the copy was not written");
    for (const auto &file : files) {
      require(file->synchronize()->wait(), "a part's file was not synchronized");
      file->seal();
    }
  }
  {
    std::fstream window(directory / "slots.1", std::ios::in | std::ios::out | std::ios::binary);
    window.seekp(100);
    window.put(static_cast<char>(0x5a));
  }
  {
    const std::vector<std::shared_ptr<SlotFile>> files = open();
    Tier tier(pages, format, files, readers);
    std::shared_ptr<engine::KvDiskSlot> copy;
    for (size_t index = 0; index < files.size(); ++index)
      copy = tier.adopt(files[index]->records().at(0), kv::kAllComponents[index], copy);
    for (const auto &file : files)
      file->finishAdoption();
    std::vector<std::unique_ptr<KvTransfer>> restore;
    restore.push_back(tier.restore(copy, kv::componentBit(kv::Component::Base), blockOf(layout, 1), {}));
    restore.push_back(tier.restore(copy, all, blockOf(layout, 2), {}));
    runUntilReady(tier, restore);
    require(restore[0]->finish() && !restore[1]->finish(),
            "a restore whose window read failed did not fail alone, or the base part did not restore");
  }
  std::filesystem::remove_all(directory);
  std::cout << "a part that fails fails its copy " << kv::formatName(kvFormat) << '\n';
}

void teardown(const std::shared_ptr<model::SsdReaders> &readers, kv::Layout layout) {
  test::HostKvPages pages(layout, 16 * layout.blockPages());
  const kv::SlotFormat format(layout);
  std::shared_ptr<DiskBudget> budget;
  const std::vector<std::shared_ptr<SlotFile>> files = slotFiles(format, 16, budget);
  const kv::Components all = layout.components();
  {
    Tier tier(pages, format, files, readers, 16);
    std::vector<std::unique_ptr<KvTransfer>> transfers;
    std::vector<std::shared_ptr<engine::KvDiskSlot>> slots;
    for (uint32_t page = 0; page < 8; ++page) {
      slots.push_back(tier.acquireSlot(all, cached, nullptr));
      transfers.push_back(tier.demote(blockOf(layout, page), slots.back(), all, WriteClass::Reclaim, {}));
      require(transfers.back() != nullptr, "a write within the tier's bound was refused");
      // The first four land before the tier goes, and are being restored when it does.
      if (page == 3)
        runUntilReady(tier, transfers);
    }
    for (uint32_t page = 8; page < 12; ++page)
      transfers.push_back(tier.restore(slots[page - 8], all, blockOf(layout, page), {}));
    tier.submitRestores();
  }
  require(budget->usedBytes() == 0, "the tier left its pages with disk IO still running");
  for (int round = 0; round < 64; ++round) {
    auto wakes = std::make_unique<std::atomic<uint32_t>>(0);
    {
      Tier tier(pages, format, files, readers);
      const std::shared_ptr<engine::KvDiskSlot> slot = tier.acquireSlot(all, cached, nullptr);
      std::vector<std::unique_ptr<KvTransfer>> transfers;
      transfers.push_back(tier.demote(blockOf(layout, 0), slot, all, WriteClass::Reclaim, {}));
      runUntilReady(tier, transfers);
      // The completion takes a while, as a wake that waits for a lock does.
      transfers.push_back(tier.restore(slot, all, blockOf(layout, 1), [counter = wakes.get()] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        counter->fetch_add(1);
      }));
      runUntilReady(tier, transfers);
    }
    require(wakes->load() == 1, "a batch's end ran past the tier that started it");
  }
  std::cout << "teardown " << kv::formatName(layout.format) << '\n';
}

// Adapter exposing HostKvPages as kv::ExtentStorage so Cache + KvPool + BasicKvPageTier<HostKvPages> + real SlotFile
// exercise full on-disk CRC persistence and restart adoption.
class HostExtentStorage final : public kv::ExtentStorage {
public:
  HostExtentStorage(test::HostKvPages &pages, uint32_t pageCount, uint32_t extentPages)
      : pages_(pages), pageCount_(pageCount), extentPages_(extentPages) {}

  [[nodiscard]] uint32_t pageCount() const noexcept override { return pageCount_; }
  [[nodiscard]] uint64_t bytesPerPage(kv::PageForm form) const noexcept override {
    return pages_.layout().bytesPerModelPage(form);
  }
  [[nodiscard]] uint32_t extentPages() const noexcept override { return extentPages_; }
  [[nodiscard]] uint64_t extentBytes(kv::PageForm form) const noexcept override {
    return pages_.layout().extentBytes(extentPages_, form);
  }
  [[nodiscard]] metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override {
    for (uint32_t p = 0; p < extentPages_; ++p) {
      const uint32_t page = extent * extentPages_ + p;
      pages_.setForm(page, form);
      for (const std::span<std::byte> span : pages_.spans(page))
        std::fill(span.begin(), span.end(), std::byte{0});
    }
    return {};
  }
  void releaseExtent(uint32_t) override {}
  void copyPages(std::span<const kv::PageCopy> copies) override {
    for (const kv::PageCopy &copy : copies) {
      const auto src = pages_.indexSpans(copy.from), dst = pages_.indexSpans(copy.to);
      for (size_t i = 0; i < src.size(); ++i)
        std::copy(src[i].begin(), src[i].end(), dst[i].begin());
      if (pages_.form(copy.from) == kv::PageForm::Full && pages_.form(copy.to) == kv::PageForm::Full) {
        const auto sAll = pages_.spans(copy.from), dAll = pages_.spans(copy.to);
        for (size_t i = 0; i < sAll.size(); ++i)
          std::copy(sAll[i].begin(), sAll[i].end(), dAll[i].begin());
      }
    }
  }
  void clearPages(std::span<const uint32_t> pages) override {
    for (const uint32_t page : pages)
      for (const std::span<std::byte> span : pages_.spans(page))
        std::fill(span.begin(), span.end(), std::byte{0});
  }

private:
  test::HostKvPages &pages_;
  uint32_t pageCount_;
  uint32_t extentPages_;
};

// Minimal persistent state backed by an in-memory label vector for Cache restart provenance tests.
class LabelledState final : public CompositeState {
public:
  explicit LabelledState(std::shared_ptr<std::vector<std::vector<std::byte>>> disk, bool onDisk)
      : disk_(std::move(disk)), onDisk_(onDisk) {}
  uint64_t bytes() const noexcept override { return 64; }
  uint64_t residentBytes() const noexcept override { return onDisk_ ? 0 : 64; }
  bool writable() const noexcept override { return !onDisk_; }
  bool canOffload() const noexcept override { return !onDisk_; }
  std::unique_ptr<StateOffload> offload(std::function<void()>) const override {
    struct Done final : StateOffload {
      std::shared_ptr<const CompositeState> copy;
      bool ready() const noexcept override { return true; }
      bool finish() override { return true; }
      const std::shared_ptr<const CompositeState> &state() const noexcept override { return copy; }
    };
    auto d = std::make_unique<Done>();
    d->copy = std::make_shared<LabelledState>(disk_, true);
    return d;
  }
  std::unique_ptr<StateOffload> persist(std::function<void()> done) const override {
    return offload(std::move(done));
  }
  void label(std::vector<std::byte> bytes) const override { disk_->push_back(std::move(bytes)); }

private:
  std::shared_ptr<std::vector<std::vector<std::byte>>> disk_;
  bool onDisk_;
};

// P2 provenance test: peer writes Part A (Base) of block 2 and demotes it to Index; writer fills block 2's Part B
// (Window) with a distinguishable non-zero payload, publishes a checkpoint, and persists it under the SAME copySerial.
// After full restart with real SlotFile CRCs, both parts restore byte-for-byte with peer Base + writer Window intact.
void peerBaseAndWriterWindowRestartWithCrcs(const std::shared_ptr<model::SsdReaders> &readers, kv::Format kvFormat) {
  // 4-layer 3:1 Muse-style Window + GlobalSpill DC-Box layout: 3 windowed layers (0,1,2) + 1 global layer (3).
  kv::Layout layout{4, 2, 128, kvFormat, 0, true, 64, 0b0111u, kv::Reads::SelectedBlocks};
  layout.indexKind = kv::IndexKind::DcBox;
  layout.indexBoxTokens = 16;
  const kv::SlotFormat format(layout);
  const kv::Components all = layout.components();
  constexpr auto baseBit = kv::componentBit(kv::Component::Base);
  constexpr auto winBit = kv::componentBit(kv::Component::Window);
  require(all == (baseBit | winBit) && layout.windowUnitPages() == 3 && layout.spillable(),
          "provenance test layout is not Window + GlobalSpill");

  std::string dirName = (std::filesystem::temp_directory_path() / "splash-provenance-XXXXXX").string();
  require(::mkdtemp(dirName.data()) != nullptr, "provenance temp directory failed");
  const std::filesystem::path directory = dirName;
  const auto openFiles = [&] {
    const auto budget = std::make_shared<DiskBudget>(uint64_t{1} << 30);
    std::vector<std::shared_ptr<SlotFile>> files;
    for (const kv::Component part : kv::kAllComponents) {
      const std::string idx = std::to_string(static_cast<int>(part));
      files.push_back(std::make_shared<SlotFile>(
          SlotFile::slotBytesFor(format.payloadBytes(part)), budget,
          SlotFile::Persistence{directory / ("slots." + idx), directory / ("records." + idx), {std::byte{0x42}},
                                engine::kvSlotLabelBytes(true)},
          SlotFile::Options{.segments = format.segments(part)}));
    }
    return std::pair{budget, std::move(files)};
  };

  constexpr uint32_t kDense = 1, kSpillWin = 2, kWindow = 2, kUnit = 3;
  constexpr uint32_t kPeerPages = 6, kWriterPages = 3, kTargetPage = 2;
  std::vector<uint32_t> prompt6;
  for (uint32_t p = 0; p < kPeerPages; ++p)
    for (uint32_t r = 0; r < engine::KvCache::pageTokens; ++r)
      prompt6.push_back(20000 + p * 100 + r);
  const std::vector<uint32_t> prompt3(prompt6.begin(), prompt6.begin() + kWriterPages * engine::KvCache::pageTokens);

  auto fillNonZero = [](std::span<std::byte> span, uint32_t seed) {
    uint32_t s = seed;
    for (std::byte &b : span) {
      s = s * 1664525u + 1013904223u;
      const uint8_t v = static_cast<uint8_t>((s >> 24) | 1u); // strictly non-zero distinguishable payload
      b = static_cast<std::byte>(v);
    }
  };
  auto capturePart = [&](const test::HostKvPages &pages, const std::vector<uint32_t> &blkPages, kv::Component part) {
    std::vector<std::byte> out;
    for (const std::span<std::byte> span : pages.blockSpans(blkPages, part))
      out.insert(out.end(), span.begin(), span.end());
    return out;
  };
  auto drainTier = [](Tier &tier, engine::Cache &cache) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (;;) {
      tier.submitRestores();
      tier.poll();
      static_cast<void>(cache.pollTransfers());
      if (!cache.transfersInFlight() && !cache.writesInFlight()) return;
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("provenance tier transfers timed out");
      std::this_thread::yield();
    }
  };

  std::vector<std::byte> expectedPeerBase, expectedWriterWindow;
  std::vector<std::vector<std::byte>> savedStateLabels;
  uint64_t targetBlockId = 0;

  // Process 1: Peer writes Part A (Base) for block 2 and demotes it to Index; writer writes distinguishable
  // Part B (Window) for block 2 and persists the checkpoint under the same copySerial.
  {
    auto [budget, files] = openFiles();
    for (const auto &f : files) f->finishAdoption();
    constexpr uint32_t kPoolPages = 64, kExtent = 8;
    test::HostKvPages pages(layout, kPoolPages);
    HostExtentStorage storage(pages, kPoolPages, kExtent);
    engine::KvPool pool(storage, 16);
    Tier tier(pages, format, files, readers);
    engine::Cache cache(pool, &tier, budget, engine::CacheSpillPolicy{kDense, kSpillWin, true},
                        engine::CacheWindowPolicy{kWindow, kUnit});
    auto stateDisk = std::make_shared<std::vector<std::vector<std::byte>>>();

    // Peer request 1 computes prompt6 in Spill mode, fills distinguishable Base & Window payloads, and spills Base.
    cache.beginRequest(1, engine::KvMode::Spill);
    require(cache.commitSpill(1, kPeerPages) && cache.ensureTokens(1, prompt6.size()).granted(),
            "peer Spill admission failed");
    const engine::PageTableState peerBefore = cache.pageTable(1);
    for (uint32_t p = 0; p < kPeerPages; ++p) {
      std::vector<uint32_t> blk{peerBefore.pages[p]};
      for (uint32_t t = 0; t < kUnit; ++t)
        if (peerBefore.windows[t][p] != engine::KvCache::noPage) blk.push_back(peerBefore.windows[t][p]);
      for (const std::span<std::byte> span : pages.blockSpans(blk, kv::Component::Base))
        fillNonZero(span, 0xA100u + p * 17u);
      for (const std::span<std::byte> span : pages.blockSpans(blk, kv::Component::Window))
        fillNonZero(span, 0xB100u + p * 17u);
    }
    expectedPeerBase = capturePart(pages, {peerBefore.pages[kTargetPage]}, kv::Component::Base);
    require(!expectedPeerBase.empty(), "expectedPeerBase was empty");
    cache.publishCommittedBlocks(1, prompt6, static_cast<uint32_t>(prompt6.size()), {});
    targetBlockId = cache.blockAt(1, (kTargetPage + 1) * engine::KvCache::pageTokens);
    while (cache.writeThrough() || cache.transfersInFlight()) drainTier(tier, cache);
    require(cache.spillWritten(engine::SpilledExtents::KeepRunway).granted(), "peer spillWritten failed");
    require(pool.form(cache.pageTable(1).pages[kTargetPage]) == kv::PageForm::Index &&
                cache.diskWindowBytes() == 0,
            "peer did not spill block 2 Base-only to Index");

    // Writer request 2 recomputes prompt3, fills block 2's Window unit with a DISTINCT non-zero payload, publishes
    // a checkpoint at block 2, and persists it so Part B pairs under peer's existing Base copySerial!
    cache.beginRequest(2, engine::KvMode::Spill);
    require(cache.commitSpill(2, kWriterPages) && cache.ensureTokens(2, prompt3.size()).granted(),
            "writer Spill admission failed");
    const engine::PageTableState writerBefore = cache.pageTable(2);
    for (uint32_t p = 0; p < kWriterPages; ++p) {
      std::vector<uint32_t> blk{writerBefore.pages[p]};
      for (uint32_t t = 0; t < kUnit; ++t) blk.push_back(writerBefore.windows[t][p]);
      for (const std::span<std::byte> span : pages.blockSpans(blk, kv::Component::Base))
        fillNonZero(span, 0xC200u + p * 31u);
      for (const std::span<std::byte> span : pages.blockSpans(blk, kv::Component::Window))
        fillNonZero(span, 0xD200u + p * 31u);
    }
    {
      std::vector<uint32_t> targetBlk{writerBefore.pages[kTargetPage]};
      for (uint32_t t = 0; t < kUnit; ++t) targetBlk.push_back(writerBefore.windows[t][kTargetPage]);
      expectedWriterWindow = capturePart(pages, targetBlk, kv::Component::Window);
      require(!expectedWriterWindow.empty(), "expectedWriterWindow was empty");
    }
    cache.publishCommittedBlocks(2, prompt3, static_cast<uint32_t>(prompt3.size()), {});
    const uint64_t writerBlock2 = cache.blockAt(2, kWriterPages * engine::KvCache::pageTokens);
    require(writerBlock2 == targetBlockId, "writer block 2 did not match peer block 2");
    cache.publishCompositeState(writerBlock2, std::make_shared<LabelledState>(stateDisk, false), false, 2);
    engine::PersistStatus status = engine::PersistStatus::Started;
    for (int step = 0; step < 64 && status != engine::PersistStatus::Durable; ++step) {
      status = cache.persist(writerBlock2);
      drainTier(tier, cache);
    }
    require(status == engine::PersistStatus::Durable, "writer checkpoint over peer Base did not persist");
    cache.checkInvariants();
    cache.endRequest(2);
    cache.endRequest(1);
    savedStateLabels = *stateDisk;
    for (const auto &f : files) {
      require(f->synchronize()->wait(), "provenance SlotFile synchronize failed");
      f->seal();
    }
  }

  // Process 2: Reopen SlotFiles from disk (with real CRCs!), verify Base and Window share one copySerial on block 2,
  // adopt into a fresh zeroed Cache/HostKvPages, and restore the checkpoint byte-for-byte.
  {
    auto [budget, files] = openFiles();
    constexpr uint32_t kPoolPages = 64, kExtent = 8;
    test::HostKvPages pages(layout, kPoolPages);
    HostExtentStorage storage(pages, kPoolPages, kExtent);
    engine::KvPool pool(storage, 16);
    Tier tier(pages, format, files, readers);
    engine::Cache cache(pool, &tier, budget, engine::CacheSpillPolicy{kDense, kSpillWin, true},
                        engine::CacheWindowPolicy{kWindow, kUnit});
    auto stateDisk = std::make_shared<std::vector<std::vector<std::byte>>>();

    uint64_t baseSerial = 0, winSerial = 0;
    bool sawBase = false, sawWin = false;
    std::vector<engine::PersistedKv> kvs;
    for (size_t idx = 0; idx < files.size(); ++idx) {
      const kv::Component part = kv::kAllComponents[idx];
      for (const auto &rec : files[idx]->records()) {
        const auto decoded = engine::decodeKvSlotLabel(rec.label, true);
        require(decoded.has_value(), "provenance persisted KvSlotLabel failed to decode");
        if (decoded->block.id == targetBlockId) {
          if (part == kv::Component::Base) {
            baseSerial = decoded->copy;
            sawBase = true;
          } else {
            winSerial = decoded->copy;
            sawWin = true;
          }
        }
        kvs.push_back({rec.label,
                       [&tier, rec, part](std::shared_ptr<engine::KvDiskSlot> into) {
                         return tier.adopt(rec, part, std::move(into));
                       },
                       part});
      }
    }
    require(sawBase && sawWin && baseSerial == winSerial,
            "peer Base and writer Window did not share one copySerial on disk");
    std::vector<engine::PersistedState> states;
    for (const auto &lbl : savedStateLabels)
      states.push_back({lbl, [stateDisk](uint32_t) -> std::shared_ptr<const CompositeState> {
                          return std::make_shared<LabelledState>(stateDisk, true);
                        }});
    const engine::CacheAdoption adopted = cache.adopt(std::move(kvs), std::move(states));
    for (const auto &f : files) f->finishAdoption();
    require(adopted.states == 1, "restarted provenance checkpoint was not adopted");

    std::vector<uint32_t> ask3 = prompt3;
    ask3.push_back(99999);
    cache.beginRequest(10, engine::KvMode::Spill);
    const engine::CacheLookup found = cache.lookup(ask3, {});
    require(found.state && cache.commitSpill(10, 0, cache.chainCopies(found.state->kvBlock())) &&
                cache.restoreRequest(10, found).granted(),
            "restarted provenance checkpoint restore was refused");
    drainTier(tier, cache);
    require(cache.kvRestoreStatus(10) == engine::KvRestoreStatus::None,
            "restarted provenance checkpoint restore failed CRC or IO");
    const engine::PageTableState restored = cache.pageTable(10);
    require(pool.form(restored.pages[kTargetPage]) == kv::PageForm::Full,
            "restored hot-tail block 2 was not in Full form");
    std::vector<uint32_t> restoredBlk{restored.pages[kTargetPage]};
    for (uint32_t t = 0; t < kUnit; ++t) {
      require(restored.windows[t][kTargetPage] != engine::KvCache::noPage,
              "restored block 2 lacked its Window unit");
      restoredBlk.push_back(restored.windows[t][kTargetPage]);
    }
    const std::vector<std::byte> gotBase = capturePart(pages, restoredBlk, kv::Component::Base);
    const std::vector<std::byte> gotWindow = capturePart(pages, restoredBlk, kv::Component::Window);
    require(gotBase == expectedPeerBase, "restored Base bytes did not match peer Part A byte-for-byte");
    require(gotWindow == expectedWriterWindow, "restored Window bytes did not match writer Part B byte-for-byte");
    cache.checkInvariants();
    cache.endRequest(10);
    for (const auto &f : files) f->seal();
  }
  std::filesystem::remove_all(directory);
  std::cout << "peer base and writer window restart with CRCs " << kv::formatName(kvFormat) << '\n';
}

} // namespace

int main() {
  try {
    const auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
    // Muse's Q4 base and BF16 window.
    adoptedCopiesRestore(readers, {52, 2, 128, kv::Format::Q4, 0, false, 2047, 0x7777777777777});
    // Qwen4-35B-A3B's, whose slots hold block records too.
    for (const kv::Layout layout : {kv::Layout{10, 2, 256, kv::Format::Nvfp4, 128, true, 0, 0, kv::Reads::SelectedBlocks}}) {
      roundTrips(readers, layout);
      teardown(readers, layout);
    }
    for (const kv::Format format : {kv::Format::Int8, kv::Format::BFloat16}) {
      // A layout that keeps its spans' order, a windowed one, and one whose slots hold block records.
      for (const kv::Layout layout : {kv::Layout{10, 2, 256, format},
                                      kv::Layout{6, 2, 256, format, 0, false, 512, 0b010110},
                                      kv::Layout{12, 2, 256, format, 128, true, 0, 0, kv::Reads::SelectedBlocks}}) {
        roundTrips(readers, layout);
        teardown(readers, layout);
        if (!layout.spillable())
          adoptedCopiesRestore(readers, layout);
      }
      windowedCopiesAreTwoParts(readers, format);
      aPartThatFailsFailsItsCopy(readers, format);
      peerBaseAndWriterWindowRestartWithCrcs(readers, format);
    }
  } catch (const std::exception &error) {
    std::cerr << "kv page tier host tests failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "kv page tier host tests passed\n";
  return 0;
}
