
#include "HostKvPages.hpp"
#include "TestChecks.hpp"
#include "metal/abi/KvExtent.h"
#include "model/KvCopyRead.hpp"
#include "model/SlotFile.hpp"
#include "ops/KvSlotFormat.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using splash::kv::SlotFormat;
using splash::kv::SlotRange;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint64_t kUnit = SlotFormat::kReadAlignmentBytes;
constexpr uint32_t kBlocks = SlotFormat::kBlocksPerPage;
constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;

// Qwen3.8-Flash-Next's: token-major values and a 128-wide index.
constexpr kv::Layout kFlashNext{12, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks};
constexpr kv::Layout kFlashNextBf16{12, 2, 256, kv::Format::BFloat16, 128, true, 0, 0, kv::Reads::SelectedBlocks};
constexpr kv::Layout kQwen4Nvfp4{10, 2, 256, kv::Format::Nvfp4, 128, true, 0, 0, kv::Reads::SelectedBlocks};

// Base page first.
std::vector<uint32_t> blockOf(const kv::Layout &layout, uint32_t block) {
  std::vector<uint32_t> pages(layout.blockPages());
  std::iota(pages.begin(), pages.end(), block * layout.blockPages());
  return pages;
}

// In slot order.
std::vector<std::byte> gather(const SlotFormat &format, const test::HostKvPages &pages, uint32_t block,
                              kv::Component part = kv::Component::Base) {
  std::vector<std::byte> payload;
  for (const std::span<const std::byte> span : format.transferSpans(pages, blockOf(pages.layout(), block), part))
    payload.insert(payload.end(), span.begin(), span.end());
  return payload;
}

// Per tensor, each head's keys, values and scales of the block's tokens, as SplashKvAddressing addresses them.
std::vector<std::byte> expectedRecord(const kv::Layout &layout, const test::HostKvPages &pages, uint32_t page,
                                      uint32_t layer, uint32_t block) {
  const SlotFormat::LayerSpans tensors = pages.layerSpans(page, layer);
  std::vector<std::byte> record;
  for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
    const uint64_t width = tensor % 2 ? layout.scaleBytesPerTokenHead() : layout.dataBytesPerTokenHead();
    if (!width) continue;
    for (uint32_t head = 0; head < layout.kvHeads; ++head) {
      const uint32_t token = block * kBlockTokens;
      const uint64_t first = (uint64_t{head} * kv::kPageTokens + token) * width;
      const uint64_t bytes = kBlockTokens * width;
      const auto run = tensors[tensor].subspan(first, bytes);
      record.insert(record.end(), run.begin(), run.end());
    }
  }
  return record;
}

[[nodiscard]] bool zero(std::span<const std::byte> bytes) {
  return std::ranges::all_of(bytes, [](std::byte value) { return value == std::byte{0}; });
}

// Odd shapes too: one head leaves room after each record, an index of three layers before the first.
const std::vector<kv::Layout> &spillableLayouts() {
  static const std::vector<kv::Layout> layouts{
      kFlashNext,
      kFlashNextBf16,
      {12, 4, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks},
      {12, 4, 256, kv::Format::BFloat16, 128, true, 0, 0, kv::Reads::SelectedBlocks},
      {12, 2, 256, kv::Format::Int8, 64, true, 0, 0, kv::Reads::SelectedBlocks},
      {2, 2, 256, kv::Format::Int8, 64, true, 0, 0, kv::Reads::SelectedBlocks},
      {3, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks},
      {5, 1, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks},
      {4, 3, 256, kv::Format::Int8, 64, true, 0, 0, kv::Reads::SelectedBlocks},
      kQwen4Nvfp4,
      {12, 2, 256, kv::Format::Nvfp4, 128, true, 0, 0, kv::Reads::SelectedBlocks},
      {3, 2, 256, kv::Format::Nvfp4, 64, true, 0, 0, kv::Reads::SelectedBlocks},
  };
  return layouts;
}

// 4,160 B int8 records at their own size as pitch, each one aligned 8 KiB read, after a 24 KiB index.
void testFlashNextSlots() {
  const SlotFormat format(kFlashNext);
  require(format.version() == 1 && format.recordBytes() == 4160 && format.recordPitch() == 4160 &&
              format.indexRange() == SlotRange{0, 24576} && format.payloadBytes() == 423936,
          "Flash-Next int8 slots are not 4,160 B records after a 24 KiB index");
  require(format.recordRange(0, 0) == SlotRange{24576, 4160} &&
              format.recordRange(1, 3) == SlotRange{24576 + 11 * 4160, 4160} &&
              format.layerRange(5) == SlotRange{24576 + 5 * 33280, 33280},
          "Flash-Next int8 records or layer runs are not where the rule puts them");
  const std::vector<uint64_t> segments = format.segments();
  require(segments.size() == 97 && segments.front() == 24576 &&
              std::ranges::all_of(segments | std::views::drop(1), [](uint64_t bytes) { return bytes == 4160; }),
          "Flash-Next int8 slots are not the index and 96 records as segments");
  for (uint32_t layer = 0; layer < kFlashNext.attentionLayers; ++layer)
    for (uint32_t block = 0; block < kBlocks; ++block) {
      const SlotRange record = format.recordRange(layer, block);
      require(record.offset / kUnit + 1 == (record.offset + record.bytes - 1) / kUnit,
              "a Flash-Next int8 record is not one aligned 8 KiB read");
    }
  const SlotFormat bf16(kFlashNextBf16);
  require(bf16.recordBytes() == 8192 && bf16.recordPitch() == 8192 && bf16.payloadBytes() == 811008 &&
              bf16.recordRange(11, 7) == SlotRange{24576 + 95 * 8192, 8192},
          "Flash-Next BF16 slots are not 8 KiB records after a 24 KiB index");
}

// Compact NVFP4 packs 80 2,304 B records at 2,304 B pitch (204,800 B payload, 208 KiB slot -> 6.500 GiB at 1M);
// explicit Packing::Aligned retains 4,096 B pitch (346,368 B payload, 352 KiB slot -> 11.000 GiB at 1M).
void testQwen4Nvfp4Slots() {
  const SlotFormat compact(kQwen4Nvfp4);
  require(compact.version() == 2 && compact.recordBytes() == 2304 && compact.recordPitch() == 2304 &&
              compact.indexRange() == SlotRange{0, 20480} && compact.payloadBytes() == 204800 &&
              model::SlotFile::slotBytesFor(compact.payloadBytes()) == 212992,
          "Qwen4-35B-A3B compact NVFP4 slots are not 2,304 B records at 2,304 B pitch (208 KiB slot)");
  // Record 5 (layer 0, block 5) sits at [32,000, 34,304), straddling the 32,768 B (2 x 16 KiB) boundary.
  require(compact.recordRange(0, 5) == SlotRange{32000, 2304} &&
              compact.recordRange(9, 7) == SlotRange{20480 + 79 * 2304, 2304} &&
              compact.layerRange(0) == SlotRange{20480, 8 * 2304},
          "Qwen4-35B-A3B compact NVFP4 record or layer ranges are misaligned");
  const std::vector<uint64_t> segments = compact.segments();
  require(segments.size() == 81 && segments.front() == 20480 &&
              std::ranges::all_of(segments | std::views::drop(1), [](uint64_t bytes) { return bytes == 2304; }),
          "Qwen4-35B-A3B compact NVFP4 segments are not the 20 KiB index plus 80 x 2,304 B records");

  const SlotFormat aligned(kQwen4Nvfp4, SlotFormat::Packing::Aligned);
  require(aligned.version() == 1 && aligned.recordBytes() == 2304 && aligned.recordPitch() == 4096 &&
              aligned.indexRange() == SlotRange{0, 20480} && aligned.payloadBytes() == 346368 &&
              model::SlotFile::slotBytesFor(aligned.payloadBytes()) == 360448,
          "Qwen4-35B-A3B aligned NVFP4 slots are not 2,304 B records at 4,096 B pitch (352 KiB slot)");
  for (uint32_t layer = 0; layer < kQwen4Nvfp4.attentionLayers; ++layer)
    for (uint32_t block = 0; block < kBlocks; ++block) {
      const SlotRange record = aligned.recordRange(layer, block);
      require(record.offset / kUnit == (record.offset + record.bytes - 1) / kUnit,
              "an aligned Qwen4-35B-A3B NVFP4 record is not within one aligned read");
    }
}

// Version 1 uses the smallest pitch alignUp(record, 2^j) within minimal aligned units; version 2 packs at recordBytes.
void testPitchRule() {
  for (const kv::Layout &layout : spillableLayouts()) {
    const SlotFormat format(layout);
    const std::string name = std::to_string(layout.attentionLayers) + " layers of " + std::to_string(layout.kvHeads) +
                             " heads, " + std::string(kv::formatName(layout.format)) + ", index " +
                             std::to_string(layout.indexDimension);
    const uint64_t record = format.recordBytes(), pitch = format.recordPitch();
    const uint64_t base = format.recordRange(0, 0).offset, units = (record + kUnit - 1) / kUnit;
    require(record == layout.bytesPerLayerPage() / kBlocks && pitch >= record && pitch - record < kUnit &&
                base % kUnit == 0 && base >= layout.indexBytesPerModelPage() &&
                base - layout.indexBytesPerModelPage() < kUnit,
            name + ": records are not a block of a layer each, from the index's aligned end");
    if (layout.format == kv::Format::Nvfp4) {
      require(format.version() == 2 && pitch == record,
              name + ": NVFP4 default packing did not use compact recordPitch == recordBytes");
    } else {
      require(format.version() == 1, name + ": non-NVFP4 default packing did not keep version 1");
      const auto fits = [&](uint64_t candidate) {
        for (uint32_t index = 0; index < layout.attentionLayers * kBlocks; ++index)
          if ((base + index * candidate) % kUnit + record > units * kUnit) return false;
        return true;
      };
      require(fits(pitch), name + ": a record spans more aligned units than it must");
      for (uint64_t alignment = 1; alignment <= kUnit; alignment *= 2) {
        const uint64_t candidate = (record + alignment - 1) / alignment * alignment;
        require(candidate >= pitch || !fits(candidate),
                name + ": a smaller pitch keeps every record within its units");
      }
    }
    uint64_t total = 0;
    for (const uint64_t bytes : format.segments()) total += bytes;
    const SlotRange last = format.recordRange(layout.attentionLayers - 1, kBlocks - 1);
    require(total == format.payloadBytes() && last.offset + last.bytes == total &&
                format.segments().front() == base,
            name + ": the segments are not the index region and each record, covering the payload");
  }
  const SlotFormat padded(kv::Layout{5, 1, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks});
  const SlotFormat offset(kv::Layout{3, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks});
  require(padded.recordBytes() == 2080 && padded.recordPitch() == 4096 && offset.recordRange(0, 0).offset == 8192,
          "a record of one head does not take a unit of its own, or three layers' index no aligned end");
}

// End-to-end SlotFile::readAt + KvCopyRead round-trip for all 80 compact NVFP4 records:
// single-record, sparse-random, adjacent-coalesced, 16 KiB-straddling record 5, CRC-32C rejection, and format fencing.
void testNvfp4CompactStraddlingRoundTrip() {
  struct SlotKvCopy final : model::KvCopy {
    SlotKvCopy(std::shared_ptr<model::SlotFile::Slot> held, std::shared_ptr<const model::SlotFile> owner)
        : slot(std::move(held)), file(std::move(owner)) {}
    [[nodiscard]] uint64_t id() const noexcept override { return slot->id(); }
    [[nodiscard]] std::optional<std::span<const std::byte>>
    readAt(uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept override {
      return file->readAt(*slot, offset, bytes, buffer);
    }
    std::shared_ptr<model::SlotFile::Slot> slot;
    std::shared_ptr<const model::SlotFile> file;
  };

  const SlotFormat compact(kQwen4Nvfp4);
  const uint64_t slotBytes = model::SlotFile::slotBytesFor(compact.payloadBytes());
  require(slotBytes == 212992, "compact NVFP4 slot size is not 208 KiB");

  test::HostKvPages pages(kQwen4Nvfp4, 2);
  pages.fill(0, 4242);
  const std::vector<std::byte> payload = gather(compact, pages, 0);
  require(payload.size() == 204800, "compact NVFP4 payload size is not 204,800 B");

  std::string dirPattern = (std::filesystem::temp_directory_path() / "splash-nvfp4-compact-XXXXXX").string();
  require(::mkdtemp(dirPattern.data()) != nullptr, "could not create temporary NVFP4 test directory");
  const std::filesystem::path dir(dirPattern);
  struct DirCleanup {
    std::filesystem::path path;
    ~DirCleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{dir};

  const std::string_view tag = "nvfp4-compact-v2";
  const model::SlotFile::Persistence persistence{
      .slots = dir / "slots.bin",
      .records = dir / "records.bin",
      .tag = {reinterpret_cast<const std::byte *>(tag.data()),
              reinterpret_cast<const std::byte *>(tag.data()) + tag.size()},
      .labelBytes = sizeof(uint64_t)};
  const model::SlotFile::Options options{.segments = compact.segments()};
  std::vector<std::byte> label(sizeof(uint64_t));
  const uint64_t labelVal = 0x123456789abcdef0ULL;
  std::memcpy(label.data(), &labelVal, sizeof(labelVal));

  {
    auto budget = std::make_shared<model::DiskBudget>(4 * slotBytes);
    auto file = std::make_shared<model::SlotFile>(slotBytes, budget, persistence, options);
    file->finishAdoption();
    auto slot = file->acquire();
    require(slot && file->write(slot, compact.transferSpans(pages, blockOf(kQwen4Nvfp4, 0)), {})->wait(),
            "compact NVFP4 persistent slot write failed");
    file->label(slot, label);
    require(file->synchronize()->wait(), "compact NVFP4 persistent slot sync failed");
    file->seal();
  }

  // Reopen, adopt, and verify all 80 records across single, straddling, sparse-random, and coalesced reads.
  {
    auto budget = std::make_shared<model::DiskBudget>(4 * slotBytes);
    auto file = std::make_shared<model::SlotFile>(slotBytes, budget, persistence, options);
    require(file->records().size() == 1 && file->records()[0].payloadBytes == 204800 &&
                file->records()[0].checksums.size() == 81,
            "compact NVFP4 persistent record did not reload with 81 segment CRCs");
    auto slot = file->adopt(file->records()[0]);
    file->finishAdoption();

    const SlotKvCopy copy(slot, file);
    model::KvReadBuffer scratch;

    // 1. Explicit straddling record 5: [32,000, 34,304) crossing 32,768 -> aligned [28,672, 36,864) (8,192 B read).
    const SlotRange rec5 = compact.recordRange(0, 5);
    require(rec5 == SlotRange{32000, 2304}, "record 5 range mismatch");
    const uint64_t readBefore = budget->readBytes();
    const auto got5 = model::readKvCopy(copy, rec5, scratch);
    const uint64_t alignedBytesRead = budget->readBytes() - readBefore;
    require(got5 && alignedBytesRead == 8192 &&
                std::ranges::equal(*got5, expectedRecord(kQwen4Nvfp4, pages, 0, 0, 5)),
            "record 5 straddling 32,768 did not read 8,192 B aligned or match bit-identically");

    // 2. All 80 single-record reads scattered into a fresh HostKvPages layer by layer.
    kv::Layout cacheLayout = kQwen4Nvfp4;
    cacheLayout.indexDimension = 0;
    test::HostKvPages scattered(cacheLayout, 1);
    for (uint32_t layer = 0; layer < kQwen4Nvfp4.attentionLayers; ++layer) {
      for (uint32_t block = 0; block < kBlocks; ++block) {
        const auto got = model::readKvCopy(copy, compact.recordRange(layer, block), scratch);
        require(got && std::ranges::equal(*got, expectedRecord(kQwen4Nvfp4, pages, 0, layer, block)),
                "single-record compact NVFP4 read failed bit-exactness");
        compact.scatterRecord(*got, scattered.layerSpans(0, layer), block);
      }
      for (uint32_t tensor = 0; tensor < 4; ++tensor)
        require(std::ranges::equal(scattered.layerSpans(0, layer)[tensor], pages.layerSpans(0, layer)[tensor]),
                "scattered compact NVFP4 layer did not match source page");
    }

    // 3. Sparse-random order reads across all 80 records.
    std::vector<uint32_t> order(80);
    std::iota(order.begin(), order.end(), 0u);
    uint32_t rng = 0x9e3779b9u;
    for (size_t i = order.size(); i > 1; --i) {
      rng = rng * 1664525u + 1013904223u;
      std::swap(order[i - 1], order[rng % i]);
    }
    for (const uint32_t idx : order) {
      const uint32_t layer = idx / kBlocks;
      const uint32_t block = idx % kBlocks;
      const auto got = model::readKvCopy(copy, compact.recordRange(layer, block), scratch);
      require(got && std::ranges::equal(*got, expectedRecord(kQwen4Nvfp4, pages, 0, layer, block)),
              "sparse-random compact NVFP4 read failed");
    }

    // 4. Adjacent-coalesced pairs (including [4, 5] and [5, 6]) and full 8-record layerRange reads.
    for (const uint32_t startBlock : {0u, 3u, 4u, 5u, 6u}) {
      const SlotRange first = compact.recordRange(0, startBlock);
      const SlotRange second = compact.recordRange(0, startBlock + 1);
      const SlotRange pair{first.offset, second.offset + second.bytes - first.offset};
      require(pair.bytes == 4608, "adjacent compact NVFP4 pair size is not 4,608 B");
      const auto got = model::readKvCopy(copy, pair, scratch);
      require(got && std::ranges::equal(got->first(2304), expectedRecord(kQwen4Nvfp4, pages, 0, 0, startBlock)) &&
                  std::ranges::equal(got->subspan(2304, 2304),
                                     expectedRecord(kQwen4Nvfp4, pages, 0, 0, startBlock + 1)),
              "adjacent-coalesced compact NVFP4 read failed");
    }
    for (uint32_t layer = 0; layer < kQwen4Nvfp4.attentionLayers; ++layer) {
      const auto got = model::readKvCopy(copy, compact.layerRange(layer), scratch);
      require(got && got->size() == 8 * 2304, "layerRange compact NVFP4 read failed");
      test::HostKvPages layerTarget(cacheLayout, 1);
      compact.scatterLayer(*got, layerTarget.layerSpans(0, layer));
      for (uint32_t tensor = 0; tensor < 4; ++tensor)
        require(std::ranges::equal(layerTarget.layerSpans(0, layer)[tensor], pages.layerSpans(0, layer)[tensor]),
                "scattered compact NVFP4 layerRange did not match source");
    }
    file->seal();
  }

  // 5. Corrupt 1 bit inside straddling record 5 ([32,000, 34,304)): record 5 and spanning reads must fail CRC-32C,
  // while neighboring records 4 and 6 and layers 1..9 remain intact.
  {
    const int fd = ::open((dir / "slots.bin").c_str(), O_RDWR | O_CLOEXEC);
    require(fd >= 0, "could not open NVFP4 slot file for corruption test");
    uint8_t byte = 0;
    require(::pread(fd, &byte, 1, 32800) == 1, "could not read byte inside record 5");
    byte ^= 0x80u;
    require(::pwrite(fd, &byte, 1, 32800) == 1, "could not write corrupted byte inside record 5");
    ::close(fd);

    auto budget = std::make_shared<model::DiskBudget>(4 * slotBytes);
    auto file = std::make_shared<model::SlotFile>(slotBytes, budget, persistence, options);
    auto slot = file->adopt(file->records().at(0));
    file->finishAdoption();
    const SlotKvCopy copy(slot, file);
    model::KvReadBuffer scratch;

    require(!model::readKvCopy(copy, compact.recordRange(0, 5), scratch).has_value(),
            "corrupted straddling record 5 passed CRC-32C check");
    const SlotRange pair45{compact.recordRange(0, 4).offset, 2 * 2304};
    require(!model::readKvCopy(copy, pair45, scratch).has_value(),
            "coalesced read covering corrupted record 5 passed CRC-32C check");
    require(!model::readKvCopy(copy, compact.layerRange(0), scratch).has_value(),
            "layerRange covering corrupted record 5 passed CRC-32C check");
    const auto rec4 = model::readKvCopy(copy, compact.recordRange(0, 4), scratch);
    require(rec4 && std::ranges::equal(*rec4, expectedRecord(kQwen4Nvfp4, pages, 0, 0, 4)),
            "corruption of record 5 broke intact neighbor record 4");
    const auto rec6 = model::readKvCopy(copy, compact.recordRange(0, 6), scratch);
    require(rec6 && std::ranges::equal(*rec6, expectedRecord(kQwen4Nvfp4, pages, 0, 0, 6)),
            "corruption of record 5 broke intact neighbor record 6");
    const auto layer1 = model::readKvCopy(copy, compact.layerRange(1), scratch);
    require(layer1.has_value(), "corruption of record 5 broke intact layer 1");
    file->seal();
  }

  // 6. Bidirectional cross-format persistence fence:
  // (a) Reverse (v2 compact -> v1 aligned): reopening compact NVFP4 files with aligned v1 parameters refuses adoption.
  {
    const SlotFormat aligned(kQwen4Nvfp4, SlotFormat::Packing::Aligned);
    const uint64_t alignedSlotBytes = model::SlotFile::slotBytesFor(aligned.payloadBytes());
    auto budget = std::make_shared<model::DiskBudget>(4 * alignedSlotBytes);
    model::SlotFile mismatched(alignedSlotBytes, budget, persistence, {.segments = aligned.segments()});
    require(mismatched.records().empty(),
            "aligned v1 SlotFile adopted compact v2 NVFP4 persistent records");
  }
  // (b) Forward (v1 aligned -> v2 compact): writing aligned v1 NVFP4 files and reopening with compact v2 refuses adoption.
  {
    const SlotFormat aligned(kQwen4Nvfp4, SlotFormat::Packing::Aligned);
    const uint64_t alignedSlotBytes = model::SlotFile::slotBytesFor(aligned.payloadBytes());
    require(alignedSlotBytes == 360448, "aligned NVFP4 slot size is not 352 KiB");
    {
      auto budget = std::make_shared<model::DiskBudget>(4 * alignedSlotBytes);
      model::SlotFile writer(alignedSlotBytes, budget, persistence, {.segments = aligned.segments()});
      writer.finishAdoption();
      auto slot = writer.acquire();
      require(slot && writer.write(slot, aligned.transferSpans(pages, blockOf(kQwen4Nvfp4, 0)), {})->wait(),
              "aligned v1 NVFP4 persistent slot write failed");
      writer.label(slot, label);
      require(writer.synchronize()->wait(), "aligned v1 NVFP4 persistent slot sync failed");
      writer.seal();
    }
    {
      auto budget = std::make_shared<model::DiskBudget>(4 * slotBytes);
      model::SlotFile reader(slotBytes, budget, persistence, {.segments = compact.segments()});
      require(reader.records().empty(),
              "compact v2 SlotFile adopted aligned v1 NVFP4 persistent records");
    }
  }
}

// A part keeps its spans in order as one segment, unpadded.
void testUnspillableLayouts() {
  for (const kv::Layout &layout : {kv::Layout{16, 4, 256}, kv::Layout{10, 2, 256, kv::Format::BFloat16},
                                   kv::Layout{12, 2, 256, kv::Format::Int8, 0, true},
                                   kv::Layout{6, 4, 128, kv::Format::Int8, 0, false, 512, 0b011010},
                                   kv::Layout{7, 4, 128, kv::Format::BFloat16, 0, false, 512, 0b1110110},
                                   // 39 windowed layers take three pages of one format, and ten where the 13 full
                                   // layers use Q4 and the windows BF16.
                                   kv::Layout{52, 2, 128, kv::Format::Q4, 0, false, 2047, 0x7777777777777},
                                   kv::Layout{52, 2, 128, kv::Format::Int8, 0, false, 2047, 0x7777777777777},
                                   kv::Layout{52, 2, 128, kv::Format::BFloat16, 0, false, 2047, 0x7777777777777}}) {
    const SlotFormat format(layout);
    uint64_t block = 0;
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
      block += layout.forLayer(layer).bytesPerLayerPage();
    const bool windowed = layout.components() != kv::componentBit(kv::Component::Base);
    const uint64_t base = windowed ? uint64_t{layout.pageSlots()} * layout.bytesPerLayerPage() : block;
    require(format.version() == 0 && format.payloadBytes() == base &&
                format.segments() == std::vector<uint64_t>{base} &&
                (!windowed || (format.payloadBytes(kv::Component::Window) == block - base &&
                               format.segments(kv::Component::Window) == std::vector<uint64_t>{block - base})),
            "a layout that cannot spill is not one segment of each part of its block's K/V");
    test::HostKvPages pages(layout, 2 * layout.blockPages());
    for (const uint32_t page : blockOf(layout, 0))
      pages.fill(page, 7 + page);
    // The base's spans, then the window's: the block's in its regions' order.
    std::vector<std::span<const std::byte>> spans = format.transferSpans(pages, blockOf(layout, 0));
    if (windowed) {
      const auto window = format.transferSpans(pages, blockOf(layout, 0), kv::Component::Window);
      spans.insert(spans.end(), window.begin(), window.end());
    }
    std::vector<std::span<std::byte>> expected;
    for (uint32_t region = 0; region < layout.attentionLayers; ++region)
      for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
        if (layout.region(layer) == region)
          for (const std::span<std::byte> tensor : pages.layerSpans(blockOf(layout, 0)[layout.blockPage(layer)], layer))
            if (!tensor.empty())
              expected.push_back(tensor);
    require(std::ranges::equal(spans, expected,
                               [](auto left, auto right) {
                                 return left.data() == right.data() && left.size() == right.size();
                               }),
            "a layout that cannot spill does not write its block's parts' spans in its layers' regions' order");
    for (const kv::Component part : kv::kAllComponents) {
      if (!(layout.components() & kv::componentBit(part)))
        continue;
      format.scatterPage(gather(format, pages, 0, part), pages, blockOf(layout, 1), part);
      require(gather(format, pages, 1, part) == gather(format, pages, 0, part),
              "a whole restore did not put a part's spans back in order");
    }
    for (const uint32_t page : blockOf(layout, 1)) {
      const uint32_t part = page - layout.blockPages();
      const uint64_t used = layout.usedSlots(part) * layout.forPage(part).bytesPerLayerPage();
      require(zero(pages.page(page).subspan(used)), "a whole restore wrote a window unit's padding");
    }
    rejects([&] { static_cast<void>(format.indexRange()); }, "has no block records",
            "a layout that cannot spill has an index range");
    rejects([&] { static_cast<void>(format.recordRange(0, 0)); }, "has no block records",
            "a layout that cannot spill has records");
    rejects([&] { format.scatterRecord({}, pages.layerSpans(0, 0), 0); }, "has no block records",
            "a layout that cannot spill scattered a record");
  }
  for (const kv::Layout &layout : {kv::Layout{}, kv::Layout{12, 2, 256, kv::Format::Int8, 128, false},
                                   // Three Q4 layers leave a page too small for one BF16 window layer.
                                   kv::Layout{4, 2, 128, kv::Format::Q4, 0, false, 2047, 0b1}})
    rejects([&] { static_cast<void>(SlotFormat(layout)); }, "layout is invalid", "an invalid layout has a slot format");
}

// Zeros in between; what lands touches nothing else.
void testTransfersAndScatters() {
  for (const kv::Layout &layout : spillableLayouts()) {
    const SlotFormat format(layout);
    test::HostKvPages pages(layout, 3);
    pages.fill(0, layout.attentionLayers * 31 + layout.kvHeads);
    const std::vector<std::byte> payload = gather(format, pages, 0);
    require(payload.size() == format.payloadBytes(), "a write's spans do not hold the payload");
    const SlotRange index = format.indexRange();
    const auto indexSpans = pages.indexSpans(0);
    std::vector<std::byte> expectedIndex;
    for (const auto span : indexSpans) expectedIndex.insert(expectedIndex.end(), span.begin(), span.end());
    require(std::ranges::equal(std::span(payload).subspan(index.offset, index.bytes), expectedIndex) &&
                zero(std::span(payload).subspan(index.bytes, format.recordRange(0, 0).offset - index.bytes)),
            "a write does not store the index layer by layer, zeros after it");
    uint64_t pageBytes = index.bytes;
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer) {
      for (uint32_t block = 0; block < kBlocks; ++block) {
        const SlotRange record = format.recordRange(layer, block);
        require(std::ranges::equal(std::span(payload).subspan(record.offset, record.bytes),
                                   expectedRecord(layout, pages, 0, layer, block)),
                "a record does not hold its block's tokens of every tensor and head");
        const uint64_t end = record.offset + record.bytes;
        const uint64_t next = std::min<uint64_t>(record.offset + format.recordPitch(), payload.size());
        require(zero(std::span(payload).subspan(end, next - end)), "a write stores more than zeros between records");
        pageBytes += record.bytes;
      }
    }
    require(pageBytes == layout.bytesPerModelPage(), "a slot holds other than every byte of its page once");

    format.scatterPage(payload, pages, blockOf(layout, 1));
    require(std::ranges::equal(pages.page(0), pages.page(1)), "a whole restore did not put every byte back");

    // One record at a time into storage without an index, as the hot block cache's.
    kv::Layout cacheLayout = layout;
    cacheLayout.indexDimension = 0;
    test::HostKvPages cache(cacheLayout, 1);
    for (uint32_t block = 0; block < kBlocks; ++block) {
      const SlotRange record = format.recordRange(2 % layout.attentionLayers, block);
      format.scatterRecord(std::span(payload).subspan(record.offset, record.bytes), cache.layerSpans(0, 1), block);
      require(std::ranges::equal(expectedRecord(cacheLayout, cache, 0, 1, block),
                                 expectedRecord(layout, pages, 0, 2 % layout.attentionLayers, block)),
              "a scattered record did not land at its place");
    }
    const SlotFormat::LayerSpans copied = cache.layerSpans(0, 1);
    const SlotFormat::LayerSpans source = pages.layerSpans(0, 2 % layout.attentionLayers);
    for (uint32_t tensor = 0; tensor < 4; ++tensor)
      require(std::ranges::equal(copied[tensor], source[tensor]), "a layer's scattered records differ from the layer");
    require(zero(cache.layerSpans(0, 0)[SPLASH_KV_KEYS]), "a scattered record touched another layer");

    // A layer's run into a one-layer staging page, and the index alone.
    kv::Layout stagingLayout = cacheLayout;
    stagingLayout.attentionLayers = 1;
    test::HostKvPages staging(stagingLayout, 1);
    const SlotRange run = format.layerRange(layout.attentionLayers - 1);
    format.scatterLayer(std::span(payload).subspan(run.offset, run.bytes), staging.layerSpans(0, 0));
    const SlotFormat::LayerSpans last = pages.layerSpans(0, layout.attentionLayers - 1);
    const SlotFormat::LayerSpans staged = staging.layerSpans(0, 0);
    for (uint32_t tensor = 0; tensor < 4; ++tensor)
      require(std::ranges::equal(staged[tensor], last[tensor]), "a layer's run did not land as the layer");
    format.scatterIndex(std::span(payload).subspan(index.offset, index.bytes), pages.indexSpans(2));
    const auto restoredIndex = pages.indexSpans(2);
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
      require(std::ranges::equal(restoredIndex[layer], indexSpans[layer]), "an index restore did not land as the index");
    require(zero(pages.layerSpans(2, 0)[SPLASH_KV_KEYS]), "an index restore touched the page's K/V");
  }
}

// Refused before anything is written.
void testRejections() {
  const SlotFormat format(kFlashNext);
  test::HostKvPages pages(kFlashNext, 1),
      other(kv::Layout{12, 4, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks}, 1);
  const std::vector<std::byte> record(format.recordBytes());
  rejects([&] { static_cast<void>(format.recordRange(12, 0)); }, "outside the page",
          "a record past the layers was placed");
  rejects([&] { static_cast<void>(format.recordRange(0, kBlocks)); }, "outside the page",
          "a record past the blocks was placed");
  rejects([&] { format.scatterRecord(record, pages.layerSpans(0, 0), kBlocks); }, "outside the page",
          "a record was scattered past the page's places");
  rejects([&] { format.scatterRecord(std::span(record).first(100), pages.layerSpans(0, 0), 0); }, "another size",
          "a short record was scattered");
  rejects([&] { format.scatterRecord(record, other.layerSpans(0, 0), 0); }, "another size",
          "a record was scattered into another layout's layer");
  rejects([&] { format.scatterLayer(record, pages.layerSpans(0, 0)); }, "another size",
          "one record was scattered as a layer's");
  rejects([&] { format.scatterIndex(record, pages.indexSpans(0)); }, "another size",
          "a short index was scattered");
  rejects([&] { format.scatterPage(record, pages, std::array<uint32_t, 1>{0}); }, "another size", "a short payload was restored");
  rejects([&] { static_cast<void>(format.transferSpans(other, std::array<uint32_t, 1>{0})); }, "do not hold its layout",
          "another layout's page was written");
  require(zero(pages.page(0)), "a refused scatter wrote into the page");
}

// MuseGlimmer Window + GlobalSpill (39 sliding + 13 global NoPE layers): SlotFormat v2 compact 2,112 B pitch,
// combined 64 KiB-aligned indexPlane (E=512 INT8, E=256 BF16), raw Component::Window branching, Q4 rejection,
// 640 B sidecar, straddling reads, and Part B CRC-32C fail-closed verification.
void testMuseGlimmerWindowGlobalSpillSlotFormatV2() {
  constexpr uint64_t kMuseSlidingLayers = [] {
    uint64_t mask = 0;
    for (uint32_t l = 0; l < 52; ++l)
      if (l % 4 != 3) mask |= uint64_t{1} << l;
    return mask;
  }();
  const kv::Layout museInt8B16{52, 2, 128, kv::Format::Int8, 0, true, 2048, kMuseSlidingLayers,
                               kv::Reads::SelectedBlocks, kv::IndexKind::DcBox, 16};
  const kv::Layout museInt8B32{52, 2, 128, kv::Format::Int8, 0, true, 2048, kMuseSlidingLayers,
                               kv::Reads::SelectedBlocks, kv::IndexKind::DcBox, 32};
  const kv::Layout museBf16B16{52, 2, 128, kv::Format::BFloat16, 0, true, 2048, kMuseSlidingLayers,
                               kv::Reads::SelectedBlocks, kv::IndexKind::DcBox, 16};
  const kv::Layout museQ4Rejected{52, 2, 128, kv::Format::Q4, 0, true, 2048, kMuseSlidingLayers,
                                  kv::Reads::SelectedBlocks, kv::IndexKind::DcBox, 16};
  require(museInt8B16.valid() && museInt8B16.spillable() && museInt8B16.pageSlots() == 13 &&
              museInt8B16.indexLayers() == 13 && museInt8B16.windowUnitPages() == 3 && museInt8B16.blockPages() == 4,
          "MuseGlimmer INT8 B=16 Window + GlobalSpill layout geometry mismatch");
  require(museInt8B32.valid() && museBf16B16.valid() && !museQ4Rejected.valid(),
          "MuseGlimmer Q4 global KV was not hard-rejected under DcBox");

  // Extent sizes & combined 64 KiB-aligned index plane: E=512 INT8 (114.00 / 110.625 MiB), E=256 BF16 (107.375 MiB).
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  require(museInt8B16.minimumExtentPages() == 512 &&
              museInt8B16.extentBytes(512, kv::PageForm::Index) == 6'750'208 + 327'680 && // 6.75 MiB = 7,077,888 B
              museInt8B16.extentBytes(512, kv::PageForm::Index) == 7'077'888 &&
              museInt8B16.extentBytes(512, kv::PageForm::Full) == 114 * kMiB,
          "MuseGlimmer INT8 B=16 E=512 combined indexPlane or fullExtent mismatch");
  require(museInt8B32.minimumExtentPages() == 512 &&
              museInt8B32.extentBytes(512, kv::PageForm::Index) == 3'538'944 &&
              museInt8B32.extentBytes(512, kv::PageForm::Full) == 112'459'776 + 3'538'944,
          "MuseGlimmer INT8 B=32 E=512 combined indexPlane mismatch");
  require(museBf16B16.extentPagesFor(32768) == 256 &&
              museBf16B16.extentBytes(256, kv::PageForm::Index) == 3'538'944 &&
              museBf16B16.extentBytes(256, kv::PageForm::Full) == 104 * kMiB + 3'538'944,
          "MuseGlimmer BF16 B=16 E=256 extent size mismatch");

  // SlotFormat v2 compact 2,112 B pitch (INT8 B=16 -> 240 KiB, B=32 -> 224 KiB; BF16 -> 432 KiB; Window -> 656/1248 KiB).
  const SlotFormat fmtInt8B16(museInt8B16);
  const SlotFormat fmtInt8B32(museInt8B32);
  const SlotFormat fmtBf16B16(museBf16B16);
  require(fmtInt8B16.version() == 2 && fmtInt8B16.recordBytes() == 2112 && fmtInt8B16.recordPitch() == 2112 &&
              fmtInt8B16.indexRange() == SlotRange{0, 13728} && fmtInt8B16.recordRange(0, 0) == SlotRange{16384, 2112} &&
              fmtInt8B16.payloadBytes(kv::Component::Base) == 236032 &&
              model::SlotFile::slotBytesFor(fmtInt8B16.payloadBytes(kv::Component::Base)) == 240 * 1024 &&
              fmtInt8B16.segments(kv::Component::Base).size() == 105 &&
              fmtInt8B16.payloadBytes(kv::Component::Window) == 658944 &&
              model::SlotFile::slotBytesFor(fmtInt8B16.payloadBytes(kv::Component::Window)) == 656 * 1024 &&
              fmtInt8B16.segments(kv::Component::Window).size() == 1,
          "MuseGlimmer INT8 B=16 SlotFormat v2 compact 2,112 B pitch sizes mismatch");
  require(fmtInt8B32.version() == 2 && fmtInt8B32.recordPitch() == 2112 &&
              fmtInt8B32.indexRange() == SlotRange{0, 6864} && fmtInt8B32.recordRange(0, 0) == SlotRange{8192, 2112} &&
              model::SlotFile::slotBytesFor(fmtInt8B32.payloadBytes(kv::Component::Base)) == 224 * 1024,
          "MuseGlimmer INT8 B=32 SlotFormat v2 sizes mismatch");
  require(fmtBf16B16.version() == 2 && fmtBf16B16.recordBytes() == 4096 && fmtBf16B16.recordPitch() == 4096 &&
              model::SlotFile::slotBytesFor(fmtBf16B16.payloadBytes(kv::Component::Base)) == 432 * 1024 &&
              model::SlotFile::slotBytesFor(fmtBf16B16.payloadBytes(kv::Component::Window)) == 1248 * 1024,
          "MuseGlimmer BF16 B=16 SlotFormat v2 sizes mismatch");

  // Verify 52 / 104 compact 2,112 B records straddle 4 KiB read boundaries, and verify full persistent SlotFile round-trip
  // for BOTH Part A (Base, 105 segments, 640 B sidecar) and Part B (Window, raw branch before Base).
  uint32_t straddling = 0;
  for (uint32_t g = 0; g < 13; ++g)
    for (uint32_t b = 0; b < kBlocks; ++b) {
      const SlotRange r = fmtInt8B16.recordRange(g, b);
      if (r.offset / kUnit != (r.offset + r.bytes - 1) / kUnit) ++straddling;
    }
  require(straddling == 52, "MuseGlimmer INT8 compact 2,112 B pitch did not have exactly 52/104 straddling records");

  test::HostKvPages pages(museInt8B16, 8); // 2 full 4-page blocks: [0..3] and [4..7]
  for (uint32_t p = 0; p < 4; ++p) pages.fill(p, 700 + p);

  // Branching raw Window before versioned Base in transferSpans / scatterPage.
  const std::vector<std::byte> partAPayload = gather(fmtInt8B16, pages, 0, kv::Component::Base);
  const std::vector<std::byte> partBPayload = gather(fmtInt8B16, pages, 0, kv::Component::Window);
  require(partAPayload.size() == 236032 && partBPayload.size() == 658944, "Part A/B gathered payload sizes mismatch");
  fmtInt8B16.scatterPage(partAPayload, pages, blockOf(museInt8B16, 1), kv::Component::Base);
  fmtInt8B16.scatterPage(partBPayload, pages, blockOf(museInt8B16, 1), kv::Component::Window);
  require(std::ranges::equal(pages.page(0), pages.page(4)),
          "Window + GlobalSpill Part A scatterPage did not restore base page 0");
  for (uint32_t p = 1; p < 4; ++p) {
    const uint64_t used = museInt8B16.usedSlots(p) * museInt8B16.forPage(p).bytesPerLayerPage();
    require(std::ranges::equal(pages.page(p).first(used), pages.page(4 + p).first(used)) &&
                zero(pages.page(4 + p).subspan(used)),
            "Window + GlobalSpill Part B scatterPage did not restore window page " + std::to_string(p));
  }

  // Persistent SlotFile round-trip + 640 B Part A sidecar + straddling read + CRC corruption on Part A and Part B.
  struct SlotKvCopy final : model::KvCopy {
    SlotKvCopy(std::shared_ptr<model::SlotFile::Slot> held, std::shared_ptr<const model::SlotFile> owner)
        : slot(std::move(held)), file(std::move(owner)) {}
    [[nodiscard]] uint64_t id() const noexcept override { return slot->id(); }
    [[nodiscard]] std::optional<std::span<const std::byte>>
    readAt(uint64_t offset, uint64_t bytes, std::span<std::byte> buffer) const noexcept override {
      return file->readAt(*slot, offset, bytes, buffer);
    }
    std::shared_ptr<model::SlotFile::Slot> slot;
    std::shared_ptr<const model::SlotFile> file;
  };
  std::string dirPattern = (std::filesystem::temp_directory_path() / "splash-muse-v2-XXXXXX").string();
  require(::mkdtemp(dirPattern.data()) != nullptr, "could not create temporary Muse v2 test directory");
  const std::filesystem::path dir(dirPattern);
  struct DirCleanup {
    std::filesystem::path path;
    ~DirCleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{dir};
  const uint64_t partASlotBytes = model::SlotFile::slotBytesFor(fmtInt8B16.payloadBytes(kv::Component::Base));
  const uint64_t partBSlotBytes = model::SlotFile::slotBytesFor(fmtInt8B16.payloadBytes(kv::Component::Window));
  const std::string_view tagA = "muse-v2-base", tagB = "muse-v2-window";
  // 176 B KvSlotLabel (168 B KvBlockLabel + 8 B copySerial) -> 640 B Part A sidecar record!
  constexpr uint64_t kSlotLabelBytes = 176;
  const model::SlotFile::Persistence persistA{
      dir / "base.bin", dir / "base.rec",
      {reinterpret_cast<const std::byte *>(tagA.data()),
       reinterpret_cast<const std::byte *>(tagA.data()) + tagA.size()},
      kSlotLabelBytes};
  const model::SlotFile::Persistence persistB{
      dir / "win.bin", dir / "win.rec",
      {reinterpret_cast<const std::byte *>(tagB.data()),
       reinterpret_cast<const std::byte *>(tagB.data()) + tagB.size()},
      kSlotLabelBytes};
  const std::vector<std::byte> label(kSlotLabelBytes, std::byte{0x42});
  {
    auto budget = std::make_shared<model::DiskBudget>(4 * (partASlotBytes + partBSlotBytes));
    model::SlotFile fileA(partASlotBytes, budget, persistA, {.segments = fmtInt8B16.segments(kv::Component::Base)});
    model::SlotFile fileB(partBSlotBytes, budget, persistB, {.segments = fmtInt8B16.segments(kv::Component::Window)});
    fileA.finishAdoption();
    fileB.finishAdoption();
    auto sA = fileA.acquire(), sB = fileB.acquire();
    require(sA && sB &&
                fileA.write(sA, fmtInt8B16.transferSpans(pages, blockOf(museInt8B16, 0), kv::Component::Base), {})->wait() &&
                fileB.write(sB, fmtInt8B16.transferSpans(pages, blockOf(museInt8B16, 0), kv::Component::Window), {})->wait(),
            "MuseGlimmer Part A/B persistent writes failed");
    fileA.label(sA, label);
    fileB.label(sB, label);
    require(fileA.synchronize()->wait() && fileB.synchronize()->wait(), "MuseGlimmer Part A/B sync failed");
    fileA.seal();
    fileB.seal();
  }
  // Sidecar size for 1 page = 4,096 B header + 640 B record = 4,736 B!
  require(std::filesystem::file_size(dir / "base.rec") == 4096 + 640,
          "MuseGlimmer Part A sidecar record is not 640 B (4096 header + 640)");
  {
    auto budget = std::make_shared<model::DiskBudget>(4 * (partASlotBytes + partBSlotBytes));
    auto fileA = std::make_shared<model::SlotFile>(
        partASlotBytes, budget, persistA, model::SlotFile::Options{.segments = fmtInt8B16.segments(kv::Component::Base)});
    auto fileB = std::make_shared<model::SlotFile>(
        partBSlotBytes, budget, persistB,
        model::SlotFile::Options{.segments = fmtInt8B16.segments(kv::Component::Window)});
    require(fileA->records().size() == 1 && fileA->records()[0].checksums.size() == 105 &&
                fileB->records().size() == 1 && fileB->records()[0].checksums.size() == 1,
            "MuseGlimmer Part A/B persistent records did not reload");
    auto sA = fileA->adopt(fileA->records()[0]);
    auto sB = fileB->adopt(fileB->records()[0]);
    fileA->finishAdoption();
    fileB->finishAdoption();
    const SlotKvCopy copyA(sA, fileA), copyB(sB, fileB);
    model::KvReadBuffer scratch;
    // Read all 104 compact 2,112 B records (including 52 straddling 4 KiB boundaries) and verify bit-identity.
    for (uint32_t g = 0; g < 13; ++g) {
      const uint32_t modelLayer = 4 * g + 3;
      for (uint32_t b = 0; b < kBlocks; ++b) {
        const auto got = model::readKvCopy(copyA, fmtInt8B16.recordRange(g, b), scratch);
        require(got && std::ranges::equal(*got, expectedRecord(museInt8B16, pages, 0, modelLayer, b)),
                "MuseGlimmer compact 2,112 B record read failed");
      }
    }
    const auto gotB = model::readKvCopy(copyB, {0, fmtInt8B16.payloadBytes(kv::Component::Window)}, scratch);
    require(gotB && std::ranges::equal(*gotB, partBPayload), "MuseGlimmer Part B read failed");
    fileA->seal();
    fileB->seal();
  }
  // Corrupt 1 bit inside straddling Part A record (0, 1) [18496, 20608) and inside Part B -> both fail CRC closed!
  {
    const auto flipBit = [](const std::filesystem::path &path, off_t offset) {
      const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
      require(fd >= 0, "could not open slot file for corruption");
      uint8_t byte = 0;
      require(::pread(fd, &byte, 1, offset) == 1, "pread failed");
      byte ^= 0x01u;
      require(::pwrite(fd, &byte, 1, offset) == 1, "pwrite failed");
      ::close(fd);
    };
    flipBit(dir / "base.bin", 20480); // inside straddling record (0, 1) [18496, 20608)
    flipBit(dir / "win.bin", 4096);   // inside Part B
    auto budget = std::make_shared<model::DiskBudget>(4 * (partASlotBytes + partBSlotBytes));
    auto fileA = std::make_shared<model::SlotFile>(
        partASlotBytes, budget, persistA, model::SlotFile::Options{.segments = fmtInt8B16.segments(kv::Component::Base)});
    auto fileB = std::make_shared<model::SlotFile>(
        partBSlotBytes, budget, persistB,
        model::SlotFile::Options{.segments = fmtInt8B16.segments(kv::Component::Window)});
    auto sA = fileA->adopt(fileA->records().at(0));
    auto sB = fileB->adopt(fileB->records().at(0));
    fileA->finishAdoption();
    fileB->finishAdoption();
    const SlotKvCopy copyA(sA, fileA), copyB(sB, fileB);
    model::KvReadBuffer scratch;
    require(!model::readKvCopy(copyA, fmtInt8B16.recordRange(0, 1), scratch).has_value() &&
                model::readKvCopy(copyA, fmtInt8B16.recordRange(0, 0), scratch).has_value() &&
                model::readKvCopy(copyA, fmtInt8B16.recordRange(0, 2), scratch).has_value(),
            "corrupted straddling MuseGlimmer 2,112 B record did not isolate CRC failure");
    require(!model::readKvCopy(copyB, {0, fmtInt8B16.payloadBytes(kv::Component::Window)}, scratch).has_value(),
            "corrupted Part B did not fail CRC-32C closed");
    fileA->seal();
    fileB->seal();
  }
}

} // namespace

int main() {
  try {
    testFlashNextSlots();
    testQwen4Nvfp4Slots();
    testPitchRule();
    testNvfp4CompactStraddlingRoundTrip();
    testUnspillableLayouts();
    testTransfersAndScatters();
    testRejections();
    testMuseGlimmerWindowGlobalSpillSlotFormatV2();
  } catch (const std::exception &error) {
    std::cerr << "kv_slot_format_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "kv_slot_format_test: PASS\n";
  return 0;
}
