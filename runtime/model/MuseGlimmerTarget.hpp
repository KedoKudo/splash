#pragma once

// Muse Glimmer's layers behind QwenTarget's interface; its fp32 residual stream stays in buffers.hidden[0].

#include "model/MuseGlimmer.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class MuseGlimmerTarget final : public QwenTarget {
public:
  MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                    metal::MetalBackend &backend, const ops::ExecutionPlans &operators);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  void resetDcBoxMandatoryOverflows(bool decode) noexcept override;
  [[nodiscard]] uint64_t takeDcBoxMandatoryOverflows(bool decode) noexcept override;
  void setOmitDcBox(std::optional<uint32_t> boxId) noexcept override { omitDcBox_ = boxId; }

private:
  friend class QwenTarget;

  struct DcBoxScratch final {
    metal::MetalBuffer prefillBuffer;
    metal::MetalBuffer decodeBuffer;
    metal::MetalBuffer prefillUbKeys;
    metal::MetalBuffer prefillMidKeys;
    metal::MetalBuffer prefillMask;
    metal::MetalBuffer prefillLists;
    metal::MetalBuffer prefillListCounts;
    metal::MetalBuffer prefillOverflows;
    metal::MetalBuffer decodeUbKeys;
    metal::MetalBuffer decodeMidKeys;
    metal::MetalBuffer decodeMask;
    metal::MetalBuffer decodeRowMasks;
    metal::MetalBuffer decodeLists;
    metal::MetalBuffer decodeListCounts;
    metal::MetalBuffer decodeOverflows;
    uint32_t maxBoxes = 0;
    uint32_t prefillScoreRows = 0;
    uint32_t maskWords = 0;
    uint32_t listStride = 0;
  };

  // The next layer's input norm or the final norm, once the FFN's post norm wrote it.
  struct PrefillStep : QwenTarget::PrefillStep {
    std::optional<ops::PreparedInput> normalized{};
    std::vector<uint32_t> indexOffsets{};
    ops::LaneTable indexTables{};
  };

  // Norms the token rows in place, after the image rows were written over them.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addPrefillDcBox(PrefillStep &step, uint32_t layer,
                                                                  uint32_t globalOrdinal) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addDecodeDcBox(PrefillStep &step, uint32_t globalOrdinal) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }
  void addPrefillExperts(PrefillStep &, uint32_t) const {}
  void addPrefillLayerEnd(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  const MuseGlimmerWeights &weights_;
  std::optional<DcBoxScratch> dcBox_;
  std::optional<uint32_t> omitDcBox_;
};

} // namespace splash::model
