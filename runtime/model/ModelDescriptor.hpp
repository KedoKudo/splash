#pragma once

#include "DFlashDraft.hpp"
#include "Flint.hpp"
#include "Inkling2Loop.hpp"
#include "Model.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "Qwen4Exp.hpp"
#include "RopeScaling.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace splash::model {

using TargetLayout = std::variant<Qwen3_8Layout, Qwen3_6MoeLayout, Qwen4ExpLayout, FlintLayout, Inkling2LoopLayout>;

// The families Splash serves, values of the layout types TargetLayout holds,
// one type for each architecture's code. A family of an architecture is one
// more value here. Refusals name them in this order, and a config's model type
// finds its family among those of its type in it (describeSourceModel).
inline constexpr std::tuple kFamilies{Qwen3_8Layout{},  Qwen3_6MoeLayout{}, kQwen3_5_122BLayout, Qwen4ExpLayout{},
                                      kQwen4_35BLayout, FlintLayout{},      Inkling2LoopLayout{}};
static_assert(std::apply([](const auto &...family) { return ((family.attentionNormMean > 0.0F) && ...); },
                         kFamilies),
              "every family states its attentionNormMean, by which its safetensors checkpoints' norm storage is told");

// Calls `use` with each family's layout, in kFamilies' order.
template <class Use> constexpr void forEachFamily(Use use) {
  std::apply([&](const auto &...family) { (use(family), ...); }, kFamilies);
}

// Where a model's weights come from: a safetensors checkpoint (MLX's, Model
// Optimizer's or compressed-tensors') or a GGUF, prepared into images when it
// loads. The vision tower is None for a model installed with --language-only.
// Zero is no source: a descriptor states its sources (makeModelDescriptor),
// and one that leaves either unset is not valid.
enum class TargetSource : uint8_t { Safetensors = 1, Gguf };
enum class VisionSource : uint8_t { Safetensors = 1, Gguf, None };

// A model's metadata, validated before its weight buffers are loaded. The
// engine consumes capabilities; model loading consumes the concrete layouts.
struct ModelDescriptor final {
  std::string name;
  TargetLayout target;
  DFlashDraftLayout draft;
  ops::VisionLayout vision;
  ModelCapabilities capabilities;
  kv::Layout targetKvLayout;
  CompositeStateLayout stateLayout;
  // Container selection belongs to loading; runtime dispatch follows each weight.
  TargetSource targetSource{};
  VisionSource visionSource{};
  // The SHA-256 of the record that names the digest of every source file,
  // an assembly's model.json, which the installer verifies at every start
  // (inspectModelRoot): what every image is written from
  // (WeightFileRecord).
  std::string sourceIdentity;
  // The target's RoPE scaling (servedFor), which stretches the window
  // capabilities states beyond the layout's native one.
  RopeScaling ropeScaling;
  // The open bundle of the loop adapter a looped target loads beside its
  // files, as loopedFor checked it against its record; none for the stock
  // model.
  std::shared_ptr<const Qwen4LoopBundle> loopAdapter;

  // A model installed with --language-only has no vision tower: it loads no
  // vision weights and serves no image requests.
  [[nodiscard]] bool hasVision() const noexcept {
    return visionSource != VisionSource::None;
  }
  [[nodiscard]] std::string_view family() const noexcept {
    return std::visit([](const auto &layout) { return layout.family; }, target);
  }
  // The activations its plans take where a start gives no --activations: its family's default
  // (QwenTargetDimensions::activations).
  [[nodiscard]] ops::Int8Activations activations() const noexcept {
    return std::visit([](const auto &layout) { return layout.activations; }, target);
  }
  [[nodiscard]] bool valid() const noexcept;
};

// Derives the capabilities and cache layouts the engine consumes from the
// concrete target and draft layouts.
[[nodiscard]] ModelDescriptor makeModelDescriptor(std::string name,
                                                  TargetLayout target,
                                                  DFlashDraftLayout draft,
                                                  ops::VisionLayout vision,
                                                  TargetSource targetSource,
                                                  VisionSource visionSource);
[[nodiscard]] ModelDescriptor
inspectModelRoot(const std::filesystem::path &root);
// `model` served for a context of `contextTokens`, zero for auto: as it is
// within its native window, and past it with YaRN by the context over the
// native window (RopeScaling), whose window is that context
// (QwenTargetDimensions::servedContextTokens). std::invalid_argument past
// the family's YaRN window, or the native one of a family YaRN does not
// serve, or for a model that is already scaled.
[[nodiscard]] ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens);

// How a start runs a loop adapter (loopedFor): the passes of its loop, zero
// for those its bundle was exported for, and the pass of the loop whose
// applications a DFlash2 draft reads the loop's layers at, none for the last.
struct LoopSetting final {
  uint32_t passes = 0;
  std::optional<uint32_t> draftPass;
};

// `model` run through the loop adapter whose bundle `directory` holds
// (model/Qwen4Exp.hpp Qwen4Loop), at `setting`: its target's layers are then
// the loop's applications, which its KV and state layouts follow, and it
// holds the bundle open (ModelDescriptor::loopAdapter). The passes are 2 to
// those the bundle was exported for (its record's num_passes), whose gates it
// holds; one pass is the stock model as it is, with no adapter.
// std::invalid_argument for a model whose family takes no loop adapter or is
// looped already, a bundle of another format or shape than the target's, one
// whose forward this runtime does not run (LoRA deltas, LoopCD, another norm
// matching), a tensor file that is not the one its record names or that
// lacks a tensor the loop reads, and passes past those it was exported for.
[[nodiscard]] ModelDescriptor loopedFor(ModelDescriptor model, const std::filesystem::path &directory,
                                        LoopSetting setting);

// The loop adapter a start names, as splash serve, the engine and the native
// tools take it: --loop-adapter DIRECTORY, its bundle, and with it
// --loop-passes PASSES, 1 to kMaximumLoopPasses, and --loop-draft-pass PASS,
// below that (LoopSetting). No adapter is the stock model.
struct LoopOptions final {
  std::filesystem::path adapter;
  LoopSetting setting;
  // The first value takeLoopOption could not read, which loopedFor refuses.
  std::string refused;
};
// Takes `option` and its `value` into `loop` when it is one of those three,
// and returns false for any other option.
[[nodiscard]] bool takeLoopOption(std::string_view option, std::string_view value, LoopOptions &loop);
// Takes every loop option and its value out of a command line's `arguments`,
// which the engine's own parser then reads without them (runtime/main.mm).
[[nodiscard]] LoopOptions takeLoopOptions(std::vector<const char *> &arguments);
// `model` run through `loop`'s adapter (loopedFor above), as it is without
// one. std::invalid_argument also for a value takeLoopOption could not read
// and for passes or a draft pass without an adapter.
[[nodiscard]] ModelDescriptor loopedFor(ModelDescriptor model, const LoopOptions &loop);

// What a family's layout gives the options a start takes, which the
// installer reports to the app (the engine's families command): whether its
// FFN is a MoE, whose experts can stream from the SSD (ModelSizing); whether
// it keeps GDN state; whether it has a PLE n-gram table; whether its
// attention selects KV blocks, which a cache reads back from the SSD
// (SparseKvShape); whether every FFN layer is dense, as the ANE split takes
// them (aneFfnLayers); and its native window and the most context it serves,
// past that window with YaRN (servedFor).
struct FamilyFacts final {
  std::string_view family;
  bool experts = false;
  bool recurrentState = false;
  bool pleTable = false;
  bool sparseKv = false;
  bool denseFfn = false;
  uint32_t contextTokens = 0;
  uint32_t maximumContextTokens = 0;
  // Its default --activations (QwenTargetDimensions::activations), as the option spells it.
  std::string_view activations = "auto";
};

// Each family's facts, in kFamilies' order.
[[nodiscard]] std::vector<FamilyFacts> familyFacts();

// The family of an upstream model's configuration, checked by the rules
// inspectModelRoot holds its assembly to: config, the target's config.json
// or the one the installer derives from its GGUF; targetFormat and
// visionFormat, the source formats its record names (mlx-affine or gguf;
// none, safetensors or gguf); ggufHeaders, the directory of a GGUF target's
// headers as the installer read them (its one file's, or each split part's
// under the part's name), from which it plans the target as every start
// plans the GGUF (gguf::planImages); and draft, once chosen, the DFlash2
// draft's config.json. The installer runs it before any weight download
// (the engine's model-check command). targetHeaders is the directory of the
// target's files or their headers: a GGUF's, which it needs, or a
// checkpoint's shards, which the installer gives it once it has them. With them it sets
// *quantizableWeights to whether --weights auto loads any of the target's
// tensors in another format than --weights original does (gguf::imageFormats
// of its two plans), which the app offers the option by; it leaves it unset
// for a checkpoint without them, or one whose headers do not plan.
[[nodiscard]] std::string_view
inspectSourceConfiguration(std::string_view targetFormat, std::string_view visionFormat,
                           const std::filesystem::path &config,
                           const std::optional<std::filesystem::path> &targetHeaders,
                           const std::optional<std::filesystem::path> &draft,
                           std::optional<bool> *quantizableWeights = nullptr);

// Prepares once the image of the vision tower that an upstream model's
// configuration describes (inspectSourceConfiguration's arguments but the
// headers and draft): written from its source in root's vision/ as every
// start writes it, then freed. A tower whose files preparation refuses, one
// quantized or of a weight not exactly a BF16, is so refused at installation,
// which runs it once the tower downloaded (the engine's vision-check
// command), instead of at every start.
void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root);

} // namespace splash::model
