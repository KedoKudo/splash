#pragma once

// The Qwen4 architecture: Qwen3.8-Flash-Next (GGUF architecture qwen4exp,
// model type qwen4_exp) and Qwen4-35B-A3B (the same GGUF architecture, model
// type qwen4_moe), one layout of two families' sizes: the Qwen3.5 hybrid of
// GDN and gated full attention with a sparse MoE FFN, and three additions.
//  - Hyper-connections replace every norm: the residual is hyperConnections
//    parallel streams of hiddenSize values. Before each mixer and each FFN a mix
//    (Qwen4HyperWeights) normalizes every stream, gates it by a low-rank
//    projection of all of them and averages the streams into the block's
//    input; the block's output is added back to every stream scaled by its
//    own injection weight. A last mix without injection feeds the head; the
//    model has no output norm.
//  - QSA sparse attention: the full-attention layers attend, past the first
//    indexerTopBlocks blocks of indexerBlockTokens tokens, to the
//    indexerTopBlocks blocks an indexer scores highest and the current block.
//  - A PLE n-gram embedding feeds one GDN layer: the 2- and 3-gram hashes of
//    every token gather rows of a table of hundreds of millions of rows,
//    which gate a value added to every stream through a dilated convolution.
// Its weights load from a GGUF or an MLX checkpoint (model/SafetensorsImage.hpp).
// A loop adapter (Qwen4Loop, model/Qwen4Loop.cpp) runs a band of its layers
// more than once a token.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/BlockIndexer.h"
#include "metal/abi/HyperConnection.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/abi/RoPE.h"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

struct GgufTargetPlan;
struct ImagePlan;
class SafetensorsCheckpoint;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

// The most passes a loop adapter's loop runs, which the options that name
// them take (splash serve --loop-passes, server/serve_options.py
// MAX_LOOP_PASSES) and a bundle's record may state.
inline constexpr uint32_t kMaximumLoopPasses = 63;

// A loop adapter's loop over a Qwen4 target's weight layers (a bundle of the
// format mlx_serve_looped_qwen4_exp_v1, model/Qwen4Loop.cpp): weight layers
// firstLayer to endLayer - 1 run `passes` times a token with their weights
// shared, 12 to 27 three times in the adapter of Qwen4-35B-A3B.
//  - A token's forward runs the layers before the loop, the loop's layers
//    once a pass, and the layers after it: a layer application each, with its
//    own KV, GDN state and QSA index, as Inkling-2-Mini's loop runs
//    (model/Inkling2Loop.hpp). The shared runtime runs the target as one of
//    that many layers (Qwen4ExpLayout::layers); the first pass is the stock
//    model's forward as it is.
//  - Each pass after the first starts from the workspace entry: the streams
//    before the loop (the anchor) blended with the streams the pass before
//    left and a low-rank projection of both. Before each of its mixerLayers
//    (a bit a weight layer) a cross-pass mixer adds a low-rank projection of
//    the pass before's streams to the pass's own (ops::LoopBridge), both of
//    rank `rank`.
//  - A DFlash2 draft reads the stock model's layer ids: the loop's layers'
//    as their applications of pass draftPass write them, the last pass's
//    unless a start names another (draftLayer).
// No loop is passes 1 with the other values zero, the stock model.
struct Qwen4Loop final {
  uint32_t firstLayer = 0;
  uint32_t endLayer = 0;
  uint32_t passes = 1;
  uint64_t mixerLayers = 0;
  uint32_t rank = 0;
  uint32_t draftPass = 0;

  [[nodiscard]] constexpr bool looped() const noexcept { return passes > 1; }
  [[nodiscard]] constexpr uint32_t loopLayers() const noexcept { return endLayer - firstLayer; }
  // The applications a token runs beyond its weight layers.
  [[nodiscard]] constexpr uint32_t extraApplications() const noexcept { return (passes - 1) * loopLayers(); }
  [[nodiscard]] constexpr bool isLoopLayer(uint32_t layer) const noexcept {
    return layer >= firstLayer && layer < endLayer;
  }
  [[nodiscard]] constexpr uint32_t weightLayer(uint32_t application) const noexcept {
    if (application < firstLayer) return application;
    const uint32_t looped = application - firstLayer;
    if (looped < passes * loopLayers()) return firstLayer + looped % loopLayers();
    return application - extraApplications();
  }
  // Its pass of the loop from 0; 0 outside the loop.
  [[nodiscard]] constexpr uint32_t pass(uint32_t application) const noexcept {
    if (application < firstLayer || !loopLayers()) return 0;
    const uint32_t pass = (application - firstLayer) / loopLayers();
    return pass < passes ? pass : 0;
  }
  // Weight layer `layer`'s application of pass `pass`, its one application
  // outside the loop.
  [[nodiscard]] constexpr uint32_t application(uint32_t layer, uint32_t pass) const noexcept {
    if (layer < firstLayer) return layer;
    return isLoopLayer(layer) ? layer + pass * loopLayers() : layer + extraApplications();
  }
  // Whether the rows passed into the application are the anchor, which every
  // later pass's entry reads: the loop's first.
  [[nodiscard]] constexpr bool anchors(uint32_t application) const noexcept {
    return looped() && application == firstLayer;
  }
  // Whether a later pass enters at the application through the workspace
  // entry, after the pass before left its streams.
  [[nodiscard]] constexpr bool enters(uint32_t application) const noexcept {
    return pass(application) > 0 && weightLayer(application) == firstLayer;
  }
  // Whether a cross-pass mixer runs before the application, and which of the
  // adapter's mixers, in layer order.
  [[nodiscard]] constexpr bool mixes(uint32_t application) const noexcept {
    return pass(application) > 0 && (mixerLayers >> weightLayer(application) & 1);
  }
  [[nodiscard]] constexpr uint32_t mixer(uint32_t application) const noexcept {
    return static_cast<uint32_t>(std::popcount(mixerLayers & ((uint64_t{1} << weightLayer(application)) - 1)));
  }
  [[nodiscard]] constexpr uint32_t mixers() const noexcept {
    return static_cast<uint32_t>(std::popcount(mixerLayers));
  }
  // The application whose rows a draft reads at the stock model's layer id
  // `id`: where its drafts read the next layer's mix (`nextMix`), the one
  // before layer id + 1's application of draftPass, whose mixer reads that
  // mix; else layer id's application of draftPass.
  [[nodiscard]] constexpr uint32_t draftLayer(uint32_t id, bool nextMix) const noexcept {
    return nextMix ? application(id + 1, draftPass) - 1 : application(id, draftPass);
  }
  // Whether the loop is whole blocks of `period` layers after layer `first`
  // of a target of `weightLayers`, so that an application is the kind of
  // layer its weight layer is and the layers the loop leaves alone
  // (through `first`) run once; its mixers the loop's own layers; and its
  // drafts' pass one of its passes.
  [[nodiscard]] constexpr bool valid(uint32_t weightLayers, uint32_t period, uint32_t first) const noexcept {
    if (!looped()) return *this == Qwen4Loop{};
    const uint64_t band = endLayer < 64 && firstLayer < endLayer
                              ? ((uint64_t{1} << endLayer) - 1) & ~((uint64_t{1} << firstLayer) - 1)
                              : 0;
    return period && firstLayer > first && firstLayer < endLayer && endLayer <= weightLayers &&
           firstLayer % period == 0 && endLayer % period == 0 && rank && !(mixerLayers & ~band) &&
           draftPass < passes;
  }
  bool operator==(const Qwen4Loop &) const = default;
};

struct Qwen4ExpLayout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture, which
  // Qwen4-35B-A3B's GGUFs share while its checkpoints name qwen4_moe_text;
  // an MLX checkpoint of it loads too.
  static constexpr std::string_view modelType = "qwen4_exp_text";
  static constexpr std::array<std::string_view, 1> otherModelTypes{"qwen4_moe_text"};
  static constexpr std::string_view ggufArchitecture = "qwen4exp";
  // The PLE n-gram hash's end-of-sequence token, the first stop token, which
  // cuts an n-gram short; and the token it reads at every position of an
  // image, which a prompt holds there (<|image_pad|>, server/frontend.py). A
  // GGUF states both (ple.eos_token_id, ple.image_token_id).
  uint32_t pleEosToken = stopTokens.ids[0];
  uint32_t pleImageToken = 248056;
  // The seed of the PLE hash's multipliers (qwen4PleMultipliers): the
  // reference's config seed, whose default (1234) every release keeps and no
  // config.json states.
  uint64_t pleSeed = 1234;
  // Its loop adapter's loop, none for the stock model. With one, `layers` is
  // its applications, which the shared runtime runs as layers; its files
  // hold its weight layers (stored).
  Qwen4Loop loop{};

  // Qwen3.8-Flash-Next's, its first family (kFamilies).
  constexpr Qwen4ExpLayout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 48,
                          .hiddenSize = 2560,
                          .vocabularySize = 248320,
                          // qkv 10240 | z 6144 | beta, alpha 96, to whole 64-column tiles.
                          .packedGdnWidth = 16512,
                          .packedFullWidth = 13312,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .gdnSigmoidGate = true,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 256,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.454F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248077,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .experts = 512,
                          .expertsPerToken = 10,
                          .expertIntermediateSize = 640,
                          .hyperConnections = 4,
                          .hyperRank = 320,
                          .indexerHeads = 4,
                          .indexerHeadDimension = 128,
                          .indexerTopBlocks = 512,
                          .indexerBlockTokens = 4,
                          .pleLayer = 1,
                          .pleNgram = 3,
                          .pleHeadsPerNgram = 8,
                          .pleHeadDimension = 160,
                          .pleConvolutionTaps = 4},
                         "Qwen3.8-Flash-Next"} {}
  // A family of the architecture.
  constexpr explicit Qwen4ExpLayout(const QwenHybridLayout &family) : QwenHybridLayout(family) {}

  // The layout as its files hold it: its weight layers, without a loop.
  [[nodiscard]] constexpr Qwen4ExpLayout stored() const noexcept {
    Qwen4ExpLayout result = *this;
    result.layers -= loop.extraApplications();
    result.loop = {};
    return result;
  }
  // This stock layout run through `value`'s loop: its applications as layers.
  [[nodiscard]] constexpr Qwen4ExpLayout looped(const Qwen4Loop &value) const noexcept {
    Qwen4ExpLayout result = *this;
    result.loop = value;
    result.layers += value.extraApplications();
    return result;
  }
  [[nodiscard]] constexpr uint32_t weightLayers() const noexcept { return layers - loop.extraApplications(); }
  bool operator==(const Qwen4ExpLayout &) const = default;
};

// Qwen4-35B-A3B: Qwen3.6-35B-A3B's sizes in the Qwen4 architecture, whose
// native window is the runtime's (SPLASH_MAXIMUM_CONTEXT_TOKENS), which YaRN
// does not stretch. Its DFlash2 draft (RadixArk's) reads at each id the mix
// the next layer's mixer reads, as SGLang's capture of it records
// (draftReadsNextMix); Flash-Next's reads each layer's stream mean.
inline constexpr Qwen4ExpLayout kQwen4_35BLayout{
    QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                      .yarnContextTokens = 0,
                      .layers = 40,
                      .hiddenSize = 2048,
                      .vocabularySize = 248320,
                      // qkv 8192 | z 4096 | beta, alpha 64, packed as Qwen3.6-35B-A3B's
                      // rows are, whose GDN kernels it runs (ops::GDN kCompiledGdn _vh32).
                      .packedGdnWidth = 12544,
                      .packedFullWidth = 9216,
                      .convolutionDimension = 8192,
                      .gdnKeyHeads = 16,
                      .gdnValueHeads = 32,
                      .gdnHeadDimension = 128,
                      .gdnSigmoidGate = true,
                      .attentionWidth = 4096,
                      .attentionQueryHeads = 16,
                      .attentionKvHeads = 2,
                      .attentionHeadDimension = 256,
                      .float32NormsOnly = true,
                      // Its release's q and k norms store 0.490 below theirs.
                      .attentionNormMean = 1.490F,
                      .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                      .rotaryTheta = 10'000'000.0F,
                      .fullAttentionPeriod = 4,
                      .maskToken = 248077,
                      .stopTokens = {248044, 248046},
                      .draftVocabulary = kQwenDraftVocabulary,
                      // RadixArk's draft reads the next layer's mix of each id.
                      .draftReadsNextMix = true,
                      .ffnKind = QwenFfnKind::SparseMoe,
                      .experts = 256,
                      .expertsPerToken = 8,
                      .expertIntermediateSize = 512,
                      .hyperConnections = 4,
                      .hyperRank = 256,
                      .indexerHeads = 4,
                      .indexerHeadDimension = 128,
                      .indexerTopBlocks = 512,
                      .indexerBlockTokens = 4,
                      .pleLayer = 1,
                      .pleNgram = 3,
                      .pleHeadsPerNgram = 8,
                      .pleHeadDimension = 128,
                      .pleConvolutionTaps = 4,
                      // Its int8-activation paths gain its GGUFs nothing, and move
                      // its logits most of any precision option.
                      .activations = ops::Int8Activations::Off},
                     "Qwen4-35B-A3B"}};

// The families' kernels are compiled for their shapes: the hyper-connection
// norm's streams and widths, the n-gram hash's n-grams and heads, and the QSA
// indexer's heads, head width and blocks, which are the sparse attention's.
constexpr bool compiledForQwen4Kernels(const Qwen4ExpLayout &layout) {
  return layout.hyperConnections == HYPER_CONNECTION_MAXIMUM_STREAMS &&
         hyper_connection_norm_compiled(layout.hiddenSize) && layout.pleNgram <= NGRAM_EMBEDDING_MAXIMUM_NGRAM &&
         layout.pleHeads() <= NGRAM_EMBEDDING_MAXIMUM_HEADS && layout.indexerHeads == BLOCK_INDEXER_HEADS &&
         layout.indexerHeadDimension == BLOCK_INDEXER_DIMENSION && layout.indexerBlockTokens == BLOCK_INDEXER_BLOCK;
}
static_assert(compiledForQwen4Kernels(Qwen4ExpLayout{}) && compiledForQwen4Kernels(kQwen4_35BLayout),
              "the hyper-connection, n-gram and QSA kernels are compiled for each Qwen4 family's shape");

// The loop of Qwen4-35B-A3B's adapter at three passes, checked at compile
// time against the adapter's forward: 72 applications, 54 of GDN and 18 that
// attend; pass 1 enters at 28 and pass 2 at 44, each mixing before its layers
// 15, 19, 23 and 27; the layers after the loop are applications 60 to 71. Its
// DFlash2 draft's ids 19, 23, 27, 31 and 35 read applications 51, 55, 59, 63
// and 67 with the last pass, and 19, 23, 59, 63 and 67 with the first, where
// ids 19 and 23 are the stock model's rows.
static_assert([] {
  constexpr Qwen4Loop loop{.firstLayer = 12, .endLayer = 28, .passes = 3, .mixerLayers = 0x888'8000, .rank = 128,
                           .draftPass = 2};
  constexpr Qwen4ExpLayout layout = kQwen4_35BLayout.looped(loop);
  Qwen4Loop first = loop;
  first.draftPass = 0;
  return loop.valid(40, 4, 1) && layout.layers == 72 && layout.weightLayers() == 40 &&
         layout.stored() == kQwen4_35BLayout && layout.attentionLayerCount() == 18 && layout.gdnLayerCount() == 54 &&
         loop.weightLayer(11) == 11 && loop.weightLayer(27) == 27 && loop.weightLayer(28) == 12 &&
         loop.weightLayer(59) == 27 && loop.weightLayer(60) == 28 && loop.weightLayer(71) == 39 &&
         loop.pass(27) == 0 && loop.pass(28) == 1 && loop.pass(59) == 2 && loop.pass(60) == 0 && loop.anchors(12) &&
         !loop.anchors(28) && loop.enters(28) && loop.enters(44) && !loop.enters(12) && !loop.enters(60) &&
         !loop.mixes(15) && loop.mixes(31) && loop.mixes(59) && !loop.mixes(32) && loop.mixer(31) == 0 &&
         loop.mixer(59) == 3 && loop.mixers() == 4 && loop.application(27, 2) == 59 &&
         loop.application(28, 2) == 60 && loop.draftLayer(19, true) == 51 && loop.draftLayer(27, true) == 59 &&
         loop.draftLayer(35, true) == 67 && first.draftLayer(19, true) == 19 && first.draftLayer(27, true) == 59 &&
         first.draftLayer(31, true) == 63 && Qwen4Loop{}.valid(40, 4, 1) && Qwen4Loop{}.weightLayer(39) == 39 &&
         Qwen4Loop{}.draftLayer(27, true) == 27 && !Qwen4Loop{}.enters(12) && !Qwen4Loop{}.mixes(15);
}(), "a loop adapter's applications follow its forward");

// The longest n-gram the PLE hash mixes (metal/abi/NgramEmbedding.h).
inline constexpr uint32_t kPleMaximumNgram = NGRAM_EMBEDDING_MAXIMUM_NGRAM;

// The hash of the PLE n-gram embedding, from the GGUF's metadata or a
// checkpoint's (model/Qwen4Exp.cpp readPleHash): the
// multiplier of each n-gram position (0 past pleNgram), each head's table
// rows and the table's rows.
struct Qwen4PleHash final {
  std::array<uint64_t, kPleMaximumNgram> multipliers{};
  std::vector<uint32_t> headOffsets;
  std::vector<uint32_t> headVocabularies;
  uint64_t tableRows = 0;
};

// The PLE hash's multipliers as the reference derives them (Qwen4's n-gram
// embedding, _build_layer_multipliers), its first pleNgram: for n-gram
// position i, 2 (splitmix64(pleSeed + 10007 l + 0x9E3779B97F4A7C15 (i + 1))
// mod h) + 1, h half the largest multiplier that keeps a token of the
// vocabulary times it below 2^63, l the PLE layer's index among the PLE
// layers (0: a layout has one). A checkpoint that keeps no hash buffers
// (mlx-community's Qwen4-35B-A3B conversions) has these, which equal the
// multipliers every Qwen4 GGUF states.
[[nodiscard]] std::vector<uint64_t> qwen4PleMultipliers(const Qwen4ExpLayout &layout);

// One hyper-connection mix of the streamWidth() values of the streams: their
// norm (streamWidth() F32 multipliers), the low-rank gate's down
// [hyperRank, streamWidth()] and up [streamWidth(), hyperRank] projections,
// and, for a mix that injects its block's output back, the injection weights
// [hyperConnections][streamWidth()] F32.
struct Qwen4HyperWeights final {
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
  metal::MetalBuffer inject;
};

// The QSA indexer of a full-attention layer: its query [heads * dim, hidden]
// and key [dim, hidden] projections (float tensors as the GGUF stores them,
// BF16 or F32) and their norms.
struct Qwen4IndexerWeights final {
  ops::Projection query;
  ops::Projection key;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
};

// The PLE layer's projections of the gathered n-gram rows, its norms (each
// streamWidth() F32 multipliers) and its dilated convolution's taps
// ([streamWidth()][taps] F32: a channel's taps are adjacent).
struct Qwen4PleWeights final {
  ops::Projection key;
  ops::Projection value;
  ops::NormWeights keyNorm;
  ops::NormWeights queryNorm;
  ops::NormWeights convolutionNorm;
  metal::MetalBuffer convolution;
};

// A loop adapter's cross-pass mixer before one weight layer: the norm of the
// pass before's streams (streamWidth() F32 multipliers), the low-rank
// projection of them, down [rank, streamWidth()] and up [streamWidth(), rank]
// (BF16 rows as the bundle stores them, transposed), and for each pass after
// the first the pass's scale of its own streams and gain of the projection
// (streamWidth() F32 each), `scale` then `gain`.
struct Qwen4LoopMixerWeights final {
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
  std::vector<metal::MetalBuffer> gates;
};

// A loop adapter's weights (Qwen4Loop): the workspace entry's norms of the
// pass before's streams and of the anchor, its low-rank projection of both
// side by side, down [rank, 2 streamWidth()] and up [streamWidth(), rank],
// and for each pass after the first the pass's blend toward the pass before's
// streams and its gain of the projection (streamWidth() F32 each, `blend`
// then `gain`); then the mixers, in layer order. The norms hold 1 + w and the
// gates their tanh, as the adapter's forward applies them.
struct Qwen4LoopWeights final {
  ops::NormWeights previousNorm;
  ops::NormWeights anchorNorm;
  ops::Projection entryDown;
  ops::Projection entryUp;
  std::vector<metal::MetalBuffer> entryGates;
  std::vector<Qwen4LoopMixerWeights> mixers;
};

struct Qwen4ExpLayerWeights final {
  Qwen4HyperWeights mixerHyper;
  QwenMixerWeights mixer;
  std::optional<Qwen4IndexerWeights> indexer;
  Qwen4HyperWeights ffnHyper;
  ops::BlockMoeWeights ffn;
  std::optional<Qwen4PleWeights> ple;
};

struct Qwen4ExpWeights final : QwenTargetWeightsBase {
  Qwen4ExpLayout layout;
  std::vector<Qwen4ExpLayerWeights> layers;
  // The last mix, which feeds the head in place of a final norm.
  Qwen4HyperWeights finalHyper;
  // The PLE table's rows as stored, of pleHeadDimension values; empty when the
  // table streams from its file (--ple-memory), where streamedTable reads
  // the rows of pleFormat a step gathers.
  ops::EmbeddingWeights pleTable;
  uint32_t pleFormat = 0;
  Qwen4PleHash pleHash;
  // Its loop adapter's weights, of a layout with a loop.
  std::optional<Qwen4LoopWeights> loop;
};

// The files of a loop adapter's bundle in its directory: its tensors and the
// record that describes them.
inline constexpr std::string_view kQwen4LoopTensors = "loop_adapter_mlx.safetensors";
inline constexpr std::string_view kQwen4LoopRecord = "loop_adapter_mlx.json";
// The magic of the image its weights load as (qwen4LoopImage).
inline constexpr std::string_view kQwen4LoopMagic = "MDFL0001";

// A loop adapter's bundle, open: the tensor file of the bundle in a
// directory, that file alone, and the SHA-256 of its bytes as opened. What
// checks the bundle against its record, what plans and writes its weights and
// what names them in the weights' fingerprint all read this one open file
// (loopedFor, qwen4LoopImage), so that a file put in its place between a
// start's steps, or another tensor file beside it, is never what loads.
class Qwen4LoopBundle final {
public:
  explicit Qwen4LoopBundle(const std::filesystem::path &directory);
  ~Qwen4LoopBundle();
  [[nodiscard]] const std::filesystem::path &directory() const noexcept;
  [[nodiscard]] const std::string &digest() const noexcept;
  [[nodiscard]] const SafetensorsCheckpoint &tensors() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Throws unless `bundle` holds every tensor the loop of `layout` (a layout
// with a loop) reads, each of its type and shape, its later passes' gates
// among them, and none the forward would leave out (a LoRA's).
void requireQwen4LoopTensors(const Qwen4LoopBundle &bundle, const Qwen4ExpLayout &layout);

// The image of a loop adapter's weights for a target of `layout`, written
// from `bundle` when it loads and again at each restore, and its bytes, which
// a load holds beside the target's images (model/ModelSizing.cpp), zero
// without a loop; and the weights of its sections, in its file's order. Its
// record names the bundle's digest and the loop, which the target's
// fingerprint takes.
[[nodiscard]] ImagePlan qwen4LoopImage(const Qwen4ExpLayout &layout, std::shared_ptr<const Qwen4LoopBundle> bundle);
[[nodiscard]] uint64_t qwen4LoopBytes(const Qwen4ExpLayout &layout);
[[nodiscard]] Qwen4LoopWeights readQwen4LoopWeights(WeightFile &file, const Qwen4ExpLayout &layout);

// The target's weights: its weight layers from its files (layout.stored()),
// and, of a layout with a loop, the loop adapter's from `loopAdapter`.
[[nodiscard]] Qwen4ExpWeights loadQwen4ExpWeights(metal::MetalBackend &backend, Qwen4ExpLayout layout,
                                                  const QwenTargetFiles &files,
                                                  std::shared_ptr<const Qwen4LoopBundle> loopAdapter = {});

// Its files plan as the stock model's (layout.stored()): a loop adds none.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Qwen4ExpLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Qwen4ExpLayout &layout);

// The target layers a draft's capture reads, of the stock model's layer ids
// `ids` (DFlashDraftLayout::targetLayerIds): a looped target's applications
// (Qwen4Loop::draftLayer), the ids themselves without a loop.
void placeDraftCaptures(QwenTargetGeometry &geometry, const Qwen4ExpLayout &layout);

// The family's target (model/Qwen4ExpTarget.hpp), whose prefill commands run
// up to `prefillChunks` chunks; the step scratch a target of its layout keeps
// itself, with the rows of a streamed PLE table of `tableRowBytes` each
// (zero: the table loads); and the projections its hyper-connection mixes,
// QSA indexers and PLE layer dispatch (qwenTargetGeometry).
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);
void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights);
// The rows of its PLE table, when it streams, that a step stages and the
// read-ahead may have queued (SparseRowStoreOptions::stageRows and
// prefetchRows; Qwen4Steps).
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout);

} // namespace splash::model
