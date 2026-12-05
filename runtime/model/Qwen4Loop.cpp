// A loop adapter's weights (model/Qwen4Exp.hpp Qwen4Loop, Qwen4LoopWeights)
// from its bundle: the tensors of loop_adapter_mlx.safetensors, format
// mlx_serve_looped_qwen4_exp_v1, as the adapter's own forward reads them. Its
// record, loop_adapter_mlx.json, is read when the model is described
// (model/ModelDescriptor.mm loopedFor), which opens the bundle, holds its
// tensor file to the record and gives the layout its loop; the weights load
// from that open bundle as one image (model/WeightImages.hpp).

#include "Qwen4Exp.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/GgufTarget.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"

#include <cmath>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {

struct Qwen4LoopBundle::Impl {
  explicit Impl(const std::filesystem::path &file) : tensors(file) {}
  std::filesystem::path directory;
  SafetensorsCheckpoint tensors;
  std::string digest;
};

// The digest is of the bytes the open file holds, which every tensor is then
// read from: a file put in its place later is another file.
Qwen4LoopBundle::Qwen4LoopBundle(const std::filesystem::path &directory)
    : impl_(std::make_unique<Impl>(directory / kQwen4LoopTensors)) {
  impl_->directory = directory;
  const std::vector<std::string> names = impl_->tensors.names("");
  if (names.empty()) throw WeightStoreError("the loop adapter holds no tensors");
  const WeightSource &file = *impl_->tensors.require(names.front()).file;
  std::vector<uint8_t> bytes(file.bytes());
  file.readFile(0, bytes);
  file.checkUnchanged();
  impl_->digest = weightDigest(bytes);
}
Qwen4LoopBundle::~Qwen4LoopBundle() = default;
const std::filesystem::path &Qwen4LoopBundle::directory() const noexcept { return impl_->directory; }
const std::string &Qwen4LoopBundle::digest() const noexcept { return impl_->digest; }
const SafetensorsCheckpoint &Qwen4LoopBundle::tensors() const noexcept { return impl_->tensors; }

namespace {

// A section of the adapter's image: its bytes, and what writes them from the
// bundle's tensors.
struct Section final {
  uint64_t bytes = 0;
  std::function<void(uint8_t *to)> write;
};

// The sections of the image of `layout`'s loop from `bundle`, in the order
// the weights read them (readQwen4LoopWeights): every tensor of the type and
// shape the loop needs, and none in the bundle that the forward here would
// leave out. The adapter's forward with delta_rms_match and s_hat_mode
// rms_match (loopedFor holds its record to both): a norm's multipliers are
// stored 1 below them; a projection's BF16 values transposed, as the forward
// multiplies rows by it; the entry's blend as its tanh; and its gain, a
// mixer's gain and a mixer's scale less one raw, applied through tanh.
std::vector<Section> planSections(const Qwen4LoopBundle &bundle, const Qwen4ExpLayout &layout) {
  const Qwen4Loop &loop = layout.loop;
  if (!loop.looped()) throw WeightStoreError("the layout has no loop");
  const SafetensorsCheckpoint &tensors = bundle.tensors();
  const uint32_t streams = layout.streamWidth(), rank = loop.rank;
  std::set<std::string> unread;
  for (std::string &name : tensors.names("")) unread.insert(std::move(name));
  const auto source = [&](const std::string &name, std::string_view dtype, std::vector<uint64_t> shape, uint64_t bytes) {
    const SourceTensor &tensor = tensors.require(name);
    if (tensor.dtype != dtype || tensor.shape != shape || tensor.bytes != bytes)
      throw WeightStoreError("loop adapter tensor type or shape does not match: " + name);
    unread.erase(name);
    return &tensor;
  };
  const uint64_t gateBytes = uint64_t{streams} * sizeof(float);
  const auto floats = [&](const std::string &name) {
    return source(name, "F32", {layout.hyperConnections, layout.hiddenSize}, gateBytes);
  };
  std::vector<Section> sections;
  const auto norm = [&](const std::string &name) {
    sections.push_back({gateBytes, [tensor = floats(name), gateBytes](uint8_t *to) {
                          tensor->read(0, {to, gateBytes});
                          for (uint64_t at = 0; at < gateBytes; at += sizeof(float)) {
                            float value;
                            std::memcpy(&value, to + at, sizeof(float));
                            value += 1.0F;
                            std::memcpy(to + at, &value, sizeof(float));
                          }
                        }});
  };
  // outputSize x inputSize BF16 rows, of values stored [inputSize, outputSize].
  const auto projection = [&](const std::string &name, uint64_t outputSize, uint64_t inputSize) {
    const uint64_t bytes = outputSize * inputSize * kBFloat16Bytes;
    sections.push_back(
        {bytes, [tensor = source(name, "BF16", {inputSize, outputSize}, bytes), outputSize, inputSize, bytes](uint8_t *to) {
           std::vector<uint16_t> stored(outputSize * inputSize);
           tensor->read(0, {reinterpret_cast<uint8_t *>(stored.data()), bytes});
           for (uint64_t input = 0; input < inputSize; ++input)
             for (uint64_t output = 0; output < outputSize; ++output)
               std::memcpy(to + (output * inputSize + input) * kBFloat16Bytes, &stored[input * outputSize + output],
                           kBFloat16Bytes);
         }});
  };
  // A pass's two gates of a stream value each, `first` then `second`, each
  // through its map.
  using Map = float (*)(float);
  const auto gates = [&](const std::string &first, Map mapFirst, const std::string &second, Map mapSecond) {
    sections.push_back({2 * gateBytes, [first = floats(first), mapFirst, second = floats(second), mapSecond,
                                        gateBytes](uint8_t *to) {
                          first->read(0, {to, gateBytes});
                          second->read(0, {to + gateBytes, gateBytes});
                          for (uint64_t at = 0; at < 2 * gateBytes; at += sizeof(float)) {
                            float value;
                            std::memcpy(&value, to + at, sizeof(float));
                            value = (at < gateBytes ? mapFirst : mapSecond)(value);
                            std::memcpy(to + at, &value, sizeof(float));
                          }
                        }});
  };
  const Map identity = [](float value) { return value; };
  const Map squash = [](float value) { return std::tanh(value); };
  const Map scale = [](float value) { return 1.0F + std::tanh(value - 1.0F); };
  const std::string entry = "workspace_entry.";
  norm(entry + "norm_s.weight");
  norm(entry + "norm_a.weight");
  projection(entry + "entry_a_t", rank, 2 * uint64_t{streams});
  projection(entry + "entry_b_t", streams, rank);
  for (uint32_t pass = 1; pass < loop.passes; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + "." + entry;
    gates(prefix + "gs_tanh", identity, prefix + "gm", squash);
  }
  for (uint32_t layer = 0; layer < layout.weightLayers(); ++layer) {
    if (!(loop.mixerLayers >> layer & 1)) continue;
    const std::string mixer = "mixer." + std::to_string(layer) + ".";
    norm(mixer + "norm.weight");
    projection(mixer + "mix_a_t", rank, streams);
    projection(mixer + "mix_b_t", streams, rank);
    for (uint32_t pass = 1; pass < loop.passes; ++pass) {
      const std::string prefix = "pass." + std::to_string(pass) + "." + mixer;
      gates(prefix + "one_plus_dkappa", scale, prefix + "gamma", squash);
    }
  }
  // A bundle of more passes than the layout runs holds their gates, and each
  // raw gate's stored tanh beside it: none of them a tensor the forward
  // applies beyond what was read.
  for (uint32_t pass = 1; pass <= kMaximumLoopPasses; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + ".";
    for (const char *gate : {"gs_tanh", "gm", "gm_tanh"}) unread.erase(prefix + entry + gate);
    for (uint32_t layer = 0; layer < layout.weightLayers(); ++layer)
      if (loop.mixerLayers >> layer & 1)
        for (const char *gate : {"one_plus_dkappa", "one_plus_dkappa_tanh", "gamma", "gamma_tanh"})
          unread.erase(prefix + "mixer." + std::to_string(layer) + "." + gate);
  }
  if (!unread.empty())
    throw WeightStoreError("the loop adapter holds a tensor its forward here does not apply: " + *unread.begin());
  return sections;
}

constexpr uint64_t kHeaderBytes = std::tuple_size_v<decltype(weightFileHeader({}, 0, 0))>;

// The image's bytes: its header, then each section from a section boundary.
uint64_t imageBytes(const std::vector<Section> &sections) {
  uint64_t bytes = kHeaderBytes;
  for (const Section &section : sections) bytes = alignWeightOffset(bytes) + section.bytes;
  return alignWeightOffset(bytes);
}

// The bytes of a loop's image by the layout alone, as planSections lays it
// out: the entry's two norms, projections and gates, then each mixer's norm,
// projections and gates.
uint64_t imageBytes(const Qwen4ExpLayout &layout) {
  const uint64_t streams = layout.streamWidth(), rank = layout.loop.rank, later = layout.loop.passes - 1;
  const uint64_t norm = alignWeightOffset(streams * sizeof(float)), gates = alignWeightOffset(2 * streams * sizeof(float));
  const uint64_t up = alignWeightOffset(streams * rank * kBFloat16Bytes);
  return alignWeightOffset(kHeaderBytes) + 2 * norm + alignWeightOffset(rank * 2 * streams * kBFloat16Bytes) + up +
         later * gates + layout.loop.mixers() * (norm + alignWeightOffset(rank * streams * kBFloat16Bytes) + up + later * gates);
}

} // namespace

void requireQwen4LoopTensors(const Qwen4LoopBundle &bundle, const Qwen4ExpLayout &layout) {
  if (imageBytes(planSections(bundle, layout)) != imageBytes(layout))
    throw WeightStoreError("the loop adapter's tensors do not fill its image");
}

uint64_t qwen4LoopBytes(const Qwen4ExpLayout &layout) { return layout.loop.looped() ? imageBytes(layout) : 0; }

// The image is written from the open bundle each time its memory is restored,
// and holds the bundle open; its record names the bundle's digest and the
// loop it runs, so that the weights' fingerprint is another for another
// adapter, other passes or another draft pass.
ImagePlan qwen4LoopImage(const Qwen4ExpLayout &layout, std::shared_ptr<const Qwen4LoopBundle> bundle) {
  if (!bundle) throw WeightStoreError("a looped Qwen4 layout without its adapter's bundle");
  auto sections = std::make_shared<const std::vector<Section>>(planSections(*bundle, layout));
  const auto header = weightFileHeader(kQwen4LoopMagic, 0, 0);
  const Qwen4Loop &loop = layout.loop;
  ImagePlan image;
  image.component = "loop/adapter.bin";
  image.magic = std::string(kQwen4LoopMagic);
  image.bytes = imageBytes(*sections);
  image.planned =
      std::make_shared<const std::vector<gguf::Fill>>(std::vector<gguf::Fill>{{0, {header.begin(), header.end()}}});
  image.formats = "loop adapter sha256 " + bundle->digest() + " layers " + std::to_string(loop.firstLayer) + "-" +
                  std::to_string(loop.endLayer) + " passes " + std::to_string(loop.passes) + " draft " +
                  std::to_string(loop.draftPass);
  image.write = [sections, bundle, header](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
    std::vector<std::pair<uint64_t, uint64_t>> extents{{0, header.size()}};
    std::memcpy(bytes.data(), header.data(), header.size());
    uint64_t offset = header.size();
    for (const Section &section : *sections) {
      offset = alignWeightOffset(offset);
      if (offset + section.bytes > bytes.size()) throw WeightStoreError("the loop adapter's image is truncated");
      section.write(bytes.data() + offset);
      extents.emplace_back(offset, section.bytes);
      offset += section.bytes;
    }
    zeroUnwritten(bytes, std::move(extents));
    bundle->tensors().checkUnchanged();
  };
  return image;
}

Qwen4LoopWeights readQwen4LoopWeights(WeightFile &file, const Qwen4ExpLayout &layout) {
  const Qwen4Loop &loop = layout.loop;
  const uint32_t streams = layout.streamWidth(), rank = loop.rank;
  const uint64_t gateBytes = uint64_t{2} * streams * sizeof(float);
  const auto norm = [&](std::string_view label) { return readNorm(file, streams, true, label); };
  const auto projection = [&](uint32_t outputSize, uint32_t inputSize, std::string_view label) {
    return ops::Projection{
        outputSize, inputSize,
        ops::BlockWeights{{ops::QuantizedSegment::rows(
            GGUF_FMT_BF16, outputSize, inputSize,
            file.section(uint64_t{outputSize} * inputSize * kBFloat16Bytes, label))}}};
  };
  Qwen4LoopWeights weights;
  weights.previousNorm = norm("entry-previous-norm");
  weights.anchorNorm = norm("entry-anchor-norm");
  weights.entryDown = projection(rank, 2 * streams, "entry-down");
  weights.entryUp = projection(streams, rank, "entry-up");
  for (uint32_t pass = 1; pass < loop.passes; ++pass) weights.entryGates.push_back(file.section(gateBytes, "entry-gates"));
  for (uint32_t mixer = 0; mixer < loop.mixers(); ++mixer) {
    Qwen4LoopMixerWeights &mix = weights.mixers.emplace_back();
    mix.norm = norm("mixer-norm");
    mix.down = projection(rank, streams, "mixer-down");
    mix.up = projection(streams, rank, "mixer-up");
    for (uint32_t pass = 1; pass < loop.passes; ++pass) mix.gates.push_back(file.section(gateBytes, "mixer-gates"));
  }
  return weights;
}

GgufTargetPlan ggufTargetPlan(const Qwen4ExpLayout &layout) {
  return ggufTargetPlan<Qwen4ExpLayout>(layout.stored());
}

SafetensorsTargetPlan safetensorsTargetPlan(const Qwen4ExpLayout &layout) {
  return safetensorsTargetPlan<Qwen4ExpLayout>(layout.stored());
}

void placeDraftCaptures(QwenTargetGeometry &geometry, const Qwen4ExpLayout &layout) {
  for (uint32_t slot = 0; slot < geometry.captureLayerCount && slot < geometry.captureLayerValues.size(); ++slot)
    geometry.captureLayerValues[slot] =
        layout.loop.draftLayer(geometry.captureLayerValues[slot], layout.draftReadsNextMix);
}

} // namespace splash::model
