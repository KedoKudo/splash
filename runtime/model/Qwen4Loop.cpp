// A loop adapter's weights (model/Qwen4Exp.hpp Qwen4Loop, Qwen4LoopWeights)
// from its bundle: the tensors of loop_adapter_mlx.safetensors, format
// mlx_serve_looped_qwen4_exp_v1, as the adapter's own forward reads them. Its
// record, loop_adapter_mlx.json, is read when the model is described
// (model/ModelDescriptor.mm loopedFor), which gives the layout its loop.

#include "Qwen4Exp.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/GgufTarget.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"

#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

constexpr uint64_t kBfloat16Bytes = 2;

// A bundle's tensors, each read once: what is left unread when the weights
// are complete is a tensor the forward here does not apply.
class Bundle final {
public:
  explicit Bundle(const std::filesystem::path &directory) : checkpoint_(directory) {
    for (std::string &name : checkpoint_.names("")) unread_.insert(std::move(name));
  }

  // The values of tensor `name`, of `dtype` and `shape`.
  template <class T>
  [[nodiscard]] std::vector<T> read(const std::string &name, std::string_view dtype, std::vector<uint64_t> shape) {
    const SourceTensor &tensor = checkpoint_.require(name);
    uint64_t count = 1;
    for (const uint64_t extent : shape) count *= extent;
    if (tensor.dtype != dtype || tensor.shape != shape || tensor.bytes != count * sizeof(T))
      throw WeightStoreError("loop adapter tensor type or shape does not match: " + name);
    std::vector<T> values(count);
    tensor.read(0, std::span(reinterpret_cast<uint8_t *>(values.data()), count * sizeof(T)));
    unread_.erase(name);
    return values;
  }
  // Leaves a tensor the forward does not read: a stored tanh of a gate it
  // reads raw.
  void skip(const std::string &name) { unread_.erase(name); }
  void finish() const {
    if (!unread_.empty())
      throw WeightStoreError("the loop adapter holds a tensor its forward here does not apply: " + *unread_.begin());
    checkpoint_.checkUnchanged();
  }

private:
  SafetensorsCheckpoint checkpoint_;
  std::set<std::string> unread_;
};

// The adapter's weights are one allocation, each tensor from a boundary of
// kTensorAlignment bytes in it, as an image's sections are.
constexpr uint64_t kTensorAlignment = 16384;
constexpr uint64_t aligned(uint64_t bytes) {
  return (bytes + kTensorAlignment - 1) / kTensorAlignment * kTensorAlignment;
}

// The bytes of the tensors a loop's weights hold: its norms, the entry's and
// its mixers', its low-rank projections (BF16) and each later pass's gates.
struct LoopBytes final {
  uint64_t norm = 0, entryDown = 0, up = 0, mixerDown = 0, gates = 0;
  uint32_t mixers = 0, passes = 0;

  explicit LoopBytes(const Qwen4ExpLayout &layout)
      : norm(aligned(uint64_t{layout.streamWidth()} * sizeof(float))),
        entryDown(aligned(uint64_t{layout.loop.rank} * 2 * layout.streamWidth() * kBfloat16Bytes)),
        up(aligned(uint64_t{layout.streamWidth()} * layout.loop.rank * kBfloat16Bytes)),
        mixerDown(aligned(uint64_t{layout.loop.rank} * layout.streamWidth() * kBfloat16Bytes)),
        gates(aligned(uint64_t{2} * layout.streamWidth() * sizeof(float))), mixers(layout.loop.mixers()),
        passes(layout.loop.passes) {}
  [[nodiscard]] uint64_t total() const noexcept {
    return 2 * norm + entryDown + up + (passes - 1) * gates + mixers * (norm + mixerDown + up + (passes - 1) * gates);
  }
};

// Places the adapter's tensors in its allocation, in the order they load.
class Placement final {
public:
  Placement(metal::MetalBackend &backend, uint64_t bytes)
      : backend_(backend), buffer_(backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "loop-adapter")) {}

  template <class T> [[nodiscard]] metal::MetalBuffer place(const std::vector<T> &values) {
    const uint64_t bytes = values.size() * sizeof(T);
    if (cursor_ + bytes > buffer_.sizeBytes()) throw WeightStoreError("the loop adapter's tensors pass its allocation");
    metal::MetalBuffer view = backend_.view(buffer_, cursor_, bytes);
    std::memcpy(view.contents(), values.data(), bytes);
    cursor_ += aligned(bytes);
    return view;
  }
  [[nodiscard]] bool full() const noexcept { return cursor_ == buffer_.sizeBytes(); }

private:
  metal::MetalBackend &backend_;
  metal::MetalBuffer buffer_;
  uint64_t cursor_ = 0;
};

// A norm's multipliers: the bundle stores each 1 below it.
ops::NormWeights norm(Placement &placement, Bundle &bundle, const std::string &name, const Qwen4ExpLayout &layout) {
  std::vector<float> values = bundle.read<float>(name, "F32", {layout.hyperConnections, layout.hiddenSize});
  for (float &value : values) value += 1.0F;
  return {placement.place(values), true};
}

// A projection of outputSize x inputSize whose BF16 values the bundle stores
// transposed, [inputSize, outputSize] (the forward multiplies rows by it), or
// as they are: a float segment of BF16 rows.
ops::Projection projection(Placement &placement, Bundle &bundle, const std::string &name, uint32_t outputSize,
                           uint32_t inputSize, bool transposed) {
  const std::vector<uint64_t> shape =
      transposed ? std::vector<uint64_t>{inputSize, outputSize} : std::vector<uint64_t>{outputSize, inputSize};
  const std::vector<uint16_t> stored = bundle.read<uint16_t>(name, "BF16", shape);
  std::vector<uint16_t> rows(stored.size());
  if (transposed) {
    for (uint64_t input = 0; input < inputSize; ++input)
      for (uint64_t output = 0; output < outputSize; ++output)
        rows[output * inputSize + input] = stored[input * outputSize + output];
  } else {
    rows = stored;
  }
  static_assert(sizeof(uint16_t) == kBfloat16Bytes);
  return {outputSize, inputSize,
          ops::BlockWeights{
              {ops::QuantizedSegment::rows(GGUF_FMT_BF16, outputSize, inputSize, placement.place(rows))}}};
}

// A pass's two gates of a stream value each, `first` then `second`, each
// through `map`.
template <class First, class Second>
metal::MetalBuffer gates(Placement &placement, Bundle &bundle, const Qwen4ExpLayout &layout,
                         const std::string &first, First mapFirst, const std::string &second, Second mapSecond) {
  const std::vector<uint64_t> shape{layout.hyperConnections, layout.hiddenSize};
  std::vector<float> values = bundle.read<float>(first, "F32", shape);
  for (float &value : values) value = mapFirst(value);
  std::vector<float> rest = bundle.read<float>(second, "F32", shape);
  for (float &value : rest) value = mapSecond(value);
  values.insert(values.end(), rest.begin(), rest.end());
  return placement.place(values);
}

} // namespace

// The adapter's forward with delta_rms_match and s_hat_mode rms_match
// (loopedFor holds its record to both): the entry's blend is stored as its
// tanh, and its gain, a mixer's gain and a mixer's scale less one are stored
// raw and applied through tanh.
Qwen4LoopWeights loadQwen4LoopWeights(metal::MetalBackend &backend, const Qwen4ExpLayout &layout,
                                      const std::filesystem::path &directory, WeightFileRecord &record) {
  const Qwen4Loop &loop = layout.loop;
  if (!loop.looped()) throw WeightStoreError("the layout has no loop");
  const uint32_t streams = layout.streamWidth(), rank = loop.rank;
  Bundle bundle(directory);
  Placement placement(backend, LoopBytes(layout).total());
  const auto identity = [](float value) { return value; };
  const auto squash = [](float value) { return std::tanh(value); };
  const auto scale = [](float value) { return 1.0F + std::tanh(value - 1.0F); };
  Qwen4LoopWeights weights;
  const std::string entry = "workspace_entry.";
  weights.previousNorm = norm(placement, bundle, entry + "norm_s.weight", layout);
  weights.anchorNorm = norm(placement, bundle, entry + "norm_a.weight", layout);
  weights.entryDown = projection(placement, bundle, entry + "entry_a_t", rank, 2 * streams, true);
  weights.entryUp = projection(placement, bundle, entry + "entry_b_t", streams, rank, true);
  for (uint32_t pass = 1; pass < loop.passes; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + "." + entry;
    weights.entryGates.push_back(gates(placement, bundle, layout, prefix + "gs_tanh", identity, prefix + "gm", squash));
  }
  for (uint32_t layer = 0; layer < layout.weightLayers(); ++layer) {
    if (!(loop.mixerLayers >> layer & 1)) continue;
    const std::string mixer = "mixer." + std::to_string(layer) + ".";
    Qwen4LoopMixerWeights &mix = weights.mixers.emplace_back();
    mix.norm = norm(placement, bundle, mixer + "norm.weight", layout);
    mix.down = projection(placement, bundle, mixer + "mix_a_t", rank, streams, true);
    mix.up = projection(placement, bundle, mixer + "mix_b_t", streams, rank, true);
    for (uint32_t pass = 1; pass < loop.passes; ++pass) {
      const std::string prefix = "pass." + std::to_string(pass) + "." + mixer;
      mix.gates.push_back(
          gates(placement, bundle, layout, prefix + "one_plus_dkappa", scale, prefix + "gamma", squash));
    }
  }
  // A bundle of more passes than the layout runs holds their gates, and each
  // raw gate's stored tanh beside it.
  for (uint32_t pass = 1; pass < 64; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + ".";
    for (const char *gate : {"gs_tanh", "gm", "gm_tanh"}) bundle.skip(prefix + entry + gate);
    for (uint32_t layer = 0; layer < layout.weightLayers(); ++layer)
      if (loop.mixerLayers >> layer & 1)
        for (const char *gate : {"one_plus_dkappa", "one_plus_dkappa_tanh", "gamma", "gamma_tanh"})
          bundle.skip(prefix + "mixer." + std::to_string(layer) + "." + gate);
  }
  bundle.finish();
  if (!placement.full()) throw WeightStoreError("the loop adapter's tensors do not fill its allocation");

  // The record of the tensor file: its digest, and the loop it runs.
  const WeightSource file(directory / kQwen4LoopTensors);
  std::vector<uint8_t> bytes(file.bytes());
  file.readFile(0, bytes);
  file.checkUnchanged();
  record = {.relativePath = "loop/" + std::string(kQwen4LoopTensors),
            .magic = "loop",
            .declaredBytes = bytes.size(),
            .contentIdentity = weightDigest(bytes),
            .formats = "layers " + std::to_string(loop.firstLayer) + "-" + std::to_string(loop.endLayer) + " passes " +
                       std::to_string(loop.passes) + " draft " + std::to_string(loop.draftPass)};
  return weights;
}

uint64_t qwen4LoopBytes(const Qwen4ExpLayout &layout) {
  return layout.loop.looped() ? LoopBytes(layout).total() : 0;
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
