// A loop adapter of a Qwen4 target (model/Qwen4Exp.hpp Qwen4Loop,
// model/Qwen4Loop.cpp, model/ModelDescriptor.mm loopedFor), on a bundle of
// seeded tensors at Qwen4-35B-A3B's shape that the test writes:
// - loopedFor: the bundle's record as the target's loop, its applications as
//   the target's layers, the KV and state layouts they make, the passes its
//   bundle was exported for by default and the fewer a start may name, the
//   draft's pass, one pass the stock model, and where the draft's captures
//   land; a bundle exported for fewer passes than its adapter was trained
//   for, which holds no gates of the passes past its own; the options a
//   start names it by, to their bounds; and its refusals: a record of
//   another format or forward, passes past the exported ones, a tensor the
//   loop reads missing or of another shape, a tensor its forward leaves out,
//   a tensor file that is not the one the record names, a family without
//   loop adapters;
// - one source: the descriptor holds the bundle's tensor file open, so that
//   a tensor file beside it is not read and a file put in its place later
//   neither loads nor changes the digest the weights' record names;
// - the bundle's weights as an image (qwen4LoopImage) of the size a load is
//   planned with, which reserves no memory and reads nothing while the
//   weights are released, gives its memory back on a release and is written
//   again, the same bytes, on a restore;
// - those weights through the bridge the target runs before each layer
//   (addQwen4LoopBridge), against the adapter's forward in fp64 from the
//   bundle's stored tensors: the anchor's copy, each later pass's workspace
//   entry and each of its cross-pass mixers, on a prompt chunk's plans and a
//   decode step's, and nothing before any other layer.
//
//   qwen4-loop METALLIB
//   qwen4-loop METALLIB BUNDLE ROWS OUTPUT
//
// With a bundle, for a parity check against another implementation of the
// adapter on the same rows: ROWS holds fp32 rows of three stream widths each
// (the anchor, the streams the pass before left, a pass's own streams), and
// OUTPUT receives, for each later pass of the bundle in order, the rows its
// workspace entry starts the pass with, then the rows each of its mixers
// leaves of the pass's own streams, in layer order, fp32.
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4ExpTarget.hpp"
#include "model/Qwen4Steps.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::rejects;
using splash::test::require;
namespace model = splash::model;
namespace ops = splash::ops;

int failures = 0;
void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

// The target the bundle loops: Qwen4-35B-A3B, whose released adapter loops
// layers 12 to 27. The fixture's rank is 32 and its mixers are two.
constexpr model::Qwen4ExpLayout kStock = model::kQwen4_35BLayout;
constexpr uint32_t kHidden = kStock.hiddenSize, kStreams = kStock.hyperConnections, kWidth = kHidden * kStreams;
constexpr uint32_t kRank = 32, kFirst = 12, kEnd = 28, kTrained = 3;
constexpr std::array<uint32_t, 2> kMixers{15, 27};

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}
float f32(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

// A bundle's tensors as stored: F32 values, or BF16 values as the fp32 each
// rounds to.
struct Stored final {
  std::string dtype;
  std::vector<uint64_t> shape;
  std::vector<float> values;
};
using Tensors = std::map<std::string, Stored>;

std::vector<float> randoms(std::mt19937 &rng, size_t count, float scale, float mean = 0.0f) {
  std::normal_distribution<float> distribution(mean, scale);
  std::vector<float> values(count);
  for (float &value : values) value = distribution(rng);
  return values;
}

// The fixture's tensors: norms a little off one, projections of a
// checkpoint's size, and gates large enough that the tanh the forward applies
// to them, and every term of the entry and the mixers, moves the rows well
// past the checks' bound.
Tensors fixtureTensors(uint32_t passes = kTrained) {
  std::mt19937 rng(20261205);
  Tensors tensors;
  const auto floats = [&](const std::string &name, float scale, float mean = 0.0f) {
    tensors[name] = {"F32", {kStreams, kHidden}, randoms(rng, kWidth, scale, mean)};
  };
  const auto projection = [&](const std::string &name, uint64_t rows, uint64_t columns, float scale) {
    std::vector<float> values = randoms(rng, rows * columns, scale);
    for (float &value : values) value = f32(bf16(value));
    tensors[name] = {"BF16", {rows, columns}, std::move(values)};
  };
  const auto squashed = [&](const std::string &name) {
    Stored stored = tensors.at(name);
    for (float &value : stored.values) value = std::tanh(value);
    tensors[name + "_tanh"] = std::move(stored);
  };
  floats("workspace_entry.norm_s.weight", 0.05f);
  floats("workspace_entry.norm_a.weight", 0.05f);
  projection("workspace_entry.entry_a_t", 2 * kWidth, kRank, 0.02f);
  projection("workspace_entry.entry_b_t", kRank, kWidth, 0.2f);
  for (const uint32_t layer : kMixers) {
    const std::string mixer = "mixer." + std::to_string(layer) + ".";
    floats(mixer + "norm.weight", 0.05f);
    projection(mixer + "mix_a_t", kWidth, kRank, 0.02f);
    projection(mixer + "mix_b_t", kRank, kWidth, 0.2f);
  }
  for (uint32_t pass = 1; pass < passes; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + ".";
    floats(prefix + "workspace_entry.gs_tanh", 0.2f);
    floats(prefix + "workspace_entry.gm", 0.5f);
    squashed(prefix + "workspace_entry.gm");
    for (const uint32_t layer : kMixers) {
      const std::string mixer = prefix + "mixer." + std::to_string(layer) + ".";
      floats(mixer + "one_plus_dkappa", 0.4f, 1.0f);
      // Stored as 1 + tanh(value - 1).
      Stored scale = tensors.at(mixer + "one_plus_dkappa");
      for (float &value : scale.values) value = 1.0f + std::tanh(value - 1.0f);
      tensors[mixer + "one_plus_dkappa_tanh"] = std::move(scale);
      floats(mixer + "gamma", 0.5f);
      squashed(mixer + "gamma");
    }
  }
  return tensors;
}

// A record's keys, each its JSON value as written.
using Record = std::map<std::string, std::string>;
Record fixtureRecord(uint32_t passes = kTrained) {
  return {{"format", "\"mlx_serve_looped_qwen4_exp_v1\""},
          {"num_passes", std::to_string(passes)},
          {"max_trained_passes", std::to_string(kTrained)},
          {"core_start", std::to_string(kFirst)},
          {"core_end", std::to_string(kEnd)},
          {"hc_count", std::to_string(kStreams)},
          {"hidden_size", std::to_string(kHidden)},
          {"mixer_layers", "[15, 27]"},
          {"mixer_source", "\"core_exit\""},
          {"s_hat_mode", "\"rms_match\""},
          {"delta_rms_match", "true"},
          {"strip_zero_loras", "true"},
          {"coda_lora_layers", "0"},
          {"coda_gate_lora_rank", "0"},
          {"loop_cd_omega", "0.0"},
          {"has_dflash_bridges", "false"},
          {"dtype", "\"bfloat16\""}};
}

// Writes a bundle of `tensors` and `record` into `directory`, the record
// naming the tensor file's digest unless it states another.
void writeBundle(const std::filesystem::path &directory, const Tensors &tensors, Record record) {
  std::filesystem::remove_all(directory);
  std::vector<splash::test::SyntheticTensor> shard;
  for (const auto &[name, stored] : tensors) {
    std::vector<uint8_t> data(stored.values.size() * (stored.dtype == "F32" ? 4 : 2));
    for (size_t at = 0; at < stored.values.size(); ++at) {
      if (stored.dtype == "F32") {
        std::memcpy(data.data() + 4 * at, &stored.values[at], 4);
      } else {
        const uint16_t bits = bf16(stored.values[at]);
        std::memcpy(data.data() + 2 * at, &bits, 2);
      }
    }
    shard.push_back({name, stored.dtype, stored.shape, std::move(data)});
  }
  const std::filesystem::path file = directory / model::kQwen4LoopTensors;
  splash::test::writeSyntheticShard(file, shard);
  if (!record.contains("sha256")) {
    std::ifstream in(file, std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    record["sha256"] = "\"" + model::weightDigest(bytes) + "\"";
  }
  std::string text = "{";
  for (const auto &[key, value] : record) text += (text.size() > 1 ? ", \"" : "\"") + key + "\": " + value;
  std::ofstream(directory / model::kQwen4LoopRecord) << text << "}\n";
}

// Puts another tensor file, of `tensors` with a gate's sign turned (written
// as the bundle of root/other), in the place of the tensor file of the bundle
// in `directory`, whose record stays.
void replaceTensors(const std::filesystem::path &root, const std::filesystem::path &directory, const Tensors &tensors) {
  Tensors other = tensors;
  for (float &value : other.at("pass.1.workspace_entry.gm").values) value = -value;
  writeBundle(root / "other", other, fixtureRecord());
  std::filesystem::rename(directory / model::kQwen4LoopTensors, directory / "first.bin");
  std::filesystem::copy_file(root / "other" / model::kQwen4LoopTensors, directory / model::kQwen4LoopTensors);
}

model::ModelDescriptor stockDescriptor() {
  return model::makeModelDescriptor("qwen4-35b-a3b", model::TargetLayout{kStock}, splash::test::qwen4_35bDraft(),
                                    ops::VisionLayout{.outputHiddenSize = kHidden}, model::TargetSource::Gguf,
                                    model::VisionSource::None);
}

const model::Qwen4ExpLayout &layoutOf(const model::ModelDescriptor &descriptor) {
  return std::get<model::Qwen4ExpLayout>(descriptor.target);
}

void descriptorTest(const std::filesystem::path &root, const Tensors &tensors) {
  const std::filesystem::path bundle = root / "bundle";
  writeBundle(bundle, tensors, fixtureRecord());
  const model::ModelDescriptor stock = stockDescriptor();
  require(stock.valid(), "the stock descriptor is valid");
  const model::ModelDescriptor looped = model::loopedFor(stock, bundle, {});
  const model::Qwen4Loop expected{.firstLayer = kFirst, .endLayer = kEnd, .passes = 3, .mixerLayers = 0x800'8000,
                                  .rank = kRank, .draftPass = 2};
  check(looped.valid() && layoutOf(looped).loop == expected && layoutOf(looped).layers == 72 &&
            layoutOf(looped).stored() == kStock && looped.loopAdapter && looped.loopAdapter->directory() == bundle,
        "looped: the record's loop at the passes its bundle was exported for, 72 applications as layers");
  check(looped.targetKvLayout.attentionLayers == 18 && looped.stateLayout.target.layers == 54 &&
            looped.stateLayout.target.auxiliaryBytes ==
                kStock.pleHistoryBytes() + 18 * (kStock.indexerPendingBytes() / 10) &&
            looped.capabilities.maximumContextTokens == stock.capabilities.maximumContextTokens &&
            looped.sourceIdentity == stock.sourceIdentity,
        "looped: KV of 18 attention layers, state of 54 GDN layers and 18 layers' pending keys");
  const model::ModelDescriptor two = model::loopedFor(stock, bundle, {.passes = 2});
  const model::ModelDescriptor first = model::loopedFor(stock, bundle, {.passes = 3, .draftPass = 0});
  check(layoutOf(two).layers == 56 && layoutOf(two).loop.passes == 2 && layoutOf(two).loop.draftPass == 1 &&
            layoutOf(first).loop.draftPass == 0 && layoutOf(first).layers == 72,
        "looped: the passes and the draft's pass a start names");
  const model::ModelDescriptor one = model::loopedFor(stock, bundle, {.passes = 1});
  check(one.target == stock.target && !one.loopAdapter && one.targetKvLayout == stock.targetKvLayout,
        "looped: one pass is the stock model");

  // A bundle exported for two passes of the three its adapter was trained
  // for, as the adapter's publisher releases one: it holds the first later
  // pass's gates alone, runs two passes by default and no more.
  const std::filesystem::path exported = root / "exported-two";
  writeBundle(exported, fixtureTensors(2), fixtureRecord(2));
  const model::ModelDescriptor fewer = model::loopedFor(stock, exported, {});
  check(layoutOf(fewer).loop.passes == 2 && layoutOf(fewer).loop.draftPass == 1 && layoutOf(fewer).layers == 56 &&
            fewer.valid(),
        "looped: a bundle exported for two of three trained passes runs two by default");
  rejects([&] { static_cast<void>(model::loopedFor(stock, exported, {.passes = 3})); }, "runs 2 to 2 passes",
          "a pass past the exported ones was accepted");
  // A record that states passes whose gates its tensor file lacks.
  writeBundle(root / "refused", fixtureTensors(2), fixtureRecord(3));
  rejects([&] { static_cast<void>(model::loopedFor(stock, root / "refused", {})); },
          "missing source tensor: pass.2.", "a bundle without its third pass's gates was accepted");
  Record untrained = fixtureRecord(3);
  untrained["max_trained_passes"] = "2";
  writeBundle(root / "refused", tensors, untrained);
  rejects([&] { static_cast<void>(model::loopedFor(stock, root / "refused", {})); },
          "states no passes its adapter was trained for", "passes past the trained ones were accepted");

  // The options a start names the adapter by, as a command line holds them.
  const std::string directory = bundle.string();
  std::vector<const char *> line{"splash",          "serve-native",    "/models/root",      "auto", "auto",
                                 "--loop-adapter",  directory.c_str(), "--kv-format",       "bf16", "--loop-passes",
                                 "2",               "--loop-draft-pass", "0"};
  const model::LoopOptions options = model::takeLoopOptions(line);
  const model::ModelDescriptor named = model::loopedFor(stock, options);
  check(line.size() == 7 && std::string_view(line[5]) == "--kv-format" && std::string_view(line[6]) == "bf16" &&
            layoutOf(named).loop.passes == 2 && layoutOf(named).loop.draftPass == 0 &&
            named.loopAdapter->directory() == bundle &&
            model::loopedFor(stock, model::LoopOptions{}).target == stock.target,
        "looped: the options a start names leave its line, and the stock model without them");
  // Their bounds, the most passes a loop runs (kMaximumLoopPasses), and an
  // option without its value or its adapter.
  const auto option = [&](std::vector<const char *> arguments) {
    return model::loopedFor(stock, model::takeLoopOptions(arguments));
  };
  const auto refusedOption = [&](std::vector<const char *> arguments, std::string_view expected) {
    rejects([&] { static_cast<void>(option(arguments)); }, expected, "a loop option's value was accepted");
  };
  model::LoopOptions most;
  require(model::takeLoopOption("--loop-passes", "63", most) && model::takeLoopOption("--loop-draft-pass", "62", most) &&
              most.refused.empty() && most.setting.passes == model::kMaximumLoopPasses &&
              most.setting.draftPass == model::kMaximumLoopPasses - 1,
          "the most passes and the last draft pass were not taken");
  for (const char *passes : {"0", "64", "-1", "three", ""})
    refusedOption({"--loop-adapter", directory.c_str(), "--loop-passes", passes}, "--loop-passes requires a count of passes");
  for (const char *pass : {"63", "-1", "last", ""})
    refusedOption({"--loop-adapter", directory.c_str(), "--loop-draft-pass", pass},
                  "--loop-draft-pass requires a pass of the loop, from 0");
  refusedOption({"--loop-adapter", directory.c_str(), "--loop-passes"}, "--loop-passes requires a count of passes");
  refusedOption({"--loop-adapter"}, "--loop-adapter requires a directory");
  refusedOption({"--loop-passes", "3"}, "--loop-passes and --loop-draft-pass require --loop-adapter");
  refusedOption({"--loop-draft-pass", "0"}, "--loop-passes and --loop-draft-pass require --loop-adapter");
  check(!option({"--loop-adapter", "/srv/none", "--loop-passes", "1"}).loopAdapter,
        "looped: the options' bounds and refusals, and one pass the stock model whatever the adapter");

  // One source. A second tensor file beside the bundle's, here one that
  // holds a LoRA, is not the bundle's: nothing reads it. A file put in the
  // tensor file's place after the model is described does not change what
  // the descriptor holds: its bundle stays the file it opened, of the digest
  // it checked, and the directory no longer passes its record.
  const std::filesystem::path beside = root / "beside";
  writeBundle(beside, tensors, fixtureRecord());
  splash::test::writeSyntheticShard(beside / "extra.safetensors",
                                    {{"pass.1.layers.12.linear_attn.in_proj_qkv.a_t", "BF16", {kHidden, 32}}});
  const model::ModelDescriptor held = model::loopedFor(stock, beside, {});
  const std::string digest = held.loopAdapter->digest();
  replaceTensors(root, beside, tensors);
  check(digest.size() == 64 && held.loopAdapter->digest() == digest &&
            model::loopedFor(stock, root / "other", {}).loopAdapter->digest() != digest &&
            model::qwen4LoopImage(layoutOf(held), held.loopAdapter).formats.find(digest) != std::string::npos,
        "one source: the descriptor's bundle is the file it opened, whatever is put beside it or in its place");
  rejects([&] { static_cast<void>(model::loopedFor(stock, beside, {})); }, "loop adapter sha256 mismatch",
          "a tensor file put in the bundle's place passed its record");

  // Where the draft's captures land: its ids 19 to 35 by fours read the mix
  // the next layer's mixer reads.
  const auto captures = [](const model::ModelDescriptor &descriptor) {
    model::QwenTargetGeometry geometry(layoutOf(descriptor), descriptor.draft.targetLayerIds());
    model::placeDraftCaptures(geometry, layoutOf(descriptor));
    const auto layers = geometry.captureLayers();
    return std::vector<uint32_t>(layers.begin(), layers.end());
  };
  check(captures(stock) == std::vector<uint32_t>{19, 23, 27, 31, 35} &&
            captures(looped) == std::vector<uint32_t>{51, 55, 59, 63, 67} &&
            captures(first) == std::vector<uint32_t>{19, 23, 59, 63, 67} &&
            captures(two) == std::vector<uint32_t>{35, 39, 43, 47, 51},
        "looped: the draft reads its layers' applications of its pass");

  const auto refused = [&](model::LoopSetting setting, std::string_view expected, const std::string &what) {
    rejects([&] { static_cast<void>(model::loopedFor(stock, bundle, setting)); }, expected, what);
  };
  refused({.passes = 4}, "runs 2 to 3 passes", "passes past the bundle's were accepted");
  refused({.passes = 2, .draftPass = 2}, "the draft reads a pass", "a draft pass past the loop's was accepted");
  rejects([&] { static_cast<void>(model::loopedFor(stock, bundle, {.passes = 1, .draftPass = 1})); },
          "one pass is the stock model", "a draft pass of the stock model was accepted");
  rejects([&] { static_cast<void>(model::loopedFor(looped, bundle, {})); }, "takes no loop adapter",
          "a looped model was looped again");
  const model::ModelDescriptor other =
      model::makeModelDescriptor("qwen3.8", model::TargetLayout{model::Qwen3_8Layout{}}, splash::test::qwen3_8Draft(),
                                 splash::test::qwen3_8Vision(), model::TargetSource::Gguf, model::VisionSource::None);
  rejects([&] { static_cast<void>(model::loopedFor(other, bundle, {})); }, "takes no loop adapter",
          "a family without loop adapters took one");
  const auto record = [&](const std::string &key, const std::string &value, std::string_view expected) {
    Record changed = fixtureRecord();
    changed[key] = value;
    writeBundle(root / "refused", tensors, changed);
    rejects([&] { static_cast<void>(model::loopedFor(stock, root / "refused", {})); }, expected,
            "a record with " + key + " " + value + " was accepted");
  };
  record("format", "\"looped_qwen4_exp_v2\"", "loop adapter format mismatch");
  record("delta_rms_match", "false", "delta_rms_match must be true");
  record("s_hat_mode", "\"mul_ref_rms\"", "loop adapter s_hat_mode mismatch");
  record("mixer_source", "\"taps\"", "loop adapter mixer_source mismatch");
  record("loop_cd_omega", "0.5", "loop adapter loop_cd_omega mismatch");
  record("coda_lora_layers", "4", "loop adapter coda_lora_layers mismatch");
  record("has_dflash_bridges", "true", "has_dflash_bridges must be false");
  record("hidden_size", "2560", "loop adapter hidden_size mismatch");
  record("core_start", "13", "does not fit the target's layers");
  record("core_end", "44", "does not fit the target's layers");
  record("mixer_layers", "[11]", "does not fit the target's layers");
  record("sha256", "\"" + std::string(64, '0') + "\"", "loop adapter sha256 mismatch");
  check(true, "looped: refuses other forwards, loops that do not fit, and a tensor file its record does not name");
}

// The adapter's forward in fp64 from the bundle's stored tensors, on rows of
// kWidth values: rms(x) is sqrt(mean(x^2) + 1e-6) over a stream.
struct Reference final {
  const Tensors &tensors;

  [[nodiscard]] double rms(std::span<const double> row, uint32_t stream) const {
    double sum = 0;
    for (uint32_t d = 0; d < kHidden; ++d) sum += row[stream * kHidden + d] * row[stream * kHidden + d];
    return std::sqrt(sum / kHidden + 1e-6);
  }
  // Each stream's RMS norm times 1 + the stored weight.
  [[nodiscard]] std::vector<double> norm(std::span<const double> row, const std::string &name) const {
    const std::vector<float> &weight = tensors.at(name).values;
    std::vector<double> out(kWidth);
    for (uint32_t s = 0; s < kStreams; ++s) {
      const double scale = 1.0 / rms(row, s);
      for (uint32_t d = 0; d < kHidden; ++d) {
        const uint32_t c = s * kHidden + d;
        out[c] = row[c] * scale * (1.0 + weight[c]);
      }
    }
    return out;
  }
  // (input @ a_t) @ b_t over bf16 rows, as the forward multiplies them.
  [[nodiscard]] std::vector<double> project(std::span<const double> input, const std::string &down,
                                            const std::string &up) const {
    const std::vector<float> &a = tensors.at(down).values, &b = tensors.at(up).values;
    std::vector<double> low(kRank, 0.0), out(kWidth, 0.0);
    for (size_t i = 0; i < input.size(); ++i) {
      const double value = f32(bf16(float(input[i])));
      for (uint32_t j = 0; j < kRank; ++j) low[j] += value * a[i * kRank + j];
    }
    for (uint32_t j = 0; j < kRank; ++j) {
      const double value = f32(bf16(float(low[j])));
      for (uint32_t c = 0; c < kWidth; ++c) out[c] += value * b[uint64_t{j} * kWidth + c];
    }
    for (double &value : out) value = f32(bf16(float(value)));
    return out;
  }
  [[nodiscard]] std::vector<double> entry(uint32_t pass, std::span<const double> anchor,
                                          std::span<const double> previous) const {
    const std::string prefix = "pass." + std::to_string(pass) + ".workspace_entry.";
    const std::vector<double> ns = norm(previous, "workspace_entry.norm_s.weight");
    std::vector<double> both = ns;
    const std::vector<double> na = norm(anchor, "workspace_entry.norm_a.weight");
    both.insert(both.end(), na.begin(), na.end());
    const std::vector<double> delta = project(both, "workspace_entry.entry_a_t", "workspace_entry.entry_b_t");
    const std::vector<float> &blend = tensors.at(prefix + "gs_tanh").values, &gain = tensors.at(prefix + "gm").values;
    std::vector<double> out(kWidth);
    for (uint32_t s = 0; s < kStreams; ++s) {
      const double anchorRms = rms(anchor, s), normed = anchorRms / rms(ns, s), scaled = anchorRms / rms(delta, s);
      for (uint32_t d = 0; d < kHidden; ++d) {
        const uint32_t c = s * kHidden + d;
        out[c] = anchor[c] + blend[c] * (ns[c] * normed - anchor[c]) + std::tanh(double(gain[c])) * delta[c] * scaled;
      }
    }
    return out;
  }
  [[nodiscard]] std::vector<double> mixer(uint32_t pass, uint32_t layer, std::span<const double> streams,
                                          std::span<const double> previous) const {
    const std::string mix = "mixer." + std::to_string(layer) + ".", prefix = "pass." + std::to_string(pass) + "." + mix;
    const std::vector<double> delta = project(norm(previous, mix + "norm.weight"), mix + "mix_a_t", mix + "mix_b_t");
    const std::vector<float> &scale = tensors.at(prefix + "one_plus_dkappa").values,
                             &gain = tensors.at(prefix + "gamma").values;
    std::vector<double> out(kWidth);
    for (uint32_t s = 0; s < kStreams; ++s) {
      const double scaled = rms(streams, s) / rms(delta, s);
      for (uint32_t d = 0; d < kHidden; ++d) {
        const uint32_t c = s * kHidden + d;
        out[c] =
            (1.0 + std::tanh(double(scale[c]) - 1.0)) * streams[c] + std::tanh(double(gain[c])) * delta[c] * scaled;
      }
    }
    return out;
  }
};

MetalBuffer buffer(MetalBackend &backend, uint64_t bytes) {
  return backend.allocateBuffer(bytes, BufferStorage::Shared, "qwen4-loop-test");
}

// A step's scratch of `rows` rows, of the tensors the bridge reads and
// writes: a mix's low rows, here of the bridge's rank, and its gate rows
// among them.
model::Qwen4Scratch scratchOf(MetalBackend &backend, uint32_t rows, uint32_t rank) {
  model::Qwen4Scratch scratch;
  for (MetalBuffer model::Qwen4Scratch::*field :
       {&model::Qwen4Scratch::streams, &model::Qwen4Scratch::loopAnchor, &model::Qwen4Scratch::loopPrevious})
    scratch.*field = buffer(backend, uint64_t{rows} * kWidth * sizeof(float));
  scratch.loopInput = buffer(backend, uint64_t{rows} * 2 * kWidth * sizeof(uint16_t));
  scratch.low = buffer(backend, uint64_t{rows} * rank * sizeof(uint16_t));
  scratch.gate = buffer(backend, uint64_t{rows} * kWidth * sizeof(uint16_t));
  return scratch;
}

void store(const MetalBuffer &to, const std::vector<float> &values) {
  std::memcpy(to.contents(), values.data(), values.size() * sizeof(float));
}
std::vector<float> load(const MetalBuffer &from, size_t count) {
  std::vector<float> values(count);
  std::memcpy(values.data(), from.contents(), count * sizeof(float));
  return values;
}

// The bridge before layer `index` over the scratch's rows, as the target
// adds it; whether it added anything.
bool bridge(MetalBackend &backend, const ops::Linear &linear, const model::Qwen4ExpLayout &layout,
            const model::Qwen4LoopWeights &weights, const model::Qwen4Scratch &scratch, uint32_t index,
            uint32_t rows) {
  CommandGraph graph;
  model::addQwen4LoopBridge(graph, linear, layout, &weights, scratch, index, rows);
  if (graph.empty()) return false;
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return true;
}

void bridgeTest(MetalBackend &backend, const std::filesystem::path &root, const Tensors &tensors, ops::StepKind kind,
                uint32_t rows) {
  const std::string on = kind == ops::StepKind::Decode ? " (a decode step)" : " (a prompt chunk)";
  const std::filesystem::path bundle = root / "bundle";
  writeBundle(bundle, tensors, fixtureRecord());
  const model::ModelDescriptor looped = model::loopedFor(stockDescriptor(), bundle, {});
  const model::Qwen4ExpLayout layout = layoutOf(looped);
  model::WeightImages images(backend, "identity");
  model::WeightFile file = images.load(model::qwen4LoopImage(layout, looped.loopAdapter));
  const model::Qwen4LoopWeights weights = model::readQwen4LoopWeights(file, layout);
  file.finish();
  const model::WeightFileRecord record = file.record();
  check(record.relativePath == "loop/adapter.bin" && record.contentIdentity == "identity" &&
            record.formats ==
                "loop adapter sha256 " + looped.loopAdapter->digest() + " layers 12-28 passes 3 draft 2" &&
            weights.mixers.size() == kMixers.size() && weights.entryGates.size() == 2,
        "bundle: its image's record names the tensor file's digest and the loop" + on);
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::Off, kind);
  const model::Qwen4Scratch scratch = scratchOf(backend, rows, kRank);

  // Rows of a model's sizes: the anchor's streams of an RMS near 1, the
  // pass before's of the stock model's later layers, some hundred times that.
  std::mt19937 rng(7);
  const std::vector<float> anchor = randoms(rng, rows * kWidth, 1.5f), previous = randoms(rng, rows * kWidth, 60.0f),
                           own = randoms(rng, rows * kWidth, 20.0f);
  const Reference reference{tensors};
  const auto row = [&](const std::vector<float> &values, uint32_t r) {
    return std::vector<double>(values.begin() + r * kWidth, values.begin() + (r + 1) * kWidth);
  };
  // Within 1/400 of the stream's RMS, but for the values whose projection
  // rounds to the other bf16 beside it than the reference's does, which a
  // gate then scales: fewer than one in 500, each within 1/25 of that RMS (a
  // bf16 step of a value four deviations out, through a gain near one). A
  // term left out or a transposed projection moves every value by tens of
  // times the first bound.
  const auto matches = [&](const std::vector<float> &got, const auto &want) {
    uint64_t rounded = 0;
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
      const std::vector<double> expected = want(r);
      for (uint32_t s = 0; s < kStreams; ++s) {
        const double rms = reference.rms(expected, s);
        for (uint32_t d = 0; d < kHidden; ++d) {
          const uint32_t c = s * kHidden + d;
          const double error = std::fabs(got[r * kWidth + c] - expected[c]);
          ok &= error <= rms / 25;
          rounded += error > rms / 400;
        }
      }
    }
    return ok && rounded * 500 < uint64_t{rows} * kWidth;
  };

  store(scratch.streams, anchor);
  check(bridge(backend, linear, layout, weights, scratch, kFirst, rows) &&
            load(scratch.loopAnchor, rows * kWidth) == anchor && load(scratch.streams, rows * kWidth) == anchor,
        "bridge: before the loop's first layer, the anchor is the streams" + on);
  bool idle = true;
  for (const uint32_t index : {0u, 11u, 13u, 15u, 27u, 29u, 45u, 60u, 71u})
    idle &= !bridge(backend, linear, layout, weights, scratch, index, rows);
  check(idle, "bridge: nothing before any other layer of the first pass, or outside the loop" + on);

  for (uint32_t pass = 1; pass < layout.loop.passes; ++pass) {
    const std::string at = " of pass " + std::to_string(pass) + on;
    store(scratch.streams, previous);
    const bool entered = bridge(backend, linear, layout, weights, scratch, layout.loop.application(kFirst, pass), rows);
    check(entered && load(scratch.loopPrevious, rows * kWidth) == previous &&
              load(scratch.loopAnchor, rows * kWidth) == anchor,
          "bridge: the entry keeps the pass before's streams and the anchor" + at);
    check(matches(load(scratch.streams, rows * kWidth),
                  [&](uint32_t r) { return reference.entry(pass, row(anchor, r), row(previous, r)); }),
          "bridge: the workspace entry as the adapter's forward" + at);
    for (const uint32_t layer : kMixers) {
      store(scratch.streams, own);
      const bool mixed = bridge(backend, linear, layout, weights, scratch, layout.loop.application(layer, pass), rows);
      check(mixed && matches(load(scratch.streams, rows * kWidth), [&](uint32_t r) {
              return reference.mixer(pass, layer, row(own, r), row(previous, r));
            }),
            "bridge: the mixer before layer " + std::to_string(layer) + " as the adapter's forward" + at);
    }
  }
}

// A bundle whose tensors the loop cannot run is refused when the model is
// described, before any weight loads.
void tensorRefusals(const std::filesystem::path &root, const Tensors &tensors) {
  const model::ModelDescriptor stock = stockDescriptor();
  const auto refused = [&](const Tensors &changed, std::string_view expected, const std::string &what) {
    writeBundle(root / "refused", changed, fixtureRecord());
    rejects([&] { static_cast<void>(model::loopedFor(stock, root / "refused", {})); }, expected, what);
  };
  Tensors lora = tensors;
  lora["pass.1.layers.12.linear_attn.in_proj_qkv.a_t"] = {"BF16", {kHidden, 16}, std::vector<float>(kHidden * 16)};
  refused(lora, "holds a tensor its forward here does not apply", "a bundle with a LoRA was accepted");
  Tensors narrow = tensors;
  narrow["mixer.15.mix_b_t"] = {"BF16", {kRank, kWidth / 2}, std::vector<float>(kRank * kWidth / 2)};
  refused(narrow, "loop adapter tensor type or shape does not match", "a mixer of another width was accepted");
  Tensors missing = tensors;
  missing.erase("pass.2.mixer.27.gamma");
  refused(missing, "missing source tensor", "a bundle without a pass's gate was accepted");
  writeBundle(root / "bundle", tensors, fixtureRecord());
  rejects([&] { model::requireQwen4LoopTensors(model::Qwen4LoopBundle(root / "bundle"), kStock); },
          "the layout has no loop", "a stock layout took a loop adapter's tensors");
  check(true, "bundle: refuses a LoRA, a tensor of another shape, a missing gate and a layout without a loop");
}

// The adapter's weights as an image: of the bytes a load is planned with;
// reserved, at no memory and without a read of the bundle, while the weights
// are released, as a start's planning loads them; given back on a release;
// and written again on a restore, the same bytes.
void imageTest(MetalBackend &backend, const std::filesystem::path &root, const Tensors &tensors) {
  writeBundle(root / "bundle", tensors, fixtureRecord());
  const model::ModelDescriptor looped = model::loopedFor(stockDescriptor(), root / "bundle", {});
  const model::Qwen4ExpLayout layout = layoutOf(looped);
  const uint64_t bytes = model::qwen4LoopBytes(layout);
  const auto allocated = [&] { return backend.memoryStats().allocatedBytes; };
  const uint64_t before = allocated();
  {
    model::WeightImages planning(backend, "identity");
    planning.release();
    model::WeightFile file = planning.load(model::qwen4LoopImage(layout, looped.loopAdapter));
    const model::Qwen4LoopWeights weights = model::readQwen4LoopWeights(file, layout);
    file.finish();
    check(allocated() == before && weights.mixers.size() == kMixers.size() && file.record().declaredBytes == bytes,
          "image: a load while the weights are released reserves it at no memory");
  }
  model::WeightImages images(backend, "identity");
  model::WeightFile file = images.load(model::qwen4LoopImage(layout, looped.loopAdapter));
  const model::Qwen4LoopWeights weights = model::readQwen4LoopWeights(file, layout);
  file.finish();
  const auto contents = [&] {
    const auto image = images.contents().front().bytes;
    return std::vector<uint8_t>(image.begin(), image.end());
  };
  const std::vector<uint8_t> written = contents();
  check(allocated() - before == bytes && written.size() == bytes && bytes > 0 && model::qwen4LoopBytes(kStock) == 0,
        "image: its memory is the bytes a load is sized with");
  images.release();
  const bool released = allocated() == before && images.released();
  while (!images.restore(splash::metal::admittedWithin))
    while (images.writing()) std::this_thread::yield();
  check(released && allocated() - before == bytes && contents() == written,
        "image: a release gives its memory back and a restore writes the same bytes again");

  // A tensor file put in the bundle's place once the model is described is
  // not what loads: the image is written from the file the descriptor opened.
  writeBundle(root / "swapped", tensors, fixtureRecord());
  const model::ModelDescriptor held = model::loopedFor(stockDescriptor(), root / "swapped", {});
  replaceTensors(root, root / "swapped", tensors);
  model::WeightImages swapped(backend, "identity");
  static_cast<void>(swapped.load(model::qwen4LoopImage(layout, held.loopAdapter)));
  const auto loaded = swapped.contents().front().bytes;
  model::WeightImages replaced(backend, "identity");
  static_cast<void>(replaced.load(
      model::qwen4LoopImage(layout, model::loopedFor(stockDescriptor(), root / "other", {}).loopAdapter)));
  const auto others = replaced.contents().front().bytes;
  check(std::vector<uint8_t>(loaded.begin(), loaded.end()) == written &&
            std::vector<uint8_t>(others.begin(), others.end()) != written,
        "one source: the weights are the described file's, not those of a file put in its place");
}

// The bridge of a released bundle over the rows of a file (the header).
void writeBridgeRows(MetalBackend &backend, const std::filesystem::path &bundle, const std::string &rowsPath,
                     const std::string &outputPath) {
  const model::ModelDescriptor looped = model::loopedFor(stockDescriptor(), bundle, {});
  const model::Qwen4ExpLayout layout = layoutOf(looped);
  model::WeightImages images(backend, "identity");
  model::WeightFile file = images.load(model::qwen4LoopImage(layout, looped.loopAdapter));
  const model::Qwen4LoopWeights weights = model::readQwen4LoopWeights(file, layout);
  std::ifstream in(rowsPath, std::ios::binary | std::ios::ate);
  const uint64_t bytes = static_cast<uint64_t>(in.tellg()), rowBytes = uint64_t{3} * kWidth * sizeof(float);
  require(in && bytes && bytes % rowBytes == 0, "ROWS is not whole rows of three stream widths of fp32 values");
  const uint32_t rows = static_cast<uint32_t>(bytes / rowBytes);
  std::vector<float> values(bytes / sizeof(float));
  in.seekg(0);
  in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
  std::vector<float> anchor, previous, own;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto at = values.begin() + uint64_t{r} * 3 * kWidth;
    anchor.insert(anchor.end(), at, at + kWidth);
    previous.insert(previous.end(), at + kWidth, at + 2 * kWidth);
    own.insert(own.end(), at + 2 * kWidth, at + 3 * kWidth);
  }
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::Off, ops::StepKind::Prefill);
  const model::Qwen4Scratch scratch = scratchOf(backend, rows, layout.loop.rank);
  std::ofstream out(outputPath, std::ios::binary);
  const auto write = [&] {
    const std::vector<float> streams = load(scratch.streams, uint64_t{rows} * kWidth);
    out.write(reinterpret_cast<const char *>(streams.data()), std::streamsize(streams.size() * sizeof(float)));
  };
  store(scratch.streams, anchor);
  bridge(backend, linear, layout, weights, scratch, layout.loop.firstLayer, rows);
  uint32_t written = 0;
  for (uint32_t pass = 1; pass < layout.loop.passes; ++pass) {
    store(scratch.streams, previous);
    bridge(backend, linear, layout, weights, scratch, layout.loop.application(layout.loop.firstLayer, pass), rows);
    write(), ++written;
    for (uint32_t layer = layout.loop.firstLayer; layer < layout.loop.endLayer; ++layer) {
      if (!(layout.loop.mixerLayers >> layer & 1)) continue;
      store(scratch.streams, own);
      bridge(backend, linear, layout, weights, scratch, layout.loop.application(layer, pass), rows);
      write(), ++written;
    }
  }
  require(bool(out), "cannot write OUTPUT");
  std::cout << rows << " rows, " << layout.loop.passes << " passes, " << layout.loop.mixers() << " mixers of rank "
            << layout.loop.rank << ": " << written << " blocks of rows -> " << outputPath << '\n';
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2 && argc != 5) throw std::runtime_error("usage: qwen4-loop METALLIB [BUNDLE ROWS OUTPUT]");
      MetalBackend backend(argv[1]);
      if (argc == 5) {
        writeBridgeRows(backend, argv[2], argv[3], argv[4]);
        return 0;
      }
      const std::filesystem::path root =
          std::filesystem::temp_directory_path() / ("splash-qwen4-loop-" + std::to_string(getpid()));
      const Tensors tensors = fixtureTensors();
      try {
        descriptorTest(root, tensors);
        bridgeTest(backend, root, tensors, ops::StepKind::Prefill, 37);
        bridgeTest(backend, root, tensors, ops::StepKind::Decode, 5);
        tensorRefusals(root, tensors);
        imageTest(backend, root, tensors);
      } catch (...) {
        std::filesystem::remove_all(root);
        throw;
      }
      std::filesystem::remove_all(root);
    } catch (const std::exception &error) {
      std::cerr << "qwen4 loop test error: " << error.what() << '\n';
      return 1;
    }
  }
  if (failures) {
    std::cout << "Qwen4 loop tests FAILED (" << failures << " failures)\n";
    return 1;
  }
  std::cout << "Qwen4 loop tests PASS\n";
  return 0;
}
