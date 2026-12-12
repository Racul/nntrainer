// SPDX-License-Identifier: Apache-2.0
/**
 * @file unittest_causallm_manifoldkv.cpp
 * @date 22 October 2026
 * @brief ManifoldKV scoring, compaction and model integration tests. The
 *        shared CompactKVCache is covered by unittest_causallm_dropkv.cpp.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 * @bug No known bugs except for NYI items
 */
#include <causallm_test_utils.h>
#include <gtest/gtest.h>
#include <layer_context.h>
#include <manifoldkv.h>
#include <qwen3_causallm.h>

namespace {
using nntrainer::Tdatatype;
using nntrainer::Tensor;

void halfWrite(Tensor &t, size_t index, float x) {
  reinterpret_cast<uint16_t *>(t.getData())[index] =
    nntrainer::compute_fp32_to_fp16(x);
}
float halfRead(const Tensor &t, size_t index) {
  return nntrainer::compute_fp16_to_fp32(
    reinterpret_cast<const uint16_t *>(t.getData())[index]);
}

TEST(ManifoldKV, RawCentroidOutlierAndLocalWindow_p) {
  const std::vector<float> keys{0, 0, 0, 8};
  const auto global = causallm::ManifoldKVState::scores(keys, 4, 1, 0);
  EXPECT_EQ(global, (std::vector<double>{2, 2, 2, 6}));
  EXPECT_EQ(causallm::kvTop(global, 2), (std::vector<unsigned int>{0, 3}));
  const auto local = causallm::ManifoldKVState::scores(keys, 4, 1, 2);
  EXPECT_EQ(local, (std::vector<double>{0, 0, 4, 4}));
  EXPECT_EQ(causallm::kvTop(local, 2), (std::vector<unsigned int>{2, 3}));
}

TEST(ManifoldKV, PrefillCompressionAndTwoDecodeSteps_p) {
  causallm::ManifoldKVState state;
  state.config.keep_ratio = .25;
  state.cache.reset(8);
  state.cache.allocate(8, 1);
  for (unsigned int i = 0; i < 8; ++i) {
    halfWrite(state.cache.key, i, i == 7 ? 8 : 0);
    halfWrite(state.cache.value, i, 10 + i);
  }
  Tensor q(1, 1, 8, 1);
  state.afterAttention(q, 1, 1, 1, 8, 2);
  EXPECT_EQ(state.cache.key.height(), 4u);
  EXPECT_EQ(state.cache.live, 2u);
  EXPECT_EQ(state.cache.next, 8u);
  EXPECT_FLOAT_EQ(halfRead(state.cache.value, 0), 10);
  EXPECT_FLOAT_EQ(halfRead(state.cache.value, 1), 17);
  for (unsigned int logical = 8; logical < 10; ++logical) {
    EXPECT_NO_THROW(state.cache.checkStep(logical, 1, 10));
    halfWrite(state.cache.key, state.cache.live, 1);
    halfWrite(state.cache.value, state.cache.live, logical);
    state.afterAttention(q, 1, 1, 1, 1, 2);
  }
  EXPECT_EQ(state.cache.live, 4u);
  EXPECT_EQ(state.cache.next, 10u);
}

TEST(ManifoldKV, InvalidRatioAndUnknownProperty_n) {
  causallm::ManifoldKVConfig config;
  config.keep_ratio = 0;
  EXPECT_THROW(config.validate(), std::invalid_argument);
  config.keep_ratio = std::numeric_limits<double>::infinity();
  EXPECT_THROW(config.validate(), std::invalid_argument);
  causallm::ManifoldKVState state;
  EXPECT_FALSE(state.enabled());
  EXPECT_THROW(state.consumeProperty("manifoldkv_typo", "1"),
               std::invalid_argument);
}

TEST(ManifoldKV, InvalidKeyDimensions_n) {
  EXPECT_THROW(causallm::ManifoldKVState::scores({}, 0, 1, 0),
               std::invalid_argument);
  EXPECT_THROW(causallm::ManifoldKVState::scores({1}, 1, 2, 0),
               std::invalid_argument);
}

TEST(ManifoldKV, InvalidCentroidWindowAndNonfiniteKeys_n) {
  causallm::ManifoldKVState state;
  for (const auto *s : {"", "-1", "0.5", "4294967296"})
    EXPECT_THROW(state.consumeProperty("manifoldkv_centroid_window", s),
                 std::exception);
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()})
    EXPECT_THROW(causallm::ManifoldKVState::scores({0, bad}, 2, 1, 0),
                 std::invalid_argument);
}
using TinyQwen3 = causallm_test::CausalLMTestAdapter<causallm::Qwen3CausalLM>;
TEST(ManifoldKV, TinyModelActivationDisabledAndUnprunedEquivalence_p) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKV", "activation", "FP32");
  std::string baseline;
  for (const int mode : {-1, 0, 1, 2}) {
    causallm::json cfg = {{"model_type", "qwen3"},
                          {"architectures", {"Qwen3ForCausalLM"}},
                          {"bos_token_id", 0},
                          {"eos_token_id", {31}},
                          {"head_dim", 8},
                          {"hidden_size", 64},
                          {"intermediate_size", 64},
                          {"is_causal", true},
                          {"max_position_embeddings", 16},
                          {"num_attention_heads", 8},
                          {"num_hidden_layers", 1},
                          {"num_key_value_heads", 4},
                          {"rms_norm_eps", 1e-5},
                          {"rope_theta", 10000},
                          {"tie_word_embeddings", true},
                          {"vocab_size", 32}};
    auto generation = causallm_test::makeTinyGenerationConfig();
    auto nntr = causallm_test::makeTinyNntrainerConfig(
      files.tokenizer_path, causallm_test::makeTinyFp32DataType());
    nntr["init_seq_len"] = 7;
    nntr["max_seq_len"] = 16;
    nntr["num_to_generate"] = 3;

    if (mode == 0)
      nntr["manifoldkv"] = {{"enabled", false}};
    if (mode == 1)
      nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", 1.0}};
    if (mode == 2)
      nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", .5}};
    TinyQwen3 model(cfg, generation, nntr);
    model.initializeModel();
    model.forEachLayer(
      [](ml::train::Layer &layer, nntrainer::RunLayerContext &ctx, void *) {
        for (unsigned int i = 0; i < ctx.getNumWeights(); ++i) {
          auto &w = ctx.getWeight(i);
          if (w.getDataType() != Tdatatype::FP32)
            continue;
          w.setValue(0.0f);
          if (causallm_test::isRmsNormLayerType(layer.getType()))
            w.setValue(1.0f);
          else if (layer.getName() == "embedding0")
            for (unsigned int token = 0; token < 31; ++token)
              w.setValue(0, 0, token, token % 8, token == 4 ? 2.0f : 1.0f);
          else if (layer.getName() == "layer0_wq" ||
                   layer.getName() == "layer0_wk" ||
                   layer.getName() == "layer0_wv" ||
                   layer.getName() == "layer0_attention_out")
            for (unsigned int x = 0; x < std::min(w.height(), w.width()); ++x)
              w.setValue(0, 0, x, x, 0.25f);
        }
      });

    testing::internal::CaptureStderr();
    EXPECT_NO_THROW(model.runPrompt("hello tok4 hello tok4 hello tok4"));
    const auto log = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(model.hasRun());
    if (mode == -1)
      baseline = model.getOutputText();
    if (mode != 2) {
      EXPECT_EQ(model.getOutputText(), baseline);
    }
    EXPECT_FALSE(model.getOutputText().empty());
    if (mode <= 0) {
      EXPECT_EQ(log.find("[ManifoldKV"), std::string::npos);
    } else {
      EXPECT_NE(log.find("[ManifoldKV layer=0]"), std::string::npos);
      EXPECT_THROW(model.runPrompt("hello"), std::invalid_argument);
    }
  }
}
TEST(ManifoldKV, TinyModelRejectsSkipPrefillAndResume_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKV", "guards", "FP32");
  causallm::json cfg = {{"model_type", "qwen3"},
                        {"architectures", {"Qwen3ForCausalLM"}},
                        {"bos_token_id", 0},
                        {"eos_token_id", {31}},
                        {"head_dim", 8},
                        {"hidden_size", 64},
                        {"intermediate_size", 64},
                        {"is_causal", true},
                        {"max_position_embeddings", 16},
                        {"num_attention_heads", 8},
                        {"num_hidden_layers", 1},
                        {"num_key_value_heads", 4},
                        {"rms_norm_eps", 1e-5},
                        {"rope_theta", 10000},
                        {"tie_word_embeddings", true},
                        {"vocab_size", 32}};
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto nntr = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  nntr["init_seq_len"] = 7;
  nntr["max_seq_len"] = 16;
  nntr["num_to_generate"] = 3;

  nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", .5}};
  nntr["skip_prefill"] = true;
  EXPECT_THROW(TinyQwen3 model(cfg, generation, nntr), std::invalid_argument);
  nntr["skip_prefill"] = false;
  TinyQwen3 model(cfg, generation, nntr);
  EXPECT_THROW(model.setSessionTokenPosition(1), std::invalid_argument);
  EXPECT_THROW(model.save_kvcache("unused", 1), std::invalid_argument);
}

causallm::json tinyQwen3Config(unsigned int layers) {
  return {{"model_type", "qwen3"},
          {"architectures", {"Qwen3ForCausalLM"}},
          {"bos_token_id", 0},
          {"eos_token_id", {31}},
          {"head_dim", 8},
          {"hidden_size", 64},
          {"intermediate_size", 64},
          {"is_causal", true},
          {"max_position_embeddings", 16},
          {"num_attention_heads", 8},
          {"num_hidden_layers", layers},
          {"num_key_value_heads", 4},
          {"rms_norm_eps", 1e-5},
          {"rope_theta", 10000},
          {"tie_word_embeddings", true},
          {"vocab_size", 32}};
}

/** @brief Zero weights give finite, tied logits, so no early EOS stop. */
void zeroTinyWeights(TinyQwen3 &model) {
  model.forEachLayer(
    [](ml::train::Layer &layer, nntrainer::RunLayerContext &ctx, void *) {
      for (unsigned int i = 0; i < ctx.getNumWeights(); ++i) {
        auto &w = ctx.getWeight(i);
        if (w.getDataType() == Tdatatype::FP32)
          w.setValue(causallm_test::isRmsNormLayerType(layer.getType()) ? 1.0f
                                                                        : 0.0f);
      }
    });
}

TEST(ManifoldKV, TinyModelRejectsDropKVTogether_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKV", "together", "FP32");
  auto cfg = tinyQwen3Config(1);
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto nntr = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  nntr["init_seq_len"] = 7;
  nntr["max_seq_len"] = 16;
  nntr["num_to_generate"] = 3;
  nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", .5}};
  nntr["dropkv"] = {{"enabled", true}, {"keep_ratio", .5}};
  EXPECT_THROW(TinyQwen3 model(cfg, generation, nntr), std::invalid_argument);
  // A disabled object of the other method is accepted.
  nntr["dropkv"] = {{"enabled", false}};
  EXPECT_NO_THROW(TinyQwen3 model(cfg, generation, nntr));
}

TEST(ManifoldKV, TinyModelLogsOnceForLayerZero_p) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKV", "log", "FP32");
  auto cfg = tinyQwen3Config(2);
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto nntr = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  nntr["init_seq_len"] = 7;
  nntr["max_seq_len"] = 16;
  nntr["num_to_generate"] = 3;
  nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", .5}};
  TinyQwen3 model(cfg, generation, nntr);
  model.initializeModel();
  zeroTinyWeights(model);

  testing::internal::CaptureStderr();
  EXPECT_NO_THROW(model.runPrompt("hello tok4 hello tok4 hello tok4"));
  const auto log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(model.hasRun());
  size_t lines = 0;
  for (auto at = log.find("[ManifoldKV layer="); at != std::string::npos;
       at = log.find("[ManifoldKV layer=", at + 1))
    ++lines;
  EXPECT_EQ(lines, 1u);
  EXPECT_NE(log.find("[ManifoldKV layer=0] prompt="), std::string::npos);
}

TEST(ManifoldKV, TinyModelGenerationCapRaisedAfterInit_p) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKV", "reserve", "FP32");
  auto cfg = tinyQwen3Config(1);
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto nntr = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  nntr["init_seq_len"] = 7;
  nntr["max_seq_len"] = 16;
  nntr["num_to_generate"] = 2;
  nntr["manifoldkv"] = {{"enabled", true}, {"keep_ratio", .5}};
  TinyQwen3 model(cfg, generation, nntr);
  model.initializeModel();
  zeroTinyWeights(model);

  // The compact cache is sized per run, not from the value at graph build.
  model.setNumToGenerate(6);
  EXPECT_NO_THROW(model.runPrompt("hello tok4 hello tok4 hello tok4"));
  EXPECT_TRUE(model.hasRun());
  EXPECT_EQ(model.getPerformanceMetrics().generation_tokens, 6u);
}
} // namespace
