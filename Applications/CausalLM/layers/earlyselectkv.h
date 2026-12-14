// SPDX-License-Identifier: Apache-2.0
/**
 * @file earlyselectkv.h
 * @date 07 December 2026
 * @brief EarlySelectKV anticipatory KV selection on RocketKV (HSA) routing
 *        for CPU causal attention
 * @note C++ implementation of "EarlySelectKV: Anticipatory KV Selection via
 *       Cross-Layer Query Proxies" (Liu et al., EMNLP 2026) after its official
 *       code (github.com/sea-with-sakura/EarlySelectKV: pipeline/lookaheadkv,
 *       pipeline/auxiliary_kv_cache.py, pipeline/runtime_decode_utils.py).
 *       The base selector is RocketKV: Stage 1 compresses the prompt KV once
 *       after the prefill (SnapKV-style observation window, max-pooling, per
 *       KV head keep sets); Stage 2 routes every decode query over K_min/K_max
 *       page summaries with a top-r channel approximation and attends to the
 *       token top-k. EarlySelectKV only replaces the routing query of layer
 *       l+1 by a proxy built from layer l's block input (ES-In) or
 *       post-attention residual (ES-Mid): RMSNorm_{l+1} -> W_q^{l+1} (exact or
 *       low-rank) -> q_norm_{l+1}, rotated at the current position. Attention
 *       always uses the real query.
 */
#ifndef __CAUSALLM_EARLYSELECTKV_H__
#define __CAUSALLM_EARLYSELECTKV_H__

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
#include <immintrin.h>
#define ESK_USE_AVX2 1
#endif

#include <common_properties.h>
#include <cpu_backend.h>
#include <fp16.h>
#include <layer_context.h>
#include <layer_devel.h>
#include <node_exporter.h>
#include <tensor.h>
#include <thread_manager.h>
#include <util_func.h>

#if defined(_WIN32)
#define ESK_EXPORT __declspec(dllexport)
#else
#define ESK_EXPORT
#endif

namespace causallm {

/* ------------------------------------------------------------------------ */
/* Configuration                                                            */
/* ------------------------------------------------------------------------ */

/** @brief What the layer does: page release only, RocketKV, or ES. */
enum class ESKMode { Off, Keep, RocketKV, ES };
/** @brief ES anchor. Self (tests only) proxies a layer from its own input. */
enum class ESKAnchor { In, Mid, Mix, Self };
/** @brief ES proxy projection. */
enum class ESKProxy { Exact, LowRank };

/**
 * @brief Settings of the "earlyselectkv" object of nntr_config.json.
 * Defaults follow the official code (window 32, kernel 63, ES-Mid, T = 20).
 */
struct ESKConfig {
  ESKMode mode = ESKMode::Off;
  unsigned int token_budget = 256; /**< B */
  unsigned int window = 32;        /**< Stage-1 observation window */
  unsigned int kernel = 63;        /**< Stage-1 max-pool kernel */
  unsigned int skip_layers = 1;    /**< dense layers (RocketKV) */
  ESKAnchor anchor = ESKAnchor::Mid;
  unsigned int mid_until_layer = 20; /**< ES-Mix: target <= T uses Mid */
  ESKProxy proxy = ESKProxy::Exact;
  std::string lowrank_file; /**< model level, not serialized */
  bool fidelity = false;
  bool release_pages = true;

  bool enabled() const { return mode != ESKMode::Off; }
  bool routes() const {
    return mode == ESKMode::RocketKV || mode == ESKMode::ES;
  }

  static unsigned int parseUnsigned(const std::string &text) {
    if (text.empty() ||
        text.find_first_not_of("0123456789") != std::string::npos)
      throw std::invalid_argument("Invalid unsigned EarlySelectKV value '" +
                                  text + "'");
    const unsigned long long value = std::stoull(text);
    if (value > std::numeric_limits<unsigned int>::max())
      throw std::out_of_range("EarlySelectKV value out of range " + text);
    return static_cast<unsigned int>(value);
  }

  static bool parseBool(const std::string &text) {
    if (text == "1" || text == "true")
      return true;
    if (text == "0" || text == "false")
      return false;
    throw std::invalid_argument("Invalid EarlySelectKV flag '" + text + "'");
  }

  static const char *name(ESKMode m) {
    switch (m) {
    case ESKMode::Keep:
      return "keep";
    case ESKMode::RocketKV:
      return "rocketkv";
    case ESKMode::ES:
      return "es";
    default:
      return "off";
    }
  }
  static const char *name(ESKAnchor a) {
    switch (a) {
    case ESKAnchor::In:
      return "in";
    case ESKAnchor::Mix:
      return "mix";
    case ESKAnchor::Self:
      return "self";
    default:
      return "mid";
    }
  }
  static const char *name(ESKProxy p) {
    return p == ESKProxy::LowRank ? "lowrank" : "exact";
  }

  /** @brief Set one key from its JSON text (strings unquoted). */
  void set(const std::string &key, const std::string &value) {
    if (key == "mode") {
      if (value == "keep")
        mode = ESKMode::Keep;
      else if (value == "rocketkv")
        mode = ESKMode::RocketKV;
      else if (value == "es")
        mode = ESKMode::ES;
      else
        throw std::invalid_argument("Unknown EarlySelectKV mode " + value);
    } else if (key == "token_budget") {
      token_budget = parseUnsigned(value);
    } else if (key == "window") {
      window = parseUnsigned(value);
    } else if (key == "kernel") {
      kernel = parseUnsigned(value);
    } else if (key == "skip_layers") {
      skip_layers = parseUnsigned(value);
    } else if (key == "anchor") {
      if (value == "in")
        anchor = ESKAnchor::In;
      else if (value == "mid")
        anchor = ESKAnchor::Mid;
      else if (value == "mix")
        anchor = ESKAnchor::Mix;
      else if (value == "self")
        anchor = ESKAnchor::Self;
      else
        throw std::invalid_argument("Unknown EarlySelectKV anchor " + value);
    } else if (key == "mid_until_layer") {
      mid_until_layer = parseUnsigned(value);
    } else if (key == "proxy") {
      if (value == "exact")
        proxy = ESKProxy::Exact;
      else if (value == "lowrank")
        proxy = ESKProxy::LowRank;
      else
        throw std::invalid_argument("Unknown EarlySelectKV proxy " + value);
    } else if (key == "lowrank_file") {
      lowrank_file = value;
    } else if (key == "fidelity") {
      fidelity = parseBool(value);
    } else if (key == "release_pages") {
      release_pages = parseBool(value);
    } else {
      throw std::invalid_argument("Unknown EarlySelectKV key " + key);
    }
  }

  void validate() const {
    if (!enabled())
      throw std::invalid_argument("EarlySelectKV needs a mode");
    if (token_budget < 2)
      throw std::invalid_argument("EarlySelectKV token_budget must be >= 2");
    if (window == 0)
      throw std::invalid_argument("EarlySelectKV window must be positive");
    if (kernel == 0 || kernel % 2 == 0)
      throw std::invalid_argument("EarlySelectKV kernel must be odd");
    if (mode != ESKMode::ES &&
        (anchor != ESKAnchor::Mid || proxy != ESKProxy::Exact || fidelity))
      throw std::invalid_argument(
        "EarlySelectKV anchor, proxy and fidelity apply to mode es only");
    if (proxy == ESKProxy::LowRank && anchor == ESKAnchor::Self)
      throw std::invalid_argument("EarlySelectKV self anchor is exact only");
  }

  /** @brief Layer property text: "key:value;..." (no '=' or spaces). */
  std::string serialize() const {
    std::ostringstream text;
    text << "mode:" << name(mode) << ";token_budget:" << token_budget
         << ";window:" << window << ";kernel:" << kernel
         << ";skip_layers:" << skip_layers << ";anchor:" << name(anchor)
         << ";mid_until_layer:" << mid_until_layer << ";proxy:" << name(proxy)
         << ";fidelity:" << (fidelity ? 1 : 0)
         << ";release_pages:" << (release_pages ? 1 : 0);
    return text.str();
  }

  static ESKConfig parse(const std::string &serialized) {
    ESKConfig config;
    std::stringstream stream(serialized);
    std::string item;
    while (std::getline(stream, item, ';')) {
      const auto colon = item.find(':');
      if (colon == std::string::npos)
        throw std::invalid_argument("Malformed EarlySelectKV setting " + item);
      config.set(item.substr(0, colon), item.substr(colon + 1));
    }
    config.validate();
    return config;
  }

  /** @brief Target layer `target` reads its proxy from the mid anchor. */
  bool useMid(unsigned int target) const {
    return anchor == ESKAnchor::Mid ||
           (anchor == ESKAnchor::Mix && target <= mid_until_layer);
  }
};

/* ------------------------------------------------------------------------ */
/* Budgets (official _compute_lookaheadkv_params / compute_chunk_size)      */
/* ------------------------------------------------------------------------ */

/** @brief Python round(): half to even. */
inline long long eskRoundHalfEven(double x) {
  const double f = std::floor(x);
  const double diff = x - f;
  if (diff > 0.5)
    return static_cast<long long>(f) + 1;
  if (diff < 0.5)
    return static_cast<long long>(f);
  const long long i = static_cast<long long>(f);
  return (i % 2 == 0) ? i : i + 1;
}

/** @brief compute_chunk_size(): ceil(sqrt(c2)), 1 when that exceeds c2. */
inline unsigned int eskChunkSize(double c2) {
  double chunk = std::ceil(std::sqrt(c2));
  if (chunk > c2)
    chunk = 1.0;
  return static_cast<unsigned int>(std::max(chunk, 1.0));
}

/** @brief Per-run budgets of one prompt. */
struct ESKBudgets {
  unsigned int capacity = 0;       /**< S = prompt + max_new */
  unsigned int token_capacity = 0; /**< M */
  unsigned int prompt_budget = 0;
  unsigned int kept = 0; /**< prompt rows after Stage 1 */
  unsigned int topk = 0;
  double compression = 1.0; /**< c2 */
  unsigned int page = 1;
  unsigned int channels = 1; /**< r */
};

/**
 * @brief Official budgets for a prompt of `prompt_len` tokens that will emit
 * `max_new` tokens in total (the prefill's token included).
 */
inline ESKBudgets eskBudgets(unsigned int prompt_len, unsigned int max_new,
                             unsigned int token_budget, unsigned int head_dim) {
  ESKBudgets b;
  const double total = static_cast<double>(prompt_len) + max_new;
  const unsigned int budget = std::max(1u, token_budget);
  const double ratio = std::max(1.0, total / budget);
  const double rho = std::min(0.2 + 0.06 * std::log2(ratio), 0.8);
  b.capacity = prompt_len + max_new;
  const long long first = static_cast<long long>(total / std::pow(ratio, rho));
  const long long second =
    std::min<long long>(2LL * max_new, static_cast<long long>(total));
  b.token_capacity = static_cast<unsigned int>(std::max(first, second));
  b.prompt_budget = b.token_capacity > max_new ? b.token_capacity - max_new : 0;
  b.kept = std::min(prompt_len, b.prompt_budget);
  b.topk = std::max(budget / 2, 1u);
  b.compression = std::max(1.0, static_cast<double>(b.token_capacity) / budget);
  b.page = eskChunkSize(b.compression);
  const long long r = eskRoundHalfEven(static_cast<double>(head_dim) * b.page /
                                       std::max(b.compression, 1.0));
  b.channels = static_cast<unsigned int>(
    std::min<long long>(head_dim, std::max<long long>(1, r)));
  return b;
}

/* ------------------------------------------------------------------------ */
/* Element helpers                                                          */
/* ------------------------------------------------------------------------ */

inline float eskLoad(float v) { return v; }
inline float eskLoad(uint16_t h) { return nntrainer::compute_fp16_to_fp32(h); }

/**
 * @brief Rows [first, first + rows) of an FP32 or 16-bit (FP16 bits) tensor as
 * FP32: the tensor's own data, or a converted copy in buf.
 */
inline const float *eskFloatRows(const nntrainer::Tensor &t, unsigned int first,
                                 unsigned int rows, std::vector<float> &buf) {
  const size_t width = t.width();
  if (t.batch() != 1 || t.channel() != 1 || first + rows > t.height())
    throw std::invalid_argument("EarlySelectKV query rows out of range");
  const size_t offset = static_cast<size_t>(first) * width;
  const nntrainer::Tdatatype type = t.getDataType();
  if (type == nntrainer::Tdatatype::FP32)
    return t.getData<float>() + offset;
  bool half = type == nntrainer::Tdatatype::UINT16;
#ifdef ENABLE_FP16
  half = half || type == nntrainer::Tdatatype::FP16;
#endif
  if (!half)
    throw std::invalid_argument("EarlySelectKV needs FP32 or 16-bit queries");
  buf.resize(static_cast<size_t>(rows) * width);
  const uint16_t *src = t.getData<uint16_t>() + offset;
  for (size_t i = 0; i < buf.size(); ++i)
    buf[i] = eskLoad(src[i]);
  return buf.data();
}
inline void eskStore(float &dst, float v) { dst = v; }
inline void eskStore(uint16_t &dst, float v) {
  dst = nntrainer::compute_fp32_to_fp16(v);
}

/** @brief n floats from FP16 bits (F16C when available). */
inline void eskHalfToFloat(const uint16_t *src, float *dst, size_t n) {
  size_t i = 0;
#if defined(ESK_USE_AVX2)
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(src + i))));
#endif
  for (; i < n; ++i)
    dst[i] = nntrainer::compute_fp16_to_fp32(src[i]);
}

inline float eskDot(const float *a, const float *b, size_t n) {
  size_t i = 0;
  float sum = 0.0f;
#if defined(ESK_USE_AVX2)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8)
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, acc);
  for (float v : lanes)
    sum += v;
#endif
  for (; i < n; ++i)
    sum += a[i] * b[i];
  return sum;
}

/** @brief Order by score descending, then index ascending (deterministic). */
inline bool eskBetter(float sa, unsigned int ia, float sb, unsigned int ib) {
  return sa > sb || (sa == sb && ia < ib);
}

/** @brief Indices of the k best scores, returned in ascending index order. */
inline std::vector<unsigned int> eskTopKSorted(const float *scores,
                                               unsigned int n, unsigned int k) {
  std::vector<unsigned int> idx(n);
  std::iota(idx.begin(), idx.end(), 0u);
  k = std::min(k, n);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](unsigned int a, unsigned int b) {
                      return eskBetter(scores[a], a, scores[b], b);
                    });
  idx.resize(k);
  std::sort(idx.begin(), idx.end());
  return idx;
}

/* ------------------------------------------------------------------------ */
/* Stage 1 (compress_standard_prompt_kv)                                    */
/* ------------------------------------------------------------------------ */

/**
 * @brief Observation scores: for each of the last `w` rotated queries,
 * softmax(q K^T / sqrt(D)) over the causal prefix, summed over the queries and
 * the query heads of each KV head.
 * @param q rotated queries of the last w positions [w][Hq * D]
 * @param keys FP32 keys [n][Hkv * D]
 * @return scores [Hkv][n]
 */
inline std::vector<float> eskStage1Scores(const float *q, const float *keys,
                                          unsigned int n, unsigned int w,
                                          unsigned int heads_q,
                                          unsigned int heads_kv,
                                          unsigned int head_dim) {
  const unsigned int group = heads_q / heads_kv;
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t kv_width = static_cast<size_t>(heads_kv) * head_dim;
  const size_t q_width = static_cast<size_t>(heads_q) * head_dim;
  std::vector<float> scores(static_cast<size_t>(heads_kv) * n, 0.0f);
  auto one_head = [&](size_t g) {
    std::vector<float> logits(n);
    float *out = scores.data() + g * n;
    for (unsigned int i = 0; i < w; ++i) {
      const unsigned int visible = n - w + i + 1; // causal
      for (unsigned int h = 0; h < group; ++h) {
        const float *qh = q + i * q_width + (g * group + h) * head_dim;
        float max_v = -std::numeric_limits<float>::infinity();
        for (unsigned int j = 0; j < visible; ++j) {
          logits[j] =
            eskDot(qh, keys + j * kv_width + g * head_dim, head_dim) * inv_sqrt;
          max_v = std::max(max_v, logits[j]);
        }
        double sum = 0.0;
        for (unsigned int j = 0; j < visible; ++j) {
          logits[j] = std::exp(logits[j] - max_v);
          sum += logits[j];
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (unsigned int j = 0; j < visible; ++j)
          out[j] += logits[j] * inv;
      }
    }
  };
  nntrainer::ThreadManager::Global().parallel_for(0, heads_kv, one_head);
  return scores;
}

/**
 * @brief Kept prompt rows per KV head: top (active - w) of the max-pooled
 * scores of the non-window prefix (sorted by position), then the w window
 * rows. Returns an empty vector when nothing is removed.
 */
inline std::vector<std::vector<unsigned int>>
eskStage1Keep(const std::vector<float> &scores, unsigned int heads_kv,
              unsigned int n, unsigned int w, unsigned int kernel,
              unsigned int active) {
  std::vector<std::vector<unsigned int>> keep(heads_kv);
  if (n <= active || w == 0)
    return {};
  const unsigned int prefix = n - w;
  const unsigned int count = active - w;
  const int half = static_cast<int>(kernel / 2);
  std::vector<float> pooled(prefix);
  for (unsigned int g = 0; g < heads_kv; ++g) {
    const float *s = scores.data() + static_cast<size_t>(g) * n;
    for (unsigned int j = 0; j < prefix; ++j) {
      const int lo = std::max(0, static_cast<int>(j) - half);
      const int hi =
        std::min(static_cast<int>(prefix) - 1, static_cast<int>(j) + half);
      float m = -std::numeric_limits<float>::infinity();
      for (int t = lo; t <= hi; ++t)
        m = std::max(m, s[t]);
      pooled[j] = m;
    }
    keep[g] = count ? eskTopKSorted(pooled.data(), prefix, count)
                    : std::vector<unsigned int>();
    for (unsigned int j = prefix; j < n; ++j)
      keep[g].push_back(j);
  }
  return keep;
}

/* ------------------------------------------------------------------------ */
/* Stage 2 page summary (build_chunk_summary_values / ChunkSummaryCache)    */
/* ------------------------------------------------------------------------ */

/**
 * @brief Channel-major FP16 routing view of one layer:
 * page >= 2: [Hkv][2D][pages] = (K_min | K_max) per page, empty slots +/-inf;
 * page == 1: [Hkv][D][rows] = the keys themselves.
 * Min/max of FP16 keys are FP16 values, so FP16 storage is exact.
 */
class ESKSummary {
public:
  void reset(unsigned int heads_kv, unsigned int head_dim, unsigned int page,
             unsigned int capacity_rows) {
    heads_kv_ = heads_kv;
    head_dim_ = head_dim;
    page_ = std::max(1u, page);
    slots_ = (capacity_rows + page_ - 1) / page_;
    channels_ = page_ >= 2 ? 2 * head_dim : head_dim;
    data_.assign(static_cast<size_t>(heads_kv) * channels_ * slots_, 0);
    if (page_ >= 2) {
      for (unsigned int g = 0; g < heads_kv; ++g)
        for (unsigned int c = 0; c < channels_; ++c)
          std::fill_n(at(g, c), slots_,
                      static_cast<uint16_t>(c < head_dim ? 0x7C00 : 0xFC00));
    }
  }

  /** @brief Fold key row `row` (FP16 [Hkv * D]) into its page. */
  void update(unsigned int row, const uint16_t *key) {
    const unsigned int slot = row / page_;
    if (slot >= slots_)
      throw std::out_of_range("EarlySelectKV summary row out of capacity");
    for (unsigned int g = 0; g < heads_kv_; ++g) {
      const uint16_t *k = key + static_cast<size_t>(g) * head_dim_;
      for (unsigned int d = 0; d < head_dim_; ++d) {
        if (page_ < 2) {
          at(g, d)[slot] = k[d];
          continue;
        }
        const float v = eskLoad(k[d]);
        uint16_t &mn = at(g, d)[slot];
        uint16_t &mx = at(g, head_dim_ + d)[slot];
        if (v < eskLoad(mn))
          mn = k[d];
        if (v > eskLoad(mx))
          mx = k[d];
      }
    }
  }

  /** @brief Build from the first `rows` rows of a [rows, Hkv * D] cache. */
  void build(const uint16_t *cache, unsigned int rows) {
    const size_t width = static_cast<size_t>(heads_kv_) * head_dim_;
    for (unsigned int r = 0; r < rows; ++r)
      update(r, cache + r * width);
  }

  unsigned int page() const { return page_; }
  unsigned int slots() const { return slots_; }
  unsigned int headDim() const { return head_dim_; }
  size_t bytes() const { return data_.size() * sizeof(uint16_t); }
  const uint16_t *at(unsigned int g, unsigned int c) const {
    return data_.data() + (static_cast<size_t>(g) * channels_ + c) * slots_;
  }
  uint16_t *at(unsigned int g, unsigned int c) {
    return data_.data() + (static_cast<size_t>(g) * channels_ + c) * slots_;
  }

private:
  unsigned int heads_kv_ = 0, head_dim_ = 0, page_ = 1, slots_ = 0,
               channels_ = 0;
  std::vector<uint16_t> data_;
};

/* ------------------------------------------------------------------------ */
/* Stage 2 routing (select_hsa_indices_from_summary)                        */
/* ------------------------------------------------------------------------ */

/**
 * @brief Token scores of one KV group: the official stage2_scores
 * (softmax over tokens of qk_hat / scale, summed over the group's heads),
 * returned per page slot together with each slot's token count.
 * @param q rotated routing query of the group's heads [group][D]
 * @param r channel budget
 * @param slot_scores out: score of every token of a slot [slots]
 */
inline void eskHsaGroupScores(const float *q, unsigned int group,
                              const ESKSummary &summary, unsigned int g,
                              unsigned int key_len, unsigned int r,
                              std::vector<float> &slot_scores) {
  const unsigned int D = summary.headDim();
  const unsigned int page = summary.page();
  const unsigned int slots = (key_len + page - 1) / page;
  // channel budget: top-r of sum_group |q| (ties: smaller channel first)
  std::vector<float> abs_sum(D, 0.0f), sign_sum(D, 0.0f);
  for (unsigned int h = 0; h < group; ++h)
    for (unsigned int d = 0; d < D; ++d) {
      abs_sum[d] += std::fabs(q[h * D + d]);
      sign_sum[d] += q[h * D + d];
    }
  std::vector<unsigned int> channels(D);
  std::iota(channels.begin(), channels.end(), 0u);
  std::partial_sort(channels.begin(), channels.begin() + r, channels.end(),
                    [&](unsigned int a, unsigned int b) {
                      return eskBetter(abs_sum[a], a, abs_sum[b], b);
                    });
  channels.resize(r);

  // qk_hat of every head of the group; each summary row is converted once
  slot_scores.assign(slots, 0.0f);
  std::vector<float> qk(static_cast<size_t>(group) * slots, 0.0f), row(slots);
  for (unsigned int c : channels) {
    const unsigned int src = (page >= 2 && sign_sum[c] > 0.0f) ? D + c : c;
    eskHalfToFloat(summary.at(g, src), row.data(), slots);
    for (unsigned int h = 0; h < group; ++h) {
      const float qc = q[h * D + c];
      float *acc = qk.data() + static_cast<size_t>(h) * slots;
      for (unsigned int s = 0; s < slots; ++s)
        acc[s] += qc * row[s];
    }
  }
  const float eps = std::numeric_limits<float>::epsilon();
  for (unsigned int h = 0; h < group; ++h) {
    const float *qh = q + h * D;
    float *acc = qk.data() + static_cast<size_t>(h) * slots;
    float abs_hat = 0.0f, abs_all = 0.0f;
    for (unsigned int d = 0; d < D; ++d)
      abs_all += std::fabs(qh[d]);
    for (unsigned int c : channels)
      abs_hat += std::fabs(qh[c]);
    const float scale = std::max(
      std::sqrt(static_cast<float>(D) * abs_hat / std::max(abs_all, eps)), eps);
    // softmax over tokens: a slot's value repeats once per token it holds
    float max_v = -std::numeric_limits<float>::infinity();
    for (unsigned int s = 0; s < slots; ++s) {
      acc[s] /= scale;
      max_v = std::max(max_v, acc[s]);
    }
    double sum = 0.0;
    for (unsigned int s = 0; s < slots; ++s) {
      const unsigned int tokens = std::min(page, key_len - s * page);
      acc[s] = std::exp(acc[s] - max_v);
      sum += static_cast<double>(acc[s]) * tokens;
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (unsigned int s = 0; s < slots; ++s)
      slot_scores[s] += acc[s] * inv;
  }
}

/**
 * @brief Token top-k of one KV group from its slot scores (equal to the
 * official token-level top-k with ties broken by the smaller index).
 * @return selected token indices, ascending
 */
inline std::vector<unsigned int>
eskHsaTopK(const std::vector<float> &slot_scores, unsigned int page,
           unsigned int key_len, unsigned int topk) {
  const unsigned int slots = static_cast<unsigned int>(slot_scores.size());
  std::vector<unsigned int> order(slots);
  std::iota(order.begin(), order.end(), 0u);
  // ceil(topk / page) + 1 slots always hold >= topk tokens (one may be the
  // partial last slot)
  const unsigned int needed =
    std::min<unsigned int>(slots, (topk + page - 1) / page + 1);
  std::partial_sort(order.begin(), order.begin() + needed, order.end(),
                    [&](unsigned int a, unsigned int b) {
                      return eskBetter(slot_scores[a], a, slot_scores[b], b);
                    });
  order.resize(needed);
  std::vector<unsigned int> out;
  out.reserve(topk);
  for (unsigned int s : order) {
    const unsigned int begin = s * page;
    const unsigned int end = std::min(key_len, begin + page);
    for (unsigned int t = begin; t < end && out.size() < topk; ++t)
      out.push_back(t);
    if (out.size() >= topk)
      break;
  }
  std::sort(out.begin(), out.end());
  return out;
}

/* ------------------------------------------------------------------------ */
/* Proxy query (_compute_next_layer_query)                                  */
/* ------------------------------------------------------------------------ */

/** @brief y = x / sqrt(mean(x^2) + eps) * gamma (the RMSNorm layer math). */
inline void eskRmsNorm(const float *x, const float *gamma, unsigned int n,
                       float eps, float *y) {
  float ss = 0.0f;
  for (unsigned int i = 0; i < n; ++i)
    ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (unsigned int i = 0; i < n; ++i)
    y[i] = x[i] * inv * gamma[i];
}

/** @brief Weights of one target layer's routing projection. */
struct ESKProxyWeights {
  const float *attn_norm = nullptr; /**< input RMSNorm gamma [H] */
  const float *wq = nullptr;        /**< W_q [H][Hq * D] (in, out) */
  const float *q_norm = nullptr;    /**< per-head RMSNorm gamma [D] */
  const float *down = nullptr;      /**< low rank [r][H] */
  const float *up = nullptr;        /**< low rank [Hq * D][r] */
  unsigned int rank = 0;
  bool ready(bool lowrank) const {
    return attn_norm && q_norm &&
           (lowrank ? (down && up && rank != 0) : wq != nullptr);
  }
};

/**
 * @brief Pre-RoPE proxy query of a target layer from an anchor hidden state:
 * RMSNorm_target -> W_q (or up . down) -> per-head q_norm.
 * @param scratch at least max(H, rank) floats
 */
inline void eskProxyQuery(const float *anchor, const ESKProxyWeights &w,
                          bool lowrank, unsigned int hidden,
                          unsigned int heads_q, unsigned int head_dim,
                          float eps, float *scratch, float *out) {
  const unsigned int width = heads_q * head_dim;
  std::vector<float> normed(hidden);
  eskRmsNorm(anchor, w.attn_norm, hidden, eps, normed.data());
  if (!lowrank) {
    // y[j] = sum_i x[i] W[i][j]  ->  W^T x with W row-major [H][width]
    nntrainer::sgemv(0, true, hidden, width, 1.0f, w.wq, width, normed.data(),
                     1, 0.0f, out, 1);
  } else {
    nntrainer::sgemv(0, false, w.rank, hidden, 1.0f, w.down, hidden,
                     normed.data(), 1, 0.0f, scratch, 1);
    nntrainer::sgemv(0, false, width, w.rank, 1.0f, w.up, w.rank, scratch, 1,
                     0.0f, out, 1);
  }
  for (unsigned int h = 0; h < heads_q; ++h) {
    float *qh = out + h * head_dim;
    eskRmsNorm(qh, w.q_norm, head_dim, eps, qh);
  }
}

/* ------------------------------------------------------------------------ */
/* Fidelity (stage2_anchor_probe/metrics.py)                                */
/* ------------------------------------------------------------------------ */

/**
 * @brief Group-mean real-query attention probabilities over keys [0, n):
 * grouped_true_probs(). @return [Hkv][n]
 */
inline std::vector<float> eskGroupProbs(const float *q, const uint16_t *cache,
                                        unsigned int n, unsigned int heads_q,
                                        unsigned int heads_kv,
                                        unsigned int head_dim) {
  const unsigned int group = heads_q / heads_kv;
  const size_t width = static_cast<size_t>(heads_kv) * head_dim;
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> probs(static_cast<size_t>(heads_kv) * n, 0.0f);
  std::vector<float> key(head_dim), logits(n);
  for (unsigned int g = 0; g < heads_kv; ++g)
    for (unsigned int h = 0; h < group; ++h) {
      const float *qh = q + (g * group + h) * head_dim;
      float max_v = -std::numeric_limits<float>::infinity();
      for (unsigned int j = 0; j < n; ++j) {
        eskHalfToFloat(cache + j * width + g * head_dim, key.data(), head_dim);
        logits[j] = eskDot(qh, key.data(), head_dim) * inv_sqrt;
        max_v = std::max(max_v, logits[j]);
      }
      double sum = 0.0;
      for (unsigned int j = 0; j < n; ++j) {
        logits[j] = std::exp(logits[j] - max_v);
        sum += logits[j];
      }
      for (unsigned int j = 0; j < n; ++j)
        probs[g * n + j] += static_cast<float>(logits[j] / sum) / group;
    }
  return probs;
}

/** @brief route_mass(): mean over KV heads of the selected probability. */
inline double
eskRouteMass(const std::vector<float> &probs, unsigned int n,
             const std::vector<std::vector<unsigned int>> &selected) {
  if (selected.empty())
    return 0.0;
  double total = 0.0;
  for (size_t g = 0; g < selected.size(); ++g)
    for (unsigned int t : selected[g])
      total += probs[g * n + t];
  return total / selected.size();
}

/** @brief Mean recall of `truth` by `candidate` over KV heads. */
inline double
eskOverlap(const std::vector<std::vector<unsigned int>> &candidate,
           const std::vector<std::vector<unsigned int>> &truth) {
  double total = 0.0;
  for (size_t g = 0; g < truth.size(); ++g) {
    if (truth[g].empty()) {
      total += 1.0;
      continue;
    }
    std::vector<unsigned int> inter;
    std::set_intersection(candidate[g].begin(), candidate[g].end(),
                          truth[g].begin(), truth[g].end(),
                          std::back_inserter(inter));
    total += static_cast<double>(inter.size()) / truth[g].size();
  }
  return truth.empty() ? 0.0 : total / truth.size();
}

/* ------------------------------------------------------------------------ */
/* KV page release                                                          */
/* ------------------------------------------------------------------------ */

/**
 * @brief Return the physical pages of rows [first_row, rows) of a contiguous
 * [rows, row_bytes] buffer to the system; they read as zero on Linux and are
 * faulted in again when written. Only whole pages are released.
 * @return released bytes (0 on Windows and CUDA builds)
 */
inline size_t eskReleaseRows(void *base, size_t row_bytes, size_t first_row,
                             size_t rows) {
#if defined(_WIN32) || (defined(ENABLE_CUDA) && ENABLE_CUDA == 1)
  (void)base;
  (void)row_bytes;
  (void)first_row;
  (void)rows;
  return 0;
#else
  const long page = ::sysconf(_SC_PAGESIZE);
  if (page <= 0 || base == nullptr || first_row >= rows)
    return 0;
  const uintptr_t mask = static_cast<uintptr_t>(page) - 1;
  const auto start = reinterpret_cast<uintptr_t>(base);
  const uintptr_t begin = (start + first_row * row_bytes + mask) & ~mask;
  const uintptr_t end = (start + rows * row_bytes) & ~mask;
  if (end <= begin || ::madvise(reinterpret_cast<void *>(begin), end - begin,
                                MADV_DONTNEED) != 0)
    return 0;
  return end - begin;
#endif
}

/** @brief eskReleaseRows() on a [1, 1, rows, width] cache tensor. */
inline size_t eskReleaseRows(nntrainer::Tensor &cache, size_t first_row) {
  if (cache.batch() != 1 || cache.channel() != 1 || cache.height() == 0)
    return 0;
  return eskReleaseRows(cache.getData<unsigned char>(),
                        cache.bytes() / cache.height(), first_row,
                        cache.height());
}

/* ------------------------------------------------------------------------ */
/* Cross-layer registry (one instance, defined in mha_core.cpp)             */
/* ------------------------------------------------------------------------ */

/** @brief Proxy of one target layer for one decode position. */
struct ESKProxySlot {
  std::vector<float> q; /**< pre-RoPE [Hq * D] */
  long long position = -1;
};

/** @brief Per-target-layer routing state shared by tap layers and MHA. */
struct ESKLayerEntry {
  ESKProxyWeights weights;
  ESKProxySlot route, in, mid; /**< route = the configured anchor */
};

/** @brief Fidelity sums of one target layer. */
struct ESKFidelity {
  unsigned long long steps = 0;
  double mass_real = 0, mass_route = 0, mass_in = 0, mass_mid = 0;
  double overlap_route = 0, overlap_in = 0, overlap_mid = 0;
};

/**
 * @brief Model-wide EarlySelectKV state: the run configuration, the proxy
 * weights and slots of every layer, and timing / fidelity statistics.
 */
struct ESKRegistry {
  std::mutex mutex;
  ESKConfig config;
  bool active = false;
  unsigned int hidden = 0, heads_q = 0, heads_kv = 0, head_dim = 0;
  float eps = 1e-6f;
  std::vector<ESKLayerEntry> layers;
  std::vector<float> lowrank_data; /**< owns down/up of every layer */
  // statistics (decode only)
  double proxy_ms = 0, routing_ms = 0, gather_ms = 0, stage1_ms = 0;
  double fidelity_ms = 0;
  unsigned long long proxy_calls = 0, sparse_steps = 0, dense_steps = 0;
  std::vector<ESKFidelity> fidelity;

  void reset(const ESKConfig &cfg, unsigned int num_layers,
             unsigned int hidden_, unsigned int heads_q_,
             unsigned int heads_kv_, unsigned int head_dim_, float eps_) {
    config = cfg;
    active = cfg.enabled();
    hidden = hidden_;
    heads_q = heads_q_;
    heads_kv = heads_kv_;
    head_dim = head_dim_;
    eps = eps_;
    layers.assign(num_layers, ESKLayerEntry());
    fidelity.assign(num_layers, ESKFidelity());
    proxy_ms = routing_ms = gather_ms = stage1_ms = fidelity_ms = 0;
    proxy_calls = sparse_steps = dense_steps = 0;
  }

  void clear() {
    active = false;
    layers.clear();
    fidelity.clear();
    lowrank_data.clear();
  }

  /**
   * @brief Load "ESKSVD01" low-rank factors: header (magic[8], u32 layers,
   * rank, in, out) then per layer down [rank][in] and up [out][rank] FP32.
   */
  void loadLowRank(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
      throw std::invalid_argument("Cannot open EarlySelectKV low-rank file " +
                                  path);
    char magic[8];
    uint32_t meta[4];
    file.read(magic, 8);
    file.read(reinterpret_cast<char *>(meta), sizeof(meta));
    if (!file || std::string(magic, 8) != "ESKSVD01" ||
        meta[0] != layers.size() || meta[2] != hidden ||
        meta[3] != heads_q * head_dim || meta[1] == 0 || meta[1] > hidden)
      throw std::invalid_argument("EarlySelectKV low-rank file " + path +
                                  " does not match the model");
    const uint32_t rank = meta[1];
    const size_t per_layer =
      static_cast<size_t>(rank) * hidden + static_cast<size_t>(meta[3]) * rank;
    lowrank_data.resize(per_layer * layers.size());
    file.read(reinterpret_cast<char *>(lowrank_data.data()),
              lowrank_data.size() * sizeof(float));
    if (!file || file.peek() != std::char_traits<char>::eof())
      throw std::invalid_argument("EarlySelectKV low-rank file " + path +
                                  " has the wrong size");
    for (size_t l = 0; l < layers.size(); ++l) {
      ESKProxyWeights &w = layers[l].weights;
      w.down = lowrank_data.data() + l * per_layer;
      w.up = w.down + static_cast<size_t>(rank) * hidden;
      w.rank = rank;
    }
  }

  /**
   * @brief Compute the proxies of target layer `target` from an anchor of
   * kind `anchor_mid` (false: block input) at absolute `position`.
   */
  void computeProxy(unsigned int target, bool anchor_mid, const float *anchor,
                    long long position) {
    if (target >= layers.size())
      return;
    ESKLayerEntry &e = layers[target];
    const bool lowrank = config.proxy == ESKProxy::LowRank;
    const bool route = config.anchor == ESKAnchor::Self
                         ? !anchor_mid
                         : anchor_mid == config.useMid(target);
    if (!route && !config.fidelity)
      return;
    if (!e.weights.ready(lowrank))
      throw std::runtime_error("EarlySelectKV proxy weights are not bound");
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> scratch(std::max(hidden, e.weights.rank + 1u));
    ESKProxySlot &slot = anchor_mid ? e.mid : e.in;
    slot.q.resize(static_cast<size_t>(heads_q) * head_dim);
    eskProxyQuery(anchor, e.weights, lowrank, hidden, heads_q, head_dim, eps,
                  scratch.data(), slot.q.data());
    slot.position = position;
    if (route)
      e.route = slot;
    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    if (route) {
      proxy_ms += ms;
      ++proxy_calls;
    } else {
      fidelity_ms += ms;
    }
  }
};

/** @brief The process-wide registry (defined once, in mha_core.cpp). */
ESK_EXPORT ESKRegistry &eskRegistry();

/* ------------------------------------------------------------------------ */
/* Per-layer state of an MHA core                                           */
/* ------------------------------------------------------------------------ */

/**
 * @brief EarlySelectKV state of one attention layer: Stage-1 compaction of the
 * prompt rows, the Stage-2 summary and routing, and the gathered K/V.
 */
class ESKState {
public:
  bool enabled() const { return config_.enabled(); }
  const ESKConfig &config() const { return config_; }

  /**
   * @brief Consume "earlyselectkv" (serialized config) and "earlyselectkv_run"
   * ("layer,prompt,max_new"); both reset the per-run state.
   */
  bool consumeProperty(const std::string &key, const std::string &value) {
    if (key == "earlyselectkv") {
      config_ = ESKConfig::parse(value);
    } else if (key == "earlyselectkv_run") {
      std::stringstream stream(value);
      std::string a, b, c;
      if (!std::getline(stream, a, ',') || !std::getline(stream, b, ',') ||
          !std::getline(stream, c, ','))
        throw std::invalid_argument("earlyselectkv_run needs layer,prompt,new");
      layer_ = ESKConfig::parseUnsigned(a);
      prompt_ = ESKConfig::parseUnsigned(b);
      max_new_ = ESKConfig::parseUnsigned(c);
      if (!prompt_ || !max_new_)
        throw std::invalid_argument("Invalid earlyselectkv_run " + value);
    } else {
      return false;
    }
    resetRun();
    return true;
  }

  /** @brief Validate a step before K/V are written; record the position. */
  void checkStep(unsigned int from, unsigned int step, size_t capacity,
                 unsigned int max_position) {
    if (!enabled())
      return;
    if (!prompt_ || from != next_ || step != (next_ ? 1u : prompt_))
      throw std::invalid_argument("EarlySelectKV requires one full prefill "
                                  "followed by consecutive single tokens");
    if (from > max_position || step > max_position - from)
      throw std::out_of_range("EarlySelectKV step exceeds the RoPE limit");
    const size_t row = from - removed_;
    if (row > capacity || step > capacity - row)
      throw std::out_of_range("EarlySelectKV step exceeds the cache capacity");
    next_ = from + step;
  }

  size_t removed() const { return removed_; }
  unsigned int layer() const { return layer_; }
  const ESKBudgets &budgets() const { return budgets_; }
  const std::vector<std::vector<unsigned int>> &keep() const { return keep_; }
  const std::vector<std::vector<unsigned int>> &lastSelection() const {
    return selection_;
  }
  const ESKSummary &summary() const { return summary_; }

  /**
   * @brief After the prefill's attention: Stage 1 (every layer), page release
   * and the Stage-2 summary.
   * @param rotated_q prefill queries after RoPE [1, 1, n, Hq * D] (FP32 or
   * FP16 bits)
   * @param key, value cache tensors [1, 1, capacity, Hkv * D] (FP16 bits)
   */
  void afterPrefill(const nntrainer::Tensor &rotated_q, nntrainer::Tensor &key,
                    nntrainer::Tensor &value, unsigned int heads_q,
                    unsigned int heads_kv, unsigned int head_dim,
                    unsigned int from, unsigned int step) {
    if (!enabled() || from != 0 || step != prompt_)
      return;
    heads_q_ = heads_q;
    heads_kv_ = heads_kv;
    head_dim_ = head_dim;
    budgets_ = eskBudgets(prompt_, max_new_, config_.token_budget, head_dim);
    const unsigned int n = prompt_;
    const size_t width = static_cast<size_t>(heads_kv) * head_dim;
    uint16_t *k = key.getData<uint16_t>();
    uint16_t *v = value.getData<uint16_t>();
    if (config_.routes()) {
      const auto start = std::chrono::steady_clock::now();
      const unsigned int active = budgets_.kept;
      const unsigned int w = std::min({config_.window, n, active});
      if (n > active && w > 0) {
        std::vector<float> keys(n * width);
        eskHalfToFloat(k, keys.data(), keys.size());
        std::vector<float> q_buf;
        const float *q = eskFloatRows(rotated_q, n - w, w, q_buf);
        const auto scores =
          eskStage1Scores(q, keys.data(), n, w, heads_q, heads_kv, head_dim);
        keep_ = eskStage1Keep(scores, heads_kv, n, w, config_.kernel, active);
        // compact per KV head; keep[r] >= r, so a forward copy is in place
        for (unsigned int r = 0; r < active; ++r)
          for (unsigned int g = 0; g < heads_kv; ++g) {
            const size_t src = keep_[g][r] * width + g * head_dim;
            const size_t dst = r * width + g * head_dim;
            if (src != dst) {
              std::memcpy(k + dst, k + src, head_dim * sizeof(uint16_t));
              std::memcpy(v + dst, v + src, head_dim * sizeof(uint16_t));
            }
          }
        removed_ = n - active;
      }
      rows_ = n - static_cast<unsigned int>(removed_);
      summary_.reset(heads_kv, head_dim, budgets_.page, rows_ + max_new_ + 1);
      summary_.build(k, rows_);
      eskRegistry().stage1_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
    } else {
      rows_ = n;
    }
    if (config_.release_pages) {
      eskReleaseRows(key, rows_);
      eskReleaseRows(value, rows_);
    }
  }

  /**
   * @brief Decode routing of one step whose K/V are already in the cache at
   * physical row `row` (= rows before this token). Updates the summary and,
   * when the layer routes, gathers the selected rows into scratch K/V.
   * @param real_q this step's query after RoPE [Hq * D]
   * @param routing_q the rotated routing query (real or proxy), nullptr: dense
   * @param fid_in, fid_mid rotated in/mid proxies for the fidelity log (ES
   *        with fidelity on), nullptr otherwise
   * @return the gathered row count, or 0 for dense attention
   */
  unsigned int routeDecode(const float *real_q, const float *routing_q,
                           const float *fid_in, const float *fid_mid,
                           const uint16_t *key, const uint16_t *value,
                           unsigned int row) {
    if (!enabled() || !config_.routes())
      return 0;
    const size_t width = static_cast<size_t>(heads_kv_) * head_dim_;
    summary_.update(row, key + row * width);
    const unsigned int key_len = row + 1;
    ESKRegistry &reg = eskRegistry();
    if (layer_ < config_.skip_layers || routing_q == nullptr ||
        budgets_.topk >= key_len) {
      ++reg.dense_steps;
      selection_.clear();
      return 0;
    }
    const auto start = std::chrono::steady_clock::now();
    selectInto(routing_q, key_len, selection_);
    const auto routed = std::chrono::steady_clock::now();
    const unsigned int count = budgets_.topk;
    scratch_k_.resize(static_cast<size_t>(count) * width);
    scratch_v_.resize(static_cast<size_t>(count) * width);
    for (unsigned int g = 0; g < heads_kv_; ++g)
      for (unsigned int i = 0; i < count; ++i) {
        const size_t src = selection_[g][i] * width + g * head_dim_;
        const size_t dst = i * width + g * head_dim_;
        std::memcpy(scratch_k_.data() + dst, key + src,
                    head_dim_ * sizeof(uint16_t));
        std::memcpy(scratch_v_.data() + dst, value + src,
                    head_dim_ * sizeof(uint16_t));
      }
    const auto gathered = std::chrono::steady_clock::now();
    reg.routing_ms +=
      std::chrono::duration<double, std::milli>(routed - start).count();
    reg.gather_ms +=
      std::chrono::duration<double, std::milli>(gathered - routed).count();
    ++reg.sparse_steps;
    if (config_.fidelity && layer_ < reg.fidelity.size())
      recordFidelity(real_q, fid_in, fid_mid, key, key_len);
    return count;
  }

  /** @brief Accumulate mass / overlap of the route, in and mid selections
   * against the real query's dense attention and HSA selection. */
  void recordFidelity(const float *real_q, const float *fid_in,
                      const float *fid_mid, const uint16_t *key,
                      unsigned int key_len) {
    const auto start = std::chrono::steady_clock::now();
    ESKRegistry &reg = eskRegistry();
    ESKFidelity &f = reg.fidelity[layer_];
    const auto probs =
      eskGroupProbs(real_q, key, key_len, heads_q_, heads_kv_, head_dim_);
    std::vector<std::vector<unsigned int>> real_sel, in_sel, mid_sel;
    selectInto(real_q, key_len, real_sel);
    f.mass_real += eskRouteMass(probs, key_len, real_sel);
    f.mass_route += eskRouteMass(probs, key_len, selection_);
    f.overlap_route += eskOverlap(selection_, real_sel);
    if (fid_in) {
      selectInto(fid_in, key_len, in_sel);
      f.mass_in += eskRouteMass(probs, key_len, in_sel);
      f.overlap_in += eskOverlap(in_sel, real_sel);
    }
    if (fid_mid) {
      selectInto(fid_mid, key_len, mid_sel);
      f.mass_mid += eskRouteMass(probs, key_len, mid_sel);
      f.overlap_mid += eskOverlap(mid_sel, real_sel);
    }
    ++f.steps;
    reg.fidelity_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
  }

  /** @brief HSA token top-k of every KV head for a rotated query. */
  void selectInto(const float *q, unsigned int key_len,
                  std::vector<std::vector<unsigned int>> &out) const {
    const unsigned int group = heads_q_ / heads_kv_;
    out.assign(heads_kv_, {});
    // KV heads are independent: one task each
    nntrainer::ThreadManager::Global().parallel_for(
      0, heads_kv_, [&](size_t g) {
        std::vector<float> slot_scores;
        eskHsaGroupScores(q + g * group * head_dim_, group, summary_,
                          static_cast<unsigned int>(g), key_len,
                          budgets_.channels, slot_scores);
        out[g] =
          eskHsaTopK(slot_scores, summary_.page(), key_len, budgets_.topk);
      });
  }

  uint16_t *scratchKey() { return scratch_k_.data(); }
  uint16_t *scratchValue() { return scratch_v_.data(); }
  unsigned int headsQ() const { return heads_q_; }
  unsigned int headsKV() const { return heads_kv_; }

private:
  void resetRun() {
    next_ = 0;
    removed_ = 0;
    rows_ = 0;
    keep_.clear();
    selection_.clear();
    budgets_ = ESKBudgets();
  }

  ESKConfig config_;
  unsigned int layer_ = 0, prompt_ = 0, max_new_ = 0, next_ = 0, rows_ = 0;
  unsigned int heads_q_ = 0, heads_kv_ = 0, head_dim_ = 0;
  size_t removed_ = 0;
  ESKBudgets budgets_;
  ESKSummary summary_;
  std::vector<std::vector<unsigned int>> keep_, selection_;
  std::vector<uint16_t> scratch_k_, scratch_v_;
};

/* ------------------------------------------------------------------------ */
/* Tap layer: pass-through that builds the next layer's proxy               */
/* ------------------------------------------------------------------------ */

/**
 * @brief Identity layer placed on a decoder block's input ("in") or on its
 * post-attention residual ("mid"). During decode it hands the anchor to the
 * registry, which builds the proxy query of the target layer (layer + 1, or
 * the layer itself for the test-only self anchor).
 */
class ESK_EXPORT ESKTapLayer final : public nntrainer::Layer {
public:
  ESKTapLayer() = default;

  void finalize(nntrainer::InitLayerContext &context) override {
    if (context.getNumInputs() != 1)
      throw std::invalid_argument("esk_tap takes exactly one input");
    context.setOutputDimensions({context.getInputDimensions()[0]});
  }

  void forwarding(nntrainer::RunLayerContext &context, bool) override {
    context.getOutput(0).copyData(context.getInput(0));
  }

  void incremental_forwarding(nntrainer::RunLayerContext &context,
                              unsigned int from, unsigned int to,
                              bool) override {
    nntrainer::Tensor &in = context.getInput(0);
    nntrainer::Tensor &out = context.getOutput(0);
    const size_t rows = static_cast<size_t>(to - from);
    const size_t width = in.width();
    if (in.batch() != 1 ||
        in.getDataType() != ml::train::TensorDim::DataType::FP32)
      throw std::invalid_argument("esk_tap needs batch-one FP32 activations");
    std::memcpy(out.getData<float>(), in.getData<float>(),
                rows * width * sizeof(float));
    ESKRegistry &reg = eskRegistry();
    if (!reg.active || reg.config.mode != ESKMode::ES || rows != 1)
      return;
    const bool mid = anchor_mid_;
    const unsigned int target =
      reg.config.anchor == ESKAnchor::Self ? layer_ : layer_ + 1;
    if (reg.config.anchor == ESKAnchor::Self && mid)
      return;
    reg.computeProxy(target, mid, in.getData<float>(), from);
  }

  void calcDerivative(nntrainer::RunLayerContext &) override {
    throw std::runtime_error("esk_tap does not support training");
  }

  bool supportBackwarding() const override { return false; }

  void exportTo(nntrainer::Exporter &,
                const ml::train::ExportMethods &) const override {}

  const std::string getType() const override { return ESKTapLayer::type; }

  void setProperty(const std::vector<std::string> &values) override {
    for (const auto &value : values) {
      std::string key, text;
      if (nntrainer::getKeyValue(value, key, text) != ML_ERROR_NONE)
        throw std::invalid_argument("esk_tap: malformed property " + value);
      if (key == "esk_layer")
        layer_ = ESKConfig::parseUnsigned(text);
      else if (key == "esk_anchor") {
        if (text != "in" && text != "mid")
          throw std::invalid_argument("esk_tap: anchor must be in or mid");
        anchor_mid_ = text == "mid";
      } else
        throw std::invalid_argument("esk_tap: unknown property " + key);
    }
  }

  inline static const std::string type = "esk_tap";

private:
  unsigned int layer_ = 0;
  bool anchor_mid_ = false;
};

} // namespace causallm

#endif /* __CAUSALLM_EARLYSELECTKV_H__ */
