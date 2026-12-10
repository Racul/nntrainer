// SPDX-License-Identifier: Apache-2.0
/**
 * @file earlyselectkv.cpp
 * @date 07 December 2026
 * @brief EarlySelectKV (ES-Mid proxy routing on RocketKV) for CPU attention
 * @see earlyselectkv.h
 */
#include <earlyselectkv.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
#include <immintrin.h>
#define ESK_USE_AVX2 1
#endif

#include <cpu_backend.h>
#include <layer_context.h>
#include <node_exporter.h>
#include <thread_manager.h>
#include <util_func.h>

namespace causallm {

ESKRegistry &eskRegistry() {
  static ESKRegistry registry;
  return registry;
}

/** @brief n floats from FP16 bits (F16C when available). */
static void eskHalfToFloat(const uint16_t *src, float *dst, size_t n) {
  size_t i = 0;
#if defined(ESK_USE_AVX2)
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(src + i))));
#endif
  for (; i < n; ++i)
    dst[i] = nntrainer::compute_fp16_to_fp32(src[i]);
}

static float eskDot(const float *a, const float *b, size_t n) {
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

/** @brief y = x / sqrt(mean(x^2) + eps) * gamma (the RMSNorm layer math). */
static void eskRmsNorm(const float *x, const float *gamma, unsigned int n,
                       float eps, float *y) {
  float ss = 0.0f;
  for (unsigned int i = 0; i < n; ++i)
    ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (unsigned int i = 0; i < n; ++i)
    y[i] = x[i] * inv * gamma[i];
}

unsigned int ESKConfig::parseUnsigned(const std::string &text) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("Invalid unsigned EarlySelectKV value '" +
                                text + "'");
  const unsigned long long value = std::stoull(text);
  if (value > std::numeric_limits<unsigned int>::max())
    throw std::out_of_range("EarlySelectKV value out of range " + text);
  return static_cast<unsigned int>(value);
}

const char *ESKConfig::name(ESKMode m) {
  switch (m) {
  case ESKMode::RocketKV:
    return "rocketkv";
  case ESKMode::ES:
    return "es";
  default:
    return "off";
  }
}

const char *ESKConfig::name(ESKProxy p) {
  return p == ESKProxy::LowRank ? "lowrank" : "exact";
}

void ESKConfig::set(const std::string &key, const std::string &value) {
  if (key == "mode") {
    if (value == "rocketkv")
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
  } else if (key == "proxy") {
    if (value == "exact")
      proxy = ESKProxy::Exact;
    else if (value == "lowrank")
      proxy = ESKProxy::LowRank;
    else
      throw std::invalid_argument("Unknown EarlySelectKV proxy " + value);
  } else if (key == "lowrank_file") {
    lowrank_file = value;
  } else {
    throw std::invalid_argument("Unknown EarlySelectKV key " + key);
  }
}

void ESKConfig::validate() const {
  if (!enabled())
    throw std::invalid_argument("EarlySelectKV needs a mode");
  if (token_budget < 2)
    throw std::invalid_argument("EarlySelectKV token_budget must be >= 2");
  if (window == 0)
    throw std::invalid_argument("EarlySelectKV window must be positive");
  if (kernel == 0 || kernel % 2 == 0 || kernel > 65535)
    throw std::invalid_argument(
      "EarlySelectKV kernel must be odd and at most 65535");
  if (mode != ESKMode::ES && proxy != ESKProxy::Exact)
    throw std::invalid_argument("EarlySelectKV proxy applies to mode es only");
}

std::string ESKConfig::serialize() const {
  std::ostringstream text;
  text << "mode:" << name(mode) << ";token_budget:" << token_budget
       << ";window:" << window << ";kernel:" << kernel
       << ";skip_layers:" << skip_layers << ";proxy:" << name(proxy);
  return text.str();
}

ESKConfig ESKConfig::parse(const std::string &serialized) {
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

long long eskRoundHalfEven(double x) {
  const double f = std::floor(x);
  const double diff = x - f;
  if (diff > 0.5)
    return static_cast<long long>(f) + 1;
  if (diff < 0.5)
    return static_cast<long long>(f);
  const long long i = static_cast<long long>(f);
  return (i % 2 == 0) ? i : i + 1;
}

unsigned int eskChunkSize(double c2) {
  double chunk = std::ceil(std::sqrt(c2));
  if (chunk > c2)
    chunk = 1.0;
  return static_cast<unsigned int>(std::max(chunk, 1.0));
}

ESKBudgets eskBudgets(unsigned int prompt_len, unsigned int max_new,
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

std::vector<unsigned int> eskTopKSorted(const float *scores, unsigned int n,
                                        unsigned int k) {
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

std::vector<float> eskStage1Scores(const float *q, const float *keys,
                                   unsigned int n, unsigned int w,
                                   unsigned int heads_q, unsigned int heads_kv,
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

std::vector<std::vector<unsigned int>>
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

void eskHsaGroupScores(const float *q, unsigned int group,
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

std::vector<unsigned int> eskHsaTopK(const std::vector<float> &slot_scores,
                                     unsigned int page, unsigned int key_len,
                                     unsigned int topk) {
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

void eskProxyQuery(const float *anchor, const ESKProxyWeights &w, bool lowrank,
                   unsigned int hidden, unsigned int heads_q,
                   unsigned int head_dim, float eps, float *scratch,
                   float *out) {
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

size_t eskReleaseRows(void *base, size_t row_bytes, size_t first_row,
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

size_t eskReleaseRows(nntrainer::Tensor &cache, size_t first_row) {
  if (cache.batch() != 1 || cache.channel() != 1 || cache.height() == 0)
    return 0;
  return eskReleaseRows(cache.getData<unsigned char>(),
                        cache.bytes() / cache.height(), first_row,
                        cache.height());
}

void ESKSummary::reset(unsigned int heads_kv, unsigned int head_dim,
                       unsigned int page, unsigned int capacity_rows) {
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

void ESKSummary::update(unsigned int row, const uint16_t *key) {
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

void ESKSummary::build(const uint16_t *cache, unsigned int rows) {
  const size_t width = static_cast<size_t>(heads_kv_) * head_dim_;
  for (unsigned int r = 0; r < rows; ++r)
    update(r, cache + r * width);
}

void ESKRegistry::loadLowRank(const std::string &path) {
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

void ESKRegistry::computeProxy(unsigned int target, const float *anchor,
                               long long position) {
  if (target >= layers.size())
    return;
  ESKLayerEntry &e = layers[target];
  const bool lowrank = config.proxy == ESKProxy::LowRank;
  if (!e.weights.ready(lowrank))
    throw std::runtime_error("EarlySelectKV proxy weights are not bound");
  std::vector<float> scratch(std::max(hidden, e.weights.rank + 1u));
  ESKProxySlot &slot = e.route;
  slot.q.resize(static_cast<size_t>(heads_q) * head_dim);
  eskProxyQuery(anchor, e.weights, lowrank, hidden, heads_q, head_dim, eps,
                scratch.data(), slot.q.data());
  slot.position = position;
  ++proxy_calls;
}

bool ESKState::consumeProperty(const std::string &key,
                               const std::string &value) {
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

void ESKState::afterPrefill(const nntrainer::Tensor &rotated_q,
                            nntrainer::Tensor &key, nntrainer::Tensor &value,
                            unsigned int heads_q, unsigned int heads_kv,
                            unsigned int head_dim, unsigned int from,
                            unsigned int step) {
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
  const unsigned int active = budgets_.kept;
  const unsigned int w = std::min({config_.window, n, active});
  if (n > active && w > 0) {
    std::vector<float> keys(n * width);
    eskHalfToFloat(k, keys.data(), keys.size());
    const float *q = rotated_q.getData<float>() +
                     static_cast<size_t>(n - w) * heads_q * head_dim;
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
  eskReleaseRows(key, rows_);
  eskReleaseRows(value, rows_);
}

unsigned int ESKState::routeDecode(const float *routing_q, const uint16_t *key,
                                   const uint16_t *value, unsigned int row) {
  if (!enabled())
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
  selectInto(routing_q, key_len, selection_);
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
  ++reg.sparse_steps;
  return count;
}

void ESKState::selectInto(const float *q, unsigned int key_len,
                          std::vector<std::vector<unsigned int>> &out) const {
  const unsigned int group = heads_q_ / heads_kv_;
  out.assign(heads_kv_, {});
  // KV heads are independent: one task each
  nntrainer::ThreadManager::Global().parallel_for(0, heads_kv_, [&](size_t g) {
    std::vector<float> slot_scores;
    eskHsaGroupScores(q + g * group * head_dim_, group, summary_,
                      static_cast<unsigned int>(g), key_len, budgets_.channels,
                      slot_scores);
    out[g] = eskHsaTopK(slot_scores, summary_.page(), key_len, budgets_.topk);
  });
}

void ESKTapLayer::finalize(nntrainer::InitLayerContext &context) {
  if (context.getNumInputs() != 1)
    throw std::invalid_argument("esk_tap takes exactly one input");
  context.setOutputDimensions({context.getInputDimensions()[0]});
}

void ESKTapLayer::forwarding(nntrainer::RunLayerContext &context, bool) {
  context.getOutput(0).copyData(context.getInput(0));
}

void ESKTapLayer::incremental_forwarding(nntrainer::RunLayerContext &context,
                                         unsigned int from, unsigned int to,
                                         bool) {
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
  reg.computeProxy(layer_ + 1, in.getData<float>(), from);
}

void ESKTapLayer::setProperty(const std::vector<std::string> &values) {
  for (const auto &value : values) {
    std::string key, text;
    if (nntrainer::getKeyValue(value, key, text) != ML_ERROR_NONE)
      throw std::invalid_argument("esk_tap: malformed property " + value);
    if (key == "esk_layer")
      layer_ = ESKConfig::parseUnsigned(text);
    else
      throw std::invalid_argument("esk_tap: unknown property " + key);
  }
}

} // namespace causallm
