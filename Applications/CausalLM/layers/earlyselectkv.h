// SPDX-License-Identifier: Apache-2.0
/**
 * @file earlyselectkv.h
 * @date 07 December 2026
 * @author jeongmin-desktop <james1990a@sasa.hs.kr>
 * @bug No known bugs except for NYI items
 * @brief RocketKV two-stage KV selection for CPU causal attention
 * @note C++ port of the RocketKV selector as implemented in the official
 *       EarlySelectKV code (github.com/sea-with-sakura/EarlySelectKV:
 *       pipeline/lookaheadkv, pipeline/auxiliary_kv_cache.py,
 *       pipeline/runtime_decode_utils.py), without its cross-layer query
 *       proxies. Stage 1 compresses the prompt KV once after the prefill
 *       (SnapKV-style observation window, max-pooling, per KV head keep sets);
 *       Stage 2 routes every decode query over K_min/K_max page summaries
 *       with a top-r channel approximation and attends to the token top-k.
 * @note Returning the rows Stage 1 removes to the system (madvise) is POSIX
 *       only: on Windows and in CUDA builds eskReleaseRows() is a no-op and
 *       peak memory does not drop.
 */
#ifndef __CAUSALLM_EARLYSELECTKV_H__
#define __CAUSALLM_EARLYSELECTKV_H__

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <fp16.h>
#include <tensor.h>

#ifndef WIN_EXPORT
#ifdef _WIN32
#define WIN_EXPORT __declspec(dllexport)
#else
#define WIN_EXPORT
#endif
#endif

namespace causallm {

/* ------------------------------------------------------------------------ */
/* Configuration                                                            */
/* ------------------------------------------------------------------------ */

/** @brief Whether the layer runs RocketKV. */
enum class ESKMode { Off, RocketKV };

/**
 * @brief Settings of the "earlyselectkv" object of nntr_config.json.
 * Defaults follow the official code (window 32, kernel 63).
 */
struct WIN_EXPORT ESKConfig {
  ESKMode mode = ESKMode::Off;
  unsigned int token_budget = 256; /**< B */
  unsigned int window = 32;        /**< Stage-1 observation window */
  unsigned int kernel = 63;        /**< Stage-1 max-pool kernel */
  unsigned int skip_layers = 1;    /**< leading dense layers */

  bool enabled() const { return mode != ESKMode::Off; }

  static unsigned int parseUnsigned(const std::string &text);

  static const char *name(ESKMode m);

  /** @brief Set one key from its JSON text (strings unquoted). */
  void set(const std::string &key, const std::string &value);

  void validate() const;

  /** @brief Layer property text: "key:value;..." (no '=' or spaces). */
  std::string serialize() const;

  static ESKConfig parse(const std::string &serialized);
};

/* ------------------------------------------------------------------------ */
/* Budgets (official _compute_lookaheadkv_params / compute_chunk_size)      */
/* ------------------------------------------------------------------------ */

/** @brief Python round(): half to even. */
WIN_EXPORT long long eskRoundHalfEven(double x);

/** @brief compute_chunk_size(): ceil(sqrt(c2)), 1 when that exceeds c2. */
WIN_EXPORT unsigned int eskChunkSize(double c2);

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
WIN_EXPORT ESKBudgets eskBudgets(unsigned int prompt_len, unsigned int max_new,
                                 unsigned int token_budget,
                                 unsigned int head_dim);

/* ------------------------------------------------------------------------ */
/* Element helpers                                                          */
/* ------------------------------------------------------------------------ */

inline float eskLoad(float v) { return v; }
inline float eskLoad(uint16_t h) { return nntrainer::compute_fp16_to_fp32(h); }

/**
 * @brief Rows [first, first + rows) of an FP32 or 16-bit (FP16 bits) tensor as
 * FP32: the tensor's own data, or a converted copy in buf.
 */
WIN_EXPORT const float *eskFloatRows(const nntrainer::Tensor &t,
                                     unsigned int first, unsigned int rows,
                                     std::vector<float> &buf);
inline void eskStore(float &dst, float v) { dst = v; }
inline void eskStore(uint16_t &dst, float v) {
  dst = nntrainer::compute_fp32_to_fp16(v);
}

/** @brief Order by score descending, then index ascending (deterministic). */
inline bool eskBetter(float sa, unsigned int ia, float sb, unsigned int ib) {
  return sa > sb || (sa == sb && ia < ib);
}

/** @brief Indices of the k best scores, returned in ascending index order. */
WIN_EXPORT std::vector<unsigned int>
eskTopKSorted(const float *scores, unsigned int n, unsigned int k);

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
WIN_EXPORT std::vector<float> eskStage1Scores(const float *q, const float *keys,
                                              unsigned int n, unsigned int w,
                                              unsigned int heads_q,
                                              unsigned int heads_kv,
                                              unsigned int head_dim);

/**
 * @brief Kept prompt rows per KV head: top (active - w) of the max-pooled
 * scores of the non-window prefix (sorted by position), then the w window
 * rows. Returns an empty vector when nothing is removed.
 */
WIN_EXPORT std::vector<std::vector<unsigned int>>
eskStage1Keep(const std::vector<float> &scores, unsigned int heads_kv,
              unsigned int n, unsigned int w, unsigned int kernel,
              unsigned int active);

/* ------------------------------------------------------------------------ */
/* Stage 2 page summary (build_chunk_summary_values / ChunkSummaryCache)    */
/* ------------------------------------------------------------------------ */

/**
 * @brief Channel-major FP16 routing view of one layer:
 * page >= 2: [Hkv][2D][pages] = (K_min | K_max) per page, empty slots +/-inf;
 * page == 1: [Hkv][D][rows] = the keys themselves.
 * Min/max of FP16 keys are FP16 values, so FP16 storage is exact.
 */
class WIN_EXPORT ESKSummary {
public:
  void reset(unsigned int heads_kv, unsigned int head_dim, unsigned int page,
             unsigned int capacity_rows);

  /** @brief Fold key row `row` (FP16 [Hkv * D]) into its page. */
  void update(unsigned int row, const uint16_t *key);

  /** @brief Build from the first `rows` rows of a [rows, Hkv * D] cache. */
  void build(const uint16_t *cache, unsigned int rows);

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
WIN_EXPORT void eskHsaGroupScores(const float *q, unsigned int group,
                                  const ESKSummary &summary, unsigned int g,
                                  unsigned int key_len, unsigned int r,
                                  std::vector<float> &slot_scores);

/**
 * @brief Token top-k of one KV group from its slot scores (equal to the
 * official token-level top-k with ties broken by the smaller index).
 * @return selected token indices, ascending
 */
WIN_EXPORT std::vector<unsigned int>
eskHsaTopK(const std::vector<float> &slot_scores, unsigned int page,
           unsigned int key_len, unsigned int topk);

/* ------------------------------------------------------------------------ */
/* KV page release                                                          */
/* ------------------------------------------------------------------------ */

/**
 * @brief Return the physical pages of rows [first_row, rows) of a contiguous
 * [rows, row_bytes] buffer to the system; they read as zero on Linux and are
 * faulted in again when written. Only whole pages are released.
 * @return released bytes (0 on Windows and CUDA builds)
 */
WIN_EXPORT size_t eskReleaseRows(void *base, size_t row_bytes, size_t first_row,
                                 size_t rows);

/** @brief eskReleaseRows() on a [1, 1, rows, width] cache tensor. */
WIN_EXPORT size_t eskReleaseRows(nntrainer::Tensor &cache, size_t first_row);

/* ------------------------------------------------------------------------ */
/* Per-layer state of an MHA core                                           */
/* ------------------------------------------------------------------------ */

/**
 * @brief EarlySelectKV state of one attention layer: Stage-1 compaction of the
 * prompt rows, the Stage-2 summary and routing, and the gathered K/V.
 */
class WIN_EXPORT ESKState {
public:
  bool enabled() const { return config_.enabled(); }
  const ESKConfig &config() const { return config_; }

  /**
   * @brief Consume "earlyselectkv" (serialized config) and "earlyselectkv_run"
   * ("layer,prompt,max_new"); both reset the per-run state.
   */
  bool consumeProperty(const std::string &key, const std::string &value);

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
                    unsigned int from, unsigned int step);

  /**
   * @brief Decode routing of one step whose K/V are already in the cache at
   * physical row `row` (= rows before this token). Updates the summary and,
   * when the layer routes, gathers the selected rows into scratch K/V.
   * @param routing_q the rotated query of this step, nullptr: dense
   * @return the gathered row count, or 0 for dense attention
   */
  unsigned int routeDecode(const float *routing_q, const uint16_t *key,
                           const uint16_t *value, unsigned int row);

  /** @brief HSA token top-k of every KV head for a rotated query. */
  void selectInto(const float *q, unsigned int key_len,
                  std::vector<std::vector<unsigned int>> &out) const;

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

} // namespace causallm

#endif /* __CAUSALLM_EARLYSELECTKV_H__ */
