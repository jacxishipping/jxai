#pragma once

#include "common.h"
#include "gguf.h"
#include "quant.h"
#include "tokenizer.h"
#include "tier.h"
#include "pilot_io.h"
#include "kv_cache.h"
#include "inference_cancellation.h"
#include "inference_scheduler.h"
#include <deque>
#include <functional>
#include <mutex>

namespace moe {

// Cortex telemetry types for /v1/cortex SSE endpoint
struct CortexLayerSample {
    uint32_t layer;
    float entropy;
    float top2_gap;
    float confidence;
};
struct CortexSnapshot {
    std::vector<CortexLayerSample> layers;
    double wall_ms;
    uint32_t token_id;
    uint32_t skipped_layers;
};


struct ModelHyperparams {
    std::string arch = "qwen2moe";
    std::string model_name = "MoE-Stream-Engine";
    uint32_t vocab_size = 512;
    uint32_t dim = 128;
    uint32_t hidden_dim = 256;
    uint32_t moe_expert_dim = 128;
    uint32_t n_layers = 4;
    uint32_t n_heads = 4;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 32;
    uint32_t q_dim = 128;
    uint32_t kv_dim = 64;
    uint32_t rope_dim = 32;
    uint32_t n_experts = 8;
    uint32_t n_experts_used = 2;
    uint32_t max_seq_len = 2048;
    uint32_t kv_cache_capacity = 2048;
    uint32_t ple_dim = 0;
    uint32_t sliding_window = 0;
    uint32_t shared_kv_layers = 0;
    uint32_t rope_dim_swa = 0;
    float    rope_freq_base_swa = 10000.0f;
    float    final_logit_softcapping = 0.0f;
    float    attn_logit_softcapping = 0.0f; // Gemma2/3: <arch>.attn_logit_softcapping
    bool     use_gelu = false;
    bool     scale_embeddings = false;
    bool     v_norm = false;
    float    rms_norm_eps = 1e-5f;
    float    rope_freq_base = 10000.0f;
    float    yarn_scale = 1.0f;
    // RoPE scaling (GGUF: <arch>.rope.scaling.*). yarn_scale is only set
    // from .factor when type == "yarn"; otherwise it stays 1.0.
    std::string rope_scaling_type; // "", "none", "linear", "yarn", ...
    float    rope_scaling_factor = 1.0f;
    float    yarn_log_multiplier = 0.0f;
    uint32_t rope_orig_ctx_len = 0;
    bool     rope_neox = true; // computed in bind_tensors(); Neox is the default
};

struct LayerDenseWeights {
    uint32_t q_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t head_dim = 0;
    uint32_t rope_dim = 0;
    uint32_t kv_source_layer = 0;
    bool     shares_kv = false;
    float    rope_freq_base = 10000.0f;
    bool     is_swa = false;

    const TensorDescriptor* attn_norm = nullptr;
    const TensorDescriptor* wq = nullptr;
    const TensorDescriptor* wk = nullptr;
    const TensorDescriptor* wv = nullptr;
    const TensorDescriptor* wo = nullptr;
    const TensorDescriptor* bq = nullptr;
    const TensorDescriptor* bk = nullptr;
    const TensorDescriptor* bv = nullptr;
    const TensorDescriptor* bo = nullptr;
    const TensorDescriptor* attn_q_norm = nullptr;
    const TensorDescriptor* attn_k_norm = nullptr;
    const TensorDescriptor* post_attn_norm = nullptr;
    const TensorDescriptor* ffn_norm = nullptr;
    const TensorDescriptor* post_ffw_norm = nullptr;
    const TensorDescriptor* inp_gate = nullptr;
    const TensorDescriptor* ple_proj = nullptr;
    const TensorDescriptor* post_norm = nullptr;
    const TensorDescriptor* layer_output_scale = nullptr;
    const TensorDescriptor* router_gate = nullptr; // [n_experts, dim]

    // Shared Expert weights (Qwen2.5-MoE / DeepSeek-MoE)
    const TensorDescriptor* shexp_gate = nullptr;
    const TensorDescriptor* shexp_up   = nullptr;
    const TensorDescriptor* shexp_down = nullptr;
    const TensorDescriptor* shexp_gate_inp = nullptr;

    // Sparse experts on NVMe disk (per expert slice offsets) or zero-copy mapped FFN
    bool is_dense_ffn = false;
    // 2-matrix GELU MLP (Phi-3: fc1/fc2, no gate projection). The FFN is
    // down(GELU(up(x))) — the SwiGLU path cannot run it (no gate matrix),
    // so the forward pass takes a separate branch for these layers.
    bool ffn_gelu_only = false;
    GGMLType expert_gate_type = GGMLType::Q4_0;
    GGMLType expert_up_type   = GGMLType::Q4_0;
    GGMLType expert_down_type = GGMLType::Q4_0;
    std::vector<ExpertDiskSlice> expert_slices;
};

struct SamplerConfig {
    float    temperature = 0.7f;
    uint32_t top_k = 40;
    float    top_p = 0.9f;
    float    repetition_penalty = 1.10f;
    uint64_t seed = 42;
};

// --- Universal-model helpers (shared by CLI chat and the HTTP server) ---
// RoPE style: Neox (rotate-half) is the default for essentially every modern
// LLM (Llama, Qwen3, Mistral, Phi3/4, ...). Only GPT-2 / GPT-J style models
// use interleaved (GPT-J) RoPE.
bool arch_uses_neox_rope(const std::string& arch);
bool arch_is_known(const std::string& arch);

struct ChatMessage {
    std::string role;
    std::string content;
    // Tool-call data for multi-turn tool use: assistant messages with
    // tool_calls get these populated; `tool` role messages get
    // tool_call_id set.
    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments_json;
    };
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// One OpenAI-style function tool definition, as passed to a chat template's
// `tools` variable (Qwen2.5/3, Mistral, Llama3 templates render it with
// `{{ tool | tojson }}` / `{{ tool.function.name }}`).
// `parameters_json` is the raw JSON object string from the request
// ("{}" when absent); `function_json` is the whole {"name","description",
// "parameters"} object; `raw_json` is the whole tool object as received.
struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json = "{}";
    std::string function_json;
    std::string raw_json;
};

// Render chat messages to a prompt string. Source of truth, in order:
//  1. `chat_template` from GGUF metadata (tokenizer.chat_template), rendered
//     with a minimal Jinja subset (for/endfor, if/elif/else, {% set %} with
//     scalar/list/namespace variables, {{ expr }} with string literals +
//     message['role'/'content'] + bos/eos_token + method chains).
//  2. Per-architecture fallback template (ChatML / Llama3 / Mistral / Gemma / Phi).
// If source_out is non-null it receives "gguf-chat-template" or
// "fallback:<name>". BOS is NOT emitted by these templates; the caller adds
// it via encode(..., should_add_bos(...)).
// `tools` (optional) is the request's tool list: when non-null it is bound
// to the template's `tools` variable ({% if tools %}, {% for tool in tools %},
// {{ tool | tojson }}, {{ tool.function.name }}). When null the templates
// see no tools at all. Fallback templates (no chat_template in the GGUF)
// render the tools as a Qwen-style <tools> system block instead.
std::string format_chat_messages(
    const std::vector<ChatMessage>& msgs,
    const std::string& arch,
    const std::string& chat_template,
    const Tokenizer& tok,
    bool add_generation_prompt = true,
    std::string* source_out = nullptr,
    const std::vector<ToolDefinition>* tools = nullptr
);

// Wrap a raw (non-templated) user prompt as a single-user chat turn. Prompts
// that already contain template markers are returned unchanged.
std::string wrap_raw_prompt_for_chat(
    const std::string& prompt,
    const std::string& arch,
    const std::string& chat_template,
    const Tokenizer& tok
);

// BOS policy: tokenizer.ggml.add_bos_token wins when present in the GGUF;
// otherwise per-architecture defaults (true for Llama/Gemma/Mistral/Phi,
// false for Qwen/DeepSeek/GPT-2 family).
bool should_add_bos(const std::string& arch, const Tokenizer& tok);

struct SystemOneOptionScore {
    std::string option;
    float raw_logit = 0.0f;
    float probability = 0.0f;
    uint32_t token_id = 0;
};

class MoETransformerEngine {
public:
    MoETransformerEngine() = default;
    ~MoETransformerEngine() { unload(); }

    // Load GGUF v3 or SafeTensors model file, initialize dense mmap backbone, PILOT I/O, and LFRU tier cache
    bool load_model(const std::string& path, std::string& err_msg);
    RuntimeLimits runtime_limits(std::stop_token cancellation = {}) const;
    RuntimeLimits configured_runtime_limits() const;
    void configure_runtime(const RuntimeLimits& limits, const std::function<void()>& persist = {});
    void inherit_runtime(MoETransformerEngine& previous);
    KVCacheLease reserve_generation(const std::string& prompt, uint32_t tokens, uint32_t slot,
                                    bool compaction, bool continuation = false, std::stop_token cancellation = {});
    KVCacheLease reserve_cache(uint32_t slot, uint32_t tokens, std::stop_token cancellation = {});
    void unload() {
        std::lock_guard<std::mutex> lk(engine_mtx_);
        loaded_ = false;
        kv_slots_.clear();
        io_engine_.shutdown();
        model_file_.close();
        scratch_ = ForwardScratch{};
    }

    bool is_loaded() const { return loaded_; }
    const ModelHyperparams& hparams() const { return hp_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    const HardwareSpecs& hardware() const { return hw_; }
    LFRUTierManager& tier_manager() { return tier_mgr_; }
    const LFRUTierManager& tier_manager() const { return tier_mgr_; }
    const PilotIOEngine& io_engine() const { return io_engine_; }
    InferenceScheduler::Snapshot scheduler_stats() const { return inference_scheduler_->snapshot(); }
#ifdef MOE_INFERENCE_TESTING
    void configure_inference_io_for_tests(std::shared_ptr<PilotIOTestHooks> hooks, bool stream_experts, bool invalid_ranges = false);
#endif
    const ModelFile& model_file() const { return model_file_; }

    // Math primitives exposed for unit testing & verification
    static void rms_norm(float* out, const float* x, const float* weight, int64_t size, float eps);
    static void apply_rope(
        float* q, float* k,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
        uint32_t pos, float freq_base, float yarn_scale = 1.0f, bool is_neox = true,
        const float* rope_freqs = nullptr
    );
    static void softmax(float* x, int64_t size);
    static float silu(float x) { return x / (1.0f + std::exp(-x)); }

    // Execute a single real forward pass for `token_id` at current position in `slot_id`
    // Returns vocabulary logits vector [vocab_size] (or empty if compute_logits == false) and records ProfileSample
    std::vector<float> forward_token(
        uint32_t token_id,
        uint32_t slot_id,
        ProfileSample* out_profile = nullptr,
        bool compute_logits = true,
        std::vector<float>* out_hidden = nullptr,
        std::stop_token cancellation = {}
    );

    // Compute L2-normalized mean-pooled hidden-state embedding for `text`
    std::vector<float> compute_embeddings(const std::string& text, std::stop_token cancellation = {});

    // Sample next token ID from logits using temperature, top-K, top-P, repetition penalty
    uint32_t sample_next_token(
        const std::vector<float>& logits,
        const std::vector<uint32_t>& history,
        const SamplerConfig& cfg
    );

    // Stream token generation with dual-channel <think> reasoning detection
    using StreamCallback = std::function<bool(
        const std::string& token_text,
        bool is_reasoning,
        uint32_t token_id,
        const ProfileSample& profile
    )>;

    struct GenerationStats {
        uint32_t prompt_tokens = 0;
        uint32_t reused_tokens = 0;
        uint32_t generated_tokens = 0;
        uint32_t stop_tokens = 0;
        std::vector<uint32_t> generated_token_ids;
        double prefill_ms = 0;
        double decode_ms = 0;
        double prefill_matmul_ms = 0, prefill_attention_ms = 0, prefill_head_ms = 0;
        double decode_matmul_ms = 0, decode_attention_ms = 0, decode_head_ms = 0;
    };
    // Called between forward steps, including prefill. Return false to cancel.
    using GenerationControl = std::function<bool(const char* phase, uint32_t completed, uint32_t total)>;

    void generate_stream(
        const std::string& prompt,
        uint32_t max_new_tokens,
        uint32_t slot_id,
        bool enable_context_compaction,
        const SamplerConfig& sampler_cfg,
        StreamCallback on_token,
        bool continue_assistant = false,
        bool enable_speculative = false,
        uint32_t draft_count = 2,
        GenerationControl control = nullptr,
        GenerationStats* stats = nullptr,
        std::stop_token cancellation = {}
    );

    // Multi-Token Prediction (MTP) speculative batch verification helper
    std::vector<uint32_t> verify_speculative_batch(
        uint32_t slot_id,
        const std::vector<uint32_t>& draft_tokens,
        const SamplerConfig& sampler_cfg,
        ProfileSample* out_profile = nullptr,
        std::stop_token cancellation = {}
    );

    // SystemOne zero-token-generation categorical decision engine
    std::vector<SystemOneOptionScore> evaluate_system_one(
        const std::string& document,
        const std::string& query,
        const std::vector<std::string>& options,
        ProfileSample* out_profile = nullptr,
        std::stop_token cancellation = {}
    );

    KVCacheSlot& get_or_create_slot(uint32_t slot_id);
    void reset_slot(uint32_t slot_id, std::stop_token cancellation = {});
    bool clear_slot(uint32_t slot_id);
    size_t active_slot_count() const;
    std::vector<KVSlotSummary> list_slots() const;
    PagedBlockStats paged_block_stats() const;

    std::vector<ProfileSample> recent_profiles() const;
    uint64_t dense_backbone_bytes() const { return dense_bytes_; }
    uint64_t sparse_disk_bytes() const { return sparse_bytes_; }

    // Universal-model introspection (used by `moe_engine info` and generation)
    // Stop set built from the loaded tokenizer/model: eos_id plus any token
    // found for <|end_of_text|>, <|im_end|>, <|end_of_turn|>, <|eot_id|>,
    // </s>, <|endoftext|>. Hardcoded vendor IDs are NOT used.
    std::vector<uint32_t> stop_token_ids() const;
    bool is_stop_token(uint32_t id) const;
    // "gguf-chat-template" | "fallback:<name>" | "none"
    std::string chat_template_source() const;
    const std::string& chat_template() const { return tokenizer_.chat_template(); }

    // Cortex telemetry: per-layer router entropy snapshot (read by /v1/cortex)
    moe::CortexSnapshot cortex_snapshot();

private:
    friend class KVCacheLease;
    void release_cache_lease(uint32_t slot) noexcept;
    uint32_t context_limit_locked() const;
    std::vector<uint32_t> encode_generation_prompt(const std::string& prompt) const;
    RuntimeLimits runtime_limits_;
    std::shared_ptr<InferenceScheduler> inference_scheduler_ = std::make_shared<InferenceScheduler>();
    std::shared_ptr<KVPageBudget> kv_budget_ = std::make_shared<KVPageBudget>(2048, 1024ull << 20);
    bool bind_tensors(std::string& err_msg);

    bool loaded_ = false;
    HardwareSpecs hw_;
    ModelFile model_file_;
    Tokenizer tokenizer_;
    ModelHyperparams hp_;
    LFRUTierManager tier_mgr_;
    PilotIOEngine io_engine_;

    const TensorDescriptor* tok_emb_ = nullptr;
    const TensorDescriptor* out_norm_ = nullptr;
    const TensorDescriptor* lm_head_ = nullptr;
    const TensorDescriptor* per_layer_tok_emb_ = nullptr;
    const TensorDescriptor* per_layer_model_proj_ = nullptr;
    const TensorDescriptor* per_layer_proj_norm_ = nullptr;
    const TensorDescriptor* rope_freqs_ = nullptr;
    std::vector<LayerDenseWeights> layers_;

    uint64_t dense_bytes_ = 0;
    uint64_t sparse_bytes_ = 0;

    // Pre-computed RoPE cos/sin tables: one table per unique rope_freq_base (per layer).
    // Each table covers rope_dim/2 frequencies, pre-computed at bind_tensors time
    // so the hot loop never calls std::cos/std::sin/std::pow per-token per-layer.
    struct RoPETable {
        float freq_base;
        std::vector<float> cos_table; // [max_pos * half] interleaved cos[dim/2]
        std::vector<float> sin_table;
    };
    std::vector<RoPETable> rope_tables_;
    uint32_t rope_max_precomputed_ = 0;

    // Live cortex telemetry: per-layer router entropy for the current generation
    // token. Populated during forward_token, readable via /v1/cortex SSE.
    std::mutex cortex_mtx_;
    std::vector<CortexLayerSample> cortex_current_;
    uint32_t cortex_skipped_layers_ = 0;
    float expert_skip_threshold_ = 0.0f;

    // Dequantized F32 copies of non-F32 norm/bias tensors. The original
    // TensorDescriptor.mapped_ptr is updated to point into these so the
    // forward pass (which only applies F32 norms/biases) picks them up.
    // Kept alive for the engine's lifetime.
    std::vector<std::vector<float>> converted_norms_;

    // Reused across forward_token calls so large models (36–80 layers) do not
    // heap-allocate Q/K/V/FFN scratch on every token. Guarded by engine_mtx_.
    struct ForwardScratch {
        std::vector<float> x;
        std::vector<float> x_norm;
        std::vector<float> q;
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> attn_out;
        std::vector<float> proj_out;
        std::vector<float> router_logits;
        std::vector<float> moe_accum;
        std::vector<float> gate_buf;
        std::vector<float> down_buf;
        std::vector<float> logits;
        void ensure(uint32_t dim, uint32_t q_dim, uint32_t kv_dim,
                    uint32_t exp_dim, uint32_t n_experts, uint32_t vocab) {
            auto grow = [](std::vector<float>& v, size_t n) {
                if (v.size() < n) v.resize(n);
            };
            grow(x, dim);
            grow(x_norm, dim);
            grow(q, q_dim);
            grow(k, kv_dim);
            grow(v, kv_dim);
            grow(attn_out, q_dim);
            grow(proj_out, dim);
            grow(router_logits, std::max<uint32_t>(1, n_experts));
            grow(moe_accum, dim);
            grow(gate_buf, exp_dim);
            grow(down_buf, dim);
            grow(logits, vocab);
        }
    };
    ForwardScratch scratch_;

    friend class NeuralLatentSynthesizer;
    std::mutex embedding_mutex_;
    std::mutex decision_mutex_;
    std::mutex image_mutex_;
    mutable std::mutex engine_mtx_;
    mutable std::mutex profile_mtx_;
    std::unordered_map<uint32_t, KVCacheSlot> kv_slots_;
    std::deque<ProfileSample> profile_history_;
};

} // namespace moe
