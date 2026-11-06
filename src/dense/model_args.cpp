// SPDX-License-Identifier: Apache-2.0

#include "dense/model_args.hpp"

#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace ttiom::dense {

namespace {

template <typename T>
T get(const nlohmann::json& config, const char* key) {
    const auto it = config.find(key);
    if (it == config.end()) {
        throw std::invalid_argument(std::string("model config: missing key ") + key);
    }
    try {
        return it->get<T>();
    } catch (const nlohmann::json::exception&) {
        throw std::invalid_argument(std::string("model config: wrong type for key ") + key);
    }
}

}  // namespace

ModelArgs ModelArgs::parse(std::string_view json) {
    nlohmann::json config;
    try {
        config = nlohmann::json::parse(json);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::invalid_argument(std::string("model config: ") + e.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("model config: not a JSON object");
    }
    ModelArgs args{
        .vocab_size = get<int>(config, "vocab_size"),
        .dim = get<int>(config, "dim"),
        .n_layers = get<int>(config, "n_layers"),
        .head_dim = get<int>(config, "head_dim"),
        .index_head_dim = get<int>(config, "index_head_dim"),
        .window_size = get<int>(config, "window_size"),
        .compress_ratios = get<std::vector<int>>(config, "compress_ratios"),
        .kv_source_layers = get<std::vector<int>>(config, "kv_source_layers"),
        .index_source_layers = get<std::vector<int>>(config, "index_source_layers"),
        .candidate_source_layer = get<int>(config, "candidate_source_layer"),
        .n_activated_experts = get<int>(config, "n_activated_experts"),
        .route_scale = get<double>(config, "route_scale"),
        .n_routed_experts = get<int>(config, "n_routed_experts"),
        .moe_inter_dim = get<int>(config, "moe_inter_dim"),
        .swiglu_limit = get<double>(config, "swiglu_limit"),
        .engram_layer_ids = get<std::vector<int>>(config, "engram_layer_ids"),
        .norm_eps = get<double>(config, "norm_eps"),
        .hc_eps = get<double>(config, "hc_eps"),
        .hc_mult = get<int>(config, "hc_mult"),
        .hc_sinkhorn_iters = get<int>(config, "hc_sinkhorn_iters"),
        .n_heads = get<int>(config, "n_heads"),
        .q_lora_rank = get<int>(config, "q_lora_rank"),
        .rope_head_dim = get<int>(config, "rope_head_dim"),
        .o_groups = get<int>(config, "o_groups"),
        .o_lora_rank = get<int>(config, "o_lora_rank"),
        .original_seq_len = get<int>(config, "original_seq_len"),
        .rope_theta = get<double>(config, "rope_theta"),
        .compress_rope_theta = get<double>(config, "compress_rope_theta"),
        .rope_factor = get<double>(config, "rope_factor"),
        .beta_fast = get<double>(config, "beta_fast"),
        .beta_slow = get<double>(config, "beta_slow"),
    };
    if (args.n_layers < 1 || args.compress_ratios.size() < static_cast<std::size_t>(args.n_layers)) {
        throw std::invalid_argument("model config: compress_ratios has fewer than n_layers entries");
    }
    args.compress_ratios.resize(args.n_layers);
    return args;
}

}  // namespace ttiom::dense
