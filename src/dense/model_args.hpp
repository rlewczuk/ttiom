// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>
#include <vector>

namespace ttiom::dense {

// The inference/config.json keys DENSE reads, named as there; parts add fields they need.
struct ModelArgs {
    int vocab_size = 0;
    int dim = 0;
    int n_layers = 0;
    int head_dim = 0;
    int index_head_dim = 0;
    int window_size = 0;
    std::vector<int> compress_ratios;  // n_layers entries; the MTP layers' entries are dropped
    std::vector<int> kv_source_layers;
    std::vector<int> index_source_layers;
    int candidate_source_layer = -1;
    int n_activated_experts = 0;  // k
    double route_scale = 0;       // the gate weights' factor
    int n_routed_experts = 0;     // the router's scores per row
    int moe_inter_dim = 0;        // the Shared Expert's hidden width
    double swiglu_limit = 0;      // the Shared Expert's clamp
    std::vector<int> engram_layer_ids;

    // A missing key, or one of the wrong type: std::invalid_argument naming it.
    static ModelArgs parse(std::string_view json);
};

}  // namespace ttiom::dense
