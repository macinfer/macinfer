// Loads the small model of tools/fixtures/make_inkling2_fixtures.py with the checkpoint
// loader: tests/fixtures/inkling2/small_model.safetensors has the release's names and
// formats.
#pragma once

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "model/inkling2/config.hpp"
#include "model/inkling2/weights.hpp"
#include "model/inkling2_fixture.hpp"

namespace macinfer::test {

// The small model's weights: every layer and the parts outside the layers.
struct SmallInkling2 {
    inkling2::Inkling2Config config = small_inkling2_config();
    Inkling2Fixture checkpoint{"small_model"};
    std::vector<inkling2::LayerWeightStore> layers;
    std::optional<inkling2::ModelWeightStore> model;

    SmallInkling2() {
        const auto lookup = lookup_in(checkpoint.file());
        for (int layer = 0; layer < config.num_layers; ++layer) {
            auto store = inkling2::LayerWeightStore::load(lookup, config, layer);
            if (!store) {
                throw std::runtime_error(store.error().describe());
            }
            layers.push_back(std::move(*store));
        }
        auto weights = inkling2::ModelWeightStore::load(lookup, config);
        if (!weights) {
            throw std::runtime_error(weights.error().describe());
        }
        model.emplace(std::move(*weights));
    }
};

} // namespace macinfer::test
