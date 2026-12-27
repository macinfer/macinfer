// The models that `macinfer pull` knows by a short name, and the parser of the name that a
// user types (design doc: Model downloads; ADR-087).
//
// MacInfer runs four model families with their official weights, so the catalog is a short
// table, not a registry. Each entry pins the commit that MacInfer was tested with. A later
// change in the repo, for example a new chat template, changes nothing for a pull by name
// until a new MacInfer release moves the pin.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include "core/error.hpp"
#include "model/family.hpp"

namespace macinfer::hub {

struct CatalogModel {
    std::string_view id;     // the short name, and the name of the model folder
    std::string_view repo;   // the Hugging Face repo id
    std::string_view commit; // the commit that the tests ran with
    ModelFamily family = ModelFamily::Unknown;
    double download_gb = 0; // the files that pull downloads, in decimal GB
    double repack_gb = 0;   // the output of macinfer-repack, in decimal GB
    double recommended_ram_gb =
        0; // minimum unified RAM recommended to run well, 0 for family default
};

std::span<const CatalogModel> catalog_models();
// The entry with this id, or nullptr.
const CatalogModel* find_catalog_model(std::string_view id);

// What to pull: a repo at a revision, into a folder of this name.
struct ModelRef {
    std::string repo;
    std::string revision;
    std::string folder;
    const CatalogModel* known = nullptr; // the catalog entry, when the repo is one
};

// Parses the model argument of `macinfer pull`:
// - a catalog id, for example "inkling-2-mini": the pinned commit, folder "inkling-2-mini"
// - a repo id, for example "thinkingmachines/Inkling-2-Mini": the pinned commit when the
//   catalog has the repo, else the newest commit of "main". The folder is the repo's name in
//   lowercase.
// - a repo id with a revision, for example "owner/name@v2" or "owner/name@<commit>"
// A "hf.co/" or "https://huggingface.co/" prefix is allowed.
Result<ModelRef> parse_model_ref(std::string_view text);

} // namespace macinfer::hub
