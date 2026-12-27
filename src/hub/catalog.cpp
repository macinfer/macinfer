// The models that `macinfer pull` knows by a short name (hub/catalog.hpp).
#include "hub/catalog.hpp"

#include <algorithm>
#include <array>
#include <cctype>

#include "hub/hub_api.hpp"

namespace macinfer::hub {
namespace {

// The sizes are those of the files that pull downloads at the pinned commit. The repack sizes
// are those of README.md, or of the repack of the pinned commit. Both are for the listing of
// `macinfer pull` only: the space check adds the real sizes from the Hub.
constexpr std::array<CatalogModel, 8> kCatalog = {{
    {.id = "gpt-oss-20b",
     .repo = "openai/gpt-oss-20b",
     .commit = "6cee5e81ee83917806bbde320786a8fb61efebee",
     .family = ModelFamily::GptOss,
     .download_gb = 13.8,
     .repack_gb = 13.8,
     .recommended_ram_gb = 16.0},
    {.id = "inkling-2-mini",
     .repo = "thinkingmachines/Inkling-2-Mini",
     .commit = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
     .family = ModelFamily::Inkling2,
     .download_gb = 19.6,
     .repack_gb = 18.9,
     .recommended_ram_gb = 16.0},
    {.id = "deepseek-v4-flash-0731",
     .repo = "deepseek-ai/DeepSeek-V4-Flash-0731",
     .commit = "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
     .family = ModelFamily::DeepseekV4,
     .download_gb = 166.9,
     .repack_gb = 156.0,
     .recommended_ram_gb = 24.0},
    // The FP8 release, the one that MacInfer runs (milestone 11).
    {.id = "qwen4-35b-a3b-fp8",
     .repo = "Qwen/Qwen4-35B-A3B-FP8",
     .commit = "4d35041fcd017a5608bd83bb65388757919d029c",
     .family = ModelFamily::Qwen4,
     .download_gb = 60.2,
     .repack_gb = 58.5,
     .recommended_ram_gb = 24.0},
    {.id = "glm-5.3-flash",
     .repo = "zai-org/GLM-5.3-Flash",
     .commit = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
     .family = ModelFamily::Glm5Next,
     .download_gb = 328.4,
     .repack_gb = 319.8,
     .recommended_ram_gb = 128.0},
    {.id = "gemma-4-26b-a4b-it",
     .repo = "google/gemma-4-26B-A4B-it",
     .commit = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
     .family = ModelFamily::Gemma4,
     .download_gb = 51.6,
     .repack_gb = 50.5,
     .recommended_ram_gb = 24.0},
    {.id = "mistral-5-nano",
     .repo = "mistralai/NemoChonk-Nano-95B-A7B-Preview",
     .commit = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
     .family = ModelFamily::Mistral5,
     .download_gb = 63.3,
     .repack_gb = 57.9,
     .recommended_ram_gb = 24.0},
    {.id = "mistral-5-flash",
     .repo = "mistralai/NemoChonk-Flash-422B-A24B-Preview",
     .commit = "5941d164b2d55751022d52304750b9878eafac29",
     .family = ModelFamily::Mistral5,
     .download_gb = 258.3,
     .repack_gb = 248.3,
     .recommended_ram_gb = 64.0},
}};

std::string lowercase(std::string_view text) {
    std::string out(text);
    std::ranges::transform(out, out.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

// Characters of a branch or tag name. A revision goes into a URL, percent-encoded, but a
// strange character there is more likely a typo than a real branch.
bool is_revision(std::string_view revision) {
    if (revision.empty() || revision.size() > 255) {
        return false;
    }
    return std::ranges::all_of(revision, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '-' || c == '_' || c == '.' || c == '/';
    });
}

} // namespace

std::span<const CatalogModel> catalog_models() {
    return kCatalog;
}

const CatalogModel* find_catalog_model(std::string_view id) {
    for (const CatalogModel& model : kCatalog) {
        if (model.id == id) {
            return &model;
        }
    }
    return nullptr;
}

Result<ModelRef> parse_model_ref(std::string_view text) {
    for (const std::string_view prefix :
         {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/"}) {
        if (text.starts_with(prefix)) {
            text.remove_prefix(prefix.size());
            break;
        }
    }
    while (text.ends_with('/')) {
        text.remove_suffix(1);
    }
    if (const CatalogModel* model = find_catalog_model(text)) {
        return ModelRef{.repo = std::string(model->repo),
                        .revision = std::string(model->commit),
                        .folder = std::string(model->id),
                        .known = model};
    }
    if (text.find('/') == std::string_view::npos) {
        std::string names;
        for (const CatalogModel& model : kCatalog) {
            names += (names.empty() ? "" : ", ") + std::string(model.id);
        }
        return fail(ErrorCode::NotFound,
                    "pull knows no model \"{}\". Use one of {}, or a Hugging Face repo id "
                    "(owner/name)",
                    text, names);
    }

    ModelRef ref;
    std::string_view repo = text;
    std::string_view revision;
    if (const auto at = text.find('@'); at != std::string_view::npos) {
        repo = text.substr(0, at);
        revision = text.substr(at + 1);
        if (!is_revision(revision)) {
            return fail(ErrorCode::InvalidArgument, "\"{}\" is not a branch, tag or commit",
                        revision);
        }
    }
    if (auto checked = check_repo_id(repo); !checked) {
        return std::unexpected(checked.error());
    }
    ref.repo = repo;
    ref.folder = lowercase(repo.substr(repo.find('/') + 1));
    // The Hub compares repo ids without case, so the catalog does too.
    for (const CatalogModel& model : kCatalog) {
        if (lowercase(model.repo) == lowercase(repo)) {
            ref.known = &model;
            ref.folder = model.id;
        }
    }
    if (!revision.empty()) {
        ref.revision = revision;
    } else if (ref.known != nullptr) {
        ref.revision = ref.known->commit;
    } else {
        ref.revision = "main";
    }
    return ref;
}

} // namespace macinfer::hub
