// Tests for the model folders on the SSD (src/hub/model_store.hpp): the size, the state and the
// source that `macinfer models` shows, and the checks of `macinfer rm` before it deletes.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>

#include "core/file_io.hpp"
#include "hub/model_store.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

namespace fs = std::filesystem;
using hub::FolderState;

// A repacked gpt-oss folder whose files are all older than the repack: config.json, the index,
// two weight files that the index lists, and a weight file that it does not list.
void write_repacked_folder(const fs::path& dir) {
    write_model_folder(dir, "gpt_oss", true);
    write_file(dir / "model.safetensors.index.json",
               R"({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors",
                                  "c": "model-1.safetensors"}})");
    write_file(dir / "model-1.safetensors", "1");
    write_file(dir / "model-2.safetensors", "22");
    fs::create_directories(dir / "original");
    write_file(dir / "original" / "model.safetensors", "333");
    const auto now = fs::file_time_type::clock::now();
    for (const char* name : {"config.json", "model.safetensors.index.json", "model-1.safetensors",
                             "model-2.safetensors", "original/model.safetensors"}) {
        fs::last_write_time(dir / name, now - std::chrono::hours(2));
    }
    fs::last_write_time(dir / "macinfer" / "experts.json", now - std::chrono::hours(1));
}

void touch(const fs::path& path) {
    fs::last_write_time(path, fs::file_time_type::clock::now());
}

TEST(ModelStore, SizeTextUsesKbMbAndGb) {
    EXPECT_EQ(hub::size_text(0), "0.0 KB");
    EXPECT_EQ(hub::size_text(1'500), "1.5 KB");
    EXPECT_EQ(hub::size_text(2'500'000), "2.5 MB");
    EXPECT_EQ(hub::size_text(166'900'000'000), "166.9 GB");
}

TEST(ModelStore, RepackInputsAreWeightsTheIndexAndTheConfig) {
    EXPECT_TRUE(hub::is_repack_input("config.json"));
    EXPECT_TRUE(hub::is_repack_input("model.safetensors.index.json"));
    EXPECT_TRUE(hub::is_repack_input("model-00001-of-00002.safetensors"));
    EXPECT_FALSE(hub::is_repack_input("tokenizer.json"));
    EXPECT_FALSE(hub::is_repack_input("generation_config.json"));
}

TEST(ModelStore, StateNames) {
    EXPECT_EQ(hub::folder_state_id(FolderState::Ready), "ready");
    EXPECT_EQ(hub::folder_state_id(FolderState::NotRepacked), "not_repacked");
    EXPECT_EQ(hub::folder_state_id(FolderState::RepackDue), "repack_due");
    EXPECT_EQ(hub::folder_state_id(FolderState::DownloadStopped), "download_stopped");
    EXPECT_EQ(hub::folder_state_text(FolderState::NotRepacked), "not repacked");
    EXPECT_EQ(hub::folder_state_text(FolderState::DownloadStopped), "download stopped");
}

TEST(ModelStore, SizeAddsTheFilesOfSubfoldersButNotTheFilesOfLinks) {
    TempDir root;
    const fs::path dir = root / "model";
    fs::create_directories(dir / "docs" / "deep");
    write_file(dir / "config.json", std::string(100, 'c'));
    write_file(dir / "docs" / "a.txt", std::string(20, 'a'));
    write_file(dir / "docs" / "deep" / "b.txt", std::string(3, 'b'));
    // A link costs no space, and its removal frees none.
    write_file(root / "big.bin", std::string(5000, 'x'));
    fs::create_symlink(root / "big.bin", dir / "big-link.bin");
    fs::create_directory_symlink(root.path(), dir / "parent-link");

    const auto disk = hub::read_folder_disk(dir);
    EXPECT_EQ(disk.bytes, 123u);
    EXPECT_EQ(disk.part_files, 0u);
    EXPECT_FALSE(disk.repo);
    EXPECT_FALSE(disk.commit);
    EXPECT_EQ(disk.state, FolderState::NotRepacked);

    // A link to the whole folder shows the files of the folder that it names.
    fs::create_directory_symlink(dir, root / "model-link");
    EXPECT_EQ(hub::read_folder_disk(root / "model-link").bytes, 123u);
}

TEST(ModelStore, AFolderWithPartFilesIsAStoppedDownload) {
    TempDir root;
    write_repacked_folder(root.path());
    fs::create_directories(root / "docs");
    write_file(root / "docs" / "guide.md.part", "half");
    const auto disk = hub::read_folder_disk(root.path());
    EXPECT_EQ(disk.part_files, 1u);
    EXPECT_EQ(disk.state, FolderState::DownloadStopped) << "a stopped download comes first";
}

TEST(ModelStore, ARepackIsDueWhenWhatItReadsIsNewer) {
    TempDir root;
    write_repacked_folder(root.path());
    EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::Ready);

    // Files that the repack does not read: a weight file that the index does not list, the
    // tokenizer, and the files of the repack itself, such as a later predictor.
    touch(root / "original" / "model.safetensors");
    write_file(root / "tokenizer.json", "{}");
    write_file(root / "macinfer" / "predictor.safetensors", "p");
    EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::Ready);

    for (const char* name :
         {"config.json", "model.safetensors.index.json", "model-2.safetensors"}) {
        write_repacked_folder(root.path());
        touch(root / name);
        EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::RepackDue) << name;
    }
}

TEST(ModelStore, AMissingWeightFileDoesNotMakeTheRepackDue) {
    // The runners read the weights from the repack only.
    TempDir root;
    write_repacked_folder(root.path());
    fs::remove(root / "model-1.safetensors");
    EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::Ready);
}

TEST(ModelStore, WithoutAnIndexTheWeightsAreTheTopSafetensorsFiles) {
    TempDir root;
    write_repacked_folder(root.path());
    fs::remove(root / "model.safetensors.index.json");
    touch(root / "original" / "model.safetensors");
    EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::Ready);
    touch(root / "model-1.safetensors");
    EXPECT_EQ(hub::read_folder_disk(root.path()).state, FolderState::RepackDue);
}

TEST(ModelStore, ReadsTheSourceThatPullRecorded) {
    TempDir root;
    write_model_folder(root.path(), "gpt_oss", false);
    write_file(root / ".macinfer-pull.json",
               R"({"repo": "openai/gpt-oss-20b", "commit": "6cee5e81ee83", "files": {}})");
    auto disk = hub::read_folder_disk(root.path());
    EXPECT_EQ(disk.repo, "openai/gpt-oss-20b");
    EXPECT_EQ(disk.commit, "6cee5e81ee83");

    // A broken or odd record gives no source, and no error.
    write_file(root / ".macinfer-pull.json", R"({"repo": 7)");
    EXPECT_FALSE(hub::read_folder_disk(root.path()).repo);
    write_file(root / ".macinfer-pull.json", R"({"repo": ["x"], "commit": null})");
    disk = hub::read_folder_disk(root.path());
    EXPECT_FALSE(disk.repo);
    EXPECT_FALSE(disk.commit);
}

TEST(ModelStore, AFolderNameComesFromAnIdAShortNameOrARepo) {
    EXPECT_EQ(hub::model_folder_name("gpt-oss-20b").value(), "gpt-oss-20b");
    EXPECT_EQ(hub::model_folder_name("my-model").value(), "my-model");
    EXPECT_EQ(hub::model_folder_name("inkling-2-mini").value(), "inkling-2-mini");
    EXPECT_EQ(hub::model_folder_name("thinkingmachines/Inkling-2-Mini").value(), "inkling-2-mini");
    EXPECT_EQ(hub::model_folder_name("hf.co/openai/gpt-oss-20b").value(), "gpt-oss-20b");
    EXPECT_EQ(hub::model_folder_name("acme/Tiny-Model/").value(), "tiny-model");
}

TEST(ModelStore, AFolderNameNeverLeavesTheModelsFolder) {
    for (const char* text :
         {"", ".", "..", ".hidden", "../other", "/Users/x/models/gpt-oss-20b", "a/b/c",
          "owner/.hidden", "openai/gpt-oss-20b@main", "gpt-oss-20b@v1"}) {
        EXPECT_FALSE(hub::model_folder_name(text)) << text;
    }
    const auto revision = hub::model_folder_name("openai/gpt-oss-20b@main");
    ASSERT_FALSE(revision);
    EXPECT_NE(revision.error().message.find("revision"), std::string::npos);
}

TEST(ModelStore, FindsAModelFolderToRemove) {
    TempDir root;
    write_model_folder(root / "tiny", "gpt_oss", false);
    write_file(root / "tiny" / "model.safetensors", std::string(1000, 'w'));
    auto target = hub::find_removal_target(root.path(), "tiny");
    ASSERT_TRUE(target) << target.error().describe();
    EXPECT_EQ(target->path, root / "tiny");
    EXPECT_FALSE(target->is_link);
    EXPECT_EQ(target->bytes, 1000u + fs::file_size(root / "tiny" / "config.json"));

    // Each file that only a model folder has is enough, so a stopped pull can be removed.
    fs::create_directories(root / "pulled");
    fs::create_directories(root / "stopped");
    write_file(root / "pulled" / ".macinfer-pull.json", "{}");
    write_file(root / "stopped" / "model.safetensors.part", "half");
    EXPECT_TRUE(hub::find_removal_target(root.path(), "pulled"));
    EXPECT_TRUE(hub::find_removal_target(root.path(), "stopped"));
    fs::create_directories(root / "repack-only" / "macinfer");
    write_file(root / "repack-only" / "macinfer" / "experts.json", "{}");
    EXPECT_TRUE(hub::find_removal_target(root.path(), "repack-only"));
}

TEST(ModelStore, RefusesWhatIsNotAModelFolder) {
    TempDir root;
    fs::create_directories(root / "documents");
    write_file(root / "documents" / "taxes.pdf", "x");
    write_file(root / "notes.txt", "x");

    const auto documents = hub::find_removal_target(root.path(), "documents");
    ASSERT_FALSE(documents);
    EXPECT_NE(documents.error().message.find("is not a model folder"), std::string::npos);
    EXPECT_FALSE(hub::find_removal_target(root.path(), "notes.txt"));
    const auto missing = hub::find_removal_target(root.path(), "missing");
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, ErrorCode::NotFound);
    EXPECT_FALSE(hub::find_removal_target(root / "no-such-folder", "tiny"));
    EXPECT_TRUE(fs::exists(root / "documents" / "taxes.pdf"));
}

TEST(ModelStore, RemovesAFolderWithEverythingInIt) {
    TempDir root;
    write_repacked_folder(root / "tiny");
    write_file(root / "tiny" / "weights.safetensors.part", "half");
    // A link inside the folder goes, but not the file that it names.
    write_file(root / "keep.bin", "keep");
    fs::create_symlink(root / "keep.bin", root / "tiny" / "keep-link.bin");

    auto target = hub::find_removal_target(root.path(), "tiny");
    ASSERT_TRUE(target) << target.error().describe();
    ASSERT_TRUE(hub::remove_model_folder(*target));
    EXPECT_FALSE(fs::exists(root / "tiny"));
    EXPECT_TRUE(fs::exists(root / "keep.bin"));
}

TEST(ModelStore, RemovesOnlyTheLinkOfALinkedFolder) {
    TempDir models;
    TempDir elsewhere;
    write_repacked_folder(elsewhere / "tiny");
    fs::create_directory_symlink(elsewhere / "tiny", models / "tiny");

    auto target = hub::find_removal_target(models.path(), "tiny");
    ASSERT_TRUE(target) << target.error().describe();
    EXPECT_TRUE(target->is_link);
    EXPECT_EQ(target->link_target, elsewhere / "tiny");
    EXPECT_EQ(target->bytes, 0u) << "a link frees no space";
    ASSERT_TRUE(hub::remove_model_folder(*target));
    EXPECT_FALSE(fs::exists(fs::symlink_status(models / "tiny")));
    EXPECT_TRUE(fs::exists(elsewhere / "tiny" / "config.json"));

    // A link that names nothing can go too.
    fs::create_directory_symlink(elsewhere / "gone", models / "dangling");
    auto dangling = hub::find_removal_target(models.path(), "dangling");
    ASSERT_TRUE(dangling) << dangling.error().describe();
    ASSERT_TRUE(hub::remove_model_folder(*dangling));
    EXPECT_FALSE(fs::exists(fs::symlink_status(models / "dangling")));
}

} // namespace
} // namespace macinfer::test
