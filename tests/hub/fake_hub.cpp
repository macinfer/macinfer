// Implementation of the local Hugging Face Hub test server (tests/hub/fake_hub.hpp; design doc:
// Hub). Keeps cpp-httplib out of fake_hub.hpp so pull tests compile faster.
#include "hub/fake_hub.hpp"

#include <httplib.h>

#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <span>
#include <thread>

#include "hub/digest.hpp"

namespace macinfer::test {

struct FakeHub::Impl {
    explicit Impl(FakeHub& owner) : owner_(owner) {
        add_routes();
        hub_port_ = hub_.bind_to_any_port("127.0.0.1");
        storage_port_ = storage_.bind_to_any_port("127.0.0.1");
        hub_thread_ = std::thread([this] { hub_.listen_after_bind(); });
        storage_thread_ = std::thread([this] { storage_.listen_after_bind(); });
        hub_.wait_until_ready();
        storage_.wait_until_ready();
    }

    ~Impl() {
        hub_.stop();
        storage_.stop();
        hub_thread_.join();
        storage_thread_.join();
    }

    std::string endpoint() const { return std::format("http://127.0.0.1:{}", hub_port_); }

    bool allowed(const httplib::Request& request, httplib::Response& response) {
        {
            const std::scoped_lock lock(mutex_);
            hub_auth_.push_back(request.get_header_value("Authorization"));
        }
        if (!owner_.required_token.empty() &&
            request.get_header_value("Authorization") != "Bearer " + owner_.required_token) {
            response.status = 401;
            response.set_content(R"({"error":"Invalid credentials"})", "application/json");
            return false;
        }
        return true;
    }

    static nlohmann::json list_entry(const std::string& path, const File& file) {
        nlohmann::json entry = {{"type", "file"}, {"path", path}, {"size", file.bytes.size()}};
        const auto bytes = std::as_bytes(std::span(file.bytes));
        if (file.large) {
            hub::Hasher sha(hub::ChecksumKind::Sha256, file.bytes.size());
            sha.update(bytes);
            entry["oid"] = std::string(40, 'f'); // the id of the pointer file, not of the bytes
            entry["lfs"] = {{"oid", sha.finish()}, {"size", file.bytes.size()}};
        } else {
            hub::Hasher git(hub::ChecksumKind::GitBlobSha1, file.bytes.size());
            git.update(bytes);
            entry["oid"] = git.finish();
        }
        return entry;
    }

    void add_routes() {
        const std::string repo = kRepo;
        hub_.Get("/api/models/" + repo + "/revision/(.+)",
                 [this](const httplib::Request& request, httplib::Response& response) {
                     if (!allowed(request, response)) {
                         return;
                     }
                     const nlohmann::json body = {{"id", kRepo},
                                                  {"sha", kCommit},
                                                  {"gated", false},
                                                  {"cardData", {{"license", "apache-2.0"}}}};
                     response.set_content(body.dump(), "application/json");
                 });
        hub_.Get("/api/models/" + repo + "/tree/" + kCommit, [this](const httplib::Request& request,
                                                                    httplib::Response& response) {
            if (!allowed(request, response)) {
                return;
            }
            const std::scoped_lock lock(mutex_);
            const std::size_t first =
                request.has_param("cursor") ? std::stoul(request.get_param_value("cursor")) : 0;
            nlohmann::json list = nlohmann::json::array();
            // A folder entry, which pull must skip.
            if (first == 0) {
                list.push_back({{"type", "directory"}, {"path", "tokenizer"}, {"size", 0}});
            }
            std::size_t index = 0;
            for (const auto& [path, file] : files_) {
                if (index >= first && index < first + owner_.page_size) {
                    list.push_back(list_entry(path, file));
                }
                ++index;
            }
            if (owner_.repeat_first_file && first > 0 && !files_.empty()) {
                list.push_back(list_entry(files_.begin()->first, files_.begin()->second));
            }
            if (first + owner_.page_size < files_.size()) {
                response.set_header(
                    "Link",
                    std::format("<{}/api/models/{}/tree/{}?recursive=true&cursor={}>; rel=\"next\"",
                                endpoint(), kRepo, kCommit, first + owner_.page_size));
            }
            response.set_content(list.dump(), "application/json");
        });
        hub_.Get("/" + repo + "/resolve/" + kCommit + "/(.+)",
                 [this](const httplib::Request& request, httplib::Response& response) {
                     if (!allowed(request, response)) {
                         return;
                     }
                     const std::string path = request.matches[1];
                     const std::scoped_lock lock(mutex_);
                     const auto found = files_.find(path);
                     if (found == files_.end()) {
                         response.status = 404;
                         return;
                     }
                     if (found->second.large) {
                         response.set_redirect(std::format("http://127.0.0.1:{}/cdn/{}",
                                                           storage_port_,
                                                           httplib::encode_uri_component(path)),
                                               302);
                         return;
                     }
                     response.set_content(found->second.bytes, "application/octet-stream");
                 });
        storage_.Get(
            "/cdn/(.+)", [this](const httplib::Request& request, httplib::Response& response) {
                const std::string path = httplib::decode_uri_component(request.matches[1]);
                std::string bytes;
                {
                    const std::scoped_lock lock(mutex_);
                    storage_auth_.push_back(request.get_header_value("Authorization"));
                    ranges_.push_back(request.get_header_value("Range"));
                    ++downloads_[path];
                    const auto found = files_.find(path);
                    if (found == files_.end()) {
                        response.status = 404;
                        return;
                    }
                    bytes = found->second.bytes;
                }
                if (owner_.refuse_ranges.load() && !request.get_header_value("Range").empty()) {
                    response.status = 416;
                    return;
                }
                if (owner_.failures_left.load() > 0) {
                    --owner_.failures_left;
                    response.status = 503;
                    return;
                }
                if (owner_.corrupt.load() && !bytes.empty()) {
                    bytes.back() = static_cast<char>(bytes.back() ^ 0x5a);
                }
                if (owner_.cut_after.load() > 0 && request.get_header_value("Range").empty()) {
                    // A transfer that breaks: the length says more bytes than the body has.
                    response.status = 200;
                    const std::size_t keep = std::min(owner_.cut_after.load(), bytes.size());
                    response.set_content_provider(
                        bytes.size(), "application/octet-stream",
                        [bytes, keep](std::size_t offset, std::size_t, httplib::DataSink& sink) {
                            if (offset < keep) {
                                sink.write(bytes.data() + offset, keep - offset);
                                return true;
                            }
                            return false; // drop the connection
                        });
                    return;
                }
                if (owner_.ignore_range.load()) {
                    response.status = 200; // a fixed 200 turns httplib's range handling off
                }
                response.set_content(bytes, "application/octet-stream");
            });
    }

    FakeHub& owner_;
    httplib::Server hub_;
    httplib::Server storage_;
    int hub_port_ = 0;
    int storage_port_ = 0;
    std::thread hub_thread_;
    std::thread storage_thread_;
    std::mutex mutex_;
    std::map<std::string, File> files_;
    std::map<std::string, int> downloads_;
    std::vector<std::string> ranges_;
    std::vector<std::string> hub_auth_;
    std::vector<std::string> storage_auth_;
};

FakeHub::FakeHub() : impl_(std::make_unique<Impl>(*this)) {}

FakeHub::~FakeHub() = default;

std::string FakeHub::endpoint() const {
    return impl_->endpoint();
}

void FakeHub::add_file(const std::string& path, std::string bytes, bool large) {
    const std::scoped_lock lock(impl_->mutex_);
    impl_->files_[path] = {std::move(bytes), large};
}

void FakeHub::set_config(const std::string& model_type) {
    add_file("config.json", nlohmann::json{{"model_type", model_type}}.dump(), false);
}

int FakeHub::downloads(const std::string& path) {
    const std::scoped_lock lock(impl_->mutex_);
    return impl_->downloads_[path];
}

std::vector<std::string> FakeHub::ranges() {
    const std::scoped_lock lock(impl_->mutex_);
    return impl_->ranges_;
}

std::vector<std::string> FakeHub::hub_auth() {
    const std::scoped_lock lock(impl_->mutex_);
    return impl_->hub_auth_;
}

std::vector<std::string> FakeHub::storage_auth() {
    const std::scoped_lock lock(impl_->mutex_);
    return impl_->storage_auth_;
}

} // namespace macinfer::test
