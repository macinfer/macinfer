// Checksums of downloaded files (hub/digest.hpp).
#include "hub/digest.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <vector>

#include "core/file_io.hpp"

namespace macinfer::hub {
namespace {

// CommonCrypto takes a 32-bit length, so a longer span goes in several parts.
constexpr std::size_t kMaxUpdate = std::size_t{1} << 30;

// The size of one read when a whole file is hashed. A large read keeps the SSD busy.
constexpr std::size_t kReadBytes = std::size_t{8} << 20;

} // namespace

Hasher::Hasher(ChecksumKind kind, std::uint64_t file_size) : kind_(kind) {
    if (kind_ == ChecksumKind::Sha256) {
        CC_SHA256_Init(&sha256_);
        return;
    }
    CC_SHA1_Init(&sha1_);
    // The header of a git blob object. The size is in decimal, and a zero byte ends it.
    const std::string header = std::format("blob {}", file_size);
    CC_SHA1_Update(&sha1_, header.data(), static_cast<CC_LONG>(header.size() + 1));
}

void Hasher::update(std::span<const std::byte> bytes) {
    while (!bytes.empty()) {
        const std::size_t part = std::min(bytes.size(), kMaxUpdate);
        const auto length = static_cast<CC_LONG>(part);
        if (kind_ == ChecksumKind::Sha256) {
            CC_SHA256_Update(&sha256_, bytes.data(), length);
        } else {
            CC_SHA1_Update(&sha1_, bytes.data(), length);
        }
        bytes = bytes.subspan(part);
    }
}

std::string Hasher::finish() {
    if (kind_ == ChecksumKind::Sha256) {
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
        CC_SHA256_Final(digest.data(), &sha256_);
        return to_hex(digest);
    }
    std::array<unsigned char, CC_SHA1_DIGEST_LENGTH> digest{};
    CC_SHA1_Final(digest.data(), &sha1_);
    return to_hex(digest);
}

std::string to_hex(std::span<const unsigned char> bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string text;
    text.reserve(bytes.size() * 2);
    for (const unsigned char byte : bytes) {
        text.push_back(kDigits[byte >> 4]);
        text.push_back(kDigits[byte & 0x0f]);
    }
    return text;
}

Result<std::string> file_checksum(const std::filesystem::path& path, ChecksumKind kind,
                                  const std::function<void(std::uint64_t)>& on_bytes) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    auto size = file->size();
    if (!size) {
        return forward_error(size);
    }
    // The file is read once, so a copy in the macOS file cache only pushes other data out.
    if (auto no_cache = file->set_no_cache(true); !no_cache) {
        return forward_error(no_cache);
    }
    Hasher hasher(kind, *size);
    std::vector<std::byte> buffer(kReadBytes);
    for (std::uint64_t offset = 0; offset < *size;) {
        const auto part =
            static_cast<std::size_t>(std::min<std::uint64_t>(kReadBytes, *size - offset));
        const std::span<std::byte> chunk(buffer.data(), part);
        if (auto read = file->read_exact(offset, chunk); !read) {
            return forward_error(read);
        }
        hasher.update(chunk);
        offset += part;
        if (on_bytes) {
            on_bytes(part);
        }
    }
    return hasher.finish();
}

} // namespace macinfer::hub
