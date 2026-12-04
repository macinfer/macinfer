// Checksums of downloaded files (design doc: Model downloads; ADR-087).
//
// Hugging Face lists one checksum for each file of a repo, of one of two kinds:
// - A large file, stored through Git LFS or Xet, has the SHA-256 of its bytes.
// - A small file, stored in git itself, has its git object id. That is the SHA-1 of the text
//   "blob <size>" and a zero byte, followed by the bytes of the file.
// `macinfer pull` computes the kind of checksum that the repo lists, and refuses a file whose
// checksum is different. So a broken download never reaches the repack.
//
// CommonCrypto, a part of macOS, computes both. Its SHA-256 uses the hash instructions of
// Apple silicon, so a check of a large file is limited by the SSD, not by the CPU.
#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>

#include "core/error.hpp"

namespace macinfer::hub {

enum class ChecksumKind {
    Sha256,      // the bytes of the file
    GitBlobSha1, // "blob <size>\0" and the bytes of the file
};

// A checksum that a repo lists for a file. The hex text is in lowercase.
struct Checksum {
    ChecksumKind kind = ChecksumKind::Sha256;
    std::string hex;
};

// Computes a checksum from bytes that arrive in parts, for example while a download runs.
class Hasher {
public:
    // A git object id starts with the size of the file, so the hasher needs it first.
    Hasher(ChecksumKind kind, std::uint64_t file_size);

    void update(std::span<const std::byte> bytes);
    // The checksum as lowercase hex. Call it once, after the last update().
    std::string finish();

    ChecksumKind kind() const noexcept { return kind_; }

private:
    ChecksumKind kind_;
    CC_SHA256_CTX sha256_{};
    CC_SHA1_CTX sha1_{};
};

// Lowercase hex text of bytes.
std::string to_hex(std::span<const unsigned char> bytes);

// Reads a whole file and computes its checksum. on_bytes, when set, gets the number of bytes
// of each read, so a caller can show progress on a large file.
Result<std::string> file_checksum(const std::filesystem::path& path, ChecksumKind kind,
                                  const std::function<void(std::uint64_t)>& on_bytes = {});

} // namespace macinfer::hub
