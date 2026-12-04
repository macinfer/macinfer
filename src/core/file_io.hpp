// File access with pread and pwrite (design doc: Expert streaming, I/O path).
//
// pread takes the offset as an argument and does not move a shared file position.
// So several reader threads can use one File at the same time with no lock. This is
// the base of the expert reader: each thread reads a different expert block.
//
// F_NOCACHE tells macOS not to keep the read bytes in its file cache. The engine
// keeps experts in its own slot pool, so a second copy in the OS cache only wastes
// RAM and pushes other data out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

#include "core/error.hpp"

namespace macinfer {

class File {
public:
    // Opens an existing file for reading.
    static Result<File> open_read(const std::filesystem::path& path);
    // Creates a file for writing, or truncates an existing one.
    static Result<File> create(const std::filesystem::path& path);
    // Opens a file for reading and writing, and creates it when it is missing. The bytes of an
    // existing file stay, so a download can continue at the end of a part file.
    static Result<File> open_write(const std::filesystem::path& path);

    File() = default;
    File(File&& other) noexcept;
    File& operator=(File&& other) noexcept;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File();

    bool is_open() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }
    const std::filesystem::path& path() const noexcept { return path_; }

    // Current size in bytes, from fstat.
    Result<std::uint64_t> size() const;

    // Reads exactly out.size() bytes at offset. A read past the end of the file is
    // an error, not a short read. Retries after EINTR and after partial reads.
    Status read_exact(std::uint64_t offset, std::span<std::byte> out) const;

    // Writes all bytes at offset. Retries after EINTR and after partial writes.
    Status write_exact(std::uint64_t offset, std::span<const std::byte> data) const;

    // Turns the macOS file cache off or on for this descriptor (fcntl F_NOCACHE).
    Status set_no_cache(bool enabled) const;

    // Turns the kernel's read-ahead off or on (fcntl F_RDAHEAD). Random expert reads
    // gain nothing from read-ahead, so the expert reader turns it off.
    Status set_read_ahead(bool enabled) const;

    // Flushes written data to the disk (fsync).
    Status sync() const;

private:
    File(int fd, std::filesystem::path path) : fd_(fd), path_(std::move(path)) {}

    int fd_ = -1;
    std::filesystem::path path_;
};

// A whole file mapped read-only into memory (mmap). A read of a page that the macOS file
// cache does not hold yet loads it from the SSD, and under memory pressure the OS drops
// such clean pages again. So a mapping can be larger than the RAM. The DeepSeek-V4 CPU
// reference maps its 155 GB checkpoint this way (ADR-045). The streaming engine does not:
// it reads experts into its own slot pool, past the cache (F_NOCACHE).
class MappedFile {
public:
    static Result<MappedFile> map(const std::filesystem::path& path);

    MappedFile() = default;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile();

    // The file's bytes. Empty for an empty file. Valid while the mapping lives.
    std::span<const std::byte> bytes() const noexcept {
        return {static_cast<const std::byte*>(address_), length_};
    }
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    void unmap() noexcept;

    void* address_ = nullptr;
    std::size_t length_ = 0;
    std::filesystem::path path_;
};

// Tells the OS that bytes of a mapped file will be read soon (madvise MADV_WILLNEED), so it
// starts to read them from the SSD in the background. The range is widened to whole pages.
// A read through page faults alone loads a few pages at a time, which is far slower than
// the SSD can deliver. For memory that is not file-backed, the call does nothing.
void advise_will_need(std::span<const std::byte> bytes) noexcept;

// Reads a whole small file, such as config.json, into a string.
Result<std::string> read_text_file(const std::filesystem::path& path);

// Writes a string to a file. It writes a temporary file first and renames it, so a
// crash never leaves a half-written file under the final name.
Status write_text_file(const std::filesystem::path& path, std::string_view text);

// The macOS file cache and a file (ADR-015). F_NOCACHE does not bypass pages that the cache
// already holds: a read of such a page comes from RAM, and a "cold" SSD measurement is then
// too fast. cached_fraction() tells how much of a file the cache holds, from 0 to 1 (mincore
// on a read-only mapping). drop_cached_pages() writes the file's changed pages to disk, then
// drops all its pages from the cache (msync with MS_INVALIDATE, as `vmtouch -e` does). No
// root is needed, and other files keep their pages, unlike `sudo purge`.
Result<double> cached_fraction(const std::filesystem::path& path);
Status drop_cached_pages(const std::filesystem::path& path);

} // namespace macinfer
