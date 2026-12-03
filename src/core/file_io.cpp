#include "core/file_io.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace macinfer {
namespace {

std::string errno_text(int error) {
    return std::strerror(error);
}

} // namespace

Result<File> File::open_read(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int error = errno;
        const auto code = error == ENOENT ? ErrorCode::NotFound : ErrorCode::Io;
        return fail(code, "cannot open {}: {}", path.string(), errno_text(error));
    }
    return File(fd, path);
}

Result<File> File::create(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        return fail(ErrorCode::Io, "cannot create {}: {}", path.string(), errno_text(errno));
    }
    return File(fd, path);
}

Result<File> File::open_write(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) {
        return fail(ErrorCode::Io, "cannot open {} for writing: {}", path.string(),
                    errno_text(errno));
    }
    return File(fd, path);
}

File::File(File&& other) noexcept : fd_(other.fd_), path_(std::move(other.path_)) {
    other.fd_ = -1;
}

File& File::operator=(File&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
    }
    return *this;
}

File::~File() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

Result<std::uint64_t> File::size() const {
    struct stat info{};
    if (::fstat(fd_, &info) != 0) {
        return fail(ErrorCode::Io, "fstat {}: {}", path_.string(), errno_text(errno));
    }
    return static_cast<std::uint64_t>(info.st_size);
}

Status File::read_exact(std::uint64_t offset, std::span<std::byte> out) const {
    std::size_t done = 0;
    while (done < out.size()) {
        const ssize_t n =
            ::pread(fd_, out.data() + done, out.size() - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return fail(ErrorCode::Io, "read {} bytes at offset {} of {}: {}", out.size(), offset,
                        path_.string(), errno_text(errno));
        }
        if (n == 0) {
            return fail(ErrorCode::Io, "read {} bytes at offset {} of {}: end of file after {}",
                        out.size(), offset, path_.string(), done);
        }
        done += static_cast<std::size_t>(n);
    }
    return {};
}

Status File::write_exact(std::uint64_t offset, std::span<const std::byte> data) const {
    std::size_t done = 0;
    while (done < data.size()) {
        const ssize_t n = ::pwrite(fd_, data.data() + done, data.size() - done,
                                   static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return fail(ErrorCode::Io, "write {} bytes at offset {} of {}: {}", data.size(), offset,
                        path_.string(), errno_text(errno));
        }
        done += static_cast<std::size_t>(n);
    }
    return {};
}

Status File::set_no_cache(bool enabled) const {
    if (::fcntl(fd_, F_NOCACHE, enabled ? 1 : 0) == -1) {
        return fail(ErrorCode::Io, "F_NOCACHE on {}: {}", path_.string(), errno_text(errno));
    }
    return {};
}

Status File::set_read_ahead(bool enabled) const {
    if (::fcntl(fd_, F_RDAHEAD, enabled ? 1 : 0) == -1) {
        return fail(ErrorCode::Io, "F_RDAHEAD on {}: {}", path_.string(), errno_text(errno));
    }
    return {};
}

Status File::sync() const {
    if (::fsync(fd_) != 0) {
        return fail(ErrorCode::Io, "fsync {}: {}", path_.string(), errno_text(errno));
    }
    return {};
}

Result<std::string> read_text_file(const std::filesystem::path& path) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    auto size = file->size();
    if (!size) {
        return forward_error(size);
    }
    std::string text(*size, '\0');
    auto read = file->read_exact(0, std::as_writable_bytes(std::span(text)));
    if (!read) {
        return forward_error(read);
    }
    return text;
}

Status write_text_file(const std::filesystem::path& path, std::string_view text) {
    auto temp_path = path;
    temp_path += ".tmp";
    {
        auto file = File::create(temp_path);
        if (!file) {
            return forward_error(file);
        }
        auto written = file->write_exact(0, std::as_bytes(std::span(text)));
        if (!written) {
            return forward_error(written);
        }
    }
    std::error_code error;
    std::filesystem::rename(temp_path, path, error);
    if (error) {
        return fail(ErrorCode::Io, "rename {} to {}: {}", temp_path.string(), path.string(),
                    error.message());
    }
    return {};
}

void advise_will_need(std::span<const std::byte> bytes) noexcept {
    if (bytes.empty()) {
        return;
    }
    const auto page = static_cast<std::uintptr_t>(getpagesize());
    const auto begin = reinterpret_cast<std::uintptr_t>(bytes.data()) & ~(page - 1);
    const auto end = reinterpret_cast<std::uintptr_t>(bytes.data() + bytes.size());
    // Only a hint: a failure changes no result, so the return value is not checked.
    madvise(reinterpret_cast<void*>(begin), end - begin, MADV_WILLNEED);
}

Result<MappedFile> MappedFile::map(const std::filesystem::path& path) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    auto size = file->size();
    if (!size) {
        return forward_error(size);
    }
    MappedFile mapped;
    mapped.path_ = path;
    if (*size == 0) {
        return mapped; // mmap refuses a length of 0
    }
    // The mapping keeps the file's pages after the descriptor closes.
    void* address =
        mmap(nullptr, static_cast<std::size_t>(*size), PROT_READ, MAP_SHARED, file->fd(), 0);
    if (address == MAP_FAILED) {
        return fail(ErrorCode::Io, "mmap {}: {}", path.string(), std::strerror(errno));
    }
    mapped.address_ = address;
    mapped.length_ = static_cast<std::size_t>(*size);
    return mapped;
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : address_(other.address_), length_(other.length_), path_(std::move(other.path_)) {
    other.address_ = nullptr;
    other.length_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        unmap();
        address_ = other.address_;
        length_ = other.length_;
        path_ = std::move(other.path_);
        other.address_ = nullptr;
        other.length_ = 0;
    }
    return *this;
}

MappedFile::~MappedFile() {
    unmap();
}

void MappedFile::unmap() noexcept {
    if (address_ != nullptr) {
        munmap(address_, length_);
        address_ = nullptr;
        length_ = 0;
    }
}

Result<double> cached_fraction(const std::filesystem::path& path) {
    auto mapping = MappedFile::map(path);
    if (!mapping) {
        return forward_error(mapping);
    }
    const auto bytes = mapping->bytes();
    if (bytes.empty()) {
        return 0.0;
    }
    const auto page = static_cast<std::size_t>(getpagesize());
    std::vector<char> pages((bytes.size() + page - 1) / page);
    // macOS declares mincore with a non-const address; it only reads the page table.
    auto* address = reinterpret_cast<char*>(const_cast<std::byte*>(bytes.data()));
    if (mincore(address, bytes.size(), pages.data()) != 0) {
        return fail(ErrorCode::Io, "mincore {}: {}", path.string(), std::strerror(errno));
    }
    std::size_t resident = 0;
    for (const char flags : pages) {
        resident += (flags & MINCORE_INCORE) != 0 ? 1 : 0;
    }
    return static_cast<double>(resident) / static_cast<double>(pages.size());
}

Status drop_cached_pages(const std::filesystem::path& path) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    // Changed pages go to disk first: an invalidation must never lose a write.
    if (fsync(file->fd()) != 0) {
        return fail(ErrorCode::Io, "fsync {}: {}", path.string(), std::strerror(errno));
    }
    auto mapping = MappedFile::map(path);
    if (!mapping) {
        return forward_error(mapping);
    }
    const auto bytes = mapping->bytes();
    auto* address = const_cast<std::byte*>(bytes.data());
    if (!bytes.empty() && msync(address, bytes.size(), MS_INVALIDATE) != 0) {
        return fail(ErrorCode::Io, "msync {}: {}", path.string(), std::strerror(errno));
    }
    return {};
}

} // namespace macinfer
