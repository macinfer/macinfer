// Tests for the macinfer-repack program (tools/repack/main.cpp). A parent process, for
// example aistudio, runs the program and reads its stdout through a pipe. Each progress
// line must reach the pipe when the program prints it, not when the program ends.
#include <gtest/gtest.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <poll.h>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "experts/repack.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "test_support.hpp"

extern char** environ;

namespace macinfer::test {
namespace {

// A child process whose stdout is the write end of a pipe. The object kills and reaps the
// process when it dies, also when a test fails.
class PipedChild {
public:
    PipedChild() = default;
    PipedChild(const PipedChild&) = delete;
    PipedChild& operator=(const PipedChild&) = delete;
    ~PipedChild() {
        if (pid_ > 0) {
            ::kill(pid_, SIGKILL);
            int status = 0;
            ::waitpid(pid_, &status, 0);
        }
        if (read_fd_ >= 0) {
            ::close(read_fd_);
        }
    }

    // Starts the program args[0]. stdin and stderr stay those of the test.
    void start(const std::vector<std::string>& args) {
        std::array<int, 2> fds{};
        ASSERT_EQ(::pipe(fds.data()), 0) << std::strerror(errno);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, fds[0]);
        posix_spawn_file_actions_addclose(&actions, fds[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& arg : args) {
            argv.push_back(const_cast<char*>(arg.c_str()));
        }
        argv.push_back(nullptr);
        pid_t pid = -1;
        const int spawned = ::posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
        ::close(fds[1]);
        read_fd_ = fds[0];
        ASSERT_EQ(spawned, 0) << "cannot start " << args[0] << ": " << std::strerror(spawned);
        pid_ = pid;
    }

    // The bytes that arrive before the first newline, the end of the pipe or the time limit.
    std::string first_line(std::chrono::milliseconds limit) const {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        std::string text;
        while (text.find('\n') == std::string::npos) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            pollfd ready{read_fd_, POLLIN, 0};
            if (left.count() <= 0 || ::poll(&ready, 1, static_cast<int>(left.count())) <= 0) {
                break;
            }
            std::array<char, 4096> buffer{};
            const ssize_t got = ::read(read_fd_, buffer.data(), buffer.size());
            if (got <= 0) {
                break;
            }
            text.append(buffer.data(), static_cast<std::size_t>(got));
        }
        return text;
    }

    bool running() const {
        int status = 0;
        return pid_ > 0 && ::waitpid(pid_, &status, WNOHANG) == 0;
    }

    int wait_exit() {
        std::array<char, 4096> buffer{};
        while (read_fd_ >= 0 && ::read(read_fd_, buffer.data(), buffer.size()) > 0) {
        }
        int status = 0;
        const pid_t waited = ::waitpid(pid_, &status, 0);
        pid_ = -1;
        return waited > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

private:
    pid_t pid_ = -1;
    int read_fd_ = -1;
};

TEST(RepackTool, SendsEachStdoutLineThroughAPipeAtOnce) {
    TempDir model;
    write_synthetic_gpt_oss(model.path());
    // experts.json is a named pipe that no process writes. With --verify-only, the tool
    // prints its first line and then waits in open() for a writer. So it stays alive after
    // the line, as it does during a long repack.
    TempDir out;
    ASSERT_EQ(::mkfifo((out / "experts.json").c_str(), 0600), 0) << std::strerror(errno);

    PipedChild child;
    ASSERT_NO_FATAL_FAILURE(child.start({MACINFER_REPACK_PATH, model.path().string(), "--out",
                                         out.path().string(), "--verify-only"}));
    const std::string line = child.first_line(std::chrono::seconds(10));
    EXPECT_TRUE(child.running()) << "the tool ended instead of waiting for experts.json";
    EXPECT_TRUE(line.ends_with(" experts per layer\n"))
        << "stdout gave '" << line << "' in 10 s; the tool holds its lines in a buffer";
}

TEST(RepackTool, RepacksAndVerifiesSmallGlm5Next) {
    TempDir model;
    std::filesystem::copy_file(fixture("glm5_next/small_config.json"), model / "config.json");
    std::filesystem::copy_file(fixture("glm5_next/small_model.safetensors"),
                               model / "model.safetensors");
    TempDir out;

    PipedChild child;
    ASSERT_NO_FATAL_FAILURE(
        child.start({MACINFER_REPACK_PATH, model.path().string(), "--out", out.path().string()}));
    EXPECT_EQ(child.wait_exit(), 0);
    EXPECT_TRUE(experts::is_repacked(out.path()));
}

TEST(RepackTool, RepacksAndVerifiesSmallMistral5) {
    TempDir model;
    std::filesystem::copy_file(fixture("mistral5/small_params.json"), model / "params.json");
    std::filesystem::copy_file(fixture("mistral5/small_model.safetensors"),
                               model / "consolidated-00001-of-00001.safetensors");
    TempDir out;

    PipedChild child;
    ASSERT_NO_FATAL_FAILURE(
        child.start({MACINFER_REPACK_PATH, model.path().string(), "--out", out.path().string()}));
    EXPECT_EQ(child.wait_exit(), 0);
    EXPECT_TRUE(experts::is_repacked(out.path()));
}

} // namespace
} // namespace macinfer::test
