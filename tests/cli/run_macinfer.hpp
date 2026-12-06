// Runs the macinfer program in a test, as an app runs it, and keeps its exit code and both
// outputs. The CLI tests share it (tests/cli/). MACINFER_CLI_PATH is the built program.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace macinfer::test {

struct ProgramRun {
    int exit_code = -1;
    std::string out;
    std::string err;
};

// Reads a pipe to its end.
inline std::string read_all(int fd) {
    std::string text;
    std::array<char, 4096> buffer{};
    for (ssize_t got; (got = ::read(fd, buffer.data(), buffer.size())) > 0;) {
        text.append(buffer.data(), static_cast<std::size_t>(got));
    }
    ::close(fd);
    return text;
}

// Runs `macinfer <args>` to its end. The environment is the test's without the variables that
// pick model folders, Hugging Face servers and tokens, plus `env` ("NAME=value" entries). HOME
// names a folder that does not exist, unless `env` sets it, so no test reads the folders or
// the Hugging Face token of the user. stdin is `input`, or /dev/null when `input` is -1, so no
// program waits for the terminal that runs the tests. The outputs are small, so reading stdout
// first and then stderr cannot fill a pipe.
inline ProgramRun run_macinfer_with_input(const std::vector<std::string>& args, int input,
                                          const std::vector<std::string>& env) {
    static constexpr std::array<std::string_view, 7> kRemoved = {
        "MACINFER_MODELS_DIR=", "MACINFER_REPACK=", "HF_ENDPOINT=", "HF_TOKEN=",
        "HF_TOKEN_PATH=",       "HF_HOME=",         "HOME="};
    std::vector<std::string> environment;
    for (char** entry = environ; *entry != nullptr; ++entry) {
        const std::string_view text(*entry);
        if (std::ranges::none_of(kRemoved,
                                 [&](std::string_view name) { return text.starts_with(name); })) {
            environment.emplace_back(text);
        }
    }
    const bool home_given = std::ranges::any_of(
        env, [](const std::string& entry) { return entry.starts_with("HOME="); });
    if (!home_given) {
        environment.emplace_back("HOME=/nonexistent/macinfer-test-home");
    }
    environment.insert(environment.end(), env.begin(), env.end());
    std::vector<std::string> words = {MACINFER_CLI_PATH};
    words.insert(words.end(), args.begin(), args.end());
    const auto pointers = [](std::vector<std::string>& texts) {
        std::vector<char*> out;
        out.reserve(texts.size() + 1);
        for (auto& text : texts) {
            out.push_back(text.data());
        }
        out.push_back(nullptr);
        return out;
    };
    auto argv = pointers(words);
    auto envp = pointers(environment);

    ProgramRun run;
    std::array<int, 2> out{};
    std::array<int, 2> err{};
    if (::pipe(out.data()) != 0 || ::pipe(err.data()) != 0) {
        ADD_FAILURE() << "pipe: " << std::strerror(errno);
        return run;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (input >= 0) {
        posix_spawn_file_actions_adddup2(&actions, input, STDIN_FILENO);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    }
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err[1], STDERR_FILENO);
    for (const int fd : {out[0], out[1], err[0], err[1]}) {
        posix_spawn_file_actions_addclose(&actions, fd);
    }
    pid_t pid = -1;
    const int spawned = ::posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&actions);
    ::close(out[1]);
    ::close(err[1]);
    run.out = read_all(out[0]);
    run.err = read_all(err[0]);
    if (spawned != 0) {
        ADD_FAILURE() << "cannot start " << words[0] << ": " << std::strerror(spawned);
        return run;
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
        run.exit_code = WEXITSTATUS(status);
    }
    return run;
}

inline ProgramRun run_macinfer(const std::vector<std::string>& args,
                               const std::vector<std::string>& env = {}) {
    return run_macinfer_with_input(args, -1, env);
}

// Runs `macinfer <args>` with a terminal as its stdin, as when a person runs it, and types
// `typed` into the terminal, for example "y\n". The terminal is a pseudo-terminal: the test
// writes to one end, and the program reads from the other end, where isatty() is true.
inline ProgramRun run_macinfer_in_terminal(const std::vector<std::string>& args,
                                           std::string_view typed,
                                           const std::vector<std::string>& env = {}) {
    const int terminal = ::posix_openpt(O_RDWR | O_NOCTTY);
    if (terminal < 0 || ::grantpt(terminal) != 0 || ::unlockpt(terminal) != 0) {
        ADD_FAILURE() << "posix_openpt: " << std::strerror(errno);
        return {};
    }
    const int input = ::open(::ptsname(terminal), O_RDWR | O_NOCTTY);
    if (input < 0) {
        ADD_FAILURE() << "cannot open the terminal: " << std::strerror(errno);
        ::close(terminal);
        return {};
    }
    // The terminal keeps the typed line until the program reads it.
    if (::write(terminal, typed.data(), typed.size()) != static_cast<ssize_t>(typed.size())) {
        ADD_FAILURE() << "cannot type into the terminal: " << std::strerror(errno);
    }
    ProgramRun run = run_macinfer_with_input(args, input, env);
    ::close(input);
    ::close(terminal);
    return run;
}

} // namespace macinfer::test
