// Reusable interactive terminal prompts (design doc: Repository layout, cli/).
#include "cli/prompt.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <format>
#include <termios.h>
#include <unistd.h>

#include "cli/help.hpp"

namespace macinfer::cli {
namespace {

bool env_truthy(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return false;
    }
    const std::string_view view(value);
    return view != "0" && view != "false" && view != "FALSE";
}

bool is_dumb_term() {
    const char* term = std::getenv("TERM");
    return term != nullptr && std::string_view(term) == "dumb";
}

// Restores terminal flags on scope exit so Ctrl-C or an early return never leaves raw mode on.
class RawModeGuard {
public:
    explicit RawModeGuard(int fd) : fd_(fd) {
        if (tcgetattr(fd_, &saved_) != 0) {
            return;
        }
        termios raw = saved_;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        if (tcsetattr(fd_, TCSAFLUSH, &raw) == 0) {
            active_ = true;
        }
    }

    ~RawModeGuard() {
        if (active_) {
            (void)tcsetattr(fd_, TCSAFLUSH, &saved_);
        }
    }

    RawModeGuard(const RawModeGuard&) = delete;
    RawModeGuard& operator=(const RawModeGuard&) = delete;

    bool active() const { return active_; }

private:
    int fd_ = -1;
    termios saved_{};
    bool active_ = false;
};

bool read_byte(int fd, char& byte) {
    while (true) {
        const ssize_t n = ::read(fd, &byte, 1);
        if (n == 1) {
            return true;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return false;
    }
}

std::string trim(std::string_view text) {
    std::size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start])) != 0) {
        ++start;
    }
    std::size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return std::string(text.substr(start, end - start));
}

std::optional<std::size_t> first_enabled(std::span<const Choice> choices, std::size_t preferred) {
    if (choices.empty()) {
        return std::nullopt;
    }
    if (preferred < choices.size() && !choices[preferred].disabled) {
        return preferred;
    }
    for (std::size_t i = 0; i < choices.size(); ++i) {
        if (!choices[i].disabled) {
            return i;
        }
    }
    return std::nullopt;
}

std::size_t move_enabled(std::span<const Choice> choices, std::size_t current, int delta) {
    const std::size_t n = choices.size();
    for (std::size_t step = 1; step <= n; ++step) {
        const std::size_t next = delta > 0 ? (current + step) % n : (current + n - (step % n)) % n;
        if (!choices[next].disabled) {
            return next;
        }
    }
    return current;
}

} // namespace

bool is_interactive_terminal() {
    if (::isatty(STDIN_FILENO) == 0 || ::isatty(STDOUT_FILENO) == 0) {
        return false;
    }
    return !env_truthy("CI") && !env_truthy("MACINFER_NON_INTERACTIVE");
}

bool stdout_supports_color() {
    if (::isatty(STDOUT_FILENO) == 0) {
        return false;
    }
    const char* no_color = std::getenv("NO_COLOR");
    if (no_color != nullptr && *no_color != '\0') {
        return false;
    }
    return !is_dumb_term();
}

Prompter::Prompter(std::istream& in, std::ostream& out, bool color, bool raw_tty)
    : in_(in), out_(out), color_(color), raw_tty_(raw_tty) {}

Prompter Prompter::terminal() {
    const bool interactive = is_interactive_terminal();
    const bool color = stdout_supports_color();
    return Prompter(std::cin, std::cout, color, interactive && !is_dumb_term());
}

std::optional<std::size_t> Prompter::select(std::string_view question,
                                            std::span<const Choice> choices,
                                            std::size_t default_index) {
    const auto initial = first_enabled(choices, default_index);
    if (!initial) {
        return std::nullopt;
    }
    if (raw_tty_) {
        return select_raw(question, choices, *initial);
    }
    return select_line(question, choices, *initial);
}

std::optional<std::size_t> Prompter::select_raw(std::string_view question,
                                                std::span<const Choice> choices,
                                                std::size_t default_index) {
    RawModeGuard raw(STDIN_FILENO);
    if (!raw.active()) {
        return select_line(question, choices, default_index);
    }

    std::size_t selected = default_index;
    std::size_t max_label = 0;
    for (const auto& choice : choices) {
        max_label = std::max(max_label, choice.label.size());
    }
    // Question line + one line per choice + one hint line.
    const std::size_t menu_lines = choices.size() + 2;

    const auto draw = [&](bool first_draw) {
        if (!first_draw) {
            out_ << "\x1b[" << menu_lines << "A\r\x1b[J";
        }
        if (color_) {
            out_ << kBold << question << kPlain << "\n";
        } else {
            out_ << question << "\n";
        }
        for (std::size_t i = 0; i < choices.size(); ++i) {
            const auto& c = choices[i];
            const bool active = i == selected;
            const std::string pad(max_label - c.label.size() + 2, ' ');
            if (c.disabled) {
                if (color_) {
                    out_ << "  " << kDim << c.label << pad << c.detail << kPlain << "\n";
                } else {
                    out_ << "  " << c.label << pad << c.detail << "\n";
                }
            } else if (active) {
                if (color_) {
                    out_ << kBold << "> " << c.label << kPlain << pad << kDim << c.detail << kPlain
                         << "\n";
                } else {
                    out_ << "> " << c.label << pad << c.detail << "\n";
                }
            } else {
                if (color_) {
                    out_ << "  " << c.label << pad << kDim << c.detail << kPlain << "\n";
                } else {
                    out_ << "  " << c.label << pad << c.detail << "\n";
                }
            }
        }
        const std::string_view hint = "Use arrows or 1-9, Enter to select, Esc to cancel";
        if (color_) {
            out_ << kDim << hint << kPlain << "\n";
        } else {
            out_ << hint << "\n";
        }
        out_.flush();
    };

    const auto collapse = [&](std::optional<std::size_t> chosen) {
        out_ << "\x1b[" << menu_lines << "A\r\x1b[J";
        if (chosen) {
            if (color_) {
                out_ << kBold << question << kPlain << " " << choices[*chosen].label << "\n";
            } else {
                out_ << question << " " << choices[*chosen].label << "\n";
            }
        }
        out_.flush();
    };

    draw(true);
    while (true) {
        char ch = 0;
        if (!read_byte(STDIN_FILENO, ch)) {
            collapse(std::nullopt);
            return std::nullopt;
        }
        if (ch == '\r' || ch == '\n') {
            collapse(selected);
            return selected;
        }
        if (ch == 3 || ch == 4 || ch == 'q' || ch == 'Q') {
            collapse(std::nullopt);
            return std::nullopt;
        }
        if (ch == 'k' || ch == 'K') {
            selected = move_enabled(choices, selected, -1);
            draw(false);
            continue;
        }
        if (ch == 'j' || ch == 'J') {
            selected = move_enabled(choices, selected, 1);
            draw(false);
            continue;
        }
        if (ch >= '1' && ch <= '9') {
            const auto idx = static_cast<std::size_t>(ch - '1');
            if (idx < choices.size() && !choices[idx].disabled) {
                collapse(idx);
                return idx;
            }
            continue;
        }
        if (ch == '\x1b') {
            // Check whether an arrow-key escape sequence follows right away.
            fd_set set;
            FD_ZERO(&set);
            FD_SET(STDIN_FILENO, &set);
            timeval tv{};
            tv.tv_usec = 25000;
            if (::select(STDIN_FILENO + 1, &set, nullptr, nullptr, &tv) <= 0) {
                collapse(std::nullopt);
                return std::nullopt;
            }
            char seq1 = 0;
            char seq2 = 0;
            if (!read_byte(STDIN_FILENO, seq1) || seq1 != '[' || !read_byte(STDIN_FILENO, seq2)) {
                collapse(std::nullopt);
                return std::nullopt;
            }
            if (seq2 == 'A') {
                selected = move_enabled(choices, selected, -1);
                draw(false);
            } else if (seq2 == 'B') {
                selected = move_enabled(choices, selected, 1);
                draw(false);
            }
        }
    }
}

std::optional<std::size_t> Prompter::select_line(std::string_view question,
                                                 std::span<const Choice> choices,
                                                 std::size_t default_index) {
    std::size_t max_label = 0;
    for (const auto& choice : choices) {
        max_label = std::max(max_label, choice.label.size());
    }
    out_ << question << "\n";
    for (std::size_t i = 0; i < choices.size(); ++i) {
        const auto& c = choices[i];
        const std::string pad(max_label - c.label.size() + 2, ' ');
        out_ << "  [" << (i + 1) << "] " << c.label;
        if (!c.detail.empty()) {
            out_ << pad << c.detail;
        }
        if (c.disabled) {
            out_ << " (unavailable)";
        } else if (i == default_index) {
            out_ << " (default)";
        }
        out_ << "\n";
    }
    while (true) {
        out_ << "Select [1-" << choices.size() << ", default " << (default_index + 1)
             << ", q to cancel]: ";
        out_.flush();
        std::string line;
        if (!std::getline(in_, line)) {
            return std::nullopt;
        }
        const std::string text = trim(line);
        if (text.empty()) {
            return default_index;
        }
        if (text == "q" || text == "Q") {
            return std::nullopt;
        }
        std::size_t picked = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), picked);
        if (ec == std::errc{} && end == text.data() + text.size() && picked >= 1 &&
            picked <= choices.size()) {
            if (choices[picked - 1].disabled) {
                out_ << "Choice " << picked << " is unavailable. Pick another.\n";
                continue;
            }
            return picked - 1;
        }
        out_ << "Enter a number from 1 to " << choices.size() << ", or q to cancel.\n";
    }
}

std::optional<bool> Prompter::confirm(std::string_view question, bool default_yes) {
    while (true) {
        out_ << question << (default_yes ? " [Y/n] " : " [y/N] ");
        out_.flush();
        std::string line;
        if (!std::getline(in_, line)) {
            return std::nullopt;
        }
        std::string text = trim(line);
        std::ranges::transform(text, text.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (text.empty()) {
            return default_yes;
        }
        if (text == "y" || text == "yes") {
            return true;
        }
        if (text == "n" || text == "no") {
            return false;
        }
        if (text == "q" || text == "quit") {
            return std::nullopt;
        }
        out_ << "Please answer y or n.\n";
    }
}

std::optional<std::string> Prompter::input(std::string_view question,
                                           std::string_view default_value) {
    if (default_value.empty()) {
        out_ << question << ": ";
    } else {
        out_ << question << " [" << default_value << "]: ";
    }
    out_.flush();
    std::string line;
    if (!std::getline(in_, line)) {
        return std::nullopt;
    }
    const std::string text = trim(line);
    if (text.empty()) {
        return std::string(default_value);
    }
    return text;
}

void Prompter::dim_line(std::string_view text) {
    if (color_) {
        out_ << kDim << text << kPlain << "\n";
    } else {
        out_ << text << "\n";
    }
    out_.flush();
}

} // namespace macinfer::cli
