// Reusable interactive terminal prompts (design doc: Repository layout, cli/).
//
// Gives pull, chat, and serve one shared prompt widget with arrow-key selection on real
// terminals (via POSIX termios) and numbered line input as a fallback for dumb terminals
// and unit tests. Never prompts when stdin or stdout is not a terminal, or when CI or
// MACINFER_NON_INTERACTIVE is set, so pipes, scripts, and desktop apps keep working.
#pragma once

#include <cstddef>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace macinfer::cli {

// True when stdin and stdout are attached to an interactive terminal and neither CI nor
// MACINFER_NON_INTERACTIVE disables prompts.
bool is_interactive_terminal();

// True when ANSI styles can be written to stdout (respects NO_COLOR and TERM=dumb).
bool stdout_supports_color();

// One selectable item in a prompt menu.
struct Choice {
    std::string label;
    std::string detail;
    bool disabled = false;
};

class Prompter {
public:
    // Creates a prompter bound to the given streams. Set raw_tty true only when in is
    // STDIN_FILENO attached to an interactive terminal that supports ANSI cursor moves.
    Prompter(std::istream& in, std::ostream& out, bool color = false, bool raw_tty = false);

    // Creates a prompter attached to std::cin and std::cout with terminal detection.
    static Prompter terminal();

    // Displays choices and returns the chosen index, or nullopt if the user cancels (Esc,
    // q, Ctrl-C, or EOF) or no choice is enabled.
    std::optional<std::size_t> select(std::string_view question, std::span<const Choice> choices,
                                      std::size_t default_index = 0);

    // Asks a yes/no question. Pressing Enter chooses default_yes. Returns nullopt on EOF or
    // explicit cancel ('q').
    std::optional<bool> confirm(std::string_view question, bool default_yes = true);

    // Reads one line of text with an optional default shown in brackets. Returns nullopt on
    // EOF.
    std::optional<std::string> input(std::string_view question,
                                     std::string_view default_value = {});

    // Prints a dim informational line when color is enabled, or plain text otherwise.
    void dim_line(std::string_view text);

private:
    std::optional<std::size_t> select_raw(std::string_view question,
                                          std::span<const Choice> choices,
                                          std::size_t default_index);
    std::optional<std::size_t> select_line(std::string_view question,
                                           std::span<const Choice> choices,
                                           std::size_t default_index);

    std::istream& in_;
    std::ostream& out_;
    bool color_ = false;
    bool raw_tty_ = false;
};

} // namespace macinfer::cli
