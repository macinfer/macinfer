// Tests for the help of the macinfer program (src/cli/help.hpp, src/cli/flags.hpp and main() in
// src/cli/main.cpp). They run the program as a person runs it, and they compare the option
// lists of the help with the lists that the parsers accept.
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "cli/flags.hpp"
#include "cli/help.hpp"
#include "cli/run_macinfer.hpp"
#include "core/version.hpp"

namespace macinfer::test {
namespace {

using cli::CommandHelp;
using cli::kCommands;
using cli::kParsers;
using cli::OptionHelp;

// The lines of a text, without the line breaks.
std::vector<std::string_view> lines_of(std::string_view text) {
    std::vector<std::string_view> lines;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t end = std::min(text.find('\n', start), text.size());
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

const OptionHelp* find_option(const CommandHelp& command, std::string_view flag) {
    const auto found = std::ranges::find(command.options, flag, &OptionHelp::flag);
    return found == command.options.end() ? nullptr : &*found;
}

TEST(HelpCommand, TopHelpGoesToStdout) {
    for (const char* flag : {"--help", "-h", "help"}) {
        const auto run = run_macinfer({flag});
        EXPECT_EQ(run.exit_code, 0) << flag;
        EXPECT_EQ(run.out, cli::top_help(version())) << flag;
        EXPECT_TRUE(run.err.empty()) << run.err;
    }
    const auto text = cli::top_help(version());
    for (const auto& command : kCommands) {
        EXPECT_NE(text.find("\n  " + std::string(command.name) + " "), std::string::npos)
            << command.name;
    }
}

TEST(HelpCommand, NoCommandIsAMistake) {
    const auto run = run_macinfer({});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_TRUE(run.out.empty()) << run.out;
    EXPECT_EQ(run.err, cli::top_help(version()));
}

TEST(HelpCommand, UnknownCommandNamesIt) {
    for (const auto& args :
         {std::vector<std::string>{"foo"}, std::vector<std::string>{"help", "foo"},
          std::vector<std::string>{"--bogus"}}) {
        const auto run = run_macinfer(args);
        EXPECT_EQ(run.exit_code, 2);
        EXPECT_NE(run.err.find("unknown command \"" + args.back() + "\""), std::string::npos)
            << run.err;
        EXPECT_NE(run.err.find("macinfer --help"), std::string::npos) << run.err;
    }
}

// Every command answers --help, -h and `macinfer help <command>` on stdout, also after other
// arguments, and it never reads a model folder for it.
TEST(HelpCommand, EveryCommandAnswersHelp) {
    for (const auto& command : kCommands) {
        const std::string name(command.name);
        const auto expected = cli::command_help(command);
        for (const auto& args :
             {std::vector<std::string>{name, "--help"}, std::vector<std::string>{name, "-h"},
              std::vector<std::string>{"help", name},
              std::vector<std::string>{name, "/nonexistent/model", "--help"}}) {
            const auto run = run_macinfer(args);
            EXPECT_EQ(run.exit_code, 0) << name;
            EXPECT_EQ(run.out, expected) << name;
            EXPECT_TRUE(run.err.empty()) << name << ": " << run.err;
        }
        EXPECT_TRUE(expected.starts_with("Usage: macinfer " + std::string(command.usage)))
            << expected;
    }
}

TEST(HelpCommand, TooFewArgumentsShowTheUsageOfTheCommand) {
    for (const char* name : {"chat", "generate", "info", "tokenize", "bench"}) {
        const auto run = run_macinfer({name});
        EXPECT_EQ(run.exit_code, 2) << name;
        const auto* command = cli::find_command(name);
        ASSERT_NE(command, nullptr);
        EXPECT_EQ(run.err, cli::usage_error(*command) + "\n");
    }
}

TEST(HelpCommand, FitsATerminal) {
    std::vector<std::string> texts = {cli::top_help(version())};
    for (const auto& command : kCommands) {
        texts.push_back(cli::command_help(command));
    }
    for (const auto& text : texts) {
        for (const auto line : lines_of(text)) {
            EXPECT_LE(line.size(), cli::kHelpWidth) << line;
            EXPECT_FALSE(line.ends_with(' ')) << "[" << line << "]";
        }
    }
}

// Each option that a parser accepts is in the help of its command, with a value when the parser
// reads one, and for the family of the parser.
TEST(HelpCommand, ListsEveryOptionThatAParserAccepts) {
    for (const auto& parser : kParsers) {
        const auto* command = cli::find_command(parser.command);
        ASSERT_NE(command, nullptr) << parser.command;
        const auto check = [&](std::string_view flag, bool takes_value) {
            const auto* option = find_option(*command, flag);
            ASSERT_NE(option, nullptr) << parser.command << " " << flag;
            EXPECT_EQ(!option->value.empty(), takes_value) << parser.command << " " << flag;
            if (parser.family != 0) {
                EXPECT_TRUE(option->families == 0 || (option->families & parser.family) != 0)
                    << parser.command << " " << flag << " misses a family";
            }
        };
        for (const auto flag : parser.with_value) {
            check(flag, true);
        }
        for (const auto flag : parser.alone) {
            check(flag, false);
        }
    }
}

// Each option in the help of a command with parsers is accepted by every parser of a family
// that the help names.
TEST(HelpCommand, ListsNoOptionThatTheParsersRefuse) {
    for (const auto& command : kCommands) {
        for (const auto& option : command.options) {
            for (const auto& parser : kParsers) {
                if (parser.command != command.name) {
                    continue;
                }
                const bool named = parser.family == 0 || option.families == 0 ||
                                   (option.families & parser.family) != 0;
                if (!named) {
                    continue;
                }
                const bool accepted = std::ranges::contains(parser.with_value, option.flag) ||
                                      std::ranges::contains(parser.alone, option.flag);
                EXPECT_TRUE(accepted)
                    << command.name << " " << option.flag << " for family " << parser.family;
            }
        }
    }
}

TEST(HelpCommand, WrapsAtTheWidth) {
    EXPECT_EQ(cli::wrap("aaa bbb ccc", 7, 0), "aaa bbb\nccc");
    EXPECT_EQ(cli::wrap("aaa bbb", 9, 4), "aaa\n    bbb");
    EXPECT_EQ(cli::wrap("one\n  kept  as is", 80, 0), "one\n  kept  as is");
    // "Qwen 4" stays on one line.
    EXPECT_EQ(cli::wrap("run Qwen 4 now", 9, 0), "run\nQwen 4\nnow");
}

} // namespace
} // namespace macinfer::test
