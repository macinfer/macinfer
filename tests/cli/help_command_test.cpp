// Tests for the help of the macinfer program (src/cli/help.hpp, src/cli/flags.hpp and main() in
// src/cli/main.cpp). They run the program as a person runs it, and they compare the option
// lists of the help and the options of its examples with the lists that the parsers accept.
#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/flags.hpp"
#include "cli/help.hpp"
#include "cli/run_macinfer.hpp"
#include "core/version.hpp"

namespace macinfer::test {
namespace {

using cli::CommandHelp;
using cli::ExampleHelp;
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

// The words of a command line, split at spaces. A quoted prompt splits too, and the test
// ignores every word that is not an option.
std::vector<std::string_view> words_of(std::string_view line) {
    std::vector<std::string_view> words;
    std::size_t start = 0;
    while (start < line.size()) {
        const std::size_t end = std::min(line.find(' ', start), line.size());
        words.push_back(line.substr(start, end - start));
        start = end + 1;
    }
    return words;
}

// A text without its terminal styles: each "ESC [ ... m" goes away.
std::string without_styles(std::string_view text) {
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
            i = text.find('m', i);
            if (i == std::string_view::npos) {
                break;
            }
            continue;
        }
        out += text[i];
    }
    return out;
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
        const std::string kind = args.back().starts_with('-') ? "option" : "command";
        EXPECT_NE(run.err.find("unknown " + kind + " \"" + args.back() + "\""), std::string::npos)
            << run.err;
        EXPECT_EQ(run.err.find("did you mean"), std::string::npos) << run.err;
        EXPECT_NE(run.err.find("macinfer --help"), std::string::npos) << run.err;
    }
}

// A typo in a command or a flag names the closest one. One typo for each branch of
// unknown_command(): ClosestNameNeedsFewEdits covers the limits of the distance.
TEST(HelpCommand, TypoNamesTheClosestCommand) {
    const std::vector<std::pair<std::string, std::string>> typos = {{"caht", "chat"},
                                                                    {"--verison", "--version"}};
    for (const auto& [typo, meant] : typos) {
        const auto run = run_macinfer({typo});
        EXPECT_EQ(run.exit_code, 2) << typo;
        EXPECT_NE(run.err.find("(did you mean \"" + meant + "\"?)"), std::string::npos) << run.err;
    }
}

TEST(HelpCommand, TypoInAnOptionNamesTheClosestOption) {
    const auto run = run_macinfer({"models", "--jsn"});
    EXPECT_EQ(run.exit_code, 2);
    EXPECT_EQ(run.err, "error: unknown option --jsn (did you mean --json?)\n");
    const auto far = run_macinfer({"models", "--everything"});
    EXPECT_EQ(far.exit_code, 2);
    EXPECT_EQ(far.err, "error: unknown option --everything\n");
}

TEST(HelpCommand, ClosestNameNeedsFewEdits) {
    EXPECT_EQ(cli::edit_distance("chat", "chat"), 0U);
    EXPECT_EQ(cli::edit_distance("caht", "chat"), 1U); // a swap is one edit
    EXPECT_EQ(cli::edit_distance("sever", "serve"), 2U);
    EXPECT_EQ(cli::edit_distance("", "rm"), 2U);
    const std::vector<std::string_view> names = {"rm", "chat", "serve", "-h", "-v"};
    EXPECT_EQ(cli::closest_name("rn", names), "rm");
    EXPECT_EQ(cli::closest_name("sever", names), "serve"); // two edits are fine for five letters
    EXPECT_EQ(cli::closest_name("xy", names), "");         // two edits are too many for two letters
    EXPECT_EQ(cli::closest_name("-x", names), "");         // one letter gets no guess
    EXPECT_EQ(cli::closest_name("chta", names), "chat");
}

TEST(HelpCommand, VersionAnswersBothFlags) {
    for (const char* flag : {"--version", "-v"}) {
        const auto run = run_macinfer({flag});
        EXPECT_EQ(run.exit_code, 0) << flag;
        EXPECT_EQ(run.out, "MacInfer " + std::string(version()) + "\n") << flag;
    }
}

// `macinfer help --help` and `macinfer help help` print the top help, and
// `macinfer help chat --help` still prints the help of chat.
TEST(HelpCommand, HelpOfHelpIsTheTopHelp) {
    for (const auto& args :
         {std::vector<std::string>{"help", "--help"}, std::vector<std::string>{"help", "-h"},
          std::vector<std::string>{"help", "help"}}) {
        const auto run = run_macinfer(args);
        EXPECT_EQ(run.exit_code, 0) << args.back();
        EXPECT_EQ(run.out, cli::top_help(version())) << args.back();
    }
    const auto run = run_macinfer({"help", "chat", "--help"});
    EXPECT_EQ(run.out, cli::command_help(*cli::find_command("chat")));
}

// Color adds the styles and changes no other character, so the plain help and its tests hold
// for a terminal too.
TEST(HelpCommand, ColorOnlyAddsStyles) {
    const auto colored = cli::top_help(version(), true);
    EXPECT_NE(colored.find(cli::kBold), std::string::npos);
    EXPECT_EQ(without_styles(colored), cli::top_help(version()));
    for (const auto& command : kCommands) {
        const auto text = cli::command_help(command, true);
        EXPECT_NE(text.find(std::string(cli::kBold) + "Usage:"), std::string::npos) << command.name;
        EXPECT_EQ(without_styles(text), cli::command_help(command)) << command.name;
    }
}

// Each example runs a command that exists, and each option in it is an option of that command,
// so an example cannot keep an option that a later change removes.
TEST(HelpCommand, ExamplesUseRealCommandsAndOptions) {
    std::vector<ExampleHelp> examples(cli::kTopExamples.begin(), cli::kTopExamples.end());
    for (const auto& command : kCommands) {
        examples.insert(examples.end(), command.examples.begin(), command.examples.end());
        if (!command.examples.empty()) {
            // At least one example of a command runs that command.
            EXPECT_TRUE(std::ranges::any_of(command.examples, [&](const ExampleHelp& example) {
                return words_of(example.command)[1] == command.name;
            })) << command.name;
        }
    }
    for (const auto& example : examples) {
        const auto words = words_of(example.command);
        ASSERT_GE(words.size(), 2U) << example.command;
        EXPECT_EQ(words[0], "macinfer") << example.command;
        const auto* command = cli::find_command(words[1]);
        ASSERT_NE(command, nullptr) << example.command;
        for (const auto word : words) {
            if (word.starts_with("--")) {
                EXPECT_NE(find_option(*command, word), nullptr) << example.command;
            }
        }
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
        EXPECT_TRUE(
            expected.starts_with("macinfer " + name + "\n" + std::string(command.summary) + "\n\n"))
            << expected;
        EXPECT_NE(expected.find("\nUsage:\n  macinfer " + std::string(command.usage) + "\n"),
                  std::string::npos)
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
