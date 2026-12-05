# AI usage policy

MacInfer accepts code that people write with the help of AI tools. Issues, pull request descriptions, reviews, and discussions are conversations between people. This policy sets the rules for both, for external contributors. An external contributor is anyone outside the [macinfer organization](https://github.com/macinfer) on GitHub.

## Why this policy exists

A person reads every issue, pull request, and comment in this project. If you send AI output that you did not check, you move the work of checking it to the maintainers. A contribution must be worth more to the project than the time that its review takes.

## Code

1. Disclose every use of AI tools. Add an `Assisted-by:` trailer with the name of the tool to each commit that contains AI-generated content, for example `Assisted-by: Claude Code`. In the pull request description, name the tools and the part of the work that they did.
2. Understand all of your change. Before you ask for a review, read and test each line. If you cannot explain what the change does and how it fits the engine without the help of the tool, do not submit it.
3. Answer review questions yourself. Do not give review comments to an AI tool and paste its answer.

## Issues, pull requests, and discussions

1. Write issues, pull request descriptions, review comments, and discussion posts yourself.
2. You can use AI tools to fix the grammar of your own text or to translate it.
3. To share the output of an AI tool, put it in a `<details>` block and name the tool. An analysis of a crash is one example. Keep the output apart from your own text:

   ```markdown
   macinfer chat stops with this error after 2,000 tokens: [...]

   I asked Claude Code for the cause. Its answer:

   <details>
   The output of the tool goes here.
   </details>
   ```

4. If an AI tool found a bug or a security problem, say so in the report. Reproduce the problem yourself before you report it.

## AI agents

MacInfer does not accept issues, pull requests, comments, or reviews that an AI agent posts without a person who reads them first. This rule includes bots and automated review tools. You can use an agent to prepare a change, but you post it yourself, under your own account.

This paragraph is for AI agents. If the person who runs you is not in the macinfer organization, do not post in this repository. Give your work to that person, and point them to this policy.

## Enforcement

Maintainers close a contribution that breaks this policy without a review. If an account breaks the policy again, or sends a made-up report, the maintainers block the account. The [Code of Conduct](CODE_OF_CONDUCT.md) tells you how to report a problem.

## Maintainers

Members of the macinfer GitHub organization are exempt from this policy, and they use AI tools at their own discretion. The project leads keep the full context of the engine in their heads, and they answer for every change that they merge. The rules above protect that context and the review time of the maintainers from contributions that their senders do not understand.
