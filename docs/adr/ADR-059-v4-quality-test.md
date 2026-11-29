# ADR-059: A quality test with known answers for V4 routing changes

Date: 2026-11-24
Status: Accepted

## Context

ADR-057 added cache-aware routing: the router adds a bonus to the experts that are in RAM. A bonus of 0.32 is the default of `macinfer chat`, and since 2026-11-24 of `macinfer generate` too. It decodes about 1.5 times faster, but the answers are not the reference model's. ADR-057 measured how often the top token stays the same: 98.8% of the positions for code and 92.8% for prose. A different answer can be as good as the exact one, so these numbers do not show quality. ADR-057 asked for a task benchmark with right and wrong answers.

A short sample of `generate` with the bonus also gave a greeting that repeated itself, where the exact model's greeting did not. One sample does not show a loss, but it made the test the next step.

## Decision

1. `bench/prompts/quality.jsonl` holds 100 questions with one right answer each, 20 of each kind: word problems, weekdays, the output of a small Python program, the tallest or shortest person, and lists. `tools/quality.py make` wrote it with the fixed seed 20261124. The script computes each answer, so the answer key is right by construction. The numbers and names are random, so the model cannot know the questions from its training data.
2. Each question asks for a last line "Answer: <answer>". The grader takes the last such line of the reply. It compares numbers as numbers and lists item by item. For a weekday or a name, the right one must be in the line and no other one.
3. `bench_v4_quality` opens the runner once. Each question gets a new conversation in chat mode, with greedy decoding and up to 512 new tokens. The expert cache keeps its contents between questions, as in a long chat.
4. `tools/quality.py grade` compares two runs with a sign test. A sign test counts the questions that only one run got right and ignores the others. The grade also gives the share of repeated word triples, to catch replies that loop. A repeated triple is three words in a row that occur again in the same reply.
5. Before a routing change that changes the answers becomes a default, this test runs it against the exact model.
6. The bonus of 0.32 stays the default of `chat` and `generate`.

## Alternatives Considered

- A public benchmark such as GSM8K. Its questions are probably in the training data, and it needs a download. Its full set is about 1,300 questions, which take about 10 hours at 6 tokens/s.
- A second model that grades free answers. No second model fits next to V4 in 24 GB, and its grades are not repeatable.
- Only the logit comparison of ADR-057. It shows how much the answers change, not whether they get worse.
- Sampling with a temperature and many runs per question. It gives more signal per question, but takes many times longer.

## Consequences

Measured on the M5 Pro on 2026-11-24, with Xcode 27.3 beta 2 and the release build. The automatic expert cache held 9.06 GB at the start. Each run started after a pause of 60 s.

| | Exact, bonus 0 | Bonus 0.32 | Bonus 0.32, again |
| --- | --- | --- | --- |
| Right answers | 98 of 100 | 99 of 100 | 99 of 100 |
| Word problems | 20 | 20 | 20 |
| Weekdays | 20 | 20 | 20 |
| Python output | 18 | 19 | 19 |
| Tallest or shortest | 20 | 20 | 20 |
| Lists | 20 | 20 | 20 |
| Replies cut at 512 tokens | 1 | 1 | 1 |
| Tokens per reply, mean | 138 | 134 | 140 |
| Repeated word triples | 9.3% | 8.5% | 9.1% |
| Decode | 5.66 tokens/s | 9.55 tokens/s | 9.54 tokens/s |
| Read from the SSD | 32.6 TB | 20.2 TB | 20.8 TB |
| Time for 100 questions | 47 min | 30 min | 31 min |

- The bonus changes the words of most replies, but not their answers. 86 of 100 replies differ from the exact model's reply, and the two bonus runs differ in 72 of 100. One question was right only in the exact run and two only in the bonus run. The sign test gives p = 1.0, so the test shows no difference. The two bonus runs got the same questions right.
- All wrong answers come from one kind of program: it prints the most frequent letter of a string. The model miscounts the letters with both routings, and a reply that counts again can pass 512 tokens. `code-03` was right in the exact run after 466 tokens, and both bonus runs reached the limit before an answer.
- The share of repeated word triples stays the same, so the test shows no loops.
- The exact model gets 98 of 100 right, so the test can only show a large loss. If a routing loses questions and gains none, the sign test needs 6 lost questions for p < 0.05. A loss of up to 5 questions in 100 does not show. A harder set, where the exact model gets about 60 to 80% right, can show smaller losses. That set is open.
- The test covers chat mode with short replies. Thinking mode, long answers and free writing are not tested. A long reply can drift further, because each changed token changes all the tokens after it.
- The exact run decoded at 5.66 tokens/s, slower than the 6.67 of ADR-057. It read 1.6 times as much from the SSD as a bonus run, for 47 minutes without a pause. ADR-057 saw that a long run makes the SSD slower. RAM also got short twice in this run, and the cache gave 1.98 GB back to other apps, down to 7.09 GB. The first and last 50 questions decoded at 5.63 and 5.70 tokens/s, so the smaller cache cost little. The bonus runs kept 9.06 GB.
- The M1 Pro was not measured.
