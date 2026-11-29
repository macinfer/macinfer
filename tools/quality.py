"""A quality test with right and wrong answers: does a change of the model's routing make its
answers worse? (ADR-059). The first use: cache-aware routing of DeepSeek-V4 (ADR-057).

Run it from the repository root:

    uv run tools/quality.py make                  # writes bench/prompts/quality.jsonl
    uv run tools/quality.py grade RUN.jsonl [RUN2.jsonl]

`make` writes 100 questions, 20 of each of five kinds. A script computes each answer, so
every answer is right by construction:

    arith    word problems with three to five steps of integer arithmetic
    weekday  the day of the week some hundreds of days before or after a given day
    code     the output of a small Python program; the script runs the program
    order    who is the tallest, the shortest or in the middle, from shuffled comparisons
    list     a list of words in alphabetical order, or a count of numbers past a limit

Each question asks the model to end its reply with a line "Answer: <answer>". A fixed seed
makes the same questions on every run. The file must stay the same, or results stop being
comparable, so `make` does not overwrite it. Pass --force to write it again.

`bench_v4_quality` runs the questions and writes one line per question with the model's
reply. `grade` reads the last "Answer:" of each reply and compares it with the right
answer: numbers as numbers, words without case, lists item by item. With two runs it also
counts the questions that only one run got right, and gives the sign test's p-value for
them: the chance of a split at least this uneven if both runs were equally good. It also
reports how often a reply repeats itself: the share of its word triples that appeared
before in the same reply.
"""

import argparse
import json
import math
import pathlib
import random
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "bench" / "prompts" / "quality.jsonl"
SEED = 20261124
PER_KIND = 20
SUFFIX = '\n\nEnd your reply with a last line of the form "Answer: <answer>".'

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NAMES = ["Ada", "Bruno", "Chiara", "Dmitri", "Elif", "Farah", "Goran", "Hana", "Ivo", "Jun",
         "Kofi", "Lena", "Mateo", "Nora", "Omar", "Priya"]
WORDS = ["river", "copper", "lantern", "meadow", "orbit", "pepper", "quartz", "saddle",
         "timber", "violet", "walnut", "anchor", "basil", "candle", "dolphin", "ember",
         "falcon", "garnet", "harbor", "island", "juniper", "kettle", "lemon", "marble",
         "nectar", "olive", "pillow", "raven", "silver", "tulip", "umber", "velvet"]


# Word problems. Each template returns (text, answer) for random numbers that give an
# integer answer at every step.
def arith(rng):
    kind = rng.randrange(5)
    if kind == 0:
        trays, per_tray = rng.randint(6, 14), rng.randint(12, 30)
        total = trays * per_tray
        morning = rng.randint(total // 6, total // 3)
        banks = rng.choice([2, 3, 4, 5])
        rest = total - morning - rng.randint(total // 6, total // 3)
        rest -= rest % banks
        afternoon = total - morning - rest
        return (f"A bakery bakes {trays} trays of {per_tray} rolls each. It sells {morning} rolls "
                f"in the morning and {afternoon} rolls in the afternoon. It shares the rest "
                f"equally among {banks} food banks. How many rolls does each food bank get?",
                rest // banks)
    if kind == 1:
        speed1, hours1 = rng.randint(40, 90), rng.randint(2, 5)
        speed2, hours2 = rng.randint(30, 80), rng.randint(1, 4)
        back = rng.randint(10, 60)
        return (f"A truck drives {hours1} hours at {speed1} km per hour, then {hours2} "
                f"hour{'s' if hours2 > 1 else ''} at {speed2} km per hour. Then it drives {back} km back the way it came. How far "
                f"is the truck from where it started, in km?",
                speed1 * hours1 + speed2 * hours2 - back)
    if kind == 2:
        price, count = rng.randint(3, 19), rng.randint(4, 12)
        price2, count2 = rng.randint(20, 60), rng.randint(2, 5)
        paid = (price * count + price2 * count2) // 50 * 50 + 50 * rng.randint(1, 3)
        return (f"Mia buys {count} notebooks at {price} euros each and {count2} backpacks at "
                f"{price2} euros each. She pays with {paid} euros. How many euros of change "
                f"does she get?",
                paid - price * count - price2 * count2)
    if kind == 3:
        a_rate, b_rate = rng.randint(3, 9), rng.randint(2, 8)
        hours, defects = rng.randint(5, 12), rng.randint(3, 15)
        boxes = rng.choice([4, 5, 6, 8])
        good = (a_rate + b_rate) * hours - defects
        good -= good % boxes
        defects = (a_rate + b_rate) * hours - good
        return (f"Machine A makes {a_rate} parts per hour and machine B makes {b_rate} parts per "
                f"hour. Both run for {hours} hours. {defects} of the parts are defective and "
                f"go in the bin. The good parts go into boxes of {boxes}. How many full boxes "
                f"are there?",
                good // boxes)
    start = rng.randint(200, 900)
    weeks, per_week = rng.randint(3, 8), rng.randint(15, 45)
    spent = rng.randint(30, 150)
    bonus = rng.choice([2, 3])
    return (f"Leo has {start} dollars. He saves {per_week} dollars every week for {weeks} "
            f"weeks, then spends {spent} dollars on a bike. Then his savings are multiplied "
            f"by {bonus} by a matching program. How many dollars does he have now?",
            (start + per_week * weeks - spent) * bonus)


def weekday(rng):
    day = rng.randrange(7)
    n = rng.randint(100, 999)
    if rng.random() < 0.5:
        return (f"Today is {DAYS[day]}. What day of the week will it be {n} days from today?",
                DAYS[(day + n) % 7])
    return (f"Today is {DAYS[day]}. What day of the week was it {n} days ago?",
            DAYS[(day - n) % 7])


def code(rng):
    kind = rng.randrange(4)
    if kind == 0:
        n, m = rng.randint(8, 20), rng.randint(2, 5)
        program = (f"total = 0\nfor i in range(1, {n}):\n    if i % {m} == 0:\n"
                   f"        total += i * i\n    else:\n        total -= i\nprint(total)")
    elif kind == 1:
        values = [rng.randint(-9, 20) for _ in range(rng.randint(6, 9))]
        k = rng.randint(2, 6)
        program = (f"xs = {values}\nys = [x * 2 for x in xs if x > {k}]\n"
                   f"print(sum(ys) - len(ys))")
    elif kind == 2:
        word = "".join(rng.choice("abcde") for _ in range(rng.randint(9, 14)))
        program = (f"s = \"{word}\"\ncounts = {{}}\nfor ch in s:\n"
                   f"    counts[ch] = counts.get(ch, 0) + 1\n"
                   f"best = max(sorted(counts), key=lambda c: counts[c])\n"
                   f"print(best + str(counts[best]))")
    else:
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        steps = rng.randint(5, 9)
        program = (f"a, b = {a}, {b}\nfor _ in range({steps}):\n    a, b = b, (a + b) % 10\n"
                   f"print(a * 10 + b)")
    lines = []
    # One dict for globals and locals, so that the lambda of a program sees its variables.
    exec(program, {"print": lambda *args: lines.append(" ".join(map(str, args)))})
    return ("What does this Python program print? Give the exact output.\n\n"
            f"```python\n{program}\n```"), lines[-1]


def order(rng):
    people = rng.sample(NAMES, rng.choice([4, 5]))
    # people[0] is the tallest; each fact compares two neighbors, in a shuffled order.
    facts = []
    for taller, shorter in zip(people, people[1:]):
        facts.append(f"{taller} is taller than {shorter}." if rng.random() < 0.5
                     else f"{shorter} is shorter than {taller}.")
    rng.shuffle(facts)
    ask = rng.randrange(3)
    if ask == 0:
        question, answer = "Who is the tallest?", people[0]
    elif ask == 1:
        question, answer = "Who is the shortest?", people[-1]
    else:
        question, answer = "Who is the second shortest?", people[-2]
    return " ".join(facts) + " " + question, answer


def listing(rng):
    if rng.random() < 0.5:
        words = rng.sample(WORDS, rng.randint(6, 8))
        return ("Sort these words in alphabetical order, as one comma-separated list: "
                + ", ".join(words) + ".", ", ".join(sorted(words)))
    numbers = [rng.randint(1, 99) for _ in range(rng.randint(10, 14))]
    limit = rng.randint(30, 70)
    return (f"How many of these numbers are greater than {limit}? "
            + ", ".join(map(str, numbers)) + ".", sum(1 for x in numbers if x > limit))


KINDS = [("arith", arith), ("weekday", weekday), ("code", code), ("order", order),
         ("list", listing)]


def make(force):
    if QUESTIONS.exists() and not force:
        print(f"{QUESTIONS.relative_to(ROOT)} exists; pass --force to write it again")
        return 1
    rng = random.Random(SEED)
    rows = []
    for kind, make_one in KINDS:
        for i in range(PER_KIND):
            text, answer = make_one(rng)
            rows.append({"id": f"{kind}-{i + 1:02d}", "kind": kind, "prompt": text + SUFFIX,
                         "answer": str(answer)})
    QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
    with QUESTIONS.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} questions to {QUESTIONS.relative_to(ROOT)}")
    return 0


def normalize(text):
    text = re.sub(r"[*`$\\]", "", text).strip()
    text = re.sub(r"^(the answer is|answer)\s*[:=]?\s*", "", text, flags=re.I)
    return text.strip().rstrip(".").strip()


def last_answer(reply):
    found = re.findall(r"answer\**\s*[:：]\s*(.+)", reply, flags=re.I)
    return normalize(found[-1]) if found else None


def correct(given, expected):
    if given is None:
        return False
    number = re.fullmatch(r"-?\d+(\.\d+)?", expected)
    if number:
        found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", given)
        return bool(found) and math.isclose(float(found[0].replace(",", "")), float(expected))
    if "," in expected:
        items = [w.strip().lower() for w in re.split(r"[,\s]+", given) if w.strip()]
        return items == [w.strip().lower() for w in expected.split(",")]
    # A word: the right one must be there, and no other choice of its kind (a day or a name).
    words = re.findall(r"[a-z0-9]+", given.lower())
    if "".join(words) == re.sub(r"[^a-z0-9]", "", expected.lower()):
        return True
    choices = {w.lower() for w in DAYS + NAMES}
    named = {w for w in words if w in choices}
    return named == {expected.lower()}


def repeats(reply):
    words = reply.lower().split()
    triples = list(zip(words, words[1:], words[2:]))
    if not triples:
        return 0.0
    seen, again = set(), 0
    for t in triples:
        again += t in seen
        seen.add(t)
    return again / len(triples)


def load(path):
    with open(path) as f:
        return {row["id"]: row for row in map(json.loads, filter(str.strip, f))}


def sign_test(a, b):
    """Two-sided p-value of a split of a + b discordant questions into a and b."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def grade(runs):
    questions = load(QUESTIONS)
    results = []
    for path in runs:
        replies = load(path)
        missing = [q for q in questions if q not in replies]
        if missing:
            print(f"{path}: no reply for {len(missing)} questions, the first {missing[0]}")
        scores = {q: correct(last_answer(replies[q]["answer"]), questions[q]["answer"])
                  for q in questions if q in replies}
        results.append((path, replies, scores))
        meta = next(iter(replies.values()), {})
        print(f"\n{path} (cache bonus {meta.get('cache_bonus', '?')}):")
        by_kind = Counter()
        total_kind = Counter()
        for q, ok in scores.items():
            total_kind[questions[q]["kind"]] += 1
            by_kind[questions[q]["kind"]] += ok
        for kind, _ in KINDS:
            print(f"  {kind:8s} {by_kind[kind]:3d} of {total_kind[kind]:3d} right")
        tokens = [r["new_tokens"] for r in replies.values()]
        seconds = sum(r["decode_seconds"] for r in replies.values())
        print(f"  all      {sum(scores.values()):3d} of {len(scores):3d} right; "
              f"{sum(tokens) / max(len(tokens), 1):.0f} tokens per reply, "
              f"{sum(1 for r in replies.values() if r['stop'] != 'stop token')} cut at the "
              f"token limit, {sum(max(t - 1, 0) for t in tokens) / max(seconds, 1e-9):.2f} "
              f"tokens/s; repeated word triples {100 * sum(map(repeats, (r['answer'] for r in replies.values()))) / max(len(replies), 1):.1f}%")
        wrong = [q for q, ok in scores.items() if not ok]
        if wrong:
            print("  wrong: " + ", ".join(
                f"{q} ({last_answer(replies[q]['answer'])!r} for {questions[q]['answer']!r})"
                for q in wrong))
    if len(results) == 2:
        (pa, _, sa), (pb, _, sb) = results
        both = [q for q in sa if q in sb]
        only_a = [q for q in both if sa[q] and not sb[q]]
        only_b = [q for q in both if sb[q] and not sa[q]]
        print(f"\n{len(both)} questions in both runs: {len(only_a)} right only in the first "
              f"({', '.join(only_a) or 'none'}), {len(only_b)} right only in the second "
              f"({', '.join(only_b) or 'none'}); sign test p = "
              f"{sign_test(len(only_a), len(only_b)):.3f}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make_parser = sub.add_parser("make", help="write bench/prompts/quality.jsonl")
    make_parser.add_argument("--force", action="store_true")
    grade_parser = sub.add_parser("grade", help="grade one or two runs of bench_v4_quality")
    grade_parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    if args.command == "make":
        return make(args.force)
    if len(args.runs) > 2:
        parser.error("grade takes one or two runs")
    return grade(args.runs)


if __name__ == "__main__":
    sys.exit(main())
