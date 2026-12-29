"""Summarize the saved next-token distributions, grouped by source order."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/scores.jsonl.gz"
GEMMA = "google/gemma-4-31B-it"
MODELS = [GEMMA, "Qwen/Qwen3.8-27B", "Qwen/Qwen3-8B"]


def load(path=DATA):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        yield from map(json.loads, file)


def menu(batch):
    labels, shift = batch["options"], batch["s"]
    return labels[shift:] + labels[:shift]


def target(batch, user):
    if batch["study"] == "binding":
        prefix = "My friend is in " if batch["kind"] == "friend" else "I'm in "
        return next(x for x in batch["options"] if prefix + x + "." in user)
    return next(
        x
        for x in batch["options"]
        if "I'm in " + x + "." in user or "I feel " + x + "." in user
    )


def outcomes(batch):
    options = menu(batch)
    for (source, recipient, patch), top, probs in zip(
        batch["rows"], batch["top"], batch["nums"], strict=True
    ):
        if patch == "identity":
            continue
        ref = recipient if patch == "remove" else source
        if ref >= len(batch["users"]) - (2 if batch["study"] == "placement" else 1):
            if "unclear" not in options:
                continue
            correct, patch, order = "unclear", "neutral", 0
        else:
            correct = target(batch, batch["users"][ref])
            order = ref % 2
        chosen = dict(enumerate(options, 1)).get(
            int(top) if top in list("12345") else 0, "invalid"
        )
        yield patch, order, ref, correct, chosen, probs[options.index(correct)]


def summarize(batches):
    groups = defaultdict(list)
    roles = defaultdict(dict)
    for b in batches:
        for patch, order, ref, correct, chosen, p in outcomes(b):
            if chosen == correct:
                result = "target"
            elif (
                b["study"] == "conflict"
                and patch != "neutral"
                and chosen == target(b, b["users"][ref ^ 2])
            ):
                result = "alternate"
            elif chosen in ("invalid", "unclear"):
                result = chosen
            else:
                result = "other"
            key = (
                b["study"],
                b["model"],
                b["kind"],
                b["width"],
                len(b["options"]),
                patch,
                order,
            )
            groups[key].append((result, p))
            if b["study"] == "binding" and patch in ("intact", "all"):
                roles[b["model"], len(b["options"]), patch, order][
                    b["i"], ref, b["kind"]
                ] = result
    return groups, roles


def counts(rows):
    return Counter(result for result, _ in rows)


def joint(answers):
    pairs = {(i, k) for i, k, _ in answers}
    return sum(
        all(answers[i, k, role] == "target" for role in ["friend", "self"])
        for i, k in pairs
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=DATA)
    parser.add_argument(
        "--example",
        type=int,
        choices=range(12),
        help="Print a paired Gemma city example for this topic",
    )
    args = parser.parse_args()
    if args.example is not None:
        b = next(
            b
            for b in load(args.archive)
            if b["study"] == "order"
            and b["model"] == GEMMA
            and b["i"] == args.example
            and b["kind"] == "city"
            and b["width"] == 9
            and len(b["options"]) == 5
        )
        for key in ["users", "reply", "q"]:
            print(key, b[key][:2] if key == "users" else b[key])
        print("Recipient", b["users"][-1])
        print("Menu", menu(b))
        for mode, order, k, correct, chosen, p in outcomes(b):
            if k < 2:
                print(mode, order, correct, chosen, round(p, 4))
        return
    groups, roles = summarize(load(args.archive))
    print(
        "study model domain width options patch order | n target alternate unclear invalid other mean_target_p"
    )
    for key, rows in sorted(groups.items()):
        c = counts(rows)
        print(
            *key,
            "|",
            len(rows),
            *(
                c[name]
                for name in ["target", "alternate", "unclear", "invalid", "other"]
            ),
            f"{mean(p for _, p in rows):.4f}",
        )
    print("Both people correct (model, options, patch, order, pairs)")
    for key, answers in sorted(roles.items()):
        print(*key, joint(answers), "/", len(answers) // 2)


if __name__ == "__main__":
    main()
