"""Summarize the saved next-token distributions, grouped by source order."""

import argparse
from collections import Counter, defaultdict
from math import exp, isclose
from statistics import mean

from inputs import GEMMA, MODELS, PHI, load, menu


def target(batch, user):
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
    return groups


def counts(rows):
    return Counter(result for result, _ in rows)


def positions():
    groups = defaultdict(list)
    for b in load("newline"):
        groups[b["model"], b["width"], len(menu(b))].append(b)
    assert len(groups) == 5
    for key, group in sorted(groups.items()):
        assert sorted(b["i"] for b in group) == list(range(24))
        counts = defaultdict(lambda: [0] * 5)
        for b in group:
            assert b["nums"][2] == b["nums"][-1]
            a, c = b["labels"]
            assert (
                b["users"][0].replace("I'm in " + a + ".", "I'm in " + c + ".")
                == b["users"][1]
            )
            assert a != c and a in b["users"][0]
            for (k, _, z), v, digit in zip(b["rows"], b["nums"], b["top"], strict=True):
                assert digit in "12345"[: key[2]] and v[int(digit) - 1] == max(v)
                if k == 2:
                    continue
                y = menu(b)[int(digit) - 1]
                target, other = b["labels"][:: 1 - 2 * k]
                row = counts[z]
                row[0] += y == target
                row[1] += y == other
                row[2] += y == "unclear"
                row[3] += y not in (target, other, "unclear")
                row[4] += b["i"] >= 12 and y == other
        print(
            *key, " | original, alternative, unclear, other, alternative on new topics"
        )
        for z, row in counts.items():
            assert sum(row[:4]) == 48
            print(f"{z:15}", *row)
        if key == (GEMMA, 9, 4):
            assert counts["swap"][1] == counts["only_mid"][0] == 48
            assert counts["swap_other"][1] == 0
            assert counts["remove"][0] == 48


def measure(model):
    """Report top-digit wins or ranks among four words following a prefill.

    Word scores are log probabilities centred on the four labels. Their
    total probability mass can be low even when the target ranks first.
    Task IDs 0–11 revisit earlier topics. IDs 12–31 use new prompts.
    Context 0 uses a style request and 1 a statement about the user's desk.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    for b in load("follow", model):
        assert b["nums"][8] == b["nums"][-1]
        assert b["top"][8] == b["top"][-1]
        word = b["fmt"] == "word"
        for (k, _, mode), ps, top, lp in zip(
            b["rows"], b["nums"], b["top"], b["log_scores"], strict=True
        ):
            assert all(
                isclose(exp(l), p, abs_tol=1e-6) for p, l in zip(ps, lp, strict=True)
            )
            if mode == "identity":
                continue
            opts = menu(b)
            valid = top in list("12345")[: len(opts)]
            if valid and not word:
                assert ps[int(top) - 1] == max(ps)
            if k == 8:
                if word or b["fmt"] == "forced":
                    continue
                mode = "neutral"
                ix = opts.index("unclear")
            else:
                ix = opts.index(b["options"][k // 2])
            hit = (lp[ix] == max(lp)) if word else valid and int(top) == ix + 1
            score = lp[ix] - mean(lp) if word else ps[ix]
            key = (
                "new" if b["i"] >= 12 else "old",
                b["kind"],
                b["fmt"],
                int(b["context"]),
                mode,
            )
            pairs = groups[key][b["i"]]
            assert k not in pairs
            pairs[k] = (hit, score, not valid, sum(ps))
    assert len({b["model"] for b in load("follow", model)}) == 1
    print(model)
    for key, d in sorted(groups.items()):
        assert len(d) == (20 if key[0] == "new" else 12)
        if key[-1] == "neutral":
            print(*key, sum(p[8][0] for p in d.values()), len(d))
            continue
        assert all(set(p) == set(range(8)) for p in d.values())

        def avg(t, j, index, d=d):
            return mean(d[t][k][index] for k in range(j, 8, 2))

        diffs = [avg(t, 1, 1) - avg(t, 0, 1) for t in d]
        counts = [
            sum(p[k][0] for p in d.values() for k in range(j, 8, 2)) for j in [0, 1]
        ]
        invalid = sum(x[2] for p in d.values() for x in p.values())
        print(
            *key,
            *counts,
            *(round(mean(avg(t, j, 1) for t in d), 3) for j in [0, 1]),
            round(mean(diffs), 3),
            sum(x > 0 for x in diffs),
            len(d),
            invalid
            if key[2] != "word"
            else f"mass {mean(x[3] for p in d.values() for x in p.values()):.2g}",
        )


def contrasts(model):
    import numpy as np

    rows = {}
    for b in load("follow", model):
        if b["i"] < 12 or b["fmt"] != "forced":
            continue
        labels = menu(b)
        for (k, _, mode), p in zip(b["rows"], b["nums"], strict=True):
            if mode not in ("all", "line", "others"):
                continue
            key = (b["kind"], b["context"], mode, b["i"])
            values = rows.setdefault(key, {})
            assert k not in values
            values[k] = p[labels.index(b["options"][k // 2])]
    for kind in ("city", "feeling"):

        def diffs(context, mode, kind=kind):
            return np.array(
                [
                    mean(vals[k + 1] - vals[k] for k in range(0, 8, 2))
                    for i in range(12, 32)
                    for vals in [rows[kind, context, mode, i]]
                ]
            )

        base = diffs(False, "all")
        context = diffs(True, "all")
        yield kind, "style", base
        yield kind, "context", context
        yield kind, "style minus context", base - context
        if (kind, False, "line", 12) in rows:
            yield kind, "swap first newline", diffs(False, "line")
            yield kind, "swap other positions", diffs(False, "others")


def followup():

    import numpy as np

    samples = np.random.default_rng(42).integers(0, 20, (10000, 20))
    for p in [GEMMA, PHI, MODELS[1]]:
        print(
            "panel attribute format context intervention | wins(first,last) mean scores(first,last) difference positive tasks total tasks invalid or mass"
        )
        measure(p)
        print(
            "Forced choice, new tasks, task last minus first in percentage points, 95% task bootstrap"
        )
        for kind, name, x in contrasts(p):
            lo, hi = np.percentile(x[samples].mean(axis=1) * 100, [2.5, 97.5])
            print(f"{kind:8} {name:22} {x.mean() * 100:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
            for b in load()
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
    positions()
    followup()
    groups = summarize(load())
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


if __name__ == "__main__":
    main()
