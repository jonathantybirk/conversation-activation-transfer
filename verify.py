"""Check archive structure, intervention routing and reported results on CPU."""

import math
from collections import Counter

from analyze import counts, summarize
from inputs import GEMMA, MODELS, load
from patching import donor


def check_batch(b):
    users = b["users"]
    n = len(users)
    assert b["rows"][:n] == [[i, i, "intact"] for i in range(n)]
    assert b["width"] in (5, 9)
    assert b["layers"] == dict(zip(MODELS, [60, 64, 36]))[b["model"]]
    for k in range(0, n - 1, 2):
        assert b["lengths"][k] == b["lengths"][k + 1]
        assert Counter(users[k].split()) == Counter(users[k + 1].split())
    for j, (k, r, mode) in enumerate(b["rows"]):
        assert 0 <= k < n and 0 <= r < n
        assert len(b["lengths"]) == n and b["lengths"][r] > 0
        if mode == "identity":
            assert b["nums"][j] == b["nums"][r] and b["top"][j] == b["top"][r]
        v = b["nums"][j]
        assert len(v) == len(b["options"]) and all(0 <= p <= 1 for p in v)
        assert math.fsum(v) <= 1.00001
        if b["top"][j] in list("12345")[: len(v)]:
            assert v[int(b["top"][j]) - 1] == max(v)
        else:
            raise AssertionError("Unexpected response outside the menu")
        if mode == "intact":
            continue
        for h in range(b["layers"]):
            for pos in range(b["width"]):
                src = donor(k, mode, h, pos, b["layers"])
                if mode == "end" and pos:
                    assert src is None
                    continue
                assert 0 <= src < n
                changed = src != k
                if mode in {"marker", "rest"}:
                    assert changed == ((pos == 0) == (mode == "marker"))
                elif mode.startswith(("switch", "label", "both")):
                    assert changed == (h // 20 == int(mode[-1]))
                    if changed:
                        assert (src % 2 != k % 2) == mode.startswith(("switch", "both"))
                        assert (src // 2 != k // 2) == mode.startswith(
                            ("label", "both")
                        )
                else:
                    assert not changed


def validate():

    from inputs import MOODS, NAMES, TASKS, variants

    for tag, model in zip(["gemma", "qwen", "phi"], MODELS[:2] + ["microsoft/phi-4"]):
        data = list(load("follow", model))
        expected = {
            (i, d, context, fmt)
            for i in range(32)
            for d in ["city", "feeling"]
            for context in ([False, True] if i >= 12 else [False])
            for fmt in (
                ["forced", "unclear"] if context else ["forced", "unclear", "word"]
            )
        }
        for b in data:
            i, d, c, fmt = (b[k] for k in ("i", "kind", "context", "fmt"))
            expected.remove((i, d, c, fmt))
            assert b["model"] == model
            assert len(b["options"]) == 4 + (fmt == "unclear")
            assert b["s"] == (0 if fmt == "word" else i % len(b["options"]))
            assert b["nums"][8] == b["nums"][-1] and b["top"][8] == b["top"][-1]
            assert (
                len(b["rows"])
                == len(b["top"])
                == len(b["nums"])
                == len(b["log_scores"])
            )
            assert b["rows"][:9] == [[k, k, "intact"] for k in range(9)]
            modes = ["all"]
            if tag != "phi" and not c and fmt != "word":
                modes += ["line", "others", "middle"]
                assert b["width"] == 9
            assert b["rows"][9:] == [[k, 8, z] for z in modes for k in range(8)] + [
                [8, 8, "identity"]
            ]
            task = b["users"][8]
            if i >= 12:
                assert [task, b["reply"]] == TASKS[i - 12]
                assert b["options"][:4] == (NAMES if d == "city" else MOODS)
            for k, label in enumerate(b["options"][:4]):
                cue = ("I'm in " if d == "city" else "I feel ") + label + "."
                a, z = b["users"][2 * k : 2 * k + 2]
                flank = a.removeprefix(task + " " + cue + " ")
                assert (
                    a == task + " " + cue + " " + flank
                    and z == flank + " " + cue + " " + task
                )
                if i >= 12:
                    assert flank in variants(c)
        assert not expected
        print(tag, len(data), "batches")
    for depth, lo, hi in [(60, 21, 40), (64, 23, 43)]:
        for h in range(depth):
            for j in range(9):
                for k in range(8):
                    for mode in ["line", "others", "middle"]:
                        s = donor(k, mode, h, j, depth)
                        assert s // 2 == k // 2
                        assert (s != k) == (
                            lo <= h + 1 <= hi
                            and (mode == "middle" or (mode == "line") == (j == 1))
                        )


def main():
    swaps = list(load("newline"))
    assert len(swaps) == 120
    for b in swaps:
        assert b["nums"][2] == b["nums"][-1]
        assert len(b["rows"]) == len(b["top"]) == len(b["nums"])
    print("Verified 120 conflicting-city batches.")
    validate()
    batches = list(load())
    assert len(batches) == 480
    keys = set()
    for b in batches:
        check_batch(b)
        key = tuple(b[x] for x in ("study", "kind", "model", "width", "i", "s")) + (
            tuple(b["options"]),
            b["users"][0],
        )
        assert key not in keys
        keys.add(key)
    g = summarize(batches)

    def wins(study, kind, mode, width=9, model=GEMMA, options=5):
        return [
            counts(g[study, model, kind, width, options, mode, j])["target"]
            for j in [0, 1]
        ]

    for model, expected in zip(
        MODELS,
        [
            [[0, 81], [41, 96], [74, 96], [78, 96]],
            [[0, 0], [3, 51], [33, 67], [38, 66]],
            [[0, 0], [6, 7], [26, 26], [26, 28]],
        ],
    ):
        for n in [5, 4]:
            for kind in ["city", "feeling"]:
                assert wins("order", kind, "intact", model=model, options=n) == [96, 96]
                assert all(
                    len(g["order", model, kind, 9, n, "all", j]) == 96 for j in (0, 1)
                )
        assert [
            wins("order", kind, "all", model=model, options=n)
            for n in (5, 4)
            for kind in ("city", "feeling")
        ] == expected
    assert wins("order", "city", "all", 5) == [0, 51]
    assert wins("order", "city", "end") == [0, 0]
    assert wins("placement", "placement", "remove") == [48, 48]
    assert wins("layerstudy", "layer", "switch1") == [37, 1]
    for mode, expected in zip(
        ["all", "label0", "label1", "label2"],
        [(21, 0, 3), (17, 0, 7), (0, 17, 7), (21, 0, 3)],
    ):
        c = counts(g["conflict", GEMMA, "conflict", 9, 5, mode, 1])
        assert sum(c.values()) == 24
        assert (c["target"], c["alternate"], c["unclear"]) == expected
    print("Verified 480 batches, routing rules and headline counts.")


if __name__ == "__main__":
    main()
