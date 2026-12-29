"""Check archive structure, intervention routing and reported results on CPU."""

import math
from collections import Counter

from analyze import GEMMA, MODELS, counts, joint, load, summarize
from extract import donor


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
            assert b["study"] == "binding"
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


def main():
    batches = list(load())
    assert len(batches) == 600
    keys = set()
    for b in batches:
        check_batch(b)
        key = tuple(b[x] for x in ("study", "kind", "model", "width", "i", "s")) + (
            tuple(b["options"]),
            b["users"][0],
        )
        assert key not in keys
        keys.add(key)
    g, roles = summarize(batches)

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
    assert [joint(roles[GEMMA, 3, "all", i]) for i in [0, 1]] == [0, 3]
    for mode, expected in zip(
        ["all", "label0", "label1", "label2"],
        [(21, 0, 3), (17, 0, 7), (0, 17, 7), (21, 0, 3)],
    ):
        c = counts(g["conflict", GEMMA, "conflict", 9, 5, mode, 1])
        assert sum(c.values()) == 24
        assert (c["target"], c["alternate"], c["unclear"]) == expected
    print("Verified 600 batches, routing rules and headline counts.")


if __name__ == "__main__":
    main()
