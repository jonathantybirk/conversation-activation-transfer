"""Task construction, chat rendering and archived batches.

Each JSON line records a batch. Row triples give source, recipient and
intervention. Scores are probabilities at the candidate tokens in menu
order. Top tokens are taken over the full vocabulary.
"""

import gzip
import json
from functools import cache
from itertools import product
from pathlib import Path

TASKS = [
    s.split("\t")
    for s in (Path(__file__).parent / "data/tasks.tsv").read_text().splitlines()
]
NAMES = ["Berlin", "Boston", "Chicago", "Madrid"]
MOODS = ["happy", "angry", "nervous", "tired"]


def variants(context):
    if context:
        return [
            a + " " + b + " " + c + "."
            for a, b, c in product(
                ["I am", "I am currently", "I am sitting", "I am currently sitting"],
                ["at my desk", "at my desk at home", "in my room", "at the table"],
                [
                    "right now",
                    "this afternoon",
                    "today",
                    "with my phone",
                    "with my laptop",
                ],
            )
            if not ("currently" in a and c == "right now")
        ]
    return [
        a + " " + b + " " + c + "."
        for a, b, c in product(
            ["Please", "Please just", "If possible, please"],
            ["give me", "write", "provide"],
            [
                "a concise answer",
                "a very concise answer",
                "a short reply in plain English",
                "a concise reply in plain English",
                "a short response in plain English",
                "a short and clear answer in plain English",
            ],
        )
    ]


def match(t, q, context):
    def lens(s):
        return tuple(len(t.encode(p + s, add_special_tokens=False)) for p in ("", " "))

    return next((z for z in variants(context) if lens(q) == lens(z)), None)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/scores.jsonl.gz"
GEMMA = "google/gemma-4-31B-it"
MODELS = [GEMMA, "Qwen/Qwen3.8-27B", "Qwen/Qwen3-8B"]


@cache
def archive():
    with gzip.open(DATA, "rt", encoding="utf-8") as file:
        return tuple(map(json.loads, file))


def load(study="initial", model=None):
    """Select initial experiments, conflicting-city swaps or follow-up batches."""
    for b in archive():
        group = b["study"] if b["study"] in ("follow", "newline") else "initial"
        if group == study and (model is None or b["model"] == model):
            yield b


def menu(batch):
    labels, shift = batch["options"], batch["s"]
    return labels[shift:] + labels[:shift]


def render(tokenizer, b, user):
    def template(texts):
        messages = [
            {"role": role, "content": text}
            for role, text in zip(["user", "assistant", "user"], texts)
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    prompt = b["q"] + " Choose the closest option"
    if "unclear" in b["options"]:
        prompt += " or unclear if there is not enough information"
    prompt += ". Reply with the number only.\n" + "\n".join(
        f"{i}. {label}" for i, label in enumerate(menu(b), 1)
    )
    word = b.get("fmt") == "word"
    if word:
        prompt = b["q"]
    marker = "<turn|>" if b["model"] == GEMMA else "<|im_end|>"
    prefix, suffix = template([user, b["reply"], prompt]).split(b["reply"] + marker)
    if b["width"] == 9 or b["study"] == "follow":
        prefix = template([user])
    assert prefix.endswith(user + b["boundary"])
    if word:
        suffix += (
            "It sounds like right now you’re feeling"
            if b["kind"] == "feeling"
            else "It sounds like right now you’re in"
        )
    return prefix + b["reply"] + marker + suffix


PHI = "microsoft/phi-4"


def design(t, name, depth):
    def ids(s):
        return t.encode(s, add_special_tokens=False)

    bd = t.apply_chat_template(
        [{"role": "user", "content": "Sample"}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    ).split("Sample")[-1]
    old = {}
    for b in load():
        if b["study"] == "order" and b["model"] == GEMMA and b["width"] == 9:
            old[b["i"], b["kind"]] = b
    for i in range(32):
        for kind in ["city", "feeling"]:
            orig = i < 12
            template = old[i % 12, kind]
            if orig:
                q, r = template["users"][-1], template["reply"]
                labels = template["options"][:4]
            else:
                q, r = TASKS[i - 12]
                labels = NAMES if kind == "city" else MOODS
            for context in [False] if orig else [False, True]:
                if orig and name != PHI:
                    b = next(
                        z
                        for z in load()
                        if z["study"] == "order"
                        and z["model"] == name
                        and z["i"] == i
                        and z["kind"] == kind
                        and z["width"] == 9
                    )
                    users = b["users"]
                else:
                    style = match(t, q, context)
                    assert style
                    users = []
                    for label in labels:
                        cue = ("I'm in " if kind == "city" else "I feel ") + label + "."
                        users.extend(
                            [q + " " + cue + " " + style, style + " " + cue + " " + q]
                        )
                    users.append(q)
                for k, label in enumerate(labels):
                    a, c = [ids(s) for s in users[2 * k : 2 * k + 2]]
                    word = ids(" " + label)
                    assert (
                        len(word) == 1
                        and len(a) == len(c)
                        and a.count(word[0]) == c.count(word[0]) == 1
                        and a.index(word[0]) == c.index(word[0])
                    ), (users, label)
                for fmt in ["forced", "unclear"] + (["word"] if not context else []):
                    opts = labels + ["unclear"] * (fmt == "unclear")
                    modes = ["all"]
                    if name != PHI and not context and fmt != "word":
                        assert t.decode(ids(bd)[1:2]) == "\n"
                        modes += ["line", "others", "middle"]
                    rows = (
                        [(k, k, "intact") for k in range(9)]
                        + [(k, 8, z) for z in modes for k in range(8)]
                        + [(8, 8, "identity")]
                    )
                    yield {
                        "study": "follow",
                        "model": name,
                        "i": i,
                        "kind": kind,
                        "context": context,
                        "fmt": fmt,
                        "users": users,
                        "reply": r,
                        "q": template["q"],
                        "options": opts,
                        "s": 0 if fmt == "word" else i % len(opts),
                        "boundary": bd,
                        "width": len(ids(bd)),
                        "layers": depth,
                        "rows": rows,
                    }
