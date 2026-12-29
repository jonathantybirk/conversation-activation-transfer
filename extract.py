# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.6.0", "transformers==5.27.1", "accelerate==1.16.0"]
# ///
"""Replay the archived prompt and intervention specifications, one model at a time."""

import argparse
import gzip
import json
from pathlib import Path

from analyze import GEMMA, MODELS, load, menu


def donor(source, patch, block, position, depth):
    """Zero-based indices. Adjacent pairs swap order, adjacent pairs of pairs swap label."""
    if patch == "end" and position != 0:
        return None
    if patch in ("marker", "rest"):
        return source ^ 1 if (position == 0) == (patch == "marker") else source
    for name, mask in [("switch", 1), ("label", 2), ("both", 3)]:
        if patch.startswith(name):
            return source ^ mask if block * 3 // depth == int(patch[-1]) else source
    if patch not in ("all", "remove", "end", "identity"):
        raise ValueError(patch)
    return source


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
    marker = "<turn|>" if b["model"] == GEMMA else "<|im_end|>"
    prefix, suffix = template([user, b["reply"], prompt]).split(b["reply"] + marker)
    if b["width"] == 9:
        prefix = template([user])
    assert prefix.endswith(user + b["boundary"])
    return prefix + b["reply"] + marker + suffix


def replay(model, t, b):
    import torch

    sources = [render(t, b, user) for user in b["users"]]
    texts = [sources[recipient] for _, recipient, _ in b["rows"]]
    x = t(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    assert x["attention_mask"].sum(1).tolist() == [
        b["lengths"][r] for _, r, _ in b["rows"]
    ]

    def encode(s):
        return t.encode(s, add_special_tokens=False)

    boundary = encode(b["boundary"])
    assert len(boundary) == b["width"]
    ends = []
    for row in x["input_ids"].tolist():
        i = row.index(boundary[0])
        assert row[i : i + len(boundary)] == boundary
        ends.append(i)
    layers = getattr(model.model, "language_model", model.model).layers
    assert len(layers) == b["layers"]
    groups = {}
    for h in range(len(layers)):
        indices = []
        for j, (k, _, mode) in enumerate(b["rows"]):
            if mode == "intact":
                continue
            for offset in range(len(boundary)):
                src = donor(k, mode, h, offset, len(layers))
                if src is not None:
                    indices.append((j, ends[j] + offset, src, ends[src] + offset))
        groups.setdefault(tuple(indices), []).append(h)
    visits = []

    def hook(indices):
        def replace(layer, args, output):
            v = output[0] if isinstance(output, tuple) else output
            dst, dpos, src, spos = indices.to(v.device)
            v[dst, dpos] = v[src, spos].clone()
            visits.append(layer)

        return replace

    handles = []
    try:
        for indices, blocks in groups.items():
            replace = hook(torch.tensor(indices).T)
            handles.extend(layers[h].register_forward_hook(replace) for h in blocks)
        with torch.inference_mode():
            logits = (
                model(
                    **{key: x[key].cuda() for key in ["attention_mask", "input_ids"]},
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1]
                .float()
                .cpu()
            )
    finally:
        for handle in handles:
            handle.remove()
    assert visits == list(layers) and torch.isfinite(logits).all()
    for j, (_, recipient, mode) in enumerate(b["rows"]):
        if mode == "identity":
            assert torch.equal(logits[recipient], logits[j])
    digits = [encode(str(i)) for i in range(1, len(menu(b)) + 1)]
    assert all(len(v) == 1 for v in digits)
    return dict(
        b,
        nums=logits.softmax(-1)[:, [v[0] for v in digits]].tolist(),
        top=[t.decode([i]) for i in logits.argmax(1).tolist()],
    )


def main():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if t.pad_token is None:
        t.pad_token = t.eos_token
    cls = (
        AutoModelForCausalLM
        if args.model == "Qwen/Qwen3-8B"
        else AutoModelForImageTextToText
    )
    dtype = torch.bfloat16 if args.model == GEMMA else torch.float16
    model = cls.from_pretrained(args.model, dtype=dtype, device_map="auto").eval()
    with gzip.open(args.output, "xt", encoding="utf-8") as file:
        for b in load():
            if b["model"] == args.model:
                print(json.dumps(replay(model, t, b)), file=file)


if __name__ == "__main__":
    main()
