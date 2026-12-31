# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.6.0", "transformers==5.27.1", "accelerate==1.16.0"]
# ///
"""Replay the archived prompt and intervention specifications, one model at a time.

Example: uv run --script extract.py google/gemma-4-31B-it replay.jsonl.gz

The archive retains original scores. Replays can differ with hardware and
batch composition. On the walking-tour example (newline, topic 6, nine
positions and five choices), the same swap gave alternate-city probability
0.018 in a 22-row batch and 0.946 in a 26-row batch, twice each.
"""

import argparse
import gzip
import json
from itertools import chain
from pathlib import Path

from inputs import GEMMA, MODELS, PHI, design, load
from patching import packed, replay


def followup(model, t, name):
    """Regenerate prompts, check them against the archive and preserve batch grouping."""
    depth = len(getattr(model.model, "language_model", model.model).layers)
    batches = list(design(t, name, depth))
    for b, saved in zip(batches, load("follow", name), strict=True):
        assert json.loads(json.dumps(b)) == {key: saved[key] for key in b}
    if name != GEMMA:
        for b in batches:
            yield replay(model, t, b)
        return
    j = 0
    while j < len(batches):
        k = j + 1
        while (
            k < len(batches) and sum(len(b["rows"]) for b in batches[j : k + 1]) <= 206
        ):
            k += 1
        yield from packed(model, t, batches[j:k])
        j = k


def main():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS + [PHI])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if t.pad_token is None:
        t.pad_token = t.eos_token
    cls = (
        AutoModelForCausalLM
        if args.model in ("Qwen/Qwen3-8B", PHI)
        else AutoModelForImageTextToText
    )
    dtype = torch.bfloat16 if args.model == GEMMA else torch.float16
    model = cls.from_pretrained(args.model, dtype=dtype, device_map="auto").eval()
    with gzip.open(args.output, "xt", encoding="utf-8") as file:
        for b in chain(load(model=args.model), load("newline", args.model)):
            print(json.dumps(replay(model, t, b)), file=file)
        if args.model != MODELS[2]:
            for b in followup(model, t, args.model):
                print(json.dumps(b), file=file)


if __name__ == "__main__":
    main()
