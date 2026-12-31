"""Post-block activation replacement for single and packed batches."""

from inputs import menu, render


def position_source(k, mode, h, offset, depth):
    """0 and 1 are city donors, 2 is the untouched neutral control."""
    first = offset == 1
    middle = 3 * h // depth == 1
    region = first and middle
    if mode == "swap":
        return 1 - k if region else k
    if mode == "swap_other":
        return 1 - k if middle and not first else k
    if mode == "neutral_rest":
        return k if region else 2
    if mode == "remove":
        return 2 if first else None
    selected = {
        "identity": True,
        "base": True,
        "only": first,
        "only_mid": region,
        "except": not first,
        "except_mid": not region,
        "last_newline": offset == 4,
        "eot": offset == 0,
    }
    return k if selected[mode] else None


def donor(source, patch, block, position, depth):
    """Zero-based indices. Adjacent pairs swap order, adjacent pairs of pairs swap label."""
    if patch in ("line", "others", "middle"):
        middle = block * 3 // depth == 1
        swap = patch == "middle" or ((position == 1) == (patch == "line"))
        return source ^ 1 if middle and swap else source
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


def replay(model, t, b):
    import torch

    sources = [render(t, b, user) for user in b["users"]]
    texts = [sources[recipient] for _, recipient, _ in b["rows"]]
    x = t(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    assert "lengths" not in b or x["attention_mask"].sum(1).tolist() == [
        b["lengths"][r] for _, r, _ in b["rows"]
    ]

    def encode(s):
        return t.encode(s, add_special_tokens=False)

    boundary = encode(b["boundary"])
    assert len(boundary) == b["width"]
    if "tokens" in b:
        assert t.convert_ids_to_tokens(boundary) == b["tokens"]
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
                route = position_source if b["study"] == "newline" else donor
                src = route(k, mode, h, offset, len(layers))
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
    if b.get("fmt") == "word":
        digits = [encode(" " + w) for w in menu(b)]
    assert all(len(v) == 1 for v in digits)
    return dict(
        b,
        log_scores=logits.log_softmax(-1)[:, [v[0] for v in digits]].tolist(),
        nums=logits.softmax(-1)[:, [v[0] for v in digits]].tolist(),
        top=[t.decode([i]) for i in logits.argmax(1).tolist()],
    )


def packed(model, t, items):
    import torch

    texts = []
    rows = []
    bounds = []
    for b in items:
        base = len(texts)
        sources = [render(t, b, u) for u in b["users"]]
        texts.extend(sources[k] for _, k, _ in b["rows"])
        rows.extend((base, k, z, b["study"]) for k, _, z in b["rows"])
        bounds.extend(
            [t.encode(b["boundary"], add_special_tokens=False)] * len(b["rows"])
        )
    x = t(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    ends = []
    for ids, bd in zip(x.input_ids.tolist(), bounds, strict=True):
        e = ids.index(bd[0])
        assert ids[e : e + len(bd)] == bd
        ends.append(e)
    layers = model.model.language_model.layers

    def hook(h):
        indices = []
        for j, (base, k, z, study) in enumerate(rows):
            if z == "intact":
                continue
            route = position_source if study == "newline" else donor
            for o in range(len(bounds[j])):
                src = route(k, z, h, o, len(layers))
                if src is not None:
                    s = base + src
                    assert rows[s][2] == "intact" and rows[s][0] == base
                    indices.append((j, ends[j] + o, s, ends[s] + o))
        ix = torch.tensor(indices).T

        def patch(m, args, y):
            v = y[0] if isinstance(y, tuple) else y
            a, b, c, d = ix.to(v.device)
            v[a, b] = v[c, d].clone()
            seen.append(h)

        return patch

    seen = []
    handles = [layer.register_forward_hook(hook(h)) for h, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            p = (
                model(
                    input_ids=x.input_ids.cuda(),
                    attention_mask=x.attention_mask.cuda(),
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1]
                .float()
                .cpu()
            )
    finally:
        for h in handles:
            h.remove()
    assert torch.isfinite(p).all() and seen == list(range(len(layers)))
    j = 0
    for b in items:
        n = len(b["rows"])
        v = p[j : j + n]
        j += n
        for i, (_, k, z) in enumerate(b["rows"]):
            if z == "identity":
                assert torch.equal(v[i], v[k])
        labels = (
            [" " + w for w in b["options"]]
            if b.get("fmt") == "word"
            else list("12345")[: len(b["options"])]
        )
        digits = [t.encode(w, add_special_tokens=False) for w in labels]
        assert all(len(d) == 1 for d in digits)
        ix = [d[0] for d in digits]
        yield dict(
            b,
            nums=v.softmax(-1)[:, ix].tolist(),
            log_scores=v.log_softmax(-1)[:, ix].tolist(),
            top=[t.decode([a]) for a in v.argmax(1).tolist()],
            batch_size=len(rows),
        )
    assert j == len(rows)
