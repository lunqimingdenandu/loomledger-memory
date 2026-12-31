from copy import copy


def lookup(stream, tokenizer, key, candidates):
    """Greedy query on a fork. Supply only authorized IDs. None denotes abstention."""

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    if enc(" none") != [4844]:
        raise ValueError("Expected GPT-2 tokenizer")
    root = {4844: None}
    for value in candidates:
        if (
            not isinstance(value, str)
            or len(value) != 7
            or not value.isascii()
            or not value.isdigit()
        ):
            raise ValueError("Expected seven ASCII digits")
        node = root
        for d in value:
            node = node.setdefault(enc(" " + d)[0], {})
        node["value"] = value
    s = copy(stream)
    s.kv, s.prev = stream.kv.copy(), stream.prev.copy()
    z = s.push(enc(f" Query: {key} ->"))[0]
    node = root
    while True:
        choices = sorted(node)
        token = choices[int(z[choices].argmax())]
        node = node[token]
        if node is None:
            return None
        if "value" in node:
            return node["value"]
        z = s.step(token)[0]
