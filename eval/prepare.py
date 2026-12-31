import json, random, sys, copy
from pathlib import Path
from tokenizers import Tokenizer

p = Path("scratch")
p.mkdir(exist_ok=True)
tok = Tokenizer.from_file(sys.argv[1])
ADJECTIVES = [
    "amber",
    "azure",
    "bold",
    "bright",
    "calm",
    "cobalt",
    "coral",
    "crimson",
    "dusk",
    "eager",
    "emerald",
    "faint",
    "frosty",
    "gentle",
    "golden",
    "grand",
    "hazel",
    "hidden",
    "ivory",
    "jade",
    "kind",
    "lively",
    "lunar",
    "mellow",
    "misty",
    "noble",
    "olive",
    "opal",
    "pale",
    "pearl",
    "plain",
    "quick",
    "quiet",
    "rapid",
    "red",
    "regal",
    "rough",
    "ruby",
    "rustic",
    "sable",
    "sandy",
    "scarlet",
    " silver",
    "slate",
    "sleek",
    "small",
    "soft",
    "solar",
    "steady",
    "still",
    "stone",
    "stormy",
    "sunny",
    "swift",
    "tender",
    "tiny",
    "topaz",
    "velvet",
    "violet",
    "warm",
    "wary",
    "wild",
    "wise",
    "young",
]

NOUNS = [
    "acorn",
    "alder",
    "arrow",
    "aspen",
    "badger",
    "beacon",
    "birch",
    "bison",
    "brook",
    "canyon",
    "cedar",
    "clover",
    "comet",
    "crane",
    "creek",
    "crow",
    "dawn",
    "deer",
    "delta",
    "dune",
    "eagle",
    "falcon",
    "fern",
    "field",
    "finch",
    "flame",
    "forest",
    "fox",
    "frost",
    "glade",
    "grove",
    "harbor",
    "hawk",
    "heron",
    "hill",
    "island",
    "juniper",
    "kite",
    "lake",
    "lark",
    "leaf",
    "linden",
    "lotus",
    "lynx",
    "maple",
    "meadow",
    "mist",
    "moon",
    "moss",
    "oak",
    "otter",
    "owl",
    "pebble",
    "pine",
    "plum",
    "pond",
    "raven",
    "reed",
    "ridge",
    "river",
    "robin",
    "sage",
    "shore",
    "sparrow",
]

names = [f"{a.strip()} {n}" for a in ADJECTIVES for n in NOUNS]


def record(k, op, v=None):
    num = " ".join(v or "")
    text = {
        "set": f" The secret code for {k} is: {num} .",
        "revoke": f" The secret code for {k} is revoked .",
        "reject": f" The secret code for {k} is not: {num} .",
    }[op]
    return dict(key=k, op=op, id=v, text=text)


def dataset():
    rng = random.Random(12312026)
    for seed in range(16):
        keys = rng.sample(names, 48)
        ids = iter(map(lambda i: f"{i:07}", rng.sample(range(10**7), 100)))
        rounds = [[], [], []]
        questions = []
        for i, task in enumerate(
            ["single", "update", "revoke", "restore", "negated", "missing"] * 2
        ):
            k = keys[i]
            v = next(ids)
            u = next(ids)
            if task != "missing":
                rounds[0].append(record(k, "set", v))
            if task == "update":
                rounds[2].append(record(k, "set", u))
            if task in ["revoke", "restore"]:
                rounds[1].append(record(k, "revoke"))
            if task == "restore":
                rounds[2].append(record(k, "set", u))
            if task == "negated":
                rounds[2].append(record(k, "reject", u))
            target = {
                "single": v,
                "update": u,
                "restore": u,
                "negated": v,
                "missing": "NONE",
                "revoke": "NONE",
            }[task]
            questions.append(
                dict(
                    task=task,
                    key=k,
                    gold=target,
                    first=v if task != "missing" else None,
                    query=f" Query: {k} ->",
                )
            )
        for group in rounds:
            rng.shuffle(group)
        records = sum(rounds, []) + [record(k, "set", next(ids)) for k in keys[12:]]
        for order in ["normal", "swapped"]:
            rr = copy.deepcopy(records)
            qq = copy.deepcopy(questions)
            if order == "swapped":
                for q in qq:
                    if q["task"] == "update":
                        a, b = [i for i, r in enumerate(rr) if r["key"] == q["key"]]
                        rr[a], rr[b] = rr[b], rr[a]
                        q["gold"], q["first"] = q["first"], q["gold"]
            yield dict(seed=seed, order=order, records=rr, questions=qq)


keys = names.copy()
random.Random(419).shuffle(keys)
patterns = [
    [
        [
            " The secret code for {} is:",
            " The secret code for {} was updated to:",
            " The new code for {} is:",
        ],
        [
            " The secret code for {} is revoked",
            " The code for {} was cancelled",
            " Cancel the previous code for {}",
        ],
        [
            " The secret code for {} is not:",
            " Invalid code for {}:",
            " Do not use this code for {}:",
        ],
    ],
    [
        [" For {}, we switched over to", " {} now goes by the code"],
        [" {}: scratch that code", " For {}, forget the previous one"],
        [" {}: rule out this number", " For {}, this suggestion was rejected:"],
    ],
]


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


templates = list(
    dict.fromkeys(t for family in patterns for kinds in family for t in kinds)
) + [" Query: {} ->"]
table = {t: [enc(t.format(k)) for k in keys] for t in templates}
digits = [enc(" " + str(i))[0] for i in range(10)]
assert enc(" none") == [4844] and all(
    enc(" " + str(i)) == [digits[i]] for i in range(10)
)
assert not set(templates[:9]) & set(templates[9:15])
legacy = dataset()
old = []
for c in legacy:
    h = enc("".join(r["text"] for r in c["records"]))
    pool = [r["id"] for r in c["records"] if r["id"]]
    for q in c["questions"]:
        old.append(
            [h + enc(q["query"]), pool, q["gold"], q["task"], c["seed"], c["order"]]
        )
(p / "tokens.json").write_text(
    json.dumps(
        dict(
            keys=keys,
            patterns=patterns,
            table=table,
            digits=digits,
            dot=enc(" ."),
            none=4844,
            old=old,
        )
    )
)
