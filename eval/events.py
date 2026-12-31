import random, json
from pathlib import Path

p = Path("scratch")
d = json.loads((p / "tokens.json").read_text())
digits = d["digits"]
dot = d["dot"]
none = d["none"]
keys = d["keys"]
tasks = ["single", "update", "revoke", "restore", "negated", "missing"]


def ans(v):
    return [none] if v == "NONE" else [digits[int(c)] for c in v]


def query(k):
    return d["table"][" Query: {} ->"][k]


def make(seed, T, kind=0, train=False, swap=False):
    r = random.Random(seed)
    names = iter(
        r.sample(range(3000) if train else range(3000, len(keys)), min(900, 2900))
    )
    ids = iter(r.sample(range(0, 8000000) if train else range(8000000, 10000000), 900))

    def new():
        return "%07d" % ((next(ids) * 104729 + 773) % 10000000)

    groups = [[], [], []]
    qs = []

    def event(k, op, v=None):
        forms = d["patterns"][kind][op]
        t = forms[r.randrange(6) % len(forms)]
        return (k, op, v, t)

    def tokens(ev):
        k, op, v, t = ev
        return d["table"][t][k] + (ans(v) if v else []) + dot

    for task in tasks * (2 if train else 1):
        k = next(names)
        v, u = new(), new()
        if task == "update" and swap:
            v, u = u, v
        if task != "missing":
            groups[0].append(event(k, 0, v))
        if task in ("revoke", "restore"):
            groups[1].append(event(k, 1))
        if task in ("update", "restore"):
            groups[2].append(event(k, 0, u))
        if task == "update" and not train:
            groups[2][-1] = (k, 0, u, groups[0][-1][3])
        if task == "negated":
            groups[2].append(event(k, 2, u))
        gold = {
            "single": v,
            "update": u,
            "restore": u,
            "negated": v,
            "revoke": "NONE",
            "missing": "NONE",
        }[task]
        qs.append((task, k, gold))
    for g in groups:
        r.shuffle(g)
    r.shuffle(qs)
    room = T - (
        sum(len(query(k)) + len(ans(gold)) + 1 for _, k, gold in qs) if train else 24
    )
    budget = room - sum(len(tokens(e)) for g in groups for e in g)
    assert budget > 0
    filler = []
    while True:
        e = event(next(names), 0, new())
        n = len(tokens(e))
        if n > budget:
            break
        filler.append(e)
        budget -= n
    # Spread changes through history; preserve an ample tail of unrelated events.
    bins = (
        sorted(r.sample(range(1, len(filler) - 2), 3))
        if train
        else [int(len(filler) * q) for q in (0.06, 0.22, 0.45)]
    )
    events = filler[:]
    for idx, g in reversed(list(zip(bins, groups))):
        events[idx:idx] = g
    h = [a for e in events for a in tokens(e)]
    assert len(h) <= room
    if not train:
        assert len(h) > T - 55
        return h, qs, events
    y = [-100] * len(h)
    for _, k, gold in qs:
        pref = query(k)
        a = ans(gold)
        h += pref + a + dot
        y += [-100] * len(pref) + a + [-100]
    assert len(h) == len(y) <= T
    return h + [50256] * (T - len(h)), y + [-100] * (T - len(y))


def cases():
    for T in (1024, 4096, 8192):
        for kind in (0, 1):
            for i in range(16):
                for swap in (False, True):
                    h, qs, es = make(50000 + i, T, kind, swap=swap)
                    pool = [v for k, op, v, t in es if v]
                    for task, k, g in qs:
                        if swap and task != "update":
                            continue
                        yield (
                            h + query(k),
                            pool,
                            g,
                            task,
                            i,
                            "swapped" if swap else "normal",
                            T,
                            ("novel" if kind else "seen"),
                            es,
                            k,
                        )
    for row in d["old"]:
        yield (*row, 0, "legacy", None, None)
