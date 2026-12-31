import csv, sys, torch, random, copy, time
from pathlib import Path
import numpy as np
from loomledger import load, LedgerStream
from loomledger.ledger_mask import compute_rpos, build_allow_mask_from_rpos
from collections import Counter

torch.set_num_threads(3)
data = np.load(sys.argv[1]).tolist()
assert len(data) == 131072
out = Path(sys.argv[3])
rng = random.Random(20261231)
blocks = [data[i : i + 7920] for i in range(0, 131072, 8192)]
freq = Counter(tuple(b[i : i + 16]) for b in blocks for i in range(len(b) - 15))
sets = []
for b in blocks:
    for trial in range(10000):
        sizes = [32] * 12 + [256] * 4
        rng.shuffle(sizes)
        pos = rng.randrange(112)
        samples = []
        for n in sizes:
            cue = b[pos : pos + 16]
            if freq[tuple(cue)] != 1:
                break
            target = b[pos + 16 : pos + 16 + n]
            gap = len(b) - pos - 16 - n
            assert gap > 6144
            samples.append((pos, n, cue, target, gap))
            pos += 16 + n
        if len(samples) == 16:
            break
    else:
        raise ValueError("cue selection")
    sets.append(samples)


def off(module, args, y):
    return torch.full_like(y, -torch.inf)


def branch(s):
    q = copy.copy(s)
    q.prev = s.prev.copy()
    q.kv = s.kv.copy()
    return q


@torch.inference_mode()
def test(name, path):
    m = load(path)
    if name == "B_no_shift":
        for l in m.layers:
            l.mha.W_sg.register_forward_hook(off)
    inc = False
    x = torch.tensor([blocks[0][:384]])
    mask, live = build_allow_mask_from_rpos(compute_rpos(x, 128), inc)
    ref = m(x, mask, live, return_hidden=True)
    q = LedgerStream(m, 73)
    actual = q.push(x, True)
    error = float((ref - actual).abs().max())
    print(name, "384 hidden max diff", error)
    assert error < 0.001
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "history pair source_block source_start gap length matched_prefix correct_total hit_bits".split()
        )
        for i, b in enumerate(blocks):
            s = LedgerStream(m, 256)
            s.push(b)
            rows = []
            for j in (i, (i + 1) % len(blocks)):
                for pos, n, cue, target, gap in sets[j]:
                    # The last cue position predicts target[0].
                    h = branch(s).push(cue + target[:-1], True)[:, 15:]
                    assert h.size(1) == n
                    rows.append((j, pos, n, gap, h, target))
            h = torch.cat([row[4] for row in rows], 1)[0]
            pred = torch.cat(
                [m.lm_head(batch).argmax(-1) for batch in h.split(128)]
            ).tolist()
            idx = 0
            for j, pos, n, gap, _, target in rows:
                bits = "".join(
                    "1" if a == b else "0" for a, b in zip(pred[idx : idx + n], target)
                )
                idx += n
                w.writerow(
                    [
                        i,
                        "source" if j == i else "other",
                        j,
                        pos,
                        gap if i == j else "",
                        n,
                        len(bits.split("0")[0]),
                        bits.count("1"),
                        bits,
                    ]
                )
            f.flush()
            print(name, i + 1, round(time.monotonic() - start, 1), flush=True)


start = time.monotonic()
out.mkdir(exist_ok=True, parents=True)
test("B", sys.argv[2])
