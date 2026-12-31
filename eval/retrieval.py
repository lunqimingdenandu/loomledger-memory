from .events import cases, keys, d, p
import numpy as np, onnxruntime as ort, math, re, sys, csv
from tokenizers import Tokenizer
from collections import Counter

t = Tokenizer.from_file(sys.argv[1])
t.enable_padding()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
m = ort.InferenceSession(sys.argv[2], opts, providers=["CPUExecutionProvider"])


def text(e):
    k, op, v, fmt = e
    return fmt.format(keys[k]) + (" " + " ".join(v) if v else "") + " ."


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def parse(line):
    for op, forms in enumerate(d["patterns"][0]):
        for form in forms:
            pat = (
                re.escape(form).replace(r"\{\}", r"([a-z]+ [a-z]+)")
                + (r"((?: [0-9]){7})" if op != 1 else "")
                + r" \."
            )
            match = re.fullmatch(pat, line)
            if match:
                return match[1], op, match[2].replace(" ", "") if op != 1 else None
    return None


def reduce(es, key, indices, structured):
    answer = "NONE"
    for i in sorted(indices):
        k, op, v, _ = es[i]
        rec = (keys[k], op, v) if structured else parse(text(es[i]))
        if rec is None or rec[0] != keys[key]:
            continue
        if rec[1] == 0:
            answer = rec[2]
        if rec[1] == 1:
            answer = "NONE"
    return answer


items = [r for r in cases() if r[6]]
texts = sorted(
    {text(e) for r in items for e in r[-2]}
    | {" Query: " + keys[r[-1]] + " ->" for r in items}
)
print("unique texts", len(texts), flush=True)
vectors = {}
for i in range(0, len(texts), 48):
    batch = texts[i : i + 48]
    enc = t.encode_batch(batch)
    mask = np.array([e.attention_mask for e in enc], dtype="int64")
    h = m.run(
        None,
        dict(
            input_ids=np.array([e.ids for e in enc], dtype="int64"),
            attention_mask=mask,
            token_type_ids=np.zeros_like(mask),
        ),
    )[0]
    v = (h * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    vectors.update(zip(batch, v))
with (p / "retrieval.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "style T seed order task key gold bm25_recent mini bm25_rules mini_rules bm25_struct mini_struct full_struct".split()
    )
    for h, pool, g, task, i, order, T, style, es, k in items:
        q = " Query: " + keys[k] + " ->"
        docs = [text(e) for e in es]
        N = len(es)
        counts = [Counter(words(line)) for line in docs]
        df = Counter(k0 for row in counts for k0 in row)
        avg = sum(sum(x.values()) for x in counts) / N
        scores = [
            sum(
                math.log(1 + (N - df[j] + 0.5) / (df[j] + 0.5))
                * x[j]
                * 2.5
                / (x[j] + 1.5 * (0.25 + 0.75 * sum(x.values()) / avg))
                for j in words(q)
            )
            for x in counts
        ]
        cos = [vectors[q] @ vectors[line] for line in docs]
        rank = lambda a: sorted(range(N), key=lambda j: (a[j], j), reverse=True)
        br = rank(scores)
        mr = rank(cos)
        results = [int((es[r[0]][2] or "NONE") == g) for r in [br, mr]]
        results += [
            int(reduce(es, k, r[:5], flag) == g)
            for flag in (False, True)
            for r in (br, mr)
        ]
        assert reduce(es, k, range(N), True) == g
        w.writerow([style, T, i, order, task, keys[k], g, *results, 1])
