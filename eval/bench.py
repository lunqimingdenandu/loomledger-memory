import time, sys, csv, torch, numpy as np
from loomledger import LedgerStream, load

torch.set_num_threads(3)
model = load(sys.argv[1])
ids = np.load(sys.argv[2]).tolist()
assert len(ids) >= 131072
s = LedgerStream(model, 256)
start = time.perf_counter()
with open("cpu.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "T",
            "distinct",
            "live",
            "kv_bytes",
            "shift_bytes",
            "full_kv_bytes",
            "seconds",
            "top1",
        ]
    )
    for T in [2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        s.push(ids[s.t : T - 1])
        logits = s.step(ids[T - 1])
        assert torch.isfinite(logits).all()
        last = {x: i for i, x in enumerate(ids[:T])}
        want = sorted(set(last.values()) | set(range(T - s.cfg.window, T)))
        assert [i for i, x in s.entries] == want
        kv, m = s.tensors()
        size = lambda ts: sum(x.untyped_storage().nbytes() for x in ts)
        assert size(kv) == len(want) * 8 * 2 * 256 * 4
        row = [
            T,
            len(last),
            len(want),
            size(kv),
            size(m),
            T * 8 * 2 * 256 * 4,
            round(time.perf_counter() - start, 3),
            logits.argmax().item(),
        ]
        print(row, flush=True)
        w.writerow(row)
        f.flush()
        torch.save([kv, m], f"cache{T}.pt")
