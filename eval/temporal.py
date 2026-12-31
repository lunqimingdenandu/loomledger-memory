from loomledger.ledger_mask import compute_rpos, build_allow_mask_from_rpos
import sys, torch, csv
from .events import cases, ans, keys, none
from loomledger import load

device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(m, name, smoke=False):
    m.eval()
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "style T actual seed order task key gold raw_EM trie_EM raw_none trie_none".split()
        )
        for i, (h, pool, g, task, seed, order, T, style, es, k) in enumerate(cases()):
            a = ans(g)
            x = torch.tensor([h + a[:-1]], device=device)
            assert len(h) + len(a) <= (T or 2048)
            r = compute_rpos(x, 128)
            with torch.autocast("cuda", enabled=device == "cuda", dtype=torch.float16):
                if x.shape[1] > 2048:
                    hidden = m.forward_long(x, r, chunk_size=256, return_hidden=True)
                else:
                    mask, live = build_allow_mask_from_rpos(r, False)
                    hidden = m(x, mask, live, return_hidden=True)
                z = m.lm_head(hidden[0, -len(a) :]).float().cpu()
            assert torch.isfinite(z).all()
            # Exact match for greedy decoding only requires scoring gold prefixes.
            raw = z.argmax(-1).tolist()
            candidates = [ans(v) for v in pool] + [[none]]
            assert a in candidates
            pred = []
            for j, token in enumerate(a):
                valid = sorted(
                    {v[j] for v in candidates if len(v) > j and v[:j] == a[:j]}
                )
                pred.append(valid[int(z[j, valid].argmax())])
                if pred[-1] != token:
                    break
            w.writerow(
                [
                    style,
                    T,
                    len(h),
                    seed,
                    order,
                    task,
                    keys[k] if k != None else "",
                    g,
                    int(raw == a),
                    int(pred == a),
                    int(raw[0] == none),
                    int(pred[0] == none),
                ]
            )
            if i % 56 == 0:
                f.flush()
                print(name, i, style, T, flush=True)
            if smoke:
                break


if __name__ == "__main__":
    model = load(sys.argv[1], device)
    model.cfg.fp16_attn = device == "cuda"
    evaluate(model, sys.argv[2], "--smoke" in sys.argv)
