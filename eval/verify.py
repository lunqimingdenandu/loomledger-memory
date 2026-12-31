import sys, csv, torch, numpy as np
from loomledger import LedgerStream, load
from loomledger.ledger_mask import compute_rpos, build_allow_mask_from_rpos

torch.set_num_threads(1)
m = load(sys.argv[1])
data = np.load(sys.argv[2]).tolist()


@torch.inference_mode()
def test():
    with open("parity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "T",
                "block",
                "max_hidden_abs",
                "max_logit_abs",
                "logit_rmse",
                "top1_match",
                "positions",
                "single_logit_max",
                "reset_max",
            ]
        )
        for name, ids in [
            ("edge", [44] * 128 + [11, 44, 11] + list(range(140)) + [44, 11]),
            ("natural", data[:512]),
            ("long", data[:2048]),
            ("chunked_ref", data[:4096]),
        ]:
            x = torch.tensor([ids])
            r = compute_rpos(x, 128)
            if len(ids) > 2048:
                ref = m.forward_long(x, r, return_hidden=True)
            else:
                allow, live = build_allow_mask_from_rpos(r, False)
                ref = m(x, allow, live, return_hidden=True)
            for block in [1, 37, 256] if len(ids) < 600 else [256]:
                s = LedgerStream(m, block)
                h = s.push(ids, all_hidden=True)
                dh = (h - ref).abs().max().item()
                worst = ss = matches = 0
                for j in range(0, len(ids), 64):
                    a = m.lm_head(ref[:, j : j + 64])
                    b = m.lm_head(h[:, j : j + 64])
                    err = a - b
                    worst = max(worst, err.abs().max().item())
                    ss += err.square().sum().item()
                    matches += (a.argmax(-1) == b.argmax(-1)).sum().item()
                s.reset()
                s.push(ids[:-1])
                one = (s.step(ids[-1]) - m.lm_head(ref[:, -1])).abs().max().item()
                s.reset()
                reset = (s.step(ids[0]) - m.lm_head(ref[:, 0])).abs().max().item()
                row = [
                    name,
                    len(ids),
                    block,
                    dh,
                    worst,
                    (ss / (len(ids) * 50257)) ** 0.5,
                    matches,
                    len(ids),
                    one,
                    reset,
                ]
                print(row, flush=True)
                w.writerow(row)
                f.flush()
                assert torch.isfinite(h).all() and max(dh, worst, one, reset) < 0.001


test()
