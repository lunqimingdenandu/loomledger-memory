# LoomLedger Memory — A Streaming Neural Memory Indexer Prototype for Long-Horizon AI Agents (v0.1)

[简体中文](README_CN.md)

Given a stream of events and a key, this 19,195,004-parameter prototype selects a seven-digit record ID or abstains. Keep the original text in a separate store. Ledger retains recent positions and the last occurrence of each token. LoomFormer adds matrix routing and MShift. Cache size depends on vocabulary growth and can approach linear growth on diverse inputs.

## Choosing a checkpoint

- **Base** (step 5,500) scored **99.75%** (399/400) on [16k structured retrieval](results/retrieval.csv), nb64, all seven digits correct under gold prefixes. This synthetic score does not estimate real agent accuracy.
- **Temporal** (+2,400 steps) improved constrained exact match on the [legacy suite](results/temporal.csv) from 169/384 to 295/384. Revocation reached **90.63%** (58/64, half-up rounding, CSV shows 90.62), missing-key abstention **100%** (64/64). Single bindings fell from **50/64 to 16/64**. Prefer Base for simple bindings.

## When does order help?

Exact match (%), 112 queries per cell. Each length reuses 16 seeds. Keys and IDs were held out. Novel phrasing gave identical scores at each length.

| Method | Seen 1k | Seen 4k | Seen 8k | Novel 1k / 4k / 8k |
|---|---:|---:|---:|---:|
| Temporal + Trie | 83.93 | 65.18 | 58.93 | 28.57 |
| BM25 + recency tie-break | 62.50 | 62.50 | 62.50 | 58.04 |
| MiniLM | 37.50 | 37.50 | 37.50 | 51.79 |
| Either top 5 + template rules | 100 | 100 | 100 | 28.57 |
| Either top 5 + structured events | 100 | 100 | 100 | 100 |

At 4k with familiar phrasing, Temporal answered both orders correctly in **15/16 pairs (93.75%)**. BM25 with recency scored 16/16. With unfamiliar wording Temporal returned NONE on **336/336** queries, falsely refusing **240/240** answerable cases. Structured rules use privileged event labels. These results do not justify replacing state-aware RAG.

## Cache, parity and exact copying

- [128k cache](results/cache.csv) on WikiText-103 test (131,072 tokens) retained 12,305 positions. FP16 KV plus 8 KiB of MShift state occupied **96.14 MiB**, **90.61%** below a theoretical 1,024 MiB dense KV. CPU FP32 streaming states were materialized in FP16 on GPU ([allocation](results/vram.csv)). This excludes weights, metadata and workspace. Peak inference memory and 128k quality remain unmeasured.
- [FP32 parity](results/parity.csv) against reference attention up to 4,096 tokens gave identical top choices at **8,499/8,499** positions across eight runs. Maximum absolute logit error was below 0.000030.
- [Folio-inspired control](results/copy.csv), Base (B), 8k WikiText blocks, unique 16-token cues, gap over 6,144 tokens, gold continuation prefixes. Original vs replaced history gave **55 vs 51** correct first tokens out of 192. Full 32-token copies were **0/192 vs 0/192 (0%)** and 256-token copies **0/64 vs 0/64**. This local protocol differs from Folio's published benchmark.

## Run locally

Use Python 3.11. Download both checkpoints and SHA256SUMS from Releases → v0.1 into the repository root. Save the [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json) as gpt2.json.

```sh
python -m pip install -r requirements.txt
python -c "import hashlib,pathlib as p; assert all(hashlib.sha256(p.Path(f).read_bytes()).hexdigest()==h for h,f in map(str.split,open('SHA256SUMS')))"
python -m eval.prepare gpt2.json
python -m eval.temporal LoomLedger-19M-Temporal.pt scratch/after --smoke
```

Remove --smoke for all cases. Repeat with Base and scratch/before. A caller must filter authorized IDs before lookup and recheck access on fetch. Trie limits valid outputs but can still select the wrong record.

```python
from tokenizers import Tokenizer
from loomledger import LedgerStream, load, lookup

tok = Tokenizer.from_file("gpt2.json")
stream = LedgerStream(load("LoomLedger-19M-Base.pt"))
stream.push(tok.encode(" The secret code for amber fox is: 1 2 3 4 5 6 7 .").ids)
print(lookup(stream, tok, "amber fox", ["1234567", "7654321"]))
```

Optional evaluations use [WikiText-103 raw test parquet](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1) saved as wiki.parquet. The download command fetches MiniLM. Run vram after bench on CUDA. Historical nb64 inputs, training and comparison checkpoints are excluded.

```sh
python -m eval.download
python -m eval.retrieval mini.json mini.onnx
python -m eval.data wiki.parquet gpt2.json scratch/ids.npy
python -m eval.verify LoomLedger-19M-Base.pt scratch/ids.npy
python -m eval.copying scratch/ids.npy LoomLedger-19M-Base.pt scratch
python -m eval.bench LoomLedger-19M-Base.pt scratch/ids.npy
python -m eval.vram
```

## References & acknowledgments

- Yuyue Li. [Ledger: Sublinear KV-Cache Attention via Token Last Occurrences](https://doi.org/10.5281/zenodo.25079615) · [Code](https://github.com/Mr-Skeleton-Max/Ledger)
- Da Xiao et al. [Rewirable Circuits in Transformers with Loom Attention](https://arxiv.org/abs/2611.30634) · [LoomFormer](https://github.com/Caiyun-AI/LoomFormer)
- Yuyue Li. [Folio: Scaling Context Beyond GPU Memory with SSD-Backed Sparse Attention](https://github.com/Mr-Skeleton-Max/Folio/blob/main/paper/Folio_Preprint_v1.pdf) · [Code](https://github.com/Mr-Skeleton-Max/Folio)

## License and citation

Code under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream credits and changes. External datasets and models retain their own terms.

```bibtex
@software{loomledger2026,
  author = {{LoomLedger Memory contributors}},
  title = {LoomLedger Memory},
  version = {0.1},
  year = {2026}
}
```
