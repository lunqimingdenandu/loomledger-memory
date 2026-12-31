# LoomLedger Memory — A Streaming Neural Memory Indexer Prototype for Long-Horizon AI Agents (v0.1)

[English](README.md)

这是一个面向长程 AI Agent 的流式神经记忆索引原型，共 19,195,004 个参数。它按顺序读取事件，根据查询键选择七位记录编号或拒答。原文需另行保存。Ledger 保留最近窗口与各词元最后出现的位置，LoomFormer 提供矩阵读写和 MShift。缓存大小取决于不同词元数量，重复率低时可能接近线性增长。

## 如何选择权重

- **Base**（第 5,500 步）在 [16k 结构化检索](results/retrieval.csv) nb64 上达到 **99.75%**（399/400）。按真实前缀评分，七位全对才计分。合成任务成绩不能外推至真实 Agent。
- **Temporal**（追加 2,400 步）在[原有测试集](results/temporal.csv)上的约束解码全对数从 169/384 升至 295/384。撤销 **90.63%**（58/64，四舍五入，CSV 显示 90.62），缺失键拒答 **100%**（64/64）。单次绑定从 **50/64 降至 16/64**，简单绑定优先选 Base。

## 时间顺序在哪些条件下有用？

每格 112 个查询，数值为完全匹配率（%）。各长度复用 16 个种子，键和编号均未见。新句式下各长度得分相同。

| 方法 | 已见句式 1k | 已见句式 4k | 已见句式 8k | 新句式 1k / 4k / 8k |
|---|---:|---:|---:|---:|
| Temporal + Trie | 83.93 | 65.18 | 58.93 | 28.57 |
| BM25 + 同分取最新 | 62.50 | 62.50 | 62.50 | 58.04 |
| MiniLM | 37.50 | 37.50 | 37.50 | 51.79 |
| 任一检索器前五条 + 模板规则 | 100 | 100 | 100 | 28.57 |
| 任一检索器前五条 + 结构化事件 | 100 | 100 | 100 | 100 |

4k 已见句式下，Temporal 对顺序互换的两种输入均答对 **15/16 对（93.75%）**，同分取最新的 BM25 为 16/16。未见句式下 Temporal 在 **336/336** 个查询中均返回 NONE，可回答的 **240/240 全部误拒答**。结构化规则额外使用了事件标签。现有证据不足以支持替代带状态规则的 RAG。

## 缓存、一致性与逐字复制

- [128k 缓存](results/cache.csv)使用 WikiText-103 测试集 131,072 个词元，保留 12,305 个位置。FP16 KV 加 8 KiB MShift 状态合计 **96.14 MiB**，较理论全量 KV 的 1,024 MiB 节省 **90.61%**。CPU FP32 流式计算后在 GPU 上以 FP16 [实际分配](results/vram.csv)。不含模型权重、元数据和临时空间，未验证推理峰值与 128k 准确率。
- [FP32 一致性](results/parity.csv)对照参考注意力，最长 4,096 个词元，8 次测试 **8,499/8,499** 个位置首选词元相同，最大 logit 绝对误差低于 0.000030。
- [参考 Folio 的复制对照](results/copy.csv)使用 Base（B）、8k WikiText 文本块、唯一的 16 词元提示、超过 6,144 词元的间隔和真实续写前缀。原始与替换历史的首词元分别答对 **55/192 和 51/192**。连续 32 词元全对均为 **0/192（0%）**，256 词元均为 **0/64**。本地协议与 Folio 原论文不同。

## 本地复现

使用 Python 3.11。将 Releases → v0.1 中两份权重和 SHA256SUMS 下载至仓库根目录，将 [GPT-2 分词器](https://huggingface.co/openai-community/gpt2/blob/main/tokenizer.json) 保存为 gpt2.json。

```sh
python -m pip install -r requirements.txt
python -c "import hashlib,pathlib as p; assert all(hashlib.sha256(p.Path(f).read_bytes()).hexdigest()==h for h,f in map(str.split,open('SHA256SUMS')))"
python -m eval.prepare gpt2.json
python -m eval.temporal LoomLedger-19M-Temporal.pt scratch/after --smoke
```

去掉 --smoke 跑全量，换 Base 和 scratch/before 跑对照。调用方须先筛选有权访问的编号，取原文时再次鉴权。Trie 限定候选范围，仍可能选错。

```python
from tokenizers import Tokenizer
from loomledger import LedgerStream, load, lookup

tok = Tokenizer.from_file("gpt2.json")
stream = LedgerStream(load("LoomLedger-19M-Base.pt"))
stream.push(tok.encode(" The secret code for amber fox is: 1 2 3 4 5 6 7 .").ids)
print(lookup(stream, tok, "amber fox", ["1234567", "7654321"]))
```

扩展评测需将 [WikiText-103 raw 测试集 parquet](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1) 保存为 wiki.parquet。download 下载 MiniLM。bench 完成后在 CUDA 上运行 vram。未附原始 nb64 输入、训练流程及对照组权重。

```sh
python -m eval.download
python -m eval.retrieval mini.json mini.onnx
python -m eval.data wiki.parquet gpt2.json scratch/ids.npy
python -m eval.verify LoomLedger-19M-Base.pt scratch/ids.npy
python -m eval.copying scratch/ids.npy LoomLedger-19M-Base.pt scratch
python -m eval.bench LoomLedger-19M-Base.pt scratch/ids.npy
python -m eval.vram
```

## 参考文献与致谢

- Yuyue Li. [Ledger: Sublinear KV-Cache Attention via Token Last Occurrences](https://doi.org/10.5281/zenodo.25079615) · [Code](https://github.com/Mr-Skeleton-Max/Ledger)
- Da Xiao et al. [Rewirable Circuits in Transformers with Loom Attention](https://arxiv.org/abs/2611.30634) · [LoomFormer](https://github.com/Caiyun-AI/LoomFormer)
- Yuyue Li. [Folio: Scaling Context Beyond GPU Memory with SSD-Backed Sparse Attention](https://github.com/Mr-Skeleton-Max/Folio/blob/main/paper/Folio_Preprint_v1.pdf) · [Code](https://github.com/Mr-Skeleton-Max/Folio)

## 许可与引用

代码采用 [Apache-2.0](LICENSE)，修改与来源见 [NOTICE](NOTICE)。外部数据集和模型沿用各自条款。

```bibtex
@software{loomledger2026,
  author = {{LoomLedger Memory contributors}},
  title = {LoomLedger Memory},
  version = {0.1},
  year = {2026}
}
```
