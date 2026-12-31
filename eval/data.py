import sys, hashlib
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import numpy as np

wiki = Path(sys.argv[1])
assert (
    hashlib.sha256(wiki.read_bytes()).hexdigest()
    == "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
)
tok = Tokenizer.from_file(sys.argv[2])
ids = [
    i
    for row in pq.read_table(wiki)["text"].to_pylist()
    if row.strip()
    for i in tok.encode(row, add_special_tokens=False).ids
]
print(len(ids), len(set(ids[:131072])))
np.save(sys.argv[3], np.array(ids[:131072], dtype=np.int64))
