import requests, hashlib, pathlib

base = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
for key, f in [("tokenizer.json", "mini.json"), ("onnx/model.onnx", "mini.onnx")]:
    r = requests.get(base + key, timeout=60)
    print(
        f,
        r.status_code,
        len(r.content),
        hashlib.sha256(r.content).hexdigest(),
        flush=True,
    )
    if r.ok:
        pathlib.Path(f).write_bytes(r.content)
