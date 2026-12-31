"""Windows CUDA Driver API. No PyTorch CUDA required. Replay real CPU K,V,M snapshots."""

import ctypes as c, torch, csv, sys
from pathlib import Path

torch.set_num_threads(1)
cu = c.WinDLL("nvcuda.dll")


def call(fn, *args):
    code = getattr(cu, fn)(*args)
    if code:
        raise RuntimeError((fn, code))


call("cuInit", 0)
ctx = c.c_void_p()
call("cuCtxCreate_v2", c.byref(ctx), 0, 0)


def free():
    a, b = c.c_size_t(), c.c_size_t()
    call("cuMemGetInfo_v2", c.byref(a), c.byref(b))
    return a.value


def measure(kv, m, dtype):
    arrays = [v.to(dtype).contiguous() for v in kv + m]
    group = [
        sum(x.numel() * x.element_size() for x in xs)
        for xs in (arrays[: len(kv)], arrays[len(kv) :])
    ]
    before = free()
    if sum(group) + 256 * 1024**2 > before:
        raise RuntimeError("not enough free memory")
    ptr = c.c_uint64()
    call("cuMemAlloc_v2", c.byref(ptr), c.c_size_t(sum(group)))
    try:
        offset = 0
        for x in arrays:
            size = x.numel() * x.element_size()
            p = c.c_uint64(ptr.value + offset)
            call("cuMemcpyHtoD_v2", p, c.c_void_p(x.data_ptr()), c.c_size_t(size))
            offset += size
        call("cuCtxSynchronize")
        delta = before - free()
        actual = c.c_size_t()
        call("cuMemGetAddressRange_v2", None, c.byref(actual), ptr)
        offset = 0
        for x in arrays:
            size = x.numel() * x.element_size()
            y = torch.empty_like(x)
            call(
                "cuMemcpyDtoH_v2",
                c.c_void_p(y.data_ptr()),
                c.c_uint64(ptr.value + offset),
                c.c_size_t(size),
            )
            if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                raise RuntimeError("readback failed")
            offset += size
        assert offset == sum(group)
        return group + [actual.value, delta, True]
    finally:
        call("cuMemFree_v2", ptr)


try:
    with open("gpu.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "T",
                "dtype",
                "KV_bytes",
                "M_bytes",
                "cuda_range_bytes",
                "free_delta_bytes",
                "verified",
            ]
        )
        for T in [2048, 4096, 8192, 16384, 32768, 65536, 131072]:
            if not Path(f"cache{T}.pt").exists() and "--partial" in sys.argv:
                break
            kv, m = torch.load(f"cache{T}.pt", map_location="cpu", weights_only=True)
            for dtype in (torch.float16, torch.float32):
                row = [T, str(dtype)] + measure(kv, m, dtype)
                print(row, flush=True)
                w.writerow(row)
                f.flush()
finally:
    call("cuCtxDestroy_v2", ctx)
