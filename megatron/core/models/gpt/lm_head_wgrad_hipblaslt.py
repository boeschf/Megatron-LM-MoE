"""Opt-in, exact-shape, in-place FP32 LM-head weight gradient on gfx942."""

import csv
import ctypes
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys


TABLE_ENV = "MEGATRON_LM_HEAD_WGRAD_HIPBLASLT_TABLE"
ARCH = "gfx942:sramecc+:xnack-"
HIDDEN, TOKENS, VOCAB, TILE = 3584, 512, 200064, 8192
BRIDGE = Path(__file__).with_name("_lm_head_wgrad_hipblaslt.so")
SDK_ROOT = Path("/opt/venv/lib/python3.12/site-packages")
FIELDS = (
    "schema", "arch", "hipblaslt_version", "hipblaslt_revision", "transa", "transb", "a", "b",
    "c", "d", "compute", "m", "n", "k", "lda", "ldb", "ldc", "ldd", "alpha", "beta",
    "c_equals_d", "workspace_bytes", "algorithm_id",
)


def load_table(path):
    """Read two exact descriptors with distinct algorithm IDs from the supplied CSV."""
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= 8192:
        raise ValueError("expected a bounded regular LM-head hipBLASLt tuning table")
    data = path.read_bytes()
    rows = list(csv.reader(data.decode("ascii").splitlines(), strict=True))
    if len(rows) != 3 or tuple(rows[0]) != FIELDS:
        raise ValueError("expected the LM-head hipBLASLt schema and exactly two rows")
    ids = []
    for row, n in zip(rows[1:], (TILE, VOCAB % TILE), strict=True):
        descriptor = (
            "1", ARCH, "100401", "39d8d603", "N", "T", "BF16", "BF16", "FP32", "FP32", "FP32",
            str(HIDDEN), str(n), str(TOKENS), str(HIDDEN), str(VOCAB), str(HIDDEN), str(HIDDEN),
            "1", "1", "1", "0",
        )
        if tuple(row[:-1]) != descriptor or not re.fullmatch(r"[1-9][0-9]{0,8}", row[-1]):
            raise ValueError(f"unsupported LM-head hipBLASLt descriptor for {n} vocabulary rows")
        ids.append(int(row[-1]))
    if ids[0] == ids[1]:
        raise ValueError("expected distinct full-tile and tail algorithm IDs")
    return tuple(ids), sha256(data).hexdigest()


@lru_cache(maxsize=1)
def selected_table():
    """The frozen table is the opt-in; absence preserves the existing head."""
    setting = os.environ.get(TABLE_ENV)
    if setting is None:
        return None
    if not setting or not Path(setting).is_absolute():
        raise ValueError(f"{TABLE_ENV} must be an absolute CSV path")
    return Path(setting)


def build_bridge():
    """Compile only for the cold seed; warm staging restores the verified helper first."""
    path = selected_table()
    if path is None:
        raise ValueError("bridge preparation requires the fused LM-head table")
    load_table(path)
    if BRIDGE.is_symlink():
        raise ValueError("unexpected LM-head hipBLASLt bridge symlink")
    if BRIDGE.is_file():
        print(f"Restored LM-head hipBLASLt bridge {sha256(BRIDGE.read_bytes()).hexdigest()}", flush=True)
        return
    sdk, libs = SDK_ROOT / "_rocm_sdk_devel", SDK_ROOT / "_rocm_sdk_libraries/lib"
    source = BRIDGE.with_name("lm_head_wgrad_hipblaslt.cpp")
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(
        filter(None, (str(libs), str(sdk / "lib"), os.environ.get("LD_LIBRARY_PATH")))
    ))
    subprocess.run(
        ["/opt/venv/bin/hipcc", "-std=c++17", "-O2", "-fPIC", "-shared", str(source),
         f"-ffile-prefix-map={source.parent}=.", f"-I{sdk / 'include'}", f"-L{libs}",
         f"-L{sdk / 'lib'}", f"-Wl,-rpath,{libs}", "-lhipblaslt", "-o", str(BRIDGE)],
        env=env, check=True, timeout=75,
    )
    linkage = subprocess.check_output(["ldd", str(BRIDGE)], text=True, env=env, timeout=10)
    if not any(line.split()[:3] == ["libhipblaslt.so.1", "=>", str(libs / "libhipblaslt.so.1")]
               for line in linkage.splitlines()):
        raise RuntimeError("LM-head bridge did not link the pinned hipBLASLt library")
    print(f"Built LM-head hipBLASLt bridge {sha256(BRIDGE.read_bytes()).hexdigest()}", flush=True)


@lru_cache(maxsize=1)
def native_wgrad(device):
    """Load the prepared bridge once on the rank's bound GPU; never JIT or fall back."""
    import torch

    gpu = torch.cuda.get_device_properties(device)
    if gpu.name != "AMD Instinct MI300A" or gpu.gcnArchName != ARCH:
        raise ValueError("fused LM-head wgrad requires the pinned gfx942 target")
    if torch.cuda.current_device() != device.index:
        raise ValueError("fused LM-head wgrad requires the bound Torch device")
    path = selected_table()
    if path is None or not BRIDGE.is_file() or BRIDGE.is_symlink():
        raise ValueError("missing prepared LM-head table or native bridge")
    (full, tail), digest = load_table(path)
    bridge = ctypes.CDLL(str(BRIDGE))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    bridge.lm_head_wgrad_create.argtypes = [integer, integer, ctypes.POINTER(ptr)]
    bridge.lm_head_wgrad_create.restype = integer
    bridge.lm_head_wgrad_add.argtypes = [ptr, ptr, ptr, ptr, ptr]
    bridge.lm_head_wgrad_add.restype = integer
    handle = ptr()
    status = bridge.lm_head_wgrad_create(full, tail, ctypes.byref(handle))
    if status or not handle:
        raise RuntimeError(f"pinned LM-head hipBLASLt algorithms unsupported: {status}")
    print(f"LM_HEAD_FP32_WGRAD full={full} tail={tail} workspace=0 table={digest} "
          f"bridge={sha256(BRIDGE.read_bytes()).hexdigest()}", flush=True)
    return bridge, handle


def add_chunk(dw, dlogits, x):
    """Add one 512-token contribution on Torch's current stream with no staged partial."""
    import torch

    if (x.shape != (TOKENS, HIDDEN) or dlogits.shape != (TOKENS, VOCAB)
            or dw.shape != (VOCAB, HIDDEN) or x.dtype != torch.bfloat16
            or dlogits.dtype != torch.bfloat16 or dw.dtype != torch.float32 or not x.is_cuda
            or not all(t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0
                       for t in (x, dlogits, dw))):
        raise ValueError("fused LM-head wgrad received an unsupported tensor layout")
    bridge, handle = native_wgrad(x.device)
    # The op uses the same queue as the allocating and consuming Torch ops.
    stream = torch.cuda.current_stream(x.device).cuda_stream
    status = bridge.lm_head_wgrad_add(handle, x.data_ptr(), dlogits.data_ptr(), dw.data_ptr(), stream)
    if status:
        raise RuntimeError(f"pinned LM-head hipBLASLt launch failed: {status}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--build"]:
        raise SystemExit("usage: lm_head_wgrad_hipblaslt.py --build")
    build_bridge()
