"""CPU checks for the opt-in, fail-closed direct LM-head tuning input."""

from pathlib import Path
import runpy
from unittest.mock import patch

import pytest


MODULE = Path(__file__).resolve().parents[2] / "megatron/core/models/gpt/lm_head_wgrad_hipblaslt.py"
WGRAD = runpy.run_path(str(MODULE))
ROW = "1,gfx942:sramecc+:xnack-,100401,39d8d603,N,T,BF16,BF16,FP32,FP32,FP32,3584,"


def test_table_uses_ids_from_both_exact_rows(tmp_path):
    path = tmp_path / "head.csv"
    data = ",".join(WGRAD["FIELDS"]) + "\n"
    data += ROW + "8192,512,3584,200064,3584,3584,1,1,1,0,95991\n"
    data += ROW + "3456,512,3584,200064,3584,3584,1,1,1,0,96167\n"
    path.write_text(data)
    assert WGRAD["load_table"](path)[0] == (95991, 96167)
    for old, new in (("39d8d603", "bad"), ("3456", "3455"), ("0,96167", "1,96167"), ("96167", "95991")):
        path.write_text(data.replace(old, new))
        with pytest.raises(ValueError):
            WGRAD["load_table"](path)


def test_opt_in_and_warm_bridge_is_not_rebuilt(tmp_path, monkeypatch):
    seed = WGRAD["selected_table"]
    seed.cache_clear()
    monkeypatch.delenv(WGRAD["TABLE_ENV"], raising=False)
    assert seed() is None
    seed.cache_clear()
    monkeypatch.setenv(WGRAD["TABLE_ENV"], "relative.csv")
    try:
        with pytest.raises(ValueError, match="absolute"):
            seed()
        bridge = tmp_path / "bridge.so"
        bridge.write_bytes(b"verified externally by the cache")
        build = WGRAD["build_bridge"]
        with patch.dict(build.__globals__, BRIDGE=bridge, selected_table=lambda: tmp_path / "table.csv",
                        load_table=lambda _: None), patch("subprocess.run") as subprocess:
            build()
        subprocess.assert_not_called()
    finally:
        seed.cache_clear()
