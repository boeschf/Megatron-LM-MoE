# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""FC2 dgrad/wgrad zero padding in resident FNUZ experts is bit-identical to the unpadded path.

Runs the real TE blockwise backend on one gfx942 GPU; skipped elsewhere.
"""

import pytest
import torch

WIDTH, FFN = 1792, 1920
SPLITS = (0, 1, 0, 127, 128, 0, 129, 4224, 0, 0, 0, 255, 0, 0, 0, 3)


def _gfx942():
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx942"
    )


pytestmark = pytest.mark.skipif(not _gfx942(), reason="needs ROCm gfx942 and TE's FNUZ blockwise GEMMs")


def _experts(seed, padded):
    from megatron.core.transformer.moe.resident_fp8 import ResidentFP8Experts

    g = torch.Generator().manual_seed(seed)
    params = [
        [
            torch.nn.Parameter((torch.randn(shape, generator=g) * 0.02).cuda().to(torch.bfloat16))
            for _ in range(len(SPLITS))
        ]
        for shape in ((2 * FFN, WIDTH), (WIDTH, FFN))
    ]
    experts = ResidentFP8Experts(*params)
    if not padded:
        experts.ffn_out = experts.ffn  # the unpadded reference path
    for p in experts.params:
        p.main_grad = torch.full(p.shape, 0.125, dtype=torch.float32, device="cuda")
        experts.register_main_grad_ready(p, lambda _: None)
    return experts


def _step(experts, seed):
    g = torch.Generator().manual_seed(seed)
    shape = (sum(SPLITS), WIDTH)
    x = torch.randn(shape, generator=g).cuda().to(torch.bfloat16).requires_grad_()
    probs = (torch.rand(shape[0], generator=g) * 0.5).cuda().requires_grad_()
    dy = (torch.randn(shape, generator=g) * 0.25).cuda().to(torch.bfloat16)
    y = experts(x, SPLITS, probs)
    y.backward(dy)
    experts.drain()
    torch.cuda.synchronize()
    return y.detach(), x.grad, probs.grad


def test_fc2_padding_is_bit_identical():
    torch.cuda.set_device(0)
    padded, reference = _experts(7, True), _experts(7, False)
    assert padded.ffn_out == 2048 and reference.ffn_out == FFN
    for seed in (11, 12):  # two steps: the second accumulates onto the first's main_grad
        (y, dx, dp), (y_ref, dx_ref, dp_ref) = _step(padded, seed), _step(reference, seed)
        assert torch.equal(y, y_ref) and torch.equal(dx, dx_ref)
        # sssglu_backward sums dprobs with atomic adds across feature blocks, so its last
        # bits vary from run to run with or without padding.
        torch.testing.assert_close(dp, dp_ref, rtol=1e-5, atol=1e-6)
    for p, q in zip(padded.params, reference.params):
        assert torch.equal(p.main_grad, q.main_grad)
    # Padded FC2 dgrad copies keep only column-wise data; the forward copy only row-wise data.
    fc1, fc2_fwd, fc2_dgrad = padded._weights[1]
    assert fc2_fwd._columnwise_data is None and fc2_dgrad._rowwise_data is None
    assert fc2_dgrad._columnwise_data is not None and fc2_fwd._rowwise_data is not None
