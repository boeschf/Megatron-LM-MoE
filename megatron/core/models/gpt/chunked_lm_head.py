"""Training-only TP1 output projection and full-vocabulary loss with bounded logits."""

import torch
from torch.autograd.function import once_differentiable

from megatron.core.fusions.fused_cross_entropy import (
    full_vocab_cross_entropy_backward_from_stats,
    full_vocab_cross_entropy_with_stats,
)
from megatron.core.models.gpt import lm_head_wgrad_hipblaslt


_MAX_TOKENS = 512
_WGRAD_VOCAB_TILE = 8192


class _ChunkedLMHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, loss_fn, rows, save_ce_stats):
        ctx.loss_fn = loss_fn
        ctx.rows = rows
        ctx.fused_wgrad = lm_head_wgrad_hipblaslt.selected_table() is not None
        batch, length = labels.shape
        losses = torch.empty((batch, length), dtype=torch.float32, device=hidden.device)
        stats = (
            torch.empty((3, length, batch), dtype=torch.float32, device=hidden.device)
            if save_ce_stats
            else None
        )
        for start in range(0, length, rows):
            end = min(start + rows, length)
            logits = hidden[start:end].matmul(weight.t())
            if stats is None:
                losses[:, start:end].copy_(loss_fn(labels[:, start:end], logits))
            else:
                targets = labels[:, start:end].t().contiguous()
                loss, chunk_stats = full_vocab_cross_entropy_with_stats(logits, targets)
                losses[:, start:end].copy_(loss.t())
                stats[:, start:end].copy_(chunk_stats)
            del logits
        ctx.save_for_backward(hidden, weight, labels, stats)
        return losses

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        hidden, weight, labels, stats = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx = torch.empty_like(hidden) if need_dx else None
        # Only the running weight gradient is full-vocabulary. The default
        # per-tile BF16 GEMMs round their partials before the FP32 add; the
        # opt-in hipBLASLt path adds the FP32 result directly.
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        for start in range(0, hidden.shape[0], ctx.rows):
            end = min(start + ctx.rows, hidden.shape[0])
            x = hidden[start:end]
            logits = x.matmul(weight.t())
            if stats is None:
                logits.requires_grad_(True)
                with torch.enable_grad():
                    loss = ctx.loss_fn(labels[:, start:end], logits)
                    (dlogits,) = torch.autograd.grad(loss, logits, grad_loss[:, start:end])
                del loss
            else:
                dlogits = full_vocab_cross_entropy_backward_from_stats(
                    logits,
                    labels[:, start:end].t(),
                    grad_loss[:, start:end].t(),
                    stats[:, start:end],
                )
            del logits
            dlogits = dlogits.flatten(0, 1)
            if need_dx:
                torch.mm(dlogits, weight, out=dx[start:end].view(-1, hidden.shape[-1]))
            if need_dw:
                x = x.flatten(0, 1)
                if ctx.fused_wgrad:
                    lm_head_wgrad_hipblaslt.add_chunk(dw, dlogits, x)
                else:
                    for lo in range(0, weight.shape[0], _WGRAD_VOCAB_TILE):
                        hi = min(lo + _WGRAD_VOCAB_TILE, weight.shape[0])
                        dw[lo:hi].add_(dlogits[:, lo:hi].t().matmul(x))
            del dlogits
        # Return gradients through the original Parameter's autograd/DDP path.
        return dx, dw.to(weight.dtype) if need_dw else None, None, None, None, None


def chunked_lm_head_loss(hidden, weight, labels, loss_fn, max_tokens, *, save_ce_stats=False):
    """Compute sliced native TP1 loss; optionally skip loss replay, not logits replay."""
    if (
        hidden.ndim != 3
        or weight.ndim != 2
        or labels.ndim != 2
        or hidden.shape[:2] != labels.t().shape
        or hidden.shape[-1] != weight.shape[-1]
        or hidden.shape[0] == 0
        or not 0 < hidden.shape[1] <= max_tokens <= _MAX_TOKENS
        or not hidden.is_contiguous()
        or not weight.is_contiguous()
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or labels.dtype != torch.long
        or hidden.device != weight.device
        or hidden.device != labels.device
    ):
        raise ValueError("Chunked LM head requires contiguous BF16 [S,B,H] and [V,H], and [B,S] labels")
    if lm_head_wgrad_hipblaslt.selected_table() is not None and (
        not save_ce_stats or max_tokens != _MAX_TOKENS or hidden.shape != (4096, 2, 3584)
        or weight.shape != (200064, 3584) or not hidden.is_cuda or not weight.requires_grad
    ):
        raise ValueError("Fused LM-head wgrad requires the exact saved-CE Chonk training head")
    return _ChunkedLMHead.apply(
        hidden, weight, labels, loss_fn, max_tokens // hidden.shape[1], save_ce_stats
    )
