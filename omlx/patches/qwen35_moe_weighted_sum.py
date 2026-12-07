# SPDX-License-Identifier: Apache-2.0
"""Route Qwen3.5/3.6 MoE prefill weighted-sum to a native kernel.

Stock ``SwitchGLU`` sorts routed tokens for large batches, computes expert
outputs, scatters back to ``[B, T, topk, D]``, and then applies router scores.
For Qwen MoE prefill we can consume the sorted expert output directly with the
existing native weighted-sum kernel, avoiding the scatter and expanded
intermediate. Decode and target-verify paths keep the original implementation.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from .deepseek_v4.switch_layers import (
    _block_config,
    _build_mxfp4_blocks,
    _nax_prefers_stock,
)
from .m5_gather_qmm import fused_gate_up_activation
from .m5_gather_qmm_a8 import try_routed_a8
from .moe_routes import sort_routes

logger = logging.getLogger(__name__)

_PATCHED = False
# Shorter prefill chunks keep the stock body.
_MIN_TOKENS = 1024
# Affine layout measured for affine_gather_qmm_blocks on this path: 4-bit, group 64
# (M3 Max, 8.91 -> 8.37 ms per layer at 1300 tokens,
# bench/artifacts-20261207/prefill/REPORT.md). Other widths keep gather_qmm.
_AFFINE_BLOCK_GROUP_SIZE = 64
_AFFINE_BLOCK_BITS = (4,)


def _native_weighted_sum():
    try:
        from omlx.custom_kernels.quant_matmul import fast
    except Exception:
        return None
    if not fast.has_symbol("moe_weighted_sum"):
        return None
    return fast.moe_weighted_sum


def _target_verify_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if bool(kwargs.get("target_verify", False)):
        return True
    return bool(args and isinstance(args[0], bool) and args[0])


def _should_route(self: Any, x: mx.array, target_verify: bool, min_tokens: int) -> bool:
    # Shape gates first: this runs on every MoE block call of every decode
    # step, so the common (decode) case must exit on the seq-len check
    # before touching Metal state (issue #2132).
    if x.ndim != 3 or x.shape[-2] < min_tokens:
        return False
    if target_verify:
        return False
    if x.dtype not in (mx.float16, mx.bfloat16):
        return False
    if not mx.metal.is_available():
        return False
    if getattr(self, "sharding_group", None) is not None:
        return False
    if getattr(self, "top_k", None) not in (6, 8, 10):
        return False
    if x.shape[-2] * int(getattr(self, "top_k", 0)) < 64:
        return False
    switch_mlp = getattr(self, "switch_mlp", None)
    if switch_mlp is None or not hasattr(switch_mlp, "down_proj"):
        return False
    # Either the stock split projections or the omlx gate+up fused layout
    # (qwen35_moe_gate_up patch, issue #2238).
    return hasattr(switch_mlp, "gate_up_proj") or (
        hasattr(switch_mlp, "up_proj") and hasattr(switch_mlp, "gate_proj")
    )


def _affine_block_eligible(proj: Any, dtype: mx.Dtype) -> bool:
    biases = getattr(proj, "biases", None)
    return (
        getattr(proj, "mode", None) == "affine"
        and getattr(proj, "group_size", None) == _AFFINE_BLOCK_GROUP_SIZE
        and getattr(proj, "bits", None) in _AFFINE_BLOCK_BITS
        and biases is not None
        and "bias" not in proj
        and proj["scales"].dtype == dtype
        and biases.dtype == dtype
    )


def _affine_block_plan(
    projections: tuple[Any, ...], x_sorted: mx.array, idx: mx.array
) -> tuple[mx.array, mx.array, int] | None:
    """Expert row blocks shared by every routed projection, or None when one
    of them is not an affine layout the native block gather covers."""
    from omlx.custom_kernels.quant_matmul import fast

    if not fast.has_symbol("affine_gather_qmm_blocks"):
        return None
    # NAX gather_qmm beats the block kernels at prefill sizes (see _NAX_STOCK_MIN_ROUTES).
    if _nax_prefers_stock(idx.size):
        return None
    if not all(_affine_block_eligible(p, x_sorted.dtype) for p in projections):
        return None
    bm, variant = _block_config(idx.size, "affine")
    block_meta, block_count = _build_mxfp4_blocks(
        idx, int(projections[0]["weight"].shape[0]), bm
    )
    return block_meta, block_count, variant


def _routed_projection(
    proj: Any,
    x_sorted: mx.array,
    idx: mx.array,
    block_plan: tuple[mx.array, mx.array, int] | None,
) -> mx.array:
    if block_plan is None:
        return proj(x_sorted, idx, sorted_indices=True)
    from omlx.custom_kernels.quant_matmul import fast

    block_meta, block_count, variant = block_plan
    return fast.affine_gather_qmm_blocks(
        x_sorted,
        proj["weight"],
        proj["scales"],
        proj["biases"],
        block_meta,
        block_count,
        proj.group_size,
        proj.bits,
        variant,
    )


def _native_switch_weighted_sum(
    switch_mlp: Any,
    x: mx.array,
    inds: mx.array,
    scores: mx.array,
    weighted_sum: Callable[..., mx.array],
) -> mx.array:
    # oQh experts read the rotated token rows, with gate | up fused.
    oqh_experts = getattr(switch_mlp, "oqh_experts", None)
    if oqh_experts is not None:
        x = switch_mlp.oqh_rotated_input(x)
    # mlx-lm's _gather_sort; the replicated rows stay lazy and are never
    # computed when the gate/up kernel reads the token rows in place.
    x_tok, row_map, idx, inv_order = sort_routes(mx.expand_dims(x, (-2, -3)), inds)
    if oqh_experts is not None:
        return weighted_sum(
            mx.contiguous(oqh_experts(x_tok[row_map], idx, sorted_indices=True)),
            mx.contiguous(inv_order.astype(mx.uint32)),
            mx.contiguous(scores.astype(mx.float32)),
        )
    if not switch_mlp.training:
        # Routed A8 (opt-in per model, see m5_gather_qmm_a8): the Gate+Up on
        # INT8 operands and the A16 Down; None keeps the A16 path below.
        routed = try_routed_a8(
            switch_mlp, (x_tok, row_map), idx, seq_len=int(x.shape[-2])
        )
        if routed is not None:
            return weighted_sum(
                mx.contiguous(routed),
                mx.contiguous(inv_order.astype(mx.uint32)),
                mx.contiguous(scores.astype(mx.float32)),
            )
    x_sorted = x_tok[row_map]
    if switch_mlp.training:
        idx = mx.stop_gradient(idx)

    gate_up = getattr(switch_mlp, "gate_up_proj", None)
    x_act = None
    if gate_up is not None:
        if not switch_mlp.training:
            # M5: the activation in the [gate; up] matmul's epilogue, rows
            # read through the row map (bit-identical; None keeps the split
            # + activation below).
            x_act = fused_gate_up_activation(
                gate_up,
                x_sorted,
                idx,
                switch_mlp.activation,
                token_rows=(x_tok, row_map),
            )
        projections = (gate_up, switch_mlp.down_proj)
    else:
        projections = (switch_mlp.up_proj, switch_mlp.gate_proj, switch_mlp.down_proj)
    # The block gather is bit-identical to gather_qmm and reads each expert's
    # rows as contiguous blocks (sorted routes), which the stock kernel does not.
    block_plan = (
        None
        if switch_mlp.training or x_act is not None
        else _affine_block_plan(projections, x_sorted, idx)
    )
    if x_act is None:
        if gate_up is not None:
            x_gate_up = _routed_projection(gate_up, x_sorted, idx, block_plan)
            x_gate, x_up = mx.split(x_gate_up, 2, axis=-1)
        else:
            x_up = _routed_projection(switch_mlp.up_proj, x_sorted, idx, block_plan)
            x_gate = _routed_projection(
                switch_mlp.gate_proj, x_sorted, idx, block_plan
            )
        x_act = switch_mlp.activation(x_up, x_gate)
    x_sorted = _routed_projection(switch_mlp.down_proj, x_act, idx, block_plan)
    return weighted_sum(
        mx.contiguous(x_sorted),
        mx.contiguous(inv_order.astype(mx.uint32)),
        mx.contiguous(scores.astype(mx.float32)),
    )


def _call_shared_expert(self: Any, x: mx.array, target_verify: bool) -> mx.array:
    shared_expert = self.shared_expert
    try:
        return shared_expert(x, target_verify)
    except TypeError:
        return shared_expert(x)


def _fast_moe(self: Any, x: mx.array, target_verify: bool) -> mx.array:
    weighted_sum = _native_weighted_sum()
    if weighted_sum is None:
        raise RuntimeError("moe_weighted_sum native kernel is unavailable")

    gates = self.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)

    k = self.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if getattr(self, "norm_topk_prob", True):
        scores = scores / scores.sum(axis=-1, keepdims=True)

    y = _native_switch_weighted_sum(self.switch_mlp, x, inds, scores, weighted_sum)

    if hasattr(self, "shared_expert") and hasattr(self, "shared_expert_gate"):
        shared_y = _call_shared_expert(self, x, target_verify)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        y = y + shared_y
    return y


def _make_patched_call(orig_call: Callable[..., mx.array], min_tokens: int):
    def patched(self, x: mx.array, *args, **kwargs):
        # Decode fast path: one shape check before any argument parsing.
        if x.ndim != 3 or x.shape[-2] < min_tokens:
            return orig_call(self, x, *args, **kwargs)
        target_verify = _target_verify_arg(args, kwargs)
        if not _should_route(self, x, target_verify, min_tokens):
            return orig_call(self, x, *args, **kwargs)
        try:
            return _fast_moe(self, x, target_verify)
        except Exception:
            logger.warning("Qwen MoE weighted-sum fast path failed", exc_info=True)
            return orig_call(self, x, *args, **kwargs)

    return patched


def _patch_class(module_name: str, class_name: str, min_tokens: int) -> bool:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return False
    cls = getattr(module, class_name, None)
    if cls is None:
        return False
    if getattr(cls, "_omlx_qwen_moe_weighted_sum_patched", False):
        return True

    orig = cls.__call__
    cls.__call__ = _make_patched_call(orig, min_tokens)
    cls._omlx_qwen_moe_weighted_sum_patched = True
    cls._omlx_qwen_moe_weighted_sum_original_call = orig
    return True


def apply_qwen35_moe_weighted_sum_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if _native_weighted_sum() is None:
        logger.debug("Qwen MoE weighted-sum native kernel unavailable; patch skipped")
        return False

    min_tokens = _MIN_TOKENS
    patched = False
    patched |= _patch_class(
        "mlx_vlm.models.qwen3_5_moe.language",
        "Qwen3_5MoeSparseMoeBlock",
        min_tokens,
    )
    patched |= _patch_class(
        "mlx_lm.models.qwen3_moe", "Qwen3MoeSparseMoeBlock", min_tokens
    )
    patched |= _patch_class(
        "mlx_lm.models.qwen3_5", "SparseMoeBlock", min_tokens
    )

    _PATCHED = patched
    if patched:
        logger.info(
            "Qwen3.5/3.6 MoE weighted-sum patch applied (min_tokens=%d)",
            min_tokens,
        )
    return patched


__all__ = ["apply_qwen35_moe_weighted_sum_patch"]
