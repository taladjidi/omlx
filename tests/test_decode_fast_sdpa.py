# SPDX-License-Identifier: Apache-2.0
"""Decode SDPA (decode_fast) matches mx.fast.scaled_dot_product_attention."""

import pytest
import mlx.core as mx

fast = pytest.importorskip("omlx.custom_kernels.attention.fast")

@pytest.mark.skipif(
    not fast.NATIVE_AVAILABLE, reason="native extension not built"
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "B,H,Hkv,qL,kL,D,V",
    [
        (1, 8, 1, 1, 512, 128, 128),
        (1, 8, 1, 1, 4096, 128, 128),
        (1, 8, 1, 4, 2048, 128, 128),  # causal, gqa*qL = 32 (limit)
        (1, 4, 4, 1, 1024, 64, 64),  # MHA
        (2, 8, 2, 1, 1500, 96, 96),  # odd kL, head 96
        (1, 8, 1, 1, 777, 128, 128),  # odd kL 1-pass
        (1, 16, 2, 1, 16384, 128, 128),
        # Large heads need the full 1024-thread pipeline in both passes.
        (1, 8, 1, 1, 512, 192, 128),
        (1, 8, 1, 4, 2048, 192, 128),
        (1, 8, 1, 1, 512, 256, 256),
        (1, 8, 1, 4, 2048, 256, 256),
    ],
)
def test_matches_mx_fast(dtype, B, H, Hkv, qL, kL, D, V):
    mx.random.seed(0)
    q = mx.random.normal((B, H, qL, D)).astype(dtype)
    k = mx.random.normal((B, Hkv, kL, D)).astype(dtype)
    v = mx.random.normal((B, Hkv, kL, V)).astype(dtype)
    scale = 1.0 / (D ** 0.5)
    causal = qL > 1
    assert fast._ext.sdpa_decode_supported(q, k, v)
    out = fast._ext.sdpa_decode(q, k, v, scale, causal)
    if causal:
        mask = mx.triu(mx.full((qL, kL), float("-inf")), k=kL - qL + 1)
        mask = mask.astype(dtype)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    else:
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    mx.eval(out, ref)
    tol = 1e-5 if dtype == mx.float32 else 5e-3
    assert mx.allclose(out, ref, atol=tol, rtol=tol).item()


def test_wrapper_falls_back_for_long_query():
    q = mx.random.normal((1, 4, 16, 64))  # qL=16 > 8: not decode mode
    k = mx.random.normal((1, 4, 64, 64))
    v = mx.random.normal((1, 4, 64, 64))
    out = fast.sdpa_decode(q, k, v, 0.125)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
    mx.eval(out, ref)
    assert mx.allclose(out, ref, atol=1e-5, rtol=1e-5).item()


@pytest.mark.parametrize("H,Hkv,D", [(24, 2, 256), (16, 1, 128)])
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_rows_equal_one_decode_per_row(H, Hkv, D, rows):
    """Each row of sdpa_decode_rows is bit-equal to sdpa_decode on its keys.

    No skip: a build without the rows kernel must fail here.
    """
    assert fast.NATIVE_AVAILABLE, fast.import_error()
    assert hasattr(fast._ext, "sdpa_decode_rows")
    mx.random.seed(1)
    width = 2048 + 3
    keys = 9000
    q = mx.random.normal((rows, H, 1, D)).astype(mx.bfloat16)
    k = mx.random.normal((1, Hkv, keys, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, Hkv, keys, D)).astype(mx.bfloat16)
    tokens = mx.random.randint(0, keys, (rows, width)).astype(mx.int32)
    lengths = [2048 + (r + 1) % 4 for r in range(rows)]
    assert fast._ext.sdpa_decode_rows_supported(q, k, v, tokens, lengths)
    out = fast._ext.sdpa_decode_rows(q, k, v, tokens, D**-0.5, lengths)
    ref = mx.concatenate(
        [
            fast._ext.sdpa_decode(
                q[r : r + 1],
                mx.take(k, tokens[r, :n], axis=2),
                mx.take(v, tokens[r, :n], axis=2),
                D**-0.5,
                False,
            )
            for r, n in enumerate(lengths)
        ]
    )
    mx.eval(out, ref)
    assert mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16)).item()


def test_rows_reject_lengths_past_the_tokens():
    assert fast.NATIVE_AVAILABLE, fast.import_error()
    q = mx.zeros((2, 8, 1, 128), dtype=mx.bfloat16)
    k = mx.zeros((1, 1, 4096, 128), dtype=mx.bfloat16)
    tokens = mx.zeros((2, 2048), dtype=mx.int32)
    assert fast._ext.sdpa_decode_rows_supported(q, k, k, tokens, [2048, 2047])
    assert not fast._ext.sdpa_decode_rows_supported(q, k, k, tokens, [2048, 2049])
    assert not fast._ext.sdpa_decode_rows_supported(q, k, k, tokens, [2048])
