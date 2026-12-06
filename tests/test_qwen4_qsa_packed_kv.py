# SPDX-License-Identifier: Apache-2.0
"""Packed (8-bit affine) Qwen4 QSA K/V: every arm matches a float QSA cache
holding the same dequantized K/V bit for bit."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
from collections import Counter

import mlx.core as mx
import pytest

from omlx import memory_monitor
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.scheduler import Scheduler, _extend_cache_layer, _patched_merge_caches

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qsa_batch_rows = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_batch_rows")
gather_tests = importlib.import_module("test_qwen4_qsa_decode_gather")

GROUP_SIZE = 64
BITS = 8
# budget 8 / ratio 2: every row holds more than 4 complete blocks, so the
# batched rows kernel takes the step.
PREFIXES = (12, 23, 14)
# A batch cache's K/V is a view of its first VIEW_TOKENS of BANK_TOKENS columns.
BANK_TOKENS, VIEW_TOKENS = 4096, 4000


@pytest.fixture(autouse=True)
def _vendored_qwen4(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_FAILED", {})
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)


def _config():
    # head_dim 64 holds one quantization group; a quarter of it rotates, as in
    # the served model (full rotation at this width does not match the dense
    # reference even at the base commit).
    config = gather_tests._tiny_text_config()
    rope = {
        **config.rope_parameters,
        "mrope_section": [4, 2, 2],
        "partial_rotary_factor": 0.25,
    }
    return dataclasses.replace(
        config, head_dim=64, indexer_head_dim=32, rope_parameters=rope
    )


def _fake_quant(x):
    return mx.dequantize(
        *mx.quantize(x, group_size=GROUP_SIZE, bits=BITS),
        group_size=GROUP_SIZE,
        bits=BITS,
    )


def _fake_quant_update(update, cache, keys, values):
    return update(cache, _fake_quant(keys), _fake_quant(values))


@contextlib.contextmanager
def _oracle_appends(monkeypatch):
    """Float QSA caches store appended rows as packed caches return them."""
    with monkeypatch.context() as patch:
        for cls in (language.QSAKVCache, language.BatchKVCache):
            update = functools.partial(_fake_quant_update, cls.update_and_fetch)
            patch.setattr(cls, "update_and_fetch", _as_method(update))
        yield


def _as_method(fn):
    return lambda self, *args, **kwargs: fn(self, *args, **kwargs)


def _float_twin(packed):
    """A float QSA cache holding ``packed``'s dequantized K/V and indexer state."""
    twin = language.QSAKVCache()
    keys, values = packed.dequantize_for_apc()
    twin.state = (keys, values, packed.index_keys, packed.index_position_ids)
    return twin


def _float_rows(attention, config, prefixes, seed=7):
    mx.random.seed(seed)
    rows = []
    for length in prefixes:
        row = language.QSAKVCache()
        x = mx.random.normal((1, length, config.hidden_size))
        mx.eval(attention(x, mask="causal", cache=row))
        rows.append(row)
    return rows


def _packed_rows(attention, config, prefixes, seed=7):
    return [
        row.to_quantized(group_size=GROUP_SIZE, bits=BITS)
        for row in _float_rows(attention, config, prefixes, seed)
    ]


@pytest.fixture
def dequantized_calls(monkeypatch):
    """``language._DEQUANTIZED_CALLS``, fresh for the test."""
    calls = Counter()
    monkeypatch.setattr(language, "_DEQUANTIZED_CALLS", calls)
    return calls


def _no_sparse_kernel(*args, **kwargs):
    return None


def _counted(original, calls, name, attention, *args, **kwargs):
    calls.append(name)
    return original(attention, *args, **kwargs)


def _count(monkeypatch, name):
    calls = []
    original = getattr(language.Qwen4ExpAttention, name)
    counted = functools.partial(_counted, original, calls, name)
    monkeypatch.setattr(language.Qwen4ExpAttention, name, _as_method(counted))
    return calls


def _assert_same_singleton(packed, twin):
    keys, values = packed.dequantize_for_apc()
    assert packed.offset == twin.offset
    assert mx.array_equal(keys, twin.state[0]).item()
    assert mx.array_equal(values, twin.state[1]).item()
    assert mx.array_equal(packed.index_keys, twin.index_keys).item()


def _layer():
    config = _config()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    return config, attention


def test_gather_kv_rows_of_packed_rows_dequantizes_only_the_selection():
    mx.random.seed(3)
    dense = mx.random.normal((2, 2, 40, 64)).astype(mx.bfloat16)
    packed = qsa_fast.PackedKV(
        mx.quantize(dense, group_size=GROUP_SIZE, bits=BITS), GROUP_SIZE, BITS
    )
    assert packed.shape == dense.shape and packed.dtype == mx.bfloat16
    for indices in (
        mx.array([[3, 0, 39], [5, 5, 1]]),
        mx.array([[[3, 0], [1, 2]], [[7, 8], [39, 38]]]),
    ):
        expected = qsa_fast._gather_kv_rows(packed.dequantize(), indices)
        actual = qsa_fast._gather_kv_rows(packed, indices)
        assert mx.array_equal(actual, expected).item()
    assert mx.array_equal(
        packed[..., :9, :].dequantize(), packed.dequantize()[..., :9, :]
    ).item()


def test_batched_gather_of_a_bank_view_copies_no_row():
    with mx.stream(mx.cpu):
        bank = mx.quantize(
            mx.zeros((3, 2, BANK_TOKENS, 64), dtype=mx.bfloat16),
            group_size=GROUP_SIZE,
            bits=BITS,
        )
        view = qsa_fast.PackedKV(
            tuple(part[..., :VIEW_TOKENS, :] for part in bank), GROUP_SIZE, BITS
        )
        indices = mx.array([[0, VIEW_TOKENS - 1], [1, 2], [7, 8]])
        mx.eval(bank, indices)
        mx.synchronize()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        mx.eval(qsa_fast._gather_kv_rows(view, indices))
        mx.synchronize()
        assert mx.get_peak_memory() - base < bank[0][0].nbytes


@pytest.mark.parametrize(
    ("length", "paddings", "width"), [(1, [0, 37, 120], 400), (3, [9, 0], 333)]
)
def test_batched_rows_attention_reads_packed_rows_like_dequantized(
    length, paddings, width
):
    *head, keys, values = gather_tests._rows_inputs(
        len(paddings), length, width, seed=length
    )
    packed = [
        qsa_fast.PackedKV(
            tuple(mx.quantize(kv, group_size=GROUP_SIZE, bits=BITS)), GROUP_SIZE, BITS
        )
        for kv in (keys, values)
    ]
    dense = [kv.dequantize() for kv in packed]
    options = dict(
        compress_ratio=gather_tests.RATIO,
        block_topk=16,
        scale=gather_tests.ROWS_DIM**-0.5,
    )
    expected = qsa_batch_rows.batched_rows_attention(
        *head, *dense, paddings, width, **options
    )
    actual = qsa_batch_rows.batched_rows_attention(
        *head, *packed, paddings, width, **options
    )
    assert expected is not None and mx.array_equal(actual, expected).item()


def test_to_quantized_packs_only_the_cached_tokens():
    config, attention = _layer()
    (packed,) = _packed_rows(attention, config, (23,))
    assert packed.keys[0].shape[2] == packed.offset == 23
    assert packed._geometric_capacity_managed is False
    assert packed.index_keys.shape[1] == 23


def test_packed_decode_takes_the_gathered_arm_and_matches_float(monkeypatch):
    config, attention = _layer()
    (packed,) = _packed_rows(attention, config, (23,))
    twin = _float_twin(packed)
    calls = _count(monkeypatch, "_gathered_text_decode")
    for _ in range(4):
        x = mx.random.normal((1, 1, config.hidden_size))
        actual = attention(x, cache=packed)
        with _oracle_appends(monkeypatch):
            expected = attention(x, cache=twin)
        mx.eval(actual, expected)
        assert mx.array_equal(actual, expected).item()
    assert len(calls) == 8
    assert type(packed) is language.QSAQuantizedKVCache
    _assert_same_singleton(packed, twin)


def test_packed_row_exact_verify_matches_float_and_rolls_back(monkeypatch):
    config, attention = _layer()
    (packed,) = _packed_rows(attention, config, (23,))
    twin = _float_twin(packed)
    monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: True)
    calls = _count(monkeypatch, "_row_exact_gathered_verify")
    x = mx.random.normal((1, 3, config.hidden_size))
    positions = mx.arange(23, 26)[None]
    actual = attention(
        x, mask="causal", cache=packed, position_ids=positions, target_verify=True
    )
    with _oracle_appends(monkeypatch):
        expected = attention(
            x, mask="causal", cache=twin, position_ids=positions, target_verify=True
        )
    mx.eval(actual, expected)
    assert len(calls) == 2
    assert mx.array_equal(actual, expected).item()
    assert packed.trim(2) == twin.trim(2) == 2
    _assert_same_singleton(packed, twin)


def test_unarmed_packed_singleton_verify_takes_the_gathered_arm(
    monkeypatch, dequantized_calls
):
    config, attention = _layer()
    (packed,) = _packed_rows(attention, config, (23,))
    twin = _float_twin(packed)
    # The float twin's sparse kernels and the packed portable gather round alike.
    monkeypatch.setattr(qsa_fast, "_nax_sparse_gqa_attention", _no_sparse_kernel)
    monkeypatch.setattr(qsa_fast, "_native_sparse_gqa_attention", _no_sparse_kernel)
    calls = _count(monkeypatch, "_gathered_text_prefill")
    x = mx.random.normal((1, 3, config.hidden_size))
    positions = mx.arange(23, 26)[None]
    actual = attention(
        x, mask="causal", cache=packed, position_ids=positions, target_verify=True
    )
    with _oracle_appends(monkeypatch):
        expected = attention(
            x, mask="causal", cache=twin, position_ids=positions, target_verify=True
        )
    mx.eval(actual, expected)
    assert len(calls) == 2
    assert not dequantized_calls
    assert mx.array_equal(actual, expected).item()
    assert packed.trim(2) == twin.trim(2) == 2
    _assert_same_singleton(packed, twin)


def test_packed_prefill_runs_on_a_dequantized_view(monkeypatch, dequantized_calls):
    config, attention = _layer()
    (packed,) = _packed_rows(attention, config, (23,))
    twin = _float_twin(packed)
    calls = _count(monkeypatch, "_dequantized_call")
    x = mx.random.normal((1, 5, config.hidden_size))
    actual = attention(x, mask="causal", cache=packed)
    # The chunk attends to its own rows unpacked; they are packed on commit.
    expected = attention(x, mask="causal", cache=twin)
    mx.eval(actual, expected)
    assert calls == ["_dequantized_call"]
    assert dequantized_calls == {"prefill": 1}
    assert mx.array_equal(actual, expected).item()
    assert type(packed) is language.QSAQuantizedKVCache
    keys, values = packed.dequantize_for_apc()
    for mine, theirs in ((keys, twin.state[0]), (values, twin.state[1])):
        assert mx.array_equal(mine[..., :23, :], theirs[..., :23, :]).item()
        assert mx.array_equal(
            mine[..., 23:, :], _fake_quant(theirs[..., 23:, :])
        ).item()
    assert packed.offset == twin.offset == 28
    assert mx.array_equal(packed.index_keys, twin.index_keys).item()
    assert packed._omlx_last_prefill_gathered == twin._omlx_last_prefill_gathered


def _rows_attention(original, kernel, calls, *args, **kwargs):
    """The batched rows kernel, or its refusal when ``kernel`` is False."""
    output = original(*args, **kwargs) if kernel else None
    calls.append(output is not None)
    return output


def _batch_pair(attention, config):
    rows = _packed_rows(attention, config, PREFIXES)
    twins = [_float_twin(row) for row in rows]
    return (
        language.BatchQSAQuantizedKVCache.merge(rows),
        language.BatchQSAKVCache.merge(twins),
    )


def _assert_same_batch(packed, twin):
    keys, values = packed.dequantize_for_apc()
    assert packed._idx == twin._idx
    assert packed.offset.tolist() == twin.offset.tolist()
    assert packed.left_padding.tolist() == twin.left_padding.tolist()
    assert mx.array_equal(keys, twin.keys[..., : twin._idx, :]).item()
    assert mx.array_equal(values, twin.values[..., : twin._idx, :]).item()
    assert mx.array_equal(packed.index_keys, twin.index_keys).item()


def _batch_step(attention, config, cache, x, target_verify):
    mask = language._create_qwen3_5_attention_mask(x, cache)
    out = attention(x, mask=mask, cache=cache, target_verify=target_verify)
    mx.eval(out)
    return out


@pytest.mark.parametrize("kernel", [True, False])
def test_packed_batch_gathers_and_matches_float(monkeypatch, dequantized_calls, kernel):
    config, attention = _layer()
    packed, twin = _batch_pair(attention, config)
    assert type(packed.kv_cache) is language.BatchQuantizedKVCache
    calls = _count(monkeypatch, "_gathered_batch")
    kernel_calls = []
    rows_attention = functools.partial(
        _rows_attention, language.batched_rows_attention, kernel, kernel_calls
    )
    monkeypatch.setattr(language, "batched_rows_attention", rows_attention)
    for length, target_verify in ((1, False), (1, False), (3, True), (1, False)):
        x = mx.random.normal((3, length, config.hidden_size))
        actual = _batch_step(attention, config, packed, x, target_verify)
        with _oracle_appends(monkeypatch):
            expected = _batch_step(attention, config, twin, x, target_verify)
        assert mx.array_equal(actual, expected).item()
        _assert_same_batch(packed, twin)
    assert len(calls) == 8
    assert kernel_calls == [kernel] * 8
    assert not dequantized_calls
    assert type(packed) is language.BatchQSAQuantizedKVCache


def test_packed_two_row_mtp_verify_takes_the_gathered_batch_arm(
    monkeypatch, dequantized_calls
):
    config, attention = _layer()
    rows = _packed_rows(attention, config, PREFIXES[:2])
    packed = language.BatchQSAQuantizedKVCache.merge(rows)
    twin = language.BatchQSAKVCache.merge([_float_twin(row) for row in rows])
    calls = _count(monkeypatch, "_gathered_batch")
    x = mx.random.normal((2, 3, config.hidden_size))
    actual = _batch_step(attention, config, packed, x, True)
    with _oracle_appends(monkeypatch):
        expected = _batch_step(attention, config, twin, x, True)
    assert calls == ["_gathered_batch"] * 2
    assert not dequantized_calls
    assert mx.array_equal(actual, expected).item()
    _assert_same_batch(packed, twin)


def test_packed_batch_below_the_crossover_runs_on_a_dequantized_view(monkeypatch):
    config, attention = _layer()
    rows = _packed_rows(attention, config, (5, 6))
    packed = language.BatchQSAQuantizedKVCache.merge(rows)
    twin = language.BatchQSAKVCache.merge([_float_twin(row) for row in rows])
    calls = _count(monkeypatch, "_dequantized_call")
    x = mx.random.normal((2, 1, config.hidden_size))
    actual = _batch_step(attention, config, packed, x, False)
    # The step attends to its own row unpacked; it is packed on commit.
    expected = _batch_step(attention, config, twin, x, False)
    assert calls == ["_dequantized_call"]
    assert mx.array_equal(actual, expected).item()
    keys, _ = packed.dequantize_for_apc()
    width = twin._idx
    assert packed._idx == width and packed.offset.tolist() == twin.offset.tolist()
    assert mx.array_equal(keys[..., : width - 1, :], twin.keys[..., : width - 1, :]).item()
    assert mx.array_equal(
        keys[..., width - 1 :, :], _fake_quant(twin.keys[..., width - 1 : width, :])
    ).item()


def test_packed_singleton_joins_extends_and_extracts_a_batch():
    config, attention = _layer()
    first, second = _packed_rows(attention, config, (23, 12))
    batch = first.to_batch([0])
    assert type(batch) is language.BatchQSAQuantizedKVCache
    batch.extend(second.to_batch([0]))
    assert batch.nbytes > 0
    for idx, row in enumerate((first, second)):
        extracted = batch.extract(idx)
        assert type(extracted) is language.QSAQuantizedKVCache
        assert extracted.offset == row.offset
        for a, b in zip(extracted.state, row.state):
            for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,)):
                assert mx.array_equal(x, y).item()
    # In-place extend cannot change type; the scheduler joins through merge.
    with pytest.raises(TypeError):
        batch.extend(language.QSAKVCache().to_batch([0]))


def _assert_packed_rows(batch, rows, packed_format):
    """``batch`` holds ``rows`` packed at ``packed_format``, in order."""
    group_size, bits = packed_format
    assert type(batch) is language.BatchQSAQuantizedKVCache
    assert batch._format == packed_format
    assert (batch.kv_cache.group_size, batch.kv_cache.bits) == packed_format
    for idx, row in enumerate(rows):
        if type(row) is language.QSAKVCache:
            row = row.to_quantized(group_size=group_size, bits=bits)
        expected, actual = row.dequantize_for_apc(), batch.extract(idx).dequantize_for_apc()
        for mine, theirs in zip(actual, expected):
            assert mx.array_equal(mine, theirs).item()


@pytest.mark.parametrize("group_size", [GROUP_SIZE, 32])
def test_float_and_packed_qsa_caches_join_packed(group_size):
    config, attention = _layer()
    first, second, third = _float_rows(attention, config, PREFIXES)
    packed = first.to_quantized(group_size=group_size, bits=BITS)
    packed_format = (group_size, BITS)
    # A float row rebuilt outside the post-prefill conversion joins packed.
    merged = _patched_merge_caches([[packed], [second]])[0]
    _assert_packed_rows(merged, (packed, second), packed_format)
    merged = _patched_merge_caches([[second], [packed]])[0]
    _assert_packed_rows(merged, (second, packed), packed_format)
    joined = _extend_cache_layer(packed.to_batch([0]), third)
    _assert_packed_rows(joined, (packed, third), packed_format)
    joined = _extend_cache_layer(third, packed)
    _assert_packed_rows(joined, (third, packed), packed_format)
    float_batch = language.BatchQSAKVCache.merge([second, third])
    joined = _extend_cache_layer(float_batch, packed)
    _assert_packed_rows(joined, (second, third, packed), packed_format)
    assert type(_patched_merge_caches([[second], [third]])[0]) is language.BatchQSAKVCache


def test_packed_batch_cache_stores_dense_and_restores_float():
    config, attention = _layer()
    batch = language.BatchQSAQuantizedKVCache.merge(
        _packed_rows(attention, config, PREFIXES[:2])
    )
    handler = CacheTypeRegistry.get_handler_for_object(batch)
    restored = handler.reconstruct_cache(handler.extract_state(batch))
    assert type(restored) is language.BatchQSAKVCache
    keys, values = batch.dequantize_for_apc()
    assert mx.array_equal(restored.keys[..., : restored._idx, :], keys).item()
    assert mx.array_equal(restored.values[..., : restored._idx, :], values).item()
    assert restored.left_padding.tolist() == batch.left_padding.tolist()
    assert mx.array_equal(restored.index_keys, batch.index_keys).item()


@pytest.fixture
def scheduler(mock_model, mock_tokenizer):
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler._turboquant_kv_bits = 8.0
    scheduler._turboquant_kv_scheme = "affine8"
    return scheduler


def _qwen4_layout(filled):
    config, attention = _layer()
    cache = language.QSAKVCache()
    if filled:
        mx.eval(attention(mx.ones((1, 7, config.hidden_size)), mask="causal", cache=cache))
    return [language.ArraysCache(size=2), cache]


@pytest.mark.parametrize("scheme", ["affine8", "affine4", "turboquant"])
def test_only_affine8_makes_qsa_layers_eligible(scheduler, scheme):
    scheduler._turboquant_kv_scheme = scheme
    assert scheduler._turboquant_eligible(_qwen4_layout(False)) is (scheme == "affine8")


def test_qsa_layers_pack_after_prefill_but_not_at_prefill_entry(scheduler):
    caches = _qwen4_layout(True)
    linear = caches[0]
    scheduler._apply_turboquant_kv_convert(caches, prefill_entry=True)
    assert type(caches[1]) is language.QSAKVCache
    scheduler._apply_turboquant_kv_convert(caches)
    assert caches[0] is linear
    assert type(caches[1]) is language.QSAQuantizedKVCache
    assert (caches[1].offset, caches[1].bits, caches[1].group_size) == (7, 8, 64)
    empty = _qwen4_layout(False)
    scheduler._apply_turboquant_kv_empty(empty)
    assert type(empty[1]) is language.QSAQuantizedKVCache and empty[1].empty()


def test_packed_qsa_kv_is_priced_at_its_packed_width():
    config = _config()
    layout = _qwen4_layout(False)
    dense = memory_monitor.estimate_qwen4_exp_kv_bytes_per_token(config, layout, 2)
    packed = memory_monitor.estimate_qwen4_exp_kv_bytes_per_token(
        config, layout, 2, kv_bits=8, kv_group_size=64
    )
    # One layer: 2 * 2 heads * 64 dims of K/V, 32 index dims, 3 int64 positions.
    assert dense == 2 * 2 * 64 * 2 + 32 * 2 + 24
    assert packed == 2 * 2 * 64 * (1 + 4 / 64) + 32 * 2 + 24
