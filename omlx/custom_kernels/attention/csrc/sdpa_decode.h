// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <optional>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace omlx::attention {

// True when the decode SDPA kernels apply: Metal stream, 4-D fp32/fp16/bf16
// q/k/v, query length <= 8, supported head dims, GQA fan-out within limits.
bool sdpa_decode_supported(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    mx::StreamOrDevice s = {});

// Decode-mode scaled dot product attention (port of mlx#4294). Returns an
// array of shape (B, H, qL, v_head_dim). Optional mask (broadcastable to
// (B, H, qL, kL), bool or q's dtype) and attention sinks (per query head).
mx::array sdpa_decode(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    float scale,
    bool causal,
    const std::optional<mx::array>& mask = std::nullopt,
    const std::optional<mx::array>& sinks = std::nullopt,
    mx::StreamOrDevice s = {});

// Row b of q (T, H, 1, D) attends keys tokens[b, 0:lengths[b]] of the
// batch-one k/v (1, Hk, L, D), read in place, bit for bit as sdpa_decode on
// those rows gathered into (1, Hk, lengths[b], D): the same split-K kernels
// with the split that call would use. tokens is int32 (T, W), every entry
// read in [0, L) (the caller's selection guarantees it). Supported only when
// every length takes the split-K kernels with one split.
bool sdpa_decode_rows_supported(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& tokens,
    const std::vector<int>& lengths,
    mx::StreamOrDevice s = {});

mx::array sdpa_decode_rows(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v,
    const mx::array& tokens,
    float scale,
    const std::vector<int>& lengths,
    mx::StreamOrDevice s = {});

} // namespace omlx::attention
