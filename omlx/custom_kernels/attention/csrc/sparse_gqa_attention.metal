// SPDX-License-Identifier: Apache-2.0

// Include order is load-bearing: Steel's attention header provides Limits
// used by the specialized Qwen kernel.
// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"
#include "steel_sparse_gqa_attention.h"
// clang-format on

#define instantiate_qwen4_sparse_gqa(tname, dtype, bk, dc, gqa, hp)           \
  instantiate_kernel("qwen4_qsa_sparse_gqa_" #tname "_bk" #bk "_dc" #dc        \
                     "_gqa" #gqa "_hp" #hp "_d256_wm2",                        \
                     qwen4_qsa_sparse_gqa_attention, dtype, bk, dc, gqa, hp,   \
                     256, 2, uint, float)

#define instantiate_qwen4_sparse_gqa_tiles(tname, dtype, gqa, hp)              \
  instantiate_qwen4_sparse_gqa(tname, dtype, 64, 32, gqa, hp);                 \
  instantiate_qwen4_sparse_gqa(tname, dtype, 128, 32, gqa, hp);                \
  instantiate_qwen4_sparse_gqa(tname, dtype, 256, 32, gqa, hp);                \
  instantiate_qwen4_sparse_gqa(tname, dtype, 64, 64, gqa, hp);                 \
  instantiate_qwen4_sparse_gqa(tname, dtype, 128, 64, gqa, hp)

instantiate_qwen4_sparse_gqa_tiles(float16, half, 8, 8);
instantiate_qwen4_sparse_gqa_tiles(bfloat16, bfloat16_t, 8, 8);
instantiate_qwen4_sparse_gqa_tiles(float16, half, 12, 16);
instantiate_qwen4_sparse_gqa_tiles(bfloat16, bfloat16_t, 12, 16);
