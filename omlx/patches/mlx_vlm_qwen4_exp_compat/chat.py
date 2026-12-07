# SPDX-License-Identifier: Apache-2.0
import functools

from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt

# Distinct segments kept: an opencode chat renders about 12 per message plus
# about 50 for its system prompt and tools (captured body-3: 53 for 4 messages),
# so this holds 6 agents of about 100 messages each.
SEGMENT_IDS_CACHE_SIZE = 8192


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    if hasattr(tokenizer, "tokenize_segment"):
        # A chat's ids are its segments' ids concatenated, each a function of
        # the segment alone, so a later turn re-encodes only its new segments.
        # The encoder only reads the lists it gets back.
        tokenizer.tokenize_segment = functools.lru_cache(SEGMENT_IDS_CACHE_SIZE)(
            tokenizer.tokenize_segment
        )
    render = tokenizer.apply_chat_template

    def apply_chat_template(
        messages, tokenize=False, continue_final_message=False, **kwargs
    ):
        if continue_final_message:
            raise InvalidRequestError(
                "This model cannot continue a partial assistant message.",
                field="messages",
            )
        token_ids = render(messages, tokenize=True, return_dict=False, **kwargs)
        if tokenize:
            return token_ids
        return TokenizedPrompt(render(messages, tokenize=False, **kwargs), token_ids)

    processor.apply_chat_template = apply_chat_template
    tokenizer.has_tool_calling = True
    tokenizer.tool_call_start = qwen3_coder.tool_call_start
    tokenizer.tool_call_end = qwen3_coder.tool_call_end
    tokenizer.tool_parser = qwen3_coder.parse_tool_call
