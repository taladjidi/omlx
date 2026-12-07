# SPDX-License-Identifier: Apache-2.0
import collections
import threading

from mlx_vlm.tools.parsers import qwen3_coder

from ...exceptions import InvalidRequestError
from ..ernie5_5.processing import TokenizedPrompt

# Characters of segment text kept; 6 agents of about 42K tokens
# (`native/admit/REPORT.md`) at an estimated 4 characters per token are about
# 1M characters, times 4 for margin; ids as a tuple of Python ints cost about
# 36 B per token, so the cache stays near 40 MB.
SEGMENT_CACHE_MAX_CHARS = 4_000_000


class SegmentIdsCache:
    def __init__(self, encode, max_chars):
        self.__wrapped__ = encode
        self.hits = 0
        self._max_chars = max_chars
        self._entries = collections.OrderedDict()
        self._chars = 0
        self._lock = threading.Lock()

    def __deepcopy__(self, memo):
        # Shared across copies, as the `functools.lru_cache` wrapper it replaced:
        # the engine deep-copies the tokenizer at start.
        return self

    def __call__(self, text, *args, **kwargs):
        key = (text, args, tuple(sorted(kwargs.items())))
        with self._lock:
            ids = self._entries.get(key)
            if ids is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return list(ids)
        ids = tuple(self.__wrapped__(text, *args, **kwargs))
        if len(text) <= self._max_chars:
            with self._lock:
                self._store(key, ids)
        return list(ids)

    def _store(self, key, ids):
        if key in self._entries:
            return
        self._entries[key] = ids
        self._chars += len(key[0])
        while self._chars > self._max_chars:
            old_key, _ = self._entries.popitem(last=False)
            self._chars -= len(old_key[0])


def install_segment_chat(processor) -> None:
    tokenizer = processor.tokenizer
    if hasattr(tokenizer, "tokenize_segment"):
        # A chat's ids are its segments' ids concatenated, each a function of
        # the segment alone, so a later turn re-encodes only its new segments.
        tokenizer.tokenize_segment = SegmentIdsCache(
            tokenizer.tokenize_segment, SEGMENT_CACHE_MAX_CHARS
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
