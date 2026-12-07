# SPDX-License-Identifier: Apache-2.0
"""Text-only VLM chats generate from the prompt prepared for the request checks.

The ids ``prepare_chat_prompt`` returns, from segment ids cached by earlier
requests, must equal those the media path (``_process_chat_messages``) builds
for the same request with uncached segment ids, on real captured
chat-completion bodies and the real Qwen4 processor. Set
``OMLX_QWEN4_CHAT_MODEL_PATH`` to the checkpoint and
``OMLX_QWEN4_CHAT_BODIES_DIR`` to a directory of request bodies (``*.json``).
"""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.slow

_MODEL_ENV = "OMLX_QWEN4_CHAT_MODEL_PATH"
_BODIES_ENV = "OMLX_QWEN4_CHAT_BODIES_DIR"


def _env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"Set {name} to run this real-model test.")
    return Path(value)


@pytest.fixture(scope="module")
def engine():
    from mlx_vlm.utils import load_processor

    from omlx.engine.vlm import VLMBatchedEngine, _patch_video_processor_bug
    from omlx.patches.mlx_vlm_qwen4_exp_compat.chat import install_segment_chat
    from omlx.utils.prefix_tokens import prefix_token_cache_for

    model_path = _env_path(_MODEL_ENV)
    _patch_video_processor_bug()
    processor = load_processor(model_path, True, trust_remote_code=True)
    install_segment_chat(processor)
    engine = VLMBatchedEngine(model_name=str(model_path))
    engine._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe"))
    engine._processor = processor
    engine._tokenizer = copy.deepcopy(processor.tokenizer)
    engine._prefix_tokens = prefix_token_cache_for(engine._tokenizer)
    engine._loaded = True
    return engine


def _request_messages(engine, body):
    """Messages and tools as the chat-completions route hands them over."""
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.api.tool_calling import convert_tools_for_template
    from omlx.api.utils import (
        extract_multimodal_content,
        prepare_system_messages_for_template,
        uses_native_reasoning_content,
    )

    request = ChatCompletionRequest(**body)
    native = uses_native_reasoning_content(
        None,
        config_model_type="qwen4_moe",
        engine_model_type="qwen4_moe",
        preserve_thinking_default=None,
    )
    messages = extract_multimodal_content(
        request.messages,
        None,
        engine.tokenizer,
        native_reasoning_content=native,
        consolidate_system_messages=False,
    )
    tools = convert_tools_for_template(request.tools) if request.tools else None
    messages = prepare_system_messages_for_template(
        messages,
        engine.tokenizer,
        tools=tools,
        chat_template_kwargs=None,
        is_partial=False,
        unsupported_mid_system_policy="user_note_safe",
    )
    return messages, tools


@pytest.mark.parametrize(
    "chat_template_kwargs",
    [None, {"reasoning_effort": "high"}, {"enable_thinking": False}],
)
def test_prepared_ids_equal_media_path_ids(engine, chat_template_kwargs):
    bodies = sorted(_env_path(_BODIES_ENV).glob("*.json"))
    assert bodies
    for path in bodies:
        messages, tools = _request_messages(engine, json.loads(path.read_text()))
        _, prepared = engine.prepare_chat_prompt(
            copy.deepcopy(messages),
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=False,
        )
        tokenizer = engine._processor.tokenizer
        cached = tokenizer.tokenize_segment
        tokenizer.tokenize_segment = cached.__wrapped__
        try:
            media_path = engine._process_chat_messages(
                copy.deepcopy(messages),
                tools,
                {"chat_template_kwargs": chat_template_kwargs, "is_partial": False},
            )[0]
        finally:
            tokenizer.tokenize_segment = cached
        assert list(prepared) == list(media_path), path.name
    assert engine._processor.tokenizer.tokenize_segment.cache_info().hits
