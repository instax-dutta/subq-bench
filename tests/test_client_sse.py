from __future__ import annotations

import json

import httpx
import pytest

from subq_bench.client import IncompleteStreamError, SubQAPIError, SubQClient


@pytest.mark.asyncio
async def test_chat_completions_sse_reasoning_and_done():
    sse_body = "\n".join(
        [
            'data: {"id":"chat_1","model":"subq-savant-1.4","choices":[{"index":0,"delta":{"reasoning":"Let me think. "}}]}',
            "",
            'data: {"id":"chat_1","model":"subq-savant-1.4","choices":[{"index":0,"delta":{"content":"391"},"finish_reason":"stop"}]}',
            "",
            'data: {"id":"chat_1","model":"subq-savant-1.4","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":15,"completion_tokens_details":{"reasoning_tokens":12}}}',
            "",
            "data: [DONE]",
            "",
        ]
    ).encode()

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
    )
    async with SubQClient(api_key="k", transport=transport, max_retries=0) as client:
        res = await client.chat_completion([{"role": "user", "content": "17*23"}], stream=True)

    assert res.answer_text == "391"
    assert res.reasoning_text == "Let me think. "
    assert res.usage.prompt_tokens == 120
    assert res.usage.reasoning_tokens == 12
    assert res.timing.stream_complete is True
    assert res.timing.ttft_reasoning_s is not None
    assert res.timing.ttft_answer_s is not None


@pytest.mark.asyncio
async def test_premature_stream_termination_raises():
    sse_body = (
        'data: {"id":"c1","choices":[{"index":0,"delta":{"reasoning":"half"}}]}\n\n'
    ).encode()
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
    )
    async with SubQClient(api_key="k", transport=transport, max_retries=0) as client:
        with pytest.raises(IncompleteStreamError):
            await client.chat_completion([{"role": "user", "content": "hi"}], stream=True)


@pytest.mark.asyncio
async def test_responses_api_sse_lifecycle():
    sse_body = "\n".join(
        [
            "event: response.created",
            'data: {"type":"response.created","response":{"id":"resp_99","model":"subq-savant-1.4"}}',
            "",
            "event: response.reasoning_text.delta",
            'data: {"type":"response.reasoning_text.delta","delta":"Checking..."}',
            "",
            "event: response.output_text.delta",
            'data: {"type":"response.output_text.delta","delta":"ORCHARD-742"}',
            "",
            "event: response.completed",
            'data: {"type":"response.completed","response":{"id":"resp_99","status":"completed","usage":{"input_tokens":50,"output_tokens":20,"output_tokens_details":{"reasoning_tokens":14}}}}',
            "",
        ]
    ).encode()

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
    )
    async with SubQClient(api_key="k", transport=transport, max_retries=0) as client:
        res = await client.responses_create("remember", stream=True)

    assert res.response_id == "resp_99"
    assert res.reasoning_text == "Checking..."
    assert res.answer_text == "ORCHARD-742"
    assert res.usage.prompt_tokens == 50
    assert res.usage.reasoning_tokens == 14


@pytest.mark.asyncio
async def test_structured_api_error_parsing():
    err_payload = json.dumps(
        {"detail": {"error_type": "unsupported_value", "message": "temperature must be 1"}}
    ).encode()
    transport = httpx.MockTransport(lambda req: httpx.Response(400, content=err_payload))
    async with SubQClient(api_key="k", transport=transport, max_retries=0) as client:
        with pytest.raises(SubQAPIError) as exc_info:
            await client.chat_completion([{"role": "user", "content": "hi"}], stream=False, temperature=0.2)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "unsupported_value"
