"""Async HTTP/SSE client for SubQ API with high-precision timing and error tracking."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from subq_bench.pricing import UsageBreakdown


class SubQAPIError(RuntimeError):
    """Structured API error returned by SubQ endpoints."""

    def __init__(
        self,
        status_code: int,
        error_type: str,
        message: str,
        raw: Any = None,
        retry_after_s: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.raw = raw
        self.retry_after_s = retry_after_s
        super().__init__(f"HTTP {status_code} ({error_type}): {message}")


class IncompleteStreamError(RuntimeError):
    """Raised when an SSE stream terminates before [DONE] or response.completed."""


@dataclass
class TimingMetrics:
    """Detailed latency and throughput measurements for a single request."""

    ttft_any_s: float | None = None
    ttft_reasoning_s: float | None = None
    ttft_answer_s: float | None = None
    headers_s: float | None = None
    total_s: float = 0.0
    reasoning_chunks: int = 0
    answer_chunks: int = 0
    stream_complete: bool = True

    def generation_window_s(self) -> float | None:
        """Elapsed time from first generated token to stream end."""
        if self.ttft_any_s is None or self.total_s <= self.ttft_any_s:
            return None
        return self.total_s - self.ttft_any_s

    def tps_completion(self, usage: UsageBreakdown) -> float | None:
        """Output tokens/s over active streamed window (returns None for single-chunk flushes)."""
        window = self.generation_window_s()
        if not window or window < 0.05 or (self.answer_chunks + self.reasoning_chunks) < 3:
            return None
        if usage.completion_tokens <= 0:
            return None
        return usage.completion_tokens / window

    def tps_end_to_end(self, usage: UsageBreakdown) -> float | None:
        if self.total_s <= 0 or usage.completion_tokens <= 0:
            return None
        return usage.completion_tokens / self.total_s

    def tps_answer_only(self, usage: UsageBreakdown) -> float | None:
        if self.ttft_answer_s is None or self.answer_chunks < 2:
            return None
        window = self.total_s - self.ttft_answer_s
        if window < 0.05:
            return None
        ans_tokens = usage.answer_tokens
        if ans_tokens <= 0:
            return None
        return ans_tokens / window


@dataclass
class CompletionResult:
    """Normalized result from either /v1/chat/completions or /v1/responses."""

    endpoint: str
    model: str
    answer_text: str
    reasoning_text: str
    usage: UsageBreakdown
    timing: TimingMetrics
    finish_reason: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    response_id: str | None = None
    raw_final: dict[str, Any] = field(default_factory=dict)


def _parse_api_error(
    status_code: int, body_bytes: bytes, headers: httpx.Headers | None = None
) -> SubQAPIError:
    retry_after_s: float | None = None
    if headers is not None:
        ra = headers.get("retry-after")
        if ra:
            try:
                retry_after_s = float(ra)
            except ValueError:
                retry_after_s = None
    text = body_bytes.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return SubQAPIError(status_code, "http_error", text[:500], retry_after_s=retry_after_s)

    if isinstance(data, dict):
        if "detail" in data and isinstance(data["detail"], dict):
            d = data["detail"]
            return SubQAPIError(
                status_code,
                str(d.get("error_type") or d.get("type") or "api_error"),
                str(d.get("message") or text[:500]),
                raw=data,
                retry_after_s=retry_after_s,
            )
        if "error" in data and isinstance(data["error"], dict):
            e = data["error"]
            return SubQAPIError(
                status_code,
                str(e.get("type") or e.get("code") or "api_error"),
                str(e.get("message") or text[:500]),
                raw=data,
                retry_after_s=retry_after_s,
            )
    return SubQAPIError(status_code, "api_error", text[:500], raw=data, retry_after_s=retry_after_s)


class SubQClient:
    """Async streaming & non-streaming client for SubQ Savant."""

    # SubQ default limit for savant-1.4 is 10 concurrent requests and 5M concurrent input tokens.
    RETRYABLE_STATUSES = {429, 503, 529}

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_concurrency: int = 4,
        max_retries: int = 5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("SUBQ_API_KEY", "")
        self.base_url = (base_url or os.environ.get("SUBQ_BASE_URL") or "https://api.subq.ai/v1").rstrip("/")
        self.model = model or os.environ.get("SUBQ_MODEL") or "subq-savant-1.4"
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        # Large 4M-token payloads (~16MB JSON) need generous write + prefill read timeouts.
        timeout = httpx.Timeout(connect=30.0, write=180.0, read=360.0, pool=30.0)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> SubQClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def list_models(self) -> dict[str, Any]:
        resp = await self._client.get("/models", headers=self._headers())
        if resp.status_code >= 400:
            raise _parse_api_error(resp.status_code, resp.content, resp.headers)
        return resp.json()

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        stream: bool = True,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        include_usage_in_stream: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Call POST /v1/chat/completions with optional SSE streaming and retries."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        if stream and include_usage_in_stream:
            payload["stream_options"] = {"include_usage": True}
        if extra_body:
            payload.update(extra_body)

        return await self._execute_with_retry(
            lambda: self._do_chat_completion(payload, stream=stream)
        )

    async def responses_create(
        self,
        input_data: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        instructions: str | None = None,
        stream: bool = True,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
        previous_response_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        text_format: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Call POST /v1/responses with SSE lifecycle tracking."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "input": input_data,
            "stream": stream,
        }
        if instructions is not None:
            payload["instructions"] = instructions
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if previous_response_id is not None:
            payload["previous_response_id"] = previous_response_id
        if tools is not None:
            payload["tools"] = tools
        if text_format is not None:
            payload["text"] = {"format": text_format}

        return await self._execute_with_retry(
            lambda: self._do_responses_create(payload, stream=stream)
        )

    async def _execute_with_retry(self, fn: Any) -> CompletionResult:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._semaphore:
                    return await fn()
            except SubQAPIError as exc:
                last_err = exc
                if exc.status_code not in self.RETRYABLE_STATUSES or attempt >= self.max_retries:
                    raise
                # SubQ enforces a 5M input TPM sliding window; 429 may require ~30-62s cooldown.
                if exc.retry_after_s is not None:
                    delay = max(1.0, exc.retry_after_s) + random.uniform(0.2, 1.0)
                elif exc.status_code == 429:
                    delay = min(65.0, 15.0 * (attempt + 1)) + random.uniform(0.2, 1.5)
                else:
                    delay = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
                await asyncio.sleep(delay)
                continue
            except (httpx.TransportError, IncompleteStreamError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise
                delay = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
                await asyncio.sleep(delay)
        assert last_err is not None
        raise last_err

    async def _do_chat_completion(self, payload: dict[str, Any], *, stream: bool) -> CompletionResult:
        t0 = time.perf_counter()
        if not stream:
            resp = await self._client.post("/chat/completions", headers=self._headers(), json=payload)
            t_end = time.perf_counter()
            if resp.status_code >= 400:
                raise _parse_api_error(resp.status_code, resp.content)
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = UsageBreakdown.from_api_usage(data.get("usage"))
            return CompletionResult(
                endpoint="/v1/chat/completions",
                model=str(data.get("model") or payload["model"]),
                answer_text=msg.get("content") or "",
                reasoning_text=msg.get("reasoning") or msg.get("reasoning_content") or "",
                usage=usage,
                timing=TimingMetrics(total_s=t_end - t0, stream_complete=True),
                finish_reason=choice.get("finish_reason"),
                tool_calls=msg.get("tool_calls") or [],
                response_id=data.get("id"),
                raw_final=data,
            )

        timing = TimingMetrics(stream_complete=False)
        answer_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_map: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage_raw: dict[str, Any] | None = None
        resp_model = str(payload["model"])
        resp_id: str | None = None
        last_chunk: dict[str, Any] = {}

        async with self._client.stream(
            "POST", "/chat/completions", headers=self._headers(), json=payload
        ) as resp:
            timing.headers_s = time.perf_counter() - t0
            if resp.status_code >= 400:
                body = await resp.aread()
                raise _parse_api_error(resp.status_code, body, resp.headers)

            async for line in resp.aiter_lines():
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if raw_data == "[DONE]":
                    timing.stream_complete = True
                    break
                try:
                    chunk = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue

                now = time.perf_counter() - t0
                last_chunk = chunk
                if chunk.get("id"):
                    resp_id = chunk["id"]
                if chunk.get("model"):
                    resp_model = chunk["model"]
                if chunk.get("usage"):
                    usage_raw = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}

                r_delta = delta.get("reasoning") or delta.get("reasoning_content")
                if r_delta:
                    timing.reasoning_chunks += 1
                    if timing.ttft_reasoning_s is None:
                        timing.ttft_reasoning_s = now
                    if timing.ttft_any_s is None:
                        timing.ttft_any_s = now
                    reasoning_parts.append(r_delta)

                c_delta = delta.get("content")
                if c_delta:
                    timing.answer_chunks += 1
                    if timing.ttft_answer_s is None:
                        timing.ttft_answer_s = now
                    if timing.ttft_any_s is None:
                        timing.ttft_any_s = now
                    answer_parts.append(c_delta)

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tool_call_map.setdefault(
                        idx,
                        {
                            "id": tc.get("id", ""),
                            "type": tc.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
                    if timing.ttft_any_s is None:
                        timing.ttft_any_s = now

        timing.total_s = time.perf_counter() - t0
        if not timing.stream_complete:
            raise IncompleteStreamError(
                "Chat Completions SSE stream closed before receiving 'data: [DONE]'."
            )

        return CompletionResult(
            endpoint="/v1/chat/completions",
            model=resp_model,
            answer_text="".join(answer_parts),
            reasoning_text="".join(reasoning_parts),
            usage=UsageBreakdown.from_api_usage(usage_raw),
            timing=timing,
            finish_reason=finish_reason,
            tool_calls=[tool_call_map[k] for k in sorted(tool_call_map)],
            response_id=resp_id,
            raw_final=last_chunk,
        )

    async def _do_responses_create(self, payload: dict[str, Any], *, stream: bool) -> CompletionResult:
        t0 = time.perf_counter()
        if not stream:
            resp = await self._client.post("/responses", headers=self._headers(), json=payload)
            t_end = time.perf_counter()
            if resp.status_code >= 400:
                raise _parse_api_error(resp.status_code, resp.content)
            data = resp.json()
            answer_parts, reasoning_parts, tool_calls = _extract_responses_output(data)
            return CompletionResult(
                endpoint="/v1/responses",
                model=str(data.get("model") or payload["model"]),
                answer_text="".join(answer_parts),
                reasoning_text="".join(reasoning_parts),
                usage=UsageBreakdown.from_api_usage(data.get("usage")),
                timing=TimingMetrics(total_s=t_end - t0, stream_complete=True),
                finish_reason=data.get("status"),
                tool_calls=tool_calls,
                response_id=data.get("id"),
                raw_final=data,
            )

        timing = TimingMetrics(stream_complete=False)
        answer_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        usage_raw: dict[str, Any] | None = None
        resp_model = str(payload["model"])
        resp_id: str | None = None
        status: str | None = None
        current_event: str | None = None
        final_obj: dict[str, Any] = {}

        async with self._client.stream(
            "POST", "/responses", headers=self._headers(), json=payload
        ) as resp:
            timing.headers_s = time.perf_counter() - t0
            if resp.status_code >= 400:
                body = await resp.aread()
                raise _parse_api_error(resp.status_code, body, resp.headers)

            async for line in resp.aiter_lines():
                if not line:
                    current_event = None
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if raw_data == "[DONE]":
                    timing.stream_complete = True
                    break
                try:
                    evt = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue

                now = time.perf_counter() - t0
                etype = evt.get("type") or current_event or ""

                if etype in ("response.created", "response.in_progress"):
                    r_obj = evt.get("response") or {}
                    resp_id = r_obj.get("id") or resp_id
                    resp_model = r_obj.get("model") or resp_model

                elif "reasoning" in etype and etype.endswith(".delta"):
                    delta = evt.get("delta") or ""
                    if delta:
                        timing.reasoning_chunks += 1
                        if timing.ttft_reasoning_s is None:
                            timing.ttft_reasoning_s = now
                        if timing.ttft_any_s is None:
                            timing.ttft_any_s = now
                        reasoning_parts.append(delta)

                elif etype == "response.output_text.delta":
                    delta = evt.get("delta") or ""
                    if delta:
                        timing.answer_chunks += 1
                        if timing.ttft_answer_s is None:
                            timing.ttft_answer_s = now
                        if timing.ttft_any_s is None:
                            timing.ttft_any_s = now
                        answer_parts.append(delta)

                elif etype == "response.function_call_arguments.done":
                    tool_calls.append(
                        {
                            "call_id": evt.get("call_id") or evt.get("item_id"),
                            "name": evt.get("name"),
                            "arguments": evt.get("arguments", ""),
                        }
                    )

                elif etype == "response.completed":
                    timing.stream_complete = True
                    r_obj = evt.get("response") or {}
                    final_obj = r_obj
                    resp_id = r_obj.get("id") or resp_id
                    resp_model = r_obj.get("model") or resp_model
                    status = r_obj.get("status")
                    usage_raw = r_obj.get("usage")
                    if not answer_parts and not reasoning_parts:
                        a_fb, r_fb, tc_fb = _extract_responses_output(r_obj)
                        answer_parts.extend(a_fb)
                        reasoning_parts.extend(r_fb)
                        if tc_fb and not tool_calls:
                            tool_calls.extend(tc_fb)
                    break

        timing.total_s = time.perf_counter() - t0
        if not timing.stream_complete:
            raise IncompleteStreamError(
                "Responses API SSE stream closed before receiving 'response.completed'."
            )

        return CompletionResult(
            endpoint="/v1/responses",
            model=resp_model,
            answer_text="".join(answer_parts),
            reasoning_text="".join(reasoning_parts),
            usage=UsageBreakdown.from_api_usage(usage_raw),
            timing=timing,
            finish_reason=status,
            tool_calls=tool_calls,
            response_id=resp_id,
            raw_final=final_obj,
        )


def _extract_responses_output(data: dict[str, Any]) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    answer_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in data.get("output") or []:
        itype = item.get("type")
        if itype == "reasoning":
            for s in item.get("summary") or []:
                if s.get("text"):
                    reasoning_parts.append(s["text"])
            for c in item.get("content") or []:
                if c.get("text"):
                    reasoning_parts.append(c["text"])
        elif itype == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    answer_parts.append(c["text"])
        elif itype == "function_call":
            tool_calls.append(
                {
                    "call_id": item.get("call_id") or item.get("id"),
                    "name": item.get("name"),
                    "arguments": item.get("arguments", ""),
                }
            )
    return answer_parts, reasoning_parts, tool_calls
