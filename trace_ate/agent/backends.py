"""Sends requests to an OpenAI-compatible server, such as vLLM or a hosted service.

An API key, if the server needs one, is read from ``TRACE_ATE_API_KEY``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

import httpx
from openai import AsyncOpenAI

from .sampling import SamplingPreset
from .usage import TokenUsage

log = logging.getLogger(__name__)

PRIO_AGENT, PRIO_PREDICT = 0, 1
PRIO_NAMES = {PRIO_AGENT: "agent", PRIO_PREDICT: "predict"}   # roles in the token counts
_MAX_AGENT_BURST = 4


class AgentCompletionTimeout(RuntimeError):
    """An agent's request failed or was not answered in time."""


class _PriorityGate:
    """Limits the number of requests in progress.

    Agents wait for every reply before they can go on, so their requests go first. To keep
    predictions moving, at most ``_MAX_AGENT_BURST`` of them do so in a row.
    """

    def __init__(self, limit: int):
        if int(limit) < 1:
            raise ValueError("max_total_inflight must be >= 1")
        self._limit = int(limit)
        self._in_flight = 0
        self._q = {PRIO_AGENT: deque(), PRIO_PREDICT: deque()}
        self._agent_burst = 0

    @asynccontextmanager
    async def slot(self, priority: int = PRIO_PREDICT):
        """Wait for a free place and hold it while the request runs."""
        if priority not in self._q:
            raise ValueError(f"unknown request priority {priority!r}")
        if self._in_flight < self._limit:
            self._in_flight += 1
        else:
            fut = asyncio.get_running_loop().create_future()
            self._q[priority].append(fut)
            try:
                await fut
            except asyncio.CancelledError:
                if fut.done() and not fut.cancelled():
                    self._release()
                raise
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        """Give the freed place to the next request in line."""
        agents, predicts = self._q[PRIO_AGENT], self._q[PRIO_PREDICT]
        order = ((predicts, agents)
                 if predicts and self._agent_burst >= _MAX_AGENT_BURST
                 else (agents, predicts))
        for queue in order:
            while queue:
                fut = queue.popleft()
                if fut.cancelled():
                    continue
                self._agent_burst = (
                    self._agent_burst + 1
                    if queue is agents and bool(predicts) else 0
                )
                fut.set_result(None)
                return
        self._in_flight -= 1
        self._agent_burst = 0
        if self._in_flight < 0:
            raise RuntimeError("priority-gate slot released more than once")


class _LoopThread:
    """A background thread that carries out all requests."""

    def __init__(self, name: str = "llm-loop"):
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._close_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name=name, daemon=True)
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def submit(self, coro, timeout=None, cancel=None):
        """Run a coroutine in the background thread and wait for its result."""
        if self._closed or not self._thread.is_alive():
            coro.close()
            raise RuntimeError("LLM event loop is closed")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        start = time.monotonic()
        try:
            if cancel is None:
                return fut.result(timeout)
            while True:
                if cancel.is_set():
                    fut.cancel()
                    raise concurrent.futures.CancelledError(
                        "LLM batch cancelled after another learning unit failed")
                remaining = None
                if timeout is not None:
                    remaining = timeout - (time.monotonic() - start)
                    if remaining <= 0:
                        fut.cancel()
                        raise TimeoutError("LLM batch exceeded its deadline")
                try:
                    return fut.result(
                        min(0.1, remaining) if remaining is not None else 0.1)
                except concurrent.futures.TimeoutError:
                    continue
        except BaseException:
            fut.cancel()
            raise

    def close(self) -> None:
        """Stop the thread."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            if self._thread.is_alive():
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=30)
            if self._thread.is_alive():
                log.warning("LLM event loop did not stop in 30s")
                return
            if not self._loop.is_closed():
                self._loop.close()


class Backend:
    """What this package needs from an LLM. Subclass it to connect another provider.

    Select your class with ``ServerOptions(backend_factory="module:Class")``.
    ``experiments/demo/mock_llm.py`` is a small example.
    """

    usage: TokenUsage
    # An object with the method chat.completions.create of the OpenAI client.
    agent_client: object

    def run_batch(self, prompts: list[tuple[str, str]], *, max_tokens: int = 512,
                  json_mode: bool = True, sampling: SamplingPreset | None = None,
                  seeds: list[int | None] | None = None, cancel=None) -> list[str | None]:
        """Answer a list of ``(system, user)`` prompts, in order; None marks a failed one."""
        raise NotImplementedError

    def view(self) -> Backend:
        """The same backend with a separate token counter, for one run."""
        return self

    def shutdown(self) -> None:
        """Close all connections."""


class _AgentClient:
    """Looks like the OpenAI client, but sends its requests through the gateway."""

    def __init__(self, gateway: LLMGateway, meter: TokenUsage | None = None):
        self.chat = self.completions = self
        self._gateway, self._meter = gateway, meter

    def create(self, **kwargs):
        return self._gateway._run_agent_completion(kwargs, self._meter)


class _GatewayView(Backend):
    """A gateway with a token counter of its own."""

    def __init__(self, gateway: LLMGateway):
        self.gateway, self.usage = gateway, TokenUsage()
        self.agent_client = _AgentClient(gateway, self.usage)

    def run_batch(self, prompts, **kwargs):
        return self.gateway.run_batch(prompts, meter=self.usage, **kwargs)


class LLMGateway(Backend):
    """The connection to one server, shared by all threads.

    Predictions use :meth:`run_batch`. Agents use :attr:`agent_client`, which behaves like the
    OpenAI client. Together they never have more than ``max_total_inflight`` requests open.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        max_total_inflight: int = 16,
        request_timeout: float = 600.0,
        batch_timeout: float | None = None,
    ):
        if int(max_total_inflight) < 1:
            raise ValueError("max_total_inflight must be >= 1")
        if float(request_timeout) <= 0:
            raise ValueError("request_timeout must be > 0")
        self.base_url = base_url
        self.model = model
        self.max_total_inflight = int(max_total_inflight)
        self.request_timeout = float(request_timeout)
        self.batch_timeout = batch_timeout
        self.client = None
        self._http_client = None
        self.gate = None
        self._shutdown_lock = threading.Lock()
        self._shutdown = False
        self.usage = TokenUsage()
        self._loop = _LoopThread()
        self.agent_client = _AgentClient(self)
        try:
            self._loop.submit(self._init(), timeout=60)
        except BaseException:
            self.shutdown()
            raise

    async def _init(self) -> None:
        self._http_client = httpx.AsyncClient(trust_env=False)
        try:
            self.client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=os.environ.get("TRACE_ATE_API_KEY", "EMPTY"),
                max_retries=0,
                http_client=self._http_client,
            )
        except Exception:
            await self._http_client.aclose()
            raise
        self.gate = _PriorityGate(self.max_total_inflight)

    def view(self) -> Backend:
        return _GatewayView(self)

    async def _request_completion(self, kwargs: dict, *, priority: int, attempts: int = 2,
                                  meter: TokenUsage | None = None):
        """Send one request, and repeat it after an error while there is time left."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.request_timeout
        last_err: Exception | None = None
        n_attempts = max(1, int(attempts))
        for attempt in range(n_attempts):
            remaining = deadline - loop.time()
            if remaining <= 0 or (attempt and remaining < 5.0):
                break
            try:
                async with self.gate.slot(priority):
                    call = self.client.chat.completions.create(
                        **kwargs, timeout=max(1.0, remaining))
                    response = await asyncio.wait_for(call, timeout=remaining)
                    for usage in (self.usage, meter):
                        if usage is not None:
                            usage.add_response(response, role=PRIO_NAMES[priority])
                    return response, None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_err = exc
            remaining = deadline - loop.time()
            if attempt < n_attempts - 1 and remaining >= 5.0:
                await asyncio.sleep(min(2.0, max(0.0, remaining - 1.0)))
        if last_err is not None:
            log.warning("giving up after %d attempt(s) within %.0fs: %r", n_attempts,
                        self.request_timeout, last_err)
        return None, last_err

    def _run_agent_completion(self, kwargs: dict, meter: TokenUsage | None = None):
        """Send an agent's request and wait for the reply."""
        response, last_err = self._loop.submit(
            self._request_completion(dict(kwargs), priority=PRIO_AGENT, meter=meter),
            timeout=self.request_timeout + 1.0,
        )
        if response is None:
            # Keep the original error, which says why the server refused.
            raise AgentCompletionTimeout(
                "agent completion failed within the request deadline"
            ) from last_err
        return response

    async def chat_one(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 512,
        json_mode: bool = True,
        max_retries: int = 2,
        sampling: SamplingPreset | None = None,
        seed: int | None = None,
        meter: TokenUsage | None = None,
    ) -> str | None:
        """Answer one prompt; None if every attempt failed."""
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        kwargs.update({"temperature": 0.0} if sampling is None else sampling.as_create_kwargs())
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if seed is not None:
            kwargs["seed"] = int(seed)
        response, _ = await self._request_completion(
            kwargs, priority=PRIO_PREDICT, attempts=max_retries, meter=meter)
        if response is None:
            return None
        return response.choices[0].message.content

    async def chat_batch(
        self,
        prompts: list[tuple[str, str]],
        *,
        max_tokens: int = 512,
        json_mode: bool = True,
        sampling: SamplingPreset | None = None,
        seeds: list[int | None] | None = None,
        cancel=None,
        meter: TokenUsage | None = None,
    ) -> list[str | None]:
        """Answer many prompts at the same time, and return the replies in order."""
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(
                f"seeds ({len(seeds)}) must align with prompts ({len(prompts)})")

        async def one(idx: int, system: str, user: str):
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            return idx, await self.chat_one(
                system, user, max_tokens=max_tokens, json_mode=json_mode,
                sampling=sampling, seed=None if seeds is None else seeds[idx],
                meter=meter)

        tasks = [asyncio.create_task(one(i, s, u))
                 for i, (s, u) in enumerate(prompts)]
        results: list[str | None] = [None] * len(prompts)
        try:
            for fut in asyncio.as_completed(tasks):
                i, r = await fut
                results[i] = r
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return results

    def run_batch(self, prompts, *, timeout=None, cancel=None, **kwargs):
        return self._loop.submit(
            self.chat_batch(prompts, cancel=cancel, **kwargs),
            timeout=timeout if timeout is not None else self.batch_timeout,
            cancel=cancel,
        )

    async def _close(self) -> None:
        pending = [task for task in asyncio.all_tasks()
                   if task is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self.client is not None:
            await self.client.close()
        elif self._http_client is not None:
            await self._http_client.aclose()

    def shutdown(self) -> None:
        """Cancel open requests and close the connection. Calling it again does nothing."""
        with self._shutdown_lock:
            if self._shutdown:
                return
            self._shutdown = True
        try:
            if self._loop._thread.is_alive():
                self._loop.submit(self._close(), timeout=60)
        except BaseException as exc:
            log.warning("gateway shutdown failed: %r", exc)
        finally:
            self._loop.close()
