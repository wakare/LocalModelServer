from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field

from local_model_service.config import ServiceSettings
from local_model_service.runtime import LocalModelServerError, ManagedRuntime, RecoveryBackoff


class ServiceError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 503) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class RequestJob:
    payload: dict
    priority: int
    sequence: int
    deadline: float
    expected_identity: str = ""
    stream: Callable[[bytes | None, str, str], None] | None = None
    submitted: float = field(default_factory=time.monotonic)
    started: float | None = None
    usage: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: Exception | None = None
    identity: str = ""
    effective_model: str = ""
    connection: http.client.HTTPConnection | None = None
    upstream_socket: socket.socket | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    runtime: ManagedRuntime | None = None  # set by the broker: the model this request asked for
    warm: bool = False  # keep_alive(load=True): only load the backend, send nothing to it

    def cancel(self) -> None:
        self.cancelled.set()
        with self.lock:
            if self.upstream_socket:
                with suppress(OSError):
                    self.upstream_socket.shutdown(socket.SHUT_RDWR)


def _structured_output_failed(body: str) -> bool:
    """Strata's answer when the model's reply did not pass the response_format check."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return False
    return isinstance(error, dict) and "structured_output_failed" in (
        error.get("code"),
        error.get("type"),
    )


def _usage(chunk: dict) -> dict | None:
    """Token counts from an OpenAI usage block, or llama.cpp timings as a fallback."""
    usage = chunk.get("usage")
    if isinstance(usage, dict) and "prompt_tokens" in usage:
        return usage
    timings = chunk.get("timings")
    if isinstance(timings, dict) and "prompt_n" in timings:
        return {
            "prompt_tokens": timings.get("prompt_n"),
            "completion_tokens": timings.get("predicted_n"),
        }
    return None


MAX_KEEP_ALIVE_SECONDS = 4 * 3600


class RequestBroker:
    """One event-driven worker, a bounded queue, and no inference while idle.

    `runtime` is the default model; `extras` are served when a request names them. The GPU holds
    one model, so running a request for another one unloads the current one first."""

    def __init__(
        self,
        config: ServiceSettings,
        runtime: ManagedRuntime,
        extras: Sequence[ManagedRuntime] = (),
    ) -> None:
        self.config = config
        self.runtime = runtime
        self.extras = list(extras)
        self._condition = threading.Condition()
        self._pending: list[RequestJob] = []
        self._active: RequestJob | None = None
        self._sequence = 0
        self._closing = False
        self._accepting = True
        self._last_completed = time.monotonic()
        # keep_alive(): the backend stays loaded until then even when idle (a game being played)
        self._hold_until = 0.0
        self._thread = threading.Thread(target=self._run, name="inference-queue", daemon=True)
        self._thread.start()

    def _loaded(self) -> ManagedRuntime | None:
        return next((r for r in (self.runtime, *self.extras) if r.process is not None), None)

    def _stop_backends(self, keep: ManagedRuntime | None = None) -> None:
        for runtime in (self.runtime, *self.extras):
            if runtime is not keep and (runtime.process is not None or runtime is self.runtime):
                runtime.stop()

    def _runtime_for(self, model: object) -> ManagedRuntime | None:
        if model in {self.config.model.model, self.runtime.effective_alias}:
            return self.runtime
        for runtime in self.extras:
            if model in {runtime.config.model.model, runtime.effective_alias}:
                return runtime
        return None

    def submit(
        self,
        payload: dict,
        *,
        priority: int = 0,
        expected_identity: str = "",
        stream: Callable | None = None,
    ) -> RequestJob:
        with self._condition:
            if self._closing or not self._accepting:
                raise ServiceError("SERVICE_STOPPING", "服务正在停止")
            runtime = self._runtime_for(payload.get("model"))
            if runtime is None:
                raise ServiceError("MODEL_NOT_FOUND", "请求模型不属于当前服务配置", 404)
            retained = []
            for pending in self._pending:
                if pending.cancelled.is_set() or time.monotonic() >= pending.deadline:
                    pending.error = ServiceError("REQUEST_EXPIRED", "请求已取消或排队超时", 504)
                    pending.done.set()
                else:
                    retained.append(pending)
            self._pending = retained
            if len(self._pending) >= self.config.queue_capacity:
                raise ServiceError("QUEUE_FULL", "模型请求队列已满", 429)
            self._sequence += 1
            job = RequestJob(
                payload,
                max(-10, min(10, priority)),
                self._sequence,
                time.monotonic() + self.config.request_timeout_seconds,
                expected_identity=expected_identity,
                stream=stream,
                runtime=runtime,
            )
            self._pending.append(job)
            self._condition.notify()
            return job

    def status(self) -> dict:
        with self._condition:
            return {
                "queued": len(self._pending),
                "active": self._active is not None,
                "accepting_requests": self._accepting and not self._closing,
                "queue_capacity": self.config.queue_capacity,
                "idle_seconds": self.config.idle_seconds,
                "idle_unload_in_seconds": max(0, round(self._idle_remaining(), 2))
                if self._loaded() and self._active is None
                else None,
                "keep_alive_in_seconds": max(0, round(self._hold_until - time.monotonic(), 2)),
            }

    def _idle_remaining(self) -> float:
        now = time.monotonic()
        return max(self.config.idle_seconds - (now - self._last_completed), self._hold_until - now)

    def keep_alive(self, seconds: float, load: bool = False) -> dict:
        """Keep the backend loaded for `seconds` from now (0 ends the hold; each call replaces
        the last). With load, a sleeping backend starts loading now, ahead of the first request."""
        seconds = max(0.0, min(float(seconds), MAX_KEEP_ALIVE_SECONDS))
        with self._condition:
            if self._closing or not self._accepting:
                raise ServiceError("SERVICE_STOPPING", "服务正在停止")
            now = time.monotonic()
            self._hold_until = now + seconds if seconds else 0.0
            loading = False
            if load and self._loaded() is None and self._active is None and not self._pending:
                self._sequence += 1
                job = RequestJob(
                    {},
                    -10,
                    self._sequence,
                    now + self.config.model.startup_timeout_seconds,
                    runtime=self.runtime,
                    warm=True,
                )
                self._pending.append(job)
                loading = True
            self._condition.notify_all()
        logging.info("Keep-alive: %d s%s", seconds, ", loading the backend" if loading else "")
        return {**self.status(), "loading": loading}

    def sleep(self) -> dict:
        """Unload the backend now and end any keep-alive hold, for a caller that needs the GPU for
        something else (朝凪's 4090 experiment mode, 2026-12-08). Refused while a request runs or
        waits; the next request loads the model again."""
        with self._condition:
            if self._closing or not self._accepting:
                raise ServiceError("SERVICE_STOPPING", "服务正在停止")
            if self._active or self._pending:
                raise ServiceError(
                    "SERVICE_BUSY", "还有请求正在执行或排队，请完成后再释放模型", 409
                )
            self._hold_until = 0.0
            self._stop_backends()
            self._condition.notify_all()
        logging.info("Backend unloaded on request (sleep)")
        return self.status()

    def freeze_if_idle(self) -> None:
        with self._condition:
            if self._active or self._pending:
                raise ServiceError("SERVICE_BUSY", "还有请求正在执行或排队，请完成后再操作", 409)
            if not self._accepting or self._closing:
                raise ServiceError("SERVICE_STOPPING", "服务正在停止或重启", 409)
            self._accepting = False

    def resume_admission(self) -> None:
        with self._condition:
            if not self._closing:
                self._accepting = True

    def describe(self) -> dict:
        with self._condition:
            # Identity and descriptor stay those of the default model; the process facts are those
            # of whichever model holds the GPU (callers read "sleeping" as "the GPU is free").
            described = self.runtime.describe()
            loaded = self._loaded()
            if loaded is not None and loaded is not self.runtime:
                other = loaded.describe()
                described.update({key: other[key] for key in ("state", "pid")})
            return {
                **described,
                "loaded_model": loaded.effective_alias if loaded else None,
                "extra_models": [runtime.effective_alias for runtime in self.extras],
                **self.status(),
            }

    def describe_extras(self) -> list[dict]:
        with self._condition:
            return [runtime.describe() for runtime in self.extras]

    def replace_runtime(
        self,
        config: ServiceSettings,
        runtime: ManagedRuntime,
        persist: Callable[[], None],
        extras: Sequence[ManagedRuntime] = (),
    ) -> None:
        with self._condition:
            if self._accepting or self._closing or self._active or self._pending:
                raise ServiceError("SERVICE_BUSY", "模型切换需要暂停接收请求且队列为空", 409)
            self._stop_backends()
            # If persistence fails, the original unloaded model remains usable.
            persist()
            self.config, self.runtime, self.extras = config, runtime, list(extras)
            self._last_completed = time.monotonic()
            self._condition.notify_all()
            logging.info("Model selected: %s; backend remains unloaded", config.model.model)

    def unload_if_idle(self) -> None:
        with self._condition:
            if self._active or self._pending:
                raise ServiceError(
                    "SERVICE_BUSY", "还有请求正在执行或排队，请完成后再释放模型", 409
                )
            self._stop_backends()
            self._condition.notify_all()
            logging.info("Backend unloaded by dashboard")

    def close(self) -> None:
        with self._condition:
            self._closing = True
            for job in self._pending:
                job.cancel()
                job.error = ServiceError("SERVICE_STOPPING", "服务正在停止")
                job.done.set()
            self._pending.clear()
            if self._active:
                self._active.cancel()
            self._condition.notify_all()
        self._thread.join(timeout=12)
        if self._thread.is_alive():
            raise RuntimeError("推理工作线程未能停止")

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    while not self._pending and not self._closing:
                        if self._loaded() is None:
                            self._condition.wait()
                        else:
                            remaining = self._idle_remaining()
                            if remaining <= 0:
                                self._stop_backends()
                                logging.info("Idle timeout: backend unloaded")
                            else:
                                self._condition.wait(remaining)
                    if self._closing:
                        return
                    now = time.monotonic()
                    # Aging lets background jobs eventually outrank new interactive jobs. Among
                    # equals the loaded model goes first, so mixed traffic swaps less often.
                    loaded = self._loaded()
                    job = min(
                        self._pending,
                        key=lambda j: (
                            -j.priority - int((now - j.submitted) / 5),
                            loaded is not None and j.runtime is not loaded,
                            j.sequence,
                        ),
                    )
                    self._pending.remove(job)
                    self._active = job
                    job.started = time.monotonic()
                try:
                    if job.cancelled.is_set() or time.monotonic() >= job.deadline:
                        raise ServiceError("REQUEST_EXPIRED", "请求已取消或排队超时", 504)
                    self._execute(job)
                except ServiceError as error:
                    job.error = error
                    if error.status >= 500 and error.code not in {
                        "REQUEST_EXPIRED",
                        "STRUCTURED_OUTPUT_FAILED",
                    }:
                        job.runtime.mark_failed(str(error))
                except RecoveryBackoff as error:
                    # Still backing off from an earlier failure: not a new one.
                    job.error = ServiceError("BACKEND_UNAVAILABLE", str(error))
                except TimeoutError as error:
                    job.error = ServiceError("INFERENCE_TIMEOUT", "模型推理超时", 504)
                    job.runtime.mark_failed(str(error))
                except (
                    OSError,
                    ValueError,
                    http.client.HTTPException,
                    LocalModelServerError,
                ) as error:
                    job.error = ServiceError("BACKEND_UNAVAILABLE", str(error))
                    job.runtime.mark_failed(str(error))
                    logging.warning("Inference failed: %s", error)
                except Exception as error:
                    job.error = ServiceError("INTERNAL_ERROR", str(error), 500)
                    job.runtime.mark_failed(str(error))
                    logging.exception("Inference worker error")
                finally:
                    job.done.set()
                    with self._condition:
                        self._active = None
                        self._last_completed = time.monotonic()
        finally:
            self._stop_backends()

    def _execute(self, job: RequestJob) -> None:
        runtime = job.runtime
        self._stop_backends(keep=runtime)
        runtime.ensure_ready(job.cancelled, job.deadline)
        if job.warm:
            return
        job.identity = runtime.identity
        job.effective_model = runtime.effective_alias
        if job.expected_identity and job.expected_identity != job.identity:
            raise ServiceError(
                "MODEL_IDENTITY_CHANGED", "实际模型身份已变化，请重新获取模型信息", 409
            )
        if job.cancelled.is_set() or time.monotonic() >= job.deadline:
            raise ServiceError("REQUEST_EXPIRED", "请求已取消或超时", 504)
        payload = {**job.payload, "model": job.effective_model}
        model = runtime.config.model
        headroom = model.thinking_headroom_tokens
        for name in ("max_tokens", "max_completion_tokens"):
            if headroom and isinstance(payload.get(name), int) and payload[name] > 0:
                payload[name] += headroom
        _cap_thinking(payload, model)
        timeout = min(self.config.inference_timeout_seconds, job.deadline - time.monotonic())
        connection = http.client.HTTPConnection("127.0.0.1", runtime.port, timeout=timeout)
        with job.lock:
            job.connection = connection
        response = None
        try:
            connection.connect()
            with job.lock:
                job.upstream_socket = connection.sock
            if job.cancelled.is_set():
                raise ServiceError("REQUEST_CANCELLED", "请求已取消", 499)
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {runtime.token}",
                },
            )
            response = connection.getresponse()
            if response.status != 200:
                body = response.read(64 * 1024).decode("utf-8", errors="replace")
                if _structured_output_failed(body):
                    # The model is healthy; only this answer was not valid JSON.
                    raise ServiceError("STRUCTURED_OUTPUT_FAILED", body, response.status)
                if response.status >= 500:
                    runtime.stop()
                raise ServiceError("BACKEND_REQUEST_FAILED", body, response.status)
            if job.stream:
                if "text/event-stream" not in response.getheader("Content-Type", ""):
                    raise ServiceError("INVALID_BACKEND_RESPONSE", "backend 未返回 SSE", 502)
                job.stream(None, job.identity, job.effective_model)
                completed = False
                while not job.cancelled.is_set():
                    line = response.readline(1024 * 1024)
                    if not line:
                        break
                    job.stream(line, job.identity, job.effective_model)
                    if line.startswith(b"data: {") and (b'"usage"' in line or b'"timings"' in line):
                        with suppress(ValueError):
                            job.usage = _usage(json.loads(line[6:])) or job.usage
                    if line.strip() == b"data: [DONE]":
                        completed = True
                if not completed and not job.cancelled.is_set():
                    raise ServiceError("INCOMPLETE_STREAM", "模型响应流意外中断", 502)
            else:
                body = response.read(16 * 1024 * 1024 + 1)
                if len(body) > 16 * 1024 * 1024:
                    raise ServiceError("INVALID_BACKEND_RESPONSE", "backend 响应过大", 502)
                job.result = json.loads(body)
                if (
                    not isinstance(job.result, dict)
                    or job.result.get("model") != job.effective_model
                ):
                    raise ServiceError("INVALID_BACKEND_IDENTITY", "backend 响应模型身份错误", 502)
                job.usage = _usage(job.result)
        finally:
            with job.lock:
                job.connection = None
                job.upstream_socket = None
            if response:
                response.close()
            connection.close()


_BUDGET_FIELDS = ("reasoning_budget_tokens", "thinking_budget_tokens")


def _cap_thinking(payload: dict, model) -> None:
    """Leave room for the answer: llama-server ends the thinking at this many tokens.

    Without it a model that keeps re-checking can spend all of max_tokens thinking and
    return an empty answer with finish_reason "length".
    """
    ratio = getattr(model, "thinking_budget_ratio", 0)
    if not ratio or getattr(model, "backend", "llama") != "llama":
        return
    if any(field in payload for field in _BUDGET_FIELDS):
        return
    limits = [
        payload[name]
        for name in ("max_tokens", "max_completion_tokens")
        if isinstance(payload.get(name), int) and payload[name] > 0
    ]
    if limits:
        payload["reasoning_budget_tokens"] = int(min(limits) * ratio)
