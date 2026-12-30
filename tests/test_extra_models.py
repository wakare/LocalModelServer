"""A default model plus others served by name: one on the GPU at a time, swapped on request."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from test_model_service import FakeRuntime, call_http, config, wait_for
from test_strata_backend import make_strata

from local_model_service.broker import RequestBroker, ServiceError
from local_model_service.catalog import model_catalog, select_model
from local_model_service.client import ModelIdentityError, describe_service
from local_model_service.config import ModelSettings, ServiceSettings
from local_model_service.runtime import ManagedRuntime, RuntimeFiles, extra_runtimes
from local_model_service.server import ModelHTTPServer


class NamedRuntime(FakeRuntime):
    def __init__(self, name: str, on_gpu: list) -> None:
        super().__init__()
        self.effective_alias = name
        self.config = SimpleNamespace(model=SimpleNamespace(model=name))
        self.on_gpu = on_gpu

    def ensure_ready(self, cancel, deadline) -> None:
        if self.process is None:
            self.on_gpu.append(self.effective_alias)
            assert len(self.on_gpu) == 1, "two models on the GPU"
            super().ensure_ready(cancel, deadline)

    def stop(self) -> None:
        if self.process:
            self.on_gpu.remove(self.effective_alias)
        super().stop()


@pytest.fixture
def pair(tmp_path):
    on_gpu: list = []
    default, extra = NamedRuntime("test-model", on_gpu), NamedRuntime("other", on_gpu)
    broker = RequestBroker(config(tmp_path), default, [extra])
    ran = []

    def execute(job):
        broker._stop_backends(keep=job.runtime)
        job.runtime.ensure_ready(job.cancelled, job.deadline)
        ran.append(job.runtime.effective_alias)
        if job.payload.get("wait"):
            job.payload["entered"].set()
            job.payload["wait"].wait(2)

    broker._execute = execute
    yield broker, default, extra, ran
    broker.close()


def test_requests_pick_their_model_by_name_and_never_share_the_gpu(pair) -> None:
    broker, default, extra, ran = pair
    for name in ("test-model", "other", "other", "test-model"):
        assert broker.submit({"model": name}).done.wait(2)
    assert ran == ["test-model", "other", "other", "test-model"]
    assert (default.loads, extra.loads) == (2, 1)
    with pytest.raises(ServiceError) as error:
        broker.submit({"model": "unknown"})
    assert error.value.status == 404


def test_queue_finishes_the_loaded_model_before_swapping(pair) -> None:
    broker, default, extra, ran = pair
    entered, release = threading.Event(), threading.Event()
    broker.submit({"model": "test-model", "wait": release, "entered": entered})
    assert entered.wait(2)
    jobs = [broker.submit({"model": name}) for name in ("other", "test-model", "other")]
    release.set()
    assert all(job.done.wait(2) for job in jobs)
    assert ran == ["test-model", "test-model", "other", "other"]


def test_status_reports_the_model_that_holds_the_gpu(pair) -> None:
    broker, default, extra, _ = pair
    assert broker.submit({"model": "other"}).done.wait(2)
    wait_for(lambda: not broker.status()["active"])
    described = broker.describe()
    assert described["state"] == "ready" and described["pid"] == 1
    assert described["effective_model"] == "test-model"
    assert described["loaded_model"] == "other" and described["extra_models"] == ["other"]
    assert broker.keep_alive(60, load=True)["loading"] is False
    assert broker.sleep()["keep_alive_in_seconds"] == 0
    assert extra.process is None and broker.describe()["state"] == "sleeping"


def test_idle_unload_covers_an_extra_model(tmp_path) -> None:
    default, extra = NamedRuntime("test-model", []), NamedRuntime("other", [])
    broker = RequestBroker(config(tmp_path, idle_seconds=0.05), default, [extra])
    broker._execute = lambda job: job.runtime.ensure_ready(job.cancelled, job.deadline)
    try:
        assert broker.submit({"model": "other"}).done.wait(2)
        wait_for(lambda: extra.stops == 1)
    finally:
        broker.close()


def test_a_failure_is_charged_to_the_model_that_failed(pair) -> None:
    broker, default, extra, _ = pair

    def fail(job):
        raise OSError("boom")

    broker._execute = fail
    assert broker.submit({"model": "other"}).done.wait(2)
    assert extra.failures == ["boom"] and default.failures == []


def dual(tmp_path) -> ServiceSettings:
    strata = make_strata(tmp_path)
    (tmp_path / "models").mkdir()
    main, draft = tmp_path / "glimmer.gguf", tmp_path / "glimmer-draft.gguf"
    executable = tmp_path / "llama-server.exe"
    for path in (main, draft, executable):
        path.write_bytes(b"x")
    llama = ModelSettings(
        model="glimmer",
        model_preset="custom",
        model_path=str(main),
        server_executable=str(executable),
        draft_model_path=str(draft),
        server_speculative_type="draft-dflash2",
        server_draft_max_tokens=15,
        server_reasoning="auto",
        server_reasoning_effort="low",
        server_context_size=98304,
    )
    flash = ModelSettings(
        model="qwen3.8-flash-next-iq3_s",
        model_preset="strata",
        model_path=str(tmp_path / "Strata-data" / "IQ3_S-00001-of-00002.gguf"),
        backend="strata",
        strata_config=str(strata),
        server_speculative_type="none",
        server_draft_max_tokens=0,
        server_context_size=131072,
    )
    return ServiceSettings(assets_dir=str(tmp_path), model=llama, extra_models=[flash])


def test_dual_config_round_trips_and_builds_both_backends(tmp_path) -> None:
    settings = dual(tmp_path)
    settings.save(tmp_path / "service.json")
    assert ServiceSettings.load(tmp_path / "service.json") == settings
    (extra,) = extra_runtimes(settings, tmp_path)
    assert extra.effective_alias == "qwen3.8-flash-next-iq3_s"
    files = RuntimeFiles(settings.model, tmp_path)
    command = files.build_command(
        files.resolve_executable(),
        files.resolve_model_path(),
        draft_model_path=files.resolve_draft_model_path(),
    )
    assert command[command.index("--reasoning-effort") + 1] == "low"
    assert command[command.index("--spec-type") + 1] == "draft-dflash2"
    assert "--reasoning-budget-message" not in command
    told = replace(settings.model, server_reasoning_budget_message="Time is up.")
    files = RuntimeFiles(told, tmp_path)
    command = files.build_command(files.resolve_executable(), files.resolve_model_path())
    assert command[command.index("--reasoning-budget-message") + 1] == "Time is up."
    settings.extra_models.append(replace(settings.model))
    with pytest.raises(ValueError, match="重复"):
        settings.validate()


def test_an_extra_model_keeps_the_identity_it_had_as_the_only_model(tmp_path) -> None:
    settings = dual(tmp_path)
    alone = ManagedRuntime(
        replace(settings, model=settings.extra_models[0], extra_models=[]), tmp_path
    )
    assert extra_runtimes(settings, tmp_path)[0].identity == alone.identity
    assert "server_reasoning_effort" not in alone.describe()["descriptor"]["parameters"]


def test_a_broken_extra_model_does_not_stop_the_default(tmp_path) -> None:
    settings = dual(tmp_path)
    (tmp_path / "Strata-data" / "IQ3_S-00001-of-00002.gguf").unlink()
    assert extra_runtimes(settings, tmp_path) == []


def test_selecting_an_extra_in_the_dashboard_swaps_it_with_the_default(tmp_path) -> None:
    settings = dual(tmp_path)
    ids = [entry["id"] for entry in model_catalog(settings)["models"]]
    assert "extra:qwen3.8-flash-next-iq3_s" in ids and "strata" not in ids
    swapped = select_model(settings, "extra:qwen3.8-flash-next-iq3_s")
    assert swapped.model.model == "qwen3.8-flash-next-iq3_s"
    assert [model.model for model in swapped.extra_models] == ["glimmer"]
    assert select_model(swapped, "extra:glimmer") == settings


@pytest.mark.parametrize(("headroom", "sent"), [(0, 200), (2048, 2248)])
def test_thinking_headroom_is_added_to_the_callers_limit(tmp_path, headroom, sent) -> None:
    received = []

    class Backend(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"model": "test-model", "choices": []}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    runtime = FakeRuntime()
    runtime.port, runtime.token = backend.server_port, "token"
    runtime.config = SimpleNamespace(model=SimpleNamespace(thinking_headroom_tokens=headroom))
    broker = RequestBroker(config(tmp_path), runtime)
    try:
        for limit in ({"max_tokens": 200}, {}):
            job = broker.submit({"model": "test-model", "messages": [], **limit})
            assert job.done.wait(2) and job.error is None
        assert received[0]["max_tokens"] == sent and "max_tokens" not in received[1]
    finally:
        broker.close()
        backend.shutdown()
        backend.server_close()


def test_models_endpoint_lists_every_model_default_first(tmp_path) -> None:
    settings = replace(dual(tmp_path), port=0)
    broker = RequestBroker(
        settings, ManagedRuntime(settings, tmp_path), extra_runtimes(settings, tmp_path)
    )
    server = ModelHTTPServer(broker)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    names = ["glimmer", "qwen3.8-flash-next-iq3_s"]

    def listed(headers):
        body = json.loads(call_http(server, "/v1/models", headers=headers)[1])
        return [model["id"] for model in body["data"]]

    try:
        assert listed({"User-Agent": "python-httpx/0.28.1"}) == names
        assert listed(None) == names[:1]  # an already packaged reading assistant
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        selected = describe_service(endpoint, "anything", follow_selected=True)
        named = describe_service(endpoint, names[1])
        assert (selected["requested_model"], named["requested_model"]) == tuple(names)
        assert named["identity"] == broker.extras[0].identity != selected["identity"]
        with pytest.raises(ModelIdentityError):
            describe_service(endpoint, "unknown")
    finally:
        server.shutdown()
        server.server_close()
        broker.close()
        thread.join(2)


@pytest.mark.parametrize(
    ("model", "request_fields", "budget"),
    [
        ({"thinking_budget_ratio": 0}, {"max_tokens": 16000}, None),
        ({"thinking_budget_ratio": 0.66}, {"max_tokens": 16000}, 11911),
        ({"thinking_budget_ratio": 0.66}, {}, None),
        ({"thinking_budget_ratio": 0.66}, {"max_tokens": 1, "reasoning_budget_tokens": 500}, 500),
        ({"thinking_budget_ratio": 0.66}, {"max_tokens": 1, "thinking_budget_tokens": 9}, None),
        ({"thinking_budget_ratio": 0.66, "backend": "strata"}, {"max_tokens": 16000}, None),
    ],
)
def test_thinking_is_capped_to_leave_room_for_the_answer(model, request_fields, budget) -> None:
    from local_model_service.broker import _cap_thinking

    payload = {"messages": [], **request_fields}
    settings = SimpleNamespace(**{"backend": "llama", "thinking_headroom_tokens": 2048, **model})
    if "max_tokens" in payload:
        payload["max_tokens"] += settings.thinking_headroom_tokens
    _cap_thinking(payload, settings)
    assert payload.get("reasoning_budget_tokens") == budget


def test_thinking_budget_ratio_must_be_below_one(tmp_path) -> None:
    settings = dual(tmp_path)
    settings.model.thinking_budget_ratio = 1
    with pytest.raises(ValueError, match="thinking_budget_ratio"):
        settings.validate()
