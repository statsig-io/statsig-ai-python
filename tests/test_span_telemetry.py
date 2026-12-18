import logging
from typing import Any, Dict, List

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from statsig_python_core import StatsigUser

from exception_assertions import (
    assert_exception_details,
    assert_nowhere,
    assert_only_the_exception_type,
    exception_event,
)

from statsig_ai import StatsigAI, StatsigContext, statsig_context
from statsig_ai.otel.otel import InitializeTracingOptions, initialize_tracing
from statsig_ai.statsig_ai_base import StatsigAttachConfig
from statsig_ai.wrappers import span_telemetry
from statsig_ai.wrappers.configs import GenAICaptureOptions, WrapOpenAIOptions
from statsig_ai.wrappers.gen_ai_span import start_gen_ai_span
from statsig_ai.wrappers.span_telemetry import SpanTelemetry

RESOURCE_ENV_VARS = ["OTEL_SERVICE_NAME", "SERVICE_NAME", "PYTHON_ENV"]


class LogEventSpy:
    """The Statsig instance of a shared StatsigAI. Records every log_event call."""

    def __init__(self) -> None:
        self.calls: List[Any] = []

    def log_event(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append((args, kwargs))


class FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def perf_counter(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def reset_singleton_and_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STATSIG_SDK_KEY", "test-sdk-key")
    for name in RESOURCE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    from statsig_ai.otel import singleton as singleton_module

    original_instance = getattr(singleton_module.OtelSingleton, "_instance", None)
    singleton_module.OtelSingleton._instance = None

    yield

    singleton_module.OtelSingleton._instance = original_instance


@pytest.fixture
def shared_statsig():
    """A shared StatsigAI attached to a LogEventSpy."""
    original = StatsigAI._statsig_ai_shared_instance
    spy = LogEventSpy()
    StatsigAI.remove_shared()
    StatsigAI.new_shared(StatsigAttachConfig(statsig=spy))  # type: ignore[arg-type]
    yield spy
    StatsigAI._statsig_ai_shared_instance = original


class Spans:
    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("test")

    def start(
        self,
        span_name: str = "chat gpt-4.1",
        max_json_chars: int = span_telemetry.MAX_JSON_CHARS,
        capture_exception_details: bool = False,
    ) -> SpanTelemetry:
        span = self.tracer.start_span(span_name)
        return SpanTelemetry(
            span,
            max_json_chars=max_json_chars,
            capture_exception_details=capture_exception_details,
        )

    def span(self) -> ReadableSpan:
        [span] = self.exporter.get_finished_spans()
        return span

    def finished(self) -> ReadableSpan:
        """The one finished span, then clears the exporter."""
        span = self.span()
        self.exporter.clear()
        return span

    def attrs(self) -> Dict[str, Any]:
        return dict(self.span().attributes or {})

    def exception_event(self) -> Dict[str, Any]:
        [exception] = self.span().events
        assert exception.name == "exception"
        return dict(exception.attributes or {})


@pytest.fixture
def spans():
    result = Spans()
    yield result
    result.provider.shutdown()


@pytest.mark.parametrize("capture_exception_details", [False, True])
def test_ending_a_span_logs_no_statsig_event(spans, shared_statsig, capture_exception_details):
    telemetry = spans.start("chat gpt-4.1", capture_exception_details=capture_exception_details)
    telemetry.set_attributes({"gen_ai.input.messages": [{"role": "user", "content": "hi"}]})
    telemetry.fail(ValueError("bad news"))
    telemetry.end()

    # The span's attributes reach Statsig only through the span exporter.
    assert shared_statsig.calls == []
    attrs = spans.attrs()
    assert attrs["gen_ai.input.messages"] == '[{"role":"user","content":"hi"}]'
    assert "span.name" not in attrs
    assert "duration" not in attrs


def test_ending_a_span_logs_no_statsig_event_inside_a_statsig_context(spans, shared_statsig):
    user = StatsigUser(user_id="user-123", custom_ids={"org": "acme"})
    result = initialize_tracing(
        InitializeTracingOptions(
            service_name="checkout",
            version="1.2.3",
            environment="staging",
            skip_global_context_manager_setup=True,
        )
    )
    try:
        with statsig_context(StatsigContext(user=user, activity_id="activity-1")):
            spans.start().end()
    finally:
        result.provider.shutdown()

    assert len(spans.exporter.get_finished_spans()) == 1
    assert shared_statsig.calls == []


def test_ending_a_span_without_a_shared_statsig_ai_does_not_warn(spans, caplog):
    original = StatsigAI._statsig_ai_shared_instance
    StatsigAI.remove_shared()
    try:
        with caplog.at_level(logging.WARNING):
            spans.start().end()
    finally:
        StatsigAI._statsig_ai_shared_instance = original

    assert len(spans.exporter.get_finished_spans()) == 1
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_end_ends_the_span_once(spans):
    telemetry = spans.start()
    telemetry.end()
    telemetry.end()

    assert len(spans.exporter.get_finished_spans()) == 1


def test_time_to_first_token_is_whole_milliseconds_since_the_span_started(spans, monkeypatch):
    clock = FakeClock(100.0)
    monkeypatch.setattr(span_telemetry, "time", clock)

    telemetry = spans.start()
    clock.now = 100.042
    telemetry.record_time_to_first_token()
    telemetry.end()

    assert spans.attrs()["statsig.gen_ai.server.time_to_first_token_ms"] == 42


def test_short_json_value_records_its_length(spans):
    messages = [{"role": "user", "content": "hi"}]
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.input.messages": messages})
    telemetry.end()

    # Compact, as Node's JSON.stringify writes it.
    full_json = '[{"role":"user","content":"hi"}]'
    attrs = spans.attrs()
    assert attrs["gen_ai.input.messages"] == full_json
    assert attrs["gen_ai.input.messages_len"] == 32


def test_truncated_json_value_records_its_full_length(spans):
    value = {"input": "x" * 100}
    telemetry = spans.start(max_json_chars=20)
    telemetry.set_attributes({"payload": value})
    telemetry.end()

    truncated = '{"input":"xxxxxxxxxx…(truncated)'
    attrs = spans.attrs()
    assert attrs["payload"] == truncated
    assert attrs["payload_len"] == 112


def test_non_ascii_json_is_written_as_is_and_its_length_counts_utf16_units(spans):
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.input.messages": [{"content": "café 日本語 😀"}]})
    telemetry.end()

    full_json = '[{"content":"café 日本語 😀"}]'
    # Like a JavaScript string's length, the emoji counts as two: 26 characters, length 27.
    assert len(full_json) == 26
    attrs = spans.attrs()
    assert attrs["gen_ai.input.messages"] == full_json
    assert attrs["gen_ai.input.messages_len"] == 27


def test_nested_json_is_compact_and_records_its_length(spans):
    messages = [
        {"role": "user", "content": "Héllo 👋🏽"},
        {"role": "assistant", "content": [{"type": "text", "text": "日本語"}]},
    ]
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.input.messages": messages})
    telemetry.end()

    # Node writes the same text, and its length is 102.
    full_json = (
        '[{"role":"user","content":"Héllo 👋🏽"},'
        '{"role":"assistant","content":[{"type":"text","text":"日本語"}]}]'
    )
    attrs = spans.attrs()
    assert attrs["gen_ai.input.messages"] == full_json
    assert attrs["gen_ai.input.messages_len"] == 102


def test_truncation_counts_utf16_units(spans):
    telemetry = spans.start(max_json_chars=4)
    telemetry.set_attributes({"emoji": ["😀😀"], "split": ["a😀"]})
    telemetry.end()

    attrs = spans.attrs()
    # ["😀😀"] is 8 units long; the first 4 are `["` and one emoji.
    assert attrs["emoji"] == '["😀…(truncated)'
    assert attrs["emoji_len"] == 8
    # Where Node's slice() cuts an emoji in half, it sends U+FFFD.
    assert attrs["split"] == '["a\ufffd…(truncated)'
    assert attrs["split_len"] == 7


def test_tuples_are_written_as_json_arrays(spans):
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.response.finish_reasons": ("stop", "length")})
    telemetry.end()

    attrs = spans.attrs()
    assert attrs["gen_ai.response.finish_reasons"] == '["stop","length"]'
    assert attrs["gen_ai.response.finish_reasons_len"] == 17


def test_values_json_cannot_write_are_unserializable(spans):
    circular: List[Any] = []
    circular.append(circular)
    telemetry = spans.start()
    telemetry.set_attributes({"circular": circular, "object": {"when": object()}})
    telemetry.end()

    attrs = spans.attrs()
    for key in ["circular", "object"]:
        assert attrs[key] == "[[unserializable]]"
        assert f"{key}_len" not in attrs


def test_plain_values_do_not_record_a_length(spans):
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.request.model": "gpt-4.1"})
    telemetry.end()

    assert "gen_ai.request.model_len" not in spans.attrs()


def test_none_values_are_left_out(spans):
    telemetry = spans.start()
    telemetry.set_attributes({"gen_ai.request.model": None, "gen_ai.input.messages": None})
    telemetry.end()

    assert spans.attrs() == {}


def test_boolean_and_number_attributes_keep_their_types(spans):
    attributes = {
        "gen_ai.request.stream": True,
        "gen_ai.request.store": False,
        "gen_ai.request.temperature": 1.0,
        "gen_ai.request.top_p": 0.5,
        "gen_ai.usage.input_tokens": 12,
        "tiny": 1e-7,
        "huge": 1e21,
    }
    telemetry = spans.start()
    telemetry.set_attributes(attributes)
    telemetry.end()

    attrs = spans.attrs()
    for key, value in attributes.items():
        assert attrs[key] == value
        assert type(attrs[key]) is type(value)


class ApiError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(f"Error code: 500 - {message}")
        self.message = message


def test_record_exception_adds_an_exception_event_and_no_attributes(spans):
    telemetry = spans.start(capture_exception_details=True)
    telemetry.record_exception(ValueError("bad news"))
    telemetry.end()

    exception = spans.exception_event()
    assert exception["exception.type"] == "ValueError"
    assert exception["exception.message"] == "bad news"
    # Like the Node SDK, the type and message are only in the exception event.
    attrs = spans.attrs()
    assert "exception.type" not in attrs
    assert "exception.message" not in attrs
    assert spans.span().status.status_code == StatusCode.UNSET


def test_record_exception_records_an_exception_without_a_message(spans):
    telemetry = spans.start(capture_exception_details=True)
    telemetry.record_exception(KeyboardInterrupt())
    telemetry.end()

    exception = spans.exception_event()
    assert exception["exception.type"] == "KeyboardInterrupt"
    assert exception["exception.message"] == ""


def test_record_exception_records_a_string_as_the_message(spans):
    telemetry = spans.start(capture_exception_details=True)
    telemetry.record_exception("boom")
    telemetry.end()

    # What OpenTelemetry JS records for a string.
    assert spans.exception_event() == {"exception.message": "boom"}
    assert "exception.message" not in spans.attrs()


def test_record_exception_with_details_ignores_other_values(spans):
    telemetry = spans.start(capture_exception_details=True)
    telemetry.record_exception(None)
    telemetry.record_exception(42)
    telemetry.end()

    assert not spans.span().events


def test_fail_prefers_the_error_message_attribute_for_the_status(spans):
    telemetry = spans.start(capture_exception_details=True)
    telemetry.fail(ApiError("overloaded"))
    telemetry.end()

    span = spans.span()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "overloaded"
    assert spans.exception_event()["exception.type"].endswith("ApiError")


def test_fail_uses_the_error_text_when_its_message_is_none(spans):
    error = ApiError("ignored")
    error.message = None  # type: ignore[assignment]
    telemetry = spans.start(capture_exception_details=True)
    telemetry.fail(error)
    telemetry.end()

    span = spans.span()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "Error code: 500 - ignored"
    assert spans.exception_event()["exception.message"] == "Error code: 500 - ignored"


def test_error_status_writes_only_the_span_status(spans):
    telemetry = spans.start()
    telemetry.set_status({"code": StatusCode.ERROR, "message": "boom"})
    telemetry.end()

    span = spans.span()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "boom"
    # Node's setStatus doesn't write an error.type key.
    assert "error.type" not in spans.attrs()
    assert not span.events


def test_ok_status_has_no_description(spans):
    telemetry = spans.start()
    telemetry.set_status({"code": StatusCode.OK})
    telemetry.end()

    span = spans.span()
    assert span.status.status_code == StatusCode.OK
    assert span.status.description is None


# ---------- Exception details only on opt-in ----------


def test_fail_records_only_the_exception_type_by_default(spans):
    error = ApiError("no account for jane@example.com")
    telemetry = spans.start()

    telemetry.fail(error)
    telemetry.end()

    assert_only_the_exception_type(spans.finished(), error)


def test_fail_records_only_the_exception_type_when_capture_exception_details_is_false(spans):
    error = ValueError("no account for jane@example.com")
    telemetry = spans.start(capture_exception_details=False)

    telemetry.fail(error)
    telemetry.end()

    assert_only_the_exception_type(spans.finished(), error)


@pytest.mark.parametrize(
    "error", [ValueError("no account for jane@example.com"), ApiError("overloaded")]
)
def test_fail_records_the_message_and_stack_trace_with_capture_exception_details(spans, error):
    telemetry = spans.start(capture_exception_details=True)

    telemetry.fail(error)
    telemetry.end()

    assert_exception_details(spans.finished(), error)


def test_record_exception_records_only_the_type_by_default(spans):
    error = ValueError("no account for jane@example.com")
    telemetry = spans.start()

    telemetry.record_exception(error)
    telemetry.end()

    span = spans.finished()
    assert dict(exception_event(span).attributes or {}) == {"exception.type": "ValueError"}
    assert span.status.status_code == StatusCode.UNSET
    assert_nowhere(span, str(error))


class Outer:
    class InnerError(Exception):
        pass


@pytest.mark.parametrize(
    "error", [KeyError("card"), ApiError("overloaded"), Outer.InnerError("closed")]
)
def test_the_default_names_the_type_as_record_exception_does(spans, error):
    with_type = spans.start()
    with_type.fail(error)
    with_type.end()
    type_span = spans.finished()
    with_details = spans.start(capture_exception_details=True)
    with_details.fail(error)
    with_details.end()
    details_span = spans.finished()

    assert (exception_event(type_span).attributes or {})["exception.type"] == (
        exception_event(details_span).attributes or {}
    )["exception.type"]


def test_record_exception_records_only_the_type_of_a_string_by_default(spans):
    telemetry = spans.start()

    telemetry.fail("card 4111 declined")
    telemetry.end()

    span = spans.finished()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert dict(exception_event(span).attributes or {}) == {"exception.type": "str"}
    assert_nowhere(span, "card 4111 declined")


def test_fail_none_marks_the_span_failed_without_an_exception_event_by_default(spans):
    telemetry = spans.start()

    telemetry.fail(None)
    telemetry.end()

    span = spans.finished()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert exception_event(span) is None


@pytest.mark.parametrize(
    "capture, records_details",
    [
        (GenAICaptureOptions(), False),
        (
            GenAICaptureOptions(
                capture_input_messages=True,
                capture_output_messages=True,
                capture_system_instructions=True,
                capture_tool_definitions=True,
            ),
            False,
        ),
        (GenAICaptureOptions(capture_exception_details=False), False),
        (GenAICaptureOptions(capture_exception_details=True), True),
        (GenAICaptureOptions(capture_all=True), True),
    ],
)
def test_model_call_spans_record_exception_details_only_on_opt_in(
    spans, shared_statsig, capture, records_details
):
    error = ValueError("no account for jane@example.com")
    telemetry = start_gen_ai_span(
        spans.tracer,
        "chat gemini-test",
        {"gen_ai.operation.name": "chat"},
        WrapOpenAIOptions(capture),
    )

    telemetry.fail(error)
    telemetry.end()

    span = spans.finished()
    if records_details:
        assert_exception_details(span, error)
    else:
        assert_only_the_exception_type(span, error)
    # The failure reaches Statsig only through the span exporter.
    assert shared_statsig.calls == []
