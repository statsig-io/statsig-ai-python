"""Checks what a failed span and its statsig::gen_ai event record about the exception."""

from typing import Any, Mapping, Optional

from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.trace import StatusCode


def exception_event(span: ReadableSpan) -> Optional[Event]:
    """The span's `exception` event, or None when it has none."""
    for event in span.events:
        if event.name == "exception":
            return event
    return None


def recorded_exception_type(error: BaseException) -> Any:
    """The `exception.type` that OpenTelemetry's Span.record_exception() records for `error`."""
    span = TracerProvider().get_tracer("exception-type").start_span("exception-type")
    span.record_exception(error)
    span.end()
    return (span.events[0].attributes or {})["exception.type"]


def error_message(error: BaseException) -> str:
    """The message SpanTelemetry records: the error's `message` attribute, else str(error)."""
    message = getattr(error, "message", None)
    return str(error) if message is None else str(message)


def assert_only_the_exception_type(
    span: ReadableSpan, metadata: Optional[Mapping[str, str]], error: BaseException
) -> None:
    """Asserts the span is ERROR with no description, its `exception` event holds only
    `exception.type`, the event metadata has `exception.type` but no message, and the error's
    text appears nowhere in the span or the metadata.

    Pass None as `metadata` to skip the statsig::gen_ai event.
    """
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    event = exception_event(span)
    assert event is not None, "exception event"
    assert dict(event.attributes or {}) == {"exception.type": recorded_exception_type(error)}
    if metadata is not None:
        assert metadata["span.status_code"] == "ERROR"
        assert metadata["exception.type"] == type(error).__name__
        assert "exception.message" not in metadata
        assert "span.status_message" not in metadata
    assert_nowhere(span, metadata, str(error))
    assert_nowhere(span, metadata, error_message(error))


def assert_exception_details(
    span: ReadableSpan, metadata: Optional[Mapping[str, str]], error: BaseException
) -> None:
    """Asserts the span's status description, its `exception` event and the event metadata hold
    the error's message, and the `exception` event its stack trace.

    Pass None as `metadata` to skip the statsig::gen_ai event.
    """
    message = error_message(error)
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == message
    event = exception_event(span)
    assert event is not None, "exception event"
    attributes = dict(event.attributes or {})
    assert attributes["exception.type"] == recorded_exception_type(error)
    assert attributes["exception.message"] == str(error)
    assert str(error) in str(attributes["exception.stacktrace"])
    if metadata is not None:
        assert metadata["span.status_code"] == "ERROR"
        assert metadata["exception.type"] == type(error).__name__
        assert metadata["exception.message"] == message
        assert metadata["span.status_message"] == message


def assert_nowhere(span: ReadableSpan, metadata: Optional[Mapping[str, str]], text: str) -> None:
    """Asserts `text` is in no attribute, event attribute or status of the span, and in no value
    of the metadata."""
    places = {"status.description": span.status.description}
    places.update({f"attribute {k}": v for k, v in (span.attributes or {}).items()})
    for event in span.events:
        places.update({f"{event.name} event {k}": v for k, v in (event.attributes or {}).items()})
    places.update({f"metadata {k}": v for k, v in (metadata or {}).items()})
    holding = [place for place, value in places.items() if value is not None and text in str(value)]
    assert holding == []
