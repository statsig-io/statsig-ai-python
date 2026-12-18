"""Checks what a failed span records about the exception."""

from typing import Any, Optional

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


def assert_only_the_exception_type(span: ReadableSpan, error: BaseException) -> None:
    """Asserts the span is ERROR with no description, its `exception` event holds only
    `exception.type`, and the error's text appears nowhere in the span."""
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    event = exception_event(span)
    assert event is not None, "exception event"
    assert dict(event.attributes or {}) == {"exception.type": recorded_exception_type(error)}
    assert_nowhere(span, str(error))
    assert_nowhere(span, error_message(error))


def assert_exception_details(span: ReadableSpan, error: BaseException) -> None:
    """Asserts the span's status description and its `exception` event hold the error's
    message, and the `exception` event its stack trace."""
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == error_message(error)
    event = exception_event(span)
    assert event is not None, "exception event"
    attributes = dict(event.attributes or {})
    assert attributes["exception.type"] == recorded_exception_type(error)
    assert attributes["exception.message"] == str(error)
    assert str(error) in str(attributes["exception.stacktrace"])


def assert_nowhere(span: ReadableSpan, text: str) -> None:
    """Asserts `text` is in no attribute, event attribute or status of the span."""
    places = {"status.description": span.status.description}
    places.update({f"attribute {k}": v for k, v in (span.attributes or {}).items()})
    for event in span.events:
        places.update({f"{event.name} event {k}": v for k, v in (event.attributes or {}).items()})
    holding = [place for place, value in places.items() if value is not None and text in str(value)]
    assert holding == []
