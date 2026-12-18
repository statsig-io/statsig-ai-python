from typing import Any, Dict, Optional
import time

from opentelemetry.trace import Span, Status, StatusCode

from .js_format import js_json_stringify, utf16_length, utf16_slice

MAX_JSON_CHARS = 40_000


class SpanTelemetry:
    """Records a gen_ai span's attributes, status and errors on the span only.

    They reach Statsig only through the OpenTelemetry exporter, so a collector you run can
    remove or mask them first.
    """

    def __init__(
        self,
        span: Span,
        max_json_chars: int = MAX_JSON_CHARS,
        capture_exception_details: bool = False,
    ):
        self.span = span
        self.max_json_chars = max_json_chars
        self.ended = False
        self.start_time = time.perf_counter()
        # Whether record_exception() and fail() record an exception's message and stack trace,
        # as well as its type. Exception text can hold user input, such as a provider error that
        # quotes the request, so it's off unless the integrator opted in.
        self.capture_exception_details = capture_exception_details

    def set_attributes(self, kv: Dict[str, Any]) -> None:
        for key, value in kv.items():
            if value is None:
                continue
            # Node writes every object, arrays included, as JSON. Tuples are Python's other array.
            if isinstance(value, (list, tuple, dict)):
                self._set_json_safe(key, value)
                continue

            self.span.set_attribute(key, value)

    def _set_json_safe(self, key: str, value: Any) -> None:
        # Written as Node's JSON.stringify writes it. Lengths and the cap count UTF-16
        # code units, as a JavaScript string's length does.
        try:
            json_str = js_json_stringify(value)
            json_len = utf16_length(json_str)
            is_truncated = json_len > self.max_json_chars
            self.span.set_attribute(
                key,
                (
                    utf16_slice(json_str, self.max_json_chars) + "…(truncated)"
                    if is_truncated
                    else json_str
                ),
            )
            # Like the Node SDK, the full length is recorded whether or not the value was cut.
            self.span.set_attribute(f"{key}_len", json_len)
        except Exception:
            # Like JSON.stringify throwing in Node: a circular reference, or here also a
            # value JSON can't hold.
            self.span.set_attribute(key, "[[unserializable]]")

    def set_status(self, status: Dict[str, Any]) -> None:
        code: StatusCode = status.get("code", StatusCode.UNSET)
        message: Optional[str] = status.get("message")
        self.span.set_status(Status(code, message))

    def record_time_to_first_token(self) -> None:
        elapsed = time.perf_counter() - self.start_time
        self.set_attributes({"statsig.gen_ai.server.time_to_first_token_ms": round(elapsed * 1000)})

    def record_exception(self, error: Any) -> None:
        """Adds an `exception` event to the span.

        By default the event holds only `exception.type`. With capture_exception_details, it's
        OpenTelemetry's event, which also holds the message and stack trace. Like the Node SDK,
        the exception's type and message aren't added to the span attributes.
        """
        if not self.capture_exception_details:
            if isinstance(error, BaseException):
                # The type only, named the way record_exception() names it.
                self.span.add_event("exception", {"exception.type": otel_exception_type(error)})
            elif error is not None:
                self.span.add_event("exception", {"exception.type": type(error).__name__})
            return

        if isinstance(error, BaseException):
            self.span.record_exception(error)
        elif isinstance(error, str):
            # What OpenTelemetry JS records for a string. Python's record_exception()
            # only takes exceptions.
            self.span.add_event("exception", {"exception.message": error})

    def fail(self, error: Any) -> None:
        """Records `error` with record_exception() and marks the span ERROR.

        By default the status has no description. With capture_exception_details, it's the
        exception's message.
        """
        self.record_exception(error)
        if not self.capture_exception_details:
            self.set_status({"code": StatusCode.ERROR})
            return
        # Node: error?.message ?? String(error)
        message = getattr(error, "message", None)
        self.set_status(
            {"code": StatusCode.ERROR, "message": str(error) if message is None else message}
        )

    def end(self) -> None:
        """Ends the span. Later calls do nothing."""
        if self.ended:
            return
        self.ended = True
        self.span.end()


def otel_exception_type(error: BaseException) -> str:
    """The `exception.type` that OpenTelemetry's Span.record_exception() records."""
    module = type(error).__module__
    qualname = type(error).__qualname__
    return f"{module}.{qualname}" if module and module != "builtins" else qualname
