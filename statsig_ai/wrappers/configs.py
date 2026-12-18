from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .span_telemetry import MAX_JSON_CHARS


@dataclass
class GenAICaptureOptions:
    """What model call spans record. Each option is off by default, and `capture_all` turns on all.

    `capture_exception_details`: whether a failed call's span records the exception's message and
    stack trace: as the status description, in the span's `exception` event, and as
    `exception.message` and `span.status_message` on its `statsig::gen_ai` event. Otherwise it
    records only `exception.type`. A provider's error message can quote the request.
    """

    capture_all: bool = False
    capture_input_messages: bool = False
    capture_output_messages: bool = False
    capture_system_instructions: bool = False
    capture_tool_definitions: bool = False
    capture_exception_details: bool = False


class WrapOpenAIOptions:
    """Options for wrap_openai(), wrap_anthropic() and wrap_gemini().

    `gen_ai_capture_options` picks the messages and tool definitions to record, and whether a
    failed call records the exception's message and stack trace. None are recorded by default.
    `custom_attributes` are set on every span the wrapper creates, and on its `statsig::gen_ai`
    event. JSON attributes, such as messages, are cut to `max_json_chars` characters (40,000 by
    default) and the full length is recorded as `<attribute>_len`.
    """

    def __init__(
        self,
        gen_ai_capture_options: Optional[GenAICaptureOptions] = None,
        *,
        custom_attributes: Optional[Mapping[str, Any]] = None,
        max_json_chars: int = MAX_JSON_CHARS,
    ):
        self.gen_ai_capture_options = gen_ai_capture_options or GenAICaptureOptions()
        self.custom_attributes = dict(custom_attributes or {})
        self.max_json_chars = max_json_chars
