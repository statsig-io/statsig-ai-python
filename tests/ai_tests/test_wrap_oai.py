import pytest
import json
import os
import sys
import asyncio
from typing import Dict, Any, Mapping, Optional
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pytest_httpserver import HTTPServer

from statsig_ai.otel.conventions import STATSIG_ATTR_SPAN_TYPE, StatsigSpanType
from statsig_ai.otel.singleton import OtelSingleton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mock_scrapi import MockScrapi
from utils import get_test_data_resource

from statsig_ai import (
    StatsigOptions,
    StatsigAI,
    StatsigCreateConfig,
    StatsigUser,
    WrapOpenAIOptions,
    GenAICaptureOptions,
    StatsigContext,
    statsig_context,
)
from statsig_ai.otel.conventions import STATSIG_ATTR_USER_ID, STATSIG_ATTR_CUSTOM_IDS
from statsig_ai import wrap_openai
from openai import OpenAI, AsyncOpenAI

TEST_MODEL = "gpt-4o-mini"
TEST_EMBEDDING_MODEL = "text-embedding-3-small"

OPERATION_REQUIRED_ATTRIBUTES = {
    "openai.chat.completions.create": {
        "id": True,
        "finish_reasons": True,
        "output_tokens": True,
        "otel_semantic_name": "chat",
    },
    "openai.completions.create": {
        "id": True,
        "finish_reasons": True,
        "output_tokens": True,
        "otel_semantic_name": "text_completion",
    },
    "openai.embeddings.create": {
        "id": False,
        "finish_reasons": False,
        "output_tokens": False,
        "otel_semantic_name": "embeddings",
    },
    "openai.responses.create": {
        "id": True,
        "finish_reasons": False,
        "output_tokens": True,
        "otel_semantic_name": "generate_content",
    },
}


@pytest.fixture
def statsig_setup(httpserver: HTTPServer):
    mock_scrapi = MockScrapi(httpserver)
    dcs_content = get_test_data_resource("eval_proj_dcs.json")

    mock_scrapi.stub(
        "/v2/download_config_specs/secret-key.json", response=dcs_content, method="GET"
    )
    mock_scrapi.stub("/v1/log_event", response='{"success": true}', method="POST")

    options = StatsigOptions(
        specs_url=mock_scrapi.url_for_endpoint("/v2/download_config_specs"),
        log_event_url=mock_scrapi.url_for_endpoint("/v1/log_event"),
    )

    StatsigAI.new_shared(
        statsig_source=StatsigCreateConfig(sdk_key="secret-key", statsig_options=options),
    )

    # Wrapped calls send their attributes to Statsig only as spans, so the tests read the spans.
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original_instance = OtelSingleton._instance
    OtelSingleton._instance = OtelSingleton(provider)

    yield mock_scrapi, exporter

    OtelSingleton._instance = original_instance
    provider.shutdown()
    StatsigAI.shared().shutdown()
    StatsigAI.remove_shared()


def get_model_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = [
        span
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("gen_ai.provider.name")
    ]
    assert len(spans) > 0, "No model call span was recorded"
    return spans[-1]


def assert_no_gen_ai_events(mock_scrapi: MockScrapi) -> None:
    """The span attributes reach Statsig only through the span exporter."""
    StatsigAI.shared().flush_events()
    events = mock_scrapi.get_logged_events()
    assert [e for e in events if e.get("eventName") == "statsig::gen_ai"] == []


def test_wrap_oai(statsig_setup):
    oai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    options = WrapOpenAIOptions()
    wrapped_client = wrap_openai(oai_client, options)
    assert wrapped_client is not None


class OpenAITestCase:
    def __init__(
        self,
        name: str,
        operation: str,
        client_type: str,  # "sync" or "async"
        is_stream: bool,
        api_method: str,  # e.g., "chat.completions.create"
        kwargs: Dict[str, Any],
        capture_options: Optional[GenAICaptureOptions] = None,
    ):
        self.name = name
        self.operation = operation
        self.client_type = client_type
        self.is_stream = is_stream
        self.api_method = api_method
        self.kwargs = kwargs
        self.capture_options = capture_options


TEST_CASES = [
    OpenAITestCase(
        name="chat_sync_regular",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Say hello"}],
        },
    ),
    OpenAITestCase(
        name="chat_sync_stream",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=True,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    OpenAITestCase(
        name="chat_async_regular",
        operation="openai.chat.completions.create",
        client_type="async",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Say hello"}],
        },
    ),
    OpenAITestCase(
        name="chat_async_stream",
        operation="openai.chat.completions.create",
        client_type="async",
        is_stream=True,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    OpenAITestCase(
        name="embeddings_sync",
        operation="openai.embeddings.create",
        client_type="sync",
        is_stream=False,
        api_method="embeddings.create",
        kwargs={
            "model": TEST_EMBEDDING_MODEL,
            "input": "Hello world",
            "dimensions": 256,
            "encoding_format": "float",
        },
    ),
    OpenAITestCase(
        name="embeddings_async",
        operation="openai.embeddings.create",
        client_type="async",
        is_stream=False,
        api_method="embeddings.create",
        kwargs={
            "model": TEST_EMBEDDING_MODEL,
            "input": "Hello world",
            "dimensions": 512,
            "encoding_format": "float",
        },
    ),
    OpenAITestCase(
        name="chat_capture_input_messages",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Test input capture"}],
        },
        capture_options=GenAICaptureOptions(capture_input_messages=True),
    ),
    OpenAITestCase(
        name="chat_capture_output_messages",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Test output capture"}],
        },
        capture_options=GenAICaptureOptions(capture_output_messages=True),
    ),
    OpenAITestCase(
        name="chat_capture_all",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Test capture all - what's the temperature?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_temperature",
                        "description": "Get the current temperature",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                        },
                    },
                }
            ],
        },
        capture_options=GenAICaptureOptions(capture_all=True),
    ),
    OpenAITestCase(
        name="chat_capture_system_instructions",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Test system instruction capture"},
            ],
        },
        capture_options=GenAICaptureOptions(capture_system_instructions=True),
    ),
    OpenAITestCase(
        name="chat_capture_tool_definitions",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather in a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The city and state, e.g. San Francisco, CA",
                                },
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["location"],
                        },
                    },
                }
            ],
        },
        capture_options=GenAICaptureOptions(capture_tool_definitions=True),
    ),
    OpenAITestCase(
        name="chat_no_capture_options",
        operation="openai.chat.completions.create",
        client_type="sync",
        is_stream=False,
        api_method="chat.completions.create",
        kwargs={
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": "Test no capture"}],
        },
        capture_options=GenAICaptureOptions(),
    ),
    OpenAITestCase(
        name="responses_capture_input_output",
        operation="openai.responses.create",
        client_type="sync",
        is_stream=False,
        api_method="responses.create",
        kwargs={
            "model": TEST_MODEL,
            "input": [{"role": "user", "content": "Test responses input and output capture"}],
        },
        capture_options=GenAICaptureOptions(
            capture_input_messages=True, capture_output_messages=True
        ),
    ),
]


def validate_base_attributes(attrs: Mapping[str, Any], operation: str):
    assert STATSIG_ATTR_SPAN_TYPE in attrs, "Missing statsig.span.type"
    assert attrs[STATSIG_ATTR_SPAN_TYPE] == StatsigSpanType.GEN_AI

    assert "gen_ai.provider.name" in attrs, "Missing provider name"
    assert attrs["gen_ai.provider.name"] == "openai"

    assert "gen_ai.operation.name" in attrs, "Missing operation name"
    requirements = OPERATION_REQUIRED_ATTRIBUTES.get(operation, {})
    expected_otel_name = requirements.get("otel_semantic_name", operation)
    assert (
        attrs["gen_ai.operation.name"] == expected_otel_name
    ), f"Expected operation name '{expected_otel_name}', got '{attrs['gen_ai.operation.name']}'"

    assert "gen_ai.operation.source_name" in attrs, "Missing operation source name"
    assert (
        attrs["gen_ai.operation.source_name"] == operation
    ), f"Expected source name '{operation}', got '{attrs['gen_ai.operation.source_name']}'"

    assert "gen_ai.request.model" in attrs, "Missing request model"


def validate_span(span: ReadableSpan):
    assert span.context.is_valid, "Missing trace and span IDs"
    assert span.status.status_code == StatusCode.OK, f"Expected an OK status, got {span.status}"


def validate_response_attributes(
    attrs: Mapping[str, Any],
    operation: str,
):
    requirements = OPERATION_REQUIRED_ATTRIBUTES.get(operation, {})

    if requirements.get("id"):
        assert "gen_ai.response.id" in attrs, f"Missing response ID for {operation}"

    if requirements.get("finish_reasons"):
        assert (
            "gen_ai.response.finish_reasons" in attrs
        ), f"Missing finish reasons for {operation}"


def validate_duration_attributes(attrs: Mapping[str, Any], is_stream: bool):
    if is_stream:
        assert (
            "statsig.gen_ai.server.time_to_first_token_ms" in attrs
        ), "Missing statsig.gen_ai.server.time_to_first_token_ms"
        # Validate it's a positive number
        ttft_ms = float(attrs["statsig.gen_ai.server.time_to_first_token_ms"])
        assert ttft_ms > 0, f"Time to first token should be positive, got {ttft_ms}"


def validate_optional_attributes(attrs: Mapping[str, Any], operation: str):
    if "gen_ai.usage.input_tokens" in attrs:
        assert isinstance(int(attrs["gen_ai.usage.input_tokens"]), int)

    if "gen_ai.usage.output_tokens" in attrs:
        assert isinstance(int(attrs["gen_ai.usage.output_tokens"]), int)


def validate_embeddings_attributes(attrs: Mapping[str, Any], kwargs: Dict[str, Any]):
    if "dimensions" in kwargs:
        assert (
            "gen_ai.embeddings.dimension.count" in attrs
        ), "Missing 'gen_ai.embeddings.dimension.count' for embeddings operation with dimensions"
        dimension_count = int(attrs["gen_ai.embeddings.dimension.count"])
        assert (
            dimension_count == kwargs["dimensions"]
        ), f"Expected dimension count {kwargs['dimensions']}, got {dimension_count}"

    if "encoding_format" in kwargs:
        assert (
            "gen_ai.request.encoding_formats" in attrs
        ), "Missing 'gen_ai.request.encoding_formats' for embeddings operation with encoding_format"
        encoding_formats = json.loads(attrs["gen_ai.request.encoding_formats"])
        assert encoding_formats == [
            kwargs["encoding_format"]
        ], f"Expected encoding formats ['{kwargs['encoding_format']}'], got {encoding_formats}"


def validate_capture_options(
    attrs: Mapping[str, Any],
    capture_options: Optional[GenAICaptureOptions],
):
    if capture_options is None:
        return

    if capture_options.capture_input_messages or capture_options.capture_all:
        assert (
            "gen_ai.input.messages" in attrs
        ), "Missing 'gen_ai.input.messages' when capture_input_messages is enabled"
        input_messages = json.loads(attrs["gen_ai.input.messages"])
        assert isinstance(input_messages, list), "gen_ai.input.messages should be a list"

    if capture_options.capture_output_messages or capture_options.capture_all:
        assert (
            "gen_ai.output.messages" in attrs
        ), "Missing 'gen_ai.output.messages' when capture_output_messages is enabled"
        output_messages = json.loads(attrs["gen_ai.output.messages"])
        assert isinstance(output_messages, list), "gen_ai.output.messages should be a list"

    if capture_options.capture_system_instructions or capture_options.capture_all:
        if "gen_ai.system_instructions" in attrs:
            system_instructions = json.loads(attrs["gen_ai.system_instructions"])
            assert isinstance(
                system_instructions, list
            ), "gen_ai.system_instructions should be a list"

    if capture_options.capture_tool_definitions or capture_options.capture_all:
        assert (
            "gen_ai.tool.definitions" in attrs
        ), "Missing 'gen_ai.tool.definitions' when capture_tool_definitions is enabled"
        tool_definitions = json.loads(attrs["gen_ai.tool.definitions"])
        assert isinstance(tool_definitions, list), "gen_ai.tool.definitions should be a list"
        if len(tool_definitions) > 0:
            assert "type" in tool_definitions[0], "Tool should have a 'type' field"

    if not capture_options.capture_input_messages and not capture_options.capture_all:
        assert (
            "gen_ai.input.messages" not in attrs
        ), "gen_ai.input.messages should not be present when capture_input_messages is disabled"

    if not capture_options.capture_output_messages and not capture_options.capture_all:
        assert (
            "gen_ai.output.messages" not in attrs
        ), "gen_ai.output.messages should not be present when capture_output_messages is disabled"


def get_method_from_client(client, api_method: str):
    parts = api_method.split(".")
    obj = client
    for part in parts:
        obj = getattr(obj, part)
    return obj


@pytest.mark.asyncio
@pytest.mark.parametrize("test_case", TEST_CASES, ids=lambda tc: tc.name)
async def test_openai_wrapper_matrix(statsig_setup, test_case: OpenAITestCase):
    mock_scrapi, exporter = statsig_setup

    print(f"\n{'='*60}")
    print(f"Testing: {test_case.name}")
    print(f"  Operation: {test_case.operation}")
    print(f"  Client: {test_case.client_type}")
    print(f"  Streaming: {test_case.is_stream}")
    print(f"{'='*60}")

    mock_scrapi.reset()

    if test_case.client_type == "sync":
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    else:
        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    if test_case.capture_options:
        wrap_options = WrapOpenAIOptions(gen_ai_capture_options=test_case.capture_options)
    else:
        wrap_options = WrapOpenAIOptions()
    wrapped_client = wrap_openai(client, wrap_options)

    method = get_method_from_client(wrapped_client, test_case.api_method)

    if test_case.client_type == "async":
        result = await method(**test_case.kwargs)
    else:
        result = method(**test_case.kwargs)

    if test_case.is_stream:
        chunk_count = 0
        if test_case.client_type == "async":
            async for chunk in result:
                chunk_count += 1
        else:
            for chunk in result:
                chunk_count += 1
        print(f"  Consumed {chunk_count} stream chunks")

    await asyncio.sleep(0.5)

    span = get_model_span(exporter)
    attrs = dict(span.attributes or {})
    assert_no_gen_ai_events(mock_scrapi)

    print(f"\n  Validating attributes...")
    validate_base_attributes(attrs, test_case.operation)
    validate_span(span)
    print(f"    ✓ Base attributes validated")

    validate_response_attributes(attrs, test_case.operation)
    print(f"    ✓ Response attributes validated")

    validate_duration_attributes(attrs, test_case.is_stream)
    print(f"    ✓ Duration attributes validated")

    validate_optional_attributes(attrs, test_case.operation)
    print(f"    ✓ Optional attributes validated")

    if "embeddings" in test_case.operation:
        validate_embeddings_attributes(attrs, test_case.kwargs)
        print(f"    ✓ Embeddings-specific attributes validated")

    if test_case.capture_options:
        validate_capture_options(attrs, test_case.capture_options)
        print(f"    ✓ Capture options validated")

    print(f"\n  ✅ {test_case.name} PASSED")
    print(f"  Attribute keys: {sorted(attrs.keys())}")
    print(f"{'='*60}\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_stream",
    [False, True],
    ids=["non_stream", "stream"],
)
async def test_reasoning_tokens_gpt5_nano_responses(statsig_setup, is_stream):
    mock_scrapi, exporter = statsig_setup
    mock_scrapi.reset()

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    wrapped_client = wrap_openai(client)

    kwargs = {
        "model": "gpt-5-nano",
        "reasoning": {"effort": "low"},
        "input": [
            {
                "role": "user",
                "content": "Solve this algorithm problem: Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target.",
            }
        ],
    }

    if is_stream:
        kwargs["stream"] = True

    result = wrapped_client.responses.create(**kwargs)

    if is_stream:
        for chunk in result:
            print(chunk)
            pass

    await asyncio.sleep(0.5)

    span = get_model_span(exporter)
    attrs = dict(span.attributes or {})
    assert_no_gen_ai_events(mock_scrapi)

    assert STATSIG_ATTR_SPAN_TYPE in attrs, "Missing statsig.span.type"
    assert attrs[STATSIG_ATTR_SPAN_TYPE] == StatsigSpanType.GEN_AI

    assert "gen_ai.provider.name" in attrs
    assert attrs["gen_ai.provider.name"] == "openai"
    assert "gen_ai.request.model" in attrs
    assert attrs["gen_ai.request.model"] == "gpt-5-nano"

    assert "gen_ai.operation.source_name" in attrs
    assert attrs["gen_ai.operation.source_name"] == "openai.responses.create"

    assert "gen_ai.usage.input_tokens" in attrs
    assert "gen_ai.usage.output_tokens" in attrs

    if "statsig.gen_ai.usage.output_reasoning_tokens" in attrs:
        reasoning_tokens = attrs["statsig.gen_ai.usage.output_reasoning_tokens"]
        assert isinstance(reasoning_tokens, int), "Reasoning tokens should be an integer"
        assert reasoning_tokens > 0, "Reasoning tokens should be positive"

    if is_stream:
        assert "statsig.gen_ai.server.time_to_first_token_ms" in attrs
        ttft_ms = float(attrs["statsig.gen_ai.server.time_to_first_token_ms"])
        assert ttft_ms > 0, f"Time to first token should be positive, got {ttft_ms}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_type",
    ["sync", "async"],
    ids=["sync", "async"],
)
async def test_statsig_context_user_and_activity_on_spans(statsig_setup, client_type):
    mock_scrapi, exporter = statsig_setup
    mock_scrapi.reset()

    user = StatsigUser(
        user_id="test-user-123",
        custom_ids={"company_id": "acme-corp", "team_id": "engineering"},
    )
    activity_id = "session-abc-456"

    if client_type == "sync":
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    else:
        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    wrapped_client = wrap_openai(client)

    with statsig_context(StatsigContext(user=user, activity_id=activity_id)):
        if client_type == "async":
            await wrapped_client.chat.completions.create(
                model=TEST_MODEL,
                messages=[{"role": "user", "content": "Say hello"}],
            )
        else:
            wrapped_client.chat.completions.create(
                model=TEST_MODEL,
                messages=[{"role": "user", "content": "Say hello"}],
            )

    await asyncio.sleep(0.5)

    attrs = dict(get_model_span(exporter).attributes or {})
    assert_no_gen_ai_events(mock_scrapi)

    assert STATSIG_ATTR_USER_ID in attrs, f"Missing {STATSIG_ATTR_USER_ID} in the span attributes"
    assert (
        attrs[STATSIG_ATTR_USER_ID] == "test-user-123"
    ), f"Expected user_id 'test-user-123', got '{attrs[STATSIG_ATTR_USER_ID]}'"

    assert (
        STATSIG_ATTR_CUSTOM_IDS in attrs
    ), f"Missing {STATSIG_ATTR_CUSTOM_IDS} in the span attributes"
    custom_ids = json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS])

    assert "company_id" in custom_ids, "Missing 'company_id' in custom_ids"
    assert (
        custom_ids["company_id"] == "acme-corp"
    ), f"Expected company_id 'acme-corp', got '{custom_ids['company_id']}'"

    assert "team_id" in custom_ids, "Missing 'team_id' in custom_ids"
    assert (
        custom_ids["team_id"] == "engineering"
    ), f"Expected team_id 'engineering', got '{custom_ids['team_id']}'"

    assert "statsig.activity_id" in custom_ids, "Missing 'statsig.activity_id' in custom_ids"
    assert (
        custom_ids["statsig.activity_id"] == "session-abc-456"
    ), f"Expected activity_id 'session-abc-456', got '{custom_ids['statsig.activity_id']}'"

    print(f"\n✅ test_statsig_context_user_and_activity_on_spans ({client_type}) PASSED")
    print(f"  user_id: {attrs[STATSIG_ATTR_USER_ID]}")
    print(f"  custom_ids: {custom_ids}")
