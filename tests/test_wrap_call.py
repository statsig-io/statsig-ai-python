import asyncio
import inspect
import json
import logging
from typing import Any, Dict, List, Optional

import pytest
from pytest_httpserver import HTTPServer
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from exception_assertions import assert_exception_details, assert_only_the_exception_type

from statsig_ai import (
    GenAICaptureOptions,
    Prompt,
    PromptVersion,
    StatsigAI,
    StatsigCreateConfig,
    StatsigOptions,
    StatsigSpanProcessor,
    StatsigUser,
    start_workflow,
    statsig_environment,
    statsig_user_context,
    WrapOpenAIOptions,
    wrap,
    wrap_anthropic,
    wrap_openai,
)
from statsig_ai.otel.conventions import (
    STATSIG_ATTR_ACTIVITY_ID,
    STATSIG_ATTR_CUSTOM_IDS,
    STATSIG_ATTR_ENVIRONMENT,
    STATSIG_ATTR_GEN_AI_SPAN_TYPE,
    STATSIG_ATTR_LLM_PROMPT_NAME,
    STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES,
    STATSIG_ATTR_LLM_PROMPT_VERSION_ID,
    STATSIG_ATTR_SPAN_LLM_ROOT,
    STATSIG_ATTR_SPAN_TYPE,
    STATSIG_ATTR_USER_ID,
    STATSIG_SPAN_LLM_ROOT_VALUE,
    StatsigGenAISpanType,
    StatsigSpanType,
)
from statsig_ai.otel.singleton import OtelSingleton
from statsig_ai.statsig_ai_base import StatsigAttachConfig

from mock_anthropic import MockAnthropic, stream_events_for
from mock_openai import DefaultMockResponses, MockOpenAI
from mock_scrapi import MockScrapi
from utils import get_test_data_resource


class Tracing:
    def __init__(self, processor: StatsigSpanProcessor, exporter: InMemorySpanExporter) -> None:
        self._processor = processor
        self._exporter = exporter

    def spans(self) -> List[ReadableSpan]:
        self._processor.force_flush()
        return list(self._exporter.get_finished_spans())

    def span(self, name: str) -> ReadableSpan:
        [span] = [s for s in self.spans() if s.name == name]
        return span

    def attrs(self, name: str) -> Dict[str, Any]:
        return dict(self.span(name).attributes or {})


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    processor = StatsigSpanProcessor(exporter)
    provider = TracerProvider()
    provider.add_span_processor(processor)

    original_instance = OtelSingleton._instance
    OtelSingleton._instance = OtelSingleton(provider)
    result = Tracing(processor, exporter)

    yield result

    OtelSingleton._instance = original_instance
    provider.shutdown()


class LogEventSpy:
    """The Statsig instance of a shared StatsigAI. Records every log_event call."""

    def __init__(self) -> None:
        self.calls: List[Any] = []

    def log_event(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append((args, kwargs))


@pytest.fixture
def shared_statsig():
    """A shared StatsigAI attached to a LogEventSpy."""
    original = StatsigAI._statsig_ai_shared_instance
    spy = LogEventSpy()
    StatsigAI.remove_shared()
    StatsigAI.new_shared(StatsigAttachConfig(statsig=spy))  # type: ignore[arg-type]
    yield spy
    StatsigAI._statsig_ai_shared_instance = original


@pytest.fixture
def statsig_server(httpserver: HTTPServer):
    """A shared StatsigAI that sends its events to a mock /v1/log_event endpoint."""
    mock_scrapi = MockScrapi(httpserver)
    mock_scrapi.stub(
        "/v2/download_config_specs/secret-key.json",
        response=get_test_data_resource("eval_proj_dcs.json"),
        method="GET",
    )
    mock_scrapi.stub("/v1/log_event", response='{"success": true}', method="POST")
    options = StatsigOptions(
        specs_url=mock_scrapi.url_for_endpoint("/v2/download_config_specs"),
        log_event_url=mock_scrapi.url_for_endpoint("/v1/log_event"),
    )

    original = StatsigAI._statsig_ai_shared_instance
    StatsigAI.remove_shared()
    statsig_ai = StatsigAI.new_shared(
        StatsigCreateConfig(sdk_key="secret-key", statsig_options=options)
    )
    statsig_ai.initialize()

    yield statsig_ai, mock_scrapi

    statsig_ai.shutdown()
    StatsigAI._statsig_ai_shared_instance = original


class AsyncMockOpenAI:
    def __init__(self) -> None:
        self.chat = self.ChatNamespace()

    class ChatNamespace:
        class CompletionsNamespace:
            async def create(self, *args, **kwargs):
                await asyncio.sleep(0)
                return DefaultMockResponses.chat_completion

        def __init__(self) -> None:
            self.completions = self.CompletionsNamespace()


def ask(client, model: str):
    return client.chat.completions.create(model=model, messages=[])


def llm_root_by_span(tracing: Tracing) -> Dict[str, Optional[str]]:
    return {
        span.name: (span.attributes or {}).get(STATSIG_ATTR_SPAN_LLM_ROOT)
        for span in tracing.spans()
    }


class FakeDynamicConfig:
    def __init__(self, name: str, values: Dict[str, Any]) -> None:
        self.name = name
        self._values = values

    def get_string(self, key: str, fallback: str) -> str:
        return self._values.get(key, fallback)

    def get_array(self, key: str, fallback: list) -> list:
        return self._values.get(key, fallback)


def make_version(version_id: str, name: str) -> PromptVersion:
    config = FakeDynamicConfig(
        f"prompt_config:{version_id}",
        {"name": name, "prompts": [{"role": "user", "content": "Answer: {{input}}"}]},
    )
    return PromptVersion(config, True)  # type: ignore[arg-type]


# Ported from the Node SDK's wrap-call tests.


def test_records_tool_metadata_and_user_attributes_for_sync_functions(tracing):
    user = StatsigUser(user_id="user-123", custom_ids={"team": "infra"})
    wrapped = wrap(
        lambda: "ok",
        type="tool",
        name="search",
        tool_type="retrieval",
        user=user,
        attributes={"custom.attr": "provided"},
    )

    assert wrapped() == "ok"

    [span] = tracing.spans()
    assert span.name == "execute_tool"
    assert span.status.status_code == StatusCode.OK
    attrs = dict(span.attributes or {})
    assert attrs[STATSIG_ATTR_SPAN_TYPE] == StatsigSpanType.GEN_AI
    assert attrs[STATSIG_ATTR_GEN_AI_SPAN_TYPE] == StatsigGenAISpanType.TOOL
    assert attrs["statsig.gen_ai.tool.name"] == "search"
    assert attrs["gen_ai.tool.type"] == "retrieval"
    assert attrs["custom.attr"] == "provided"
    assert attrs[STATSIG_ATTR_USER_ID] == "user-123"
    assert attrs[STATSIG_ATTR_CUSTOM_IDS] == json.dumps({"team": "infra"}, separators=(",", ":"))


@pytest.mark.asyncio
async def test_marks_spans_as_errors_when_wrapped_async_functions_raise(tracing):
    error = ValueError("bad news")

    async def embed():
        await asyncio.sleep(0)
        raise error

    wrapped = wrap(embed, type="workflow", name="embedding")

    with pytest.raises(ValueError, match="bad news"):
        await wrapped()

    [span] = tracing.spans()
    assert span.name == "invoke_workflow"
    assert span.status.status_code == StatusCode.ERROR
    attrs = dict(span.attributes or {})
    assert attrs["statsig.gen_ai.workflow.name"] == "embedding"
    assert attrs[STATSIG_ATTR_GEN_AI_SPAN_TYPE] == StatsigGenAISpanType.WORKFLOW
    assert [e.name for e in span.events] == ["exception"]
    assert_only_the_exception_type(span, error)


def test_start_workflow_adds_llm_root_attribute_and_forwards_custom_attributes(tracing):
    with start_workflow("outer-workflow", attributes={"env.stage": "staging"}) as span:
        result = "done"

    assert result == "done"
    [finished] = tracing.spans()
    assert finished.name == "invoke_workflow"
    assert finished.context.span_id == span.get_span_context().span_id
    attrs = dict(finished.attributes or {})
    assert attrs["env.stage"] == "staging"
    assert attrs[STATSIG_ATTR_SPAN_LLM_ROOT] == STATSIG_SPAN_LLM_ROOT_VALUE
    assert attrs[STATSIG_ATTR_GEN_AI_SPAN_TYPE] == StatsigGenAISpanType.WORKFLOW
    assert attrs["statsig.gen_ai.workflow.name"] == "outer-workflow"


def test_marks_only_llm_calls_made_outside_a_workflow_as_the_llm_root(tracing):
    client = wrap_openai(MockOpenAI())

    ask(client, "standalone")

    @wrap(type="workflow", name="agent-turn")
    def agent_turn():
        ask(client, "first-round")
        wrap(lambda: ask(client, "in-tool"), type="tool", name="lookup")()
        ask(client, "final-round")

    agent_turn()

    assert llm_root_by_span(tracing) == {
        "chat standalone": STATSIG_SPAN_LLM_ROOT_VALUE,
        "chat first-round": None,
        "chat in-tool": None,
        "chat final-round": None,
        "execute_tool": None,
        "invoke_workflow": None,
    }


def test_tags_workflow_spans_with_the_active_version_and_the_variables_rendered_inside(tracing):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))

    with prompt.with_live():
        with start_workflow("agent-turn", capture_template_variables=True):
            version.get_prompt_messages({"input": "Hi"})
            wrap(lambda: "ok", type="tool", name="lookup", capture_template_variables=True)()

    workflow = tracing.attrs("invoke_workflow")
    tool = tracing.attrs("execute_tool")
    assert workflow[STATSIG_ATTR_LLM_PROMPT_NAME] == "support_agent"
    assert workflow[STATSIG_ATTR_LLM_PROMPT_VERSION_ID] == "version-3"
    assert workflow[STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES] == '{"input":"Hi"}'
    assert tool[STATSIG_ATTR_LLM_PROMPT_VERSION_ID] == "version-3"
    assert STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES not in tool


@pytest.mark.parametrize("options", [{}, {"capture_template_variables": False}])
def test_wrap_workflow_spans_leave_template_variables_off_without_input_capture(
    tracing, options
):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))

    with prompt.with_live():
        wrap(
            lambda: version.get_prompt_messages({"input": "Hi"}),
            type="workflow",
            name="agent-turn",
            **options,
        )()

    workflow = tracing.attrs("invoke_workflow")
    assert workflow[STATSIG_ATTR_LLM_PROMPT_VERSION_ID] == "version-3"
    assert STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES not in workflow


@pytest.mark.parametrize("options", [{}, {"capture_template_variables": False}])
def test_start_workflow_leaves_template_variables_off_without_input_capture(tracing, options):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))

    with prompt.with_live():
        with start_workflow("agent-turn", **options):
            version.get_prompt_messages({"input": "Hi"})

    workflow = tracing.attrs("invoke_workflow")
    assert workflow[STATSIG_ATTR_LLM_PROMPT_VERSION_ID] == "version-3"
    assert STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES not in workflow


def test_wrap_workflow_spans_record_template_variables_on_opt_in(tracing):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))

    with prompt.with_live():
        wrap(
            lambda: version.get_prompt_messages({"input": "Hi"}),
            type="workflow",
            name="agent-turn",
            capture_template_variables=True,
        )()

    assert tracing.attrs("invoke_workflow")[STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES] == (
        '{"input":"Hi"}'
    )


ANTHROPIC_RESPONSE: Dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-test",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 3, "output_tokens": 1},
}


def openai_client(capture: GenAICaptureOptions):
    return wrap_openai(MockOpenAI(), WrapOpenAIOptions(capture))


def template_variables_by_span(tracing: Tracing) -> Dict[str, Optional[str]]:
    """Keyed by workflow name for workflow spans, and by span name for the others."""
    result: Dict[str, Optional[str]] = {}
    for span in tracing.spans():
        attrs = dict(span.attributes or {})
        key = attrs.get("statsig.gen_ai.workflow.name") or span.name
        result[str(key)] = attrs.get(STATSIG_ATTR_LLM_PROMPT_TEMPLATE_VARIABLES)
    return result


@pytest.mark.parametrize(
    "capture",
    [GenAICaptureOptions(capture_input_messages=True), GenAICaptureOptions(capture_all=True)],
    ids=["capture_input_messages", "capture_all"],
)
def test_workflow_spans_record_template_variables_when_a_model_call_inside_captures_input(
    tracing, capture
):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))
    client = openai_client(capture)

    def turn():
        version.get_prompt_messages({"input": "Hi"})
        ask(client, "gpt-4")

    with prompt.with_live():
        wrap(turn, type="workflow", name="agent-turn")()

    assert template_variables_by_span(tracing) == {
        "chat gpt-4": '{"input":"Hi"}',
        "agent-turn": '{"input":"Hi"}',
    }


def test_workflow_spans_follow_input_capture_of_anthropic_calls(tracing):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))
    capture = GenAICaptureOptions(capture_input_messages=True)
    client = wrap_anthropic(
        MockAnthropic(ANTHROPIC_RESPONSE, stream_events_for(ANTHROPIC_RESPONSE)),
        WrapOpenAIOptions(capture),
    )

    with prompt.with_live():
        with start_workflow("agent-turn"):
            version.get_prompt_messages({"input": "Hi"})
            client.messages.create(model="claude-test", max_tokens=10, messages=[])

    assert template_variables_by_span(tracing)["agent-turn"] == '{"input":"Hi"}'


def test_workflow_spans_leave_template_variables_off_when_the_model_calls_capture_no_input(
    tracing,
):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))
    client = openai_client(GenAICaptureOptions(capture_output_messages=True))

    with prompt.with_live():
        with start_workflow("agent-turn"):
            version.get_prompt_messages({"input": "Hi"})
            ask(client, "gpt-4")

    assert template_variables_by_span(tracing) == {"chat gpt-4": None, "agent-turn": None}


def test_capture_template_variables_false_overrides_input_capture(tracing):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))
    client = openai_client(GenAICaptureOptions(capture_all=True))

    with prompt.with_live():
        with start_workflow("agent-turn", capture_template_variables=False):
            version.get_prompt_messages({"input": "Hi"})
            ask(client, "gpt-4")

    assert template_variables_by_span(tracing) == {
        "chat gpt-4": '{"input":"Hi"}',
        "agent-turn": None,
    }
    assert tracing.attrs("invoke_workflow")[STATSIG_ATTR_LLM_PROMPT_VERSION_ID] == "version-3"


def test_follows_input_capture_in_the_workflows_around_a_model_call_not_beside_it(tracing):
    version = make_version("version-3", "v3")
    prompt = Prompt("support_agent", version, [], StatsigUser(user_id="user-1"))
    client = openai_client(GenAICaptureOptions(capture_input_messages=True))
    inner = wrap(lambda: ask(client, "gpt-4"), type="workflow", name="inner")

    with prompt.with_live():
        with start_workflow("outer"):
            version.get_prompt_messages({"input": "Hi"})
            wrap(lambda: "ok", type="workflow", name="no-calls")()
            wrap(inner, type="tool", name="lookup")()

    assert template_variables_by_span(tracing) == {
        "no-calls": None,
        "chat gpt-4": '{"input":"Hi"}',
        "inner": '{"input":"Hi"}',
        "execute_tool": None,
        "outer": '{"input":"Hi"}',
    }


def test_sets_statsig_context_with_user_and_activity_id(tracing):
    user = StatsigUser(user_id="test-user-123", custom_ids={"sessionID": "session-456"})
    wrapped = wrap(
        lambda: "success", type="tool", name="test-tool", user=user, activity_id="activity-789"
    )

    assert wrapped() == "success"

    [span] = tracing.spans()
    assert span.name == "execute_tool"
    assert span.status.status_code == StatusCode.OK
    attrs = dict(span.attributes or {})
    assert attrs[STATSIG_ATTR_USER_ID] == "test-user-123"
    assert json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS]) == {
        "sessionID": "session-456",
        STATSIG_ATTR_ACTIVITY_ID: "activity-789",
    }


def test_sets_statsig_context_with_only_activity_id(tracing):
    wrapped = wrap(lambda: "done", type="workflow", name="test-workflow", activity_id="activity-1")

    assert wrapped() == "done"

    attrs = tracing.attrs("invoke_workflow")
    assert STATSIG_ATTR_USER_ID not in attrs
    assert json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS]) == {STATSIG_ATTR_ACTIVITY_ID: "activity-1"}


def test_sets_statsig_context_with_only_user(tracing):
    wrapped = wrap(
        lambda: "result", type="tool", name="test-tool", user=StatsigUser(user_id="user-only-456")
    )

    assert wrapped() == "result"

    attrs = tracing.attrs("execute_tool")
    assert attrs[STATSIG_ATTR_USER_ID] == "user-only-456"
    assert STATSIG_ATTR_ACTIVITY_ID not in attrs
    assert STATSIG_ATTR_CUSTOM_IDS not in attrs


@pytest.mark.asyncio
async def test_propagates_statsig_context_in_async_wrapped_functions(tracing):
    client = wrap_openai(AsyncMockOpenAI())

    async def run():
        await asyncio.sleep(0.01)
        await ask(client, "gpt-4")
        return "async-result"

    wrapped = wrap(
        run,
        type="workflow",
        name="async-workflow",
        user=StatsigUser(user_id="async-user-789"),
        activity_id="async-activity-999",
    )

    assert await wrapped() == "async-result"

    expected_custom_ids = {STATSIG_ATTR_ACTIVITY_ID: "async-activity-999"}
    for name in ["invoke_workflow", "chat gpt-4"]:
        attrs = tracing.attrs(name)
        assert attrs[STATSIG_ATTR_USER_ID] == "async-user-789"
        assert json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS]) == expected_custom_ids
    assert tracing.span("invoke_workflow").status.status_code == StatusCode.OK


# Python forms: decorators, async functions and context managers.


def test_decorator_form_records_each_call_and_keeps_the_function_metadata(tracing):
    @wrap(type="tool", name="search", tool_type="retrieval")
    def search(query: str, *, limit: int = 3) -> List[str]:
        """Searches the index."""
        return [query] * limit

    assert search.__name__ == "search"
    assert search.__doc__ == "Searches the index."
    assert search("q", limit=2) == ["q", "q"]
    assert search("r") == ["r", "r", "r"]

    spans = tracing.spans()
    assert [s.name for s in spans] == ["execute_tool", "execute_tool"]
    for span in spans:
        assert (span.attributes or {})["statsig.gen_ai.tool.name"] == "search"
    assert spans[0].context.trace_id != spans[1].context.trace_id


@pytest.mark.asyncio
async def test_async_decorator_ends_the_span_after_the_await(tracing):
    @wrap(type="tool", name="fetch")
    async def fetch(url: str) -> str:
        await asyncio.sleep(0.02)
        return url.upper()

    assert inspect.iscoroutinefunction(fetch)
    assert fetch.__name__ == "fetch"
    assert await fetch("a") == "A"

    span = tracing.span("execute_tool")
    assert span.status.status_code == StatusCode.OK
    assert span.end_time is not None and span.start_time is not None
    assert span.end_time - span.start_time >= 20_000_000


@pytest.mark.asyncio
async def test_a_plain_function_returning_a_coroutine_keeps_the_span_open_until_awaited(tracing):
    client = wrap_openai(AsyncMockOpenAI())

    @wrap(type="workflow", name="turn")
    async def turn():
        return await wrap(lambda: ask(client, "in-tool"), type="tool", name="lookup")()

    result = await turn()

    assert result == DefaultMockResponses.chat_completion
    workflow = tracing.span("invoke_workflow")
    tool = tracing.span("execute_tool")
    model = tracing.span("chat in-tool")
    assert tool.parent is not None and tool.parent.span_id == workflow.context.span_id
    assert model.parent is not None and model.parent.span_id == tool.context.span_id
    assert tool.status.status_code == StatusCode.OK
    assert tool.end_time is not None and model.end_time is not None
    assert tool.end_time >= model.end_time


def test_sync_errors_are_recorded_and_reraised(tracing):
    error = RuntimeError("boom")

    @wrap(type="tool", name="explode")
    def explode():
        raise error

    with pytest.raises(RuntimeError, match="boom"):
        explode()

    span = tracing.span("execute_tool")
    # Like the Node SDK, the type is only in the exception event.
    assert "exception.type" not in (span.attributes or {})
    assert_only_the_exception_type(span, error)


def test_sync_errors_are_recorded_with_the_message_with_capture_exception_details(tracing):
    error = RuntimeError("boom")

    @wrap(type="tool", name="explode", capture_exception_details=True)
    def explode():
        raise error

    with pytest.raises(RuntimeError, match="boom"):
        explode()

    span = tracing.span("execute_tool")
    # Like the Node SDK, the type and message are only in the exception event.
    assert "exception.type" not in (span.attributes or {})
    assert "exception.message" not in (span.attributes or {})
    assert_exception_details(span, error)


@pytest.mark.parametrize("capture_exception_details", [None, False, True])
@pytest.mark.asyncio
async def test_async_workflow_errors_record_details_only_on_opt_in(
    tracing, capture_exception_details
):
    error = LookupError("no account for jane@example.com")
    options: Dict[str, Any] = (
        {}
        if capture_exception_details is None
        else {"capture_exception_details": capture_exception_details}
    )

    @wrap(type="workflow", name="lookup", **options)
    async def lookup():
        await asyncio.sleep(0)
        raise error

    with pytest.raises(LookupError):
        await lookup()

    span = tracing.span("invoke_workflow")
    if capture_exception_details:
        assert_exception_details(span, error)
    else:
        assert_only_the_exception_type(span, error)


@pytest.mark.parametrize("capture_exception_details", [False, True])
@pytest.mark.asyncio
async def test_a_coroutine_returned_by_a_plain_function_records_details_only_on_opt_in(
    tracing, capture_exception_details
):
    error = LookupError("no account for jane@example.com")

    async def lookup():
        raise error

    wrapped = wrap(
        lambda: lookup(),  # pylint: disable=unnecessary-lambda
        type="tool",
        name="lookup",
        capture_exception_details=capture_exception_details,
    )

    with pytest.raises(LookupError):
        await wrapped()

    span = tracing.span("execute_tool")
    if capture_exception_details:
        assert_exception_details(span, error)
    else:
        assert_only_the_exception_type(span, error)


def test_start_workflow_records_exceptions_and_lets_them_propagate(tracing):
    error = KeyError("missing")
    with pytest.raises(KeyError):
        with start_workflow("turn"):
            raise error

    span = tracing.span("invoke_workflow")
    assert [e.name for e in span.events] == ["exception"]
    assert_only_the_exception_type(span, error)


def test_start_workflow_records_the_message_with_capture_exception_details(tracing):
    error = KeyError("missing")
    with pytest.raises(KeyError):
        with start_workflow("turn", capture_exception_details=True):
            raise error

    span = tracing.span("invoke_workflow")
    assert_exception_details(span, error)


def test_start_workflow_sets_the_statsig_context(tracing):
    client = wrap_openai(MockOpenAI())
    user = StatsigUser(user_id="user-1", custom_ids={"org": "acme"})

    with start_workflow("turn", user=user, activity_id="activity-1"):
        ask(client, "gpt-4")

    expected_custom_ids = {"org": "acme", STATSIG_ATTR_ACTIVITY_ID: "activity-1"}
    for name in ["invoke_workflow", "chat gpt-4"]:
        attrs = tracing.attrs(name)
        assert attrs[STATSIG_ATTR_USER_ID] == "user-1"
        assert json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS]) == expected_custom_ids


@pytest.mark.asyncio
async def test_start_workflow_works_inside_async_functions(tracing):
    client = wrap_openai(AsyncMockOpenAI())

    @wrap(type="tool", name="lookup")
    async def lookup(model: str):
        return await ask(client, model)

    with start_workflow("turn"):
        await asyncio.gather(lookup("a"), lookup("b"))

    workflow = tracing.span("invoke_workflow")
    tools = [s for s in tracing.spans() if s.name == "execute_tool"]
    assert len(tools) == 2
    for tool in tools:
        assert tool.parent is not None and tool.parent.span_id == workflow.context.span_id
    tool_ids = {tool.context.span_id for tool in tools}
    for name in ["chat a", "chat b"]:
        model = tracing.span(name)
        assert model.parent is not None and model.parent.span_id in tool_ids
    assert llm_root_by_span(tracing) == {
        "chat a": None,
        "chat b": None,
        "execute_tool": None,
        "invoke_workflow": STATSIG_SPAN_LLM_ROOT_VALUE,
    }


def test_wrap_spans_get_the_environment_and_user_context(tracing):
    with statsig_environment("staging"):
        with statsig_user_context(StatsigUser(user_id="ctx-user", custom_ids={"org": "acme"})):
            wrap(lambda: None, type="tool", name="lookup")()

    attrs = tracing.attrs("execute_tool")
    assert attrs[STATSIG_ATTR_ENVIRONMENT] == "staging"
    assert attrs[STATSIG_ATTR_USER_ID] == "ctx-user"
    assert json.loads(attrs[STATSIG_ATTR_CUSTOM_IDS]) == {"org": "acme"}


def test_logs_no_gen_ai_event_per_call(tracing, shared_statsig):
    client = wrap_openai(MockOpenAI())
    lookup = wrap(lambda: ask(client, "gpt-4"), type="tool", name="lookup")

    lookup()
    lookup()

    # Each call is only a span. Only model call spans name a provider.
    spans = tracing.spans()
    assert [span.name for span in spans] == [
        "chat gpt-4",
        "execute_tool",
        "chat gpt-4",
        "execute_tool",
    ]
    model, tool, *_ = spans
    assert (model.attributes or {})["gen_ai.provider.name"] == "openai"
    assert "gen_ai.provider.name" not in (tool.attributes or {})
    assert shared_statsig.calls == []


def test_sends_span_attributes_only_through_the_span_exporter_not_as_statsig_events(
    tracing, statsig_server
):
    statsig_ai, mock_scrapi = statsig_server
    client = openai_client(GenAICaptureOptions(capture_all=True))
    failing_client = wrap_openai(
        MockOpenAI(error=RuntimeError("rate limited")),
        WrapOpenAIOptions(GenAICaptureOptions(capture_all=True)),
    )

    def fails():
        raise RuntimeError("bad news")

    def turn():
        wrap(lambda: "ok", type="tool", name="lookup")()
        client.chat.completions.create(
            model="gpt-test", messages=[{"role": "user", "content": "Is checkout on?"}]
        )
        with pytest.raises(RuntimeError, match="rate limited"):
            ask(failing_client, "gpt-fail")
        with pytest.raises(RuntimeError, match="bad news"):
            wrap(fails, type="tool", name="fails")()
        with pytest.raises(RuntimeError, match="bad news"):
            wrap(fails, type="tool", name="fails_with_details", capture_exception_details=True)()

    wrap(turn, type="workflow", name="agent-turn", attributes={"custom.attr": "provided"})()
    with pytest.raises(KeyError):
        with start_workflow("failed-turn", capture_exception_details=True):
            raise KeyError("missing")

    spans = tracing.spans()
    assert sorted(span.name for span in spans) == [
        "chat gpt-fail",
        "chat gpt-test",
        "execute_tool",
        "execute_tool",
        "execute_tool",
        "invoke_workflow",
        "invoke_workflow",
    ]
    # The content is on the spans, for the exporter.
    assert "Is checkout on?" in tracing.attrs("chat gpt-test")["gen_ai.input.messages"]
    [turn_span] = [
        span
        for span in spans
        if (span.attributes or {}).get("statsig.gen_ai.workflow.name") == "agent-turn"
    ]
    assert (turn_span.attributes or {})["custom.attr"] == "provided"
    # So are the failures, with the message only where it was opted in.
    failed = sorted(
        (
            span.name,
            (span.attributes or {}).get("statsig.gen_ai.tool.name")
            or (span.attributes or {}).get("statsig.gen_ai.workflow.name"),
            span.status.description,
        )
        for span in spans
        if span.status.status_code == StatusCode.ERROR
    )
    assert failed == [
        ("chat gpt-fail", None, "rate limited"),
        ("execute_tool", "fails", None),
        ("execute_tool", "fails_with_details", "bad news"),
        ("invoke_workflow", "failed-turn", "'missing'"),
    ]

    statsig_ai.flush_events()
    assert mock_scrapi.get_logged_events() == []


def test_does_not_warn_about_a_missing_shared_statsig_ai_when_a_span_ends(tracing, caplog):
    original = StatsigAI._statsig_ai_shared_instance
    StatsigAI.remove_shared()
    try:
        with caplog.at_level(logging.WARNING):
            wrap(lambda: "ok", type="tool", name="lookup")()
            ask(openai_client(GenAICaptureOptions()), "gpt-4")
    finally:
        StatsigAI._statsig_ai_shared_instance = original

    assert len(tracing.spans()) == 2
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_model_calls_inside_a_workflow_are_its_children(tracing):
    client = wrap_openai(MockOpenAI())

    with start_workflow("outer"):
        wrap(lambda: ask(client, "in-workflow"), type="workflow", name="inner")()

    workflows = {
        (s.attributes or {})["statsig.gen_ai.workflow.name"]: s
        for s in tracing.spans()
        if s.name == "invoke_workflow"
    }
    outer, inner = workflows["outer"], workflows["inner"]
    model = tracing.span("chat in-workflow")
    assert inner.parent is not None and inner.parent.span_id == outer.context.span_id
    assert model.parent is not None and model.parent.span_id == inner.context.span_id
    assert model.context.trace_id == outer.context.trace_id
    assert outer.parent is None


# LLM root


def test_a_model_call_on_its_own_is_the_llm_root(tracing):
    ask(wrap_openai(MockOpenAI()), "gpt-4")

    assert llm_root_by_span(tracing) == {"chat gpt-4": STATSIG_SPAN_LLM_ROOT_VALUE}


def test_a_model_call_inside_a_workflow_is_not_the_llm_root(tracing):
    client = wrap_openai(MockOpenAI())

    wrap(lambda: ask(client, "gpt-4"), type="workflow", name="turn")()

    assert llm_root_by_span(tracing) == {"chat gpt-4": None, "invoke_workflow": None}


def test_a_model_call_inside_a_tool_alone_is_the_llm_root(tracing):
    client = wrap_openai(MockOpenAI())

    wrap(lambda: ask(client, "gpt-4"), type="tool", name="lookup")()

    assert llm_root_by_span(tracing) == {
        "chat gpt-4": STATSIG_SPAN_LLM_ROOT_VALUE,
        "execute_tool": None,
    }


def test_start_workflow_is_the_llm_root_and_model_calls_inside_it_are_not(tracing):
    client = wrap_openai(MockOpenAI())

    with start_workflow("turn"):
        ask(client, "first")
        wrap(lambda: ask(client, "in-tool"), type="tool", name="lookup")()

    assert llm_root_by_span(tracing) == {
        "chat first": None,
        "chat in-tool": None,
        "execute_tool": None,
        "invoke_workflow": STATSIG_SPAN_LLM_ROOT_VALUE,
    }


def test_rejects_an_unknown_type():
    with pytest.raises(ValueError, match="workflow"):
        wrap(lambda: None, type="agent", name="x")  # type: ignore[call-overload]
