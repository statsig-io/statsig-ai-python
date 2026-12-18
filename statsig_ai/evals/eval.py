import asyncio
import contextvars
import functools
import inspect
import logging
import os
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import json
import requests
from opentelemetry import context as otel_context
from opentelemetry import trace
from tqdm.auto import tqdm

from ..otel.conventions import (
    STATSIG_ATTR_EVAL_NAME,
    STATSIG_ATTR_EVAL_RECORD_INDEX,
    STATSIG_ATTR_EVAL_RUN_NAME,
    STATSIG_ATTR_EVAL_SCORER_NAME,
)
from ..otel.environment_context import statsig_environment
from ..otel.singleton import OtelSingleton
from ..wrappers.wrap_call import start_workflow, wrap
from .serializable_data_class import SerializableDataClass
from .eval_types import (
    EvalDataRecord,
    EvalHook,
    EvalResult,
    EvalResultMetadata,
    EvalResultRecordWithMetadata,
    EvalScorerArgs,
    Input,
    ScorerFnMap,
    Scorer,
    Output,
    Score,
    ScoreWithMetadata,
    EvalData,
    EvalTask,
    EvalScorer,
    EvalParameters,
    _DataclassOrDictEvalDataRecord,
    EvalResultRecord,
    SummaryScorerFn,
)
from .statsig_dataset import StatsigDataset


T = TypeVar("T")

_statsig_async_context_warning_shown = False

# Output recorded for a record whose task failed, as in the Node SDK.
_TASK_ERROR_OUTPUT = "[Error]"


async def to_async_iter(iterable: Iterable[T]) -> AsyncIterator[T]:
    for item in iterable:
        yield item


def _normalize_record(
    record: _DataclassOrDictEvalDataRecord,
) -> EvalDataRecord[Input, Output]:
    """Convert a dict or dataclass record into EvalDataRecord."""
    if isinstance(record, EvalDataRecord):
        return record

    if isinstance(record, dict):
        return EvalDataRecord(
            input=cast(Input, record.get("input")),
            category=record.get("category"),
            expected=cast(Optional[Output], record.get("expected")),
            row_id=record.get("row_id"),
        )

    raise TypeError(f"Invalid data record type: {type(record)}")


async def _normalize_into_data_iterator(
    data: EvalData,
) -> AsyncIterator[EvalDataRecord[Input, Output]]:
    data_iterator: Any = data
    if inspect.isclass(data_iterator):
        data_iterator = data_iterator()

    if inspect.isfunction(data_iterator) or inspect.isroutine(data_iterator):
        data_iterator = data_iterator()

    if inspect.iscoroutine(data_iterator) or inspect.isawaitable(data_iterator):
        data_iterator = await data_iterator

    if not inspect.isasyncgen(data_iterator):
        data_iterator = to_async_iter(data_iterator)

    async for record in data_iterator:
        yield _normalize_record(record)


def _assert_dataset_row_ids(records: List[EvalDataRecord[Input, Output]]) -> None:
    """Checked before any task runs: the API rejects a run on a dataset whose
    results don't each name a different row of it."""
    seen = set()
    for index, record in enumerate(records):
        if not record.row_id:
            raise ValueError(
                f"[Statsig] data[{index}] needs a row_id when the eval names a dataset."
            )
        if record.row_id in seen:
            raise ValueError(
                f"[Statsig] data[{index}] repeats row_id {record.row_id}; "
                "each record needs its own dataset row."
            )
        seen.add(record.row_id)


def _normalize_scorers(scorers: EvalScorer) -> ScorerFnMap[Input, Output]:
    scorers_dict = scorers if isinstance(scorers, dict) else {"Grader": scorers}
    for name, scorer in scorers_dict.items():
        if inspect.isclass(scorer):
            scorers_dict[name] = cast(Scorer[Input, Output], scorer())
    return scorers_dict


def _normalize_score_value(score_value: Score) -> float:
    """Convert a score to a consistent float value."""
    if isinstance(score_value, ScoreWithMetadata):
        # Extract the score from ScoreWithMetadata
        return _normalize_score_value(score_value.score)
    if isinstance(score_value, bool):
        return 1.0 if score_value else 0.0
    if isinstance(score_value, (int, float)):
        return float(score_value)
    logging.warning("[Statsig] Invalid score type: %s", type(score_value))
    try:
        return float(score_value)
    except (ValueError, TypeError):
        return 0.0


def _resolve_parameters(parameters: Optional[EvalParameters]) -> EvalParameters:
    """
    Resolve each pydantic field to its default. Other values are kept as is. Without
    parameters, tasks get an empty dict, as in the Node SDK.
    """
    if parameters is None:
        return {}
    try:
        from pydantic.fields import FieldInfo  # pylint: disable=import-outside-toplevel
    except ImportError:
        return dict(parameters)

    resolved: EvalParameters = {}
    for param, value in parameters.items():
        if isinstance(value, FieldInfo):
            if value.is_required():
                raise ValueError(f"[Statsig] Parameter '{param}' needs a default value.")
            resolved[param] = value.get_default(call_default_factory=True)
        else:
            resolved[param] = value
    return resolved


def _stringify_payload_value(value: Any) -> str:
    """The API only accepts strings for these values, so others are sent as JSON."""
    if isinstance(value, str):
        return value
    try:
        # Compact and unescaped, as JSON.stringify writes it in the Node SDK.
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _serialize_score(score: ScoreWithMetadata) -> Dict[str, Any]:
    serialized: Dict[str, Any] = {"score": score.score}
    if score.metadata is not None:
        serialized["metadata"] = {
            key: _stringify_payload_value(value) for key, value in score.metadata.items()
        }
    return serialized


def _serialize_record(record: EvalResultRecordWithMetadata[Input, Output]) -> Dict[str, Any]:
    serialized: Dict[str, Any] = {
        "input": "" if record.input is None else _stringify_payload_value(record.input),
        "output": "" if record.output is None else _stringify_payload_value(record.output),
        "scores": {name: _serialize_score(score) for name, score in record.scores.items()},
        "error": bool(record.error),
    }
    if record.expected is not None:
        serialized["expected"] = _stringify_payload_value(record.expected)
    serialized.update(_serialize_record_ids_and_measurements(record))
    return serialized


def _serialize_scores_only_record(
    record: EvalResultRecordWithMetadata[Input, Output],
) -> Dict[str, Any]:
    """
    A record without its text, for `send_content=False`. The API requires input and
    output, so they're empty strings. Fields are copied one by one, so expected values,
    scorer metadata and anything else a record carries aren't sent.
    """
    serialized: Dict[str, Any] = {
        "input": "",
        "output": "",
        "scores": {name: {"score": score.score} for name, score in record.scores.items()},
        "error": bool(record.error),
    }
    serialized.update(_serialize_record_ids_and_measurements(record))
    return serialized


def _serialize_record_ids_and_measurements(
    record: EvalResultRecordWithMetadata[Input, Output],
) -> Dict[str, Any]:
    """
    The category, IDs, latency and tokens of a record, each only when it's set. Also sent
    with `send_content=False`, so nothing the task read or wrote belongs here.
    """
    serialized: Dict[str, Any] = {}
    if record.category is not None:
        serialized["category"] = SerializableDataClass._serialize_value(record.category)
    if record.row_id is not None:
        serialized["rowID"] = record.row_id
    if record.trace_id is not None:
        serialized["traceID"] = record.trace_id
    if record.span_id is not None:
        serialized["spanID"] = record.span_id
    if record.latency_ms is not None:
        serialized["latencyMs"] = record.latency_ms
    if record.input_tokens is not None:
        serialized["inputTokens"] = record.input_tokens
    if record.output_tokens is not None:
        serialized["outputTokens"] = record.output_tokens
    return serialized


def _send_eval_results(
    name: str,
    records: List[EvalResultRecordWithMetadata[Input, Output]],
    api_key: str,
    eval_run_name: Optional[str],
    summary_scores: Optional[Dict[str, float]],
    parameters: Optional[EvalParameters],
    dataset: Optional[str],
    send_content: bool = True,
) -> None:
    """Send eval results to Statsig API (synchronous, using requests).

    With `send_content=False`, each result is sent without its input, output, expected
    value and scorer metadata.
    """

    url = f"https://api.statsig.com/console/v1/evals/send_results/{urllib.parse.quote(name)}"
    headers = {
        "Content-Type": "application/json",
        "STATSIG-API-KEY": api_key,
    }

    try:
        serialize = _serialize_record if send_content else _serialize_scores_only_record
        payload: Dict[str, Any] = {"results": [serialize(record) for record in records]}
        if eval_run_name:
            payload["name"] = eval_run_name
        if dataset is not None:
            payload["dataset"] = dataset
        if summary_scores:
            payload["summaryScores"] = summary_scores
        if parameters:
            payload["parameters"] = {
                param: _stringify_payload_value(value) for param, value in parameters.items()
            }
    except Exception as err:
        logging.error("[Statsig] Failed to serialize eval results: %s", err)
        return

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=10)
        if response.ok:
            logging.info(
                "[Statsig] Sent eval results (%d records): %s",
                len(records),
                response.reason,
            )
        else:
            logging.warning(
                "[Statsig] Failed to send eval results: %s %s - %s",
                response.status_code,
                response.reason,
                response.text,
            )
    except requests.RequestException as error:
        logging.error("[Statsig] Error sending eval results: %s", error)


def _run_summary_scorer(
    summary_scorer: Optional[SummaryScorerFn[Input, Output]],
    results: List[EvalResultRecord[Input, Output]],
) -> Optional[Dict[str, float]]:
    try:
        if summary_scorer:
            return summary_scorer(results)
        return None
    except Exception as err:
        logging.warning("[Statsig] Summary scorer failed: %s", err)
        return None


def _get_task_args(
    task: EvalTask[Input, Output], input_value: Input, hook: EvalHook
) -> Tuple[Any, ...]:
    num_args = len(inspect.signature(task).parameters)
    if num_args == 1:
        return (input_value,)
    if num_args >= 2:
        return (input_value, hook)
    raise TypeError(f"Invalid task signature: expected 1 or 2 parameters, got {num_args}")


def _elapsed_ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


async def _run_task(task: EvalTask[Input, Output], args: Tuple[Any, ...]) -> Tuple[Output, int]:
    """
    Run the task on one input. Returns its output and the whole milliseconds it took
    to produce it, by a monotonic clock. Exceptions propagate.
    """
    if inspect.iscoroutinefunction(task):
        start = time.perf_counter()
        output = await task(*args)
        return output, _elapsed_ms(start)

    def run_timed() -> Tuple[Output, int]:
        # Timed in the thread, so the wait for a free worker thread isn't counted.
        start = time.perf_counter()
        output = cast(Output, task(*args))
        return output, _elapsed_ms(start)

    # Unlike run_in_executor, to_thread copies the context into the thread, so the
    # model calls of a sync task join the record's trace and environment.
    return await asyncio.to_thread(run_timed)


async def _run_scorer(
    scorer_name: str,
    scorer: Scorer[Input, Output],
    output: Output,
    data_record: EvalDataRecord[Input, Output],
) -> ScoreWithMetadata:
    """Run a single scorer and return ScoreWithMetadata."""
    input_value = data_record.input
    try:
        args = EvalScorerArgs(
            input=input_value,
            output=output,
            expected=data_record.expected,
            category=data_record.category,
            row_id=data_record.row_id,
        )

        # Check for AsyncScorer protocol (has a score method)
        if hasattr(scorer, "score") and callable(getattr(scorer, "score", None)):
            score_method = getattr(scorer, "score")
            raw_score = score_method(args)
        elif callable(scorer):
            # SyncScorer or callable function
            scorer_fn = cast(
                Callable[[EvalScorerArgs[Input, Output]], Union[Score, Awaitable[Score]]], scorer
            )
            raw_score = scorer_fn(args)
        else:
            raise TypeError(f"Invalid scorer type: {type(scorer)}")

        if inspect.isawaitable(raw_score):
            raw_score = await raw_score

        if isinstance(raw_score, ScoreWithMetadata):
            return ScoreWithMetadata(
                score=_normalize_score_value(raw_score.score),
                metadata=raw_score.metadata
            )

        if isinstance(raw_score, dict):
            if "score" not in raw_score:
                raise ValueError(
                    f"Scorer '{scorer_name}' returned a dict without a 'score' key. "
                    f"Expected dict with {{'score': float, 'metadata': dict}} or a numeric value (int/float/bool)."
                )

            valid_keys = {"score", "metadata"}
            invalid_keys = set(raw_score.keys()) - valid_keys
            if invalid_keys:
                raise ValueError(
                    f"Scorer '{scorer_name}' returned a dict with invalid keys: {invalid_keys}. "
                    f"Only 'score' and 'metadata' keys are allowed"
                )

            return ScoreWithMetadata(
                score=_normalize_score_value(raw_score.get("score", 0.0)),
                metadata=raw_score.get("metadata")
            )

        if isinstance(raw_score, (int, float, bool)):
            return ScoreWithMetadata(score=_normalize_score_value(raw_score), metadata=None)

        raise TypeError(
            f"Scorer '{scorer_name}' returned invalid type: {type(raw_score).__name__}. "
            f"Expected one of: int, float, bool, dict with 'score' key, or ScoreWithMetadata object."
        )
    except Exception as err:
        logging.warning(
            "[Statsig] Scorer '%s' failed: %s | input=%r",
            scorer_name,
            err,
            input_value,
        )
        return ScoreWithMetadata(score=0.0, metadata=None)


def _get_active_span_ids() -> Tuple[Optional[str], Optional[str]]:
    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return None, None
    return trace.format_trace_id(span_context.trace_id), trace.format_span_id(span_context.span_id)


@contextmanager
def _start_record_trace(
    name: str, attributes: Mapping[str, Any]
) -> Iterator[Tuple[Optional[str], Optional[str]]]:
    """
    Runs the block in a new root workflow span, so every record gets its own trace
    even when Eval() is called inside another span. Only the active span is removed
    from the context; the user, prompt and environment stay. Yields the trace and
    span IDs of the record span. Record and scorer spans keep the template variables
    and the message and stack trace of an exception: they hold dataset inputs, not
    live user input, and a failed record sends Statsig no other reason for the failure.
    """
    token = otel_context.attach(trace.set_span_in_context(trace.INVALID_SPAN))
    try:
        with start_workflow(
            name,
            attributes=attributes,
            capture_template_variables=True,
            capture_exception_details=True,
        ):
            yield _get_active_span_ids()
    finally:
        otel_context.detach(token)


def _start_scorer_span(scorer_name: str, score: Callable[[], Awaitable[T]]) -> Awaitable[T]:
    return wrap(
        score,
        type="workflow",
        name=scorer_name,
        attributes={STATSIG_ATTR_EVAL_SCORER_NAME: scorer_name},
        capture_template_variables=True,
        capture_exception_details=True,
    )()


def _get_record_span_attributes(
    name: str, eval_run_name: Optional[str], record_index: int
) -> Dict[str, Any]:
    attributes: Dict[str, Any] = {
        STATSIG_ATTR_EVAL_NAME: name,
        STATSIG_ATTR_EVAL_RECORD_INDEX: record_index,
    }
    if eval_run_name is not None:
        attributes[STATSIG_ATTR_EVAL_RUN_NAME] = eval_run_name
    return attributes


async def _run_task_and_score_one_record(
    name: str,
    task: EvalTask[Input, Output],
    scorers: ScorerFnMap[Input, Output],
    data_record: EvalDataRecord[Input, Output],
    parameters: Optional[EvalParameters],
    record_span_attributes: Optional[Dict[str, Any]],
) -> EvalResultRecordWithMetadata[Input, Output]:
    """Run task and score for one record asynchronously.

    Runs the task first, then runs all scorers concurrently on the output, inside
    `statsig_environment("eval")`. With `record_span_attributes` (tracing is
    initialized), the record runs in its own trace and each scorer in a child span.
    The task's latency and the tokens it reported are kept on the result.
    - If task errors: all scores are 0, error flag is set, and there's no latency or tokens
    - If a scorer errors: that score is "0" (handled in _run_scorer)
    """
    trace_records = record_span_attributes is not None
    hook = EvalHook(parameters=parameters, category=data_record.category)
    task_args = _get_task_args(task, data_record.input, hook)
    output: Any = None
    scores: Dict[str, ScoreWithMetadata] = {}
    error = False
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    latency_ms: Optional[int] = None
    token_totals: Optional[Tuple[int, int]] = None

    async def run_task_and_scorers() -> None:
        nonlocal output, latency_ms, token_totals
        task_output, latency_ms = await _run_task(task, task_args)
        # Read once the output is ready, so tokens reported after that don't count.
        token_totals = hook._token_totals
        output = task_output

        def score(
            scorer_name: str, scorer_fn: Scorer[Input, Output]
        ) -> Awaitable[ScoreWithMetadata]:
            run = functools.partial(_run_scorer, scorer_name, scorer_fn, task_output, data_record)
            return _start_scorer_span(scorer_name, run) if trace_records else run()

        score_results = await asyncio.gather(
            *(score(scorer_name, scorer_fn) for scorer_name, scorer_fn in scorers.items())
        )
        scores.update(zip(scorers.keys(), score_results))

    try:
        with statsig_environment("eval"):
            if record_span_attributes is None:
                await run_task_and_scorers()
            else:
                with _start_record_trace(name, record_span_attributes) as (trace_id, span_id):
                    await run_task_and_scorers()
    except Exception as err:
        logging.warning("[Statsig] Task failed: %s | input=%r", err, data_record.input)
        if output is None:
            output = _TASK_ERROR_OUTPUT
        error = True
        # A failed record sends no latency or tokens, even ones reported before it raised.
        latency_ms = None
        token_totals = None
        scores = {
            scorer_name: ScoreWithMetadata(score=0.0, metadata=None) for scorer_name in scorers
        }

    input_tokens, output_tokens = token_totals or (None, None)
    return EvalResultRecordWithMetadata(
        input=data_record.input,
        expected=data_record.expected,
        category=data_record.category,
        row_id=data_record.row_id,
        output=cast(Output, output),
        scores=scores,
        error=error,
        trace_id=trace_id,
        span_id=span_id,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _get_running_event_loop() -> Optional[asyncio.AbstractEventLoop]:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _convert_results_to_results_without_metadata(
    results_with_metadata: List[EvalResultRecordWithMetadata[Input, Output]]
) -> List[EvalResultRecord[Input, Output]]:
    """Convert EvalResultRecordWithMetadata to EvalResultRecord by extracting float scores."""
    results_without_metadata = [EvalResultRecord(
        input=result.input,
        output=result.output,
        scores={name: _normalize_score_value(score.score) for name, score in result.scores.items()},
        expected=result.expected,
        error=result.error,
        category=result.category,
        row_id=result.row_id,
        trace_id=result.trace_id,
        span_id=result.span_id,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    ) for result in results_with_metadata]
    return results_without_metadata

async def _run_eval_helper(
    name: str,
    data: Union[EvalData[Input, Output], StatsigDataset[Input, Output]],
    task: EvalTask[Input, Output],
    scorer: EvalScorer[Input, Output],
    parameters: Optional[EvalParameters],
    eval_run_name: Optional[str],
    summary_score_fn: Optional[SummaryScorerFn[Input, Output]],
    dataset: Optional[str],
    send_content: bool,
) -> EvalResult[Input, Output]:
    """
    Core eval logic that runs asynchronously.

    This helper function contains the common evaluation logic used by both
    Eval (sync) and EvalAsync (async) functions.
    """
    api_key = os.environ.get("STATSIG_API_KEY")
    if not api_key:
        raise RuntimeError("[Statsig] Missing STATSIG_API_KEY environment variable")

    logging.info("[Statsig] Running eval: %s", name)

    if dataset is None and isinstance(data, StatsigDataset):
        dataset = data.name

    normalized_scorers: ScorerFnMap[Input, Output] = _normalize_scorers(scorer)

    records: List[EvalDataRecord[Input, Output]] = []
    if isinstance(data, StatsigDataset):
        dataset_records = await asyncio.to_thread(data.load, api_key)
        records = [_normalize_record(dataset_record) for dataset_record in dataset_records]
    else:
        data_iterator: AsyncIterator[EvalDataRecord[Input, Output]] = (
            _normalize_into_data_iterator(data)
        )
        async for record in data_iterator:
            records.append(record)

    if dataset is not None:
        _assert_dataset_row_ids(records)

    resolved_parameters = _resolve_parameters(parameters)
    # Without initialize_tracing() there is no exporter, so records aren't traced.
    trace_records = OtelSingleton.is_initialized()

    tasks: List[asyncio.Task[EvalResultRecordWithMetadata[Input, Output]]] = []

    for record_index, record in enumerate(records):
        tasks.append(
            asyncio.create_task(
                _run_task_and_score_one_record(
                    name,
                    task,
                    normalized_scorers,
                    record,
                    resolved_parameters,
                    _get_record_span_attributes(name, eval_run_name, record_index)
                    if trace_records
                    else None,
                )
            )
        )

    for completed_task in tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc=f"Running eval: {name}",
    ):
        await completed_task

    # The progress bar follows completion, but results keep the data's order, as in the Node SDK.
    results: List[EvalResultRecordWithMetadata[Input, Output]] = [t.result() for t in tasks]

    any_error = any(r.error for r in results)

    results_without_metadata = _convert_results_to_results_without_metadata(results)

    summary_scores = _run_summary_scorer(summary_score_fn, results_without_metadata)

    if trace_records:
        # Export the record spans before returning, so they aren't lost if the process
        # exits right after the eval.
        try:
            OtelSingleton.flush_instance()
        except Exception as err:
            logging.warning("[Statsig] Failed to flush eval spans: %s", err)

    _send_eval_results(
        name,
        results,
        api_key,
        eval_run_name,
        summary_scores,
        resolved_parameters,
        dataset,
        send_content,
    )

    return EvalResult(
        results=results_without_metadata,
        metadata=EvalResultMetadata(error=any_error),
        summary_scores=summary_scores,
    )


def Eval(
    name: str,
    *,
    data: Union[EvalData[Input, Output], StatsigDataset[Input, Output]],
    task: Union[EvalTask[Input, Output]],
    scorer: EvalScorer[Input, Output],
    parameters: Optional[EvalParameters] = None,
    eval_run_name: Optional[str] = None,
    dataset: Optional[str] = None,
    summary_score_fn: Optional[SummaryScorerFn[Input, Output]] = None,
    send_content: bool = True,
) -> EvalResult[Input, Output]:
    """
    Run evaluation synchronously with support for async tasks, scorers, and data.

    Args:
        name: Name of the evaluation
        data: Evaluation data (iterable of records, can be async), or a Statsig dataset from
            `statsig_dataset()`
        task: Task function(s) to run on each input (can be async). Each call is timed and
            sent as the record's latency. A task that takes an `EvalHook` as its second
            argument can report its tokens with `hook.report_tokens()`.
        scorer: Scorer function(s) to evaluate outputs (can be async, can be dict)
        parameters: Optional parameters to pass to tasks. A pydantic `Field(default=...)` or
            `Field(default_factory=...)` value is resolved to its default before any task runs.
        eval_run_name: Optional name for this eval run
        dataset: Name or id of the Statsig eval dataset the data came from. The console
            compares runs on the same dataset row by row, so every record needs the `row_id`
            of its dataset row. Set for you when `data` is `statsig_dataset()`.
        summary_score_fn: Optional function that takes a list of results and returns a dictionary of summary scores
        send_content: Whether each record's input, output and expected value, and the scorers'
            metadata, are sent to Statsig with the scores. Defaults to True. With False, input
            and output are sent as empty strings, and expected values and scorer metadata are
            left out. Scores, categories, row IDs, trace and span IDs, latency, token counts,
            the error flag, the run name, parameters and summary scores are still sent. The
            returned results keep everything.

    Returns:
        EvalResult containing results, metadata, and optional summary_scores

    Warning:
        If called from within an async context, this will run in a separate thread.
        Consider using EvalAsync instead for better performance and compatibility.
    """
    global _statsig_async_context_warning_shown

    running_event_loop = _get_running_event_loop()

    if running_event_loop is not None:
        # We're in an async context - need to run in a separate thread with a new event loop
        if not _statsig_async_context_warning_shown:
            logging.warning(
                "[Statsig] Eval() called from within an async context. "
                "Consider using EvalAsync() instead for better performance and to avoid event loop conflicts.",
            )
            _statsig_async_context_warning_shown = True

        def run_in_new_loop():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    _run_eval_helper(
                        name,
                        data,
                        task,
                        scorer,
                        parameters,
                        eval_run_name,
                        summary_score_fn,
                        dataset,
                        send_content,
                    )
                )
            finally:
                new_loop.close()
                asyncio.set_event_loop(None)

        # Copy the caller's context into the thread, so the records keep its user,
        # prompt and environment context.
        caller_context = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(caller_context.run, run_in_new_loop)
            return future.result()

    else:
        return asyncio.run(
            _run_eval_helper(
                name,
                data,
                task,
                scorer,
                parameters,
                eval_run_name,
                summary_score_fn,
                dataset,
                send_content,
            )
        )


async def EvalAsync(
    name: str,
    *,
    data: Union[EvalData[Input, Output], StatsigDataset[Input, Output]],
    task: Union[EvalTask[Input, Output]],
    scorer: EvalScorer[Input, Output],
    parameters: Optional[EvalParameters] = None,
    eval_run_name: Optional[str] = None,
    dataset: Optional[str] = None,
    summary_score_fn: Optional[SummaryScorerFn[Input, Output]] = None,
    send_content: bool = True,
) -> EvalResult[Input, Output]:
    """
    Run evaluation asynchronously with support for async tasks, scorers, and data.

    Args:
        name: Name of the evaluation
        data: Evaluation data (iterable of records, can be async), or a Statsig dataset from
            `statsig_dataset()`
        task: Task function(s) to run on each input (can be async). Each call is timed and
            sent as the record's latency. A task that takes an `EvalHook` as its second
            argument can report its tokens with `hook.report_tokens()`.
        scorer: Scorer function(s) to evaluate outputs (can be async, can be dict)
        parameters: Optional parameters to pass to tasks. A pydantic `Field(default=...)` or
            `Field(default_factory=...)` value is resolved to its default before any task runs.
        eval_run_name: Optional name for this eval run
        dataset: Name or id of the Statsig eval dataset the data came from. The console
            compares runs on the same dataset row by row, so every record needs the `row_id`
            of its dataset row. Set for you when `data` is `statsig_dataset()`.
        summary_score_fn: Optional function that takes a list of results and returns a dictionary of summary scores
        send_content: Whether each record's input, output and expected value, and the scorers'
            metadata, are sent to Statsig with the scores. Defaults to True. With False, input
            and output are sent as empty strings, and expected values and scorer metadata are
            left out. Scores, categories, row IDs, trace and span IDs, latency, token counts,
            the error flag, the run name, parameters and summary scores are still sent. The
            returned results keep everything.

    Returns:
        EvalResult containing results, metadata, and optional summary_scores

    Note:
        This is the async version of Eval(). Use this when calling from within
        an async context for better performance and to avoid event loop conflicts.
    """
    return await _run_eval_helper(
        name,
        data,
        task,
        scorer,
        parameters,
        eval_run_name,
        summary_score_fn,
        dataset,
        send_content,
    )
