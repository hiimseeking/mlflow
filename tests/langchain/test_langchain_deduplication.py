import asyncio
import base64
import gc
import hashlib
import json
import re
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any
from unittest import mock

import pydantic
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages

import mlflow
from mlflow.entities import LiveSpan, SpanStatusCode, SpanType
from mlflow.environment_variables import (
    MLFLOW_TRACE_MAX_ATTACHMENT_SIZE,
    MLFLOW_TRACE_SAMPLING_RATIO,
)
from mlflow.genai.utils.trace_utils import extract_request_from_trace, extract_response_from_trace
from mlflow.langchain.langchain_tracer import MlflowLangchainTracer
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import deduplication as deduplication_module
from mlflow.tracing.utils.deduplication import DeduplicationState, SpanDeduplication

from tests.tracing.helper import get_traces

_SYSTEM_PROMPT = "SYSTEM " + "s" * 2000
_REFERENCE = re.compile(r"\[Deduplicated: same content as span (\w+), sha256:([0-9a-f]{12})\]")


class _FakeAgentModel(BaseChatModel):
    """Calls the tools once in every turn, then answers."""

    tool_calls: int = 1
    fail_to_answer: bool = False
    raw_tools: list[dict[str, Any]] | None = None

    @property
    def _llm_type(self):
        return "fake-agent-model"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=self.raw_tools or [convert_to_openai_tool(t) for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # Numbered by the position in the conversation, to be the same in every run.
        turn = sum(m.type == "human" for m in messages)
        if isinstance(messages[-1], ToolMessage):
            if self.fail_to_answer:
                raise ValueError("model failure")
            message = AIMessage(content=f"ANSWER{turn:02} " + "a" * 700)
        else:
            calls = [
                {"name": "search", "args": {"query": f"QUERY{turn:02}-{i}"}, "id": f"c{turn}-{i}"}
                for i in range(self.tool_calls)
            ]
            message = AIMessage(content="", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


@tool
def search(query: str) -> str:
    """Search the knowledge base."""
    return f"RESULT-{query} " + "r" * 900


def _question(turn):
    return f"QUESTION{turn:02} " + "q" * 700


def _create_agent(model=None, tools=None, checkpointer=True, **kwargs):
    return create_agent(
        model or _FakeAgentModel(),
        tools or [search],
        system_prompt=_SYSTEM_PROMPT,
        checkpointer=InMemorySaver() if checkpointer else None,
        **kwargs,
    )


def _config(thread_id="thread"):
    return {"configurable": {"thread_id": thread_id}}


def _ask(agent, content, thread_id="thread"):
    return agent.invoke({"messages": [{"role": "user", "content": content}]}, _config(thread_id))


def _last_trace():
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def _run_turns(turns=3, thread_id="thread", agent=None):
    agent = agent or _create_agent()
    traces = []
    for turn in range(1, turns + 1):
        _ask(agent, _question(turn), thread_id)
        traces.append(_last_trace())
    return traces


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def _content_strings(trace):
    return [s for span in trace.data.spans for s in _strings([span.inputs, span.outputs])]


def _assert_references_resolve(trace):
    spans = {span.span_id: span for span in trace.data.spans}
    count = 0
    for span in trace.data.spans:
        for text in _strings([span.inputs, span.outputs]):
            if match := _REFERENCE.fullmatch(text):
                owner_id, digest = match.groups()
                assert owner_id != span.span_id
                owner = spans[owner_id]
                assert any(
                    hashlib.sha256(s.encode()).hexdigest()[:12] == digest
                    for s in _strings([owner.inputs, owner.outputs])
                )
                count += 1
    return count


def _count_full_copies(trace, prefix):
    return sum(s.startswith(prefix) and len(s) > 500 for s in _content_strings(trace))


def _size(trace):
    return sum(len(json.dumps(span.to_dict())) for span in trace.data.spans)


def _removed_counts(trace):
    return [s.attributes.get(SpanAttributeKey.REMOVED_MESSAGE_COUNT) for s in trace.data.spans]


def _root(trace):
    return next(s for s in trace.data.spans if s.parent_id is None)


@pytest.fixture(autouse=True)
def autolog():
    mlflow.langchain.autolog()


def test_off_records_everything_and_keeps_no_state():
    with mock.patch.object(deduplication_module, "DeduplicationState") as state:
        traces = _run_turns()

    state.assert_not_called()
    trace = traces[-1]
    assert _assert_references_resolve(trace) == 0
    assert set(_removed_counts(trace)) == {None}
    chat_spans = trace.search_spans(span_type=SpanType.CHAT_MODEL)
    for span in chat_spans:
        assert span.inputs["messages"][0]["content"] == _SYSTEM_PROMPT
        assert "tools" in span.attributes["invocation_params"]
    assert _count_full_copies(trace, "QUESTION01") > 2


def test_medium_records_content_once_per_trace():
    off = _run_turns(thread_id="off")[-1]
    mlflow.tracing.configure(deduplication="medium")
    trace = _run_turns(thread_id="medium")[-1]

    assert _assert_references_resolve(trace) > 0
    assert _count_full_copies(trace, "SYSTEM") == 1
    assert set(_removed_counts(trace)) == {None}
    assert _size(trace) < _size(off) * 0.7
    # The root span is whole.
    root = _root(trace)
    assert root.inputs == _root(off).inputs
    assert not any(_REFERENCE.fullmatch(s) for s in _strings([root.inputs, root.outputs]))
    for span in trace.search_spans(span_type=SpanType.TOOL):
        assert span.outputs["content"].startswith("RESULT-")
    # The tool definitions are recorded once.
    for span in trace.search_spans(span_type=SpanType.CHAT_MODEL):
        assert "tools" not in span.attributes["invocation_params"]
        assert span.attributes[SpanAttributeKey.CHAT_TOOLS] == [convert_to_openai_tool(search)]


def test_max_keeps_the_size_of_each_turn_flat():
    mlflow.tracing.configure(deduplication="medium")
    medium = _run_turns(turns=5, thread_id="medium")
    mlflow.tracing.configure(deduplication="max")
    traces = _run_turns(turns=5, thread_id="max")

    medium_sizes = [_size(t) for t in medium]
    assert medium_sizes == sorted(medium_sizes)
    assert medium_sizes[-1] > medium_sizes[1] * 1.5
    sizes = [_size(t) for t in traces]
    assert max(sizes[1:]) < min(sizes[1:]) * 1.01

    for turn, trace in enumerate(traces, start=1):
        assert _assert_references_resolve(trace) > 0
        recorded = _content_strings(trace)
        for prefix in [f"QUESTION{turn:02}", f"ANSWER{turn:02}", f"RESULT-QUERY{turn:02}-0"]:
            assert any(s.startswith(prefix) for s in recorded)
        for earlier in range(1, turn):
            for prefix in [f"QUESTION{earlier:02}", f"ANSWER{earlier:02}"]:
                assert not any(prefix in s for s in recorded)
        removed = [c for c in _removed_counts(trace) if c]
        assert bool(removed) == (turn > 1)
        # The root span has full text rather than references.
        root = _root(trace)
        assert not any(_REFERENCE.fullmatch(s) for s in _strings([root.inputs, root.outputs]))


def test_max_without_session_behaves_as_medium():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent(checkpointer=False)
    history = [HumanMessage(_question(1)), AIMessage("ANSWER01"), HumanMessage(_question(2))]
    agent.invoke({"messages": history})

    trace = _last_trace()
    assert _assert_references_resolve(trace) > 0
    assert set(_removed_counts(trace)) == {None}
    assert _count_full_copies(trace, "QUESTION01") >= 1


def test_max_with_repeated_identical_user_text():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()
    for _ in range(3):
        _ask(agent, "yes")

    trace = _last_trace()
    for span in trace.data.spans:
        if isinstance(span.inputs, dict) and "messages" in span.inputs:
            assert [s for s in _strings(span.inputs) if s == "yes"] == ["yes"]
    assert not any("ANSWER01" in s or "ANSWER02" in s for s in _content_strings(trace))
    assert any("ANSWER03" in s for s in _content_strings(trace))


def test_max_keeps_all_messages_of_the_current_turn():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()
    _ask(agent, "OLD")
    agent.invoke({"messages": [("user", "FIRST"), ("user", "SECOND")]}, _config())

    trace = _last_trace()
    chat_span = trace.search_spans(span_type=SpanType.CHAT_MODEL)[0]
    assert [m["content"] for m in chat_span.inputs["messages"]] == [
        _SYSTEM_PROMPT,
        "FIRST",
        "SECOND",
    ]
    assert "OLD" not in _content_strings(trace)


def test_max_keeps_what_a_subagent_is_given_with_the_question():
    subagent = create_agent(_FakeAgentModel(), [search])

    @tool
    def delegate(query: str) -> str:
        """Delegate to a subagent."""
        messages = [("user", "CONTEXT for the subagent"), ("user", "the question")]
        return subagent.invoke({"messages": messages})["messages"][-1].content

    class _Supervisor(_FakeAgentModel):
        def _generate(self, messages, *args, **kwargs):
            result = super()._generate(messages, *args, **kwargs)
            if calls := result.generations[0].message.tool_calls:
                calls[0]["name"] = "delegate"
            return result

    mlflow.tracing.configure(deduplication="max")
    _ask(_create_agent(_Supervisor(), [delegate]), "the question")

    chat_spans = _last_trace().search_spans(span_type=SpanType.CHAT_MODEL)
    # The subagent has no system prompt.
    subagent_inputs = [
        [m["content"] for m in span.inputs["messages"][:2]]
        for span in chat_spans
        if span.inputs["messages"][0]["role"] != "system"
    ]
    assert subagent_inputs == [["CONTEXT for the subagent", "the question"]] * 2


def test_max_trims_history_passed_by_the_caller():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent(checkpointer=False)
    history = [
        {"role": "system", "content": "caller instructions"},
        {"role": "user", "content": "OLD"},
        {"role": "assistant", "content": "OLD ANSWER"},
        {"role": "user", "content": "NEW"},
    ]
    original = json.dumps(history)
    agent.invoke({"messages": history}, _config())

    trace = _last_trace()
    assert json.dumps(history) == original
    assert not any(s.startswith("OLD") for s in _content_strings(trace))
    assert [m["content"] for m in _root(trace).inputs["messages"]] == [
        "caller instructions",
        "NEW",
    ]
    assert _root(trace).attributes[SpanAttributeKey.REMOVED_MESSAGE_COUNT] == 4


def test_max_keeps_the_record_of_a_summarization():
    class _FakeSummarizer(_FakeAgentModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            message = AIMessage(content="SUMMARY " + "m" * 700)
            return ChatResult(generations=[ChatGeneration(message=message)])

    mlflow.tracing.configure(deduplication="max")
    middleware = SummarizationMiddleware(
        model=_FakeSummarizer(), trigger=("messages", 5), keep=("messages", 2)
    )
    traces = _run_turns(agent=_create_agent(middleware=[middleware]))

    compactions = [
        (trace, span)
        for trace in traces
        for span in trace.search_spans(name="SummarizationMiddleware.before_model")
        if span.outputs
    ]
    assert compactions
    # The new question survives some compaction, so the record could be trimmed at it.
    assert any("QUESTION02" in s for s in _strings(compactions[0][1].outputs))
    for trace, span in compactions:
        assert _assert_references_resolve(trace) > 0
        assert span.outputs["messages"][0]["type"] == "remove"
        summary = span.outputs["messages"][1]["content"]
        assert "SUMMARY" in summary or _REFERENCE.fullmatch(summary)
        assert any("SUMMARY mmm" in s for s in _content_strings(trace))


def test_masked_content_is_never_recorded():
    def mask(span):
        for value, setter in [(span.inputs, span.set_inputs), (span.outputs, span.set_outputs)]:
            if value is not None:
                setter(json.loads(json.dumps(value).replace("SECRET", "MASKED")))

    mlflow.tracing.configure(deduplication="max", span_processors=[mask])
    agent = create_agent(
        _FakeAgentModel(),
        [search],
        system_prompt="SECRET " + "s" * 2000,
        checkpointer=InMemorySaver(),
    )
    for turn in range(2):
        _ask(agent, f"SECRET {turn} " + "q" * 700)

        trace = _last_trace()
        assert "SECRET" not in trace.to_json()
        assert _assert_references_resolve(trace) > 0
        assert _count_full_copies(trace, "MASKED " + "s") == 1


def test_list_content_blocks():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()
    for turn in range(1, 3):
        _ask(agent, [{"type": "text", "text": _question(turn)}])

    trace = _last_trace()
    assert _assert_references_resolve(trace) > 0
    recorded = _content_strings(trace)
    assert not any("QUESTION01" in s for s in recorded)
    # One full copy in the root span's inputs and outputs each, and one for the other spans.
    assert _count_full_copies(trace, "QUESTION02") == 3


def test_max_drops_media_of_earlier_turns():
    attachment_counts = []

    def count_attachments(span):
        if span.parent_id is None:
            attachment_counts.append(len(span._attachments))

    mlflow.tracing.configure(deduplication="max", span_processors=[count_attachments])
    agent = _create_agent()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    for _ in range(3):
        _ask(agent, [{"type": "text", "text": "look"}, image])

    # Only the image of the current turn, once in the inputs and once in the outputs.
    assert attachment_counts == [2, 2, 2]


@pytest.mark.parametrize(
    "raw_tool",
    [
        {"name": "search", "description": "d", "input_schema": {"type": "object"}},
        {"type": "function", "name": "search", "parameters": {"type": "object"}},
    ],
)
def test_tool_definitions_that_are_not_openai_style_are_kept(raw_tool):
    mlflow.tracing.configure(deduplication="max")
    _ask(_create_agent(_FakeAgentModel(raw_tools=[raw_tool])), "hi")

    for span in _last_trace().search_spans(span_type=SpanType.CHAT_MODEL):
        assert span.attributes["invocation_params"]["tools"] == [raw_tool]


def test_moved_tool_definitions_keep_their_schema():
    raw_tool = {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "default": "x", "maxLength": 9}},
                "additionalProperties": False,
                "$defs": {"a": {"type": "string"}},
            },
        },
    }
    mlflow.tracing.configure(deduplication="medium")
    _ask(_create_agent(_FakeAgentModel(raw_tools=[raw_tool])), "hi")

    for span in _last_trace().search_spans(span_type=SpanType.CHAT_MODEL):
        assert "tools" not in span.attributes["invocation_params"]
        assert span.attributes[SpanAttributeKey.CHAT_TOOLS] == [raw_tool]


def test_parallel_tool_calls():
    mlflow.tracing.configure(deduplication="max")
    traces = _run_turns(agent=_create_agent(_FakeAgentModel(tool_calls=4)))

    trace = traces[-1]
    assert _assert_references_resolve(trace) > 0
    tool_spans = trace.search_spans(span_type=SpanType.TOOL)
    assert len(tool_spans) == 4
    assert len({s.outputs["content"] for s in tool_spans}) == 4
    assert not any("QUESTION01" in s for s in _content_strings(trace))


@pytest.mark.parametrize("method", ["ainvoke", "astream", "stream", "stream_messages"])
def test_async_and_streaming(method):
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()

    def run(turn):
        inputs = {"messages": [{"role": "user", "content": _question(turn)}]}
        if method == "stream":
            list(agent.stream(inputs, _config()))
        elif method == "stream_messages":
            list(agent.stream(inputs, _config(), stream_mode="messages"))
        elif method == "ainvoke":
            asyncio.run(agent.ainvoke(inputs, _config()))
        else:

            async def consume():
                async for _ in agent.astream(inputs, _config()):
                    pass

            asyncio.run(consume())

    for turn in range(1, 4):
        run(turn)

    trace = _last_trace()
    assert _assert_references_resolve(trace) > 0
    assert any(_removed_counts(trace))
    recorded = _content_strings(trace)
    assert not any("QUESTION01" in s or "QUESTION02" in s for s in recorded)
    assert any(s.startswith("QUESTION03") for s in recorded)


def test_agent_wrapped_in_a_traced_function():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()

    @mlflow.trace
    def chat(question):
        with mlflow.start_span("manual") as span:
            span.set_inputs({"content": question})
        _ask(agent, question)
        return question

    for turn in range(1, 3):
        chat(_question(turn))

    trace = _last_trace()
    assert _assert_references_resolve(trace) > 0
    root = _root(trace)
    assert root.inputs == {"question": _question(2)}
    assert root.outputs == _question(2)
    assert trace.search_spans(name="manual")[0].inputs == {"content": _question(2)}
    assert not any("QUESTION01" in s for s in _content_strings(trace))
    assert not InMemoryTraceManager.get_instance()._traces


def test_concurrent_traces_do_not_refer_to_each_other():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="test-dedup") as executor:
        list(executor.map(lambda i: _ask(agent, _question(1), f"thread-{i}"), range(8)))

    traces = get_traces()
    assert len(traces) == 8
    for trace in traces:
        # Resolving the references checks that the owners are in the same trace.
        assert _assert_references_resolve(trace) > 0
        assert _count_full_copies(trace, "SYSTEM") == 1


def test_agent_error():
    mlflow.tracing.configure(deduplication="max")
    model = _FakeAgentModel()
    agent = _create_agent(model)
    _ask(agent, _question(1))
    model.fail_to_answer = True

    with pytest.raises(ValueError, match="model failure"):
        _ask(agent, _question(2))

    trace = _last_trace()
    assert _root(trace).status.status_code == SpanStatusCode.ERROR
    assert all(span.end_time_ns for span in trace.data.spans)
    assert _assert_references_resolve(trace) > 0
    assert not any("QUESTION01" in s for s in _content_strings(trace))


@pytest.mark.parametrize(
    "failing",
    [
        (DeduplicationState, "_reference"),
        (SpanDeduplication, "_trim_recorded"),
        (deduplication_module, "_drop_earlier_turns"),
        (deduplication_module, "_get_new_messages"),
        (deduplication_module, "set_span_chat_tools"),
    ],
)
def test_failure_keeps_the_full_span(failing):
    target, name = failing
    off = _run_turns(turns=2, thread_id="off")[-1]
    mlflow.tracing.configure(deduplication="max")

    with (
        mock.patch.object(target, name, side_effect=ValueError("boom")) as failing_function,
        mock.patch.object(deduplication_module._logger, "warning") as warning,
    ):
        agent = _create_agent()
        _ask(agent, _question(1), "max")
        result = _ask(agent, _question(2), "max")

    failing_function.assert_called()
    warning.assert_called()
    assert "Failed to deduplicate" in warning.call_args.args[0]
    assert result["messages"][-1].content.startswith("ANSWER02")
    trace = _last_trace()
    assert len(trace.data.spans) == len(off.data.spans)
    assert all(span.end_time_ns for span in trace.data.spans)
    _assert_references_resolve(trace)
    if name == "_reference":
        assert not any(_REFERENCE.fullmatch(s) for s in _content_strings(trace))
    elif name in ("_drop_earlier_turns", "_get_new_messages"):
        assert set(_removed_counts(trace)) == {None}
        assert any(s.startswith("QUESTION01") for s in _content_strings(trace))
    elif name == "_trim_recorded":
        # What was trimmed before being set on the spans stays trimmed.
        assert any(_removed_counts(trace)) is False
    else:
        for span in trace.search_spans(span_type=SpanType.CHAT_MODEL):
            assert "tools" in span.attributes["invocation_params"]


@pytest.mark.parametrize("wrapped", [False, True])
def test_state_is_released_with_the_trace(wrapped):
    states = []
    original_init = DeduplicationState.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        states.append(weakref.ref(self))

    mlflow.tracing.configure(deduplication="max")
    with mock.patch.object(DeduplicationState, "__init__", init):
        agent = _create_agent()
        invoke = mlflow.trace(lambda: _ask(agent, _question(1))) if wrapped else None
        invoke() if wrapped else _ask(agent, _question(1))

    gc.collect()
    assert len(states) == 1
    assert states[0]() is None
    assert not InMemoryTraceManager.get_instance()._traces


@pytest.mark.parametrize(
    ("initial", "changed", "has_references"), [("medium", "off", True), ("off", "medium", False)]
)
def test_mode_is_fixed_for_the_whole_trace(initial, changed, has_references):
    @tool
    def reconfigure(query: str) -> str:
        """Change the configuration."""
        mlflow.tracing.configure(deduplication=changed)
        return "done"

    class _Model(_FakeAgentModel):
        def _generate(self, messages, *args, **kwargs):
            result = super()._generate(messages, *args, **kwargs)
            if calls := result.generations[0].message.tool_calls:
                calls[0]["name"] = "reconfigure"
            return result

    mlflow.tracing.configure(deduplication=initial)
    _ask(_create_agent(_Model(), [reconfigure]), _question(1))

    assert bool(_assert_references_resolve(_last_trace())) == has_references


def test_sampled_out_traces():
    mlflow.tracing.configure(deduplication="max")

    with (
        mock.patch.object(deduplication_module, "DeduplicationState") as state,
        mock.patch.object(MLFLOW_TRACE_SAMPLING_RATIO, "get", return_value=0.0),
    ):
        mlflow.tracing.reset()
        mlflow.tracing.configure(deduplication="max")
        result = _ask(_create_agent(), _question(1))

    state.assert_not_called()
    assert result["messages"][-1].content.startswith("ANSWER01")
    assert get_traces() == []


def test_evaluation_reads_the_same_text_in_every_mode():
    extracted = {}
    for mode in ["off", "medium", "max"]:
        mlflow.tracing.configure(deduplication=mode)
        extracted[mode] = [
            (extract_request_from_trace(t), extract_response_from_trace(t))
            for t in _run_turns(thread_id=mode)
        ]

    assert extracted["medium"] == extracted["off"]
    assert extracted["max"] == extracted["off"]
    assert [request for request, _ in extracted["off"]] == [_question(i) for i in (1, 2, 3)]


def _data_uri(turn):
    return f"data:image/png;base64,{base64.b64encode(str(turn).encode() * 300).decode()}"


def _image_message(turn):
    image = {"type": "image_url", "image_url": {"url": _data_uri(turn)}}
    return [{"type": "text", "text": f"LOOK{turn:02}"}, image]


@pytest.fixture
def uc_inline_media(monkeypatch):
    # Unity Catalog traces keep media inline, up to a budget per span, which is set to fit the
    # image of the current turn in the inputs and in the outputs.
    monkeypatch.setattr("mlflow.entities.span._UC_INLINE_MEDIA_BUDGET_BYTES", 700)
    with mock.patch.object(LiveSpan, "_is_uc_trace", return_value=True) as is_uc_trace:
        yield
    is_uc_trace.assert_called()


def _ask_with_media(agent, history, content):
    """Ask as a caller that keeps the history itself, or with a checkpointer if it is None."""
    message = HumanMessage(content)
    result = agent.invoke(
        {"messages": [message] if history is None else [*history, message]}, _config()
    )
    if history is not None:
        history[:] = result["messages"]


@pytest.mark.usefixtures("uc_inline_media")
@pytest.mark.parametrize("stateless", [False, True])
def test_media_of_earlier_turns_does_not_use_the_inline_media_budget(stateless):
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent(checkpointer=not stateless)
    history = [] if stateless else None
    for turn in range(1, 4):
        _ask_with_media(agent, history, _image_message(turn))

        trace = _last_trace()
        recorded = _content_strings(trace)
        assert not any(s.startswith("[Attachment not stored") for s in recorded)
        metadata = trace.info.trace_metadata
        assert TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT not in metadata
        assert int(metadata[TraceMetadataKey.INLINE_MEDIA_COUNT]) == recorded.count(_data_uri(turn))


@pytest.mark.parametrize("stateless", [False, True])
def test_oversized_media_of_an_earlier_turn_does_not_fail_later_spans(monkeypatch, stateless):
    monkeypatch.setenv(MLFLOW_TRACE_MAX_ATTACHMENT_SIZE.name, "100")
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent(checkpointer=not stateless)
    history = [] if stateless else None
    _ask_with_media(agent, history, _image_message(1))
    _ask_with_media(agent, history, _question(2))

    trace = _last_trace()
    assert {s.status.status_code for s in trace.data.spans} == {SpanStatusCode.OK}
    assert not any("Attachment too large" in s for s in _content_strings(trace))
    assert not any(span.events for span in trace.data.spans)


class _PydanticState(pydantic.BaseModel):
    """Node inputs of this state are objects, which can only be trimmed once recorded."""

    messages: Annotated[list[AnyMessage], add_messages]


def _create_pydantic_state_graph():
    def answer(state: _PydanticState):
        turn = sum(m.type == "human" for m in state.messages)
        return {"messages": [AIMessage(f"ANSWER{turn:02}")]}

    graph = StateGraph(_PydanticState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    return graph.compile(checkpointer=InMemorySaver())


def test_custom_state_is_trimmed_once_recorded():
    mlflow.tracing.configure(deduplication="max")
    graph = _create_pydantic_state_graph()
    for turn in range(1, 4):
        _ask(graph, f"QUESTION{turn:02}")

    trace = _last_trace()
    assert not any("QUESTION01" in s or "QUESTION02" in s for s in _content_strings(trace))
    node = trace.search_spans(name="answer")[0]
    assert [m["content"] for m in node.inputs["messages"]] == ["QUESTION03"]
    assert node.attributes[SpanAttributeKey.REMOVED_MESSAGE_COUNT] == 4


@pytest.mark.parametrize("budget", [400, 100_000])
def test_inline_media_counts_match_what_is_left_in_trimmed_spans(
    monkeypatch, uc_inline_media, budget
):
    monkeypatch.setattr("mlflow.entities.span._UC_INLINE_MEDIA_BUDGET_BYTES", budget)
    mlflow.tracing.configure(deduplication="max")
    graph = _create_pydantic_state_graph()
    for turn in range(1, 4):
        _ask(graph, _image_message(turn))

    trace = _last_trace()
    recorded = _content_strings(trace)
    metadata = trace.info.trace_metadata
    assert recorded.count(_data_uri(1)) == recorded.count(_data_uri(2)) == 0
    kept = int(metadata.get(TraceMetadataKey.INLINE_MEDIA_COUNT, 0))
    dropped = int(metadata.get(TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT, 0))
    assert kept == recorded.count(_data_uri(3))
    assert dropped == sum(s.startswith("[Attachment not stored") for s in recorded)
    # With the small budget, the node inputs had already dropped the last image.
    assert (dropped > 0) == (budget == 400)


def test_media_that_only_removed_messages_refer_to_is_not_uploaded():
    attachment_counts = {}

    def count_attachments(span):
        attachment_counts[span.name] = len(span._attachments)

    mlflow.tracing.configure(deduplication="max", span_processors=[count_attachments])
    graph = _create_pydantic_state_graph()
    for turn in range(1, 4):
        _ask(graph, _image_message(turn))

    # The node inputs were recorded with all the images before they could be trimmed.
    assert attachment_counts["answer"] == 1


def test_inputs_set_again_when_a_run_ends_are_trimmed(monkeypatch):
    monkeypatch.setenv(MLFLOW_TRACE_MAX_ATTACHMENT_SIZE.name, "100")
    mlflow.tracing.configure(deduplication="max")
    handler = MlflowLangchainTracer()
    run_id = uuid.uuid4()
    history = [("user", _image_message(1)), ("ai", "OLD ANSWER"), ("user", "NEW")]

    handler.on_chain_start(
        {}, {"messages": history}, run_id=run_id, metadata={"thread_id": "thread"}
    )
    handler.on_chain_end({}, run_id=run_id, inputs={"messages": history})

    root = _root(_last_trace())
    # Recording the oversized image would have added an exception event.
    assert not root.events
    assert root.inputs == {"messages": [["user", "NEW"]]}
    # Not counted again for having been set twice.
    assert root.attributes[SpanAttributeKey.REMOVED_MESSAGE_COUNT] == 2


def test_max_does_not_modify_the_messages_of_the_caller():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent(checkpointer=False)
    history = [
        HumanMessage("OLD", id="1"),
        AIMessage("OLD ANSWER", id="2"),
        HumanMessage("NEW", id="3"),
    ]
    inputs = {"messages": list(history)}
    snapshot = [m.model_dump() for m in history]
    result = agent.invoke(inputs, _config())

    assert not any(s.startswith("OLD") for s in _content_strings(_last_trace()))
    assert inputs["messages"] == history
    assert [m.model_dump() for m in history] == snapshot
    assert [m.content for m in result["messages"][:3]] == ["OLD", "OLD ANSWER", "NEW"]


def test_each_run_of_a_trace_has_its_own_turn():
    mlflow.tracing.configure(deduplication="max")
    first = _create_agent()
    second = _create_agent()

    @mlflow.trace
    def chat(turn):
        _ask(first, f"FIRST{turn:02}", "first")
        _ask(second, f"SECOND{turn:02}", "second")

    for turn in range(1, 4):
        chat(turn)

    recorded = _content_strings(_last_trace())
    assert {s for s in recorded if re.fullmatch(r"(FIRST|SECOND)\d\d", s)} == {
        "FIRST03",
        "SECOND03",
    }


def test_agent_history_is_trimmed_after_another_run_in_the_trace():
    mlflow.tracing.configure(deduplication="max")
    agent = _create_agent()

    @mlflow.trace
    def chat(turn):
        _FakeAgentModel().invoke([("system", "classify"), ("user", _question(turn))])
        _ask(agent, _question(turn))

    for turn in range(1, 3):
        chat(turn)

    trace = _last_trace()
    assert any(_removed_counts(trace))
    assert not any("QUESTION01" in s for s in _content_strings(trace))


@pytest.mark.parametrize("mode", ["medium", "max"])
def test_subagent_without_the_callbacks_keeps_what_it_is_given(mode):
    subagent = create_agent(_FakeAgentModel(), [search])

    @tool
    def delegate(query: str) -> str:
        """Delegate to a subagent."""
        messages = [("user", "EARLIER"), ("ai", "REPLY"), ("user", "the question")]
        # LangChain forwards the callbacks to nested runs through this variable.
        token = var_child_runnable_config.set(None)
        try:
            result = subagent.invoke({"messages": messages})
        finally:
            var_child_runnable_config.reset(token)
        return result["messages"][-1].content

    class _Supervisor(_FakeAgentModel):
        def _generate(self, messages, *args, **kwargs):
            result = super()._generate(messages, *args, **kwargs)
            if calls := result.generations[0].message.tool_calls:
                calls[0]["name"] = "delegate"
            return result

    mlflow.tracing.configure(deduplication=mode)
    _ask(_create_agent(_Supervisor(), [delegate]), "the question")

    chat_spans = _last_trace().search_spans(span_type=SpanType.CHAT_MODEL)
    subagent_inputs = [
        [m["content"] for m in span.inputs["messages"][:3]]
        for span in chat_spans
        if span.inputs["messages"][0]["role"] != "system"
    ]
    assert subagent_inputs == [["EARLIER", "REPLY", "the question"]] * 2


def test_off_stays_for_the_runs_that_start_later_in_the_trace():
    agent = _create_agent()

    @mlflow.trace
    def chat():
        _ask(agent, _question(1), "first")
        mlflow.tracing.configure(deduplication="max")
        _ask(agent, _question(2), "second")

    chat()

    trace = _last_trace()
    assert _assert_references_resolve(trace) == 0
    assert set(_removed_counts(trace)) == {None}
    for span in trace.search_spans(span_type=SpanType.CHAT_MODEL):
        assert "tools" in span.attributes["invocation_params"]


@pytest.mark.parametrize(
    "raw_tools",
    [
        # OpenAI-shaped, but not a valid `ChatTool`.
        [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object", "properties": {"q": {"type": "nope"}}},
                },
            }
        ],
        # A built-in tool along with a function.
        [{"type": "web_search_preview"}, {"type": "function", "function": {"name": "search"}}],
    ],
)
def test_tool_definitions_that_cannot_be_moved_are_recorded_as_without_deduplication(raw_tools):
    recorded = {}
    for mode in ["off", "max"]:
        mlflow.tracing.configure(deduplication=mode)
        with mock.patch.object(deduplication_module._logger, "warning") as warning:
            _ask(_create_agent(_FakeAgentModel(raw_tools=raw_tools)), "hi", mode)
        warning.assert_not_called()
        span = _last_trace().search_spans(span_type=SpanType.CHAT_MODEL)[0]
        recorded[mode] = (
            span.attributes["invocation_params"]["tools"],
            span.attributes.get(SpanAttributeKey.CHAT_TOOLS),
        )

    assert recorded["max"] == recorded["off"]


def test_tool_definitions_are_written_once():
    mlflow.tracing.configure(deduplication="medium")

    with (
        mock.patch.object(
            deduplication_module,
            "set_span_chat_tools",
            wraps=deduplication_module.set_span_chat_tools,
        ) as moved,
        mock.patch("mlflow.langchain.langchain_tracer.set_span_chat_tools") as usual,
    ):
        _ask(_create_agent(), "hi")

    assert moved.call_count == len(_last_trace().search_spans(span_type=SpanType.CHAT_MODEL))
    usual.assert_not_called()


def test_turns_with_only_media_are_not_trimmed_around_a_summarization():
    class _FakeSummarizer(_FakeAgentModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage("SUMMARY"))])

    mlflow.tracing.configure(deduplication="max")
    middleware = SummarizationMiddleware(
        model=_FakeSummarizer(), trigger=("messages", 5), keep=("messages", 2)
    )
    agent = _create_agent(middleware=[middleware])

    for turn in range(1, 4):
        image = {"type": "image_url", "image_url": {"url": _data_uri(turn)}}
        _ask(agent, [image])

        assert set(_removed_counts(_last_trace())) == {None}
