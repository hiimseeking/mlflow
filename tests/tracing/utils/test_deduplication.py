import copy
import hashlib
from dataclasses import dataclass
from unittest import mock

import pytest

import mlflow
from mlflow.entities import SpanType
from mlflow.exceptions import MlflowException
from mlflow.tracing.config import TracingConfig
from mlflow.tracing.fluent import start_span_no_context
from mlflow.tracing.utils.deduplication import (
    DeduplicationState,
    SpanDeduplication,
    _drop_before_new_messages,
    _drop_earlier_turns,
    _get_message_key,
    _get_new_messages,
    _map_content,
)

from tests.tracing.helper import get_traces

_LONG = "x" * 501
_DIGEST = hashlib.sha256(_LONG.encode()).hexdigest()[:12]


@dataclass
class _Message:
    type: str
    content: str


def _reference(owner):
    return f"[Deduplicated: same content as span {owner.span_id}, sha256:{_DIGEST}]"


def _start_span(name, state, parent=None, span_type=SpanType.CHAIN, inputs=None):
    span = start_span_no_context(name, span_type=span_type, parent_span=parent, inputs=inputs)
    span._deduplication = SpanDeduplication(state, [])
    return span


def test_repeated_content_refers_to_first_span_to_end():
    state = DeduplicationState("medium")
    inputs = {"messages": [{"role": "user", "content": _LONG}]}
    original_inputs = copy.deepcopy(inputs)

    root = _start_span("root", state, inputs=inputs)
    first = _start_span("first", state, parent=root, inputs=inputs)
    second = _start_span("second", state, parent=root, inputs=inputs)
    # The span that started later ends first, so it records the content.
    second.end(outputs={"nested": [{"content": _LONG}]})
    first.end(outputs={"nested": [{"content": _LONG}]})
    root.end(outputs=inputs)

    spans = {s.name: s for s in get_traces()[0].data.spans}
    assert spans["second"].inputs == inputs
    assert spans["second"].outputs == {"nested": [{"content": _LONG}]}
    assert spans["first"].inputs == {"messages": [{"role": "user", "content": _reference(second)}]}
    assert spans["first"].outputs == {"nested": [{"content": _reference(second)}]}
    assert spans["root"].inputs == inputs
    assert spans["root"].outputs == inputs
    assert inputs == original_inputs


@pytest.mark.parametrize(
    "span_type", [SpanType.CHAT_MODEL, SpanType.LLM, SpanType.TOOL, SpanType.RETRIEVER]
)
def test_outputs_read_by_scorers_are_kept(span_type):
    state = DeduplicationState("medium")
    value = {"content": _LONG}

    root = _start_span("root", state)
    first = _start_span("first", state, parent=root, inputs=value)
    first.end()
    second = _start_span("second", state, parent=root, span_type=span_type, inputs=value)
    second.end(outputs=value)
    root.end()

    spans = {s.name: s for s in get_traces()[0].data.spans}
    assert spans["second"].inputs == {"content": _reference(first)}
    assert spans["second"].outputs == value


@pytest.mark.parametrize(
    "content", ["x" * 500, "[Deduplicated: same content as span abc, sha256:123]"]
)
def test_short_content_is_kept(content):
    state = DeduplicationState("medium")
    root = _start_span("root", state)
    for name in ["first", "second"]:
        _start_span(name, state, parent=root, inputs={"content": content}).end()
    root.end()

    assert [s.inputs for s in get_traces()[0].data.spans[1:]] == [{"content": content}] * 2


def test_text_blocks_of_list_content():
    state = DeduplicationState("medium")
    image = {"type": "image_url", "image_url": {"url": _LONG}}
    blocks = [_LONG, {"type": "text", "text": _LONG}, image]

    root = _start_span("root", state)
    first = _start_span("first", state, parent=root, inputs={"content": _LONG})
    first.end()
    _start_span("second", state, parent=root, inputs={"content": blocks}).end()
    root.end()

    spans = {s.name: s for s in get_traces()[0].data.spans}
    assert spans["second"].inputs == {
        "content": [_reference(first), {"type": "text", "text": _reference(first)}, image]
    }


def test_span_without_repeated_content_is_not_rewritten():
    state = DeduplicationState("medium")
    span = _start_span("root", state, inputs={"content": _LONG})

    with mock.patch.object(span, "set_attribute", wraps=span.set_attribute) as set_attribute:
        state.reference_repeated_content(span)

    set_attribute.assert_not_called()
    span.end()


def test_span_outside_of_autologging_is_untouched():
    mlflow.tracing.configure(deduplication="max")
    with mlflow.start_span("root"):
        for name in ["first", "second"]:
            with mlflow.start_span(name) as span:
                span.set_inputs({"content": _LONG})

    assert [s.inputs for s in get_traces()[0].data.spans[1:]] == [{"content": _LONG}] * 2


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": "hi"},
        {"type": "human", "content": "hi", "id": "1"},
        {"role": "human", "content": [{"type": "text", "text": "hi"}]},
        ("user", "hi"),
        ["human", ["hi"]],
        _Message("human", "hi"),
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"role": "user", "content": [{"type": "output_text", "text": "hi"}, ""]},
    ],
)
def test_message_forms_have_the_same_key(message):
    assert _get_message_key(message) == ("user", ("hi",))


@pytest.mark.parametrize(
    "value",
    [
        "hi",
        ["user"],
        ["hello", "there"],
        {"name": "tool"},
        {"type": "document", "content": "hi"},
        {"role": "critic", "content": "hi"},
        _Message("document", "hi"),
        1,
        None,
    ],
)
def test_non_messages_have_no_key(value):
    assert _get_message_key(value) is None


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ({"messages": "hi"}, ["hi"]),
        ({"messages": ("user", "hi")}, ["hi"]),
        ({"messages": {"role": "user", "content": "hi"}}, ["hi"]),
        ({"messages": _Message("human", "hi")}, ["hi"]),
        ({"messages": ["a", "b"]}, ["a", "b"]),
        ({"messages": [("user", "a"), ("ai", "b"), ("user", "c"), ("user", "d")]}, ["c", "d"]),
        ({"messages": [("user", "a"), ("tool", "b"), ("user", "c")]}, ["c"]),
        ({"messages": [("user", "a"), ("assistant", "b")]}, []),
        ([{"role": "user", "content": "hi"}], ["hi"]),
        # Prompts of a non-chat model are not messages.
        (["a prompt"], []),
        ({"question": "hi"}, []),
        ("hi", []),
        (None, []),
        # Messages without text can't be told apart.
        ({"messages": [("user", [{"type": "image_url", "image_url": "a"}])]}, []),
        ({"messages": [("user", "")]}, []),
    ],
)
def test_get_new_messages(inputs, expected):
    assert _get_new_messages(inputs) == [("user", (text,)) for text in expected]


@pytest.mark.parametrize(
    ("messages", "kept"),
    [
        # The last match wins, and system messages before it are kept.
        (
            [("system", "s"), ("user", "yes"), ("ai", "a"), ("user", "yes"), ("ai", "b")],
            [("system", "s"), ("user", "yes"), ("ai", "b")],
        ),
        # Nothing precedes the current turn.
        ([("system", "s"), ("user", "yes")], None),
        # No response precedes the match, so what does is part of the current turn.
        ([("ai", "a"), ("user", "context"), ("system", "s"), ("user", "yes")], None),
        # The current turn isn't in the list.
        ([("user", "no"), ("ai", "a")], None),
        # A rewrite of the history.
        ([{"type": "remove", "content": ""}, ("ai", "a"), ("user", "yes")], None),
        # An item that isn't a message.
        ([("ai", "a"), "yes", ("user", "yes")], None),
        # A serialized `("user", "yes")` tuple, not a list of two messages.
        (["user", "yes"], None),
        ([], None),
    ],
)
def test_drop_before_new_messages(messages, kept):
    result, removed_count = _drop_before_new_messages(messages, [("user", ("yes",))])

    assert result == (messages if kept is None else kept)
    assert removed_count == len(messages) - len(result)


def test_drop_before_new_messages_requires_the_whole_sequence():
    messages = [("user", "a"), ("user", "b"), ("ai", "c"), ("user", "b")]
    new_messages = [("user", ("a",)), ("user", ("b",))]

    assert _drop_before_new_messages(messages, new_messages) == (messages, 0)


def test_get_new_messages_with_text_and_media():
    blocks = [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": "a"}]

    assert _get_new_messages({"messages": [("user", blocks)]}) == [("user", ("hi", None))]


def test_nothing_is_copied_without_changes():
    node = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}

    assert _map_content(node, lambda text: text) is node
    result, removed_count = _drop_earlier_turns(node, [("user", ("hi",))])
    assert result is node
    assert removed_count == 0


def test_drop_earlier_turns_does_not_modify_the_value():
    history = [("user", "a"), ("ai", "b"), ("user", "c")]
    node = {"state": [{"messages": history}], "other": {"content": "a"}}
    original = copy.deepcopy(node)

    result, removed_count = _drop_earlier_turns(node, [("user", ("c",))])

    assert result == {"state": [{"messages": [("user", "c")]}], "other": {"content": "a"}}
    assert removed_count == 2
    assert node == original


def test_tracing_config_rejects_invalid_deduplication():
    with pytest.raises(MlflowException, match="`deduplication` must be one of"):
        TracingConfig(deduplication="on")
