"""
Deduplication of message content in autologged traces, enabled with
`mlflow.tracing.configure(deduplication=...)`.

Agent frameworks record the system prompt and the whole conversation history in every span of
every turn, so the storage used by a session grows quadratically with its length.

This module must not import any agent framework, since it is part of `mlflow-tracing`.
"""

import functools
import hashlib
import logging
import threading
from typing import Any, Callable, Literal

import pydantic

from mlflow.entities.span import LiveSpan, SpanType
from mlflow.tracing.config import get_config
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import set_span_chat_tools
from mlflow.tracing.utils.truncation import _TEXT_PART_TYPES

_logger = logging.getLogger(__name__)

# Content up to this length is always kept, since a reference would save little.
_MIN_DEDUPLICATED_CHARS = 500

# What replaces content that another span records in full. The digest is the start of the
# SHA-256 hex digest of the content.
_REFERENCE_FORMAT = "[Deduplicated: same content as span {span_id}, sha256:{digest}]"

# Scorers read the outputs of these spans, so they are always recorded as they are.
_PRESERVED_OUTPUT_SPAN_TYPES = (
    SpanType.CHAT_MODEL,
    SpanType.LLM,
    SpanType.TOOL,
    SpanType.RETRIEVER,
)

_ROLE_ALIASES = {"human": "user", "ai": "assistant", "developer": "system"}
# "remove" is the type of a `RemoveMessage`.
_ROLES = {*_ROLE_ALIASES, *_ROLE_ALIASES.values(), "tool", "function", "remove"}
# Roles of the messages that end a turn.
_RESPONSE_ROLES = ("assistant", "tool", "function")

# The role of a message and its text blocks, with None standing in for each non-text block.
_MessageKey = tuple[str, tuple[str | None, ...]]


class DeduplicationState:
    """
    What the autologged spans of one trace share to deduplicate their content. It is held by the
    in-memory trace, so it is released together with the trace.
    """

    def __init__(self, mode: Literal["off", "medium", "max"]):
        self.mode = mode
        # Content hash -> ID of the span that records the content in full.
        self._owners: dict[str, str] = {}
        # Spans of parallel tools and subgraphs end in different threads.
        self._lock = threading.Lock()

    def reference_repeated_content(self, span: LiveSpan):
        try:
            # The root span is what evaluation and the trace preview read. It ends last, so no
            # other span could refer to it either.
            if span.parent_id is None:
                return
            replaced = {}
            for key, value, can_replace in [
                (SpanAttributeKey.INPUTS, span.inputs, True),
                (
                    SpanAttributeKey.OUTPUTS,
                    span.outputs,
                    span.span_type not in _PRESERVED_OUTPUT_SPAN_TYPES,
                ),
            ]:
                reference = functools.partial(
                    self._reference, span_id=span.span_id, can_replace=can_replace
                )
                if (new_value := _map_content(value, reference)) is not value:
                    replaced[key] = new_value
            for key, value in replaced.items():
                span.set_attribute(key, value)
        except Exception as e:
            _log_failure(span, e)

    def _reference(self, text: str, span_id: str, can_replace: bool) -> str:
        """
        Return what to record for a text in the given span. A span that must keep the text still
        becomes its owner if it is the first one to have it.
        """
        if len(text) <= _MIN_DEDUPLICATED_CHARS:
            return text
        digest = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
        with self._lock:
            owner = self._owners.setdefault(digest, span_id)
        if owner == span_id or not can_replace:
            return text
        return _REFERENCE_FORMAT.format(span_id=owner, digest=digest[:12])


# Shared by all the traces that started with deduplication off.
_DISABLED = DeduplicationState("off")


class SpanDeduplication:
    """
    How one autologged span deduplicates its content. In "max" mode, earlier turns are removed
    from the inputs and outputs before they are set on the span, so that their content is never
    processed, e.g. as attachments. What can't be read in that form, such as custom state objects,
    is trimmed from the recorded content before the span ends.
    """

    def __init__(self, trace: DeduplicationState, new_messages: list[_MessageKey]):
        self.trace = trace
        # The messages that the current turn added to the conversation, shared by the spans of one
        # run. Empty if earlier turns must not be removed.
        self.new_messages = new_messages
        # Attribute key -> number of messages removed from it.
        self._removed_counts: dict[str, int] = {}

    def trim(self, span: LiveSpan, key: str, value: Any) -> Any:
        """Return the inputs or outputs to set on the span, without earlier turns."""
        try:
            if self._trims(span, key):
                value, self._removed_counts[key] = _drop_earlier_turns(value, self.new_messages)
        except Exception as e:
            _log_failure(span, e)
        return value

    def trim_before_end(self, span: LiveSpan, outputs: Any) -> Any:
        """
        Remove earlier turns from a span that is about to end. Must be called before the span
        processors, so that they see the span as it is going to be recorded.

        Args:
            span: The span that is about to end.
            outputs: The outputs that have not been set on the span yet.

        Returns:
            The outputs that still have to be set on the span.
        """
        try:
            if not self.new_messages or not _has_session(span.trace_id):
                return outputs
            if outputs is not None:
                span.set_outputs(self.trim(span, SpanAttributeKey.OUTPUTS, outputs))
                outputs = None
            self._trim_recorded(span)
            if removed_count := sum(self._removed_counts.values()):
                span.set_attribute(SpanAttributeKey.REMOVED_MESSAGE_COUNT, removed_count)
        except Exception as e:
            _log_failure(span, e)
        return outputs

    def reference_repeated_content(self, span: LiveSpan):
        """
        Replace long message content that another span of the trace already records with a
        reference to that span. Must be called after the span processors, so that the content
        that they leave is what gets compared and recorded.
        """
        self.trace.reference_repeated_content(span)

    def _trims(self, span: LiveSpan, key: str) -> bool:
        if key == SpanAttributeKey.OUTPUTS and span.span_type in _PRESERVED_OUTPUT_SPAN_TYPES:
            return False
        # Without a session, the earlier turns can't be found in other traces.
        return bool(self.new_messages) and _has_session(span.trace_id)

    def _trim_recorded(self, span: LiveSpan):
        trimmed = {}
        for key, value in [
            (SpanAttributeKey.INPUTS, span.inputs),
            (SpanAttributeKey.OUTPUTS, span.outputs),
        ]:
            if self._trims(span, key):
                value, count = _drop_earlier_turns(value, self.new_messages)
                if count:
                    trimmed[key] = value, count
        if not trimmed:
            return

        recorded_before = _recorded_content(span)
        for key, (value, count) in trimmed.items():
            span.set_attribute(key, value)
            self._removed_counts[key] = self._removed_counts.get(key, 0) + count
            span._update_referenced_volumes(key)
            if key in span._inline_media:
                span._apply_uc_inline_media_budget(key, keeps_placeholders=True)

        # Don't upload media that only the removed messages referred to.
        recorded_after = _recorded_content(span)
        for attachment_id in list(span._attachments):
            if attachment_id in recorded_before and attachment_id not in recorded_after:
                del span._attachments[attachment_id]


def attach_deduplication(span: LiveSpan, parent_run_span: LiveSpan | None, inputs: Any):
    """
    Enable deduplication for an autologged span, if it is configured.

    Args:
        span: The span that has just started.
        parent_run_span: The autologged span of the calling run, or None if the span starts a run.
        inputs: The inputs of the span, as passed by the framework.
    """
    try:
        if parent_run_span is not None:
            if parent := getattr(parent_run_span, "_deduplication", None):
                span._deduplication = SpanDeduplication(parent.trace, parent.new_messages)
            return

        with InMemoryTraceManager.get_instance().get_trace(span.trace_id) as trace:
            if trace is None:
                return
            # Fixed by the first autologged span of the trace, "off" included.
            if trace.deduplication is None:
                mode = get_config().deduplication
                trace.deduplication = _DISABLED if mode == "off" else DeduplicationState(mode)
            state = trace.deduplication
        if state.mode == "off":
            return

        new_messages = []
        # A run started inside another one without receiving its callbacks, e.g. a subagent that
        # a tool invokes, got its inputs from the running turn, so nothing is removed from them.
        if state.mode == "max" and not _has_autologged_ancestor(span):
            new_messages = _get_new_messages(inputs)
        span._deduplication = SpanDeduplication(state, new_messages)
    except Exception as e:
        _log_failure(span, e)


def record_tool_definitions_once(span: LiveSpan, invocation_params: dict[str, Any]) -> bool:
    """
    Record the tool definitions of a model call in `mlflow.chat.tools` only, instead of also
    keeping them in the invocation parameters. Only OpenAI-style definitions can be moved there
    without losing information.

    Returns:
        Whether the definitions were recorded. If not, the caller records them as usual.
    """
    try:
        tools = invocation_params.get("tools")
        if not tools or not all(
            isinstance(t, dict) and t.get("type") == "function" and "function" in t for t in tools
        ):
            return False
        # Pass the raw dicts, since `ChatTool` drops parts of the JSON schema.
        set_span_chat_tools(span, tools)
        span.set_attribute(
            "invocation_params", {k: v for k, v in invocation_params.items() if k != "tools"}
        )
    except pydantic.ValidationError:
        return False
    except Exception as e:
        _log_failure(span, e)
        return False
    return True


def _log_failure(span: LiveSpan, error: Exception):
    _logger.warning(
        f"Failed to deduplicate the content of span {span.name}: {error}",
        exc_info=_logger.isEnabledFor(logging.DEBUG),
    )


def _has_session(trace_id: str) -> bool:
    with InMemoryTraceManager.get_instance().get_trace(trace_id) as trace:
        return trace is not None and bool(
            trace.info.trace_metadata.get(TraceMetadataKey.TRACE_SESSION)
        )


def _has_autologged_ancestor(span: LiveSpan) -> bool:
    trace_manager = InMemoryTraceManager.get_instance()
    while span.parent_id and (
        span := trace_manager.get_span_from_id(span.trace_id, span.parent_id)
    ):
        if span._deduplication:
            return True
    return False


def _recorded_content(span: LiveSpan) -> str:
    keys = (SpanAttributeKey.INPUTS, SpanAttributeKey.OUTPUTS)
    return "".join(span._span.attributes.get(key, "") for key in keys)


def _get_message_key(message: Any) -> _MessageKey | None:
    """
    Get what identifies a message in any of the forms that LangGraph accepts, or None if the
    value is not a message. Message IDs are not used, since model inputs don't have them.
    """
    match message:
        case {"content": content}:
            role = message.get("role") or message.get("type")
        case [role, content]:
            pass
        case _ if hasattr(message, "content") and hasattr(message, "type"):
            role = getattr(message, "role", None) or message.type
            content = message.content
        case _:
            return None
    if not isinstance(role, str) or role not in _ROLES:
        return None

    parts = []
    for block in content if isinstance(content, list) else [content]:
        match block:
            case None:
                text = ""
            case str(text):
                pass
            case {"type": block_type, "text": str(text)} if block_type in _TEXT_PART_TYPES:
                pass
            case _:
                text = None
        if text != "":
            parts.append(text)
    return _ROLE_ALIASES.get(role, role), tuple(parts)


def _get_new_messages(inputs: Any) -> list[_MessageKey]:
    """
    Get the messages that a turn adds to the conversation, which are the ones after the last
    response. With a checkpointer the inputs only hold new messages, but callers that keep the
    history themselves pass all of it.
    """
    match inputs:
        case {"messages": messages}:
            messages = messages if isinstance(messages, list) else [messages]
            messages = [("user", m) if isinstance(m, str) else m for m in messages]
        case list():
            messages = inputs
        case _:
            return []

    new_messages = []
    for message in reversed(messages):
        key = _get_message_key(message)
        if key is None:
            return []
        if key[0] in _RESPONSE_ROLES:
            break
        if key[0] != "remove":
            new_messages.append(key)
    # Messages without text, e.g. images alone, can't be told apart, since non-text content takes
    # a different form in each span. So they can't mark where the turn starts.
    if all(part is None for _, parts in new_messages for part in parts):
        return []
    return new_messages[::-1]


def _map_values(
    node: dict[Any, Any] | list[Any], func: Callable[[Any], Any]
) -> dict[Any, Any] | list[Any]:
    """Apply func to the values of a container, which is only copied if one of them changes."""
    result = node
    for key, value in node.items() if isinstance(node, dict) else enumerate(node):
        if (new_value := func(value)) is not value:
            if result is node:
                result = node.copy()
            result[key] = new_value
    return result


def _map_content(node: Any, func: Callable[[str], str]) -> Any:
    """
    Apply func to the texts under the `content` keys of the node, at any depth. The node is
    returned as is if func changes none of them.
    """

    def map_block(block: Any) -> Any:
        match block:
            case str():
                return func(block)
            case {"text": str(text)} if (new_text := func(text)) is not text:
                return {**block, "text": new_text}
        return block

    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return _map_values(node, visit)
        if not isinstance(node, dict):
            return node
        result = _map_values(node, visit)
        content = result.get("content")
        if isinstance(content, str):
            new_content = func(content)
        elif isinstance(content, list):
            new_content = _map_values(content, map_block)
        else:
            return result
        return result if new_content is content else {**result, "content": new_content}

    return visit(node)


def _drop_earlier_turns(node: Any, new_messages: list[_MessageKey]) -> tuple[Any, int]:
    """
    Remove earlier turns from the message lists of the node, and return it with the number of
    removed messages. Message lists are the values of `messages` keys and a bare list. The node is
    not modified, and returned as is if there is nothing to remove.
    """
    removed_count = 0

    def drop(messages: list[Any]) -> list[Any]:
        nonlocal removed_count
        kept, count = _drop_before_new_messages(messages, new_messages)
        removed_count += count
        return kept

    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return _map_values(node, visit)
        if not isinstance(node, dict):
            return node
        if isinstance(messages := node.get("messages"), list):
            if (kept := drop(messages)) is not messages:
                node = {**node, "messages": kept}
        return _map_values(node, visit)

    result = visit(drop(node) if isinstance(node, list) else node)
    return result, removed_count


def _drop_before_new_messages(
    messages: list[Any], new_messages: list[_MessageKey]
) -> tuple[list[Any], int]:
    """
    Remove what precedes the current turn in a message list, except for system messages. The list
    is returned as is if the current turn can't be located in it.
    """
    keys = [_get_message_key(m) for m in messages]
    # A `RemoveMessage` marks a rewrite of the history, e.g. a summarization, whose result must
    # stay recorded.
    if any(key is None or key[0] == "remove" for key in keys):
        return messages, 0

    length = len(new_messages)
    start = next(
        (i for i in range(len(keys) - length, -1, -1) if keys[i : i + length] == new_messages),
        None,
    )
    if start is None:
        return messages, 0
    # An earlier turn ends with a response. Anything else before the match belongs to the current
    # turn, e.g. the context that a subagent is given along with the user's question.
    previous_role = next((key[0] for key in reversed(keys[:start]) if key[0] != "system"), None)
    if previous_role not in _RESPONSE_ROLES:
        return messages, 0
    system_messages = [m for m, key in zip(messages[:start], keys) if key[0] == "system"]
    return system_messages + messages[start:], start - len(system_messages)
