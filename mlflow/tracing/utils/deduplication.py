"""
Deduplication of message content in autologged traces, enabled with
`mlflow.tracing.configure(deduplication=...)`.

Agent frameworks record the system prompt and the whole conversation history in every span of
every turn, so the storage used by a session grows quadratically with its length.

This module must not import any agent framework, since it is part of `mlflow-tracing`.
"""

import hashlib
import logging
import threading
from typing import Any, Literal

from mlflow.entities.span import LiveSpan, SpanType
from mlflow.tracing.config import get_config
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import set_span_chat_tools

_logger = logging.getLogger(__name__)

# Content up to this length is always kept, since a reference would save little.
_MIN_DEDUPLICATED_CHARS = 500

# Scorers read the outputs of these spans, so they are always recorded as they are.
_PRESERVED_OUTPUT_SPAN_TYPES = (
    SpanType.CHAT_MODEL,
    SpanType.LLM,
    SpanType.TOOL,
    SpanType.RETRIEVER,
)

_ROLE_ALIASES = {"human": "user", "ai": "assistant", "developer": "system"}
_ROLES = {*_ROLE_ALIASES, *_ROLE_ALIASES.values(), "tool", "function"}
# Roles of the messages that end a turn.
_RESPONSE_ROLES = ("assistant", "tool", "function")

# The role of a message and its text blocks, with None standing in for each non-text block.
_MessageKey = tuple[str, tuple[str | None, ...]]


class DeduplicationState:
    """
    What the autologged spans of one trace share to deduplicate their content. It is held by the
    in-memory trace, so it is released together with the trace.
    """

    def __init__(self, mode: Literal["medium", "max"], new_messages: list[_MessageKey]):
        self.mode = mode
        # The messages that the current turn added to the conversation.
        self._new_messages = new_messages
        # Content hash -> ID of the span that records the content in full.
        self._owners: dict[str, str] = {}
        # Spans of parallel tools and subgraphs end in different threads.
        self._lock = threading.Lock()

    def trim_earlier_turns(self, span: LiveSpan, outputs: Any) -> Any:
        """
        In "max" mode, remove the messages of earlier turns from the span. Must be called before
        the span ends, so that span processors see the span as it is going to be recorded.

        Args:
            span: The span that is about to end.
            outputs: The outputs that have not been set on the span yet.

        Returns:
            The outputs that still have to be set on the span.
        """
        if self.mode != "max" or not self._new_messages:
            return outputs
        try:
            # Without a session, the earlier turns can't be found in other traces.
            if not _has_session(span.trace_id):
                return outputs
            if outputs is not None:
                span.set_outputs(outputs)
                outputs = None
            self._trim(span)
        except Exception as e:
            _log_failure(span, e)
        return outputs

    def _trim(self, span: LiveSpan):
        values = {SpanAttributeKey.INPUTS: span.inputs}
        if span.span_type not in _PRESERVED_OUTPUT_SPAN_TYPES:
            values[SpanAttributeKey.OUTPUTS] = span.outputs

        trimmed = {}
        removed_count = 0
        for key, value in values.items():
            count = 0
            # Message lists are also passed around without a wrapping dict.
            if isinstance(value, list):
                value, count = _drop_before_new_messages(value, self._new_messages)
            value, nested_count = _drop_earlier_turns(value, self._new_messages)
            if count + nested_count:
                trimmed[key] = value
                removed_count += count + nested_count

        if not trimmed:
            return

        recorded_before = _recorded_content(span)
        for key, value in trimmed.items():
            span.set_attribute(key, value)
            span._update_referenced_volumes(key)
        span.set_attribute(SpanAttributeKey.REMOVED_MESSAGE_COUNT, removed_count)

        # Don't upload media that only the removed messages referred to.
        recorded_after = _recorded_content(span)
        for attachment_id in list(span._attachments):
            if attachment_id in recorded_before and attachment_id not in recorded_after:
                del span._attachments[attachment_id]

    def reference_repeated_content(self, span: LiveSpan):
        """
        Replace long message content that another span of the trace already records with a
        reference to that span. Must be called after the span processors, so that the content
        that they leave is what gets compared and recorded.
        """
        try:
            # The root span is what evaluation and the trace preview read.
            is_root = span.parent_id is None
            values = [
                (SpanAttributeKey.INPUTS, span.inputs, not is_root),
                (
                    SpanAttributeKey.OUTPUTS,
                    span.outputs,
                    not is_root and span.span_type not in _PRESERVED_OUTPUT_SPAN_TYPES,
                ),
            ]
            replaced = {}
            for key, value, can_replace in values:
                new_value = self._reference_content(value, span.span_id, can_replace)
                if new_value != value:
                    replaced[key] = new_value
            for key, value in replaced.items():
                span.set_attribute(key, value)
        except Exception as e:
            _log_failure(span, e)

    def _reference_content(self, node: Any, span_id: str, can_replace: bool) -> Any:
        """Return a copy of the node with the long `content` of its dicts deduplicated."""

        def reference(text: str) -> str:
            if len(text) <= _MIN_DEDUPLICATED_CHARS:
                return text
            digest = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
            with self._lock:
                owner = self._owners.setdefault(digest, span_id)
            if owner == span_id or not can_replace:
                return text
            return f"[Deduplicated: same content as span {owner}, sha256:{digest[:12]}]"

        def reference_block(block: Any) -> Any:
            match block:
                case str():
                    return reference(block)
                case {"text": str(text)}:
                    return {**block, "text": reference(text)}
            return block

        if isinstance(node, list):
            return [self._reference_content(item, span_id, can_replace) for item in node]
        if not isinstance(node, dict):
            return node
        result = {k: self._reference_content(v, span_id, can_replace) for k, v in node.items()}
        match result.get("content"):
            case str(text):
                result["content"] = reference(text)
            case list(blocks):
                result["content"] = [reference_block(block) for block in blocks]
        return result


def attach_deduplication(span: LiveSpan, parent_span: LiveSpan | None, inputs: Any):
    """
    Enable deduplication for an autologged span, if it is configured.

    Args:
        span: The span that has just started.
        parent_span: The autologged span of the calling component, or None if there is none. The
            span follows its parent, so that a configuration change doesn't apply to a part of a
            running trace only.
        inputs: The inputs of the span, as passed by the framework.
    """
    try:
        if parent_span is not None:
            span._deduplication = parent_span._deduplication
            return

        mode = get_config().deduplication
        if mode == "off":
            return

        with InMemoryTraceManager.get_instance().get_trace(span.trace_id) as trace:
            if trace is None:
                return
            if trace.deduplication is None:
                trace.deduplication = DeduplicationState(mode, _get_new_messages(inputs))
            span._deduplication = trace.deduplication
    except Exception as e:
        _log_failure(span, e)


def deduplicate_tool_definitions(span: LiveSpan, invocation_params: dict[str, Any]):
    """
    Record the tool definitions of a model call once, in `mlflow.chat.tools`, instead of also
    keeping them in the invocation parameters. Only OpenAI-style definitions can be moved there
    without losing information.
    """
    try:
        tools = invocation_params.get("tools")
        if not tools or not all(
            isinstance(t, dict) and t.get("type") == "function" and "function" in t for t in tools
        ):
            return
        # Pass the raw dicts, since `ChatTool` drops parts of the JSON schema.
        set_span_chat_tools(span, tools)
        span.set_attribute(
            "invocation_params", {k: v for k, v in invocation_params.items() if k != "tools"}
        )
    except Exception as e:
        _log_failure(span, e)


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
        case [str(role), content] if role in _ROLES:
            pass
        case _ if hasattr(message, "content") and hasattr(message, "type"):
            role = getattr(message, "role", None) or message.type
            content = message.content
        case _:
            return None
    if not isinstance(role, str):
        return None

    parts = []
    for block in content if isinstance(content, list) else [content]:
        match block:
            case str(text) | {"type": "text", "text": str(text)}:
                if text:
                    parts.append(text)
            case None:
                pass
            case _:
                parts.append(None)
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
    return new_messages[::-1]


def _drop_earlier_turns(node: Any, new_messages: list[_MessageKey]) -> tuple[Any, int]:
    """
    Return a copy of the node with earlier turns removed from its `messages` lists, along with the
    number of removed messages.
    """
    removed_count = 0
    if isinstance(node, dict):
        result = {}
        for key, value in node.items():
            count = 0
            if key == "messages" and isinstance(value, list):
                value, count = _drop_before_new_messages(value, new_messages)
            result[key], nested_count = _drop_earlier_turns(value, new_messages)
            removed_count += count + nested_count
        return result, removed_count
    if isinstance(node, list):
        result = []
        for item in node:
            item, count = _drop_earlier_turns(item, new_messages)
            result.append(item)
            removed_count += count
        return result, removed_count
    return node, 0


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
