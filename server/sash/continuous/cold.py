# Adapted from Lumine2 sash/server.py for offline cold-only inference (Apache-2.0).
"""Offline cold-only SASH server. One serialized decoder per process."""

import base64
import copy
import io
import re
import threading
from types import SimpleNamespace

from PIL import Image

from sash.protocol.action_validation import validate_action_reply
from sash.protocol.reasoning_history import ReasoningHistory, check_thought_format

_inference_lock = threading.Lock()
_predecoded_tls = threading.local()
_reasoning = True
_reasoning_history_rounds = 3
_executor = None


def require(ok):
    if not ok:
        raise ValueError("invalid request or state")


def clean(value):
    require(
        type(value) is str
        and len(value) <= 2048
        and "<|" not in value
        and "\0" not in value
    )
    return value


def request(body):
    require(
        set(body)
        <= set(
            ["messages", "model", "max_tokens", "stream", "include_reasoning_context"]
        )
    )
    require(body.get("stream", False) is False)
    require(type(body.get("include_reasoning_context", False)) is bool)
    clean(body.get("model", ""))
    n = body.get("max_tokens", 512)
    require(type(n) is int and 1 <= n <= 512)
    messages = body["messages"]
    require(len(messages) in (1, 2))
    system = ""
    if len(messages) == 2:
        require(
            set(messages[0]) == {"role", "content"} and messages[0]["role"] == "system"
        )
        system = clean(messages[0]["content"])
    user = copy.deepcopy(messages[-1])
    require(
        set(user) == {"role", "content", "observation_index"} and user["role"] == "user"
    )
    i = user["observation_index"]
    require(type(i) is int and 0 <= i < 2**53)
    parts = user["content"]
    require(type(parts) is list and 1 <= len(parts) <= 2)
    require(sorted(p["type"] for p in parts) == ["image_url", "text"][: len(parts)])
    for p in parts:
        require(set(p) == {"type", p["type"]})
        if p["type"] == "text":
            clean(p["text"])
        else:
            image = p["image_url"]
            if type(image) is str:
                image = p["image_url"] = dict(url=image)
            require(set(image) == {"url"})
            url = image["url"]
            require(
                len(url) <= 4200000
                and url.startswith(
                    ("data:image/png;base64,", "data:image/jpeg;base64,")
                )
            )
            raw = base64.b64decode(url.split(",", 1)[1], validate=True)
            with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
                require(
                    im.width * im.height <= 1280 * 720
                    and im.mode == "RGB"
                    and not im.is_animated
                )
                im.load()
    return system, user, n


def _decode_image(data_url: str) -> tuple[bytes, bool]:
    """Return (raw_bytes, is_jpeg). Caller passes raw bytes to _image_preprocess."""
    if data_url.startswith("data:"):
        mime, encoded = data_url.split(",", 1)
        is_jpeg = "jpeg" in mime or "jpg" in mime
    else:
        encoded = data_url
        is_jpeg = False
    raw = base64.b64decode(encoded)
    # Detect JPEG by magic bytes if MIME was absent or generic.
    if not is_jpeg:
        is_jpeg = raw[:2] == b"\xff\xd8"
    return raw, is_jpeg


def _parse_user_content(content) -> tuple[str, tuple[bytes, bool] | None]:
    if isinstance(content, str):
        return content, None
    text = ""
    image = None
    for part in content:
        if part.get("type") == "text":
            text = part.get("text", "")
        elif part.get("type") == "image_url":
            raw = part.get("image_url", "")
            url = raw.get("url", "") if isinstance(raw, dict) else raw
            if url:
                image = _decode_image(url)
    return text, image


def _prepare_chat(messages: list[dict], streaming: bool = False) -> tuple:
    """Parse messages and align cache.
    Non-streaming: client sends full history; evict to match client's window.
    Streaming: client sends only current turn; skip history alignment (server
               owns eviction via _check_capacity auto_evict=True).
    Returns (prefill_msgs, images, image_wh, n_evicted, cold_start).
    images is a list of (bytes, is_jpeg) — one per image in prefill_msgs, in order."""
    if not messages:
        raise ValueError("messages must not be empty")

    idx = 0
    system = None
    if messages[0]["role"] == "system":
        system = messages[0]["content"]
        idx = 1

    tail = messages[idx:]
    if not tail or tail[-1]["role"] != "user":
        raise ValueError("last message must be from user")

    new_user_msg = tail[-1]
    history_pairs = tail[:-1]

    if len(history_pairs) % 2 != 0:
        raise ValueError("history must be complete user/assistant pairs")

    pre = getattr(_predecoded_tls, "entry", None)
    if pre is not None and (
        pre.get("source_content") is new_user_msg["content"]
        or pre.get("source_content") == new_user_msg["content"]
    ):
        cur_image = (pre["raw"], pre["is_jpeg"])
        image_wh = pre["image_wh"]
    else:
        _, cur_image = _parse_user_content(new_user_msg["content"])
        if cur_image is not None:
            raw_bytes, _ = cur_image
            pil_meta = Image.open(io.BytesIO(raw_bytes))
            image_wh = pil_meta.size
        else:
            image_wh = None

    n_evicted = 0

    cold_start = True
    if cold_start:
        _state.system_prompt = system
        sys_msgs = [{"role": "system", "content": system}] if system else []
        # Collect images from all history user turns + current turn, in order.
        history_images = []
        for msg in history_pairs:
            if msg["role"] == "user":
                _, img = _parse_user_content(msg["content"])
                if img is not None:
                    history_images.append(img)
        images = history_images + ([cur_image] if cur_image else [])
        return (
            sys_msgs + history_pairs + [new_user_msg],
            images,
            image_wh,
            n_evicted,
            True,
        )


def _record_history(user_message: dict, reply: str) -> None:
    """Publish a completed turn to server-owned history, for both API modes.

    Streaming used to skip this entirely: the turn's KV was written but never
    recorded, so the next non-streaming request saw fewer history turns than
    cached turns and _prepare_chat evicted real context to match.

    <|im_end|> is the chat envelope, not assistant content.  apply_chat_template
    re-adds it whenever history is re-templated (cold start, --stateless), so
    storing it here would double it.

    Reasoning mode only records the turn and its boundary here; the cache work happens in
    _advance_context_window, possibly after the response is sent.
    """
    if _reasoning:
        if _state.reasoning_context is None:
            _state.reasoning_context = ReasoningHistory(_reasoning_history_rounds)
        context = _state.reasoning_context
        _state.reasoning_boundary = context.append_turn(user_message, reply)
        if _state.reasoning_boundary == "reasoning_new_thought":
            # Reuse this turn's vision embeddings when compacting it into the
            # reasoning prefix, so the frame is not re-encoded.
            vis_cached = getattr(_executor, "_last_turn_vision", None)
            _state.pending_reasoning_turn = (
                user_message if vis_cached is not None else copy.deepcopy(user_message),
                reply.removesuffix("<|im_end|>"),
                vis_cached,
            )
        else:
            _state.pending_reasoning_turn = None
        _state.history = context.messages
        return
    _state.history.append(copy.deepcopy(user_message))
    _state.history.append(
        {"role": "assistant", "content": reply.removesuffix("<|im_end|>")}
    )


def _reasoning_messages(messages: list[dict]) -> list[dict]:
    """Rebuild from live state after a reset instead of reusing a stale snapshot."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    # Shallow list copy avoids cloning historical base64 image dicts every turn.
    return system + list(_state.history) + [copy.deepcopy(messages[-1])]


def _handle_chat(
    messages: list[dict],
    max_tokens: int,
    parse_ms: float = 0.0,
    action_only: bool = False,
) -> tuple[str, dict]:
    """Returns (reply, log_extras) — log_extras is merged into the request event."""
    if _reasoning:
        messages = _reasoning_messages(messages)
    return _run_turn(messages, max_tokens, parse_ms)


def _run_turn(messages, max_tokens, parse_ms):
    prefill, images, _, _, _ = _prepare_chat(messages)
    return _state.decoder(copy.deepcopy(prefill), images, max_tokens), {}


def infer(history, system, user, n, decoder):
    global _state
    with _inference_lock:
        _state = SimpleNamespace(
            history=history.messages, reasoning_context=history, decoder=decoder
        )
        try:
            messages = [dict(role="system", content=system), user]
            reply, _ = _handle_chat(messages, n)
            require(type(reply) is str and len(reply) <= 4096)
            reply = reply.removesuffix("<|im_end|>")
            prefix = reply.partition("<|action_start|>")[0]
            try:
                validate_action_reply(reply)
                if prefix:
                    require(
                        re.fullmatch(
                            r"<\|thought_start\|>(?:(?!<\|).)+<\|thought_end\|>\s*",
                            prefix,
                            re.DOTALL,
                        )
                    )
                    require(check_thought_format(prefix)["accepted"])
            except ValueError:
                return reply
            _record_history(user, reply)
            history.drop_oldest_actions(max(0, history.action_frames - 2))
            return reply
        finally:
            _state = None


def chat_completions(body, handler):
    """In-process /v1/chat/completions. No HTTP listener or alternate routes."""
    system, user, n = request(body)
    reply = handler(system, user, n)
    return {
        "object": "chat.completion",
        "model": body.get("model", "lumine"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }
