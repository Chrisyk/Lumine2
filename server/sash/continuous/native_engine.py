# Adapted from Lumine2 sash/server.py for offline cold-only inference (Apache-2.0).
"""Cold graph execution only. SASH preprocessing, reasoning prefill and sampling."""

import copy
import threading
import time
from types import SimpleNamespace

from sash.kernels import triton_jit_guard
import torch
from transformers import AutoProcessor

from sash import engine, special_tokens
from sash.engine import DEVICE, DTYPE, MODEL_PATH, GraphExecutor, Req, _gumbel_argmax
from sash.special_tokens import ACTION_START_ID, IMAGE_PAD_ID, THOUGHT_START_ID
from sash.vision_preprocess import preprocess_image

_predecoded_tls = threading.local()


def initialize(started, deadline, warm_decode):
    global _executor, _processor, _ip, _ms
    if time.time() >= deadline:
        raise PermissionError("grant expired before loading")
    if not torch.cuda.is_available():
        raise RuntimeError("native warmup requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    weights = engine.load_weights(MODEL_PATH)
    embed = weights.embed
    if not (
        isinstance(embed, engine.PinnedBF16Embedding)
        and embed.weight_host.is_pinned()
        and embed.dev_ptr
    ):
        raise RuntimeError("mapped pinned embedding offload required")
    _executor = GraphExecutor(weights)
    _processor = AutoProcessor.from_pretrained(
        MODEL_PATH, local_files_only=True, trust_remote_code=False
    )
    special_tokens.validate(_processor.tokenizer)
    _ip = _processor.image_processor
    _ms = _ip.merge_size
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    if time.time() >= deadline:
        raise PermissionError("grant expired before warmup")
    # Single-device production warmup. Each later cold call creates its own state.
    _executor.warmup()
    _executor.reset()
    warm_decode()
    torch.cuda.synchronize()
    triton_jit_guard.arm_guard()
    return dict(
        load_seconds=loaded - started,
        warmup_seconds=time.perf_counter() - loaded,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        pinned_embed_bytes=embed.nbytes,
    )


@torch.inference_mode()
def decode(messages, images, max_tokens):
    global _state
    _executor.reset()
    _executor.set_action_only(False)
    start = int(messages[0]["role"] == "system")
    prefix = _measure_system_prefix(messages[0]["content"]) if start else 0
    _state = SimpleNamespace(
        req=Req(),
        system_prefix=prefix,
        history=messages[start:-1],
        context_initialized=False,
        turn_kv_counts=[],
        turn_rope_counts=[],
        turn_mtp_counts=[],
    )
    try:
        ids, pv, thw = _tokenise(messages, images)
        if ids.shape[1] + max_tokens + 3 > engine.MAX_LEN:
            raise ValueError("cold prefix capacity")
        logits, draft = _prefill_reasoning(messages, ids, pv, thw)
        first = _sample_first_token(logits)
        tokens, _, _ = _executor.run(
            _state.req, first, draft, max_new_tokens=max_tokens
        )
        return _processor.tokenizer.decode(tokens, skip_special_tokens=False)
    finally:
        _state = None
        _executor.reset()


def _measure_system_prefix(system_content: str) -> int:
    with_sys = _processor.apply_chat_template(
        [
            {"role": "system", "content": system_content},
            {"role": "user", "content": "x"},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    without_sys = _processor.apply_chat_template(
        [{"role": "user", "content": "x"}],
        tokenize=False,
        add_generation_prompt=False,
    )
    return (
        _processor.tokenizer(with_sys, return_tensors="pt").input_ids.shape[1]
        - _processor.tokenizer(without_sys, return_tensors="pt").input_ids.shape[1]
    )


def _image_preprocess(
    raw: bytes, is_jpeg: bool
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Preprocess one frame: the checkpoint's processor, split across CPU and GPU.

    Bit-identical to `_ip(images=[pil])` — verified elementwise, not eyeballed — while
    running in ~3.1 ms instead of ~10.

    The split is chosen by where the numerics live.  Interpolation is the only step
    whose result depends on which device runs it (torchvision's CPU and CUDA bicubic
    kernels differ), so the resize stays on CPU and uses the processor's own method.
    Everything after it is elementwise arithmetic and pure data movement, which is
    deterministic across devices, so it goes to the GPU.

    That distinction is not academic.  Running the whole processor with device="cuda"
    is 2.8 ms, but its output differs from the CPU path on 0.040% of elements by at
    most 0.0078 — and that alone moves the first token's distribution by KL 0.087,
    over half the KL of the nvJPEG pipeline this replaced.  The fp8 activation path
    amplifies tiny input perturbations, so "close enough" is not a safe standard here;
    the only acceptable check is bit equality against the CPU processor.

    History: this was a hand-rolled nvJPEG + torchvision pipeline, worth ~126 ms/turn
    when a request carried 15 frames.  The single-frame protocol reduced that to one
    decode, and the shortcut was then costing accuracy for ~8 ms.
    """
    pre = getattr(_predecoded_tls, "entry", None)
    predecoded = None
    if (
        pre is not None
        and pre["is_jpeg"] == is_jpeg
        and (pre["raw"] is raw or pre["raw"] == raw)
    ):
        _predecoded_tls.entry = None
        predecoded = (pre["t_cpu"], pre["rh"], pre["rw"])
    return preprocess_image(raw, is_jpeg, _ip, DEVICE, DTYPE, predecoded=predecoded)


def _tokenise_rendered(
    text: str, images: list[tuple[bytes, bool]]
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ids = _processor.tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    ).input_ids
    if not images:
        gpu_ids = ids.to(DEVICE)
        gpu_ids._cpu_token_ids = ids[0].tolist()
        gpu_ids._n_image_tok = 0
        return gpu_ids, None, None
    # Preprocess all images; apply_chat_template inserts one <|image_pad|> per image.
    # Expand each placeholder to nH*nW//ms² copies in order.
    processed = [_image_preprocess(*img) for img in images]
    n_imgs = [(nH * nW) // (_ms**2) for _, _, nH, nW in processed]
    pad_pos = (ids[0] == IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
    assert pad_pos.numel() == len(images), (
        f"expected {len(images)} image_pad token(s), got {pad_pos.numel()}"
    )
    # Rebuild ids expanding each placeholder in reverse order (avoids index shift).
    for i in reversed(range(len(images))):
        p = pad_pos[i].item()
        ids = torch.cat(
            [ids[:, :p], ids.new_full((1, n_imgs[i]), IMAGE_PAD_ID), ids[:, p + 1 :]],
            dim=1,
        )
    all_pv = torch.cat([pv for pv, _, _, _ in processed], dim=0)
    cpu_thw = torch.cat([thw for _, thw, _, _ in processed], dim=0)
    all_thw = cpu_thw.to(DEVICE)
    all_thw._cpu_grid = cpu_thw.tolist()
    gpu_ids = ids.to(DEVICE)
    gpu_ids._cpu_token_ids = ids[0].tolist()
    gpu_ids._n_image_tok = sum(n_imgs)
    return gpu_ids, all_pv, all_thw


def _tokenise(
    messages: list[dict], images: list[tuple[bytes, bool]]
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # No <think> token in KV: use add_generation_prompt=False and append the assistant
    # header manually.  add_generation_prompt=True would append Qwen3.5's generic
    # reasoning prefix `<think>\n`, which the chat template is disabled for on both
    # the training and the inference side -- send it and <|action_start|> drops from
    # p=0.9998 to rank 2159+ and the model answers in prose.  Nothing downstream
    # forces the first token; it does not need to be forced.
    # ProcessorMixin normalizes image_url blocks in place. Keep the request intact
    # so a capacity retry can still recover its current image via _parse_user_content.
    text = (
        _processor.apply_chat_template(
            copy.deepcopy(messages), tokenize=False, add_generation_prompt=False
        )
        + "<|im_start|>assistant\n"
    )
    return _tokenise_rendered(text, images)


def _prefill_reasoning(messages, ids, pv, thw):
    """Prefill a reasoning-mode turn, checkpointing clean GDN state on cold start.

    A cold start rebuilds the retained thought rounds as the protected reasoning
    prefix (one bucket per round) and snapshots the GDN/cursor state right after
    it, before the current frame is prefilled. Warm turns prefill only the delta.
    """
    if not _state.context_initialized:
        if _state.history and len(messages) > 1:
            start = int(messages[0]["role"] == "system")
            previous_kv = previous_rope = _state.system_prefix
            rebuilt_buckets = []
            cpu_grids = thw._cpu_grid if thw is not None else []
            prefix_end = _state.system_prefix
            m_prefix = 0
            for end in range(start + 2, len(messages), 2):
                text = _processor.apply_chat_template(
                    copy.deepcopy(messages[:end]),
                    tokenize=False,
                    add_generation_prompt=False,
                )
                prefix_ids = _processor.tokenizer(
                    text, add_special_tokens=False
                ).input_ids
                grids = iter(cpu_grids)
                expanded = []
                compression = 0
                img_count = 0
                for token in prefix_ids:
                    if token == IMAGE_PAD_ID:
                        t, h, w = next(grids)
                        h, w = h // _ms, w // _ms
                        n = t * h * w
                        expanded.extend([token] * n)
                        compression += n - max(h, w)
                        img_count += 1
                    else:
                        expanded.append(token)
                assert ids._cpu_token_ids[: len(expanded)] == expanded, (
                    "reasoning rebuild token mismatch"
                )
                prefix_kv = len(expanded)
                prefix_rope = prefix_kv - compression
                rebuilt_buckets.append(
                    (prefix_kv - previous_kv, prefix_rope - previous_rope)
                )
                previous_kv, previous_rope = prefix_kv, prefix_rope
                prefix_end = prefix_kv
                m_prefix = img_count
            if prefix_end > 0:
                pv_rows = sum(t * h * w for t, h, w in cpu_grids[:m_prefix])
                if thw is not None and m_prefix > 0:
                    pv_prefix = pv[:pv_rows]
                    thw_prefix = thw[:m_prefix]
                    thw_prefix._cpu_grid = cpu_grids[:m_prefix]
                else:
                    pv_prefix = thw_prefix = None
                if thw is not None and len(cpu_grids) > m_prefix:
                    pv_cur = pv[pv_rows:]
                    thw_cur = thw[m_prefix:]
                    thw_cur._cpu_grid = cpu_grids[m_prefix:]
                else:
                    pv_cur = thw_cur = None
                mtp_before = getattr(_executor, "_mtp_seq_cpu", None)
                if mtp_before is None:
                    mtp_before = _executor.mtp_seq.item()
                _executor._next_prefill_mtp_cap = 256
                _executor._next_prefill_skip_lm_head = True
                try:
                    _executor.prefill(
                        _state.req,
                        ids[:, :prefix_end],
                        pixel_values=pv_prefix,
                        grid_thw=thw_prefix,
                    )
                finally:
                    _executor._next_prefill_mtp_cap = None
                    _executor._next_prefill_skip_lm_head = False
                _executor._mtp_prefill_pending = False
                mtp_after = getattr(_executor, "_mtp_seq_cpu", None)
                if mtp_after is None:
                    mtp_after = _executor.mtp_seq.item()
                mtp_added = mtp_after - mtp_before
                n_b = len(rebuilt_buckets)
                for b_idx, (kv_count, rope_count) in enumerate(rebuilt_buckets):
                    _state.turn_kv_counts.append(kv_count)
                    _state.turn_rope_counts.append(rope_count)
                    _state.turn_mtp_counts.append(mtp_added if b_idx == n_b - 1 else 0)
                _state.reasoning_prefix_turns = len(rebuilt_buckets)
                _executor.snapshot_reasoning_state(_state.req)
                return _executor.prefill(
                    _state.req,
                    ids[:, prefix_end:],
                    pixel_values=pv_cur,
                    grid_thw=thw_cur,
                )
        sys_n = _state.system_prefix
        if 0 < sys_n < ids.shape[1]:
            _executor._next_prefill_mtp_cap = 0
            _executor._next_prefill_skip_lm_head = True
            try:
                _executor.prefill(
                    _state.req, ids[:, :sys_n], pixel_values=None, grid_thw=None
                )
            finally:
                _executor._next_prefill_mtp_cap = None
                _executor._next_prefill_skip_lm_head = False
            _executor.snapshot_reasoning_state(_state.req)
            return _executor.prefill(
                _state.req, ids[:, sys_n:], pixel_values=pv, grid_thw=thw
            )
        _executor.snapshot_reasoning_state(_state.req)
    return _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)


def _sample_first_token(
    logits: torch.Tensor, force_thinking: bool = False, action_only: bool = False
) -> torch.Tensor:
    """Sample the first assistant token, with optional action grammar and top-p.

    ACTION_GRAMMAR=1 (enabled by default, see sash/config.py) restricts the opening to
    action_start/thought_start as part of its constrained target policy.

    action_only=True hard-selects <|action_start|> and suppresses force_thinking.
    force_thinking hard-selects <|thought_start|>; it is off under
    --force-thinking-steps <= 0.
    """
    if action_only:
        return torch.tensor([[ACTION_START_ID]], dtype=torch.long, device=DEVICE)
    if force_thinking:
        return torch.tensor([[THOUGHT_START_ID]], dtype=torch.long, device=DEVICE)
    grammar = getattr(_executor, "action_grammar", None)
    initial_ids = getattr(grammar, "initial_ids", None) if grammar is not None else None
    if initial_ids is not None and initial_ids.numel() > 0:
        # Opening grammar state only permits initial_ids (2 tokens: action_start / thought_start).
        # Gather and apply temperature/top-p over just those legal entries instead of sorting 248K logits.
        legal = logits[0, -1].index_select(0, initial_ids).float()
        temp = _executor.action_temperature
        if temp != 1.0:
            legal = legal / temp
        top_p = float(getattr(_executor, "action_top_p", 1.0))
        if top_p < 1.0 and legal.numel() > 1:
            ordered, indices = legal.sort(dim=-1, descending=True)
            probs = ordered.softmax(dim=-1)
            remove_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
            remove_sorted[0] = False
            remove = torch.zeros_like(remove_sorted).scatter(0, indices, remove_sorted)
            legal = legal.masked_fill(remove, -1e30)
        return initial_ids[_gumbel_argmax(legal)].view(1, 1)
    raw = logits[0, -1].float()
    if grammar is not None:
        raw = grammar.mask(raw, grammar.initial)
    temp = _executor.action_temperature
    if temp != 1.0:
        first_logits = raw / temp
        if grammar is not None:
            first_logits = first_logits.masked_fill(raw == -1e30, -1e30)
    else:
        first_logits = raw
    top_p = float(getattr(_executor, "action_top_p", 1.0))
    if top_p < 1.0:
        ordered, indices = first_logits.sort(dim=-1, descending=True)
        probs = ordered.softmax(dim=-1)
        remove_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
        remove_sorted[0] = False
        remove = torch.zeros_like(remove_sorted).scatter(0, indices, remove_sorted)
        first_logits = first_logits.masked_fill(remove, -1e30)
    return _gumbel_argmax(first_logits).view(1, 1)
