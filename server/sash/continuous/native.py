"""Explicitly gated native decoder. Importing this module does not import torch."""

import os
import sys
import time
from pathlib import Path


class Native:
    def __init__(self, checkpoint):
        self.end = float(os.environ.get("OFFLINE_GRANT_END", "0"))
        if not 0 < self.end - time.time() <= 1200 or not os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ):
            raise PermissionError("separate timed offline GPU approval required")
        root = Path(checkpoint)
        if (
            not root.is_absolute()
            or not (root / "config.json").is_file()
            or "sash.engine" in sys.modules
        ):
            raise ValueError("requires local checkpoint and fresh engine")
        started = time.perf_counter()
        from sash import config

        for setting in config.SETTINGS:
            os.environ.pop(setting.name, None)
        os.environ.update(
            MODEL_PATH=str(root),
            MAX_LEN="8192",
            MTP_KV_LEN="4096",
            PINNED_EMBED_OFFLOAD="1",
            TP_SIZE="1",
            HF_HUB_OFFLINE="1",
            DRAFT_VOCAB="0",
            REASONING_DRAFT_VOCAB="0",
            TRANSFORMERS_OFFLINE="1",
        )
        config.apply_defaults()
        from . import native_engine

        self.engine = native_engine
        self.startup = self.engine.initialize(started, self.end, self._warm_decode)
        if time.time() >= self.end:
            raise PermissionError("grant expired during startup")

    def _warm_decode(self):
        import base64
        import io

        from PIL import Image

        # Neutral historical placeholders only. Never feed a generated reply back.
        history = (
            "<|thought_start|>A solid colour.<|thought_end|>"
            "<|action_start|>0 0 0<|action_sep|><|action_end|>"
        )
        for count in (1, 4):
            messages = [dict(role="system", content="Observe the colour samples.")]
            images = []
            for i in range(count):
                if i:
                    messages.append(dict(role="assistant", content=history))
                buf = io.BytesIO()
                Image.new("RGB", (1280, 720), (160, 144 + i * 4, 120)).save(buf, "PNG")
                raw = buf.getvalue()
                url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
                messages.append(
                    dict(
                        role="user",
                        observation_index=i,
                        content=[dict(type="image_url", image_url=dict(url=url))],
                    )
                )
                images.append((raw, False))
            self(messages, images, 512)

    def __call__(self, messages, images, max_tokens):
        if time.time() >= self.end:
            raise PermissionError("grant expired")
        reply = self.engine.decode(messages, images, max_tokens)
        if time.time() >= self.end:
            raise PermissionError("grant expired")
        return reply
