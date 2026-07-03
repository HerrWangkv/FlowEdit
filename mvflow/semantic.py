"""Target-only semantic coupling for FLUX via anchor-view attention K/V."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import apply_rope

from .schedules import PiecewiseLinearSchedule


class AnchorKVController:
    """Install target-only anchor K/V sharing on selected FLUX double blocks."""

    def __init__(
        self,
        transformer,
        anchor_view: int,
        beta_schedule: PiecewiseLinearSchedule,
        *,
        first_layer: int = 4,
        last_layer: int = 14,
        max_tokens: int = 512,
    ):
        if first_layer < 0 or last_layer < first_layer:
            raise ValueError("invalid Anchor K/V layer range")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.anchor_view = int(anchor_view)
        self.beta_schedule = beta_schedule
        self.max_tokens = int(max_tokens)
        self.mode = "off"
        self.beta = 0.0
        self.cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._installed = []

        blocks = transformer.transformer_blocks
        if last_layer >= len(blocks):
            raise ValueError(f"layer {last_layer} exceeds {len(blocks)} FLUX double blocks")
        for layer in range(first_layer, last_layer + 1):
            attention = blocks[layer].attn
            original = attention.processor
            attention.set_processor(AnchorKVAttnProcessor(self, layer))
            self._installed.append((attention, original))

    def begin_step(self, progress: float) -> bool:
        self.cache.clear()
        self.beta = self.beta_schedule(progress)
        self.mode = "off"
        return self.beta > 0.0

    def capture(self):
        self.mode = "capture"

    def apply(self):
        self.mode = "apply"

    def disable(self):
        self.mode = "off"

    def close(self):
        self.disable()
        self.cache.clear()
        for attention, processor in self._installed:
            attention.set_processor(processor)
        self._installed.clear()

    def store(self, layer: int, key: torch.Tensor, value: torch.Tensor):
        if key.shape[2] > self.max_tokens:
            key = self._pool_tokens(key, self.max_tokens)
            value = self._pool_tokens(value, self.max_tokens)
        self.cache[layer] = (key.detach(), value.detach())

    @staticmethod
    def _pool_tokens(tensor: torch.Tensor, tokens: int) -> torch.Tensor:
        batch, heads, length, dim = tensor.shape
        flattened = tensor.permute(0, 1, 3, 2).reshape(batch * heads, dim, length)
        pooled = F.adaptive_avg_pool1d(flattened, tokens)
        return pooled.reshape(batch, heads, dim, tokens).permute(0, 1, 3, 2)


class AnchorKVAttnProcessor:
    """FLUX joint attention with an optional anchor-only image cross-attention branch."""

    def __init__(self, controller: AnchorKVController, layer: int):
        self.controller = controller
        self.layer = int(layer)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        context_input_ndim = encoder_hidden_states.ndim
        if context_input_ndim == 4:
            batch_size, channel, height, width = encoder_hidden_states.shape
            encoder_hidden_states = encoder_hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size = encoder_hidden_states.shape[0]
        text_tokens = encoder_hidden_states.shape[1]
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        def heads(tensor):
            return tensor.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        query, key, value = heads(query), heads(key), heads(value)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        text_query = heads(attn.add_q_proj(encoder_hidden_states))
        text_key = heads(attn.add_k_proj(encoder_hidden_states))
        text_value = heads(attn.add_v_proj(encoder_hidden_states))
        if attn.norm_added_q is not None:
            text_query = attn.norm_added_q(text_query)
        if attn.norm_added_k is not None:
            text_key = attn.norm_added_k(text_key)

        joint_query = torch.cat((text_query, query), dim=2)
        joint_key = torch.cat((text_key, key), dim=2)
        joint_value = torch.cat((text_value, value), dim=2)
        if image_rotary_emb is not None:
            joint_query, joint_key = apply_rope(joint_query, joint_key, image_rotary_emb)

        attended = F.scaled_dot_product_attention(
            joint_query, joint_key, joint_value, dropout_p=0.0, is_causal=False
        )
        image_query = joint_query[:, :, text_tokens:]
        image_key = joint_key[:, :, text_tokens:]
        mode = self.controller.mode
        if mode == "capture":
            self.controller.store(self.layer, image_key, value)
        elif mode == "apply" and self.layer in self.controller.cache:
            anchor_key, anchor_value = self.controller.cache[self.layer]
            if anchor_key.shape[0] != batch_size:
                anchor_key = anchor_key.expand(batch_size, -1, -1, -1)
                anchor_value = anchor_value.expand(batch_size, -1, -1, -1)
            anchor_attended = F.scaled_dot_product_attention(
                image_query, anchor_key, anchor_value, dropout_p=0.0, is_causal=False
            )
            beta = float(self.controller.beta)
            attended[:, :, text_tokens:] = (
                (1.0 - beta) * attended[:, :, text_tokens:] + beta * anchor_attended
            )

        attended = attended.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        attended = attended.to(joint_query.dtype)
        encoder_hidden_states, hidden_states = attended[:, :text_tokens], attended[:, text_tokens:]
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if context_input_ndim == 4:
            encoder_hidden_states = encoder_hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )
        return hidden_states, encoder_hidden_states
