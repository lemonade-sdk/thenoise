"""H3-Image: the trunk as a still-image model.

What makes it the image model rather than the trunk is an output head with one row per
interval of the sigma grid the checkpoint was distilled on, which is what makes it a
four-step model.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from thenoise.dit.h3.layout import COND_TIMESTEP, Layout, pad_to_patch

from thenoise.dit.h3.sparse import STILL_ORDER_REFRESH, STILL_WINDOW, sol_plan
from thenoise.dit.h3.trunk import FinalLayer, H3DiT, H3Params, _spans
from thenoise.dit.kvcache import KVCache, cache_mode
from thenoise.utils.dynamo import mark_token_axis


class H3ImageDiT(H3DiT):
    """The image DiT: ``[text | target | references]`` in, the target's velocity out.

    ``context`` is a refined prompt — :meth:`refine_text` runs once per sampling.
    """

    def __init__(self, params: H3Params,
                 compute_dtype: Optional[torch.dtype] = None):
        super().__init__(params, compute_dtype)
        self.final_layer = FinalLayer(params, compute_dtype)

    def _codec_rows(self, target: torch.Tensor, refs: Sequence[torch.Tensor],
                    seed: int) -> torch.Tensor:
        """Patchified rows in packing order: the target, then the references.

        The RNG stream restarts per reference: one must not inherit the draws the last
        consumed.
        """
        rows = [self.patchify(target.to(torch.float32))]
        for ref in refs:
            padded, _ = pad_to_patch(ref.to(torch.float32), self.params.patch_size)
            r = self.patchify(padded)
            gen = torch.Generator(device=r.device).manual_seed(seed)
            noise = torch.randn(r.shape, generator=gen, device=r.device,
                                dtype=torch.float32)
            rows.append(COND_TIMESTEP * r + (1.0 - COND_TIMESTEP) * noise)
        return torch.cat(rows, dim=0)

    def forward(
        self,
        latent: torch.Tensor,
        sigma: float,
        context: torch.Tensor,
        layout: Layout,
        refs: Sequence[torch.Tensor] = (),
        tags: Optional[torch.Tensor] = None,
        seed: int = 0,
        sample_sigmas: Optional[torch.Tensor] = None,
        rope: str = "cond",
        kv: Optional[KVCache] = None,
        trunk_sigma: Optional[float] = None,
    ) -> torch.Tensor:
        """One forward pass, the target's velocity out, padding cut back off the result.

        ``sample_sigmas`` is the schedule being stepped through, which a head bank of more
        than one row requires.

        ``trunk_sigma`` is the timestep the blocks are told when it is not the one the run
        stands at. The output heads keep ``sigma``: a head answers the interval it was
        distilled for, not the timestep it is addressed by.

        A cached run walks the whole sequence once, then runs only its leading rows: the
        conditioned ones are the only K/V that is step-invariant.
        """
        device = latent.device
        dtype = context.dtype
        padded, (orig_h, orig_w) = pad_to_patch(latent, self.params.patch_size)
        lat_h, lat_w = padded.shape[-2], padded.shape[-1]
        if layout.latents != (1, lat_h, lat_w):
            raise ValueError(
                f"layout was built for a {layout.latents} latent, got a still of "
                f"{lat_h}x{lat_w}")

        mode = cache_mode(kv, bool(refs))
        t = 1.0 - float(sigma if trunk_sigma is None else trunk_sigma)
        timesteps = layout.timesteps(t)
        rows = layout.modulation_rows(timesteps, tags)
        cos, sin = self.pe_embedder[rope]
        if mode == "read":
            n_rows = layout.video_span[1]
            rows = [row for row in rows if row[0] < n_rows]
            cos, sin = cos[..., :n_rows, :], sin[..., :n_rows, :]
            patched = self.video_patch_proj(self.patchify(padded)).to(dtype)
            h = torch.cat([context, patched.unsqueeze(0)], dim=1)
        else:
            patched = self.video_patch_proj(self._codec_rows(padded, refs, seed)).to(dtype)
            h = torch.empty(1, layout.seq_len, self.params.hidden_size,
                            dtype=dtype, device=device)
            codec = 0
            for start, stop, kind in layout.segments:
                if kind == "text":
                    h[:, start:stop] = context[0]
                else:
                    n = stop - start
                    h[:, start:stop] = patched[codec:codec + n]
                    codec += n

        # Read at the run's distinct timesteps: this step's for the prompt and target, the
        # pinned one for the references — one row where the two coincide.
        t_emb = self.time_embedding(timesteps.values, device)
        kv_shape = (1, self.params.num_heads, layout.seq_len, self.params.head_dim)
        mark_token_axis(h, dim=1)
        mark_token_axis(cos, sin, dim=-2)
        # One answer for the whole step, read outside the compiled blocks, as on the video
        # trunk: a sigma read inside them would be a guard, and every block would recompile
        # every step.
        sol = sol_plan(layout=layout, tokens=h.shape[1], dtype=h.dtype, device=device,
                       head_dim=self.params.head_dim, sigma=sigma,
                       sample_sigmas=sample_sigmas, window=STILL_WINDOW,
                       order_refresh=STILL_ORDER_REFRESH)
        if kv is not None and mode == "fill":
            # The sparse kernel never writes the run's K/V buffers — only the
            # dense ``attend`` does — so a step that must fill the cache takes
            # the dense path even when the sigma window opens. The first fill
            # lands above the window anyway; after a coarse-to-fine jump the
            # landing step can land inside it, and marking never-written
            # buffers filled hands the next step uninitialized keys (the
            # 16MP-edit black image).
            sol = None
        for i, block in enumerate(self.blocks):
            # Buffers take the stream's dtype: ``attend`` copies k/v into them, and a
            # narrower buffer would hand attention a key narrower than the query.
            bufs = None if kv is None else kv.buffers(("attn", i), mode, kv_shape, h.dtype,
                                                      device)
            h = block(h, _spans(rows, block.adaln_proj(t_emb)), (cos, sin), bufs, sol)
        if kv is not None and mode == "fill":
            kv.set_filled()

        target = (*layout.video_span, timesteps.rows["video"])
        out = self.final_layer(h, t_emb, target, sigma, sample_sigmas)
        out = self.unpatchify(out[0], (lat_h, lat_w))
        return -out[:, :, :orig_h, :orig_w].to(latent.dtype)


__all__ = ["H3ImageDiT"]
