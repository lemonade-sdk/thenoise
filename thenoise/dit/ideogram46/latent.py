"""The latent this transformer denoises, and the way in and out of it.

Both frames are the packed 128-channel latent at 1/16 of the pixel size, but the
checkpoint was trained on the Ideogram autoencoder's, which shares the Flux.2 VAE's
architecture and not its batch-norm statistics. Per channel the two are one affine
apart — ``dit = canonical * scale + shift`` — where ``canonical`` is what
:class:`thenoise.vae.flux2.AutoencoderKLFlux2` answers with and expects.

Both directions therefore run: an edit's canvas and its reference latents cross in
through :func:`to_dit`, and the finished sample crosses back out through
:func:`from_dit` for that same VAE's decoder. The reference implementation applies the
forward map only, leaving its own decode to read a latent in the frame it was not
trained on; :func:`from_dit` is what that decode needs.

The numbers are ComfyUI's, composed from the Flux.2 BN stats and the release's own
per-slot normalization (``ideogram4/latent_norm.py``) — and re-indexed to this repo's
``(channel, row, col)`` packing, since the release publishes its pair in
``(row, col, channel)``.
"""

from __future__ import annotations

import functools
from typing import Tuple

import torch
from torch import Tensor

#: Per-channel scale of the canonical -> DiT map, in the canonical packing.
LATENT_SCALE: Tuple[float, ...] = (
    1.0997508, 1.0879266, 1.0847897, 1.0787898, 1.0409388, 1.0377033, 1.0472225, 1.0432754,
    0.99835718, 1.0045767, 0.99656679, 1.0007486, 0.98026808, 0.96844267, 0.96630165, 0.95786013,
    1.0550235, 1.0492188, 1.0486571, 1.0472407, 1.0270466, 1.009937, 1.0367877, 1.019348,
    1.1056394, 1.1004371, 1.1049393, 1.0999753, 1.081318, 1.081477, 1.0825678, 1.0799729,
    0.97559607, 0.97834218, 0.98870259, 0.9904078, 1.1537695, 1.1352384, 1.1456165, 1.1485253,
    1.122196, 1.1210519, 1.1239154, 1.1280181, 1.1047489, 1.0984595, 1.1084591, 1.104556,
    1.0763669, 1.0714101, 1.0719786, 1.0670734, 1.1507925, 1.1533179, 1.1513295, 1.1529035,
    1.0252348, 1.021846, 1.0239482, 1.0230915, 0.97807492, 0.98259656, 0.97734866, 0.9770959,
    1.0835666, 1.0822635, 1.0819719, 1.0816311, 1.0888263, 1.0826917, 1.0861879, 1.0855199,
    1.0928028, 1.0865344, 1.0921121, 1.0917141, 1.0035196, 0.99953866, 1.0064265, 1.0049836,
    1.0825116, 1.0762028, 1.0824502, 1.0755976, 1.0889732, 1.0940681, 1.0951063, 1.0896253,
    1.0891044, 1.0902681, 1.0881051, 1.089138, 1.1103998, 1.1063806, 1.1098268, 1.1069829,
    1.0523278, 1.0400512, 1.0566604, 1.0425203, 1.1457594, 1.1407889, 1.1401787, 1.1402621,
    1.0420462, 1.0378742, 1.0586632, 1.0498628, 1.0459853, 1.0473909, 1.0437312, 1.0449666,
    0.97833349, 0.98377942, 0.97795346, 0.97828927, 1.0354514, 1.0283534, 1.0330073, 1.0278732,
    1.0664949, 1.0651445, 1.0693036, 1.0663133, 1.0517942, 1.0504279, 1.0431164, 1.0401514,
)

#: Per-channel shift of the canonical -> DiT map, in the canonical packing.
LATENT_SHIFT: Tuple[float, ...] = (
    -0.053351695, -0.059552484, -0.057423481, -0.060648232, -0.046543153, -0.049497806,
    -0.037066585, -0.036752428, -0.17101665, -0.16785292, -0.17228185, -0.16708816, -0.15741125,
    -0.1555729, -0.15066089, -0.14913243, 0.082497359, 0.089308536, 0.077610366, 0.080634617,
    0.10447923, 0.11294711, 0.080680553, 0.091880745, -0.026689291, -0.026830258, -0.030837626,
    -0.028528073, 0.065895903, 0.066805032, 0.059788671, 0.060079861, 0.075806277, 0.075101855,
    0.081409349, 0.083540813, 0.10769732, 0.101431, 0.11835852, 0.11781283, -0.010074688,
    -0.01605848, -0.0045449824, -0.0073686456, -0.017110593, -0.013883664, -0.01333995,
    -0.012520937, -0.06087967, -0.062934176, -0.058534095, -0.061045847, 0.051044211, 0.049115312,
    0.046481986, 0.049958938, -0.17744182, -0.18066527, -0.17395891, -0.1791737, 0.10463463,
    0.1099917, 0.09726692, 0.096549375, -0.24653694, -0.24722817, -0.23661023, -0.24279735,
    -0.0034748322, -0.00060156072, -0.0017669601, 0.0057117311, 0.048732481, 0.046371067,
    0.055231514, 0.049718989, 0.038282741, 0.038031581, 0.033510955, 0.037498385, 0.085083714,
    0.0814165, 0.084093512, 0.082934199, -0.015988886, -0.017991053, -0.011538958, -0.013104155,
    0.14944306, 0.14553683, 0.15419636, 0.15207424, -0.13986795, -0.13735646, -0.15575202,
    -0.15023613, 0.059424614, 0.070419997, 0.055270466, 0.066260378, -0.082859313, -0.08483998,
    -0.090503809, -0.092090036, -0.0048727634, 0.0028873363, -0.027038762, -0.015874432,
    -0.15406139, -0.15027591, -0.15512416, -0.14999216, 0.067705546, 0.063620461, 0.073422595,
    0.071244098, 0.098291568, 0.097612492, 0.10337166, 0.10057332, 0.17491868, 0.17682759,
    0.17716946, 0.17831903, 0.028496772, 0.027506596, 0.017347699, 0.01660836,
)


@functools.lru_cache(maxsize=None)
def _table(device: torch.device) -> Tuple[Tensor, Tensor]:
    return (
        torch.tensor(LATENT_SHIFT, dtype=torch.float32, device=device).view(1, -1, 1, 1),
        torch.tensor(LATENT_SCALE, dtype=torch.float32, device=device).view(1, -1, 1, 1),
    )


def to_dit(latent: Tensor) -> Tensor:
    """Canonical packed latent ``[B, 128, h, w]`` -> the frame the DiT denoises."""
    shift, scale = _table(latent.device)
    return torch.addcmul(shift, latent.float(), scale).to(latent.dtype)


def from_dit(latent: Tensor) -> Tensor:
    """The DiT's frame -> the canonical latent ``[B, 128, h, w]`` the VAE decodes."""
    shift, scale = _table(latent.device)
    return ((latent.float() - shift) / scale).to(latent.dtype)


__all__ = ["LATENT_SCALE", "LATENT_SHIFT", "from_dit", "to_dit"]
