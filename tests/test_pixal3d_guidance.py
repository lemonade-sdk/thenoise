import pytest
import torch
import torch.nn.functional as F

from thenoise.dit.pixal3d.guidance import STAGE_GUIDANCE, Guidance
from thenoise.dit.pixal3d.keys import STAGE_PREFIXES

SIGMA = 0.5


def pair(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    latents = torch.randn(2, 64, 8, generator=generator)
    guided = torch.randn(2, 64, 8, generator=generator)
    unguided = torch.randn(2, 64, 8, generator=generator)
    return latents, guided, unguided


def sigma_like(latents: torch.Tensor, value: float = SIGMA) -> torch.Tensor:
    return torch.full((latents.shape[0],), value)


def test_every_stage_the_file_carries_has_a_voice():
    assert set(STAGE_GUIDANCE) == set(STAGE_PREFIXES)


def test_the_texture_stage_is_never_guided():
    # The workflow drives it with cfg 1 and no RescaleCFG in front of the unet at all.
    assert STAGE_GUIDANCE["texture"].cfg == 1.0
    assert STAGE_GUIDANCE["texture"].rescale is None


#: The structure ladder at shift five, where the CFG override holds cfg 1 from 0.714 down.
STRUCTURE_LADDER = [1.0, 0.9805, 0.9577, 0.9307, 0.8982, 0.8583, 0.8082, 0.7434,
                    0.6563, 0.5331, 0.3454, 0.0244]


def test_guidance_gives_up_on_sigma_not_on_steps():
    rule = STAGE_GUIDANCE["structure"]

    guided = [sigma for sigma in STRUCTURE_LADDER if rule.scale(sigma, 5.0) == rule.cfg]

    assert guided == STRUCTURE_LADDER[:8]


def test_a_pass_with_nothing_to_say_is_conditional_throughout():
    assert Guidance(cfg=1.0).scale(1.0, 5.0) == 1.0
    assert Guidance(cfg=7.5).threshold(3.0) == 0.0


def test_quiet_guidance_answers_with_the_conditional_pass_alone():
    latents, guided, unguided = pair()
    rule = Guidance(cfg=1.0)

    answered = rule.combine(latents, guided, unguided, sigma_like(latents), rule.cfg)

    assert torch.equal(answered, guided)


def test_a_missing_unguided_branch_is_not_invented():
    latents, guided, unguided = pair()
    rule = Guidance(cfg=7.5, rescale=0.7, quiet=0.5)

    answered = rule.combine(latents, guided, None, sigma_like(latents), rule.cfg)

    assert torch.equal(answered, guided)


def test_a_multiplier_of_one_leaves_the_guided_answer_the_conditional_spread():
    latents, guided, unguided = pair(seed=3)
    rule = Guidance(cfg=7.5, rescale=1.0)

    answered = rule.combine(latents, guided, unguided, sigma_like(latents), 7.5)
    x0 = latents - SIGMA * answered

    dims = tuple(range(1, 3))
    assert x0.std(dim=dims) == pytest.approx(
        (latents - SIGMA * guided).std(dim=dims), rel=1e-5
    )


def test_a_multiplier_of_nothing_is_plain_guidance():
    latents, guided, unguided = pair(seed=4)

    rescaled = Guidance(cfg=7.5, rescale=0.0).combine(latents, guided, unguided,
                                                      sigma_like(latents), 7.5)
    plain = Guidance(cfg=7.5).combine(latents, guided, unguided, sigma_like(latents), 7.5)

    assert torch.allclose(rescaled, plain, atol=1e-6)


def test_rescaling_is_a_gain_per_sample_so_the_direction_survives():
    latents, guided, unguided = pair(seed=5)

    plain = Guidance(cfg=7.5).combine(latents, guided, unguided, sigma_like(latents), 7.5)
    rescaled = Guidance(cfg=7.5, rescale=1.0).combine(latents, guided, unguided,
                                                      sigma_like(latents), 7.5)
    x0_plain = latents - SIGMA * plain
    x0_rescaled = latents - SIGMA * rescaled

    for entry in range(2):
        plain_centred = (x0_plain[entry] - x0_plain[entry].mean()).flatten()
        tight_centred = (x0_rescaled[entry] - x0_rescaled[entry].mean()).flatten()
        cosine = F.cosine_similarity(plain_centred, tight_centred, dim=0)
        assert float(cosine) == pytest.approx(1.0, abs=1e-5)


def test_each_batch_entry_is_brought_back_on_its_own_terms():
    latents, guided, unguided = pair(seed=6)
    rule = Guidance(cfg=7.5, rescale=0.7)

    together = rule.combine(latents, guided, unguided, sigma_like(latents), 7.5)
    alone = rule.combine(latents[1:], guided[1:], unguided[1:], sigma_like(latents[1:]), 7.5)

    assert torch.allclose(together[1:], alone, atol=1e-6)
