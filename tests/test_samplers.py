"""Sampler (solver) tests.

Shared solver integration contracts, with extra model evaluations for UniPC's
predictor-corrector stages.
"""
from __future__ import annotations

import pytest
import torch

from conftest import StubModel
from thenoise.samplers import sigma_steps
from thenoise.samplers import SAMPLERS, Step, check_sampler, create_sampler
from thenoise.samplers.er_sde import ErSdeSampler
from thenoise.samplers.euler import EulerSampler


class _VelocityModel(StubModel):
    """Stub returning a constant velocity and logging the timesteps it saw."""

    velocity = 1.0

    def __init__(self, *args, velocity=None, **kwargs):
        super().__init__(*args, **kwargs)
        if velocity is not None:
            self.velocity = velocity
        self.timesteps = []
        self.percent_calls = []

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        self.calls["denoise_step"] += 1
        self.timesteps.append(float(t))
        return torch.full_like(latents, self.velocity)

    def percent_to_sigma(self, percent):
        self.percent_calls.append(percent)
        return super().percent_to_sigma(percent)


def _schedule(steps=8):
    grid = torch.linspace(1.0, 0.0, steps + 1)
    return [Step(t=grid[i], delta=grid[i] - grid[i + 1]) for i in range(steps)]


def test_create_sampler_binds_the_registered_class_or_rejects_the_name():
    model = _VelocityModel()
    for name, cls in [("euler", EulerSampler), ("er_sde", ErSdeSampler)]:
        sampler = create_sampler(name, model)
        assert isinstance(sampler, cls)
        assert sampler.model is model

    # The message names the valid choices: it is the only hint a user gets.
    with pytest.raises(ValueError, match="unknown sampler: 'midpoint'.*(er_sde|euler)"):
        create_sampler("midpoint", model)


def test_check_sampler_is_the_vocabulary_the_front_ends_read():
    """One place decides whether a name exists, and `create_sampler` refuses in the same
    words.
    """
    for name in SAMPLERS:
        check_sampler(name)

    with pytest.raises(ValueError, match="unknown sampler: 'dpmpp'") as refused:
        check_sampler("dpmpp")
    with pytest.raises(ValueError) as created:
        create_sampler("dpmpp", _VelocityModel())
    assert str(created.value) == str(refused.value)
    # A name is a name, not a prefix or a casing of one.
    with pytest.raises(ValueError):
        check_sampler("Euler")


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_one_denoise_step_per_schedule_step(name):
    """Euler/ER-SDE call once per step; UniPC evaluates its corrector too."""
    model = _VelocityModel()
    schedule = _schedule(6)
    out = create_sampler(name, model).sample(
        torch.randn(1, 4, 8, 8), schedule, None, guidance_scale=1.0, seed=11
    )
    if name == "unipc":
        assert model.calls["denoise_step"] >= len(schedule)
    else:
        assert model.calls["denoise_step"] == len(schedule)
    expected = [float(step.t) for step in schedule]
    if name == "er_sde":
        # ER-SDE hands the model its own nudged sigma_0 (see percent_to_sigma);
        # every later step is the schedule's own value.
        assert model.timesteps[0] < expected[0]
        assert model.timesteps[1:] == expected[1:]
    elif name == "euler":
        assert model.timesteps == expected
    else:
        assert model.timesteps[0] == expected[0]
    assert out.shape == (1, 4, 8, 8)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_solvers_accept_an_arbitrary_custom_sigma_grid(name):
    """User sigmas need neither uniform spacing nor a full-strength start."""
    model = _VelocityModel()
    schedule = sigma_steps([0.9, 0.7, 0.65, 0.2, 0.0], "cpu", torch.float32)

    out = create_sampler(name, model).sample(
        torch.randn(1, 4, 8, 8), schedule, None, guidance_scale=1.0, seed=7
    )

    if name == "unipc":
        assert model.calls["denoise_step"] >= 4
    else:
        assert model.calls["denoise_step"] == 4
    assert out.shape == (1, 4, 8, 8)
    assert torch.isfinite(out).all()


def test_euler_integrates_the_flow_ode_in_fp32():
    """A constant velocity integrates to ``x - sum(delta) * v`` exactly, and the seed
    is ignored: Euler is deterministic.
    """
    steps = 4
    schedule = [
        Step(t=torch.tensor(1.0), delta=torch.tensor(1.0 / steps)) for _ in range(steps)
    ]
    x = torch.full((1, 2, 3, 3), 4.0)
    a = EulerSampler(_VelocityModel(velocity=2.0)).sample(x, schedule, None, 1.0, 0)
    assert torch.equal(a, x - 2.0)  # sum(delta) == 1.0

    b = EulerSampler(_VelocityModel(velocity=2.0)).sample(x, schedule, None, 1.0, 99)
    assert torch.equal(a, b)


@pytest.mark.parametrize("cls", [EulerSampler, ErSdeSampler], ids=["euler", "er_sde"])
def test_the_solver_returns_the_latent_dtype(cls):
    x = torch.zeros(1, 2, 3, 3, dtype=torch.bfloat16)
    schedule = _schedule(2)
    out = cls(_VelocityModel()).sample(x, schedule, None, 1.0, 0)
    assert out.dtype == torch.bfloat16


def test_er_sde_is_seed_deterministic_but_seed_sensitive():
    schedule = _schedule(8)
    x = torch.randn(1, 4, 8, 8)

    def run(seed):
        return ErSdeSampler(_VelocityModel()).sample(x, schedule, None, 1.0, seed)

    assert run(5).shape == x.shape
    assert torch.equal(run(5), run(5))
    assert not torch.equal(run(5), run(6))


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_step_callback_runs_once_per_step_and_can_stop_the_solve(name):
    """The callback is how a caller reports progress and cancels mid-solve, so the
    shared ``Sampler.sample`` signature is only honest if every registered solver runs it.
    """
    schedule = _schedule(4)
    seen = []

    def note(x, step, total):
        seen.append((step, total))
        return x

    create_sampler(name, _VelocityModel()).sample(
        torch.randn(1, 4, 8, 8), schedule, None, 1.0, 3, step_callback=note
    )
    assert seen == [(step, 4) for step in range(1, 5)]

    class Abort(Exception):
        pass

    def abort(x, step, total):
        raise Abort

    with pytest.raises(Abort):
        create_sampler(name, _VelocityModel()).sample(
            torch.randn(1, 4, 8, 8), schedule, None, 1.0, 3, step_callback=abort
        )


def test_er_sde_nudges_the_first_sigma_below_one():
    """``sigma/(1 - sigma)`` blows up at sigma == 1, so t=1 goes through the model's
    nudge rather than into the solver.
    """
    model = _VelocityModel()
    schedule = _schedule(4)
    assert float(schedule[0].t) == 1.0

    out = ErSdeSampler(model).sample(torch.randn(1, 4, 8, 8), schedule, None, 1.0, 1)

    assert model.percent_calls == [1e-4]  # nudged exactly once, for sigma[0]
    # Read on the schedule the solver just recorded: under the 1 the solver cannot take,
    # and above the rung below it.
    assert float(schedule[1].t) < model.percent_to_sigma(1e-4) < 1.0
    assert torch.isfinite(out).all()




def test_sigma_steps_walk_the_grid_verbatim():
    sub = sigma_steps([1.0, 0.6, 0.2, 0.0], "cpu", torch.float32)

    assert [float(s.t) for s in sub] == pytest.approx([1.0, 0.6, 0.2])
    assert [float(s.delta) for s in sub] == pytest.approx([0.4, 0.4, 0.2])
    assert sum(float(s.delta) for s in sub) == pytest.approx(1.0)  # lands on x0
    # Tensors in the model's dtype, not floats: Anima's denoise_step calls t.expand().
    assert all(isinstance(s.t, torch.Tensor) for s in sub)


@pytest.mark.parametrize("name", sorted(SAMPLERS))
def test_every_solver_waits_for_the_step_it_reported(name, monkeypatch):
    """The step count a caller sees is only honest if the host cannot run ahead of the
    device: a solver that queues kernels measures submission rather than compute, and asks
    for the next step's activations before this step's are free.
    """
    syncs = []
    monkeypatch.setattr("thenoise.samplers.base.synchronize_device",
                        lambda device: syncs.append(device.type))

    create_sampler(name, _VelocityModel()).sample(
        torch.randn(1, 4, 8, 8), _schedule(3), None, 1.0, 3)

    assert syncs == ["cpu"] * 3


# ---------------------------------------------------------------- coarse plan


class _RestatingTransition:
    """Scripted solver contract: at the named steps, restate the step and jump."""

    def __init__(self, jumps):  # {i: new_t}
        self.jumps = jumps
        self.seen = []

    def enter(self, x, step, i):
        self.seen.append(i)
        if i not in self.jumps:
            return x, step, False
        t = self.jumps[i]
        return (x, Step(t=step.t.new_tensor(t),
                        delta=step.delta.new_tensor(t - (float(step.t) - float(step.delta)))),
                True)


def test_euler_walks_the_restarted_step(tmp_path):
    model = _VelocityModel(velocity=1.0)
    transition = _RestatingTransition({0: 0.75})
    out = EulerSampler(model).sample(
        torch.zeros(1, 1, 2, 2), _schedule(2), None, 1.0, 0,
        transition=transition)
    # step 0 restarts at t=0.75 (delta 0.25 to the 0.5 rung), step 1 is plain.
    assert float(out[0, 0, 0, 0]) == pytest.approx(-0.75)
    assert model.timesteps == pytest.approx([0.75, 0.5])
    assert transition.seen == [0, 1]


def test_unipc_flushes_history_on_a_jump(monkeypatch):
    import thenoise.samplers.uni_pc as uni_pc_module

    built = []
    real = uni_pc_module.UniPCStepper

    class Counting(real):
        def __init__(self):
            super().__init__()
            built.append(self)

    monkeypatch.setattr(uni_pc_module, "UniPCStepper", Counting)
    model = _VelocityModel()
    out = uni_pc_module.UniPCSampler(model).sample(
        torch.randn(1, 1, 4, 4), _schedule(4), None, 1.0, 0,
        transition=_RestatingTransition({2: 0.55}))
    assert torch.isfinite(out).all()
    assert len(built) == 2  # the run's stepper, plus the flush at the jump


def test_er_sde_denoises_the_restart_at_its_new_timestep():
    model = _VelocityModel()
    out = ErSdeSampler(model).sample(
        torch.randn(1, 1, 4, 4), _schedule(4), None, 1.0, 0,
        transition=_RestatingTransition({2: 0.55}))
    assert torch.isfinite(out).all()
    assert model.timesteps[2] == pytest.approx(0.55, abs=1e-3)


def test_every_solver_takes_the_transition_keyword():
    # The keyword must exist on every registered solver, with or without jumps:
    # a plan that never fires may not change a plain run.
    for name in SAMPLERS:
        x = torch.randn(1, 1, 4, 4)
        model = _VelocityModel()
        plain = create_sampler(name, model).sample(
            x.clone(), _schedule(3), None, 1.0, 0)
        model2 = _VelocityModel()
        with_transition = create_sampler(name, model2).sample(
            x.clone(), _schedule(3), None, 1.0, 0,
            transition=_RestatingTransition({}))
        assert torch.allclose(plain, with_transition), name
