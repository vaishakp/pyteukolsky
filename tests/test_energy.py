"""Regge-Wheeler field and energy of a Schwarzschild evolution (pyteukolsky.energy)."""
import numpy as np
import pytest

from pyteukolsky import Grid, TeukolskyRHS, Evolution, mode_data
from pyteukolsky.energy import ReggeWheelerEnergy

M, m, ell = 1.0, 2, 2


def make_run(far_spacing=0.125, rmax=100.0):
    """l = 2 Chebyshev data in 3 <= r <= 12, on the grid used for runs."""
    probe = Grid(1.997, rmax, Nmu=4, Nr=10, rmap="loguniform", r_transition=20.0)
    n_radial = int(round((probe.x_of_r(rmax) - probe.x_of_r(1.997)) / (far_spacing / 20.0)))
    grid = Grid(1.997, rmax, Nmu=6, Nr=n_radial, order=4, rmap="loguniform", r_transition=20.0,
                angular="spectral", m=m)
    coefficients = np.random.default_rng(1).standard_normal(8) * np.exp(-np.arange(8) / 3)
    psi, v = mode_data(grid, [ell], m, coefficients[None, :], 0.3 * coefficients[None, ::-1], 3.0, 12.0)
    try:
        import numba  # noqa: F401
        backend = "numba"
    except ImportError:
        backend = "numpy"
    evo = Evolution(TeukolskyRHS(grid, M, 0.0, m, dissipation=0.1, one_sided_horizon=True,
                                 backend=backend))
    evo.set_state(psi, v)
    return grid, evo, (psi, v)


@pytest.fixture(scope="module")
def run():
    grid, evo, initial = make_run()
    return grid, evo, initial, ReggeWheelerEnergy(grid, M, m)


def restart(evo, initial):
    evo.set_state(*initial, t=0.0)
    return evo


def test_field_solves_regge_wheeler(run):
    """P from the evolved state satisfies the Regge-Wheeler equation to
    truncation level in the near zone (Sec. 4 of docs/energy_norm.tex)."""
    grid, evo, initial, rw = run
    evo = restart(evo, initial)
    dt = evo.cfl_dt(0.4)
    evo.advance(int(round(15.0 / dt)), dt)
    eq = rw.equation
    states = [evo.psi, evo.v]
    for _ in range(3):
        states.append(eq.rhs(states[-2], states[-1])[1])
    P = rw._transform(*states[0:3])
    P_t = rw._transform(*states[1:4])
    P_tt = rw._transform(*states[2:5])
    r, f = grid.r, rw.f
    P_r = grid.dr(rw._with_ghosts(P))
    P_tr = grid.dr(rw._with_ghosts(P_t))
    D_P = f * P_r + (2 * M / r) * P_t                           # d/dr_* at fixed Schwarzschild t
    DD_P = f * grid.dr(rw._with_ghosts(D_P)) + (2 * M / r) * (f * P_tr + (2 * M / r) * P_tt)
    residual = -P_tt + DD_P - (f / r**2) * (ell * (ell + 1) - 6 * M / r) * P
    near = (r > 3.0) & (r < 18.0)
    assert np.max(np.abs(residual[:, near])) < 1e-3 * np.max(np.abs(P_tt[:, near]))


def test_energy_is_positive_and_does_not_increase(run):
    """With dissipation 0.1, as in the runs. (Without dissipation E drifts upward by
    about 1e-4 of its value per M before the fluxes act: the truncation error of E
    at this resolution; see docs/energy_norm.tex.)"""
    grid, evo, initial, rw = run
    evo = restart(evo, initial)
    dt = evo.cfl_dt(0.4)
    substeps = int(np.ceil(1.0 / dt))
    energies = []
    for _ in range(41):
        energies.append(rw.energy(evo.psi, evo.v))
        evo.advance(substeps, 1.0 / substeps)
    energies = np.array(energies)
    assert np.all(energies > 0)
    assert np.all(np.diff(energies) <= 1e-9 * energies[:-1])
    assert energies[-1] < 1e-3 * energies[0]          # the ingoing part has crossed the horizon


@pytest.mark.parametrize("time", [15.0, 30.0])
def test_energy_change_equals_boundary_fluxes(run, time):
    """dE/dT = J(r_in) - J(R), up to the energy removed by the dissipation."""
    grid, evo, initial, rw = run
    evo = restart(evo, initial)
    half_step = 0.05
    dt = evo.cfl_dt(0.4)
    substeps = int(np.ceil(half_step / dt))
    step = half_step / substeps
    evo.advance(int(round((time - half_step) / step)), step)
    before = rw.energy(evo.psi, evo.v)
    evo.advance(substeps, step)
    inner_flux, outer_flux = rw.boundary_fluxes(evo.psi, evo.v)
    evo.advance(substeps, step)
    after = rw.energy(evo.psi, evo.v)
    rate = (after - before) / (2 * half_step)
    assert abs(rate - (inner_flux - outer_flux)) < 0.05 * abs(rate)


def test_outer_radius_must_leave_room_for_the_boundary():
    grid, _, _ = make_run(far_spacing=0.5, rmax=30.0)
    with pytest.raises(ValueError, match="r_outer"):
        ReggeWheelerEnergy(grid, M, m, r_outer=30.0)
    ReggeWheelerEnergy(grid, M, m, r_outer=20.0)
