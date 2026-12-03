"""Energy of a Schwarzschild (a = 0) evolution, from the Regge-Wheeler field.

The derivation is in docs/energy_norm.tex; this docstring summarises it.

pyteukolsky evolves psi = r^4 psi_4 (a = 0) in the horizon-regular tetrad, in
ingoing Kerr-Schild time T. Let f = 1 - 2M/r and
    L = (1 + 2M/r) d_T + f d_r,
the outgoing null derivative, regular at the horizon. The field
    P = (r^2/f) L[(r^2/f) L(r f^2 psi)]                                 (1)
(the spin -2 case of the transformation of Dafermos, Holzegel and Rodnianski)
solves the Regge-Wheeler equation whenever psi solves the evolved equation
(scripts/check_equations.py, CHECK 8). Expanded, with a = 1 + 2M/r,
    P = a^2 r^5 psi_TT + 2 a r^5 f psi_Tr + r^5 f^2 psi_rr
        + r^3 [2a(2r - M) - 2M f] psi_T + 4 r^4 f psi_r + 2 r^3 psi,    (2)
and every coefficient is finite at r = 2M. psi_TT is the right-hand side of the
evolution equation (without dissipation), so P needs only (psi, v) on one slice.
Because the equation is linear with T-independent coefficients, d_T P is (2)
applied to (v, d_T v, d_T^2 v), with d_T^2 v the right-hand side evaluated on
(v, d_T v).

The Killing energy of the Regge-Wheeler field on a slice of constant T is
    E = 1/2 int dr oint dOmega [ (1 + 2M/r) |P_T|^2 + f |P_r|^2
                                 + (|eth P|^2 + (2 - 6M/r) |P|^2) / r^2 ],     (3)
integrated from the horizon to an outer radius R. For the angular term,
the angular operator of pyteukolsky has eigenvalue -(l-2)(l+3) on _{-2}Y_lm, so
    oint |eth P|^2 + (2 - 6M/r) |P|^2 = -oint conj(P) (angular - V) P + (6 - 6M/r) oint |P|^2,
which is sum_l [l(l+1) - 6M/r] |P_l|^2, the Regge-Wheeler potential. The
integrand is positive outside the horizon for fields with no l < 2 content.

Between slices
    dE/dT = J(r_in) - J(R),   J(r) = -oint Re[conj(P_t) P_{r*}] dOmega,      (4)
with P_t = P_T and P_{r*} = f P_r + (2M/r) P_T. At the horizon J = -oint |P_T|^2,
so the horizon term never increases E; at R the term is -J(R) <= 0 for purely
outgoing waves. E therefore decreases, up to reflections from the outer boundary.

Accuracy at large radii. For an outgoing wave L almost annihilates the field:
each term of (2) is of order r^4 times P, and P is what is left after they
cancel. Truncation errors of the radial derivatives are therefore multiplied by
about r^4, and at 4th order with far-zone spacings of 0.06-0.25 M the energy is
dominated by truncation error beyond r of about 25 M. The default outer radius is
therefore 20 M, where E converges (to 0.2% between spacings 0.125, 0.0625 and
0.03125 M in tests/test_energy.py's setting) and obeys (4) to a few 1e-3.
Kreiss-Oliger dissipation in the evolution removes energy in addition to the
boundary fluxes.

The overall factor of P is a convention: P built from 4 psi (the Hartle-Hawking
normalisation of psi_4) gives 16 E.
"""
import numpy as np

from .equation import TeukolskyRHS


class ReggeWheelerEnergy:
    """Regge-Wheeler field P, its time derivative and the energy (3) for states
    (psi, v) of a pyteukolsky evolution with a = 0.

    Parameters
    ----------
    grid : Grid of the evolution
    M    : black-hole mass
    m    : azimuthal number
    r_outer : outer radius R of the energy integral (default None: 20 M; see the
        module docstring for why larger radii lose accuracy). It must lie at
        least four columns inside the outer boundary, whose last column
        carries the Sommerfeld condition, not the evolution equation.
    one_sided_horizon : as in the evolution's TeukolskyRHS.
    """

    def __init__(self, grid, M, m, r_outer=None, one_sided_horizon=True):
        self.grid = grid
        self.M = M
        # psi_TT from the evolution equation itself, without dissipation
        self.equation = TeukolskyRHS(grid, M, 0.0, m, dissipation=0.0,
                                     one_sided_horizon=one_sided_horizon)
        g = grid
        self.rows = slice(g.ghost_mu, g.ghost_mu + g.Nmu)
        self.first_column = self.equation.i_exc            # first column outside r = 2M
        last_interior = g.ghost + g.Nr - 1
        if r_outer is None:
            r_outer = 20.0 * M
        self.last_column = int(np.searchsorted(g.r, r_outer, side="right")) - 1
        if not self.first_column < self.last_column <= last_interior - 4:
            raise ValueError(f"r_outer={r_outer} must lie between the horizon and "
                             f"the outer boundary minus four columns")
        r = g.r
        self.f = 1.0 - 2.0 * M / r
        self.a = 1.0 + 2.0 * M / r

    # ------------------------------------------------------------------
    def _with_ghosts(self, field):
        g = self.grid
        filled = np.array(field, dtype=complex, copy=True)
        g.fill_ghosts_r(filled)
        g.fill_ghosts_mu(filled, self.equation.parity)
        return filled

    def _second_time_derivative(self, field, field_t):
        """d_T of field_t, from the evolution equation (linear, T-independent)."""
        return self.equation.rhs(field, field_t)[1]

    def _transform(self, field, field_t, field_tt):
        """Eq. (2) applied to a solution and its first two T derivatives."""
        g, M = self.grid, self.M
        r, f, a = g.r, self.f, self.a
        field = self._with_ghosts(field)
        field_t = self._with_ghosts(field_t)
        field_r, field_rr, field_tr = g.dr(field), g.drr(field), g.dr(field_t)
        return (a**2 * r**5 * field_tt + 2 * a * r**5 * f * field_tr + r**5 * f**2 * field_rr
                + r**3 * (2 * a * (2 * r - M) - 2 * M * f) * field_t
                + 4 * r**4 * f * field_r + 2 * r**3 * field)

    def field(self, psi, v):
        """(P, d_T P) on the padded grid; valid on interior columns away from the
        outer boundary."""
        psi_tt = self._second_time_derivative(psi, v)
        psi_ttt = self._second_time_derivative(v, psi_tt)
        P = self._transform(psi, v, psi_tt)
        P_t = self._transform(v, psi_tt, psi_ttt)
        return P, P_t

    def _sphere_integral(self, values):
        """oint dOmega of values (an m mode, so the phi integral gives 2 pi),
        for each column."""
        g = self.grid
        return 2 * np.pi * np.einsum("j,j...->...", g.mu_weights, values[self.rows])

    def _angular_term(self, P):
        """oint |eth P|^2 + (2 - 6M/r) |P|^2 for each column."""
        g, eq = self.grid, self.equation
        filled = self._with_ghosts(P)
        if eq.spectral_mu:
            angular_part = eq.ang_matrix @ filled
        else:
            angular_part = g.angular(filled) - eq.V * filled
        quadratic = -np.conj(filled) * angular_part
        return (self._sphere_integral(quadratic).real
                + (6.0 - 6.0 * self.M / g.r) * self._sphere_integral(np.abs(filled)**2))

    def energy_density(self, psi, v):
        """Integrand of Eq. (3) after the sphere integral, on the columns used,
        and their radii."""
        g = self.grid
        P, P_t = self.field(psi, v)
        P_r = g.dr(self._with_ghosts(P))
        density = 0.5 * ((self.a * self._sphere_integral(np.abs(P_t)**2)).real
                         + self.f * self._sphere_integral(np.abs(P_r)**2).real
                         + self._angular_term(P) / g.r**2)
        columns = slice(self.first_column, self.last_column + 1)
        return g.r[columns], density[columns]

    def energy(self, psi, v):
        """E of Eq. (3), by the trapezoidal rule from the first column outside
        r = 2M to the outer radius."""
        r, density = self.energy_density(psi, v)
        return float(np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(r)))

    def boundary_fluxes(self, psi, v):
        """(J(r_in), J(R)) of Eq. (4) at the two ends of the energy integral, so
        that dE/dT = J(r_in) - J(R)."""
        g, M = self.grid, self.M
        P, P_t = self.field(psi, v)
        P_r = g.dr(self._with_ghosts(P))
        P_rstar = self.f * P_r + (2.0 * M / g.r) * P_t
        flux = -self._sphere_integral(np.conj(P_t) * P_rstar).real
        return float(flux[self.first_column]), float(flux[self.last_column])
