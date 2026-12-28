"""Vertical transport (eddy + molecular diffusion, gravitational settling, escape).

The transport operator is *linear* in the number densities, so it is stored as
three coefficient arrays and applied as a tri-diagonal stencil::

    dn_k/dt |transport = lower[k] n_{k-1} + diag[k] n_k + upper[k] n_{k+1} + source[k]

All arrays have shape ``(nlayer, nx)``.  The same coefficients build both the
right-hand side and the Jacobian, so the two can never drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atmosphere import Atmosphere


@dataclass
class Transport:
    lower: np.ndarray
    diag: np.ndarray
    upper: np.ndarray
    source: np.ndarray


def build_transport(
    atm: Atmosphere,
    KE: np.ndarray,        # (nl,)   eddy coefficient at upper edges
    DM: np.ndarray,        # (nl,nx) molecular diffusion at upper edges
    dl: np.ndarray,        # (nl,nx) advective term at upper edges
    vesc: np.ndarray,      # (nx,)  escape frequency [s-1]
    dep_vel: np.ndarray,   # (nx,)  dry deposition velocity [cm/s]
    upper_flux: np.ndarray,
    lower_flux: np.ndarray,
) -> Transport:
    nl, nx = DM.shape
    MM = atm.MM[:, None]
    KD = KE[:, None] + DM                      # diffusion at upper edge of layer k

    lower = np.zeros((nl, nx))
    upper = np.zeros((nl, nx))
    diag = np.zeros((nl, nx))

    # diffusion
    upper[:-1] = KD[:-1] / MM[1:]
    lower[1:] = KD[:-1] / MM[:-1]
    diag[:-1] = -KD[:-1] / MM[:-1]             # no diffusion through the top: it is closed
    diag[1:] -= KD[:-1] / MM[1:]
    # advection (first-order upwind form for stability)
    upper[:-1] -= 2.0 * dl[1:] / MM[1:]
    diag[1:] += 2.0 * dl[1:] / MM[1:]          # nothing settles through the bottom: that flux is the boundary condition

    # boundaries
    thick = atm.thickl
    diag[-1] -= vesc                           # diffusion-limited escape
    diag[0] -= dep_vel / thick                 # dry deposition
    source = np.zeros((nl, nx))
    source[-1] -= upper_flux / thick
    source[0] += lower_flux / thick
    return Transport(lower=lower, diag=diag, upper=upper, source=source)
