"""Implicit (linearised backward-Euler) time stepping with a block-tridiagonal solve."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def _eye_like(d):
    return jnp.eye(d.shape[-1])


def block_tridiagonal_solve(D, L, U, rhs):
    """Solve ``M y = rhs`` for block-tridiagonal ``M``.

    ``D[k]`` diagonal blocks (nl,nx,nx); ``L[k]`` couples layer k to k-1 and
    ``U[k]`` couples layer k to k+1 (both ``(nl,nx,nx)``; L[0], U[-1] unused);
    ``rhs`` has shape ``(nl,nx)``.  Block Thomas algorithm.
    """
    nl, nx, _ = D.shape

    def fwd(carry, inp):
        G_prev, h_prev = carry
        Dk, Lk, Uk, rk = inp
        Dp = Dk - Lk @ G_prev
        sol = jnp.linalg.solve(Dp, jnp.concatenate([Uk, (rk - Lk @ h_prev)[:, None]], axis=1))
        G, h = sol[:, :nx], sol[:, nx]
        return (G, h), (G, h)

    init = (jnp.zeros((nx, nx)), jnp.zeros(nx))
    _, (G, h) = jax.lax.scan(fwd, init, (D, L, U, rhs))

    def bwd(y_next, inp):
        Gk, hk = inp
        y = hk - Gk @ y_next
        return y, y

    _, y = jax.lax.scan(bwd, jnp.zeros(nx), (G, h), reverse=True)
    return y


@jax.jit
def implicit_step(Dj, Lj, Uj, f, dt):
    """Return ``dy/dt`` from ``(I - dt J) dydt = f`` (J block-tridiagonal)."""
    I = jnp.eye(Dj.shape[-1])
    return block_tridiagonal_solve(I - dt * Dj, -dt * Lj, -dt * Uj, f)
