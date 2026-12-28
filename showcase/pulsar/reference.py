"""Independent equations for checking the compiled three-body derivative."""

import jax
import jax.numpy as jnp
import numpy as np

I, J = np.triu_indices(3, k=1)


def dot(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.sum(a * b, axis=-1)


def hamiltonian(state: jax.Array, m: jax.Array) -> jax.Array:
    """All three canonical pairs and all three spins, including BH recoil."""
    x, p, spin = state.reshape(3, 3, 3)
    u = p / m[:, None]
    u2 = dot(u, u)
    r = x[I] - x[J]
    length = jnp.linalg.norm(r, axis=1)
    n = r / length[:, None]
    pair = m[I] * m[J] / length
    h0 = 0.5 * (m @ u2) - jnp.sum(pair)
    potential = jnp.zeros(3).at[I].add(m[J] / length).at[J].add(m[I] / length)
    # The square contains terms with two different companions. Adding
    # three independent binary 1PN Hamiltonians would lose these terms.
    h1 = -0.125 * (m @ (u2**2)) + 0.5 * (m @ (potential**2))
    h1 += 0.5 * jnp.sum(
        pair * (-3 * (u2[I] + u2[J]) + 7 * dot(u[I], u[J]) + dot(n, u[I]) * dot(n, u[J]))
    )
    oi = jnp.cross(n, 1.5 * u[I] - 2 * u[J])
    oj = jnp.cross(-n, 1.5 * u[J] - 2 * u[I])
    hso = jnp.sum((m[J] * dot(spin[I], oi) + m[I] * dot(spin[J], oj)) / length**2)
    return h0 + h1 + hso


@jax.jit
def derivatives(state: jax.Array, m: jax.Array) -> jax.Array:
    """Differentiate with respect to canonical positions, momenta and spins."""
    dx, dp, omega = jax.grad(hamiltonian)(state[:27], m).reshape(3, 3, 3)
    x, _, spin = state[:27].reshape(3, 3, 3)
    # The axes precess with the conservative spin. Transport the zero-phase
    # magnetic meridian the same way. The fast rotation is evaluated separately.
    ds = jnp.cross(omega, spin)
    meridian = jnp.cross(omega[0], state[27:30])
    potential = jnp.sum(m[1:] / jnp.linalg.norm(x[0] - x[1:], axis=1))
    # Integrate tau - t. Self gravity is absorbed into the pulsar clock.
    clock = -0.5 * dot(dp[0], dp[0]) - potential
    return jnp.concatenate((dp.ravel(), -dx.ravel(), ds.ravel(), meridian, clock[None]))
