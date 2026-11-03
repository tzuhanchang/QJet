import jax.numpy as jnp

from .linalg import mm2


def rz(t):
    r"""The single qubit Z rotation (batched operation).

    .. math::

        R_Z(t) = \exp(-i t Z / 2) = \diag(e^{-it/2}, e^{it/2})

    Args:
        t: rotation angle, shape (B,).
    """
    z = jnp.zeros_like(t)
    return jnp.stack([jnp.stack([jnp.exp(-0.5j * t), z], -1),
                      jnp.stack([z, jnp.exp(0.5j * t)], -1)], -2)


def ry(t):
    r"""The single qubit Y rotation (batched operation).

    .. math::

        R_Y(t) = exp(-i t Y / 2) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]]

    Args:
        t: rotation angle, shape (B,).
    """
    c, s = jnp.cos(t / 2), jnp.sin(t / 2)
    return jnp.stack([jnp.stack([c, -s], -1),
                      jnp.stack([s, c], -1)], -2).astype(rz(t).dtype)


def su2(g):
    r"""General SU(2) rotation from Euler angles (batched operation).
    Equivalent to PennyLane `Rot` gate.

    .. math::

        R(g_0, g_1, g_2) = R_Z(g_2) R_Y (g_1) R_Z (g_0) 

    Args:
        g: rotation angles, shape (B, 3).
    """
    return mm2(mm2(rz(g[..., 2]), ry(g[..., 1])), rz(g[..., 0]))


def arbitrary_rotation(theta, n):
    r"""An arbitrary qubit rotation by an angle `theta` about the axis `n`.

    .. math::

        R_n(theta) = exp(-i theta n.sigma / 2) = cos(theta/2) I - i sin(theta/2) n.sigma.

    Args:
        theta: rotation angle, shape (B,).
        n: axis of the rotation, shape (B, 3).
    """
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    return jnp.stack([jnp.stack([c - 1j * s * nz, -1j * s * (nx - 1j * ny)], -1),
                      jnp.stack([-1j * s * (nx + 1j * ny), c + 1j * s * nz], -1)], -2)


def opt_prod(U):
    r"""Product of qubit operations. Computed using pairwise tree reduction
    algorithm for performance.

    .. math::

        U <- U_{K-1} ... U_1 U_0

    Args:
        U: list of ordered qubit operations, shape (B, K, 2, 2).
    """
    eye = jnp.broadcast_to(jnp.eye(2, dtype=U.dtype), (U.shape[0], 1, 2, 2))
    while U.shape[1] > 1:
        if U.shape[1] % 2:
            U = jnp.concatenate([U, eye], 1)
        U = mm2(U[:, 1::2], U[:, 0::2])
    return U[:, 0]