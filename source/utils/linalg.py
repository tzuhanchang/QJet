import jax.numpy as jnp


def mm2(A, B):
    r"""Perform matrix multiplication of the batched 2x2 matrices `A` and `B`.
     
    Args:
        A: the first batch to be matrix multiplied.
        B: the second batch to be matrix multiplied.
    """
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    e, f, g, h = B[..., 0, 0], B[..., 0, 1], B[..., 1, 0], B[..., 1, 1]
    return jnp.stack([jnp.stack([a * e + b * g, a * f + b * h], -1),
                      jnp.stack([c * e + d * g, c * f + d * h], -1)], -2)


def quat_mul(a, b):
    r"""Quaternion product of two SU(2) elements `a` and `b`.

    .. math::

        U(a) U(b) = U(a * b)

    Args:
        a: the first quaternion element to be multiplied.
        b: the second quaternion element to be multiplied.
    """
    a0, av = a[..., :1], a[..., 1:]
    b0, bv = b[..., :1], b[..., 1:]
    return jnp.concatenate([a0 * b0 - jnp.sum(av * bv, -1, keepdims=True),
                            a0 * bv + b0 * av + jnp.cross(av, bv)], -1)


def quat_prod(q):
    r"""Product of quaternions. Computed using pairwise tree reduction
    algorithm for performance, the quaternion counterpart of `opt_prod`.

    .. math::

        q <- q_{K-1} * ... * q_1 * q_0

    Args:
        q: list of ordered quaternions, shape (B, K, 4).
    """
    identity = jnp.array([1.0, 0.0, 0.0, 0.0], q.dtype)
    while q.shape[1] > 1:
        if q.shape[1] % 2:
            q = jnp.concatenate([q, jnp.broadcast_to(identity, (q.shape[0], 1, 4))], 1)
        q = quat_mul(q[:, 1::2], q[:, 0::2])
    return q[:, 0]


def quat_rotation(theta, axis):
    r"""Quaternion representation of an arbitrary qubit rotation 
    by an angle `theta` about `axis`.

    Args:
        theta: rotation angle.
        axis: axis of the rotation.
    """
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    z = jnp.zeros_like(theta)
    comps = [z, z, z]; comps[axis] = s
    return jnp.stack([c] + comps, -1)


def quat_su2(g):
    r"""General SU(2) rotation from Euler angles performed using quaternion representation.
    Equivalent to PennyLane `Rot` gate.

    .. math::

        R(g_0, g_1, g_2) = R_Z(g_2) R_Y (g_1) R_Z (g_0) 

    Args:
        g: rotation angles.
    """
    return quat_mul(quat_mul(quat_rotation(g[..., 2], 2),
                             quat_rotation(g[..., 1], 1)),
                             quat_rotation(g[..., 0], 2))


def quat_to_rotmat(q):
    r"""Convert quaternion SU(2) to rotation matrix SO(3). 

    .. math::

        r \to U r U^\dagger \qquad U = q_0 I - i q \cdot \sigma

    Args:
        q: quaternion, a representive of SU(2).
    """
    q0, v = q[..., 0], q[..., 1:]
    n2 = jnp.sum(v * v, -1)
    eye = jnp.eye(3, dtype=q.dtype)
    vx = jnp.stack([jnp.stack([jnp.zeros_like(q0), -v[..., 2], v[..., 1]], -1),
                    jnp.stack([v[..., 2], jnp.zeros_like(q0), -v[..., 0]], -1),
                    jnp.stack([-v[..., 1], v[..., 0], jnp.zeros_like(q0)], -1)], -2)
    return ((q0 ** 2 - n2)[..., None, None] * eye + 2 * v[..., :, None] * v[..., None, :]
            + 2 * q0[..., None, None] * vx)