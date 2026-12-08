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


def poly2(A, B, n, xp=jnp):
    r"""Evaluate the degree-two polynomial `A n + B n n` of the batched vectors `n`.

    .. math::

        g_k = \sum_a A_{ka} n_a + \sum_{a, b} B_{kab} n_a n_b

    Args:
        A: degree-one coefficients, shape (3, 3).
        B: degree-two coefficients, the elements (B_k11, B_k22, B_k33, B_k12, B_k13, B_k23) of the
            symmetric B_kab, shape (3, 6).
        n: the batch of vectors, shape (..., 3).
        xp: array module, `jax.numpy` or `numpy`.
    """
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    xx, yy, zz, xy, xz, yz = x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z
    return xp.stack([A[k, 0] * x + A[k, 1] * y + A[k, 2] * z
                     + B[k, 0] * xx + B[k, 1] * yy + B[k, 2] * zz
                     + B[k, 3] * xy + B[k, 4] * xz + B[k, 5] * yz for k in range(3)], -1)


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


def quat_pauli_rotation(theta, axis):
    r"""Quaternion representation of the qubit rotation by an angle `theta` about a coordinate axis,
    the counterpart of the `ry` and `rz` gates. For a rotation about an arbitrary axis use
    `quat_arbitrary_rotation`.

    .. math::

        R_k(theta) = exp(-i theta sigma_k / 2)

    Args:
        theta: rotation angle.
        axis: axis of the rotation.
    """
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    z = jnp.zeros_like(theta)
    comps = [z, z, z]; comps[axis] = s
    return jnp.stack([c] + comps, -1)


def half_rotation(g):
    r"""cos(|g|/2) and sin(|g|/2) g / |g| of the qubit rotation exp(-i g.sigma / 2).
    A zero vector gives (1, 0), the identity, with the exact gradient (0, 1/2).

    Args:
        g: rotation vectors, shape (..., 3).
    """
    n2 = jnp.sum(g * g, -1)
    # A zero vector takes a vanishing radius, for which sin(r / 2) / r = 1/2
    r = jnp.sqrt(jnp.where(n2 > 0, n2, 1e-30))
    return jnp.cos(0.5 * r), jnp.sin(0.5 * r)[..., None] * (g / r[..., None])


def quat_arbitrary_rotation(g):
    r"""Quaternion representation of the qubit rotation by the angle |g| about the arbitrary axis g / |g|,
    the counterpart of `arbitrary_rotation`. For a coordinate axis `quat_pauli_rotation` is cheaper.

    .. math::

        R(g) = exp(-i g.sigma / 2)

    Args:
        g: rotation vectors, shape (..., 3).
    """
    c, v = half_rotation(g)
    return jnp.concatenate([c[..., None], v], -1)


def angle_axis(g, xp=jnp):
    r"""Rotation angle |g| and unit axis g / |g| of the qubit rotation exp(-i g.sigma / 2).
    A zero vector gives the angle 0, hence the identity. Not for differentiation: the gradient
    at g = 0 is lost, use `half_rotation`.

    Args:
        g: rotation vectors, shape (..., 3).
        xp: array module, `jax.numpy` or `numpy`.
    """
    n2 = xp.sum(g * g, -1)
    norm = xp.sqrt(xp.where(n2 > 0, n2, 1.0))
    return xp.where(n2 > 0, norm, 0.0), g / norm[..., None]


def quat_su2(g):
    r"""General SU(2) rotation from Euler angles performed using quaternion representation.
    Equivalent to PennyLane `Rot` gate.

    .. math::

        R(g_0, g_1, g_2) = R_Z(g_2) R_Y (g_1) R_Z (g_0) 

    Args:
        g: rotation angles.
    """
    return quat_mul(quat_mul(quat_pauli_rotation(g[..., 2], 2),
                             quat_pauli_rotation(g[..., 1], 1)),
                             quat_pauli_rotation(g[..., 0], 2))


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