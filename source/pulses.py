import numpy as np

from .data import InputData


class Pulses(object):
    r"""Jet constituent pulses.

    Args:
        constituents: kinematics (pT, eta, phi) of jet constituent.
        energy_scale: factor applied to pT, used for unit conversion.
        chunk_size: size of the data chunk during processing.
    """
    MASS_FLOOR = 1e-6 
    CUT_TOL = 1e-9

    def __init__(
            self,
            constituents,
            energy_scale: float = 1.0,
            chunk_size: int = 2000
        ) -> None:
        self.chunk_size = chunk_size

        self.consts = np.asarray(constituents)
        if self.consts.ndim != 3 or self.consts.shape[-1] < 3:
            raise ValueError("`constituents` must has a shape of (B, N, >=3), "
                             f"got {self.consts.shape}")
        self.consts = self.consts[..., :3].astype(np.float64)
        self.consts[..., 0] *= energy_scale

        self.num_jets = len(self.consts)

        self.num_consts = (self.consts[..., 0] > 0).sum(1) # only count constituents with pT > 0
        if np.any(self.num_consts == 0):
            raise ValueError(f"{int((self.num_consts == 0).sum())} jet(s) have no constituents")

        valid_jets = np.flatnonzero(self.num_consts >= 2)
        if len(valid_jets) != self.num_jets:
            raise ValueError(f"{self.num_jets - len(valid_jets)} jet(s) have less than 2 constituents")

        self.max_num_pulses = int(self.num_consts.max())


    def make_pulses(self, consts):
        pt, eta, phi = consts[..., 0], consts[..., 1], consts[..., 2]

        valid = pt > 0

        # Constituent kinematics
        pt = np.where(valid, pt, 0.0)
        p  = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1)
        E  = pt * np.cosh(eta)

        # Jet kinematics
        pJ, EJ = p.sum(1), E.sum(1)
        PJ = np.linalg.norm(pJ, axis=1) # jet momentum
        nJ = pJ / PJ[:, None] # normalised jet three-momentum
        mJ = np.maximum(np.sqrt(np.maximum(EJ ** 2 - PJ ** 2, 0.0)), self.MASS_FLOOR * EJ)

        # Boost to jet's rest frame
        beta, gam = PJ / EJ, EJ / mJ
        pl = np.einsum("bkj,bj->bk", p, nJ)
        pstar = p + ((gam - 1.0)[:, None] * pl - (gam * beta)[:, None] * E)[..., None] * nJ[:, None, :]
        Estar = np.where(valid, gam[:, None] * (E - beta[:, None] * pl), 0.0)

        e = Estar / mJ[:, None] # energy fraction
        n = np.where(valid[..., None], pstar / np.maximum(Estar, 1e-300)[..., None], 0.0)

        # Change basis
        T = np.einsum("bk,bki,bkj->bij", e, n, n)
        lambda_v, V = np.linalg.eigh(T) # ascending eigenvalue(vector)
        lambda_v, V = lambda_v[:, ::-1], V[:, :, ::-1]

        def _fix_sign(v, e, n):
            """Fixes the sign of an eigenvector v by computing energy-weighted 
            third moment of the constituent directions along it."""
            s = np.sign(np.einsum("bk,bk->b", e, np.einsum("bkj,bj->bk", n, v) ** 3)) 
            return np.where(s == 0, 1.0, s)

        s1 = V[:, :, 0] * _fix_sign(V[:, :, 0], e, n)[:, None]
        s2 = V[:, :, 1] * _fix_sign(V[:, :, 1], e, n)[:, None]
        s3 = np.cross(s1, s2)

        # Direction in new basis
        ns = np.stack([np.einsum("bkj,bj->bk", n, s) for s in (s1, s2, s3)], -1)
        psi = np.arctan2(ns[..., 1], ns[..., 0]) # azimuth angle about s3 axis (in the new basis)
        # Edge case, jets with two back-to-back constituents: fix psi to +pi.
        psi = np.where((ns[..., 0] < 0) & (np.abs(ns[..., 1]) <= self.CUT_TOL), np.pi, psi)

        # Order of pulses
        order = np.lexsort((np.where(valid, ns[..., 2], 1e9),
                            np.where(valid, psi, 1e9)), axis=1)

        take = lambda A: np.take_along_axis(A, order if A.ndim == 2 else order[..., None], 1)
        pulse_out = np.concatenate([take(e)[..., None], take(ns)], -1) * take(valid)[..., None]
        num_slots = min(self.max_num_pulses, pulse_out.shape[1])

        # Constituent pulse (e_i, n_i.e1, n_i.e2, n_i.e3)
        pulses = np.zeros((len(consts), self.max_num_pulses, 4), np.float32)
        pulses[:, :num_slots] = pulse_out[:, :num_slots]
        return pulses, lambda_v, mJ


    def get_data(self) -> InputData:
        out = [self.make_pulses(self.consts[i:i + self.chunk_size])
               for i in range(0, self.num_jets, self.chunk_size)]
        cat = [np.concatenate(c) for c in zip(*out)]
        return InputData(pulses=cat[0], eigenvalues=cat[1], mass=cat[2],
                         multiplicity=(self.num_consts).astype(np.int32))