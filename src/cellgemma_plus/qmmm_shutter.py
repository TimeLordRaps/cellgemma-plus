"""Closed-stream Quantum Shutter, 3D PySCF QM/MM pocket embedding, MPS evolution, and CellGemma+ bridge."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Protocol, Sequence, Tuple, TypeVar

import numpy as np

from .calibrate import (
    CalibratedResidualHybrid,
    ManifoldWienerDenoiser,
    delta_g_to_kd_um,
    hill_fractional_occupancy,
    scale_delta_by_affinity,
)
from .chem_mps import HARTREE_TO_EV, HARTREE_TO_KCAL_MOL, identify_reactive_site

S = TypeVar("S")
G = TypeVar("G", contravariant=True)


# ---------------------------------------------------------------------------
# Closed-Stream Quantum Shutter Scheduler (I / P / B Hermite Interpolation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShutterSnapshot:
    """State payload paired with its logical-to-physical qubit permutation at the same instant."""

    state: Any
    logical_to_physical: Tuple[int, ...]

    def __post_init__(self) -> None:
        route = tuple(self.logical_to_physical)
        if not route or any(type(i) is not int for i in route) or set(route) != set(range(len(route))):
            raise ValueError("logical_to_physical must be a non-empty permutation of 0..n-1")
        object.__setattr__(self, "logical_to_physical", route)


class ShutterBackend(Protocol[G]):
    """Protocol implemented by statevector or MPS evaluators driven by Quantum Shutter."""

    def apply(self, snapshot: ShutterSnapshot, gates: Tuple[G, ...]) -> ShutterSnapshot:
        """Apply every queued gate in exact order and return an updated immutable snapshot."""
        ...

    def observe_z(self, snapshot: ShutterSnapshot) -> Iterable[float]:
        """Measure logical-order single-qubit Pauli-Z expectations in ``[-1, 1]``."""
        ...


@dataclass(frozen=True)
class ShutterReadout:
    """Temporal readout emitted by ``shutter_readouts``: measured I, provisional P, or revised B."""

    frame: int
    time: float
    available_at: int
    kind: Literal["I", "P", "B"]
    z: Tuple[float, ...]
    diagnostic: Optional[Tuple[float, ...]] = None


def _clip_unit(val: float) -> float:
    if not isfinite(val):
        raise ValueError("nonfinite observable value")
    return max(-1.0, min(1.0, float(val)))


def _measure_z_checked(backend: ShutterBackend[Any], snapshot: ShutterSnapshot) -> Tuple[float, ...]:
    vals = tuple(float(v) for v in backend.observe_z(snapshot))
    if len(vals) != len(snapshot.logical_to_physical):
        raise ValueError("backend observable width must match qubit count")
    if any((not isfinite(v)) or abs(v) > 1.0 + 1e-9 for v in vals):
        raise ValueError("backend Z expectations must be finite and within [-1, 1]")
    return tuple(max(-1.0, min(1.0, v)) for v in vals)


def _shutter_forecast(t: float, left: ShutterReadout, previous: Optional[ShutterReadout]) -> Tuple[float, ...]:
    if previous is None:
        return left.z
    ratio = (t - left.time) / (left.time - previous.time)
    return tuple(_clip_unit(a + (a - p) * ratio) for a, p in zip(left.z, previous.z))


def _shutter_correct(
    times: Tuple[float, ...],
    left: ShutterReadout,
    right: ShutterReadout,
    previous: Optional[ShutterReadout],
    lookahead: Optional[ShutterReadout],
    mode: str,
    available_at: int,
) -> Iterator[ShutterReadout]:
    h = right.time - left.time
    gap = (
        None
        if previous is None
        else tuple(abs(act - fc) for act, fc in zip(right.z, _shutter_forecast(right.time, left, previous)))
    )
    for frame in range(left.frame + 1, right.frame):
        a = (times[frame] - left.time) / h
        u = 1.0 - a
        vals: List[float] = []
        for j, (y0, y1) in enumerate(zip(left.z, right.z)):
            delta = y1 - y0
            if mode == "linear":
                est = u * y0 + a * y1
            else:
                m0 = delta if previous is None else (y1 - previous.z[j]) * (h / (right.time - previous.time))
                m1 = delta if lookahead is None else (lookahead.z[j] - y0) * (h / (lookahead.time - left.time))
                est = (u * u * (1.0 + 2.0 * a)) * y0 + (a * u * u) * m0 + (a * a * (3.0 - 2.0 * a)) * y1 - (a * a * u) * m1
            vals.append(_clip_unit(est))
        diag = None if gap is None else tuple(g * a * u for g in gap)
        yield ShutterReadout(frame, times[frame], available_at, "B", tuple(vals), diag)


def shutter_readouts(
    backend: ShutterBackend[G],
    initial: ShutterSnapshot,
    times: Sequence[float],
    gates_after_initial: Sequence[Iterable[G]],
    keyframes: Sequence[int],
    *,
    mode: Literal["linear", "hermite", "lookahead"] = "hermite",
) -> Iterator[ShutterReadout]:
    """Emit closed-stream I, P, and B readouts without dropping any intermediate gates."""
    if mode not in ("linear", "hermite", "lookahead"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'linear', 'hermite', or 'lookahead'")
    ts = tuple(float(t) for t in times)
    n = len(ts)
    if not n or any(not isfinite(t) for t in ts):
        raise ValueError("times must be non-empty and finite")
    if any((not isfinite(b - a)) or b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("times must be strictly increasing with finite step sizes")
    chunks = tuple(tuple(ch) for ch in gates_after_initial)
    if len(chunks) != n - 1:
        raise ValueError("gates_after_initial length must equal len(times) - 1")
    keys = sorted(set(int(k) for k in keyframes))
    if not keys or keys[0] != 0 or keys[-1] != n - 1 or any(k < 0 or k >= n for k in keys):
        raise ValueError("keyframes must stay within [0, len(times)-1] and include both endpoints")

    snap = initial
    k0 = ShutterReadout(0, ts[0], 0, "I", _measure_z_checked(backend, snap))
    yield k0

    prev_anchor: Optional[ShutterReadout] = None
    left_anchor = k0
    pending_frames: List[int] = []
    deferred_lookahead: Optional[Tuple[ShutterReadout, ShutterReadout, Optional[ShutterReadout]]] = None

    key_set = set(keys)
    key_idx = 1
    next_kf = keys[key_idx] if key_idx < len(keys) else -1

    for frame in range(1, n):
        if frame != next_kf:
            pending_frames.append(frame)
            fc = _shutter_forecast(ts[frame], left_anchor, prev_anchor)
            yield ShutterReadout(frame, ts[frame], frame, "P", fc)
            continue

        # Execute all queued gate chunks up to this keyframe in exact order
        queued: List[G] = []
        for idx in range(left_anchor.frame, frame):
            queued.extend(chunks[idx])
        snap = backend.apply(snap, tuple(queued))
        right_anchor = ShutterReadout(frame, ts[frame], frame, "I", _measure_z_checked(backend, snap))
        yield right_anchor

        if deferred_lookahead is not None:
            d_left, d_right, d_prev = deferred_lookahead
            yield from _shutter_correct(ts, d_left, d_right, d_prev, right_anchor, "hermite", frame)
            deferred_lookahead = None

        if pending_frames:
            if mode == "lookahead" and frame < n - 1:
                deferred_lookahead = (left_anchor, right_anchor, prev_anchor)
            else:
                yield from _shutter_correct(ts, left_anchor, right_anchor, prev_anchor, None, mode, frame)
            pending_frames.clear()

        prev_anchor = left_anchor
        left_anchor = right_anchor
        key_idx += 1
        next_kf = keys[key_idx] if key_idx < len(keys) else -1


# ---------------------------------------------------------------------------
# Evaluators: Exact Dense Statevector + Scalable O(L * chi^3) Brickwork MPS
# ---------------------------------------------------------------------------


def _dense_pauli_matrix(n_qubits: int, pauli_str: str) -> np.ndarray:
    i2 = np.eye(2, dtype=np.complex128)
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    pmap = {"I": i2, "X": x, "Y": y, "Z": z}
    mat = np.ones((1, 1), dtype=np.complex128)
    for ch in pauli_str:
        mat = np.kron(mat, pmap[ch])
    return mat


class DenseAdiabaticShutterBackend:
    """Exact complex128 unitary backend for validation on compact active spaces."""

    def __init__(self, n_qubits: int) -> None:
        self.n_qubits = int(n_qubits)

    def apply(self, snapshot: ShutterSnapshot, gates: Tuple[np.ndarray, ...]) -> ShutterSnapshot:
        psi = np.array(snapshot.state, dtype=np.complex128, copy=True)
        for u in gates:
            if u.ndim == 1:
                psi *= u
            else:
                psi = u @ psi
        return ShutterSnapshot(psi, snapshot.logical_to_physical)

    def observe_z(self, snapshot: ShutterSnapshot) -> Tuple[float, ...]:
        psi = np.asarray(snapshot.state, dtype=np.complex128)
        probs = (psi.conj() * psi).real.reshape([2] * self.n_qubits)
        zs: List[float] = []
        for l_q in range(self.n_qubits):
            p_q = snapshot.logical_to_physical[l_q]
            axes = tuple(i for i in range(self.n_qubits) if i != p_q)
            marg = probs.sum(axis=axes)
            zs.append(float(marg[0] - marg[1]))
        return tuple(zs)


class MpsBrickworkShutterBackend:
    """Scalable O(L * chi^3) Matrix Product State backend driven through ``shutter_readouts``.

    Supports symbolic gate tuples ``('rx', (q, theta))``, ``('ry', (q, theta))``,
    ``('rz', (q, theta))``, ``('rzz', (q1, q2, theta))``, ``('rxx', (q1, q2, theta))``,
    ``('ryy', (q1, q2, theta))``, ``('u2', (q1, q2, unitary_4x4))``, and virtual routing
    updates ``('swap', (q1, q2))`` cleanly tracked via ``ShutterSnapshot.logical_to_physical``.
    """

    def __init__(self, n_qubits: int, *, max_chi: int = 16) -> None:
        if int(n_qubits) < 2 or int(max_chi) < 1:
            raise ValueError("Require n_qubits >= 2 and max_chi >= 1")
        self.n_qubits = int(n_qubits)
        self.max_chi = int(max_chi)

    def initial_computational_snapshot(self, occupied_qubits: Sequence[int] = ()) -> ShutterSnapshot:
        occ = set(int(q) for q in occupied_qubits)
        sites: List[np.ndarray] = []
        for q in range(self.n_qubits):
            vec = np.array([0.0, 1.0], dtype=np.complex128) if q in occ else np.array([1.0, 0.0], dtype=np.complex128)
            sites.append(vec.reshape(1, 2, 1))
        return ShutterSnapshot(tuple(sites), tuple(range(self.n_qubits)))

    def _apply_adjacent_u4(self, sites: List[np.ndarray], left_site: int, u4: np.ndarray) -> None:
        al = sites[left_site]      # [cl, 2, cm]
        ar = sites[left_site + 1]  # [cm, 2, cr]
        cl, cr = al.shape[0], ar.shape[2]
        theta = np.einsum("ikm,mjn->ikjn", al, ar)
        theta_u = np.einsum("pqkj,ikjn->ipqn", u4.reshape(2, 2, 2, 2), theta)
        mat = theta_u.reshape(cl * 2, 2 * cr)
        u_mat, s_vals, vh_mat = np.linalg.svd(mat, full_matrices=False)
        nz = int(np.sum(s_vals > 1e-13))
        k_new = max(1, min(self.max_chi, nz if nz > 0 else len(s_vals)))
        s_trunc = s_vals[:k_new]
        norm = float(np.linalg.norm(s_trunc))
        if norm > 0.0:
            s_trunc = s_trunc / norm
        ss = np.sqrt(np.maximum(s_trunc, 1e-15))
        sites[left_site] = (u_mat[:, :k_new] * ss[None, :]).reshape(cl, 2, k_new)
        sites[left_site + 1] = (ss[:, None] * vh_mat[:k_new, :]).reshape(k_new, 2, cr)

    def _apply_two_qubit_gate(
        self,
        sites: List[np.ndarray],
        route: List[int],
        q1: int,
        q2: int,
        u4: np.ndarray,
    ) -> None:
        if q1 == q2:
            raise ValueError("Two-qubit gate requires distinct logical qubits")
        inv_route = [0] * len(route)
        for l_idx, p_idx in enumerate(route):
            inv_route[p_idx] = l_idx

        p1 = route[q1]
        p2 = route[q2]
        swap4 = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=np.complex128,
        )
        # Bubble p2 adjacent to p1 via physical nearest-neighbor SWAPs while keeping route consistent
        while abs(p2 - p1) > 1:
            step_left = p2 - 1 if p2 > p1 else p2
            self._apply_adjacent_u4(sites, step_left, swap4)
            la, lb = inv_route[step_left], inv_route[step_left + 1]
            route[la], route[lb] = route[lb], route[la]
            inv_route[step_left], inv_route[step_left + 1] = lb, la
            p1, p2 = route[q1], route[q2]

        lo = min(p1, p2)
        u_eff = u4 if p1 < p2 else (swap4 @ u4 @ swap4)
        self._apply_adjacent_u4(sites, lo, u_eff)

    def apply(self, snapshot: ShutterSnapshot, gates: Tuple[Tuple[str, Tuple[Any, ...]], ...]) -> ShutterSnapshot:
        sites = [np.array(t, dtype=np.complex128, copy=True) for t in snapshot.state]
        route = list(snapshot.logical_to_physical)
        i2 = np.eye(2, dtype=np.complex128)
        x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        i4 = np.eye(4, dtype=np.complex128)
        xx = np.kron(x, x)
        yy = np.kron(y, y)

        for op, arg in gates:
            if op == "route":
                q1, q2 = int(arg[0]), int(arg[1])
                swap4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
                self._apply_two_qubit_gate(sites, route, q1, q2, swap4)
                route[q1], route[q2] = route[q2], route[q1]
            elif op == "swap":
                q1, q2 = int(arg[0]), int(arg[1])
                swap4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
                self._apply_two_qubit_gate(sites, route, q1, q2, swap4)
            elif op in ("rx", "ry", "rz"):
                q, th = int(arg[0]), float(arg[1])
                pq = route[q]
                if op == "rx":
                    u = np.cos(0.5 * th) * i2 - 1.0j * np.sin(0.5 * th) * x
                elif op == "ry":
                    u = np.cos(0.5 * th) * i2 - 1.0j * np.sin(0.5 * th) * y
                else:
                    u = np.diag([np.exp(-0.5j * th), np.exp(0.5j * th)])
                sites[pq] = np.einsum("pc,lcr->lpr", u, sites[pq])
            elif op in ("rzz", "rxx", "ryy", "u2"):
                q1, q2 = int(arg[0]), int(arg[1])
                if op == "rzz":
                    th = float(arg[2])
                    em, ep = np.exp(-1.0j * th), np.exp(1.0j * th)
                    u4 = np.diag([em, ep, ep, em])
                elif op == "rxx":
                    th = float(arg[2])
                    u4 = np.cos(th) * i4 - 1.0j * np.sin(th) * xx
                elif op == "ryy":
                    th = float(arg[2])
                    u4 = np.cos(th) * i4 - 1.0j * np.sin(th) * yy
                else:
                    u4 = np.asarray(arg[2], dtype=np.complex128)
                self._apply_two_qubit_gate(sites, route, q1, q2, u4)
            else:
                raise ValueError(f"Unsupported MPS shutter gate {op!r}")
        return ShutterSnapshot(tuple(sites), tuple(route))

    def observe_z(self, snapshot: ShutterSnapshot) -> Tuple[float, ...]:
        sites: Tuple[np.ndarray, ...] = snapshot.state
        n = self.n_qubits
        r_envs: List[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)] * n
        rc = np.ones((1, 1), dtype=np.complex128)
        r_envs[n - 1] = rc
        for k in range(n - 1, 0, -1):
            ak = sites[k]
            rc = np.einsum("lcr,dck,rk->ld", ak, ak.conj(), rc)
            r_envs[k - 1] = rc

        lc = np.ones((1, 1), dtype=np.complex128)
        z_op = np.array([1.0, -1.0], dtype=np.complex128)
        phys_z = np.zeros(n, dtype=np.float64)
        for k in range(n):
            ak = sites[k]
            rc = r_envs[k]
            num = float(np.einsum("ld,lcr,c,dck,rk->", lc, ak, z_op, ak.conj(), rc).real)
            den = float(np.einsum("ld,lcr,dck,rk->", lc, ak, ak.conj(), rc).real)
            phys_z[k] = float(np.clip(num / max(den, 1e-15), -1.0, 1.0))
            if k < n - 1:
                lc = np.einsum("ld,lcr,dck->rk", lc, ak, ak.conj())
        return tuple(float(phys_z[snapshot.logical_to_physical[lq]]) for lq in range(n))


# ---------------------------------------------------------------------------
# 3D Protein-Pocket MM Environment, Docking, and PySCF QM/MM Active Space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PocketMMEnvironment:
    """Real 3D classical MM receptor pocket coordinates and atomic partial charges."""

    mm_coords: np.ndarray
    mm_charges: np.ndarray
    pocket_coords: np.ndarray
    pocket_charges: np.ndarray
    pocket_heavy: np.ndarray
    ref_center: np.ndarray
    ref_axis: np.ndarray
    anchor_sg: Optional[np.ndarray]
    anchor_his: Optional[np.ndarray]


@dataclass(frozen=True)
class PocketDockingResult:
    """Chirality-preserving 3D pocket pose and MM interaction energy breakdown."""

    smiles: str
    coordinates_angstrom: np.ndarray
    atomic_numbers: Tuple[int, ...]
    charge: int
    ligand_mm_charges: np.ndarray
    mm_total_kcal: float
    mm_vdw_kcal: float
    mm_coul_kcal: float
    min_heavy_dist: float


@dataclass(frozen=True)
class PocketQmmmShutterResult:
    """QM/MM pocket polarization + Adiabatic Quantum Shutter active-space observables."""

    smiles: str
    n_mm_atoms: int
    n_lig_atoms_h: int
    pose_mm_vdw_kcal: float
    pose_mm_coul_kcal: float
    min_heavy_dist: float
    e_vac_hf_ha: float
    e_qmmm_hf_ha: float
    e_qmmm_int_kcal: float
    e_pol_kcal: float
    gap_vac_ev: float
    gap_qmmm_ev: float
    lumo_qmmm_ev: float
    dipole_shift_debye: float
    e_fci_ha: float
    e_ad_shutter_ha: float
    fci_gap_ha: float
    corr_shutter_ha: float
    lumo_occ_shutter: float
    shutter_k4_lin_mae: float
    shutter_k4_her_mae: float
    predicted_delta_g_kcal: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_pdb_pocket_mm(
    pdb_path: str | Path,
    *,
    protein_chain: str = "A",
    cys_resseq: Optional[str] = "145",
    his_resseq: Optional[str] = "41",
    pocket_radius_angstrom: float = 12.0,
) -> PocketMMEnvironment:
    """Load PDB receptor atoms, add hydrogens, assign Gasteiger MM charges, and extract pocket frame."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    lines = Path(pdb_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    prot_lines = [l for l in lines if l.startswith("ATOM") and l[21] == protein_chain]
    if not prot_lines:
        raise ValueError(f"No ATOM records found for chain {protein_chain!r} in {pdb_path}")
    mol_prot = Chem.MolFromPDBBlock("\n".join(prot_lines), sanitize=True, removeHs=False)
    if mol_prot is None:
        raise ValueError(f"RDKit could not parse chain {protein_chain!r} in {pdb_path}")

    mol_h = Chem.AddHs(mol_prot, addCoords=True)
    AllChem.ComputeGasteigerCharges(mol_h)
    conf = mol_h.GetConformer()
    mm_coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_h.GetNumAtoms())],
        dtype=np.float64,
    )
    mm_charges = np.nan_to_num(
        np.array([float(a.GetProp("_GasteigerCharge")) for a in mol_h.GetAtoms()], dtype=np.float64),
        nan=0.0,
    )
    is_heavy = np.array([a.GetAtomicNum() > 1 for a in mol_h.GetAtoms()], dtype=bool)

    anchor_sg = None
    anchor_his = None
    ref_coords: List[List[float]] = []
    for line in lines:
        if line.startswith("ATOM") and line[21] == protein_chain:
            rseq = line[22:26].strip()
            aname = line[12:16].strip()
            if cys_resseq is not None and rseq == str(cys_resseq) and aname == "SG":
                anchor_sg = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            elif his_resseq is not None and rseq == str(his_resseq) and aname == "NE2":
                anchor_his = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
        elif (line.startswith("HETATM") and line[17:20].strip() != "HOH") or (
            line.startswith("ATOM") and line[21] != protein_chain
        ):
            ref_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])

    if ref_coords:
        ref_arr = np.asarray(ref_coords, dtype=np.float64)
    elif anchor_sg is not None and anchor_his is not None:
        ref_arr = np.vstack([anchor_sg, anchor_his])
    else:
        ref_arr = mm_coords
    ref_center = ref_arr.mean(axis=0)
    if ref_arr.shape[0] >= 3:
        _, _, vt = np.linalg.svd(ref_arr - ref_center, full_matrices=False)
        ref_axis = vt[0]
    else:
        ref_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    dists = np.linalg.norm(mm_coords - ref_center[None, :], axis=1)
    p_mask = dists <= float(pocket_radius_angstrom)
    if not np.any(p_mask):
        p_mask = np.ones(len(mm_coords), dtype=bool)
    return PocketMMEnvironment(
        mm_coords=mm_coords,
        mm_charges=mm_charges,
        pocket_coords=mm_coords[p_mask],
        pocket_charges=mm_charges[p_mask],
        pocket_heavy=mm_coords[p_mask & is_heavy],
        ref_center=ref_center,
        ref_axis=ref_axis,
        anchor_sg=anchor_sg,
        anchor_his=anchor_his,
    )


def _so3_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    r_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return r_z @ r_y @ r_x


def dock_ligand_in_pocket(
    smiles: str,
    env: PocketMMEnvironment,
    *,
    seed: int = 42,
    n_confs: int = 6,
) -> PocketDockingResult:
    """Conformational sampling + chirality-preserving SO(3) refinement in classical receptor field."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy.optimize import minimize

    mol0 = Chem.MolFromSmiles(smiles)
    if mol0 is None:
        raise ValueError(f"Invalid ligand SMILES: {smiles!r}")
    mol_h = Chem.AddHs(mol0)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=int(n_confs), params=params))
    if not cids:
        AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
        cids = [0]
    for cid in cids:
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, confId=int(cid), maxIters=200)
        except Exception:
            pass

    AllChem.ComputeGasteigerCharges(mol_h)
    q_lig = np.nan_to_num(
        np.array([float(a.GetProp("_GasteigerCharge")) for a in mol_h.GetAtoms()], dtype=np.float64),
        nan=0.0,
    )
    heavy = np.array([a.GetAtomicNum() > 1 for a in mol_h.GetAtoms()], dtype=bool)
    site = identify_reactive_site(smiles, require_covalent=False)
    anchor_idx = int(site.electrophile_atom_idx)

    def _score_pose(xyz: np.ndarray, with_tether: bool = True) -> Tuple[float, float, float, float]:
        d_hh = np.linalg.norm(xyz[heavy][:, None, :] - env.pocket_heavy[None, :, :], axis=-1)
        min_hh = float(d_hh.min()) if d_hh.size else 99.0
        sr6 = (3.25 / np.maximum(d_hh, 1.9)) ** 6
        e_vdw = float(np.sum(0.12 * (np.minimum(sr6 * sr6, 50.0) - 2.0 * np.minimum(sr6, 5.0))))
        d_all = np.linalg.norm(xyz[:, None, :] - env.pocket_coords[None, :, :], axis=-1)
        clash = float(np.sum(np.maximum(0.0, 2.0 - d_all) ** 2) * 20.0)
        e_coul = float(np.sum((332.0637 / 4.0) * np.outer(q_lig, env.pocket_charges) / np.maximum(d_all, 1.75)))
        if with_tether:
            e_tet = 1.5 * max(0.0, float(np.linalg.norm(xyz.mean(axis=0) - env.ref_center)) - 2.5) ** 2
            if env.anchor_sg is not None:
                e_tet += 1.2 * max(0.0, abs(float(np.linalg.norm(xyz[anchor_idx] - env.anchor_sg)) - 3.6) - 0.8) ** 2
        else:
            e_tet = 0.0
        return e_vdw + e_coul + clash + e_tet, e_vdw, e_coul, min_hh

    rot_grid = []
    for rx in (0.0, 0.5 * np.pi, np.pi):
        for ry in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
            rot_grid.append(_so3_matrix(rx, ry, 0.0))
            rot_grid.append(_so3_matrix(rx, ry, 0.5 * np.pi))

    best_score, best_xyz = float("inf"), None
    for cid in cids[:4]:
        cf = mol_h.GetConformer(int(cid))
        raw = np.array(
            [[cf.GetAtomPosition(i).x, cf.GetAtomPosition(i).y, cf.GetAtomPosition(i).z] for i in range(mol_h.GetNumAtoms())],
            dtype=np.float64,
        )
        c_raw = raw - raw.mean(axis=0)
        _, _, vt_l = np.linalg.svd(c_raw, full_matrices=False)
        if np.linalg.det(vt_l) < 0:
            vt_l[-1] *= -1.0  # Preserve exact stereochemistry
        for r_mat in rot_grid:
            cand = c_raw @ vt_l @ r_mat + env.ref_center
            tot, _, _, _ = _score_pose(cand)
            if tot < best_score:
                best_score, best_xyz = tot, cand
    assert best_xyz is not None

    com = best_xyz.mean(axis=0)
    rel = best_xyz - com
    res = minimize(
        lambda p: _score_pose(rel @ _so3_matrix(p[3], p[4], p[5]).T + com + p[:3])[0],
        np.zeros(6, dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 140, "xatol": 1e-2, "fatol": 1e-2},
    )
    final_xyz = rel @ _so3_matrix(res.x[3], res.x[4], res.x[5]).T + com + res.x[:3]
    tot, e_vdw, e_coul, min_hh = _score_pose(final_xyz, with_tether=False)
    return PocketDockingResult(
        smiles=smiles,
        coordinates_angstrom=final_xyz,
        atomic_numbers=tuple(int(a.GetAtomicNum()) for a in mol_h.GetAtoms()),
        charge=int(Chem.GetFormalCharge(mol_h)),
        ligand_mm_charges=q_lig,
        mm_total_kcal=tot,
        mm_vdw_kcal=e_vdw,
        mm_coul_kcal=e_coul,
        min_heavy_dist=min_hh,
    )


def extract_cas_jw_hamiltonian(h1e: np.ndarray, eri: np.ndarray, e_core: float) -> Tuple[float, Dict[str, float]]:
    """Convert spatial CAS integrals ``(h1e, eri)`` into Hermitian Jordan-Wigner Pauli terms."""
    ncas = h1e.shape[0]
    n_q = 2 * ncas
    rules = {
        ("I", "I"): (1, "I"), ("I", "X"): (1, "X"), ("I", "Y"): (1, "Y"), ("I", "Z"): (1, "Z"),
        ("X", "I"): (1, "X"), ("Y", "I"): (1, "Y"), ("Z", "I"): (1, "Z"),
        ("X", "X"): (1, "I"), ("Y", "Y"): (1, "I"), ("Z", "Z"): (1, "I"),
        ("X", "Y"): (1j, "Z"), ("Y", "X"): (-1j, "Z"),
        ("Y", "Z"): (1j, "X"), ("Z", "Y"): (-1j, "X"),
        ("Z", "X"): (1j, "Y"), ("X", "Z"): (-1j, "Y"),
    }

    def _mul_pauli(a: str, b: str) -> Tuple[complex, str]:
        phase = 1.0 + 0.0j
        out = []
        for ca, cb in zip(a, b):
            ph, rc = rules[(ca, cb)]
            phase *= ph
            out.append(rc)
        return phase, "".join(out)

    def _mul_op(op1: Dict[str, complex], op2: Dict[str, complex]) -> Dict[str, complex]:
        res: Dict[str, complex] = {}
        for s1, c1 in op1.items():
            for s2, c2 in op2.items():
                ph, ns = _mul_pauli(s1, s2)
                val = res.get(ns, 0.0 + 0.0j) + c1 * c2 * ph
                if abs(val) >= 1e-12:
                    res[ns] = val
                elif ns in res:
                    del res[ns]
        return res

    a_dag = [{"Z" * q + "X" + "I" * (n_q - q - 1): 0.5 + 0j, "Z" * q + "Y" + "I" * (n_q - q - 1): -0.5j} for q in range(n_q)]
    a_ann = [{"Z" * q + "X" + "I" * (n_q - q - 1): 0.5 + 0j, "Z" * q + "Y" + "I" * (n_q - q - 1): +0.5j} for q in range(n_q)]

    tot: Dict[str, complex] = {"I" * n_q: complex(e_core)}
    for p in range(ncas):
        for q in range(ncas):
            v1 = float(h1e[p, q])
            if abs(v1) < 1e-10:
                continue
            for sp in (0, 1):
                for ps, c in _mul_op(a_dag[2 * p + sp], a_ann[2 * q + sp]).items():
                    tot[ps] = tot.get(ps, 0.0 + 0.0j) + v1 * c

    for p in range(ncas):
        for q in range(ncas):
            for r in range(ncas):
                for s in range(ncas):
                    v2 = 0.5 * float(eri[p, q, r, s])
                    if abs(v2) < 1e-10:
                        continue
                    for sp1 in (0, 1):
                        for sp2 in (0, 1):
                            if (p == r and sp1 == sp2) or (q == s and sp1 == sp2):
                                continue
                            op = _mul_op(_mul_op(a_dag[2 * p + sp1], a_dag[2 * r + sp2]), _mul_op(a_ann[2 * s + sp2], a_ann[2 * q + sp1]))
                            for ps, c in op.items():
                                tot[ps] = tot.get(ps, 0.0 + 0.0j) + v2 * c

    const = float(tot.pop("I" * n_q, 0.0).real)
    max_im = max((abs(v.imag) for v in tot.values()), default=0.0)
    if max_im > 1e-7:
        raise ValueError(f"Non-Hermitian Pauli coefficient imaginary norm {max_im}")
    return const, {k: float(v.real) for k, v in tot.items() if abs(v.real) >= 1e-9}


def evaluate_pocket_qmmm_shutter(
    smiles: str,
    env: PocketMMEnvironment,
    *,
    basis: str = "sto-3g",
    ncas: int = 4,
    nelecas: Tuple[int, int] = (2, 2),
    n_steps: int = 96,
    total_time: float = 20.0,
    seed: int = 42,
) -> PocketQmmmShutterResult:
    """Dock ligand into real 3D MM pocket, compute PySCF QM/MM polarization, and run Adiabatic Quantum Shutter."""
    from pyscf import ao2mo, fci, gto, mcscf, qmmm, scf
    from scipy.linalg import expm

    pose = dock_ligand_in_pocket(smiles, env, seed=seed)
    sym_table = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
    atom_spec = "\n".join(
        f"{sym_table[z]} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}"
        for z, xyz in zip(pose.atomic_numbers, pose.coordinates_angstrom)
    )
    pmol = gto.M(atom=atom_spec, charge=pose.charge, spin=0, basis=basis, verbose=0)

    mf_vac = scf.RHF(pmol)
    mf_vac.conv_tol = 1e-9
    mf_vac.kernel()
    if not mf_vac.converged:
        mf_vac = mf_vac.newton().run()

    mf_qmmm = qmmm.mm_charge(scf.RHF(pmol), env.mm_coords, env.mm_charges, unit="Angstrom")
    mf_qmmm.conv_tol = 1e-9
    mf_qmmm.kernel()
    if not mf_qmmm.converged:
        mf_qmmm = mf_qmmm.newton().run()

    nocc = pmol.nelectron // 2
    h_vac, l_vac = float(mf_vac.mo_energy[nocc - 1]), float(mf_vac.mo_energy[nocc])
    h_qm, l_qm = float(mf_qmmm.mo_energy[nocc - 1]), float(mf_qmmm.mo_energy[nocc])
    gap_vac = (l_vac - h_vac) * HARTREE_TO_EV
    gap_qm = (l_qm - h_qm) * HARTREE_TO_EV
    e_bind_qmmm = (float(mf_qmmm.e_tot) - float(mf_vac.e_tot)) * HARTREE_TO_KCAL_MOL
    e_pol = e_bind_qmmm - pose.mm_coul_kcal
    dip_shift = float(
        np.linalg.norm(
            np.asarray(mf_qmmm.dip_moment(unit="Debye", verbose=0)) - np.asarray(mf_vac.dip_moment(unit="Debye", verbose=0))
        )
    )

    cas = mcscf.CASCI(mf_qmmm, ncas=ncas, nelecas=nelecas)
    h1e, e_core = cas.get_h1eff()
    eri = ao2mo.restore(1, cas.get_h2eff(), ncas)
    e_fci_tot, _ = fci.direct_spin1.kernel(h1e, eri, ncas, nelecas, ecore=float(e_core))

    n_q = 2 * ncas
    na, nb = nelecas
    const, pauli_terms = extract_cas_jw_hamiltonian(h1e, eri, float(e_core))
    h1_traceless = np.zeros((1 << n_q, 1 << n_q), dtype=np.complex128)
    for pstr, coeff in pauli_terms.items():
        h1_traceless += float(coeff) * _dense_pauli_matrix(n_q, pstr)
    h1_full = const * np.eye(1 << n_q, dtype=np.complex128) + h1_traceless

    occ_bits = {2 * k for k in range(na)} | {2 * k + 1 for k in range(nb)}
    hf_idx = 0
    for q in occ_bits:
        hf_idx |= 1 << (n_q - 1 - q)
    psi0 = np.zeros((1 << n_q,), dtype=np.complex128)
    psi0[hf_idx] = 1.0

    h0_diag = np.zeros((1 << n_q,), dtype=np.float64)
    for q in range(n_q):
        zstr = "I" * q + "Z" + "I" * (n_q - q - 1)
        h0_diag += (0.25 if q in occ_bits else -0.25) * np.real(np.diag(_dense_pauli_matrix(n_q, zstr)))

    dt = float(total_time) / float(n_steps)
    h1_diag_vec = np.real(np.diag(h1_traceless))
    h1_off = h1_traceless - np.diag(h1_diag_vec)
    chunks: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for step_i in range(int(n_steps)):
        # Quadratic ease-in/out schedule s(u) minimizes diabatic transitions at endpoints + Strang O(dt^2)
        u_lin = (step_i + 0.5) / float(n_steps)
        s = 3.0 * (u_lin ** 2) - 2.0 * (u_lin ** 3)
        u_d_half = np.exp((-0.5j * dt) * ((1.0 - s) * h0_diag + s * h1_diag_vec))
        u_o = expm((-1.0j * dt) * (s * h1_off))
        chunks.append((u_d_half, u_o, u_d_half))

    times = [i * dt for i in range(int(n_steps) + 1)]
    init_snap = ShutterSnapshot(psi0, tuple(range(n_q)))
    be = DenseAdiabaticShutterBackend(n_q)

    kf4 = sorted(set(list(range(0, int(n_steps) + 1, 4)) + [int(n_steps)]))
    z_ref = np.array([r.z for r in sorted([r for r in shutter_readouts(be, init_snap, times, chunks, list(range(int(n_steps) + 1)), mode="hermite") if r.kind == "I"], key=lambda x: x.frame)])
    z_lin = np.array([r.z for r in sorted([r for r in shutter_readouts(be, init_snap, times, chunks, kf4, mode="linear") if r.kind in ("I", "B")], key=lambda x: x.frame)])
    z_her = np.array([r.z for r in sorted([r for r in shutter_readouts(be, init_snap, times, chunks, kf4, mode="hermite") if r.kind in ("I", "B")], key=lambda x: x.frame)])

    psi_final = be.apply(init_snap, tuple(u for ch in chunks for u in ch)).state
    e_ad = float(np.vdot(psi_final, h1_full @ psi_final).real)
    e_hf_cas = float(np.vdot(psi0, h1_full @ psi0).real)
    lumo_occ = float(0.5 * ((1.0 - z_ref[-1, 2 * na]) + (1.0 - z_ref[-1, 2 * nb + 1])))
    corr_sh = e_ad - e_hf_cas
    pred_dg = pose.mm_vdw_kcal + e_bind_qmmm + corr_sh * HARTREE_TO_KCAL_MOL

    return PocketQmmmShutterResult(
        smiles=smiles,
        n_mm_atoms=len(env.mm_coords),
        n_lig_atoms_h=len(pose.atomic_numbers),
        pose_mm_vdw_kcal=pose.mm_vdw_kcal,
        pose_mm_coul_kcal=pose.mm_coul_kcal,
        min_heavy_dist=pose.min_heavy_dist,
        e_vac_hf_ha=float(mf_vac.e_tot),
        e_qmmm_hf_ha=float(mf_qmmm.e_tot),
        e_qmmm_int_kcal=e_bind_qmmm,
        e_pol_kcal=e_pol,
        gap_vac_ev=gap_vac,
        gap_qmmm_ev=gap_qm,
        lumo_qmmm_ev=l_qm * HARTREE_TO_EV,
        dipole_shift_debye=dip_shift,
        e_fci_ha=float(e_fci_tot),
        e_ad_shutter_ha=e_ad,
        fci_gap_ha=e_ad - float(e_fci_tot),
        corr_shutter_ha=corr_sh,
        lumo_occ_shutter=lumo_occ,
        shutter_k4_lin_mae=float(np.mean(np.abs(z_lin - z_ref))),
        shutter_k4_her_mae=float(np.mean(np.abs(z_her - z_ref))),
        predicted_delta_g_kcal=float(pred_dg),
    )


@dataclass(frozen=True)
class QmmmCellResponsePrediction:
    """Multiscale drug prediction linking QM/MM pocket thermodynamics to CellGemma+ expression."""

    smiles: str
    kd_um: float
    concentration_um: float
    fractional_occupancy: float
    predicted_lfc: np.ndarray
    predicted_expression: np.ndarray


def predict_qmmm_cell_response(
    *,
    qmmm_result: PocketQmmmShutterResult,
    control_expression: np.ndarray,
    saturated_mean_shift: np.ndarray,
    saturated_wiener_residual: np.ndarray,
    calibrator: Optional[CalibratedResidualHybrid] = None,
    knockdown_mask: Optional[np.ndarray] = None,
    manifold_denoiser: Optional[ManifoldWienerDenoiser] = None,
    manifold_blend: float = 0.5,
    concentration_um: float = 5.0,
    kd_um: Optional[float] = None,
    hill_n: float = 1.0,
) -> QmmmCellResponsePrediction:
    """Map QM/MM target binding affinity + CellGemma+ residual calibration into dose-scaled LFC & expression."""
    eff_kd = float(kd_um) if kd_um is not None else delta_g_to_kd_um(qmmm_result.predicted_delta_g_kcal)
    eff_w = (
        manifold_denoiser.denoise(saturated_wiener_residual, blend=manifold_blend)
        if manifold_denoiser is not None
        else np.asarray(saturated_wiener_residual, dtype=np.float32)
    )
    if calibrator is not None:
        sat_lfc = calibrator.predict_lfc(
            mean_shift=saturated_mean_shift,
            wiener_residual=eff_w,
            knockdown_mask=knockdown_mask,
        )
    else:
        sat_lfc = (np.asarray(saturated_mean_shift, dtype=np.float32) + eff_w).astype(np.float32)

    pred_lfc, pred_expr = scale_delta_by_affinity(
        control_expression,
        sat_lfc,
        concentration_um=concentration_um,
        kd_um=eff_kd,
        hill_n=hill_n,
    )
    occ = hill_fractional_occupancy(concentration_um, eff_kd, hill_n=hill_n)
    return QmmmCellResponsePrediction(
        smiles=qmmm_result.smiles,
        kd_um=eff_kd,
        concentration_um=float(concentration_um),
        fractional_occupancy=occ,
        predicted_lfc=pred_lfc,
        predicted_expression=pred_expr,
    )
