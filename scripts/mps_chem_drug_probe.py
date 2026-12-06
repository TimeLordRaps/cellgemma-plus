"""Run frontier active-space MPS chemistry descriptors and interaction probes on real drug SMILES."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cellgemma_plus.chem_mps import (
    evaluate_drug_interaction_mps,
    featurize_small_molecule_mps,
)
from cellgemma_plus.types import SmallMoleculePerturbation

DEFAULT_DRUGS = (
    SmallMoleculePerturbation("hydroxyurea", "NC(=O)NO", concentration=1.0),
    SmallMoleculePerturbation("aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O", concentration=1.0),
    SmallMoleculePerturbation("benzoquinone", "O=C1C=CC(=O)C=C1", concentration=1.0),
)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe RDKit + PySCF + Aer MPS drug chemistry descriptors")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--ncas", type=int, default=4)
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--max-iter", type=int, default=18)
    parser.add_argument("--outfile", default=None)
    args = parser.parse_args(argv)

    monomers: Dict[str, Any] = {}
    for pert in DEFAULT_DRUGS:
        feat = featurize_small_molecule_mps(
            pert,
            basis=args.basis,
            ncas=args.ncas,
            nelecas=(2, 2),
            max_bond_dimension=args.chi,
            max_iter=args.max_iter,
        )
        r = feat["mps_result"]
        monomers[pert.drug_name] = {
            "smiles": r["canonical_smiles"],
            "e_hf_ha": round(r["e_hf_ha"], 6),
            "e_mps_ha": round(r["e_mps_ha"], 6),
            "e_fci_ha": round(r["e_fci_ha"], 6),
            "fci_err_ha": float(f"{r['fci_error_ha']:.2e}"),
            "corr_kcal_mol": round(r["correlation_energy_ha"] * 627.509474, 3),
            "homo_lumo_ev": round(r["homo_lumo_gap_ha"] * 27.211386, 3),
            "entropy": round(r["active_space_entropy"], 4),
            "dipole_debye": round(r["dipole_debye"], 3),
            "wall_s": r["wall_time_s"],
        }
        m = monomers[pert.drug_name]
        print(
            f"{pert.drug_name:14s} | E_MPS={m['e_mps_ha']:11.6f} | FCI_err={m['fci_err_ha']:.2e} Ha"
            f" | Corr={m['corr_kcal_mol']:+6.2f} kcal/mol | Gap={m['homo_lumo_ev']:.2f} eV"
            f" | S_vN={m['entropy']:.4f} | Dip={m['dipole_debye']:.2f} D | {m['wall_s']:.2f}s"
        )

    inter = evaluate_drug_interaction_mps(
        "C=CC=O",
        "CS",
        separation_angstrom=3.0,
        basis=args.basis,
        ncas=args.ncas,
        nelecas=(2, 2),
        max_bond_dimension=args.chi,
        max_iter=args.max_iter,
    )
    pair_out = {
        "pair": "acrolein(C=CC=O)+methanethiol(CS)",
        "separation_a": round(inter.actual_min_distance_angstrom, 4),
        "int_hf_kcal_mol": round(inter.interaction_hf_kcal_mol, 4),
        "int_mps_kcal_mol": round(inter.interaction_mps_kcal_mol, 4),
        "int_fci_kcal_mol": round(inter.interaction_fci_kcal_mol, 4),
        "corr_int_kcal_mol": round(inter.correlation_interaction_mps_kcal_mol, 4),
        "mps_vs_fci_err_kcal_mol": round(inter.mps_vs_fci_interaction_error_kcal_mol, 4),
        "charge_transfer_a_to_b_e": round(inter.charge_transfer_a_to_b_e, 5),
        "note": inter.note,
    }
    print(f"\nPair probe: {json.dumps(pair_out, indent=2)}")

    report = {"monomers": monomers, "pair_interaction": pair_out}
    if args.outfile:
        Path(args.outfile).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
