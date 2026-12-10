from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ase import Atoms
from ase.filters import ExpCellFilter, FrechetCellFilter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from matcalc import RelaxCalc
from matcalc.units import eVA3ToGPa

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from ase.filters import Filter
    from matgl.ext.ase import PESCalculator
    from pymatgen.core import Structure


def test_bad_input(Li2O: Structure, matpes_calculator: PESCalculator) -> None:
    relax_calc = RelaxCalc(
        matpes_calculator,
        fmax=0.1,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
    )

    with pytest.raises((ValueError, KeyError, TypeError)):
        relax_calc.calc({"bad": Li2O})

    data = list(relax_calc.calc_many([Li2O, None], allow_errors=True))
    assert data[0] is not None
    assert data[1] is None


def test_relax_calc_invalid_optimizer(
    matpes_calculator: PESCalculator,
    Li2O: Structure,
) -> None:
    with pytest.raises(ValueError, match="Unknown optimizer='invalid', must be one of "):
        RelaxCalc(matpes_calculator, optimizer="invalid").calc(Li2O)


@pytest.mark.parametrize("input_kind", ["structure", "atoms", "dict"])
def test_static_calc_inputs(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    input_kind: str,
) -> None:
    relax_calc = RelaxCalc(matpes_calculator, relax_atoms=False, relax_cell=False)

    if input_kind == "structure":
        structure_in: Structure | Atoms | dict = Li2O
    elif input_kind == "atoms":
        structure_in = Atoms(
            symbols=[site.specie.symbol for site in Li2O],
            positions=Li2O.cart_coords,
            cell=Li2O.lattice.matrix,
            pbc=True,
        )
    else:
        structure_in = {"structure": Li2O}

    result = relax_calc.calc(structure_in)

    for key in (
        "final_structure",
        "energy",
        "forces",
        "stress",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "volume",
    ):
        assert key in result, f"{key=} not in result"

    final_struct: Structure = result["final_structure"]
    missing_keys = {*final_struct.lattice.params_dict} - {*result}
    assert len(missing_keys) == 0, f"{missing_keys=}"

    units = result["_units"]
    assert units["energy"] == "eV"
    assert units["forces"] == "eV/A"
    assert units["stress"] == "eV/A^3"
    assert units["volume"] == "A^3"
    assert units["a"] == units["b"] == units["c"] == "A"
    assert units["alpha"] == units["beta"] == units["gamma"] == "degree"

    if input_kind == "structure":
        expected_energy = -14.176713
        expected_forces = np.array(
            [
                [1.5045953e-07, -4.7095818e-07, -2.9371586e-07],
                [-3.2380517e-03, -2.3780954e-03, -5.1000002e-03],
                [3.2379325e-03, 2.3785862e-03, 5.1003112e-03],
            ],
            dtype=np.float32,
        )
        expected_stresses = np.array(
            [
                [0.00433428, -0.00033270, -0.00071350],
                [-0.00033270, 0.00454247, -0.00052437],
                [-0.00071350, -0.00052437, 0.00366283],
            ],
            dtype=np.float32,
        )

        assert result["energy"] == pytest.approx(expected_energy, rel=1e-1)
        assert np.allclose(result["forces"], expected_forces, atol=2e-3)
        assert np.allclose(result["stress"], expected_stresses, atol=1e-3)
    else:
        assert result["energy"] < 0
        assert result["forces"].shape == (len(Li2O), 3)
        assert result["stress"].shape == (3, 3)
        assert np.isfinite(result["forces"]).all()
        assert np.isfinite(result["stress"]).all()


@pytest.mark.parametrize(("expected_a", "expected_energy"), [(3.291072, -14.176713)])
def test_relax_calc_relax_atoms(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    tmp_path: Path,
    expected_a: float,
    expected_energy: float,
) -> None:
    relax_calc = RelaxCalc(
        matpes_calculator,
        traj_file=f"{tmp_path}/li2o_relax_atoms.txt",
        fmax=0.1,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=False,
    )
    result = relax_calc.calc(Li2O)

    for key in (
        "final_structure",
        "energy",
        "forces",
        "stress",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "volume",
    ):
        assert key in result, f"{key=} not in result"

    final_struct: Structure = result["final_structure"]
    energy: float = result["energy"]
    missing_keys = {*final_struct.lattice.params_dict} - {*result}
    assert len(missing_keys) == 0, f"{missing_keys=}"

    a, b, c, alpha, beta, gamma = final_struct.lattice.parameters

    assert energy == pytest.approx(expected_energy, rel=1e-1)
    assert a == pytest.approx(expected_a, rel=1e-3)
    assert b == pytest.approx(expected_a, rel=1e-3)
    assert c == pytest.approx(expected_a, rel=1e-3)
    assert alpha == pytest.approx(60, abs=5)
    assert beta == pytest.approx(60, abs=5)
    assert gamma == pytest.approx(60, abs=5)
    assert final_struct.volume == pytest.approx(a * b * c / 2**0.5, abs=2)


@pytest.mark.parametrize(
    ("cell_filter", "cell_filter_kwargs", "expected_a"),
    [
        (FrechetCellFilter, None, 3.291072),
        (ExpCellFilter, None, 3.288585),
        (FrechetCellFilter, {"hydrostatic_strain": True}, 3.291072),
    ],
)
def test_relax_calc_relax_cell_variants(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    tmp_path: Path,
    cell_filter: Filter,
    cell_filter_kwargs: dict | None,
    expected_a: float,
) -> None:
    relax_calc = RelaxCalc(
        matpes_calculator,
        traj_file=f"{tmp_path}/li2o_relax_cell.txt",
        fmax=0.1,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        cell_filter=cell_filter,
        cell_filter_kwargs=cell_filter_kwargs,
    )
    result = relax_calc.calc(Li2O)

    for key in (
        "final_structure",
        "energy",
        "forces",
        "stress",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
        "volume",
    ):
        assert key in result, f"{key=} not in result"

    final_struct: Structure = result["final_structure"]
    energy: float = result["energy"]
    missing_keys = {*final_struct.lattice.params_dict} - {*result}
    assert len(missing_keys) == 0, f"{missing_keys=}"

    a, b, c, alpha, beta, gamma = final_struct.lattice.parameters

    assert energy == pytest.approx(-14.1767, rel=1e-1)
    assert a == pytest.approx(expected_a, rel=1e-1)
    assert b == pytest.approx(expected_a, rel=1e-1)
    assert c == pytest.approx(expected_a, rel=1e-1)
    assert alpha == pytest.approx(60, abs=5)
    assert beta == pytest.approx(60, abs=5)
    assert gamma == pytest.approx(60, abs=5)
    assert final_struct.volume == pytest.approx(a * b * c / 2**0.5, abs=2)


def test_relax_calc_perturb_distance(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    tmp_path: Path,
) -> None:
    relax_calc = RelaxCalc(
        matpes_calculator,
        traj_file=f"{tmp_path}/li2o_relax_perturbed.txt",
        fmax=0.1,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        perturb_distance=0.2,
    )
    result = relax_calc.calc(Li2O)
    final_struct: Structure = result["final_structure"]
    a, b, c, alpha, beta, gamma = final_struct.lattice.parameters

    assert result["energy"] == pytest.approx(-14.176716, rel=1e-1)
    assert a == pytest.approx(3.291072, rel=1e-1)
    assert b == pytest.approx(3.291072, rel=1e-1)
    assert c == pytest.approx(3.291072, rel=1e-1)
    assert alpha == pytest.approx(60, abs=5)
    assert beta == pytest.approx(60, abs=5)
    assert gamma == pytest.approx(60, abs=5)


def test_relax_calc_perturb_seed(Li2O: Structure, matpes_calculator: PESCalculator) -> None:
    def perturbed(**kwargs: Any) -> Structure:
        relax_calc = RelaxCalc(matpes_calculator, relax_atoms=False, relax_cell=False, perturb_distance=0.1, **kwargs)
        return relax_calc.calc(Li2O)["final_structure"]

    seeded = perturbed(perturb_seed=1)
    assert np.allclose(seeded.cart_coords, perturbed(perturb_seed=1).cart_coords, atol=1e-8)
    assert not np.allclose(seeded.cart_coords, perturbed(perturb_seed=2).cart_coords, atol=1e-4)

    expected = Li2O.copy().perturb(distance=0.1, min_distance=0.0, seed=1)
    assert np.allclose(seeded.cart_coords, expected.cart_coords, atol=1e-6)
    disp = np.array([site.distance(ref) for site, ref in zip(seeded, Li2O, strict=True)])
    assert disp.max() <= 0.1 + 1e-6
    assert disp.min() < 0.1 - 1e-3

    fixed = perturbed(perturb_seed=1, perturb_min_distance=0.1)
    assert [site.distance(ref) for site, ref in zip(fixed, Li2O, strict=True)] == pytest.approx([0.1] * 3, abs=1e-6)


@pytest.mark.parametrize(
    ("fix_atoms", "fixed_indices"),
    [
        (True, [0, 1, 2]),
        ([0], [0]),
        (np.array([0, 1]), [0, 1]),
    ],
)
def test_relax_calc_fix_atoms(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    fix_atoms: bool | list[int],
    fixed_indices: list[int],
) -> None:
    structure = Li2O.copy()
    structure.perturb(distance=0.1)

    relax_calc = RelaxCalc(
        matpes_calculator,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=False,
        fix_atoms=fix_atoms,
        fmax=0.1,
        max_steps=300,
    )
    result = relax_calc.calc(structure)
    final_struct: Structure = result["final_structure"]

    disp = np.linalg.norm(final_struct.cart_coords - structure.cart_coords, axis=1)

    for i in fixed_indices:
        assert disp[i] == pytest.approx(0.0, abs=1e-4)


def test_relax_calc_cell_only(Li2O: Structure, matpes_calculator: PESCalculator) -> None:
    """relax_atoms=False with relax_cell=True relaxes the cell at fixed fractional coordinates."""
    structure = Li2O.copy()
    structure.perturb(distance=0.05, seed=0)
    structure.scale_lattice(Li2O.volume * 1.1)

    result = RelaxCalc(matpes_calculator, relax_atoms=False, relax_cell=True, fmax=0.01).calc(structure)
    final_struct: Structure = result["final_structure"]

    assert result["volume"] < 0.95 * structure.volume
    frac_diff = final_struct.frac_coords - structure.frac_coords
    assert np.abs(frac_diff - np.round(frac_diff)).max() < 1e-6
    # Residual stress is small after the cell relaxation (eV/A^3; 0.01 eV/A^3 ~ 1.6 GPa).
    assert np.abs(result["stress"]).max() < 0.01


def test_relax_calc_fix_symmetry(
    matpes_calculator: PESCalculator,
) -> None:
    # Use a fresh structure rather than the session-scoped Li2O fixture, since
    # other tests may have mutated it in-place.
    from pymatgen.util.testing import PymatgenTest

    reference = PymatgenTest.get_structure("Li2O")
    perturbed = reference.copy()
    perturbed.perturb(distance=0.1)

    symprec = 0.2
    spg_ref = SpacegroupAnalyzer(reference, symprec=symprec).get_space_group_number()

    relax_calc = RelaxCalc(
        matpes_calculator,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        fix_symmetry=True,
        symprec=symprec,
        fmax=0.1,
        max_steps=300,
    )
    result = relax_calc.calc(perturbed)
    final_struct: Structure = result["final_structure"]

    spg_final = SpacegroupAnalyzer(final_struct, symprec=symprec).get_space_group_number()

    assert spg_final == spg_ref


def test_relax_calc_convergence_keys(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
) -> None:
    # Converged run: ample steps, default fmax.
    converged = RelaxCalc(
        matpes_calculator,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        fmax=0.1,
        max_steps=300,
    ).calc(Li2O)

    assert "max_force" in converged
    assert "is_converged" in converged
    assert converged["_units"]["max_force"] == "eV/A"
    expected_max_force = float(np.linalg.norm(converged["forces"], axis=1).max())
    assert converged["max_force"] == pytest.approx(expected_max_force)
    assert converged["is_converged"] is True
    assert converged["max_force"] <= 0.1

    # Non-converged run: one step, tight fmax.
    not_converged = RelaxCalc(
        matpes_calculator,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        fmax=1e-8,
        max_steps=1,
    ).calc(Li2O)

    assert not_converged["is_converged"] is False
    assert not_converged["max_force"] > 1e-8


@pytest.mark.parametrize("fix_atoms", [False, True])
def test_relax_calc_is_converged_includes_stress(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
    fix_atoms: bool,
) -> None:
    """A cell relaxation stopped early with ~zero forces but a large stress is not converged."""
    # Atoms sit on high-symmetry sites, so the forces stay ~0 while the expanded cell carries several GPa of stress.
    expanded = Li2O.copy()
    expanded.scale_lattice(1.1 * Li2O.volume)
    kwargs = {"relax_atoms": True, "relax_cell": True, "fmax": 0.1, "fix_atoms": fix_atoms}

    stopped = RelaxCalc(matpes_calculator, max_steps=3, **kwargs).calc(expanded)
    assert stopped["max_force"] <= 0.1  # the old force-only criterion reported this as converged
    assert np.abs(stopped["stress"]).max() * eVA3ToGPa > 1
    assert stopped["is_converged"] is False

    relaxed = RelaxCalc(matpes_calculator, max_steps=500, **kwargs).calc(expanded)
    assert relaxed["is_converged"] is True
    assert relaxed["volume"] < stopped["volume"]


def test_relax_calc_is_converged_static_fallback(Li2O: Structure, matpes_calculator: PESCalculator) -> None:
    """Without an optimizer run, is_converged falls back to the force criterion."""
    result = RelaxCalc(matpes_calculator, relax_atoms=False, relax_cell=False, fmax=0.1).calc(Li2O)
    assert result["is_converged"] is (result["max_force"] <= 0.1)


def test_relax_calc_many(
    Li2O: Structure,
    matpes_calculator: PESCalculator,
) -> None:
    relax_calc = RelaxCalc(
        matpes_calculator,
        fmax=0.1,
        optimizer="FIRE",
        relax_atoms=True,
        relax_cell=True,
        cell_filter=FrechetCellFilter,
    )
    results = list(relax_calc.calc_many([Li2O] * 2))

    assert len(results) == 2
    assert results[0] is not None
    assert results[1] is not None
    assert results[-1]["a"] == pytest.approx(3.291072, rel=1e-1)
