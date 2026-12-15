"""Tests for Phonon3Calc class"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("phono3py")

from matcalc import Phonon3Calc

if TYPE_CHECKING:
    from pathlib import Path

    from matgl.ext.ase import PESCalculator
    from pymatgen.core import Structure


@pytest.mark.parametrize(
    ("phonon3_file", "write_kappa", "batch_size"),
    [("", False, 1), ("ph3.yaml", True, 8)],
)
def test_phonon3_calc(
    Si: Structure,
    matpes_calculator: PESCalculator,
    tmp_path: Path,
    phonon3_file: str,
    *,
    write_kappa: bool,
    batch_size: int,
) -> None:
    """Tests for Phonon3Calc class, with the displaced supercells evaluated one at a time and batched."""
    # Note: fmax is set relatively high for testing purposes only.

    # Change directory to tmp_path to ensure that generated files are created there.
    write_phonon3_path = tmp_path / phonon3_file if phonon3_file else False
    mesh_numbers = (10, 10, 10)

    phonon3_calc = Phonon3Calc(
        calculator=matpes_calculator,
        fc2_supercell=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        fc3_supercell=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        fmax=0.1,
        t_step=50,
        t_max=1000,
        mesh_numbers=mesh_numbers,
        disp_kwargs={"distance": 0.03},
        thermal_conductivity_kwargs={"is_isotope": True},
        write_phonon3=write_phonon3_path,
        write_kappa=write_kappa,
        batch_size=batch_size,
    )

    result = phonon3_calc.calc(Si)
    ind = result["temperatures"].tolist().index(300)
    assert result["thermal_conductivity"][ind] == pytest.approx(88.87, rel=1e-1)
    assert result["_units"]["thermal_conductivity"] == "W/(m*K)"
    assert result["_units"]["temperatures"] == "K"

    if write_phonon3_path:
        assert os.path.isfile(str(write_phonon3_path))
    else:
        assert not os.path.isfile(str(write_phonon3_path))

    if write_kappa:
        assert os.path.isfile(f"kappa-m{''.join(map(str, mesh_numbers))}.hdf5")
    else:
        assert not os.path.isfile(f"kappa-m{''.join(map(str, mesh_numbers))}.hdf5")


def test_phonon3_calc_atoms(
    Si_atoms: Structure,
    matpes_calculator: PESCalculator,
) -> None:
    """Tests for Phonon3Calc class"""
    mesh_numbers = (10, 10, 10)

    phonon3_calc = Phonon3Calc(
        calculator=matpes_calculator,
        fc2_supercell=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        fc3_supercell=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        fmax=0.1,
        t_step=50,
        t_max=1000,
        mesh_numbers=mesh_numbers,
        disp_kwargs={"distance": 0.03},
        thermal_conductivity_kwargs={"is_isotope": True},
    )

    result = phonon3_calc.calc(Si_atoms)
    ind = result["temperatures"].tolist().index(300)
    assert result["thermal_conductivity"][ind] == pytest.approx(88.87, rel=1e-1)


def test_phonon3_calc_invalid_batch_size(matpes_calculator: PESCalculator) -> None:
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        Phonon3Calc(calculator=matpes_calculator, batch_size=0)


def test_phonon3_calc_structure_settings(Si: Structure, matpes_calculator: PESCalculator) -> None:
    """Supercells and q-point mesh given with the structure are used when the calculator has none."""
    settings = {
        "fc2_supercell": ((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        "fc3_supercell": ((1, 0, 0), (0, 1, 0), (0, 0, 2)),
        "mesh_numbers": (5, 5, 5),
    }
    phonon3_calc = Phonon3Calc(
        calculator=matpes_calculator,
        fc2_supercell=None,
        fc3_supercell=None,
        mesh_numbers=None,
        relax_structure=False,
        t_min=300,
        t_max=300,
    )
    phonon3 = phonon3_calc.calc({"structure": Si} | settings)["phonon3"]
    assert phonon3.phonon_supercell_matrix.tolist() == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert phonon3.supercell_matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    assert phonon3.mesh_numbers.tolist() == [5, 5, 5]

    # Values given at initialization are used over those given with the structure.
    phonon3_calc = Phonon3Calc(
        calculator=matpes_calculator,
        fc2_supercell=((2, 0, 0), (0, 2, 0), (0, 0, 1)),
        fc3_supercell=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        mesh_numbers=(6, 6, 6),
        relax_structure=False,
        t_min=300,
        t_max=300,
    )
    phonon3 = phonon3_calc.calc({"structure": Si} | settings)["phonon3"]
    assert phonon3.phonon_supercell_matrix.tolist() == [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
    assert phonon3.supercell_matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert phonon3.mesh_numbers.tolist() == [6, 6, 6]


def test_phonon3_calc_wte(Si: Structure, matpes_calculator: PESCalculator) -> None:
    """transport_type="WTE" adds the coherence term."""
    phonon3_calc = Phonon3Calc(
        calculator=matpes_calculator,
        relax_structure=False,
        mesh_numbers=(5, 5, 5),
        t_min=300,
        t_max=300,
        thermal_conductivity_kwargs={"transport_type": "WTE"},
    )
    kappa = phonon3_calc.calc(Si)["phonon3"].thermal_conductivity
    assert kappa.kappa_inter[0, 0, 0] > 0
