"""Tests for OrderCalc class."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pymatgen.core import Composition, Lattice, Structure

from matcalc import OrderCalc, _order

if TYPE_CHECKING:
    from matgl.ext.ase import PESCalculator


@pytest.fixture(scope="module")
def disordered_CuAu() -> Structure:
    """Disordered Cu0.5Au0.5 fcc supercell (8 sites)."""
    base = Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.7), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]])
    return base * (2, 1, 1)


def test_order_calc(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """Random ordering + Monte Carlo produces a fully ordered, composition-conserving structure."""
    order_calc = OrderCalc(matpes_calculator, nsteps=10, temperature=1000.0, seed=42)
    result = order_calc.calc(disordered_CuAu)

    final = result["final_structure"]
    assert final.is_ordered
    # Composition is conserved through swaps.
    assert final.composition.reduced_formula == disordered_CuAu.composition.reduced_formula
    assert len(final) == len(disordered_CuAu)

    assert isinstance(result["energy"], float)
    assert len(result["energies"]) == 11  # nsteps + 1
    assert result["energy"] == min(result["energies"])  # final_structure is the best ordering found
    assert 0.0 <= result["acceptance_ratio"] <= 1.0
    assert result["_units"]["energy"] == "eV"
    # Defaults return a single lowest structure aligned with final_structure / energy.
    assert result["lowest_energies"] == [result["energy"]]
    assert result["lowest_structures"][0] == final


def test_order_calc_deterministic(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """Same seed gives identical results."""
    res1 = OrderCalc(matpes_calculator, nsteps=8, seed=7).calc(disordered_CuAu)
    res2 = OrderCalc(matpes_calculator, nsteps=8, seed=7).calc(disordered_CuAu)
    assert res1["energies"] == res2["energies"]


def test_order_calc_vacancies(matpes_calculator: PESCalculator) -> None:
    """Partial occupancy below 1 is ordered with vacancies (sites removed)."""
    disordered = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.2), [{"Cu": 0.75}], [[0, 0, 0]])
    result = OrderCalc(matpes_calculator, nsteps=5, seed=1).calc(disordered)
    final = result["final_structure"]
    assert final.is_ordered
    assert len(final) == 3  # 4 fcc sites, 25% vacancies -> 3 Cu


def test_order_calc_already_ordered(Si: Structure, matpes_calculator: PESCalculator) -> None:
    """An already-ordered structure raises."""
    with pytest.raises(ValueError, match="already ordered"):
        OrderCalc(matpes_calculator, nsteps=5).calc(Si)


def test_order_calc_n_lowest(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """``n_lowest`` returns that many distinct orderings, sorted ascending in energy."""
    result = OrderCalc(matpes_calculator, nsteps=20, seed=42, n_lowest=3).calc(disordered_CuAu)

    energies = result["lowest_energies"]
    structures = result["lowest_structures"]
    assert len(structures) == len(energies) <= 3
    assert energies == sorted(energies)  # ascending
    assert result["energy"] == energies[0]
    assert result["final_structure"] == structures[0]
    # Distinct orderings (no duplicated configurations).
    assert len({tuple(site.species_string for site in s) for s in structures}) == len(structures)
    assert all(s.is_ordered for s in structures)
    assert result["_units"]["lowest_energies"] == "eV"


def test_order_calc_early_stopping(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """``patience`` stops a chain once the best energy stops improving."""
    nsteps = 200
    result = OrderCalc(matpes_calculator, nsteps=nsteps, seed=42, patience=3).calc(disordered_CuAu)
    # Stopped before exhausting nsteps (trajectory is shorter than nsteps + 1).
    assert len(result["energies"]) < nsteps + 1
    assert result["final_structure"].is_ordered


def test_order_calc_parallel_init(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """Multiple initializations are reproducible and never worse than a single chain."""
    multi = OrderCalc(matpes_calculator, nsteps=15, seed=7, n_init=4, n_jobs=1, n_lowest=2)
    res1 = multi.calc(disordered_CuAu)
    res2 = multi.calc(disordered_CuAu)
    assert res1["lowest_energies"] == res2["lowest_energies"]  # deterministic

    single = OrderCalc(matpes_calculator, nsteps=15, seed=7, n_init=1).calc(disordered_CuAu)
    # Four restarts explore at least as well as one (chains include the n_init=1 seed).
    assert res1["energy"] <= single["energy"] + 1e-9


def test_order_calc_negative_temperature(matpes_calculator: PESCalculator) -> None:
    """Negative temperature is rejected at construction."""
    with pytest.raises(ValueError, match="non-negative"):
        OrderCalc(matpes_calculator, temperature=-1.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_init": 0}, "n_init"),
        ({"n_lowest": 0}, "n_lowest"),
        ({"patience": 0}, "patience"),
    ],
)
def test_order_calc_invalid_args(matpes_calculator: PESCalculator, kwargs: dict, match: str) -> None:
    """Out-of-range constructor arguments are rejected."""
    with pytest.raises(ValueError, match=match):
        OrderCalc(matpes_calculator, **kwargs)


def test_order_calc_incommensurate_occupancy(matpes_calculator: PESCalculator) -> None:
    """Occupancy that doesn't map to an integer atom count raises ValueError."""
    incommensurate = Structure(
        Lattice.cubic(4.0),
        [{"Cu": 1 / 3}, {"Cu": 1 / 3}],
        [[0, 0, 0], [0.5, 0.5, 0]],
    )
    with pytest.raises(ValueError, match="not commensurate with an integer"):
        OrderCalc(matpes_calculator, nsteps=1).calc(incommensurate)


def test_order_calc_single_species_no_swap(matpes_calculator: PESCalculator) -> None:
    """All disordered sites holding a single species (no swappable pairs) raises ValueError."""
    # Cu 0.99999 on 2 sites: total = 1.99998, rounds to 2 (within tol).
    # Both tokens are Cu -> no distinct partner exists for any swap.
    single_species = Structure(
        Lattice.cubic(4.0),
        [{"Cu": 0.99999}, {"Cu": 0.99999}],
        [[0, 0, 0], [0.5, 0.5, 0]],
    )
    with pytest.raises(ValueError, match="only one species"):
        OrderCalc(matpes_calculator, nsteps=1).calc(single_species)


def test_order_calc_sublattices(matpes_calculator: PESCalculator) -> None:
    """Species stay on their own sublattice: Li/vacancy and Ni/Mn on different rocksalt sites."""
    disordered = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.2), [{"Li": 0.5}, {"Ni": 0.5, "Mn": 0.5}], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    result = OrderCalc(matpes_calculator, nsteps=10, seed=0, n_lowest=3).calc(disordered)

    for structure in result["lowest_structures"]:
        assert structure.composition == Composition("Li2Ni2Mn2")
        for site in structure:
            # The rocksalt sites at (0, 0, 0) and (1/2, 1/2, 1/2) differ in the parity of 2 * sum(frac_coords).
            on_li_sublattice = round(2 * site.frac_coords.sum()) % 2 == 0
            assert on_li_sublattice == (site.specie.symbol == "Li")


def test_order_calc_reuses_energies(
    disordered_CuAu: Structure, matpes_calculator: PESCalculator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orderings proposed again are not re-evaluated, and the chain is unchanged."""
    reference = OrderCalc(matpes_calculator, nsteps=30, seed=3).calc(disordered_CuAu)

    n_calls = 0
    run_pes_calc = _order.run_pes_calc

    def counting_run_pes_calc(*args: Any, **kwargs: Any) -> Any:
        nonlocal n_calls
        n_calls += 1
        return run_pes_calc(*args, **kwargs)

    monkeypatch.setattr(_order, "run_pes_calc", counting_run_pes_calc)
    result = OrderCalc(matpes_calculator, nsteps=30, seed=3).calc(disordered_CuAu)
    # An 8-site Cu4Au4 cell has only 70 orderings, so 30 proposals revisit several of them.
    assert n_calls < 31
    assert result["energies"] == reference["energies"]


def test_order_calc_relax_structure(disordered_CuAu: Structure, matpes_calculator: PESCalculator) -> None:
    """relax_structure=True relaxes the best ordering before returning."""
    result = OrderCalc(
        matpes_calculator, nsteps=5, seed=42, relax_structure=True, relax_calc_kwargs={"fmax": 0.1}
    ).calc(disordered_CuAu)
    assert result["final_structure"].is_ordered
    assert result.get("is_converged") is True
