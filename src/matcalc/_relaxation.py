"""Relaxation properties."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.constraints import FixAtoms, FixSymmetry
from ase.filters import FrechetCellFilter

from ._base import PropCalc
from .backend import run_pes_calc
from .utils import to_ase_atoms, to_pmg_structure

if TYPE_CHECKING:
    from typing import Any

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from ase.filters import Filter
    from ase.optimize.optimize import Optimizer
    from pymatgen.core import Structure


class RelaxCalc(PropCalc):
    """
    A class to perform structural relaxation calculations using ASE (Atomic Simulation Environment).

    This class facilitates structural relaxation by integrating with ASE tools for
    optimized geometry and/or cell parameters. It enables convergence on forces, stress,
    and total energy, offering customization for relaxation parameters and further
    enabling properties to be extracted from the relaxed structure.

    Attributes:
        calculator: ASE calculator or universal model name.
        optimizer: ASE optimizer name or class.
        max_steps: Maximum optimization steps.
        traj_file: Optional ASE trajectory path.
        interval: Trajectory write interval (steps).
        fmax: Force convergence threshold (eV/Å).
        relax_atoms: Relax atomic positions.
        relax_cell: Relax unit cell (via ``cell_filter``).
        cell_filter: Cell filter class when ``relax_cell`` is True.
        cell_filter_kwargs: Kwargs for ``cell_filter``.
        perturb_distance: Random displacement before relax, or None.
        perturb_min_distance: Lower bound of the random displacement magnitude.
        perturb_seed: Seed of the random displacements, or None.
        fix_symmetry: Apply ``FixSymmetry`` when True.
        fix_atoms: Fix all atoms, or list of indices to fix.
        symprec: Symmetry tolerance for ``FixSymmetry``.
    """

    def __init__(
        self,
        calculator: Calculator | str,
        *,
        optimizer: Optimizer | str = "FIRE",
        max_steps: int = 500,
        traj_file: str | None = None,
        interval: int = 1,
        fmax: float = 1e-3,
        relax_atoms: bool = True,
        relax_cell: bool = True,
        cell_filter: Filter = FrechetCellFilter,  # type: ignore[assignment]
        cell_filter_kwargs: dict | None = None,
        perturb_distance: float | None = None,
        perturb_min_distance: float | None = 0.0,
        perturb_seed: int | None = None,
        fix_symmetry: bool = False,
        fix_atoms: bool | list[int] = False,
        symprec: float = 1e-3,
    ) -> None:
        """
        Args:
            calculator: ASE calculator or universal model name string.
            optimizer: ASE optimizer name or class.
            max_steps: Maximum relaxation steps.
            traj_file: Optional trajectory output path.
            interval: Steps between trajectory writes.
            fmax: Force convergence criterion (eV/Å).
            relax_atoms: Relax atomic positions.
            relax_cell: Relax cell with ``cell_filter``. With ``relax_atoms=False``, the cell is relaxed at fixed
                fractional coordinates (all atoms carry a ``FixAtoms`` constraint, so the reported ``forces`` and
                ``max_force`` are zero).
            cell_filter: Cell filter class (default ``FrechetCellFilter``).
            cell_filter_kwargs: Kwargs for the cell filter.
            perturb_distance: Random displacement (Å) before relax, or None.
            perturb_min_distance: Lower bound (Å) of the displacement magnitude, which is drawn uniformly from
                [``perturb_min_distance``, ``perturb_distance``] for each site. None displaces every site by exactly
                ``perturb_distance``.
            perturb_seed: Seed of the random number generator of the displacements. None (default) gives a
                different perturbation on every call.
            fix_symmetry: Constrain symmetry when True.
            fix_atoms: Fix all atoms if True, or indices to fix.
            symprec: Symmetry precision for ``FixSymmetry``.
        """
        self.calculator = calculator  # type: ignore[assignment]

        self.optimizer = optimizer
        self.fmax = fmax
        self.interval = interval
        self.max_steps = max_steps
        self.traj_file = traj_file
        self.relax_cell = relax_cell
        self.relax_atoms = relax_atoms
        self.cell_filter = cell_filter
        self.cell_filter_kwargs = cell_filter_kwargs
        self.perturb_distance = perturb_distance
        self.perturb_min_distance = perturb_min_distance
        self.perturb_seed = perturb_seed
        self.fix_symmetry = fix_symmetry
        self.fix_atoms = fix_atoms
        self.symprec = symprec

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict:
        """
        Args:
            structure: Pymatgen structure, ASE atoms, or dict with structure keys.

        Returns:
            Dict with ``final_structure``, ``energy`` (eV), ``forces`` (eV/A),
            ``stress`` (eV/A^3), ``max_force`` (eV/A, max per-atom force
            magnitude), ``is_converged`` (see below), lattice parameters
            ``a``, ``b``, ``c`` (A), angles ``alpha``, ``beta``, ``gamma``
            (degrees), ``volume`` (A^3), and ``_units`` mapping each numeric
            output to its unit string.

            ``is_converged`` is the optimizer's verdict when a relaxation was
            run, so with ``relax_cell=True`` it also requires the cell (stress)
            to be converged; a cell relaxation that hits ``max_steps`` with
            small atomic forces but a large residual stress is reported as not
            converged. When no optimizer runs (static calculation), it falls
            back to ``max_force <= fmax``.
        """
        result = super().calc(structure)

        structure_in: Structure | Atoms = result["final_structure"]

        if self.perturb_distance is not None:
            # Copy first: ``Structure.perturb`` mutates in place, which would clobber a
            # caller-owned (e.g. session-scoped) Structure passed in by reference.
            structure_in = (
                to_pmg_structure(structure_in)
                .copy()
                .perturb(distance=self.perturb_distance, min_distance=self.perturb_min_distance, seed=self.perturb_seed)
            )

        atoms = to_ase_atoms(structure_in)
        # The backend only runs an optimizer (and hence the cell filter) when relax_atoms is True, so a cell-only
        # relaxation is run as a full relaxation with every atom fixed (fractional coordinates follow the cell).
        cell_only = self.relax_cell and not self.relax_atoms
        fix_atoms = self.fix_atoms
        if isinstance(fix_atoms, bool):
            fixed = list(range(len(atoms))) if fix_atoms else []
        else:  # sequence of indices (list, tuple or numpy array)
            fixed = [int(i) for i in fix_atoms]
        if cell_only:
            fixed = list(range(len(atoms)))
        constraints: list[Any] = []
        if fixed:
            constraints.append(FixAtoms(indices=fixed))

        if self.fix_symmetry:
            constraints.append(FixSymmetry(atoms, symprec=self.symprec))

        if constraints:
            atoms.set_constraint(constraints)

        r = run_pes_calc(
            atoms,
            self.calculator,
            relax_atoms=self.relax_atoms or cell_only,
            relax_cell=self.relax_cell,
            optimizer=self.optimizer,
            max_steps=self.max_steps,
            traj_file=self.traj_file,
            interval=self.interval,
            fmax=self.fmax,
            cell_filter=self.cell_filter,
            cell_filter_kwargs=self.cell_filter_kwargs,
        )

        lattice = r.structure.lattice
        max_force = float(np.linalg.norm(r.forces, axis=1).max())
        # The optimizer's verdict covers the cell DOF (stress) and constraints; forces alone do not, e.g. a cell
        # relaxation with fixed atoms has zero forces regardless of the residual stress.
        is_converged = r.converged if r.converged is not None else max_force <= self.fmax
        result.update(
            {
                "final_structure": r.structure,
                "energy": r.potential_energy,
                "forces": r.forces,
                "stress": r.stress,
                "max_force": max_force,
                "is_converged": is_converged,
                "a": lattice.a,
                "b": lattice.b,
                "c": lattice.c,
                "alpha": lattice.alpha,
                "beta": lattice.beta,
                "gamma": lattice.gamma,
                "volume": lattice.volume,
                "_units": self._merge_units(
                    result,
                    {
                        "energy": "eV",
                        "forces": "eV/A",
                        "stress": "eV/A^3",
                        "max_force": "eV/A",
                        "a": "A",
                        "b": "A",
                        "c": "A",
                        "alpha": "degree",
                        "beta": "degree",
                        "gamma": "degree",
                        "volume": "A^3",
                    },
                ),
            }
        )

        return result
