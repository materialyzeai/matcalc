"""Calculator for phonon properties."""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import phonopy
from ase.neighborlist import NeighborList
from ase.units import kB
from phonopy.file_IO import write_FORCE_CONSTANTS as write_force_constants
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure

from ._base import PropCalc
from .backend import calc_forces
from .utils import to_ase_atoms, to_pmg_structure

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Literal

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from numpy.typing import ArrayLike
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


@dataclass
class PhononSetup:
    """A phonon calculation up to the force evaluation, from :meth:`PhononCalc.prepare`.

    Attributes:
        result: Result dict so far (input normalization and any relaxation).
        structure: Structure whose phonons are computed (relaxed if ``relax_structure``).
        phonon: Phonopy object with the displacements generated.
        disp_supercells: Displaced supercells whose forces :meth:`PhononCalc.finalize` needs, in phonopy order.
    """

    result: dict[str, Any]
    structure: Structure
    phonon: phonopy.Phonopy
    disp_supercells: list[Structure]


class PhononCalc(PropCalc):
    """
    A class for phonon and thermal property calculations using phonopy.

    The `PhononCalc` class extends the `PropCalc` class to provide
    functionalities for calculating phonon properties and thermal properties
    of a given structure using the phonopy library. It includes options for
    structural relaxation before phonon property determination, as well as
    methods to export calculated properties to various output files for
    further analysis or visualization.

    Attributes:
        calculator: ASE calculator or universal model name.
        atom_disp: Finite-difference displacement for force constants (Å).
        min_length: Minimum supercell dimension (Å); used if ``supercell_matrix`` is None.
        supercell_matrix: Explicit supercell; overrides ``min_length`` when set.
        t_step, t_max, t_min: Thermal property temperature grid (K).
        fmax: Relaxation force tolerance when ``relax_structure`` is used.
        max_steps: Max relaxation steps.
        optimizer: ASE optimizer name for pre-phonon relaxation.
        relax_structure: Relax structure before phonopy.
        relax_calc_kwargs: Optional kwargs for ``RelaxCalc``.
        imaginary_freq_tol: Frequencies below this (THz) count as imaginary.
        on_imaginary_modes: ``"warn"`` or ``"error"`` on imaginary modes.
        fix_imaginary_attempts: Rattle/retry cycles to fix imaginary modes.
        rattle_method: ``"random"``, ``"mc"`` or ``"phonon"`` rattle used to fix imaginary modes.
        rattle_stdev: Rattle amplitude (Å).
        rattle_temperature: Temperature (K) for thermal phonon rattle amplitudes, or None.
        seed: Seed for the rattle random number generator (default 42 is reproducible; None for nondeterministic).
        symprec: symmetry precision used for spglib symmetry finding.
        mesh: q-point mesh (three integers or a length in Å), or None for the phonopy default.
        is_gamma_center: Whether a mesh given as three integers is Gamma-centred.
        write_force_constants: Output path for force constants (or False).
        write_band_structure: Band structure YAML path (or False).
        write_total_dos: Total DOS path (or False).
        write_phonon: Phonopy save path (e.g. ``phonon.yaml``) or False.
        batch_size: Displaced supercells per forward pass of the model.
    """

    def __init__(
        self,
        calculator: Calculator | str,
        *,
        atom_disp: float = 0.015,
        min_length: float | None = 20.0,
        supercell_matrix: ArrayLike | None = None,
        t_step: float = 10,
        t_max: float = 1000,
        t_min: float = 0,
        fmax: float = 1e-4,
        max_steps: int = 5000,
        optimizer: str = "FIRE",
        relax_structure: bool = True,
        relax_calc_kwargs: dict | None = None,
        imaginary_freq_tol: float = -0.01,
        on_imaginary_modes: Literal["error", "warn"] = "warn",
        fix_imaginary_attempts: int = 0,
        rattle_method: Literal["random", "mc", "phonon"] = "random",
        rattle_stdev: float = 0.01,
        rattle_temperature: float | None = None,
        seed: int | None = 42,
        symprec: float = 1e-5,
        mesh: Sequence[int] | float | None = None,
        is_gamma_center: bool = False,
        write_force_constants: bool | str | Path = False,
        write_band_structure: bool | str | Path = False,
        write_total_dos: bool | str | Path = False,
        write_phonon: bool | str | Path = True,
        batch_size: int = 1,
    ) -> None:
        """
        Args:
            calculator: ASE calculator or universal model name string.
            atom_disp: Displacement for phonopy finite differences.
            min_length: Minimum supercell size along each lattice direction (Å).
            supercell_matrix: Integer supercell matrix; if None, derived from ``min_length``.
            t_step: Temperature step for thermal properties (K).
            t_max: Maximum temperature (K).
            t_min: Minimum temperature (K).
            fmax: Relaxation force tolerance (eV/Å). Default 1e-4 (previously 1e-5): 1e-5 is
                at the float32 force noise floor of foundation potentials (relaxations end at max|F| ~ 5e-6 to
                1e-5 eV/Å) and costs 1.5-2.4x more steps for no measurable change in the thermal properties. Pass
                ``fmax=1e-5`` to restore the old behavior.
            max_steps: Maximum relaxation steps before phonopy.
            optimizer: Optimizer for pre-phonon relaxation.
            relax_structure: Whether to relax before building phonopy.
            relax_calc_kwargs: Optional kwargs for ``RelaxCalc``.
            imaginary_freq_tol: Threshold (THz) for classifying imaginary modes.
            on_imaginary_modes: ``"warn"`` or ``"error"`` when imaginary modes exist.
            fix_imaginary_attempts: Rattle/relax/phonon retries; 0 disables.
            rattle_method: Rattle used by the retries. ``"random"`` draws Gaussian displacements;
                ``"mc"`` uses MC rattle, which rejects moves that bring atoms closer than 0.8 times
                the shortest interatomic distance. ``"phonon"`` superimposes the Gamma-point normal modes of the
                input cell with amplitudes proportional to 1/|omega|.
            rattle_stdev: Standard deviation (Å) of the rattle displacements per Cartesian component.
                For ``"mc"``, the displacements are approximately this size (smaller when moves are rejected).
                For ``"phonon"``, the RMS of the displacements per Cartesian component (unused when
                ``rattle_temperature`` is set).
            rattle_temperature: If set, the phonon rattle uses classical thermal amplitudes at this
                temperature (K) instead of ``rattle_stdev``. Only used with ``rattle_method="phonon"``.
            seed: Seed for the rattle random number generator (default 42 is reproducible; None for nondeterministic).
            symprec: symmetry precision used for spglib symmetry finding.
            mesh: q-point mesh for the frequencies and thermal properties, passed to phonopy ``run_mesh``: three
                integers, or a length (Å) from which phonopy derives the mesh. None uses the phonopy default
                (a length of 100 Å).
            is_gamma_center: Whether a mesh given as three integers is Gamma-centred. If False, even meshes are
                shifted by half a grid spacing. A mesh given as a length is always Gamma-centred.
            write_force_constants: Path to write FCs, True for default name, or False.
            write_band_structure: Path, True for default YAML, or False.
            write_total_dos: Path, True for default DOS file, or False.
            write_phonon: Path, True for default ``phonon.yaml``, or False.
            batch_size: Number of displaced supercells evaluated per forward pass of the model. Values above 1
                batch the supercells for MatGL potentials on the ASE backend, which mainly speeds up GPU runs on
                small cells; other calculators and the LAMMPS backend evaluate them one at a time. See
                :func:`matcalc.backend.calc_forces`.
        """
        self.calculator = calculator  # type: ignore[assignment]
        self.atom_disp = atom_disp
        self.min_length = min_length
        self.supercell_matrix = supercell_matrix
        self.t_step = t_step
        self.t_max = t_max
        self.t_min = t_min
        self.fmax = fmax
        self.max_steps = max_steps
        self.optimizer = optimizer
        self.relax_structure = relax_structure
        self.relax_calc_kwargs = relax_calc_kwargs
        self.imaginary_freq_tol = imaginary_freq_tol
        self.on_imaginary_modes = on_imaginary_modes
        self.fix_imaginary_attempts = fix_imaginary_attempts
        self.rattle_method = rattle_method
        self.rattle_stdev = rattle_stdev
        self.rattle_temperature = rattle_temperature
        self.seed = seed
        self.symprec = symprec
        self.mesh = mesh
        self.is_gamma_center = is_gamma_center
        self.write_force_constants = write_force_constants
        self.write_band_structure = write_band_structure
        self.write_total_dos = write_total_dos
        self.write_phonon = write_phonon
        self.batch_size = batch_size

        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
        if supercell_matrix is None and min_length is None:
            raise ValueError("min_length must be set when supercell_matrix is None.")
        if rattle_method not in ("random", "mc", "phonon"):
            raise ValueError(f"rattle_method must be 'random', 'mc' or 'phonon', got {rattle_method!r}.")
        if rattle_temperature is not None and rattle_method != "phonon":
            raise ValueError("rattle_temperature is only used with rattle_method='phonon'.")

        # Set default paths for output files.
        for key, val, default_path in (
            ("write_force_constants", self.write_force_constants, "force_constants"),
            ("write_band_structure", self.write_band_structure, "band_structure.yaml"),
            ("write_total_dos", self.write_total_dos, "total_dos.dat"),
            ("write_phonon", self.write_phonon, "phonon.yaml"),
        ):
            setattr(self, key, str({True: default_path, False: ""}.get(val, val)))  # type: ignore[arg-type]

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict:
        """Compute phonons and thermal properties with phonopy.

        Args:
            structure: Pymatgen structure, ASE atoms, or dict with structure keys. A dict may also hold
                ``supercell_matrix`` and ``mesh`` for this structure, which are used when the calculator was
                initialized with None for them.

        Returns:
            Dict with ``phonon`` (``phonopy.Phonopy``), ``thermal_properties`` (phonopy thermal
            dict: ``temperatures`` in K, ``free_energy`` in kJ/mol, ``entropy`` in J/(K*mol),
            ``heat_capacity`` in J/(K*mol)), ``frequencies`` in THz, ``disp_supercells``, plus
            any relaxation fields merged in. ``_units`` maps each numeric output to its unit
            string.
        """
        return self.finalize(self.prepare(structure))

    def prepare(self, structure: Structure | Atoms | dict[str, Any]) -> PhononSetup:
        """Relax the structure (if ``relax_structure``) and generate the displaced supercells, without forces.

        Together with :meth:`finalize`, this splits :meth:`calc` around the force evaluation, so that the displaced
        supercells of several phonon calculations can be evaluated together (as ``QHACalc`` does across volumes).

        Args:
            structure: Pymatgen structure, ASE atoms, or dict with structure keys, optionally with
                ``supercell_matrix`` and ``mesh`` as in :meth:`calc`.

        Returns:
            The calculation up to the force evaluation.
        """
        result = super().calc(structure)
        structure_in: Structure = to_pmg_structure(result["final_structure"])
        supercell_matrix = (
            self.supercell_matrix if self.supercell_matrix is not None else result.get("supercell_matrix")
        )

        if self.relax_structure:
            logger.info("Relaxing input structure before phonon calculation")
            result |= self._relax_structure(structure_in)
            structure_in = result["final_structure"]

        phonon, disp_supercells = self._build_phonopy(structure_in, supercell_matrix)
        return PhononSetup(result=result, structure=structure_in, phonon=phonon, disp_supercells=disp_supercells)

    def finalize(self, setup: PhononSetup, forces: Sequence[np.ndarray] | None = None) -> dict:
        """Complete a calculation from :meth:`prepare`: force constants, imaginary modes and thermal properties.

        Args:
            setup: Result of :meth:`prepare`.
            forces: Forces (eV/Å) on ``setup.disp_supercells``, in order, e.g. from a pooled evaluation. If None,
                they are computed here with :func:`matcalc.backend.calc_forces`.

        Returns:
            The result dict of :meth:`calc`.
        """
        result, structure_in, phonon, disp_supercells = (
            setup.result,
            setup.structure,
            setup.phonon,
            setup.disp_supercells,
        )
        supercell_matrix = (
            self.supercell_matrix if self.supercell_matrix is not None else result.get("supercell_matrix")
        )
        mesh = self.mesh if self.mesh is not None else result.get("mesh")
        if forces is None:
            forces = self._compute_forces(disp_supercells)
        frequencies = self._complete_phonopy(phonon, forces, mesh)

        if self.fix_imaginary_attempts > 0 and np.any(frequencies < self.imaginary_freq_tol):
            relax_result, phonon, frequencies, disp_supercells = self._resolve_imaginary_modes(
                structure_in, phonon, frequencies, disp_supercells, supercell_matrix, mesh
            )
            result |= relax_result
            structure_in = result["final_structure"]

        self._check_imaginary_modes(frequencies)

        phonon.run_thermal_properties(t_step=self.t_step, t_max=self.t_max, t_min=self.t_min)
        thermal_properties = phonon.thermal_properties
        if thermal_properties is None:
            raise RuntimeError("phonon.thermal_properties is None after run_thermal_properties")
        thermal_properties_dict = {
            "temperatures": thermal_properties.temperatures,
            "free_energy": thermal_properties.free_energy,
            "entropy": thermal_properties.entropy,
            "heat_capacity": thermal_properties.heat_capacity,
        }
        if self.write_force_constants:
            write_force_constants(phonon.force_constants, filename=self.write_force_constants)  # type: ignore[arg-type]
        if self.write_band_structure:
            phonon.auto_band_structure(write_yaml=True, filename=cast("str", self.write_band_structure))
        if self.write_total_dos:
            phonon.auto_total_dos(write_dat=True, filename=self.write_total_dos)
        if self.write_phonon:
            phonon.save(filename=self.write_phonon)  # type: ignore[arg-type]
        units_map = {
            **result.get("_units", {}),
            "thermal_properties.temperatures": "K",
            "thermal_properties.free_energy": "kJ/mol",
            "thermal_properties.entropy": "J/(K*mol)",
            "thermal_properties.heat_capacity": "J/(K*mol)",
            "frequencies": "THz",
        }
        return result | {
            "phonon": phonon,
            "thermal_properties": thermal_properties_dict,
            "frequencies": frequencies,
            "disp_supercells": disp_supercells,
            "_units": units_map,
        }

    def _run_phonopy(
        self, structure: Structure, supercell_matrix: ArrayLike | None, mesh: Sequence[int] | float | None
    ) -> tuple[phonopy.Phonopy, np.ndarray, list[Structure]]:
        """Build a Phonopy object, run force calculations, and return (phonon, frequencies, disp_supercells).

        Args:
            structure: Pymatgen structure.
            supercell_matrix: Supercell matrix, or None to derive it from ``min_length``.
            mesh: q-point mesh, or None for the phonopy default.

        Returns:
            Tuple of (phonon, frequencies, disp_supercells).
        """
        phonon, disp_supercells = self._build_phonopy(structure, supercell_matrix)
        frequencies = self._complete_phonopy(phonon, self._compute_forces(disp_supercells), mesh)
        return phonon, frequencies, disp_supercells

    def _compute_forces(self, disp_supercells: list[Structure]) -> list[np.ndarray]:
        """Forces on the displaced supercells, batched per ``batch_size``."""
        logger.info("Computing forces on %d displaced supercells", len(disp_supercells))
        return calc_forces(disp_supercells, self.calculator, batch_size=self.batch_size)

    def _build_phonopy(
        self, structure: Structure, supercell_matrix: ArrayLike | None
    ) -> tuple[phonopy.Phonopy, list[Structure]]:
        """Build a Phonopy object with displacements generated.

        Args:
            structure: Pymatgen structure.
            supercell_matrix: Supercell matrix, or None to derive it from ``min_length``.

        Returns:
            Tuple of (phonon, disp_supercells).
        """
        cell = get_phonopy_structure(structure)
        if supercell_matrix is not None:
            supercell_matrix = np.array(supercell_matrix, dtype=int)
        else:
            supercell_matrix = np.diag(np.ceil(self.min_length / np.array(structure.lattice.abc)).astype(int))

        phonon = phonopy.Phonopy(
            cell,
            supercell_matrix=supercell_matrix,
            symprec=self.symprec,
            primitive_matrix="P",
        )
        phonon.generate_displacements(distance=self.atom_disp)
        disp_supercells = [
            get_pmg_structure(supercell)
            for supercell in phonon.supercells_with_displacements  # type:ignore[union-attr]
            if supercell is not None
        ]
        return phonon, disp_supercells

    def _complete_phonopy(
        self, phonon: phonopy.Phonopy, forces: Sequence[np.ndarray], mesh: Sequence[int] | float | None
    ) -> np.ndarray:
        """Set the forces, produce the force constants and run the mesh.

        Args:
            phonon: Phonopy object from :meth:`_build_phonopy`.
            forces: Forces (eV/Å) on its displaced supercells.
            mesh: q-point mesh, or None for the phonopy default.

        Returns:
            Mesh frequencies (THz).
        """
        phonon.forces = list(forces)
        phonon.produce_force_constants()
        if mesh is None:
            phonon.run_mesh(with_eigenvectors=True, is_gamma_center=self.is_gamma_center)
        else:
            phonon.run_mesh(mesh, with_eigenvectors=True, is_gamma_center=self.is_gamma_center)
        if phonon.mesh is None:
            raise RuntimeError("phonon.mesh is None after run_mesh")
        return phonon.mesh.frequencies  # type: ignore[union-attr]

    def _check_imaginary_modes(self, frequencies: np.ndarray) -> None:
        """Warn or raise if imaginary modes are present, based on on_imaginary_modes setting.

        Args:
            frequencies: Frequencies array from the mesh run.
        """
        # In phonopy, imaginary frequencies are represented as negative values.
        imag_freq_mask = frequencies < self.imaginary_freq_tol
        if np.any(imag_freq_mask):
            n_imag = np.sum(imag_freq_mask)
            n_freqs = frequencies.size
            min_mode = np.min(frequencies)
            pct_imag = 100 * n_imag / n_freqs
            msg = (
                f"{n_imag}/{n_freqs} ({pct_imag:.2f}%) modes are imaginary (below {self.imaginary_freq_tol:.4f} THz). "
                f"Most negative: {min_mode:.2f} THz. This indicates a dynamically unstable structure. "
                f"Thermal properties may not be reliable."
            )
            if self.on_imaginary_modes.lower() == "warn":
                logger.warning(msg)
            else:
                raise ValueError(msg)

    def _resolve_imaginary_modes(
        self,
        structure_in: Structure,
        phonon: phonopy.Phonopy,
        frequencies: np.ndarray,
        disp_supercells: list,
        supercell_matrix: ArrayLike | None,
        mesh: Sequence[int] | float | None,
    ) -> tuple[dict, phonopy.Phonopy, np.ndarray, list[Structure]]:
        """Attempt to resolve imaginary modes by rattling and re-relaxing.

        Args:
            structure_in: Current primitive-cell structure.
            phonon: Phonopy object from the most recent build.
            frequencies: Frequencies from the most recent mesh run.
            disp_supercells: Displaced supercells from the most recent build.
            supercell_matrix: Supercell matrix of the phonon calculations.
            mesh: q-point mesh of the phonon calculations.

        Returns:
            Updated (RelaxCalc dictionary, phonon, frequencies, disp_supercells).
        """
        logger.warning(
            "Imaginary modes detected (percent imaginary = %.2f%%, min freq: %.2f THz). "
            "Attempting to resolve over %d attempt(s).",
            100 * np.sum(frequencies < self.imaginary_freq_tol) / frequencies.size,
            np.min(frequencies),
            self.fix_imaginary_attempts,
        )
        relax_result: dict = {}
        rng = np.random.RandomState(self.seed)
        for attempt in range(self.fix_imaginary_attempts):
            logger.info("Imaginary mode correction attempt %d/%d", attempt + 1, self.fix_imaginary_attempts)
            structure_in = self._rattle_structure(structure_in, stdev=self.rattle_stdev, rng=rng, phonon=phonon)

            logger.info("Re-relaxing structure at fixed cell volume following rattle.")
            relax_result = self._relax_structure(structure_in)
            structure_in = relax_result["final_structure"]

            logger.info("Recomputing phonons after correction attempt %d", attempt + 1)
            phonon, frequencies, disp_supercells = self._run_phonopy(structure_in, supercell_matrix, mesh)

            if np.any(frequencies < self.imaginary_freq_tol):
                logger.info(
                    "Imaginary modes persist after attempt %d (percent imaginary = %.2f%%, min freq: %.2f THz).",
                    attempt + 1,
                    100 * np.sum(frequencies < self.imaginary_freq_tol) / frequencies.size,
                    np.min(frequencies),
                )
            else:
                logger.info("Imaginary modes resolved after %d attempt(s)", attempt + 1)
                break
        return relax_result, phonon, frequencies, disp_supercells

    def _rattle_structure(
        self, structure_in: Structure, rng: np.random.RandomState, phonon: phonopy.Phonopy, stdev: float = 0.01
    ) -> Structure:
        """Rattle the atoms to bump out of stationary point (stdev=0.01 Å).

        Args:
            structure_in: Pymatgen structure.
            rng: Random number generator for the displacements.
            phonon: Phonopy object of ``structure_in``, used by the phonon rattle.
            stdev: standard deviation in angstrom for the rattle.

        Returns:
            Pymatgen structure with rattled atomic positions.
        """
        atoms = to_ase_atoms(structure_in)
        if self.rattle_method == "mc":
            # One sub-seed per rattled structure.
            sub_rng = np.random.RandomState(rng.randint(1, 1_000_000_000))
            distances = atoms.get_all_distances(mic=True)[np.triu_indices(len(atoms), 1)]
            d_min = 0.8 * distances.min() if distances.size else 0.0
            n_iter = 10  # final displacements are ~ sqrt(n_iter) * step, i.e. ~ stdev
            atoms.positions += _mc_rattle(atoms, stdev / np.sqrt(n_iter), d_min, sub_rng, n_iter=n_iter)
        elif self.rattle_method == "phonon":
            atoms.positions += _phonon_rattle(phonon, stdev, rng, temperature=self.rattle_temperature)
        else:
            atoms.rattle(stdev=stdev, rng=rng)
        atoms.wrap()
        return to_pmg_structure(atoms)

    def _relax_structure(self, structure_in: Structure) -> dict:
        """Relax a structure.

        Args:
            structure_in: Pymatgen structure.

        Returns:
            Full result dict from RelaxCalc.

        Warns:
            UserWarning: If the relaxation did not reach ``fmax`` within ``max_steps``. Unlike the
                other calculators, PhononCalc does not raise here, so that existing workflows keep
                running; the force constants are then computed around a non-equilibrium structure.
        """
        relaxer = self._relaxer(fmax=self.fmax, optimizer=self.optimizer, max_steps=self.max_steps)
        result = relaxer.calc(structure_in)
        if not result.get("is_converged", True):
            warnings.warn(
                f"PhononCalc pre-relaxation did not converge: max|F| = {result['max_force']:.3g} eV/A > "
                f"fmax = {relaxer.fmax:.3g} eV/A after {relaxer.max_steps} steps. Phonons are computed "
                "around a non-equilibrium structure; increase max_steps or loosen fmax.",
                stacklevel=3,
            )
        return result


# _mc_rattle and _phonon_rattle are adapted from hiphive (https://gitlab.com/materials-modeling/hiphive),
# distributed under the following license:
#
# MIT License
#
# Copyright (c) 2018 materials-modeling
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def _mc_rattle(
    atoms: Atoms,
    rattle_std: float,
    d_min: float,
    rng: np.random.RandomState,
    width: float = 0.1,
    n_iter: int = 10,
    max_attempts: int = 5000,
    max_disp: float = 2.0,
) -> np.ndarray:
    """Monte Carlo rattle displacements.

    Adapted from hiphive, described in:
        F. Eriksson, E. Fransson, P. Erhart, Adv. Theory Simul. 2, 1800184 (2019).
        doi: 10.1002/adts.201800184
    Each Gaussian trial move of an atom is accepted with probability
    ``(erf((d - d_min) / width) + 1) / 2``, where ``d`` is the shortest distance from the
    atom to its neighbors within ``2 * d_min``. The neighbor list is built once from the initial positions.

    Args:
        atoms: ASE atoms to rattle (not modified).
        rattle_std: Standard deviation of each trial move (Å).
        d_min: Center of the acceptance error function (Å).
        rng: Random number generator.
        width: Width of the acceptance error function (Å).
        n_iter: Number of Monte Carlo sweeps over all atoms.
        max_attempts: Maximum trial moves per atom and sweep.
        max_disp: Trial moves that displace an atom by more than this (Å) are rejected.

    Returns:
        Displacements (N, 3) in Å.
    """
    work = atoms.copy()
    reference = work.get_positions()
    neighbors = NeighborList([d_min] * len(work), skin=0.0, self_interaction=False, bothways=True)
    neighbors.update(work)
    for _ in range(n_iter):
        for i in range(len(work)):
            i_nbrs = np.setdiff1d(neighbors.get_neighbors(i)[0], [i])
            for _ in range(max_attempts):
                delta = rng.normal(0.0, rattle_std, 3)
                work.positions[i] += delta
                if np.linalg.norm(work.positions[i] - reference[i]) > max_disp:
                    work.positions[i] -= delta
                    continue
                d = np.min(work.get_distances(i, i_nbrs, mic=True)) if len(i_nbrs) else np.inf
                if (math.erf((d - d_min) / width) + 1.0) / 2 > rng.random():
                    break
                work.positions[i] -= delta
            else:
                raise RuntimeError(f"MC rattle exceeded {max_attempts} trial moves for atom {i}.")
    return work.positions - reference


def _phonon_rattle(
    phonon: phonopy.Phonopy, stdev: float, rng: np.random.RandomState, temperature: float | None = None
) -> np.ndarray:
    """Phonon rattle displacements of the phonopy primitive cell (the input cell).

    Adapted from hiphive, which follows D. West, S. K. Estreicher, Phys. Rev. Lett. 96, 115504 (2006).
    The normal modes of the Gamma-point dynamical matrix get Gaussian amplitudes proportional to 1/|omega|.
    Imaginary modes are treated as real and the three acoustic modes are left out. The displacements are
    scaled to an RMS of ``stdev``, or, if ``temperature`` is set, have the classical thermal amplitudes
    sqrt(kB T / m) / omega.

    Args:
        phonon: Phonopy object with force constants.
        stdev: RMS of the displacements per Cartesian component (Å).
        rng: Random number generator.
        temperature: Temperature (K) for thermal amplitudes instead of ``stdev``.

    Returns:
        Displacements (N, 3) in Å.
    """
    phonon.dynamical_matrix.run([0.0, 0.0, 0.0])  # type: ignore[union-attr]
    w2, vecs = np.linalg.eigh(phonon.dynamical_matrix.dynamical_matrix.real)  # type: ignore[union-attr]
    modes = vecs.T.reshape(len(w2), -1, 3)
    keep = np.argsort(np.abs(w2))[3:]
    w = np.sqrt(np.abs(w2[keep]))
    phases = rng.uniform(0, 2 * np.pi, size=len(w))
    amplitudes = np.sqrt(-2 * np.log(1 - rng.random_sample(len(w))))
    disp = np.tensordot(amplitudes * np.cos(phases) / w, modes[keep], (0, 0))
    disp /= np.sqrt(phonon.primitive.masses)[:, None]
    if temperature is not None:
        return disp * np.sqrt(kB * temperature)
    return disp * stdev / np.sqrt(np.mean(disp**2))
