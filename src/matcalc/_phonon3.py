"""Calculator for phonon-phonon interaction and related properties."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
from phonopy.physical_units import get_physical_units
from pymatgen.io.phonopy import get_phonopy_structure, get_pmg_structure

try:
    from phono3py import Phono3py
except ImportError:
    Phono3py = None  # type: ignore[assignment,misc]

from ._base import PropCalc
from .backend import calc_forces
from .utils import to_pmg_structure

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from numpy.typing import ArrayLike
    from pymatgen.core import Structure


def _mode_cv_matrix_wte(temps: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Heat capacity matrix of the Wigner transport equation (Simoncelli, Marzari, Mauri, Nat. Phys. 15, 809 (2019))."""
    units = get_physical_units()
    on = freqs > 1e-4 * units.THzToEv
    if np.count_nonzero(~on) >= 3:  # noqa: PLR2004
        return np.zeros((len(temps), len(freqs), len(freqs)))
    kb = units.KB
    w = np.where(on, freqs, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = w[None, :] / (kb * temps[:, None])
        cv = np.where(on[None, :], kb * x**2 * np.exp(x) / np.expm1(x) ** 2, 0.0)
        cvm = (w[None, None, :] * cv[:, :, None] + w[None, :, None] * cv[:, None, :]) / np.add.outer(w, w)[None]
    return np.ascontiguousarray(np.nan_to_num(cvm))


if Phono3py is not None:
    from phono3py.conductivity.interband_variant import register_interband_variant

    register_interband_variant("WTE", _mode_cv_matrix_wte)


class Phonon3Calc(PropCalc):
    """
    Class for calculating thermal conductivity using third-order force constants.

    This class integrates with the Phono3py library to compute thermal conductivity
    based on third-order force constants (FC3). It includes capabilities for optional
    structure relaxation, displacement generation, and force calculations on
    supercells. Results include the thermal conductivity as a function of temperature
    and other intermediate configurations used in the calculation.

    Attributes:
        calculator: ASE calculator or universal model name.
        fc2_supercell: Supercell matrix for FC2 (phonon supercell).
        fc3_supercell: Supercell matrix for FC3.
        mesh_numbers: q-mesh dimensions for phono3py.
        disp_kwargs: Passed to ``generate_displacements``.
        thermal_conductivity_kwargs: Passed to ``run_thermal_conductivity``.
        relax_structure: Relax primitive structure before phono3py.
        relax_calc_kwargs: Kwargs for ``RelaxCalc``.
        fmax: Relaxation force tolerance (eV/Å).
        optimizer: Relaxation optimizer name.
        t_min, t_max, t_step: Temperature grid for κ(T) (K).
        write_phonon3: Path to save phono3py state, True for default, or False.
        write_kappa: Whether phono3py writes κ output files.
        batch_size: Displaced supercells per forward pass of the model.
    """

    def __init__(
        self,
        calculator: Calculator | str,
        *,
        fc2_supercell: ArrayLike | None = ((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        fc3_supercell: ArrayLike | None = ((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        mesh_numbers: ArrayLike | None = (20, 20, 20),
        disp_kwargs: dict[str, Any] | None = None,
        thermal_conductivity_kwargs: dict | None = None,
        relax_structure: bool = True,
        relax_calc_kwargs: dict | None = None,
        fmax: float = 1e-3,
        optimizer: str = "FIRE",
        t_min: float = 0,
        t_max: float = 1000,
        t_step: float = 10,
        write_phonon3: bool | str | Path = False,
        write_kappa: bool = False,
        batch_size: int = 1,
    ) -> None:
        """
        Initializes the class for thermal conductivity calculation and structure relaxation
        utilizing third-order force constants (fc3). The class provides configurable
        parameters for the relaxation process, supercell settings, thermal conductivity
        calculation, and file output management.

        Args:
            calculator: ASE calculator or universal model name string.
            fc2_supercell: Phonon (FC2) supercell matrix.
            fc3_supercell: FC3 supercell matrix.
            mesh_numbers: q-point mesh shape.
            disp_kwargs: Kwargs for ``Phono3py.generate_displacements``.
            thermal_conductivity_kwargs: Kwargs for ``run_thermal_conductivity``.
            relax_structure: Relax input before building phono3py.
            relax_calc_kwargs: Kwargs for ``RelaxCalc``.
            fmax: Force tolerance for relaxation (eV/Å). Default 1e-3 (previously 0.1, which leaves residual
                forces comparable to the displacement forces used for FC2/FC3). The relaxation uses
                ``RelaxCalc``'s default ``max_steps=500``; set ``relax_calc_kwargs={"max_steps": ...}`` for
                large cells. Pass ``fmax=0.1`` to restore the old behavior.
            optimizer: ASE optimizer for relaxation.
            t_min: Minimum temperature for κ (K).
            t_max: Maximum temperature for κ (K).
            t_step: Temperature step (K).
            write_phonon3: Save path, True for default YAML, or False.
            write_kappa: Pass ``write_kappa`` to phono3py RTA.
            batch_size: Number of displaced supercells evaluated per forward pass of the model, for both the FC2 and
                FC3 sets. Values above 1 batch the supercells for MatGL potentials on the ASE backend; other
                calculators and the LAMMPS backend evaluate them one at a time. See
                :func:`matcalc.backend.calc_forces`.
        """
        self.calculator = calculator  # type: ignore[assignment]
        self.fc2_supercell = fc2_supercell
        self.fc3_supercell = fc3_supercell
        self.mesh_numbers = mesh_numbers
        self.disp_kwargs = disp_kwargs if disp_kwargs is not None else {}
        self.thermal_conductivity_kwargs = (
            thermal_conductivity_kwargs if thermal_conductivity_kwargs is not None else {}
        )
        self.relax_structure = relax_structure
        self.relax_calc_kwargs = relax_calc_kwargs if relax_calc_kwargs is not None else {}
        self.fmax = fmax
        self.optimizer = optimizer
        self.t_min = t_min
        self.t_max = t_max
        self.t_step = t_step
        self.write_phonon3 = write_phonon3
        self.write_kappa = write_kappa
        self.batch_size = batch_size
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")

        # Set default paths for saving output files.
        for key, val, default_path in (("write_phonon3", self.write_phonon3, "phonon3.yaml"),):
            setattr(self, key, str({True: default_path, False: ""}.get(val, val)))  # type: ignore[arg-type]

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict:
        """
        Performs thermal conductivity calculations using the Phono3py library.

        This method processes a given atomic structure and calculates its thermal
        conductivity through third-order force constants (FC3) computations. The
        process involves optional relaxation of the input structure, generation of
        displacements, and force calculations corresponding to the supercell
        structures. The results include computed thermal conductivity over specified
        temperatures, along with intermediate Phono3py configurations.

        Args:
            structure: Pymatgen structure, ASE atoms, or dict with structure keys. A dict may also hold
                ``fc2_supercell``, ``fc3_supercell`` and ``mesh_numbers`` for this structure, which are used when
                the calculator was initialized with None for them.

        Returns:
            Dict with ``phonon3`` (``Phono3py``), ``temperatures`` (K), and
            ``thermal_conductivity`` (spatially averaged kappa in W/(m*K) where defined;
            NaN if unavailable). ``_units`` maps each numeric output to its unit string.
            See phono3py RTA documentation for details.
        """
        result = super().calc(structure)
        result, structure_in = self._check_and_prelax(
            result["final_structure"],
            result,
            fmax=self.fmax,
            optimizer=self.optimizer,
        )

        if Phono3py is None:
            raise ImportError("phono3py is required for Phonon3Calc. Install with: pip install matcalc[phonon3]")
        fc2_supercell = self.fc2_supercell if self.fc2_supercell is not None else result.get("fc2_supercell")
        fc3_supercell = self.fc3_supercell if self.fc3_supercell is not None else result.get("fc3_supercell")
        mesh_numbers = self.mesh_numbers if self.mesh_numbers is not None else result.get("mesh_numbers")
        cell = get_phonopy_structure(to_pmg_structure(structure_in))
        phonon3 = Phono3py(
            unitcell=cell,
            supercell_matrix=fc3_supercell,
            phonon_supercell_matrix=fc2_supercell,
            primitive_matrix="auto",
        )  # type: ignore[arg-type]

        if mesh_numbers is not None:
            phonon3.mesh_numbers = mesh_numbers

        phonon3.generate_displacements(**self.disp_kwargs)

        fc2_supercells = [get_pmg_structure(sc) for sc in phonon3.phonon_supercells_with_displacements]
        phonon3.phonon_forces = np.array(calc_forces(fc2_supercells, self.calculator, batch_size=self.batch_size))

        fc3_supercells = [get_pmg_structure(sc) for sc in phonon3.supercells_with_displacements if sc is not None]
        phonon3.forces = np.array(calc_forces(fc3_supercells, self.calculator, batch_size=self.batch_size))

        phonon3.produce_fc2(symmetrize_fc2=True)
        phonon3.produce_fc3(symmetrize_fc3r=True)
        phonon3.init_phph_interaction()

        temperatures = np.arange(self.t_min, self.t_max + self.t_step, self.t_step)
        phonon3.run_thermal_conductivity(
            temperatures=temperatures,
            **self.thermal_conductivity_kwargs,
            write_kappa=self.write_kappa,
        )

        kappa = np.asarray(phonon3.thermal_conductivity.kappa)
        kappa_ave: float | np.ndarray
        if kappa.size == 0 or np.any(np.isnan(kappa)):
            warnings.warn(
                f"Phono3py thermal conductivity returned NaN or empty values for "
                f"{mesh_numbers=}, {fc3_supercell=}, T-range "
                f"[{self.t_min}, {self.t_max}]. Check the mesh density and supercell "
                f"size; very coarse meshes or very small supercells often produce NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            kappa_ave = np.nan
        else:
            kappa_ave = kappa[..., :3].mean(axis=-1)

        if self.write_phonon3:
            phonon3.save(filename=self.write_phonon3)

        return result | {
            "phonon3": phonon3,
            "temperatures": temperatures,
            "thermal_conductivity": np.squeeze(kappa_ave),
            "_units": self._merge_units(
                result,
                {
                    "temperatures": "K",
                    "thermal_conductivity": "W/(m*K)",
                },
            ),
        }
