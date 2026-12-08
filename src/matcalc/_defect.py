"""Calculator for neutral point-defect formation energies."""

from __future__ import annotations

import contextlib
import functools
import math
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from monty.serialization import loadfn
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from ._base import PropCalc
from ._stability import ELEMENTAL_REFS_DIR
from .utils import to_pmg_structure

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from ase.optimize.optimize import Optimizer
    from numpy.typing import ArrayLike
    from pymatgen.analysis.phase_diagram import PhaseDiagram


E_ABOVE_HULL_TOL = 1e-8
"""Energy above hull (eV/atom) below which the bulk counts as on the hull, absorbing round-off."""


class DefectCalc(PropCalc):
    """Calculate neutral point-defect formation energies in supercells.

    ``calc_defects`` relaxes the bulk, builds a supercell and enumerates vacancies, substitutions,
    antisites and interstitials; ``calc`` evaluates a single defect structure. The formation energy is

        E_f = E_defect - (N_defect - sum_i dn_i) * e_bulk - sum_i dn_i * mu_i,

    where ``e_bulk`` is the bulk energy per atom and ``dn_i`` the number of atoms of element i added
    (positive) or removed (negative). Unless given in ``chemical_potentials``, ``mu_i`` is the bulk
    energy per atom for the host of an elemental crystal, and the lowest energy per atom of the relaxed
    elemental references for an element not in the host (the element-rich limit). The chemical potentials
    of the host elements of a compound depend on the growth conditions and must be given, e.g. one of the
    limits from ``calc_chemical_potential_limits``.
    """

    def __init__(
        self,
        calculator: Calculator | str,
        *,
        relax_bulk: bool = True,
        relax_defect: bool = True,
        fmax: float = 0.1,
        optimizer: str | Optimizer = "BFGS",
        max_steps: int = 500,
        chemical_potentials: dict[str, float] | None = None,
        elemental_refs: Literal["MP-PBE", "MP-r2SCAN", "MatPES-PBE", "MatPES-r2SCAN"] | dict = "MatPES-PBE",
        relax_calc_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the defect protocol.

        Args:
            calculator: ASE calculator or universal model name.
            relax_bulk: Relax bulk atoms and cell. When False, the bulk energy is a single point.
            relax_defect: Relax defect atoms at fixed cell. When False, the defect energy is a
                single point on the unrelaxed defect structure.
            fmax: Force convergence (eV/A) for all relaxations.
            optimizer: ASE optimizer name or class.
            max_steps: Maximum relaxation steps.
            chemical_potentials: Chemical potentials (eV/atom) by element symbol, overriding the
                defaults described in the class docstring. Required for the host elements of a compound,
                and they should satisfy ``sum_i n_i mu_i`` = bulk energy per formula unit.
            elemental_refs: ``"MP-PBE"``, ``"MP-r2SCAN"``, ``"MatPES-PBE"``, ``"MatPES-r2SCAN"`` or a custom dict
                mapping element symbols to ``{"structure": ...}``. The reference structures are
                relaxed with this calculator when a chemical potential is needed.
            relax_calc_kwargs: Extra arguments for RelaxCalc, overriding the settings above for all
                relaxations, as in other calculators. The protocol relaxes the bulk cell (if
                relax_bulk) and elemental references, and keeps defect supercells at the bulk
                lattice; passing ``relax_cell`` or ``relax_atoms`` here overrides that.
        """
        self.calculator = calculator  # type: ignore[assignment]
        self.relax_bulk = relax_bulk
        self.relax_defect = relax_defect
        self.fmax = fmax
        self.optimizer = optimizer
        self.max_steps = max_steps
        self.chemical_potentials = chemical_potentials
        self.elemental_refs = elemental_refs
        self.relax_calc_kwargs = relax_calc_kwargs
        # Elemental reference energies by symbol, valid for the calculator and settings in _reference_settings.
        self._reference_energies: dict[str, float] = {}
        self._reference_settings: tuple | None = None
        # Relaxed bulks by input structure, valid for the calculator and settings in _bulk_cache_settings.
        self._bulk_cache: dict[tuple, dict[str, Any]] = {}
        self._bulk_cache_settings: tuple | None = None

    def calc_defects(
        self,
        structure: Structure | Atoms,
        *,
        supercell_matrix: ArrayLike | None = None,
        min_length: float = 10.0,
        vacancies: bool | str | Sequence[str] = True,
        substitutions: Mapping[str, str | Sequence[str]] | None = None,
        antisites: bool = False,
        interstitials: str | Sequence[str] | Mapping[str, Sequence[ArrayLike]] | None = None,
        symprec: float = 0.01,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generate point defects in a supercell of the relaxed bulk and compute their formation energies.

        Defects are placed on one site of each symmetry-inequivalent orbit of the conventional cell.
        The relaxed bulk is cached per input structure, so a preceding ``calc_chemical_potential_limits``
        call on the same structure with the same relaxation settings is not repeated.

        Args:
            structure: Ordered bulk structure, converted to the conventional cell.
            supercell_matrix: Scaling of the relaxed conventional cell. None repeats each lattice
                vector until the distance between the corresponding opposite faces is at least ``min_length``.
            min_length: Minimum supercell width (A) when ``supercell_matrix`` is None.
            vacancies: True for vacancies of every element, False for none, or element symbols.
            substitutions: Dopants by host element, e.g. ``{"Cu": ["Ni", "Zn"]}``.
            antisites: Place every other host element on each host site.
            interstitials: Element symbols for interstitial sites found by Voronoi analysis
                (requires the ``defects`` extra), or fractional coordinates by element in the
                conventional cell of ``structure`` (``structure.to_conventional()``, returned relaxed
                as ``final_bulk``), e.g. ``{"H": [[0.5, 0.5, 0.5]]}``.
            symprec: Symmetry tolerance for finding inequivalent sites.
            **kwargs: Forwarded to ``calc_many``.

        Returns:
            Per-defect ``calc`` results, each with ``defect_name`` (e.g. ``v_Cu``, ``Ni_Cu``,
            ``H_i``; numbered when several sites share a name), ``element_changes``,
            ``defect_frac_coords`` (defect position in the supercell) and ``supercell_matrix``.
        """
        bulk_opt = self._relax_bulk(structure)
        final_bulk = bulk_opt["final_structure"]
        if supercell_matrix is None:
            vectors = final_bulk.lattice.matrix
            widths = final_bulk.volume / np.linalg.norm(np.cross(vectors[[1, 2, 0]], vectors[[2, 0, 1]]), axis=1)
            supercell_matrix = [math.ceil(min_length / width) for width in widths]
        matrix = np.array(supercell_matrix, dtype=int)
        if matrix.ndim < 2:  # noqa: PLR2004
            matrix = np.eye(3, dtype=int) * matrix
        supercell = final_bulk.make_supercell(matrix, in_place=False)

        generated = _site_defects(
            final_bulk,
            supercell,
            vacancies=vacancies,
            substitutions=substitutions,
            antisites=antisites,
            symprec=symprec,
        )
        for symbol, frac_coords in _interstitial_sites(final_bulk, interstitials).items():
            for frac in frac_coords:
                defect = supercell.copy()
                defect.append(symbol, final_bulk.lattice.get_cartesian_coords(frac), coords_are_cartesian=True)
                generated.append((f"{symbol}_i", defect, {symbol: 1}, defect[-1].frac_coords))

        # Relax the elemental references needed here once, before calc_many copies this calculator to any
        # parallel workers, which would otherwise each relax them again. Missing references raise per defect.
        changed = {el for *_, changes, _ in generated for el in changes}
        known = {el.symbol for el in final_bulk.composition} | set(self.chemical_potentials or {})
        for symbol in sorted(changed - known):
            with contextlib.suppress(Exception):
                self._elemental_energy(symbol)

        totals = Counter(name for name, *_ in generated)
        seen: Counter[str] = Counter()
        entries = []
        for name, defect, changes, frac in generated:
            seen[name] += 1
            entries.append(
                {
                    "defect": defect,
                    "defect_name": f"{name}_{seen[name]}" if totals[name] > 1 else name,
                    "element_changes": changes,
                    "defect_frac_coords": frac,
                    "supercell_matrix": matrix,
                    "final_bulk": final_bulk,
                    "bulk_energy_per_atom": bulk_opt["energy"] / len(final_bulk),
                }
            )
        return list(self.calc_many(entries, **kwargs))  # type: ignore[arg-type]

    def calc_chemical_potential_limits(
        self, structure: Structure | Atoms, phase_diagram: PhaseDiagram, *, stabilize_bulk: bool = False
    ) -> dict[str, dict[str, float]]:
        """Chemical potentials at the limits of the bulk's stability region.

        Following ``FormationEnergyDiagram.with_atomic_entries`` in pymatgen-analysis-defects, the
        formation energies of the competing phases are taken from ``phase_diagram`` (e.g. built from
        Materials Project entries) and referenced to the relaxed elemental references of this calculator.
        The bulk is relaxed as in ``calc_defects`` (and cached, so the two share one relaxation) and
        replaces the entries of its composition, so each limit satisfies ``sum_i n_i mu_i`` = bulk energy
        per formula unit.

        This is a hybrid scheme: the bulk and elemental energies come from the foundation potential, while
        the formation energies of the competing phases carry whatever level of theory and corrections
        ``phase_diagram`` was built with. With Materials Project entries these include the MP2020 anion
        and GGA+U corrections, e.g. the O-rich limit of an oxide inherits MP's O2 correction while the
        bulk energy does not. That favors agreement with experimental formation enthalpies. When internal
        consistency with the potential matters more, pass a phase diagram of uncorrected entries or, better,
        one computed with the same potential.

        Args:
            structure: Ordered bulk structure.
            phase_diagram: Phase diagram of the host's chemical system, optionally extended with other
                elements such as dopants. The limits are the facets of the full phase diagram that touch
                the host, so a dopant's chemical potential at each limit is set by its most stable
                competing phase there (e.g. a dopant oxide), not by an element-rich condition.
            stabilize_bulk: If the bulk is above the hull, lower its energy to 1 meV/atom below the hull
                instead of raising an error. The chemical potentials then satisfy the lowered energy,
                not the bulk energy used for the defects.

        Returns:
            Chemical potentials (eV/atom) by element at each limit, keyed by the coexisting phases,
            e.g. ``{"Li-Li2O": {...}, "Li2O-Li2O2": {...}}``.
        """
        from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram

        bulk_opt = self._relax_bulk(structure)
        host = bulk_opt["final_structure"].composition
        elements = {el.symbol for el in phase_diagram.elements} | {el.symbol for el in host.elements}
        mu0 = {el: self._elemental_energy(el) for el in elements}
        entries = [PDEntry(el, mu0[el]) for el in elements]
        entries += [
            PDEntry(
                entry.composition,
                phase_diagram.get_form_energy(entry) + sum(n * mu0[el.symbol] for el, n in entry.composition.items()),
            )
            for entry in phase_diagram.stable_entries
            if not entry.composition.is_element and entry.composition.reduced_formula != host.reduced_formula
        ]
        bulk = PDEntry(host, bulk_opt["energy"])
        # get_e_above_hull only returns None with on_error="ignore"; "or 0.0" narrows the type.
        e_above_hull = PhaseDiagram([*entries, bulk]).get_e_above_hull(bulk) or 0.0
        if e_above_hull > E_ABOVE_HULL_TOL:
            if not stabilize_bulk:
                raise ValueError(
                    f"{host.reduced_formula} is {e_above_hull:.3f} eV/atom above the hull of the phase diagram."
                )
            bulk = PDEntry(host, bulk_opt["energy"] - (e_above_hull + 0.001) * host.num_atoms)
        limits = PhaseDiagram([*entries, bulk]).get_all_chempots(host)
        return {
            "-".join(sorted(name.split("-"))): {el.symbol: float(mu) for el, mu in chempots.items()}
            for name, chempots in limits.items()
        }

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict[str, Any]:
        """Compute the formation energy of one defect structure.

        Args:
            structure: Dict with ``defect`` (defect supercell), ``element_changes`` (atoms added per
                element, negative for removed, e.g. ``{"Cu": -2}`` for a divacancy) and either
                ``bulk`` (relaxed here) or ``bulk_energy_per_atom`` with the relaxed ``final_bulk``.

        Returns:
            The input dict updated with ``final_defect``, ``defect_energy`` (eV),
            ``formation_energy`` (eV), ``chemical_potentials`` (eV/atom) of the changed elements,
            ``final_bulk`` and ``bulk_energy_per_atom`` (eV/atom).
        """
        if not (
            isinstance(structure, dict)
            and {"defect", "element_changes"} <= structure.keys()
            and ("bulk" in structure or {"bulk_energy_per_atom", "final_bulk"} <= structure.keys())
        ):
            raise ValueError(
                "For defect calculations, structure must be a dict with 'defect', 'element_changes' and "
                "either 'bulk' or both 'bulk_energy_per_atom' and 'final_bulk'."
            )

        result = structure.copy()
        if "bulk_energy_per_atom" in structure and "final_bulk" in structure:
            bulk_energy_per_atom = structure["bulk_energy_per_atom"]
        else:
            bulk_opt = self._relax_bulk(structure["bulk"], conventional=False)
            bulk_energy_per_atom = bulk_opt["energy"] / len(bulk_opt["final_structure"])
            result |= {"final_bulk": bulk_opt["final_structure"], "bulk_energy_per_atom": bulk_energy_per_atom}
        host = to_pmg_structure(result["final_bulk"]).composition

        defect = to_pmg_structure(structure["defect"])
        changes = {el: n for el, n in structure["element_changes"].items() if n}
        pristine = defect.composition.get_el_amt_dict()
        for el, n in changes.items():
            pristine[el] = pristine.get(el, 0) - n
        if any(n < 0 for n in pristine.values()) or (
            Composition({el: n for el, n in pristine.items() if n}).reduced_formula != host.reduced_formula
        ):
            raise ValueError(
                f"element_changes {changes} do not relate {defect.composition.formula} to the host "
                f"{host.reduced_formula}."
            )

        mu = {el: self._chemical_potential(el, host, bulk_energy_per_atom) for el in changes}
        defect_opt = self._relaxer(
            fmax=self.fmax,
            optimizer=self.optimizer,
            max_steps=self.max_steps,
            relax_cell=False,
            relax_atoms=self.relax_defect,
        ).calc(defect)
        n_pristine = len(defect) - sum(changes.values())
        formation_energy = (
            defect_opt["energy"] - n_pristine * bulk_energy_per_atom - sum(n * mu[el] for el, n in changes.items())
        )

        return result | {
            "defect": defect,
            "final_defect": defect_opt["final_structure"],
            "defect_energy": defect_opt["energy"],
            "formation_energy": formation_energy,
            "chemical_potentials": mu,
            "_units": self._merge_units(
                result,
                {
                    "bulk_energy_per_atom": "eV/atom",
                    "defect_energy": "eV",
                    "formation_energy": "eV",
                    "chemical_potentials": "eV/atom",
                },
            ),
        }

    def _relax_settings(self) -> tuple:
        """Settings that determine the result of a relaxation, for invalidating cached results."""
        return (
            self.calculator,  # compared by identity; holding it also prevents id reuse
            self.fmax,
            repr(self.optimizer),
            self.max_steps,
            repr(self.relax_calc_kwargs),
        )

    def _relax_bulk(self, structure: Structure | Atoms, *, conventional: bool = True) -> dict[str, Any]:
        """Relax the bulk, reusing the result for the same input and relaxation settings.

        ``calc_chemical_potential_limits`` and ``calc_defects`` both need the relaxed bulk; the cache
        relaxes it once and guarantees that both use the same bulk energy. ``calc`` relaxes a ``bulk``
        as given (``conventional=False``), once for all defects that share it.
        """
        settings = (*self._relax_settings(), self.relax_bulk)
        if settings != self._bulk_cache_settings:
            self._bulk_cache = {}
            self._bulk_cache_settings = settings
        bulk = to_pmg_structure(structure)
        if conventional:
            bulk = bulk.to_conventional()
            bulk.remove_oxidation_states()
        key = (
            conventional,
            tuple(site.species_string for site in bulk),
            bulk.lattice.matrix.tobytes(),
            bulk.frac_coords.tobytes(),
        )
        if key not in self._bulk_cache:
            self._bulk_cache[key] = self._relaxer(
                fmax=self.fmax,
                optimizer=self.optimizer,
                max_steps=self.max_steps,
                relax_cell=self.relax_bulk,
                relax_atoms=self.relax_bulk,
            ).calc(bulk if conventional else structure)
        # Copy the structure so that in-place edits by the caller cannot corrupt the cache.
        cached = self._bulk_cache[key]
        return cached | {"final_structure": cached["final_structure"].copy()}

    def _chemical_potential(self, symbol: str, host: Composition, bulk_energy_per_atom: float) -> float:
        if self.chemical_potentials and symbol in self.chemical_potentials:
            return self.chemical_potentials[symbol]
        if symbol in {el.symbol for el in host.elements}:
            if host.is_element:
                return bulk_energy_per_atom
            raise ValueError(
                f"The chemical potential of {symbol} in {host.reduced_formula} depends on the growth conditions; "
                "pass it in chemical_potentials."
            )
        return self._elemental_energy(symbol)

    def _elemental_energy(self, symbol: str) -> float:
        settings = (*self._relax_settings(), self.elemental_refs)
        if settings != self._reference_settings:
            self._reference_energies = {}
            self._reference_settings = settings
        if symbol not in self._reference_energies:
            refs = self.elemental_refs
            if isinstance(refs, str):
                refs = _load_elemental_refs(refs)
            if symbol not in refs:
                raise ValueError(f"No elemental reference for {symbol}; pass it in chemical_potentials.")
            structures = refs[symbol]["structure"]
            relaxer = self._relaxer(
                fmax=self.fmax, optimizer=self.optimizer, max_steps=self.max_steps, relax_cell=True, relax_atoms=True
            )
            self._reference_energies[symbol] = min(
                (opt := relaxer.calc(ref))["energy"] / len(opt["final_structure"])
                for ref in (structures if isinstance(structures, list) else [structures])
            )
        return self._reference_energies[symbol]


@functools.cache
def _load_elemental_refs(name: str) -> dict:
    """Elemental reference structures shipped with matcalc.

    The cached dict is shared by all DefectCalc instances; treat it and its structures as read-only.
    """
    return loadfn(ELEMENTAL_REFS_DIR / f"{name}-Element-Refs.json.gz")


def _site_defects(
    bulk: Structure,
    supercell: Structure,
    *,
    vacancies: bool | str | Sequence[str],
    substitutions: Mapping[str, str | Sequence[str]] | None,
    antisites: bool,
    symprec: float,
) -> list[tuple[str, Structure, dict[str, int], np.ndarray]]:
    """Vacancies and substitutions on one site of each inequivalent orbit, as (name, defect, changes, frac)."""
    elements = sorted(bulk.symbol_set)
    vacancy_elements = set(
        elements if vacancies is True else [vacancies] if isinstance(vacancies, str) else vacancies or []
    )
    dopants = {host: [d] if isinstance(d, str) else list(d) for host, d in (substitutions or {}).items()}
    unknown = (vacancy_elements | set(dopants)) - set(elements)
    if unknown:
        raise ValueError(f"Elements {sorted(unknown)} are not in the host {bulk.composition.reduced_formula}.")

    defects = []
    for orbit in SpacegroupAnalyzer(bulk, symprec=symprec).get_symmetrized_structure().equivalent_indices:
        symbol = bulk[orbit[0]].specie.symbol
        index = _site_index(supercell, bulk[orbit[0]].coords)
        frac = supercell[index].frac_coords
        if symbol in vacancy_elements:
            defect = supercell.copy()
            defect.remove_sites([index])
            defects.append((f"v_{symbol}", defect, {symbol: -1}, frac))
        for dopant in dopants.get(symbol, []) + ([el for el in elements if el != symbol] if antisites else []):
            defect = supercell.copy()
            defect.replace(index, dopant)
            defects.append((f"{dopant}_{symbol}", defect, {symbol: -1, dopant: 1}, frac))
    return defects


def _site_index(supercell: Structure, coords: np.ndarray) -> int:
    """Index of the supercell site at the Cartesian position of a unit-cell site."""
    frac = supercell.lattice.get_fractional_coords(coords)
    return int(np.argmin(supercell.lattice.get_all_distances(frac, supercell.frac_coords)[0]))


def _interstitial_sites(
    bulk: Structure, interstitials: str | Sequence[str] | Mapping[str, Sequence[ArrayLike]] | None
) -> dict[str, list[np.ndarray]]:
    """Fractional interstitial coordinates in ``bulk`` by element."""
    if interstitials is None:
        return {}
    if isinstance(interstitials, Mapping):
        return {symbol: [np.asarray(frac, dtype=float) for frac in coords] for symbol, coords in interstitials.items()}
    try:
        from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
    except ImportError as exc:
        raise ImportError(
            "Automatic interstitial sites require pymatgen-analysis-defects: pip install 'matcalc[defects]'."
        ) from exc
    generator = VoronoiInterstitialGenerator()
    # The generator misses sites when coordinates lie just outside [0, 1), e.g. -1e-33 after symmetrization.
    wrapped = Structure(bulk.lattice, bulk.species, bulk.frac_coords, to_unit_cell=True)
    symbols = [interstitials] if isinstance(interstitials, str) else interstitials
    return {symbol: [d.site.frac_coords for d in generator.generate(wrapped, [symbol])] for symbol in symbols}
