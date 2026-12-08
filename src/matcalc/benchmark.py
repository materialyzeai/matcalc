"""This module implements classes for running benchmarks on materials properties."""

from __future__ import annotations

import abc
import gzip
import json
import logging
import random
import statistics
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from joblib import Parallel, delayed, parallel_config
from matminer.featurizers.site import CrystalNNFingerprint
from matminer.featurizers.structure import SiteStatsFingerprint
from monty.json import MontyDecoder
from monty.serialization import dumpfn, loadfn
from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.optimize import curve_fit
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase.calculators.calculator import Calculator

    from ._base import PropCalc

from ._adsorption import AdsorptionCalc
from ._base import _worker_thread_cap
from ._diffusion import DiffusionCalc
from ._elasticity import ElasticityCalc
from ._gb import GBCalc
from ._interface import InterfaceCalc
from ._neb import NEBCalc, _natural_key
from ._phonon import PhononCalc
from ._phonon3 import Phonon3Calc
from ._qha import QHACalc
from ._relaxation import RelaxCalc
from ._stability import EnergeticsCalc
from ._surface import SurfaceCalc
from .backend import run_pes_calc
from .config import BENCHMARK_DATA_DIR, BENCHMARK_HF_REPO_ID
from .units import eVA2ToJm2

logger = logging.getLogger(__name__)


def get_available_benchmarks() -> list[str]:
    """
    Fetches and returns a list of available benchmarks from the
    ``materialyze/matcalc-bench`` Hugging Face dataset.

    Returns:
        Benchmark archive filenames ending in ``.json.gz``.
    """
    files = HfApi().list_repo_files(BENCHMARK_HF_REPO_ID, repo_type="dataset")
    return [f for f in files if f.endswith(".json.gz")]


def get_benchmark_data(name: str) -> list[Any]:
    """
    Retrieve a benchmark dataset from the ``materialyze/matcalc-bench`` Hugging
    Face dataset. Files are cached locally by ``huggingface_hub``.

    Args:
        name: Benchmark JSON archive filename (e.g. ``*.json.gz``).

    Returns:
        List of entries decoded with ``MontyDecoder`` (typically dicts).

    Raises:
        huggingface_hub.errors.EntryNotFoundError: If the file does not exist
            in the dataset.
    """
    local_path = hf_hub_download(
        repo_id=BENCHMARK_HF_REPO_ID,
        filename=name,
        repo_type="dataset",
        cache_dir=str(BENCHMARK_DATA_DIR),
    )
    with gzip.open(local_path, "rt", encoding="utf-8") as f:
        return json.load(f, cls=MontyDecoder)


def _check_checkpoint_ids(loaded_ids: list, expected_ids: list, path: Path) -> None:
    """Ensure rows loaded from a checkpoint are a prefix of the benchmark rows (same ids, same order).

    Args:
        loaded_ids: Index values of the rows loaded from the checkpoint.
        expected_ids: Index values of all benchmark rows, in run order.
        path: Checkpoint path (for the error message).

    Raises:
        ValueError: If the checkpoint does not match the current benchmark (e.g., stale file from a run with a
            different dataset, ``n_samples`` or ``seed``).
    """
    if loaded_ids != expected_ids[: len(loaded_ids)]:
        raise ValueError(
            f"Checkpoint {path} does not match this benchmark: its {len(loaded_ids)} rows are not the first rows "
            f"of the current benchmark (of {len(expected_ids)}). It was likely written by a run with a different "
            "dataset, n_samples or seed. Delete it or use a different checkpoint_file."
        )


class CheckpointFile:
    """
    Represents a checkpoint file system management utility.

    This class provides mechanisms to manage and process a file path and its
    associated actions such as loading and saving data. It ensures standardized
    path handling through the use of `Path` objects, enables loading checkpoint
    data from a file, and facilitates the saving of resulting data.

    Attributes:
        path: Checkpoint file path as ``pathlib.Path``.
    """

    def __init__(
        self,
        path: str | Path,
    ) -> None:
        """
        Represents an initialization process for handling a filesystem path. The
        provided path is converted into a `Path` object for standardized path
        management in the application.

        Args:
            path: Filesystem path as str or ``Path``.
        """
        self.path = Path(path)

    def load(self, *args: list) -> tuple:
        """
        Loads checkpoint data from a specified path if it exists, returning the loaded entries along with
        remaining portions of the given input arguments.

        The method checks if the file path exists, and if so, it loads data from the specified
        file using a predefined `loadfn` function. It logs the number of loaded entries and
        returns the successfully loaded entries alongside sliced input arguments based on the
        number of loaded entries. If the file path does not exist, it returns empty results
        and the original input arguments unchanged.

        Args:
            *args: Additional list arguments aligned with checkpoint rows (sliced after load).

        Returns:
            Tuple ``(loaded_rows, *tail_slices)``; ``loaded_rows`` is empty if missing file.
        """
        if self.path.exists():
            results = loadfn(self.path)
            logger.info("Loaded %d entries from %s...", len(results), self.path)
            return results, *[a[len(results) :] for a in args]
        return [], *args

    def save(self, results: list[dict[str, Any]]) -> None:
        """
        Saves a list of results at the specified checkpoint location.

        Args:
            results: Rows to serialize to the checkpoint path.
        """
        logger.info("Saving %d entries to %s...", len(results), self.path)
        # Write to a temporary file with the same extension(s) and atomically move it into place, so that an
        # interruption mid-write never leaves a truncated checkpoint that cannot be resumed from.
        tmp_path = self.path.with_name(f".tmp.{self.path.name}")
        dumpfn(results, tmp_path)
        tmp_path.replace(self.path)


class Benchmark(metaclass=abc.ABCMeta):
    """
    Abstract base for property benchmarks against published datasets.

    Loads benchmark JSON, builds per-row ground-truth records and structure list, and runs a
    ``PropCalc`` over structures (with optional checkpointing).

    Attributes:
        properties: Target property keys to compare.
        other_fields: Extra benchmark fields copied into each row.
        index_name: Primary key column (e.g. material id).
        structures: ``PropCalc`` inputs in benchmark order.
        kwargs: Kwargs forwarded to ``get_prop_calc``.
        property_rename_map: Optional column renames on the results frame.
        ground_truth: List of dict rows (converted to DataFrame in ``run``).
        calc_input_keys: Entry keys passed to the ``PropCalc`` together with the ``structure``.
        unit_conversion: Factor from the units of the ``PropCalc`` output to those of the reference data.
    """

    calc_input_keys: tuple[str, ...] = ()
    unit_conversion: float = 1.0

    def __init__(
        self,
        benchmark_name: str | Path,
        properties: Sequence[str],
        index_name: str,
        other_fields: tuple = (),
        property_rename_map: dict[str, str] | None = None,
        suffix_ground_truth: str = "DFT",
        n_samples: int | None = None,
        seed: int = 42,
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Args:
            benchmark_name: Remote benchmark filename or local path to JSON.
            properties: Keys to pull from each benchmark entry as targets.
            index_name: Row id field name.
            other_fields: Extra fields to copy into each ground-truth row.
            property_rename_map: Renames applied to result columns.
            suffix_ground_truth: Suffix for reference columns (e.g. ``_DFT``).
            n_samples: Random subsample size, or None for all.
            seed: RNG seed when subsampling.
            **kwargs: Forwarded to ``get_prop_calc``.

        Raises:
            FileNotFoundError: If ``benchmark_name`` is a missing local path.
            ValueError: If entries lack required fields.
        """
        rows = []
        structures = []
        entries = get_benchmark_data(benchmark_name) if isinstance(benchmark_name, str) else loadfn(benchmark_name)
        if n_samples:
            # Use a local RNG so that the global ``random`` state is not modified. This selects exactly the same
            # samples as ``random.seed(seed); random.sample(...)``.
            entries = random.Random(seed).sample(entries, n_samples)  # noqa: S311

        # We will first create a DataFrame from the required components from the raw benchmark entries.
        # We also create the list of structures in the order of the entries.
        for entry in entries:
            row = {k: entry[k] for k in [index_name, *other_fields]}
            for prop in properties:
                row[f"{prop}_{suffix_ground_truth}"] = entry[prop]
            rows.append(row)

            structures.append(self.get_calc_input(entry))

        self.properties = properties
        self.other_fields = other_fields
        self.index_name = index_name
        self.structures = structures
        self.kwargs = kwargs
        self.property_rename_map = property_rename_map or {}
        self.ground_truth = rows

    def get_calc_input(self, entry: dict[str, Any]) -> Any:
        """
        Returns the ``PropCalc`` input of a benchmark entry.

        Args:
            entry: Benchmark entry.

        Returns:
            The ``structure`` of the entry, or, if ``calc_input_keys`` is set, a dict of the ``structure`` and the
            ``calc_input_keys`` present in the entry.
        """
        if not self.calc_input_keys:
            return entry["structure"]
        return {"structure": entry["structure"]} | {k: entry[k] for k in self.calc_input_keys if k in entry}

    @abc.abstractmethod
    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> PropCalc:
        """
        Abstract method to retrieve a property calculation object using the provided calculator and additional
        parameters.
        This method must be implemented by subclasses and will utilize the provided calculator to create a
        `PropCalc` instance, possibly influenced by additional keyword arguments.

        Args:
            calculator: ASE calculator or model name string.
            **kwargs: Merged with ``self.kwargs`` in ``run`` (subclass dependent).

        Returns:
            Configured ``PropCalc`` instance.
        """

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Returns each benchmark property in the units of the reference data, or NaN for each if the result is None.

        Args:
            result: Output dict from ``PropCalc.calc``, or None on failure.
            model_name: Suffix tag for predicted columns.

        Returns:
            ``{property}_{model_name}`` for each benchmark property.
        """
        return {
            f"{p}_{model_name}": result[p] * self.unit_conversion if result is not None else float("nan")
            for p in self.properties
        }

    def prepare_inputs(self, prop_calc: Any, structures: list[Any], n_jobs: int | None) -> list[Any]:  # noqa: ARG002
        """
        Returns the ``PropCalc`` inputs of the entries to be calculated. None gives a NaN row.

        Args:
            prop_calc: ``PropCalc`` from ``get_prop_calc``.
            structures: Inputs of the entries to be calculated, in benchmark order.
            n_jobs: ``joblib`` parallelism.

        Returns:
            ``structures``.
        """
        return structures

    def run(
        self,
        calculator: str | Calculator,
        model_name: str,
        *,
        n_jobs: int | None = -1,
        checkpoint_file: str | Path | None = None,
        checkpoint_freq: int = 1000,
        delete_checkpoint_on_finish: bool = True,
        include_full_results: bool = False,
        **kwargs,  # noqa:ANN003
    ) -> pd.DataFrame:
        """
        Processes a collection of structures using a calculator, saves intermittent
        checkpoints, and returns the results in a DataFrame. This function supports
        parallel computation and allows for error tolerance during processing.

        The function also retrieves a property calculator and utilizes it to calculate
        desired results for the given set of structures. Checkpoints are saved
        periodically based on the specified frequency, ensuring that progress is not
        lost in case of interruptions.

        Args:
            calculator: ASE calculator or universal model name.
            model_name: Label appended to predicted property columns.
            n_jobs: ``joblib`` parallelism for ``calc_many`` (-1 = all cores).
            checkpoint_file: Optional path to resume/save partial results.
            checkpoint_freq: Save checkpoint every this many completed structures.
            delete_checkpoint_on_finish: Remove checkpoint file after success.
            include_full_results: Keep all ``calc`` keys, not only ``properties``.
            **kwargs: Forwarded to ``calc_many`` / calculator.

        Returns:
            DataFrame of ground-truth rows plus model predictions.
        """
        checkpoint = None
        if checkpoint_file:
            checkpoint = CheckpointFile(checkpoint_file)
            results, ground_truth, structures = checkpoint.load(self.ground_truth, self.structures)
            _check_checkpoint_ids(
                [r.get(self.index_name) for r in results],
                [r[self.index_name] for r in self.ground_truth],
                checkpoint.path,
            )
        else:
            results = []
            ground_truth = self.ground_truth
            structures = list(self.structures)

        prop_calc = self.get_prop_calc(calculator, **self.kwargs)
        structures = self.prepare_inputs(prop_calc, structures, n_jobs)
        # We make use of the generator from prop_calc.calc_many to do this in a memory efficient manner.
        # allow_errors typically should be true since some of the calculations may fail.
        for row, d in tqdm(
            zip(ground_truth, prop_calc.calc_many(structures, n_jobs=n_jobs, allow_errors=True, **kwargs), strict=True),
            total=len(structures),
        ):
            r = dict(row)
            r.update(self.process_result(d, model_name))
            if include_full_results and d is not None:
                r.update({k: v for k, v in d.items() if k not in self.properties})

            results.append(r)
            # Also persist the final partial batch if the checkpoint is kept, so that it is complete.
            is_last = len(results) == len(self.ground_truth)
            if checkpoint and (len(results) % checkpoint_freq == 0 or (is_last and not delete_checkpoint_on_finish)):
                checkpoint.save(results)

        if checkpoint and delete_checkpoint_on_finish:
            checkpoint.path.unlink(missing_ok=True)

        results_df = pd.DataFrame(results)
        if self.property_rename_map:

            def _rename_property(col: str) -> str:
                for k, v in self.property_rename_map.items():
                    col = col.replace(k, v)
                return col

            results_df = results_df.rename(columns=_rename_property)
        return results_df


class EquilibriumBenchmark(Benchmark):
    """Equilibrium benchmark: compares relaxed structures and formation energies to reference data."""

    def __init__(
        self,
        index_name: str = "material_id",
        benchmark_name: str | Path = "wbm-random-pbe-equilibrium-2025.1.json.gz",
        folder_name: str = "default_folder",
        perturb_seeds: Sequence[int] | None = None,
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the EquilibriumBenchmark instance with the structure and the formation energy as properties and the
        formula as an additional field.

        Args:
            index_name: Primary key field in benchmark rows.
            benchmark_name: Remote filename or local path to benchmark JSON.
            folder_name: Label for file/artifact grouping.
            perturb_seeds: Seeds of the random perturbation; every structure is relaxed once per seed. None relaxes
                every structure once, unseeded.
            **kwargs: Forwarded to ``Benchmark`` (properties, sampling, etc.).
        """
        self.folder_name = folder_name
        kwargs.setdefault("properties", ("structure", "formation_energy_per_atom"))
        kwargs.setdefault("property_rename_map", {"formation_energy_per_atom": "Eform"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(benchmark_name, index_name=index_name, **kwargs)
        seeds = (None,) if perturb_seeds is None else perturb_seeds
        self.structures = [{"structure": st, "perturb_seed": s} for st in self.structures for s in seeds]
        if perturb_seeds is not None:
            self.ground_truth = [row | {"perturb_seed": s} for row in self.ground_truth for s in perturb_seeds]

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> PropCalc:
        """
        Returns the formation energy calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``EnergeticsCalc`` (defaults ``elemental_refs="MP-PBE"``, ``use_gs_reference=True``,
                ``fmax=0.05``, ``perturb_distance=0.1``, ``relax_structure=False``); ``elemental_refs`` may also be
                ``"MP-r2SCAN"``, ``"MatPES-PBE"``, ``"MatPES-r2SCAN"`` or a dict.

        Returns:
            Configured ``EnergeticsCalc``.
        """
        defaults: dict[str, Any] = {
            "elemental_refs": "MP-PBE",
            "use_gs_reference": True,
            "fmax": 0.05,
            "perturb_distance": 0.1,
            "relax_structure": False,
        }
        return EnergeticsCalc(calculator, **(defaults | kwargs))

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Processes the result dictionary containing final structures and formation energy per atom,
        formats the keys according to the provided model name. If the result is None, default values
        of NaN are returned for final structures or formation energy per atom.

        Args:
            result: ``EnergeticsCalc`` output dict, or None if calculation failed.
            model_name: Suffix for column keys.

        Returns:
            Dict with ``structure_{model_name}`` and ``formation_energy_per_atom_{model_name}``.
        """
        return {
            f"structure_{model_name}": (result["final_structure"] if result is not None else float("nan")),
            f"formation_energy_per_atom_{model_name}": (
                result["formation_energy_per_atom"] if result is not None else float("nan")
            ),
        }

    def prepare_inputs(
        self, energetics_calc: EnergeticsCalc, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> list[dict[str, Any] | None]:
        """
        Returns the ``EnergeticsCalc`` input of each entry, or None where the relaxation failed, and sets the elemental
        references of ``energetics_calc``.

        Args:
            energetics_calc: ``EnergeticsCalc`` whose calculator, relaxation and perturbation settings are used.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the relaxations.

        Returns:
            ``EnergeticsCalc`` inputs in benchmark order, None where the relaxation failed.
        """
        relaxer = RelaxCalc(
            energetics_calc.calculator,
            **{"fmax": energetics_calc.fmax, "optimizer": energetics_calc.optimizer}
            | (energetics_calc.relax_calc_kwargs or {}),
        )
        self._prepare_elemental_refs(relaxer, energetics_calc.elemental_refs, structures, n_jobs)
        energetics_calc.elemental_refs = self.elemental_refs
        distance = energetics_calc.perturb_distance
        seeds = [energetics_calc.perturb_seed if s["perturb_seed"] is None else s["perturb_seed"] for s in structures]
        perturbed = [
            s["structure"] if distance is None else s["structure"].copy().perturb(distance, min_distance=0.0, seed=seed)
            for s, seed in zip(structures, seeds, strict=True)
        ]
        return list(relaxer.calc_many(perturbed, n_jobs=n_jobs, allow_errors=True))

    def run(
        self,
        calculator: str | Calculator,
        model_name: str,
        *,
        n_jobs: int | None = -1,
        checkpoint_file: str | Path | None = None,
        checkpoint_freq: int = 1000,
        delete_checkpoint_on_finish: bool = True,
        include_full_results: bool = False,
        **kwargs,  # noqa:ANN003
    ) -> pd.DataFrame:
        """
        Processes a collection of structures using a calculator, saves intermittent checkpoints,
        and returns the results in a DataFrame. In addition to the base processing performed
        by the parent class, this method computes the Euclidean distance between the relaxed
        structure (obtained from the property calculation) and the reference DFT structure,
        using SiteStatsFingerprint. The computed distance is added as a new column in the
        results DataFrame with the key "distance_{model_name}".

        This function supports parallel computation and allows for error tolerance during processing.
        It retrieves a property calculator and utilizes it to calculate desired results for the given
        set of structures. Checkpoints are saved periodically based on the specified frequency,
        ensuring that progress is not lost in case of interruptions.

        Args:
            calculator: ASE calculator or model name.
            model_name: Label for predicted columns.
            n_jobs: Parallelism for ``calc_many``.
            checkpoint_file: Optional resume path.
            checkpoint_freq: Checkpoint interval (structures).
            delete_checkpoint_on_finish: Remove checkpoint after success.
            include_full_results: Keep full ``calc`` dict keys.
            **kwargs: Forwarded to ``Benchmark.run``.

        Returns:
            Results frame plus ``d_{model_name}`` structure fingerprint distance to DFT.
        """
        results_df = super().run(
            calculator,
            model_name,
            n_jobs=n_jobs,
            checkpoint_file=checkpoint_file,
            checkpoint_freq=checkpoint_freq,
            delete_checkpoint_on_finish=delete_checkpoint_on_finish,
            include_full_results=include_full_results,
            **kwargs,
        )

        ssf = SiteStatsFingerprint(
            CrystalNNFingerprint.from_preset("ops", distance_cutoffs=None, x_diff_weight=0),
            stats=("mean", "std_dev", "minimum", "maximum"),
        )

        def _distance(model: Structure | float | None, dft: Structure | float | None) -> float:
            # Failed calculations yield NaN (not a Structure) in the structure column.
            if not (isinstance(model, Structure) and isinstance(dft, Structure)):
                return np.nan
            try:
                return float(np.linalg.norm(np.array(ssf.featurize(model)) - np.array(ssf.featurize(dft))))
            except Exception as exc:  # noqa: BLE001
                logger.warning("EquilibriumBenchmark: fingerprint failed (%s): %s", type(exc).__name__, exc)
                return np.nan

        results_df[f"d_{model_name}"] = [
            _distance(model, dft)
            for model, dft in zip(results_df[f"structure_{model_name}"], results_df["structure_DFT"], strict=True)
        ]

        return results_df

    def _prepare_elemental_refs(
        self, relaxer: RelaxCalc, refs: dict, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> None:
        """
        Helper function to prepare ground-state reference energies for all elements in the benchmark.

        This method performs the following steps:
        1. Traverse `structures` to collect the set of unique element symbols needed.
        2. For each symbol:
            a. Retrieve its reference structure(s) from `refs`.
            b. Use `relaxer` to relax each structure and calculate the energy.
        3. Populate `self.elemental_refs` as a dict mapping each elemental symbol.

        Args:
            relaxer: ``RelaxCalc`` for the elemental relaxations.
            refs: Elemental references with the reference structures.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the relaxations.
        """
        needed_els = {el.symbol for s in structures for el in s["structure"].composition.elements}
        self.elemental_refs = {}
        for el in needed_els & refs.keys():
            info = refs[el]
            struct_list = [info["structure"]] if not isinstance(info["structure"], list) else info["structure"]
            relaxed = [
                (r["energy"] / r["final_structure"].num_sites, r["is_converged"])
                for r in relaxer.calc_many(struct_list, n_jobs=n_jobs, allow_errors=True)
                if r is not None
            ]
            if not relaxed:
                continue
            median = statistics.median(e for e, _ in relaxed)
            e_coh = abs(info["cohesive_energy_per_atom"])
            self.elemental_refs[el] = {
                "energy_per_atom": min((not conv, e) for e, conv in relaxed if median - e <= e_coh)[1]
            }


class ElasticityBenchmark(Benchmark):
    """
    Represents a benchmark for evaluating and analyzing mechanical properties such as
    bulk modulus and shear modulus for various materials. The benchmark primarily utilizes
    a dataset and provides functionality for property calculation and result processing.

    The class is designed to work with a predefined framework for benchmarking mechanical
    properties. The benchmark dataset contains values such as bulk modulus and shear
    modulus along with additional metadata. This class supports configurability through
    metadata files, index names, and additional benchmark properties. It relies on
    external calculators and utility classes for property computations and result handling.
    """

    def __init__(
        self,
        index_name: str = "mp_id",
        benchmark_name: str | Path = "mp-pbe-elasticity-2025.3.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the ElasticityBenchmark instance by taking benchmark metadata and
        additional configuration parameters. Sets up the benchmark framework with
        specified mechanical properties and metadata.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("bulk_modulus_vrh", "shear_modulus_vrh"))
        kwargs.setdefault("property_rename_map", {"bulk_modulus": "K", "shear_modulus": "G"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> PropCalc:
        """
        Calculates and returns a property calculation object based on the provided
        calculator and optional parameters. This is useful for initializing and
        configuring a property calculation.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``ElasticityCalc`` (default ``fmax`` 0.05).

        Returns:
            Configured ``ElasticityCalc``.
        """
        kwargs.setdefault("fmax", 0.05)
        kwargs.setdefault("units_GPa", True)
        return ElasticityCalc(calculator, **kwargs)

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Processes the result dictionary containing bulk and shear modulus values, adjusts
        them by multiplying with a predefined conversion factor, and formats the keys
        according to the provided model name. If the result is None, default values of
        NaN are returned for both bulk and shear modulus.

        Args:
            result: ``ElasticityCalc`` output or None.
            model_name: Column suffix for predictions.

        Returns:
            K and G in GPa as ``bulk_modulus_vrh_{model}``, ``shear_modulus_vrh_{model}``.
        """
        return {
            f"bulk_modulus_vrh_{model_name}": (result["bulk_modulus_vrh"] if result is not None else float("nan")),
            f"shear_modulus_vrh_{model_name}": (result["shear_modulus_vrh"] if result is not None else float("nan")),
        }


class PhononBenchmark(Benchmark):
    """
    Phonon benchmark: compares the heat capacity per atom at 300 K (configurable index) to reference data.

    Wraps ``PhononCalc`` with benchmark-specific defaults and result extraction. The ``supercell_matrix`` and ``mesh``
    of an entry, if present, are used for that entry.
    """

    calc_input_keys = ("supercell_matrix", "mesh")

    def __init__(
        self,
        index_name: str = "mp_id",
        benchmark_name: str | Path = "alexandria-binary-pbe-phonon-2025.1.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes an instance with specified index and benchmark details.

        This constructor sets up an object with predefined properties such as heat
        capacity and additional fields such as the formula. It supports customizations
        via keyword arguments for further configurations.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("heat_capacity",))
        kwargs.setdefault("property_rename_map", {"heat_capacity": "CV"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )
        key = f"heat_capacity_{kwargs.get('suffix_ground_truth', 'DFT')}"
        for structure, row in zip(self.structures, self.ground_truth, strict=True):
            row[key] /= len(structure["structure"])

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> PropCalc:
        """
        Retrieves a phonon calculation instance based on the given calculator and
        additional keyword arguments.

        This function initializes and returns a `PhononCalc` object using the provided
        calculator instance and any optional keyword arguments to configure the
        calculation further.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``PhononCalc`` (defaults ``fmax=0.05``, ``min_length=15.0`` Å, no phonon YAML,
                ``supercell_matrix=None``, ``mesh=None``).

        Returns:
            ``PhononCalc`` instance.
        """
        kwargs.setdefault("supercell_matrix", None)
        kwargs.setdefault("mesh", None)
        defaults: dict[str, Any] = {"fmax": 0.05, "min_length": 15.0, "write_phonon": False}
        return PhononCalc(calculator, **(defaults | kwargs))

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Processes the result dictionary to extract specific thermal property information for the provided model name.

        Args:
            result: ``PhononCalc`` output dict or None.
            model_name: Column suffix.

        Returns:
            ``heat_capacity_{model_name}`` per atom at 300 K, interpolated on the thermal-properties temperature grid.
        """
        if result is None:
            return {f"heat_capacity_{model_name}": float("nan")}
        thermal_properties = result["thermal_properties"]
        heat_capacity = np.interp(300, thermal_properties["temperatures"], thermal_properties["heat_capacity"])
        return {f"heat_capacity_{model_name}": float(heat_capacity) / len(result["final_structure"])}


class InterfaceBenchmark(Benchmark):
    """
    Interface benchmark: compares the adhesion energy and the interfacial energy of interfaces to reference data.

    The ``structure`` of each entry is a dict with the keys ``interface``, ``film_slab``, ``substrate_slab``,
    ``film_bulk`` and ``substrate_bulk``, where the two slabs are the film and substrate parts of the interface in the
    interface cell. ``InterfaceCalc`` evaluates all five structures with single-point calculations and computes the
    adhesion energy and the interfacial energy as defined there. The reference values and the predictions are in J/m^2.
    """

    unit_conversion = eVA2ToJm2

    def __init__(
        self,
        index_name: str = "interface_id",
        benchmark_name: str | Path = "matcalc-pbe-interface-2025.12.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the InterfaceBenchmark instance with the adhesion and interfacial energies as properties and the
        formula as an additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("adhesion_energy", "interfacial_energy"))
        kwargs.setdefault("property_rename_map", {"adhesion_energy": "W_adh", "interfacial_energy": "gamma_int"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> PropCalc:
        """
        Returns the interface calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``InterfaceCalc`` (defaults ``adhesion_energy=True``, ``relax_bulk=False``,
                ``relax_interface=False``, ``relax_slab=False``).

        Returns:
            Configured ``InterfaceCalc``.
        """
        defaults: dict[str, Any] = {
            "adhesion_energy": True,
            "relax_bulk": False,
            "relax_interface": False,
            "relax_slab": False,
        }
        return InterfaceCalc(calculator, **(defaults | kwargs))


class GBBenchmark(Benchmark):
    """
    Grain boundary benchmark: compares grain boundary energies to reference data.

    The ``structure`` of each entry is a dict with the keys ``grain_boundary`` and ``bulk``. The grain boundary cell is
    rescaled to the bulk lattice relaxed with the model before ``GBCalc`` computes its energy. The reference values and
    the predictions are in J/m^2.
    """

    unit_conversion = eVA2ToJm2

    def __init__(
        self,
        index_name: str = "gb_id",
        benchmark_name: str | Path = "crystalium-pbe-gb-2025.9.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the GBBenchmark instance with the grain boundary energy as the property and the formula as an
        additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("grain_boundary_energy",))
        kwargs.setdefault("property_rename_map", {"grain_boundary_energy": "gamma_GB"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> GBCalc:
        """
        Returns the grain boundary calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``GBCalc`` (default ``fmax=0.05``).

        Returns:
            Configured ``GBCalc``.
        """
        kwargs.setdefault("fmax", 0.05)
        return GBCalc(calculator, **kwargs)

    def prepare_inputs(
        self, gb_calc: GBCalc, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> list[dict[str, Any] | None]:
        """
        Returns the ``GBCalc`` input of each entry, or None where the bulk relaxation failed.

        Args:
            gb_calc: ``GBCalc`` whose calculator and relaxation settings are used for the bulk.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the bulk relaxations.

        Returns:
            ``GBCalc`` inputs ``{"grain_boundary": ..., "bulk_energy_per_atom": ...}`` in benchmark order, None where
            the bulk relaxation failed.
        """
        relaxer = RelaxCalc(
            gb_calc.calculator,
            **{
                "fmax": gb_calc.fmax,
                "optimizer": gb_calc.optimizer,
                "max_steps": gb_calc.max_steps,
                "relax_cell": gb_calc.relax_bulk,
                "relax_atoms": gb_calc.relax_bulk,
            }
            | (gb_calc.relax_calc_kwargs or {}),
        )
        bulks: list[Structure] = []
        for structure in structures:
            if structure["bulk"] not in bulks:
                bulks.append(structure["bulk"])
        relaxed: list[tuple[float, float, float] | None] = []
        for bulk, bulk_opt in zip(bulks, relaxer.calc_many(bulks, n_jobs=n_jobs, allow_errors=True), strict=True):
            if bulk_opt is None:
                relaxed.append(None)
                continue
            initial, final = bulk.lattice, bulk_opt["final_structure"].lattice
            if SpacegroupAnalyzer(bulk).get_crystal_system() == "cubic":
                s_a = s_c = sum(final.abc) / sum(initial.abc)
            else:
                s_a = (final.a + final.b) / (initial.a + initial.b)
                s_c = final.c / initial.c
            relaxed.append((bulk_opt["energy"] / len(bulk), s_a, s_c))
        inputs: list[dict[str, Any] | None] = []
        for structure in structures:
            reference = relaxed[bulks.index(structure["bulk"])]
            if reference is None:
                inputs.append(None)
                continue
            energy_per_atom, s_a, s_c = reference
            matrix = structure["grain_boundary"].lattice.matrix
            normal = np.cross(matrix[0], matrix[1])
            normal /= np.linalg.norm(normal)
            projector = np.outer(normal, normal)
            grain_boundary = structure["grain_boundary"].copy()
            grain_boundary.lattice = Lattice(matrix @ (s_a * (np.eye(3) - projector) + s_c * projector))
            inputs.append({"grain_boundary": grain_boundary, "bulk_energy_per_atom": energy_per_atom})
        return inputs


class SurfaceBenchmark(Benchmark):
    """Surface benchmark: compares surface energies to reference data."""

    unit_conversion = eVA2ToJm2

    def __init__(
        self,
        index_name: str = "surface_id",
        benchmark_name: str | Path = "crystalium-pbe-surface-2025.8.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the SurfaceBenchmark instance with the surface energy as the property and the formula as an
        additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("surface_energy",))
        kwargs.setdefault("property_rename_map", {"surface_energy": "gamma_surf"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> SurfaceCalc:
        """
        Returns the surface calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``SurfaceCalc`` (defaults ``fmax=0.05``, ``optimizer="FIRE"``).

        Returns:
            Configured ``SurfaceCalc``.
        """
        kwargs.setdefault("fmax", 0.05)
        kwargs.setdefault("optimizer", "FIRE")
        return SurfaceCalc(calculator, **kwargs)

    def prepare_inputs(
        self, surface_calc: SurfaceCalc, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> list[dict[str, Any] | None]:
        """
        Returns the ``SurfaceCalc`` input of each entry, or None where the bulk relaxation failed.

        Args:
            surface_calc: ``SurfaceCalc`` whose calculator and relaxation settings are used for the bulk.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the bulk relaxations.

        Returns:
            ``SurfaceCalc`` inputs ``{"slab": ..., "bulk_energy_per_atom": ...}`` in benchmark order, None where the
            bulk relaxation failed.
        """
        relaxer = RelaxCalc(
            surface_calc.calculator,
            **{
                "fmax": surface_calc.fmax,
                "optimizer": surface_calc.optimizer,
                "max_steps": surface_calc.max_steps,
                "relax_cell": surface_calc.relax_bulk,
                "relax_atoms": surface_calc.relax_bulk,
            }
            | (surface_calc.relax_calc_kwargs or {}),
        )
        bulks: list[Structure] = []
        for structure in structures:
            if structure["bulk"] not in bulks:
                bulks.append(structure["bulk"])
        relaxed: list[tuple[float, np.ndarray] | None] = []
        for bulk, bulk_opt in zip(bulks, relaxer.calc_many(bulks, n_jobs=n_jobs, allow_errors=True), strict=True):
            if bulk_opt is None:
                relaxed.append(None)
                continue
            deformation = np.linalg.inv(bulk.lattice.matrix) @ bulk_opt["final_structure"].lattice.matrix
            relaxed.append((bulk_opt["energy"] / len(bulk), deformation))
        inputs: list[dict[str, Any] | None] = []
        for structure in structures:
            reference = relaxed[bulks.index(structure["bulk"])]
            if reference is None:
                inputs.append(None)
                continue
            energy_per_atom, deformation = reference
            slab = structure["slab"].copy()
            slab.lattice = Lattice(slab.lattice.matrix @ deformation)
            inputs.append({"slab": slab, "bulk_energy_per_atom": energy_per_atom})
        return inputs


class BarrierBenchmark(Benchmark):
    """
    Barrier benchmark: compares migration barriers to reference data.

    The ``structure`` of each entry is a dict with the keys ``image00``, ``image01``, ... holding the images of one
    path in order, endpoints included. Following the protocol of the nebDFT2k benchmark, the two endpoints are
    relaxed and the band is optimized by ``NEBCalc``, and the barrier is the highest minus the lowest image energy. The
    barrier is NaN if the largest force component on the band or on the two endpoints is not below ``fmax``. The
    reference values and the predictions are in eV.
    """

    def __init__(
        self,
        index_name: str = "edge_id",
        benchmark_name: str | Path = "nebdft2k-pbe-barrier-2025.8.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the BarrierBenchmark instance with the migration barrier as the property.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("migration_barrier",))
        kwargs.setdefault("property_rename_map", {"migration_barrier": "E_m"})
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> NEBCalc:
        """
        Returns the nudged elastic band calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``NEBCalc`` (defaults ``optimizer="FIRE"``, ``max_steps=100``, ``k=5.0``).

        Returns:
            Configured ``NEBCalc``.
        """
        defaults: dict[str, Any] = {"optimizer": "FIRE", "max_steps": 100, "k": 5.0}
        return NEBCalc(calculator, **(defaults | kwargs))

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Computes the barrier and the largest force component on the band. If the result is None, both are NaN.

        Args:
            result: ``NEBCalc`` output or None.
            model_name: Column suffix for predictions.

        Returns:
            ``migration_barrier_{model_name}`` in eV and ``max_force_{model_name}`` in eV/A.
        """
        if result is None:
            return {f"migration_barrier_{model_name}": float("nan"), f"max_force_{model_name}": float("nan")}
        energies = result["mep"].energies
        return {
            f"migration_barrier_{model_name}": float(max(energies) - min(energies)),
            f"max_force_{model_name}": float(np.abs(result["forces"]).max()),
        }

    def run(self, calculator: str | Calculator, model_name: str, **kwargs: Any) -> pd.DataFrame:
        """
        Runs the benchmark with ``calculator``.

        Args:
            calculator: ASE calculator or model name.
            model_name: Label for predicted columns.
            **kwargs: Forwarded to ``Benchmark.run``.

        Returns:
            DataFrame of ground-truth rows plus model predictions.
        """
        neb_calc = self.get_prop_calc(calculator, **self.kwargs)
        inputs, endpoint_forces = self._relax_endpoints(neb_calc, kwargs.get("n_jobs", -1))
        stored, self.structures = self.structures, inputs
        try:
            results_df = super().run(neb_calc.calculator, model_name, **kwargs)
        finally:
            self.structures = stored
        max_force = np.maximum(results_df.pop(f"max_force_{model_name}"), endpoint_forces)
        results_df.loc[~(max_force < neb_calc.fmax), f"E_m_{model_name}"] = np.nan
        return results_df

    def _relax_endpoints(
        self, neb_calc: NEBCalc, n_jobs: int | None
    ) -> tuple[list[dict[str, Any] | None], list[float]]:
        """
        Returns the ``NEBCalc`` input of each entry and the largest force component on its two relaxed endpoints.

        Args:
            neb_calc: ``NEBCalc`` whose calculator and optimizer settings are used for the endpoints.
            n_jobs: ``joblib`` parallelism for the endpoint relaxations.

        Returns:
            The images with the two endpoints relaxed, and the largest force component on these endpoints in eV/A, both
            in benchmark order; None and NaN where an endpoint relaxation failed.
        """
        relaxer = RelaxCalc(
            neb_calc.calculator,
            optimizer=neb_calc.optimizer,
            fmax=neb_calc.fmax,
            max_steps=neb_calc.max_steps,
            relax_cell=False,
        )
        paths = [[images[key] for key in sorted(images, key=_natural_key)] for images in self.structures]
        endpoints = [image for path in paths for image in (path[0], path[-1])]
        relaxed = list(relaxer.calc_many(endpoints, n_jobs=n_jobs, allow_errors=True))
        inputs: list[dict[str, Any] | None] = []
        endpoint_forces: list[float] = []
        for path, start, end in zip(paths, relaxed[::2], relaxed[1::2], strict=True):
            if start is None or end is None:
                inputs.append(None)
                endpoint_forces.append(float("nan"))
                continue
            images = [start["final_structure"], *path[1:-1], end["final_structure"]]
            inputs.append({f"image{i:02d}": image for i, image in enumerate(images)})
            endpoint_forces.append(float(max(np.abs(start["forces"]).max(), np.abs(end["forces"]).max())))
        return inputs, endpoint_forces


class DiffusionBenchmark(Benchmark):
    """
    Diffusion benchmark: compares ionic conductivities from molecular dynamics to reference data.

    As in the MVL-batt reference simulations, each structure is simulated in the NVT ensemble at its reference
    temperature. The diffusivity of the mobile ion is obtained from its mean-squared displacement with
    pymatgen-analysis-diffusion, and the conductivity is NaN if the slope of the mean-squared displacement is not
    positive.
    """

    calc_input_keys = ("specie", "temperature")

    def __init__(
        self,
        index_name: str = "simulation_id",
        benchmark_name: str | Path = "mvl-batt-pbe-diffusion-2025.5.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the DiffusionBenchmark instance with the ionic conductivity as the property and the formula as an
        additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("ionic_conductivity",))
        kwargs.setdefault("property_rename_map", {"ionic_conductivity": "sigma"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> DiffusionCalc:
        """
        Returns the diffusion calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``DiffusionCalc`` (defaults ``specie=None``, ``temperature=None``,
                ``relax_structure=False``, ``timestep=1.0``, ``steps=110_000``, ``loginterval=10``,
                ``equilibration_frames=1000``, ``seed=42``, ``set_zero_rotation=True``).

        Returns:
            Configured ``DiffusionCalc``.
        """
        defaults: dict[str, Any] = {
            "specie": None,
            "temperature": None,
            "relax_structure": False,
            "timestep": 1.0,
            "steps": 110_000,
            "loginterval": 10,
            "equilibration_frames": 1000,
            "seed": 42,
            "set_zero_rotation": True,
        }
        return DiffusionCalc(calculator, **(defaults | kwargs))

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Extracts the ionic conductivity. If the result is None, it is NaN.

        Args:
            result: ``DiffusionCalc`` output or None.
            model_name: Column suffix for predictions.

        Returns:
            ``ionic_conductivity_{model_name}`` in mS/cm.
        """
        # DiffusionAnalyzer clamps a non-positive slope to 1e-15 A^2/fs, i.e. a diffusivity of 1e-15 / 60 cm^2/s.
        if result is None or result["diffusivity"] <= 1e-15 / 60:
            return {f"ionic_conductivity_{model_name}": float("nan")}
        return {f"ionic_conductivity_{model_name}": result["conductivity"]}


class QHABenchmark(Benchmark):
    """QHA benchmark: compares the thermal expansion coefficient and the bulk modulus at 300 K to reference data."""

    calc_input_keys = ("scale_factors", "supercell_matrix", "mesh")

    def __init__(
        self,
        index_name: str = "material_id",
        benchmark_name: str | Path = "matcalc-pbe-qha-2025.9.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the QHABenchmark instance with the thermal expansion coefficient and the bulk modulus as properties
        and the formula as an additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("thermal_expansion_coefficient", "bulk_modulus"))
        kwargs.setdefault(
            "property_rename_map",
            {"thermal_expansion_coefficient": "alpha_V", "bulk_modulus": "K_T", "gruneisen_parameter": "gamma"},
        )
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> QHACalc:
        """
        Returns the QHA calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``QHACalc`` (defaults ``scale_factors=None``, ``allow_shape_change=False``,
                ``relax_structure=False``, ``store_ha_phonon=False``, ``relax_calc_kwargs={"fix_symmetry": True,
                "symprec": 1e-5}``, ``phonon_calc_kwargs={"atom_disp": 0.01, "supercell_matrix": None,
                "mesh": None}``). ``relax_calc_kwargs`` and ``phonon_calc_kwargs`` are merged into their defaults.

        Returns:
            Configured ``QHACalc``.
        """
        defaults: dict[str, Any] = {
            "scale_factors": None,
            "allow_shape_change": False,
            "relax_structure": False,
            "store_ha_phonon": False,
            "relax_calc_kwargs": {"fix_symmetry": True, "symprec": 1e-5},
            "phonon_calc_kwargs": {"atom_disp": 0.01, "supercell_matrix": None, "mesh": None},
        }
        for key in ("relax_calc_kwargs", "phonon_calc_kwargs"):
            kwargs[key] = defaults[key] | kwargs.get(key, {})
        return QHACalc(calculator, **(defaults | kwargs))

    def process_result(self, result: dict | None, model_name: str) -> dict:
        """
        Returns each benchmark property at 300 K, the thermal expansion coefficient in 1e-6/K, or NaN for each if the
        result is None.

        Args:
            result: ``QHACalc`` output or None.
            model_name: Column suffix for predictions.

        Returns:
            ``{property}_{model_name}`` for each benchmark property.
        """
        if result is not None:
            values = {
                "thermal_expansion_coefficient": result["thermal_expansion_coefficients"] * 1e6,
                "bulk_modulus": result["bulk_modulus_P"],
                "gruneisen_parameter": result["gruneisen_parameters"],
            }
            result = {p: float(np.interp(300, result["temperatures"], v)) for p, v in values.items()}
        return super().process_result(result, model_name)

    def prepare_inputs(
        self, qha_calc: QHACalc, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> list[dict[str, Any] | None]:
        """
        Returns the ``QHACalc`` input of each entry with the relaxed structure, or None where the relaxation failed.

        Args:
            qha_calc: ``QHACalc`` whose calculator and relaxation settings are used.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the relaxations.

        Returns:
            ``QHACalc`` inputs in benchmark order, None where the relaxation failed.
        """
        relaxer = RelaxCalc(
            qha_calc.calculator,
            **{"fmax": qha_calc.fmax, "optimizer": qha_calc.optimizer, "max_steps": qha_calc.max_steps}
            | (qha_calc.relax_calc_kwargs or {}),
        )
        relaxed = relaxer.calc_many([s["structure"] for s in structures], n_jobs=n_jobs, allow_errors=True)
        return [
            None if result is None else structure | {"structure": result["final_structure"]}
            for structure, result in zip(structures, relaxed, strict=True)
        ]


class KappaBenchmark(Benchmark):
    """Thermal conductivity benchmark: compares lattice thermal conductivities at 300 K to reference data."""

    calc_input_keys = ("fc2_supercell", "fc3_supercell", "mesh_numbers")

    def __init__(
        self,
        index_name: str = "mp_id",
        benchmark_name: str | Path = "phonondb-pbe-kappa-2025.8.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the KappaBenchmark instance with the thermal conductivity as the property and the formula as an
        additional field.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("thermal_conductivity",))
        kwargs.setdefault("property_rename_map", {"thermal_conductivity": "kappa"})
        kwargs.setdefault("other_fields", ("formula",))
        super().__init__(
            benchmark_name,
            index_name=index_name,
            **kwargs,
        )

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> Phonon3Calc:
        """
        Returns the thermal conductivity calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``Phonon3Calc`` (defaults ``fmax=0.05``, ``relax_calc_kwargs={"max_steps": 5000}``,
                ``t_min=300``, ``t_max=300``, ``disp_kwargs={"distance": 0.03}``,
                ``thermal_conductivity_kwargs={"is_isotope": True, "transport_type": "SMM19"}``, and None for
                ``fc2_supercell``, ``fc3_supercell`` and ``mesh_numbers``).

        Returns:
            Configured ``Phonon3Calc``.
        """
        defaults: dict[str, Any] = {
            "fc2_supercell": None,
            "fc3_supercell": None,
            "mesh_numbers": None,
            "fmax": 0.05,
            "relax_calc_kwargs": {"max_steps": 5000},
            "t_min": 300,
            "t_max": 300,
            "disp_kwargs": {"distance": 0.03},
            "thermal_conductivity_kwargs": {"is_isotope": True, "transport_type": "SMM19"},
        }
        return Phonon3Calc(calculator, **(defaults | kwargs))


class AdsorptionBenchmark(Benchmark):
    """Adsorption benchmark: compares adsorption energies to reference data."""

    def __init__(
        self,
        index_name: str = "reaction_id",
        benchmark_name: str | Path = "cmr-pbe-adsorption-2026.1.json.gz",
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Initializes the AdsorptionBenchmark instance with the adsorption energy as the property.

        Args:
            index_name: Primary key field name.
            benchmark_name: Remote filename or local benchmark path.
            **kwargs: Forwarded to ``Benchmark``.
        """
        kwargs.setdefault("properties", ("adsorption_energy",))
        kwargs.setdefault("property_rename_map", {"adsorption_energy": "E_ads"})
        super().__init__(benchmark_name, index_name=index_name, **kwargs)

    def get_prop_calc(self, calculator: str | Calculator, **kwargs: Any) -> AdsorptionCalc:
        """
        Returns the adsorption calculator used for the benchmark.

        Args:
            calculator: ASE calculator or model name.
            **kwargs: Merged into ``AdsorptionCalc`` (defaults ``relax_adslab=False``, ``relax_slab=False``,
                ``relax_adsorbate=False``).

        Returns:
            Configured ``AdsorptionCalc``.
        """
        defaults: dict[str, Any] = {"relax_adslab": False, "relax_slab": False, "relax_adsorbate": False}
        return AdsorptionCalc(calculator, **(defaults | kwargs))

    def prepare_inputs(
        self, adsorption_calc: AdsorptionCalc, structures: list[dict[str, Any]], n_jobs: int | None
    ) -> list[dict[str, Any] | None]:
        """
        Returns the ``AdsorptionCalc`` input of each entry, or None where a gas-phase reference failed.

        Args:
            adsorption_calc: ``AdsorptionCalc`` whose calculator and adsorbate relaxation settings are used for the
                molecules.
            structures: Inputs of the entries to be calculated.
            n_jobs: ``joblib`` parallelism for the gas-phase references.

        Returns:
            ``AdsorptionCalc`` inputs in benchmark order, None where a gas-phase reference failed.
        """
        molecules: list[Structure] = []
        for structure in structures:
            for molecule, _ in structure["gas_references"]:
                if molecule not in molecules:
                    molecules.append(molecule)
        relaxer = RelaxCalc(
            adsorption_calc.calculator,
            **{
                "fmax": adsorption_calc.fmax,
                "optimizer": adsorption_calc.optimizer,
                "max_steps": adsorption_calc.max_steps,
                "relax_cell": False,
                "relax_atoms": adsorption_calc.relax_adsorbate,
            }
            | (adsorption_calc.relax_calc_kwargs or {}),
        )
        energies = [
            None if r is None else r["energy"] for r in relaxer.calc_many(molecules, n_jobs=n_jobs, allow_errors=True)
        ]
        inputs: list[dict[str, Any] | None] = []
        for structure in structures:
            references = [(energies[molecules.index(molecule)], c) for molecule, c in structure["gas_references"]]
            if any(energy is None for energy, _ in references):
                inputs.append(None)
                continue
            adsorbate = Molecule.from_sites(structure["adslab"][len(structure["slab"]) :])
            inputs.append(
                structure
                | {
                    "adsorbate": adsorbate,
                    "final_adsorbate": adsorbate,
                    "adsorbate_energy": sum(c * energy for energy, c in references),
                }
            )
        return inputs


class SofteningBenchmark:
    """
    A benchmark for the systematic softening of a PES, as described in:
        B. Deng, et al. npj Comput. Mater. 11, 9 (2025).
        doi: 10.1038/s41524-024-01500-6
    The dataset used here can be found in figshare through:
        https://figshare.com/articles/dataset/WBM_high_energy_states/27307776?file=50005317
    This benchmark essentially performs static calculation on pre-sampled high-energy
    PES configurations, and then compare the systematic underestimation of forces
    predicted between GGA-DFT and the provided force field.
    """

    def __init__(
        self,
        benchmark_name: str | Path = "wbm-high-energy-states.json.gz",
        index_name: str = "wbm_id",
        n_samples: int | None = None,
        seed: int = 42,
        **kwargs,  # noqa:ANN003
    ) -> None:
        """
        Args:
            benchmark_name: Remote filename or local path to high-energy-state dataset.
            index_name: Id field name for each material block.
            n_samples: Optional random subset of material keys.
            seed: RNG seed for subsampling.
            **kwargs: Stored on ``self.kwargs`` for extensions.
        """
        self.index_name = index_name
        raw: Any = get_benchmark_data(benchmark_name) if isinstance(benchmark_name, str) else loadfn(benchmark_name)
        if not isinstance(raw, dict):
            raise TypeError(
                "SofteningBenchmark expects a dict dataset (material_id -> frames); "
                f"got {type(raw).__name__} from {benchmark_name!r}."
            )
        self.data: dict[str, Any] = raw
        if n_samples:
            self.material_ids = random.Random(seed).sample(list(self.data.keys()), n_samples)  # noqa: S311
        else:
            self.material_ids = list(self.data.keys())
        self.kwargs = kwargs

    @staticmethod
    def get_linear_fitted_slope(x: list | np.ndarray, y: list | np.ndarray) -> float:
        """
        Linear least-squares slope for ``y ≈ a x`` (proportional fit).

        Args:
            x: Reference force components (flattened).
            y: Predicted force components (flattened).

        Returns:
            Fitted proportionality constant ``a``.
        """
        x = np.array(x).flatten()
        y = np.array(y).flatten()

        def linear_model(x: float, a: float) -> float:
            return a * x

        popt, _ = curve_fit(linear_model, x, y)
        return popt[0]

    @classmethod
    def _calc_material(
        cls, material_id: str, frames: dict[str, Any], calculator: Calculator, model_name: str
    ) -> tuple[dict, str | None]:
        """
        Evaluate the forces of all frames of one material and fit the softening scale.

        Args:
            material_id: Id of the material.
            frames: Frames of the material, each with a ``structure`` and its DFT forces ``vasp_f``.
            calculator: ASE calculator for force evaluation.
            model_name: Column suffix for softening scale.

        Returns:
            Row with ``material_id``, ``formula``, ``softening_scale_{model_name}`` and ``raw_force_predictions``,
            and the error message; if the calculation fails, the last two entries of the row are ``None`` (and
            ``formula`` too if ``frames`` is empty).
        """
        error = None
        formula = None

        try:
            # Inside the try so that an empty ``frames`` is reported as a failed material instead of aborting the run.
            formula = next(iter(frames.values()))["structure"].composition.reduced_formula
            force_ground_truth, force_prediction = [], []
            for frame in frames.values():
                r = run_pes_calc(frame["structure"], calculator)
                forces = r.forces.tolist()
                force_prediction.append(forces)
                force_ground_truth.append(frame["vasp_f"])

            softening_scale = cls.get_linear_fitted_slope(force_ground_truth, force_prediction)
        except Exception as exc:  # noqa: BLE001
            error = f"({type(exc).__name__}): {exc}"
            softening_scale = None
            force_prediction = None

        row = {
            "material_id": material_id,
            "formula": formula,
            f"softening_scale_{model_name}": softening_scale,
            "raw_force_predictions": force_prediction,
        }
        return row, error

    def run(
        self,
        calculator: Calculator,
        model_name: str,
        checkpoint_file: str | Path | None = None,
        checkpoint_freq: int = 10,
        *,
        n_jobs: int | None = None,
        delete_checkpoint_on_finish: bool = False,
        include_full_results: bool = False,
    ) -> pd.DataFrame:
        """
        Process all the material ids by
        1. calculate the forces on all the sampled structures.
        2. perform a linear fit on the predicted forces w.r.t. provided DFT forces.
        3. returning the fitted slopes as the softening scales.

        Args:
            calculator: ASE calculator for force evaluation.
            model_name: Column suffix for softening scale.
            checkpoint_file: Optional resume path.
            checkpoint_freq: Checkpoint every N materials completed.
            n_jobs: ``joblib`` worker count for evaluating the materials in parallel; ``None`` uses joblib defaults.
                With ``n_jobs > 1`` the calculator is pickled into every task, so it must be picklable (some
                LAMMPS-backed calculators are not) and each task pays for a full model serialization. Prefer
                ``n_jobs=1`` on GPU.
            delete_checkpoint_on_finish: Remove the checkpoint file once every material has been processed, including
                when some materials failed. Failed materials are stored in the checkpoint with
                ``softening_scale=None`` and are not retried on resume, so keeping the checkpoint would not retry them.
            include_full_results: Keep ``raw_force_predictions`` column when True.

        Returns:
            DataFrame with per-material softening scale and metadata.
        """
        checkpoint = None
        results = []
        material_ids = self.material_ids
        if checkpoint_file:
            checkpoint = CheckpointFile(checkpoint_file)
            results, material_ids = checkpoint.load(self.material_ids)
            _check_checkpoint_ids([r.get("material_id") for r in results], self.material_ids, checkpoint.path)

        cap = _worker_thread_cap(n_jobs, {})
        with parallel_config(backend="loky", inner_max_num_threads=cap) if cap else nullcontext():
            rows = Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(self._calc_material)(material_id, self.data[material_id], calculator, model_name)
                for material_id in material_ids
            )
            # Consume the generator inside the ``parallel_config`` block so that the backend settings apply throughout.
            for material_id, (row, error) in zip(material_ids, rows, strict=True):
                if error:
                    logger.warning("SofteningBenchmark: failed for material_id=%s %s", material_id, error)
                results.append(row)
                if checkpoint and (len(results) % checkpoint_freq == 0 or material_id == self.material_ids[-1]):
                    checkpoint.save(results)

        if checkpoint and delete_checkpoint_on_finish:
            checkpoint.path.unlink(missing_ok=True)

        if include_full_results:
            results_df = pd.DataFrame(results)
        else:
            results_df = pd.DataFrame(
                [{k: v for k, v in res.items() if k != "raw_force_predictions"} for res in results]
            )
        return results_df


class BenchmarkSuite:
    """
    Represents a suite for handling and executing a list of benchmarks. This class is designed
    for the comprehensive execution and management of benchmarks with support for configurable
    parallel computation and checkpointing.

    The purpose of this class is to facilitate the execution of multiple benchmarks using
    various computational models (calculators) while enabling efficient resource utilization
    and result aggregation. It supports checkpointing to handle long computations reliably.

    Attributes:
        benchmarks: Sequence of ``Benchmark`` (or compatible) instances.
    """

    def __init__(self, benchmarks: list) -> None:
        """
        Args:
            benchmarks: Benchmark objects to run in sequence.
        """
        self.benchmarks = benchmarks

    def run(
        self,
        calculators: dict[str, Calculator],
        *,
        n_jobs: int | None = -1,
        checkpoint_freq: int = 1000,
        delete_checkpoint_on_finish: bool = True,
    ) -> list[pd.DataFrame]:
        """
        Executes benchmarks using the provided calculators and combines the results into a
        list of dataframes. Each benchmark runs for all models provided by calculators, collecting
        individual results and joining columns without duplicate reference fields.

        Args:
            calculators: Map of model label to ASE calculator.
            n_jobs: Parallelism forwarded to each ``benchmark.run``.
            checkpoint_freq: Checkpoint interval per benchmark run.
            delete_checkpoint_on_finish: Remove per-model checkpoint files when done.

        Returns:
            One combined DataFrame per benchmark (joined across models).
        """
        all_results = []
        for benchmark in self.benchmarks:
            results: list[pd.DataFrame] = []
            for model_name, calculator in calculators.items():
                chkpt_file = f"{benchmark.__class__.__name__}_{model_name}.csv"
                result = benchmark.run(
                    calculator,
                    model_name,
                    n_jobs=n_jobs,
                    checkpoint_file=chkpt_file,
                    checkpoint_freq=checkpoint_freq,
                    delete_checkpoint_on_finish=delete_checkpoint_on_finish,
                )
                if results:
                    # Remove duplicate DFT columns.
                    todrop = [c for c in result.columns if c in results[0].columns]
                    result = result.drop(todrop, axis=1)
                results.append(result)
            combined = results[0].join(results[1:], validate="one_to_one")
            all_results.append(combined)
        return all_results
