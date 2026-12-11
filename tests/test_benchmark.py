from __future__ import annotations

import itertools
import json
import os
import random
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ase.calculators.emt import EMT
from huggingface_hub.errors import EntryNotFoundError
from monty.serialization import dumpfn, loadfn
from pymatgen.core import Lattice, Structure

import matcalc.benchmark
from matcalc import LAMMPSCalculator, PropCalc, RelaxCalc
from matcalc.backend import is_lammps_backend
from matcalc.benchmark import (
    AdsorptionBenchmark,
    BarrierBenchmark,
    BenchmarkSuite,
    CheckpointFile,
    DiffusionBenchmark,
    ElasticityBenchmark,
    EquilibriumBenchmark,
    GBBenchmark,
    InterfaceBenchmark,
    KappaBenchmark,
    PhononBenchmark,
    QHABenchmark,
    SofteningBenchmark,
    SurfaceBenchmark,
    get_available_benchmarks,
    get_benchmark_data,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ase import Atoms
    from matgl.ext.ase import PESCalculator


class _FakeCalc(PropCalc):
    """Cheap PropCalc returning fixed properties; raises for the calls whose index is in ``fail``."""

    def __init__(self, fail: tuple[int, ...] = ()) -> None:
        self.fail = fail
        self.count = 0

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict[str, Any]:
        i = self.count
        self.count += 1
        if i in self.fail:
            raise RuntimeError("calculation failed")
        result = super().calc(structure)
        return result | {"formation_energy_per_atom": 0.0, "bulk_modulus_vrh": 100.0, "shear_modulus_vrh": 50.0}


def test_available_benchmarks() -> None:
    assert "mp-binary-pbe-elasticity-2025.1.json.gz" in get_available_benchmarks()
    assert "alexandria-binary-pbe-phonon-2025.1.json.gz" in get_available_benchmarks()


def test_get_benchmark_data() -> None:
    d = get_benchmark_data("mp-binary-pbe-elasticity-2025.1.json.gz")
    assert len(d) == 3953
    with pytest.raises(EntryNotFoundError) as _:
        get_benchmark_data("bad_url")


# Benchmarks run with n_jobs=1: under pytest-xdist the default n_jobs=-1 spawns loky workers that each reload the
# model and compete with the other xdist workers for the CI runner's 4 vCPUs (test_phonon_benchmark: 503 s on CI).
# Parallel calc_many is covered in test_base.py and test_chain.py.
def test_equilibrium_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = EquilibriumBenchmark(seed=1, n_samples=2, perturb_seeds=(0, 1), elemental_refs="MatPES-PBE")
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 4
    assert results["perturb_seed"].tolist() == [0, 1, 0, 1]
    assert results["d_toy"].mean() == pytest.approx(0.3303, abs=1e-1)
    assert np.abs(results["Eform_toy"] - results["Eform_DFT"]).mean() == pytest.approx(0.0087, abs=1e-1)


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_equilibrium_benchmark_emt(tmp_path: Path) -> None:
    cu = Structure(Lattice.cubic(3.6), ["Cu"] * 4, [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    si = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    path = tmp_path / "equilibrium.json"
    dumpfn(
        [
            {"material_id": m, "formula": st.formula, "structure": st, "formation_energy_per_atom": 0.0}
            for m, st in (("cu", cu), ("si", si))
        ],
        path,
    )
    expanded = cu.copy()
    expanded.scale_lattice(1.3 * cu.volume)
    refs = {
        "Cu": {"structure": [cu, cu.copy().perturb(0.1, seed=0), expanded], "cohesive_energy_per_atom": -1e-6},
        "Si": {"structure": [si], "cohesive_energy_per_atom": -1.0},
    }
    static = {"relax_atoms": False, "relax_cell": False}
    benchmark = EquilibriumBenchmark(
        benchmark_name=path, perturb_seeds=(0, 1), elemental_refs=refs, relax_calc_kwargs=static
    )
    results = benchmark.run(EMT(), "emt", n_jobs=1, include_full_results=True)

    assert results["perturb_seed"].tolist() == [0, 1, 0, 1]
    assert results["is_converged"][:2].tolist() == [False, False]
    relaxer = RelaxCalc(EMT(), **static)
    e_ref = relaxer.calc(expanded)["energy"] / 4
    for seed, (structure, e_form) in enumerate(
        zip(results["structure_emt"][:2], results["Eform_emt"][:2], strict=True)
    ):
        expected = relaxer.calc(cu.copy().perturb(distance=0.1, min_distance=0.0, seed=seed))
        assert not expected["is_converged"]
        assert np.allclose(structure.cart_coords, expected["final_structure"].cart_coords, atol=1e-6)
        assert e_form == pytest.approx(expected["energy"] / 4 - e_ref)
    assert results["Eform_emt"][2:].isna().all()
    assert results["d_emt"][2:].isna().all()


def test_elasticity_benchmark(matpes_calculator: PESCalculator) -> None:
    assert len(ElasticityBenchmark().ground_truth) == 12122

    benchmark = ElasticityBenchmark(benchmark_name="mp-binary-pbe-elasticity-2025.1.json.gz", seed=101, n_samples=3)
    chkpt_file = "checkpoint.json"

    results = benchmark.run(
        matpes_calculator,
        "toy",
        n_jobs=1,
        checkpoint_file=chkpt_file,
        checkpoint_freq=1,
        delete_checkpoint_on_finish=True,
    )

    # Makes sure that checkpoint file is deleted upon completion.
    assert not os.path.exists(chkpt_file)
    assert len(results) == 3
    # Compute MAE
    assert np.abs(results["K_vrh_toy"] - results["K_vrh_DFT"]).mean() == pytest.approx(10.7902612, rel=1e-1)

    results = benchmark.run(
        matpes_calculator,
        "toy",
        n_jobs=1,
        checkpoint_file=chkpt_file,
        checkpoint_freq=1,
        delete_checkpoint_on_finish=False,
        include_full_results=True,
    )

    assert "structure" in results.columns
    assert "elastic_tensor" in results.columns

    assert os.path.exists(chkpt_file)
    results, *_ = CheckpointFile(chkpt_file).load()
    assert len(results) % 3 == 0

    os.remove(chkpt_file)

    expt = ElasticityBenchmark(
        benchmark_name="toher2017-expt-elasticity-2025.6.json.gz",
        properties=("bulk_modulus", "shear_modulus"),
        suffix_ground_truth="expt",
    )
    assert expt.process_result({"bulk_modulus_vrh": 1.0, "shear_modulus_vrh": 2.0}, "toy") == {
        "bulk_modulus_vrh_toy": 1.0,
        "shear_modulus_vrh_toy": 2.0,
    }


def test_phonon_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = PhononBenchmark(seed=1393, n_samples=3)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 3
    assert np.abs(results["CV_toy"] - results["CV_DFT"]).mean() == pytest.approx(0.332, abs=2e-2)


def test_phonon_benchmark_phonondb(matpes_calculator: PESCalculator) -> None:
    benchmark = PhononBenchmark(benchmark_name="phonondb-pbe-phonon-2025.7.json.gz", seed=4, n_samples=2)
    assert [np.diag(s["supercell_matrix"]).tolist() for s in benchmark.structures] == [[4, 4, 4], [5, 5, 3]]
    assert [list(s["mesh"]) for s in benchmark.structures] == [[19, 19, 19], [19, 19, 15]]
    phonon_calc = benchmark.get_prop_calc(matpes_calculator)
    assert phonon_calc.supercell_matrix is None
    assert phonon_calc.mesh is None


def test_interface_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = InterfaceBenchmark(seed=1, n_samples=3)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 3
    assert np.abs(results["W_adh_toy"] - results["W_adh_DFT"]).mean() == pytest.approx(0.2817, abs=1e-2)
    assert np.abs(results["gamma_int_toy"] - results["gamma_int_DFT"]).mean() == pytest.approx(0.0974, abs=1e-2)


def test_gb_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = GBBenchmark(seed=19, n_samples=2)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 2
    assert np.abs(results["gamma_GB_toy"] - results["gamma_GB_DFT"]).mean() == pytest.approx(0.0543, abs=1e-2)


def test_surface_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = SurfaceBenchmark(seed=1073, n_samples=2)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 2
    assert np.abs(results["gamma_surf_toy"] - results["gamma_surf_DFT"]).mean() == pytest.approx(0.0534, abs=1e-2)


def test_adsorption_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = AdsorptionBenchmark(seed=5, n_samples=2)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 2
    assert np.abs(results["E_ads_toy"] - results["E_ads_DFT"]).mean() == pytest.approx(0.0662, abs=1e-4)


def test_barrier_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = BarrierBenchmark(seed=834, n_samples=1)
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 1
    assert np.abs(results["E_m_toy"] - results["E_m_DFT"]).mean() == pytest.approx(0.0430, abs=1e-2)


def test_diffusion_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = DiffusionBenchmark(
        seed=6857, n_samples=1, steps=20, equilibration_frames=0, analyzer_kwargs={"smoothed": False}
    )
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 1
    error = np.abs(np.log10(results["sigma_toy"]) - np.log10(results["sigma_DFT"])).mean()
    assert error == pytest.approx(0.688, abs=1e-2)


def test_qha_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = QHABenchmark(seed=105, n_samples=2)
    assert [np.diag(s["supercell_matrix"]).tolist() for s in benchmark.structures] == [[4, 4, 3], [3, 3, 3]]
    assert [len(s["scale_factors"]) for s in benchmark.structures] == [16, 10]
    qha_calc = benchmark.get_prop_calc(matpes_calculator, phonon_calc_kwargs={"batch_size": 4})
    assert qha_calc.scale_factors is None
    assert qha_calc.phonon_calc_kwargs == {"atom_disp": 0.01, "supercell_matrix": None, "mesh": None, "batch_size": 4}
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 2
    assert np.abs(results["alpha_V_toy"] - results["alpha_V_DFT"]).mean() == pytest.approx(6.554, abs=1e-1)
    assert np.abs(results["K_T_toy"] - results["K_T_DFT"]).mean() == pytest.approx(6.914, abs=1e-1)


def test_qha_benchmark_expt() -> None:
    benchmark = QHABenchmark(
        index_name="mp_id",
        benchmark_name="matcalc-expt-qha-2026.5.json.gz",
        other_fields=(),
        properties=("thermal_expansion_coefficient", "bulk_modulus", "gruneisen_parameter"),
        suffix_ground_truth="expt",
        eos="birch_murnaghan",
        relax_calc_kwargs={"fix_symmetry": False},
        seed=0,
        n_samples=3,
    )
    assert all({"scale_factors", "supercell_matrix"} <= s.keys() and "mesh" not in s for s in benchmark.structures)
    assert all("gruneisen_parameter_expt" in row for row in benchmark.ground_truth)
    qha_calc = benchmark.get_prop_calc(_PLACEHOLDER_CALC, **benchmark.kwargs)
    assert qha_calc.eos == "birch_murnaghan"
    assert qha_calc.relax_calc_kwargs == {"fix_symmetry": False, "symprec": 1e-5}
    assert qha_calc.scale_factors is None


def test_kappa_benchmark(matpes_calculator: PESCalculator) -> None:
    pytest.importorskip("phono3py")
    # seed=139 samples PbTe, one of the cheapest entries (2 atoms in the primitive cell).
    benchmark = KappaBenchmark(seed=139, n_samples=1)
    structure = benchmark.structures[0]
    assert np.diag(structure["fc2_supercell"]).tolist() == [4, 4, 4]
    assert np.diag(structure["fc3_supercell"]).tolist() == [2, 2, 2]
    assert list(structure["mesh_numbers"]) == [19, 19, 19]
    phonon3_calc = benchmark.get_prop_calc(matpes_calculator)
    assert phonon3_calc.fc2_supercell is None
    assert phonon3_calc.fc3_supercell is None
    assert phonon3_calc.mesh_numbers is None
    results = benchmark.run(matpes_calculator, "toy", n_jobs=1)
    assert len(results) == 1
    assert np.abs(results["kappa_toy"] - results["kappa_DFT"]).mean() == pytest.approx(0.9128, abs=1e-2)


def test_softening_benchmark(matpes_calculator: PESCalculator) -> None:
    benchmark = SofteningBenchmark(seed=1, n_samples=3)
    results = benchmark.run(matpes_calculator, "toy", checkpoint_freq=1, checkpoint_file="checkpoint.json")
    assert len(results) == 3
    assert "softening_scale_toy" in results


@pytest.fixture
def softening_dataset(tmp_path: Path, Cu: Structure) -> Path:
    data = {}
    for material_id, shifts, n_ref in [("wbm-1", [0.1, 0.2], 4), ("wbm-2", [0.15, 0.25], 1), ("wbm-3", [0.05, 0.3], 4)]:
        frames = {}
        for i, shift in enumerate(shifts):
            structure = Cu.copy()
            structure.translate_sites([0], [shift, 0, 0], frac_coords=False)
            vasp_f = np.zeros((n_ref, 3))
            vasp_f[0, 0] = -shift
            vasp_f[-1, 0] += shift
            frames[str(i)] = {"structure": structure, "vasp_f": vasp_f.tolist()}
        data[material_id] = frames
    path = tmp_path / "softening.json.gz"
    dumpfn(data, path)
    return path


def test_softening_benchmark_parallel(
    softening_dataset: Path, matpes_calculator: PESCalculator, caplog: pytest.LogCaptureFixture
) -> None:
    calculator = matpes_calculator if is_lammps_backend() else EMT()
    benchmark = SofteningBenchmark(benchmark_name=softening_dataset)
    serial = benchmark.run(calculator, "toy", include_full_results=True)
    caplog.clear()
    parallel = benchmark.run(calculator, "toy", n_jobs=2, include_full_results=True)
    assert "failed for material_id=wbm-2" in caplog.text
    assert list(serial.columns) == ["material_id", "formula", "softening_scale_toy", "raw_force_predictions"]
    assert list(parallel.columns) == list(serial.columns)
    assert list(parallel["material_id"]) == list(serial["material_id"]) == ["wbm-1", "wbm-2", "wbm-3"]
    assert np.isnan(serial["softening_scale_toy"][1])
    assert parallel["softening_scale_toy"].to_numpy() == pytest.approx(
        serial["softening_scale_toy"].to_numpy(), rel=1e-4, nan_ok=True
    )
    assert parallel["raw_force_predictions"][1] is None
    for i in (0, 2):
        assert np.array(parallel["raw_force_predictions"][i]) == pytest.approx(
            np.array(serial["raw_force_predictions"][i]), abs=1e-4
        )


def test_softening_benchmark_checkpoint(softening_dataset: Path, matpes_calculator: PESCalculator) -> None:
    benchmark = SofteningBenchmark(benchmark_name=softening_dataset)
    full = benchmark.run(matpes_calculator, "toy", checkpoint_file="checkpoint.json", checkpoint_freq=2)
    checkpoint = CheckpointFile("checkpoint.json")
    rows, *_ = checkpoint.load()
    assert [r["material_id"] for r in rows] == ["wbm-1", "wbm-2", "wbm-3"]

    rows[0]["softening_scale_toy"] = -1.0
    checkpoint.save(rows[:1])
    resumed = benchmark.run(
        matpes_calculator,
        "toy",
        checkpoint_file="checkpoint.json",
        checkpoint_freq=2,
        delete_checkpoint_on_finish=True,
    )
    assert list(resumed["material_id"]) == ["wbm-1", "wbm-2", "wbm-3"]
    assert resumed["softening_scale_toy"][0] == -1.0
    assert np.isnan(resumed["softening_scale_toy"][1])
    assert resumed["softening_scale_toy"][2] == pytest.approx(full["softening_scale_toy"][2], rel=1e-4)
    assert not checkpoint.path.exists()


def test_softening_benchmark_empty_frames(matpes_calculator: PESCalculator) -> None:
    row, error = SofteningBenchmark._calc_material("wbm-0", {}, matpes_calculator, "toy")  # noqa: SLF001
    assert error is not None
    assert "StopIteration" in error
    assert row == {"material_id": "wbm-0", "formula": None, "softening_scale_toy": None, "raw_force_predictions": None}


def test_softening_benchmark_in_suite(softening_dataset: Path, matpes_calculator: PESCalculator) -> None:
    suite = BenchmarkSuite([SofteningBenchmark(benchmark_name=softening_dataset)])
    results = suite.run({"toy": matpes_calculator}, n_jobs=1)
    assert len(results) == 1
    assert list(results[0]["material_id"]) == ["wbm-1", "wbm-2", "wbm-3"]
    assert np.isfinite(results[0]["softening_scale_toy"][0])
    assert not os.path.exists("SofteningBenchmark_toy.csv")


def test_benchmark_suite(matpes_calculator: PESCalculator) -> None:
    elasticity_benchmark = ElasticityBenchmark(
        seed=101, n_samples=2, benchmark_name="mp-binary-pbe-elasticity-2025.1.json.gz"
    )
    elasticity_benchmark.run(
        matpes_calculator,
        "toy1",
        n_jobs=1,
        checkpoint_freq=1,
        delete_checkpoint_on_finish=False,
    )
    phonon_benchmark = PhononBenchmark(seed=0, n_samples=2)
    suite = BenchmarkSuite(benchmarks=[elasticity_benchmark, phonon_benchmark])
    results = suite.run(
        {"toy1": matpes_calculator, "toy2": matpes_calculator},
        n_jobs=1,
        checkpoint_freq=1,
        delete_checkpoint_on_finish=False,
    )
    for bench, name in itertools.product(["ElasticityBenchmark", "PhononBenchmark"], ["toy1", "toy2"]):
        assert os.path.exists(f"{bench}_{name}.csv")
        os.remove(f"{bench}_{name}.csv")
    assert len(results) == 2
    assert "K_vrh_toy1" in results[0].columns
    assert "K_vrh_toy2" in results[0].columns
    assert "G_vrh_toy1" in results[0].columns
    assert "G_vrh_toy2" in results[0].columns
    assert "CV_toy1" in results[1].columns
    assert "CV_toy2" in results[1].columns


# Stands in for a calculator where nothing is evaluated; unlike EMT, it is valid on both simulation backends and needs
# no LAMMPS installation until it computes something.
_PLACEHOLDER_CALC = LAMMPSCalculator(["pair_style lj/cut 8.0", "pair_coeff * * 0.0104 3.4"])


@pytest.fixture
def local_dataset(tmp_path: Path) -> Path:
    """Small local benchmark file (no network) with the fields used by all Benchmark subclasses."""
    entries = [
        {
            "mp_id": f"mp-{i}",
            "material_id": f"mp-{i}",
            "formula": "Si",
            "structure": Structure(Lattice.cubic(2.7 + 0.01 * i), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
            "bulk_modulus_vrh": 90.0,
            "shear_modulus_vrh": 60.0,
            "heat_capacity": 40.0,
            "formation_energy_per_atom": 0.0,
        }
        for i in range(10)
    ]
    path = tmp_path / "local-bench.json"
    dumpfn(entries, path)
    return path


def test_sampling_does_not_reset_global_rng(local_dataset: Path) -> None:
    random.seed(123)
    expected = random.random()  # noqa: S311
    random.seed(123)
    benchmark = ElasticityBenchmark(benchmark_name=local_dataset, seed=7, n_samples=5)
    assert random.random() == expected  # noqa: S311

    # Same selection as the historical ``random.seed(seed); random.sample(...)``.
    random.seed(7)
    assert [r["mp_id"] for r in benchmark.ground_truth] == [d["mp_id"] for d in random.sample(loadfn(local_dataset), 5)]


def test_checkpoint_mismatch_raises(local_dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ElasticityBenchmark, "get_prop_calc", lambda *_args, **_kwargs: _FakeCalc())
    chkpt = local_dataset.parent / "checkpoint.json"
    CheckpointFile(chkpt).save([{"mp_id": "mp-bogus", "bulk_modulus_vrh_toy": 1.0}])
    benchmark = ElasticityBenchmark(benchmark_name=local_dataset, seed=0, n_samples=3)
    with pytest.raises(ValueError, match="does not match this benchmark"):
        benchmark.run(None, "toy", n_jobs=1, checkpoint_file=chkpt)

    # A checkpoint that is a genuine prefix of this benchmark resumes, and a kept checkpoint is complete.
    CheckpointFile(chkpt).save([{**benchmark.ground_truth[0], "bulk_modulus_vrh_toy": 1.0}])
    results = benchmark.run(
        None, "toy", n_jobs=1, checkpoint_file=chkpt, checkpoint_freq=2, delete_checkpoint_on_finish=False
    )
    assert list(results["K_vrh_toy"]) == [1.0, 100.0, 100.0]
    saved, *_ = CheckpointFile(chkpt).load()
    assert len(saved) == 3


def test_checkpoint_save_is_atomic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.json"
    checkpoint = CheckpointFile(path)
    checkpoint.save([{"a": 1}])

    def _interrupted_dumpfn(_obj: Any, fn: str | Path) -> None:
        with open(fn, "w") as f:
            f.write('[{"a": ')
        raise KeyboardInterrupt

    monkeypatch.setattr(matcalc.benchmark, "dumpfn", _interrupted_dumpfn)
    with pytest.raises(KeyboardInterrupt):
        checkpoint.save([{"a": 1}, {"a": 2}])
    assert json.loads(path.read_text()) == [{"a": 1}]


def test_prop_calc_kwargs_override(local_dataset: Path) -> None:
    # User kwargs must override the benchmark defaults instead of raising "multiple values for keyword argument".
    benchmark = PhononBenchmark(benchmark_name=local_dataset, n_samples=1)
    prop_calc = benchmark.get_prop_calc(_PLACEHOLDER_CALC, fmax=0.1, write_phonon="ph.yaml")
    assert prop_calc.fmax == 0.1
    assert prop_calc.write_phonon == "ph.yaml"

    prop_calc = EquilibriumBenchmark(benchmark_name=local_dataset, n_samples=1).get_prop_calc(
        _PLACEHOLDER_CALC, fmax=0.1, perturb_distance=None
    )
    assert prop_calc.fmax == 0.1
    assert prop_calc.perturb_distance is None


def test_phonon_process_result_temperature_grid(local_dataset: Path) -> None:
    # Heat capacity must be taken at 300 K even on a non-default temperature grid.
    benchmark = PhononBenchmark(benchmark_name=local_dataset, n_samples=1)
    temperatures = np.arange(0, 1001, 50.0)
    result = {
        "final_structure": benchmark.structures[0],
        "thermal_properties": {"temperatures": temperatures, "heat_capacity": 0.1 * temperatures},
    }
    assert benchmark.process_result(result, "toy")["heat_capacity_toy"] == pytest.approx(
        30.0 / len(benchmark.structures[0])
    )
    assert np.isnan(benchmark.process_result(None, "toy")["heat_capacity_toy"])


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_gb_benchmark_rescaling(tmp_path: Path, Cu: Structure) -> None:
    # Strained fcc and hcp Cu with supercells along c in place of grain boundaries. EMT has no parameters for Mg, so
    # the Mg bulk relaxation fails.
    fcc = Cu.copy().scale_lattice(Cu.volume * 0.94)
    hcp = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(2.6, 4.0), ["Cu"], [[1 / 3, 2 / 3, 1 / 4]])
    mg = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(3.2, 5.2), ["Mg"], [[1 / 3, 2 / 3, 1 / 4]])
    entries = [
        {
            "gb_id": i,
            "formula": bulk.reduced_formula,
            "structure": {"grain_boundary": bulk * (1, 1, 3), "bulk": bulk},
            "grain_boundary_energy": 1.0,
        }
        for i, bulk in enumerate((fcc, hcp, mg))
    ]
    path = tmp_path / "gb-bench.json.gz"
    dumpfn(entries, path)

    benchmark = GBBenchmark(benchmark_name=path)
    results = benchmark.run(EMT(), "emt", n_jobs=1, include_full_results=True)
    for i, bulk in enumerate((fcc, hcp)):
        a, b, c = RelaxCalc(EMT(), fmax=0.05).calc(bulk)["final_structure"].lattice.abc
        assert results["final_grain_boundary"][i].lattice.abc == pytest.approx((a, b, 3 * c), rel=1e-3)
        assert results["gamma_GB_emt"][i] == pytest.approx(0, abs=1e-3)
    assert np.isnan(results["gamma_GB_emt"][2])
    assert benchmark.structures[0]["grain_boundary"].lattice == (fcc * (1, 1, 3)).lattice

    results = GBBenchmark(benchmark_name=path, relax_calc_kwargs={"relax_cell": False}).run(
        EMT(), "emt", n_jobs=1, include_full_results=True
    )
    assert results["final_grain_boundary"][0].lattice == (fcc * (1, 1, 3)).lattice


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_surface_benchmark_shared_bulk(tmp_path: Path, Cu: Structure) -> None:
    bulk = Cu.copy().scale_lattice(Cu.volume * 0.94)
    twin = Structure(Lattice(bulk.lattice.matrix * (1 + 1e-15)), bulk.species, bulk.frac_coords)
    assert twin == bulk
    assert not np.array_equal(twin.lattice.matrix, bulk.lattice.matrix)
    entries = [
        {"surface_id": i, "formula": "Cu", "structure": {"slab": bulk * (1, 1, 3), "bulk": b}, "surface_energy": 0.0}
        for i, b in enumerate((bulk, twin))
    ]
    path = tmp_path / "surface-bench.json.gz"
    dumpfn(entries, path)

    benchmark = SurfaceBenchmark(benchmark_name=path)
    inputs = benchmark.prepare_inputs(benchmark.get_prop_calc(EMT()), benchmark.structures, 1)
    assert inputs[0]["bulk_energy_per_atom"] == inputs[1]["bulk_energy_per_atom"]
    assert np.array_equal(inputs[0]["slab"].lattice.matrix, inputs[1]["slab"].lattice.matrix)


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_barrier_benchmark_endpoints(tmp_path: Path, Cu: Structure) -> None:
    # One step does not converge the displaced endpoints. EMT fails for Li.
    images = {"image00": Cu.copy().perturb(0.1, seed=0), "image01": Cu, "image02": Cu.copy().perturb(0.1, seed=1)}
    li_images = {key: image.copy().replace_species({"Cu": "Li"}) for key, image in images.items()}
    entries = [{"edge_id": i, "structure": s, "migration_barrier": 0.1} for i, s in enumerate((images, li_images))]
    path = tmp_path / "barrier-bench.json.gz"
    dumpfn(entries, path)

    benchmark = BarrierBenchmark(benchmark_name=path, max_steps=1)
    results = benchmark.run(EMT(), "emt", n_jobs=1, include_full_results=True)
    assert "converged" not in results
    assert np.isnan(results["E_m_emt"]).all()


def test_diffusion_benchmark_settings(tmp_path: Path, Li2O: Structure, matpes_calculator: PESCalculator) -> None:
    entries = [
        {"simulation_id": 0, "formula": "Li2O", "structure": Li2O, "specie": "Li", "temperature": 600},
        {"simulation_id": 1, "formula": "Li2O", "structure": Li2O, "temperature": 900},
    ]
    path = tmp_path / "diffusion-bench.json.gz"
    dumpfn([entry | {"ionic_conductivity": 1.0} for entry in entries], path)
    benchmark = DiffusionBenchmark(benchmark_name=path)
    assert benchmark.structures == [
        {"structure": Li2O, "specie": "Li", "temperature": 600},
        {"structure": Li2O, "temperature": 900},
    ]
    prop_calc = benchmark.get_prop_calc(matpes_calculator)
    assert (prop_calc.specie, prop_calc.temperature) == (None, None)

    result = {"diffusivity": 1e-9, "conductivity": 3.0}
    assert benchmark.process_result(result, "toy") == {"ionic_conductivity_toy": 3.0}
    assert np.isnan(benchmark.process_result(result | {"diffusivity": 1e-15 / 60}, "toy")["ionic_conductivity_toy"])
    assert np.isnan(benchmark.process_result(None, "toy")["ionic_conductivity_toy"])


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_qha_benchmark_entry_settings(tmp_path: Path, Cu: Structure) -> None:
    # Strained fcc Cu. EMT has no parameters for Li, so the relaxation of the Li entry fails.
    cu = Cu.copy().scale_lattice(Cu.volume * 0.94)
    li = Structure(Lattice.cubic(3.44), ["Li", "Li"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    settings = {"scale_factors": [1.02, 0.98, 0.99, 1.0, 1.01], "supercell_matrix": np.eye(3, dtype=int).tolist()}
    entries = [
        {"material_id": 0, "structure": cu, "mesh": [4, 4, 4], "bulk_modulus": 140.0} | settings,
        {"material_id": 1, "structure": li, "bulk_modulus": 13.0} | settings,
    ]
    path = tmp_path / "qha-bench.json.gz"
    dumpfn(entries, path)

    benchmark = QHABenchmark(benchmark_name=path, properties=("bulk_modulus",), other_fields=(), fmax=0.01)
    results = benchmark.run(EMT(), "emt", n_jobs=1, include_full_results=True)
    relaxed = RelaxCalc(EMT(), fmax=0.01).calc(cu)["final_structure"]
    assert results["scaled_structures"][0][2].volume == pytest.approx(relaxed.volume, rel=1e-3)
    assert results["K_T_emt"][0] > 0
    assert np.isnan(results["K_T_emt"][1])
    assert benchmark.structures[0]["structure"] == cu


@pytest.mark.ase_only(reason="uses ASE's EMT calculator, which has no LAMMPS representation")
def test_adsorption_benchmark_gas_references(tmp_path: Path) -> None:
    coords = [[0, 0, 2], [1.275, 1.275, 3.8], [0, 0, 5.5]]
    adslab = Structure(Lattice.tetragonal(2.55, 20), ["Cu", "Cu", "H"], coords, coords_are_cartesian=True)
    entries = []
    for x in ("H", "F"):
        gas = Structure(Lattice.cubic(15), [x, x], [[7.5, 7.5, 7.1], [7.5, 7.5, 7.9]], coords_are_cartesian=True)
        structure = {"slab": Structure.from_sites(adslab[:2]), "adslab": adslab, "gas_references": [[gas, 0.5]]}
        entries.append({"reaction_id": f"H-Cu-{x}2", "structure": structure, "adsorption_energy": 0.0})
    path = tmp_path / "adsorption-bench.json.gz"
    dumpfn(entries, path)

    results = AdsorptionBenchmark(benchmark_name=path).run(EMT(), "emt", n_jobs=1)
    assert np.isfinite(results["E_ads_emt"][0])
    assert np.isnan(results["E_ads_emt"][1])
