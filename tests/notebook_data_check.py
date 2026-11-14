"""Run regression checks on the real trajectory data used by the docs notebooks.

Run from any directory with::

    python tests/notebook_data_check.py
    python tests/notebook_data_check.py \\
        --reference tests/reference/notebook_data_reference_small.npz
    python tests/notebook_data_check.py --all-orbits --save-reference \\
        tests/reference/notebook_data_reference.npz

By default this uses a small orbit subset so it is suitable for a quick check.
Pass ``--all-orbits`` to process all 100 orbits from ``xv_act_0.npy``.
The reference snapshot stores numeric results plus input checksums and runtime
metadata; it is compared only when ``--reference`` is explicitly supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "source" / "notebooks" / "data"
sys.path.insert(0, str(ROOT / "src"))

import galport  # noqa: E402


DEFAULT_REFERENCE = ROOT / "tests" / "reference" / "notebook_data_reference_small.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "galport").glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _assert_close(name: str, actual: np.ndarray, expected: np.ndarray,
                  rtol: float, atol: float) -> dict[str, float | int]:
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{name}: shape mismatch {actual.shape} != {expected.shape}"
        )
    finite = np.isfinite(actual) & np.isfinite(expected)
    mask_difference = int(np.count_nonzero(np.isfinite(actual) != np.isfinite(expected)))
    if mask_difference:
        raise AssertionError(f"{name}: finite/NaN masks differ")
    if finite.any() and not np.allclose(
            actual[finite], expected[finite], rtol=rtol, atol=atol):
        delta = np.abs(actual[finite] - expected[finite])
        raise AssertionError(
            f"{name}: results differ; max_abs={delta.max():.6g}, "
            f"max_rel={np.max(delta / np.maximum(np.abs(expected[finite]), atol)):.6g}"
        )
    delta = np.abs(actual[finite] - expected[finite])
    return {
        "finite_values": int(finite.sum()),
        "finite_mask_differences": mask_difference,
        "max_abs_difference": float(delta.max()) if delta.size else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-orbits", action="store_true",
                        help="check all 100 trajectories instead of a quick subset")
    parser.add_argument("--jobs", type=int, default=2,
                        help="worker count for parallel equivalence checks (default: 2)")
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument(
        "--save-reference", nargs="?", const=str(DEFAULT_REFERENCE), metavar="PATH",
        help=("save current serial results as a regression baseline; without PATH, "
              "use tests/reference/notebook_data_reference_small.npz"),
    )
    parser.add_argument(
        "--reference", metavar="PATH",
        help="compare current results with a previously saved baseline",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.save_reference and args.reference:
        parser.error("use either --save-reference or --reference, not both")

    started = time.perf_counter()
    raw = np.load(DATA / "xv_act_0.npy", mmap_mode="r")
    t = np.arange(0, 600.125, 0.125)
    if raw.ndim != 3 or raw.shape[2] != 9 or raw.shape[1] != len(t):
        raise AssertionError(
            f"Unexpected notebook data shape {raw.shape}; expected (orbits, {len(t)}, 9)"
        )
    n_orbits = raw.shape[0] if args.all_orbits else min(8, raw.shape[0])
    xv = np.asarray(raw[:n_orbits, :, :6])
    act = np.asarray(raw[:n_orbits, :, 6:9])
    theta_p = np.load(DATA / "phi_p.npy", mmap_mode="r")
    if theta_p.shape != t.shape:
        raise AssertionError(f"phi_p shape {theta_p.shape} does not match time shape {t.shape}")

    report: dict[str, object] = {
        "data": {"shape": list(raw.shape), "dtype": str(raw.dtype),
                 "orbits_checked": n_orbits, "time_samples": len(t)},
        "checks": {},
    }
    checks = report["checks"]
    input_metadata = {
        "schema_version": 1,
        "xv_act_sha256": _sha256(DATA / "xv_act_0.npy"),
        "phi_p_sha256": _sha256(DATA / "phi_p.npy"),
        "galport_source_sha256": _source_sha256(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "orbits_checked": n_orbits,
        "time_samples": len(t),
        "options": {
            "secular": True, "secular_extrema": True,
            "secular_act_freq": True,
            "time_resolution": 5.0,
        },
        "families": ["ILR", "vILR", "uha"],
        "t_out": [100.0, 200.0, 400.0],
        "comparison_rtol": args.rtol,
        "comparison_atol": args.atol,
    }

    # The actions notebook computes this call directly for orbit 7; compare it
    # with the equivalent one-orbit OrbitTools path.
    orbit_idx = min(7, n_orbits - 1)
    options = dict(secular=True, secular_extrema=True,
                   secular_act_freq=True)
    direct = galport.averager.action(t, xv[orbit_idx], act=act[orbit_idx], **options)
    one = galport.OrbitTools(t=t, xv=xv[orbit_idx:orbit_idx + 1],
                             act=act[orbit_idx:orbit_idx + 1])
    via_tools = one.calculate_actions(**options)[0]
    checks["averager_vs_orbittools"] = _assert_close(
        "averager vs OrbitTools", via_tools, direct, args.rtol, args.atol,
    )

    # This mirrors the serial and parallel calculation examples in OrbitTools.ipynb.
    batch = galport.OrbitTools(t=t, xv=xv, act=act)
    serial = batch.calculate_actions(**options, parallel=False)
    parallel = batch.calculate_actions(**options, parallel=True, n_jobs=args.jobs)
    checks["actions_serial_vs_parallel"] = _assert_close(
        "actions serial vs parallel", parallel, serial, args.rtol, args.atol
    )
    if serial.ndim != 3 or serial.shape[0] != n_orbits or serial.shape[2] < 9:
        raise AssertionError(f"Unexpected averaged action result shape: {serial.shape}")

    # Exercise the notebook's three documented resonance families and compare
    # sequential with multiprocessing classification over multiple snapshots.
    t_out = np.array([100.0, 200.0, 400.0])
    classifier = galport.OrbitClassifier(
        batch.t_angles, angles=batch.angles, theta_p=theta_p,
        time_resolution=5.0,
    )
    class_results: dict[str, object] = {}
    reference_arrays: dict[str, np.ndarray] = {"actions": serial}
    for family in ("ILR", "vILR", "uha"):
        serial_class = classifier(t_out=t_out, family=family,
                                  time_around_res=True, amplitude_res=True)
        parallel_class = classifier(t_out=t_out, family=family,
                                    time_around_res=True, amplitude_res=True,
                                    parallel=True, n_jobs=args.jobs)
        if not isinstance(serial_class, tuple):
            raise AssertionError(f"{family}: expected type/amplitude/time result tuple")
        class_results[family] = {
            "types": _assert_close(f"{family} types", parallel_class[0],
                                   serial_class[0], 0, 0),
            "amplitudes": _assert_close(f"{family} amplitudes", parallel_class[1],
                                         serial_class[1], args.rtol, args.atol),
            "resonance_times": _assert_close(f"{family} times", parallel_class[2],
                                              serial_class[2], args.rtol, args.atol),
            "type_counts": {
                str(int(k)): int(v) for k, v in zip(
                    *np.unique(serial_class[0], return_counts=True)
                )
            },
        }
        reference_arrays[f"{family}_types"] = serial_class[0]
        reference_arrays[f"{family}_amplitudes"] = serial_class[1]
        reference_arrays[f"{family}_resonance_times"] = serial_class[2]
    checks["classification_serial_vs_parallel"] = class_results

    if args.save_reference:
        reference_path = Path(args.save_reference).expanduser().resolve()
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            reference_path,
            metadata=np.array(json.dumps(input_metadata, sort_keys=True)),
            **reference_arrays,
        )
        report["reference"] = {"status": "saved", "path": str(reference_path)}
    elif args.reference:
        reference_path = Path(args.reference).expanduser().resolve()
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference file not found: {reference_path}")
        with np.load(reference_path, allow_pickle=False) as reference:
            saved_metadata = json.loads(str(reference["metadata"].item()))
            metadata_fields = (
                "schema_version", "xv_act_sha256", "phi_p_sha256",
                "orbits_checked", "time_samples", "options", "families", "t_out",
            )
            saved_metadata["options"] = {
                key: saved_metadata["options"].get(key)
                for key in input_metadata["options"]
            }
            differences = {
                key: {"reference": saved_metadata.get(key), "current": input_metadata.get(key)}
                for key in metadata_fields
                if saved_metadata.get(key) != input_metadata.get(key)
            }
            if differences:
                raise AssertionError(
                    "Reference input/configuration does not match this run: "
                    + json.dumps(differences, ensure_ascii=False)
                )
            comparisons = {}
            for key, current in reference_arrays.items():
                if key not in reference.files:
                    raise AssertionError(f"Reference is missing result array {key!r}")
                comparisons[key] = _assert_close(
                    f"saved reference: {key}", current, reference[key],
                    args.rtol, args.atol,
                )
        report["reference"] = {
            "status": "matched", "path": str(reference_path),
            "comparisons": comparisons,
            "created_with": {
                key: saved_metadata.get(key) for key in (
                    "comparison_rtol", "comparison_atol",
                    "galport_source_sha256", "python_version", "numpy_version",
                )
            },
        }

    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nRESULT: PASS — notebook data checks completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
