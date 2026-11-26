"""Schema-free receipt and configuration validation for revised runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

CONFIG_FIELDS = frozenset({
    "inputs", "output_dir", "backend", "split", "rows_per_block", "tile_dimension",
    "leaf_dimension", "minimum_free_bytes", "maximum_split_fraction", "minimum_split_fraction",
    "minimum_zero_fraction", "maximum_zero_fraction", "inverse_minimum_free_bytes",
})
INPUT_FIELDS = frozenset({
    "source_h5", "old_tensor_npz", "revised_tensor_npz", "trade_csv", "status_json",
    "world_csv", "form_bridge_csv", "country_mapping_csv", "crosswalk_csv",
    "fao_observations_json", "crop_exposure_csv",
})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_numeric(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def write_json(path: Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, default=json_numeric, allow_nan=False) + "\n", encoding="utf-8")


def read_config(config_path: Path, *, permit_existing_output: bool = False) -> tuple[dict[str, Any], dict[str, Path], Path]:
    path = Path(config_path).resolve()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read revised configuration JSON") from exc
    if not isinstance(config, dict):
        raise ValueError("revised configuration must be a JSON object")
    unknown = set(config) - CONFIG_FIELDS
    if unknown:
        raise ValueError(f"revised configuration contains unsupported fields: {sorted(unknown)}")
    if not {"inputs", "output_dir", "backend"}.issubset(config):
        raise ValueError("revised configuration requires inputs, output_dir and backend")
    if config["backend"] not in {"numpy", "cupy-managed"}:
        raise ValueError("backend must be explicitly numpy or cupy-managed")
    inputs_decl = config["inputs"]
    if not isinstance(inputs_decl, dict) or set(inputs_decl) != INPUT_FIELDS:
        fields = set(inputs_decl) if isinstance(inputs_decl, dict) else set()
        raise ValueError(f"input declarations mismatch; missing={sorted(INPUT_FIELDS - fields)}, extra={sorted(fields - INPUT_FIELDS)}")
    inputs: dict[str, Path] = {}
    for name, entry in inputs_decl.items():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError(f"input {name} must declare exactly path and sha256")
        if not isinstance(entry["path"], str) or not entry["path"].strip():
            raise ValueError(f"input {name} path must be nonempty text")
        expected = entry["sha256"]
        if not isinstance(expected, str) or len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
            raise ValueError(f"input {name} sha256 must be lowercase hexadecimal")
        raw = Path(entry["path"])
        inputs[name] = raw.resolve() if raw.is_absolute() else (path.parent / raw).resolve()
    raw_output = Path(config["output_dir"])
    output = raw_output.resolve() if raw_output.is_absolute() else (path.parent / raw_output).resolve()
    if output == path.parent or output in path.parents:
        raise ValueError("output directory cannot replace the config directory or its parent")
    for name, input_path in inputs.items():
        if output == input_path or input_path in output.parents or output in input_path.parents:
            raise ValueError(f"output directory conflicts with input {name}")
        if not input_path.is_file():
            raise FileNotFoundError(f"declared input does not exist: {name}")
        if sha256_file(input_path) != inputs_decl[name]["sha256"]:
            raise ValueError(f"input SHA-256 mismatch: {name}")
    if output.exists() and not permit_existing_output:
        raise FileExistsError("revised output directory already exists")
    return config, inputs, output


def write_build_receipt(output_dir: Path, inputs: dict[str, Path], output_h5: Path,
                        details: dict[str, Any], checks: dict[str, Any]) -> dict[str, Any]:
    receipt = {
        "receipt_schema": "revised-scenario-run-1",
        "stage": "build",
        "input_sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "output_sha256": sha256_file(output_h5),
        "checks": checks,
        "method": details,
        "output_floor": 1e-3,
        "account_tolerance": {"atol": 1e-8, "rtol": 1e-12},
        "legacy_production_schema": False,
    }
    write_json(output_dir / "revised-build-receipt.json", receipt)
    return receipt


def check_build_receipt(output_dir: Path, inputs: dict[str, Path], output_h5: Path) -> dict[str, Any]:
    receipt_path = output_dir / "revised-build-receipt.json"
    if not receipt_path.is_file() or not output_h5.is_file():
        raise FileNotFoundError("revised build receipt or HDF5 output is missing")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("receipt_schema") != "revised-scenario-run-1" or receipt.get("legacy_production_schema") is not False:
        raise ValueError("build receipt is not the revised-scenario schema")
    if receipt.get("output_sha256") != sha256_file(output_h5):
        raise ValueError("build output hash differs from receipt")
    for name, input_path in inputs.items():
        if receipt.get("input_sha256", {}).get(name) != sha256_file(input_path):
            raise ValueError(f"build input hash differs from receipt: {name}")
    return receipt
