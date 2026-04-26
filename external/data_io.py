from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def resolve_model_card_path(output_dir: Path, model_card: str | None) -> Path:
    if model_card is not None:
        return Path(model_card)
    default_card = output_dir / "card_model"
    if not default_card.exists():
        raise FileNotFoundError(
            f"No model card found at {default_card}. Pass --model-card explicitly."
        )
    return default_card


def resolve_checkpoint_idx(checkpoint_dir: Path, checkpoint_idx: int) -> int:
    if checkpoint_idx != -1:
        return checkpoint_idx

    checkpoint_files = sorted(checkpoint_dir.glob("*.keras"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No .keras checkpoints found in {checkpoint_dir}")
    return int(checkpoint_files[-1].stem)


def load_json_dict(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}.")
    return data


def decode_json_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        decoded = json.loads(stripped)
        if not isinstance(decoded, dict):
            raise ValueError(
                f"Expected a JSON object, got {type(decoded).__name__}."
            )
        return decoded
    raise TypeError(f"Unsupported dataset-params value type: {type(value).__name__}")


def save_split_archive(
    output_dir: Path,
    split: str,
    x_data: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    x_raw: np.ndarray | None = None,
    y_raw: np.ndarray | None = None,
) -> Path:
    archive_path = output_dir / f"{split}_set_data.npz"
    payload: dict[str, np.ndarray] = {
        "X": x_data,
        "Y_true": y_true,
        "Y_pred": y_pred,
    }
    if x_raw is not None:
        payload["X_raw"] = x_raw
    if y_raw is not None:
        payload["Y_raw"] = y_raw

    np.savez(archive_path, **payload)
    return archive_path


def save_samples_archive(
    output_dir: Path,
    sample_payload: dict[str, np.ndarray],
) -> Path:
    archive_path = output_dir / "samples.npz"
    np.savez(archive_path, **sample_payload)
    return archive_path


def load_saved_split_archive(
    output_dir: Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    archive_path = output_dir / f"{split}_set_data.npz"
    if not archive_path.exists():
        return None

    with np.load(archive_path, allow_pickle=False) as data:
        if "X" not in data or "Y_true" not in data:
            raise KeyError(
                f"Saved split archive {archive_path} must contain at least X and Y_true."
            )
        x_data = data["X"]
        y_true = data["Y_true"]
        x_raw = data["X_raw"] if "X_raw" in data.files else None
        y_raw = data["Y_raw"] if "Y_raw" in data.files else None
    return x_data, y_true, x_raw, y_raw


def stack_state_dict(z_data: dict[str, Any]) -> dict[str, np.ndarray]:
    stacked: dict[str, np.ndarray] = {}
    for key, value in z_data.items():
        if isinstance(value, list):
            stacked[key] = np.stack(value, axis=0)
        else:
            stacked[key] = value
    return stacked


def get_state_sample_count(z_data: dict[str, Any]) -> int:
    for value in z_data.values():
        if isinstance(value, list):
            if not value:
                continue
            return int(value[0].shape[0])
        return int(value.shape[0])
    raise ValueError("Could not infer the number of samples from the state dict.")


def slice_state_dict(z_data: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for key, value in z_data.items():
        if isinstance(value, list):
            sliced[key] = [layer_value[start:end].copy() for layer_value in value]
        else:
            sliced[key] = value[start:end].copy()
    return sliced


def save_state_chunk_npzs(
    output_dir: Path,
    split: str,
    z_data: dict[str, Any],
    *,
    chunk_size: int,
    sample_shared_arrays: dict[str, np.ndarray] | None = None,
    sample_per_sample_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    chunk_dir = output_dir / f"intermediate_states_{split}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old_file in chunk_dir.glob("*.npz"):
        old_file.unlink()
    manifest_existing = chunk_dir / "manifest.json"
    if manifest_existing.exists():
        manifest_existing.unlink()

    n_samples = get_state_sample_count(z_data)
    manifest: dict[str, Any] = {
        "format_version": 1,
        "split": split,
        "n_samples": n_samples,
        "chunk_size": chunk_size,
        "files": [],
    }

    for chunk_idx, start in enumerate(range(0, n_samples, chunk_size)):
        end = min(start + chunk_size, n_samples)
        chunk_path = chunk_dir / f"intermediate_states_{split}_{chunk_idx:04d}.npz"
        np.savez(chunk_path, **stack_state_dict(slice_state_dict(z_data, start, end)))
        sample_chunk_name = None
        if sample_shared_arrays is not None or sample_per_sample_arrays is not None:
            sample_chunk_path = chunk_dir / f"samples_{split}_{chunk_idx:04d}.npz"
            sample_payload: dict[str, np.ndarray] = {}
            if sample_shared_arrays is not None:
                sample_payload.update(sample_shared_arrays)
            if sample_per_sample_arrays is not None:
                for key, value in sample_per_sample_arrays.items():
                    sample_payload[key] = np.asarray(value)[start:end]
            np.savez(sample_chunk_path, **sample_payload)
            sample_chunk_name = sample_chunk_path.name
        manifest["files"].append(
            {
                "index": chunk_idx,
                "file": chunk_path.name,
                "start": start,
                "end": end,
                "samples_file": sample_chunk_name,
            }
        )

    manifest_path = chunk_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return chunk_dir, manifest_path
