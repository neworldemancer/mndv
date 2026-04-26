#!/usr/bin/env python
from __future__ import annotations

"""Export predictions, MuRS intermediate states, and diagnostic plots.

Usage examples
--------------
# Export from the latest climate MuRS checkpoint in results/climate_murs/
python run_export.py \
    --dataset climate --model murs \
    --output-dir results/climate_murs \
    --dataset-params '{"n_training_data": 2000, "period_aggregation_days": 7}'

# Export from a specific checkpoint and save the first 32 test samples
# worth of MuRS states using 4-sample chunks.
python run_export.py \
    --dataset climate --model murs \
    --output-dir results/climate_murs \
    --checkpoint-idx 10 \
    --state-samples 32 \
    --batch-size 4
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Ensure src/ is importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import numpy as np

from data_io import (
    decode_json_dict,
    load_json_dict,
    load_saved_split_archive,
    resolve_checkpoint_idx,
    resolve_model_card_path,
    save_samples_archive,
    save_split_archive,
    save_state_chunk_npzs,
    stack_state_dict,
)
from data_vis import (
    evaluate_potential_function,
    get_charge_distribution,
    get_distance_distribution,
    get_potential_model,
    save_distribution_plots,
)
from sample_display import build_sample_display_payload

DATASET_NAMES = (
    "climate",
    "peaks",
    "imdb",
    "amazon_polarity",
    "diabetes",
)

DEFAULT_SAVE_FLAGS: dict[str, bool] = {
    "representation_proj": True,
    "charge_proj": True,
    "update_repr": True,
    "update_sum": True,
    "update_norm": True,
    "v_ij": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export predictions and MuRS intermediate states from a trained checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASET_NAMES),
        help="Dataset to load for export.",
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["bert", "murs"],
        help="Model architecture.",
    )
    parser.add_argument(
        "--model-card",
        type=str,
        default=None,
        help="Path to a model-card JSON file. Defaults to <output-dir>/card_model.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Training run folder containing checkpoints and export artifacts.",
    )
    parser.add_argument(
        "--checkpoint-subdir",
        type=str,
        default="checkpoints",
        help="Checkpoint subdirectory inside output-dir (default: checkpoints).",
    )
    parser.add_argument(
        "--checkpoint-idx",
        type=int,
        default=-1,
        help="Checkpoint epoch index to export, or -1 for the latest checkpoint.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory for datasets.",
    )
    parser.add_argument(
        "--dataset-params",
        type=str,
        default="{}",
        help=(
            "Optional JSON override for dataset-specific parameters. "
            "By default export reloads split metadata from the run folder."
        ),
    )
    parser.add_argument(
        "--export-split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split used for prediction/state export (default: test).",
    )
    parser.add_argument(
        "--state-samples",
        type=int,
        default=32,
        help="Number of split samples for MuRS state export (default: 32, 0 disables state export).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Prediction batch size and MuRS state chunk size (default: 4).",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Verbosity level (0=silent, 1=progress, 2=full predict output).",
    )
    parser.add_argument(
        "--climate-site",
        type=str,
        default="tropical",
        choices=["grassland", "temperate", "tropical"],
        help=(
            "For --dataset climate: site fallback when it is not stored in the run card "
            "(default: tropical)."
        ),
    )
    return parser.parse_args()


def build_model(
    config: Any,
    model_name: str,
    *,
    save_states: bool,
    save_flags: dict[str, bool] | None,
):
    if model_name == "bert":
        from murs.tensorflow.models.bert_standard import create_Bert_model

        return create_Bert_model(config)
    if model_name == "murs":
        from murs.tensorflow.models.bert_murs import create_MBert_model

        return create_MBert_model(
            config,
            save_states=save_states,
            save_flags=save_flags,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def load_model_for_export(
    config: Any,
    model_name: str,
    checkpoint_file: Path,
    *,
    save_states: bool,
    save_flags: dict[str, bool] | None,
):
    model, model_features = build_model(
        config,
        model_name,
        save_states=save_states,
        save_flags=save_flags,
    )
    model.load_weights(str(checkpoint_file))
    return model, model_features


def select_split_data(
    dataset: Any,
    dataset_name: str,
    split: str,
    climate_site: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if dataset_name == "climate":
        x_prep = getattr(dataset, f"X_{split}_prep")[climate_site]
        y_prep = getattr(dataset, f"Y_{split}_prep")[climate_site]

        x_raw_all = getattr(dataset, f"X_{split}", None)
        y_raw_all = getattr(dataset, f"Y_{split}", None)
        x_raw = x_raw_all.get(climate_site) if isinstance(x_raw_all, dict) else None
        y_raw = y_raw_all.get(climate_site) if isinstance(y_raw_all, dict) else None
        return x_prep, y_prep, x_raw, y_raw

    x_prep = getattr(dataset, f"X_{split}_prep")
    y_prep = getattr(dataset, f"Y_{split}_prep")
    x_raw = getattr(dataset, f"X_{split}", None)
    y_raw = getattr(dataset, f"Y_{split}", None)
    return x_prep, y_prep, x_raw, y_raw


def predict_concat(
    model_features,
    x_data: np.ndarray,
    *,
    n_samples: int,
    chunk_size: int,
    batch_size: int,
    verbose_level: int,
) -> dict[str, Any]:
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    z_agg: dict[str, Any] | None = None
    predict_verbose = 1 if verbose_level > 1 else 0

    for chunk_idx, start in enumerate(range(0, n_samples, chunk_size)):
        end = min(start + chunk_size, n_samples)
        if verbose_level > 0:
            print(
                f"  Predicting MuRS states chunk {chunk_idx + 1}: "
                f"samples [{start}:{end})"
            )

        z_i = model_features.predict(
            x_data[start:end],
            batch_size=batch_size,
            verbose=predict_verbose,
        )

        if z_agg is None:
            z_agg = {}
            for key, value in z_i.items():
                if isinstance(value, list):
                    z_agg[key] = [v.copy() for v in value]
                else:
                    z_agg[key] = value.copy()
            continue

        for key, value in z_i.items():
            if isinstance(value, list):
                for layer_idx, layer_value in enumerate(value):
                    z_agg[key][layer_idx] = np.concatenate(
                        [z_agg[key][layer_idx], layer_value],
                        axis=0,
                    )
            else:
                z_agg[key] = np.concatenate([z_agg[key], value], axis=0)

    if z_agg is None:
        raise RuntimeError("No intermediate states were produced.")
    return z_agg


def resolve_dataset_params(
    *,
    dataset_name: str,
    config: Any,
    output_dir: Path,
    raw_model_card: dict[str, Any],
    cli_dataset_params: dict[str, Any],
    data_root: str | None,
    verbose_level: int,
) -> tuple[dict[str, Any], str]:
    params: dict[str, Any] = {}
    source_parts: list[str] = []

    card_dataset_params = decode_json_dict(raw_model_card.get("DATASET_PARAMS"))
    if card_dataset_params:
        params.update(card_dataset_params)
        source_parts.append("card_model.DATASET_PARAMS")

    card_data_path = output_dir / "card_data"
    card_data = load_json_dict(card_data_path) if card_data_path.exists() else {}
    if card_data:
        source_parts.append("card_data")

    if dataset_name == "climate":
        params["calc_folder"] = str(output_dir)
        if data_root is not None:
            params["data_root"] = data_root
        use_checkpoint_restore = bool(card_data) and not cli_dataset_params
        if use_checkpoint_restore:
            params.pop("n_training_data", None)
            params.pop("period_aggregation_days", None)
            params["restore_from_checkpoint"] = True
            source_parts.append("restore_from_checkpoint")
        else:
            if card_data:
                params.setdefault("n_training_data", card_data.get("n_training_data"))
                params.setdefault(
                    "period_aggregation_days",
                    card_data.get("period_aggregation_days"),
                )
            params.update(cli_dataset_params)
            if params.get("n_training_data") is None or params.get("period_aggregation_days") is None:
                raise ValueError(
                    "Could not recover the climate preprocessing split. "
                    "Expected output-dir/card_data or stored DATASET_PARAMS in card_model."
                )
        params.setdefault("verbose", verbose_level > 0)
        return params, ", ".join(source_parts) or "defaults"

    if card_data:
        params.update(card_data)
    params.update(cli_dataset_params)

    if data_root is not None:
        params["data_root"] = data_root

    if dataset_name == "peaks":
        params["calc_folder"] = str(output_dir)
        params.setdefault("seq_length", config.MAX_LEN)
        if raw_model_card.get("TARGET_CHANNEL") is not None:
            params.setdefault("target_channel", int(raw_model_card["TARGET_CHANNEL"]))
        if params.get("n_training_data") is None:
            raise ValueError(
                "Could not recover peaks split metadata. "
                "Expected output-dir/card_data or stored DATASET_PARAMS in card_model."
            )
    elif dataset_name == "imdb":
        params.setdefault("vocab_size", max(config.VOCAB_SIZE, 1))
        params.setdefault("maxlen", config.MAX_LEN)
        params.setdefault("compute_embeddings", False)
        params.setdefault("compute_pca", False)
        params.setdefault("compute_umap", False)
    elif dataset_name == "amazon_polarity":
        params.setdefault("vocab_size", max(config.VOCAB_SIZE, 1))
        params.setdefault("maxlen", config.MAX_LEN)
    elif dataset_name == "diabetes":
        params.setdefault("verbose", verbose_level > 0)

    params.setdefault("verbose", verbose_level > 0)
    return params, ", ".join(source_parts) or "defaults"


def load_dataset_classes() -> dict[str, type]:
    from murs.datasets.amazon_polarity.amazon_polarity import DataAmazonPolarity
    from murs.datasets.climate.climate import DataCLIMATE
    from murs.datasets.diabetes.diabetes import DataDiabetes
    from murs.datasets.imdb.imdb import DataIMDB
    from murs.datasets.peaks import DataPEAKS

    return {
        "climate": DataCLIMATE,
        "peaks": DataPEAKS,
        "imdb": DataIMDB,
        "amazon_polarity": DataAmazonPolarity,
        "diabetes": DataDiabetes,
    }


def load_text_display_metadata(
    dataset_name: str,
    *,
    data_root: str | None,
) -> tuple[Any, Path]:
    from murs.utils.io import get_data_root, load_pckl

    root = Path(data_root) if data_root is not None else Path(get_data_root())
    if dataset_name == "imdb":
        dataset_dir = root / "imdb" / "imdb_data"
    elif dataset_name == "amazon_polarity":
        dataset_dir = root / "amazon_polarity" / "amazon_polarity_data"
    else:
        raise ValueError(f"Unsupported text dataset: {dataset_name}")

    inverted_word_index_path = dataset_dir / "inverted_word_index.pckl"
    if not inverted_word_index_path.exists():
        raise FileNotFoundError(
            "Could not find cached text metadata for sample display at "
            f"{inverted_word_index_path}"
        )
    inverted_word_index = load_pckl(str(inverted_word_index_path))
    return SimpleNamespace(inverted_word_index=inverted_word_index), inverted_word_index_path


def main() -> None:
    args = parse_args()

    from murs.tensorflow.configs import ConfigTransformers
    from murs.utils.io import load_card

    dataset_classes = load_dataset_classes()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_card_path = resolve_model_card_path(output_dir, args.model_card)
    raw_model_card = load_json_dict(model_card_path)
    checkpoint_dir = output_dir / args.checkpoint_subdir
    checkpoint_idx = resolve_checkpoint_idx(checkpoint_dir, args.checkpoint_idx)
    checkpoint_file = checkpoint_dir / f"{checkpoint_idx:03d}.keras"
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_file}")

    config: ConfigTransformers = load_card(
        str(model_card_path),
        ConfigTransformers,
        card_name="",
        verbose=True,
    )
    climate_site = str(raw_model_card.get("CLIMATE_SITE", args.climate_site))
    cli_dataset_params = decode_json_dict(args.dataset_params)

    print(f"\n{'=' * 60}")
    print(f"  Dataset:           {args.dataset}")
    print(f"  Model:             {args.model}")
    print(f"  Export split:      {args.export_split}")
    print(f"  Output:            {output_dir}")
    print(f"  Model card:        {model_card_path}")
    print(f"  Checkpoint:        {checkpoint_file}")
    print(f"{'=' * 60}\n")
    if args.dataset == "climate":
        print(f"  Climate site:      {climate_site}")

    dataset: Any | None = None
    saved_split = load_saved_split_archive(output_dir, args.export_split)
    if saved_split is not None:
        x_export, y_export, x_export_raw, y_export_raw = saved_split
        print(
            f"Loaded existing {args.export_split} split archive from "
            f"{output_dir / f'{args.export_split}_set_data.npz'}"
        )
        print(f"  X_{args.export_split}: {x_export.shape}")
        print(f"  Y_{args.export_split}: {y_export.shape}")
    else:
        dataset_params, dataset_params_source = resolve_dataset_params(
            dataset_name=args.dataset,
            config=config,
            output_dir=output_dir,
            raw_model_card=raw_model_card,
            cli_dataset_params=cli_dataset_params,
            data_root=args.data_root,
            verbose_level=args.verbose,
        )
        print(f"  Dataset params:    {dataset_params_source}")
        dataset = dataset_classes[args.dataset](**dataset_params)

        x_train, y_train, _, _ = select_split_data(
            dataset,
            args.dataset,
            "train",
            climate_site,
        )
        x_test, y_test, _, _ = select_split_data(
            dataset,
            args.dataset,
            "test",
            climate_site,
        )
        print("\nData shapes:")
        print(f"  X_train: {x_train.shape}")
        print(f"  Y_train: {y_train.shape}")
        print(f"  X_test:  {x_test.shape}")
        print(f"  Y_test:  {y_test.shape}")

        x_export, y_export, x_export_raw, y_export_raw = select_split_data(
            dataset,
            args.dataset,
            args.export_split,
            climate_site,
        )

    n_state_samples = 0
    if args.model == "murs" and args.state_samples > 0:
        n_state_samples = min(args.state_samples, int(x_export.shape[0]))
        if dataset is None and args.dataset in {"imdb", "amazon_polarity"}:
            dataset, metadata_path = load_text_display_metadata(
                args.dataset,
                data_root=args.data_root,
            )
            print(f"  Text metadata:     {metadata_path}")

    save_states = args.model == "murs"
    save_flags = DEFAULT_SAVE_FLAGS if save_states else None
    model, model_features = load_model_for_export(
        config,
        args.model,
        checkpoint_file,
        save_states=save_states,
        save_flags=save_flags,
    )

    predict_verbose = 1 if args.verbose > 1 else 0
    y_pred = model.predict(
        x_export,
        batch_size=args.batch_size,
        verbose=predict_verbose,
    )

    sample_display_payload = None
    if n_state_samples > 0:
        sample_display_payload = build_sample_display_payload(
            dataset_name=args.dataset,
            dataset=dataset,
            split=args.export_split,
            sample_indices=np.arange(n_state_samples, dtype=np.int32),
            x_data=x_export,
            y_true=y_export,
            y_pred=y_pred,
            x_raw=x_export_raw,
            y_raw=y_export_raw,
            climate_site=climate_site if args.dataset == "climate" else None,
        )

    split_archive = save_split_archive(
        output_dir,
        args.export_split,
        x_export,
        y_export,
        y_pred,
        x_export_raw,
        y_export_raw,
    )
    print(f"\nSaved split archive: {split_archive}")

    if args.model != "murs":
        print("Skipping MuRS state export and diagnostic plots for non-MuRS model.")
        return

    potential_path = output_dir / "potential_function.png"
    potential_model = get_potential_model(model)
    distances, potential_values = evaluate_potential_function(
        potential_model,
        title="MSU Layer Potential Function",
        save_path=potential_path,
    )
    potential_values_path = output_dir / "potential_function_values.npz"
    np.savez(
        potential_values_path,
        distances=distances,
        potential=potential_values,
    )
    print(f"Saved potential plot: {potential_path}")
    print(f"Saved potential data: {potential_values_path}")

    if args.state_samples <= 0:
        print("State export disabled because --state-samples <= 0.")
        return

    if n_state_samples < args.state_samples:
        print(
            f"Requested {args.state_samples} state samples, "
            f"but split only has {x_export.shape[0]}. Exporting {n_state_samples}."
        )

    z_export = predict_concat(
        model_features,
        x_export,
        n_samples=n_state_samples,
        chunk_size=args.batch_size,
        batch_size=args.batch_size,
        verbose_level=args.verbose,
    )

    states_path = output_dir / f"intermediate_states_{args.export_split}.npz"
    np.savez(states_path, **stack_state_dict(z_export))
    chunk_dir, manifest_path = save_state_chunk_npzs(
        output_dir,
        args.export_split,
        z_export,
        chunk_size=args.batch_size,
        sample_shared_arrays=sample_display_payload.shared_arrays
        if sample_display_payload is not None
        else None,
        sample_per_sample_arrays=sample_display_payload.per_sample_arrays
        if sample_display_payload is not None
        else None,
    )
    print(f"Saved consolidated states: {states_path}")
    print(f"Saved chunked states:      {chunk_dir}")
    print(f"Saved chunk manifest:     {manifest_path}")
    if sample_display_payload is not None:
        samples_path = save_samples_archive(
            output_dir,
            sample_display_payload.all_arrays(),
        )
        print(f"Saved selected samples:   {samples_path}")
        print(f"Saved chunked samples:    {chunk_dir}")

    distance_distribution = get_distance_distribution(z_export)
    distance_plot_path = output_dir / f"distance_distribution_{args.export_split}.png"
    distance_per_head_path = save_distribution_plots(
        distance_distribution,
        title_prefix="Pairwise distance distribution",
        x_label="distance",
        save_path=distance_plot_path,
    )

    charge_distribution = get_charge_distribution(z_export)
    charge_plot_path = output_dir / f"charge_distribution_{args.export_split}.png"
    charge_per_head_path = save_distribution_plots(
        charge_distribution,
        title_prefix="Charge distribution",
        x_label="charge",
        save_path=charge_plot_path,
    )

    print(f"Saved distance plot:      {distance_plot_path}")
    print(f"Saved distance per-head:  {distance_per_head_path}")
    print(f"Saved charge plot:        {charge_plot_path}")
    print(f"Saved charge per-head:    {charge_per_head_path}")


if __name__ == "__main__":
    main()
