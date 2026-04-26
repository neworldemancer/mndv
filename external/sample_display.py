from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

TEXT_LABEL_NAMES: dict[str, list[str]] = {
    "imdb": ["negative", "positive"],
    "amazon_polarity": ["negative", "positive"],
}

DIABETES_LABEL_NAMES = ["No Readmit", "Readmitted"]
DIABETES_FEATURE_NAMES = [
    "num_medications",
    "num_procedures",
    "num_diagnoses",
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "time_in_hospital",
    "age",
    "gender",
    "race",
    "diag_1",
]

CLIMATE_INPUT_NAMES = ["ig_ppt", "ig_at", "ig_par"]
CLIMATE_TARGET_NAMES = ["ppt", "at", "par"]


@dataclass(frozen=True)
class SampleDisplayPayload:
    shared_arrays: dict[str, np.ndarray]
    per_sample_arrays: dict[str, np.ndarray]

    def all_arrays(self) -> dict[str, np.ndarray]:
        return {**self.shared_arrays, **self.per_sample_arrays}


def _string_scalar(value: str) -> np.ndarray:
    return np.asarray(value, dtype=np.str_)


def _string_array(values: list[str]) -> np.ndarray:
    return np.asarray(values, dtype=np.str_)


def _select_samples(array: np.ndarray | None, sample_indices: np.ndarray) -> np.ndarray | None:
    if array is None:
        return None
    return np.asarray(array)[sample_indices]


def _channel_names(prefix: str, count: int) -> list[str]:
    return [f"{prefix}_{idx}" for idx in range(count)]


def _decode_sentences(
    inverted_word_index: dict[int, str],
    encoded_sentences: np.ndarray,
) -> list[str]:
    decoded_sentences: list[str] = []
    for sentence in encoded_sentences:
        decoded_tokens = [
            inverted_word_index.get(int(token), "[OOV]")
            for token in sentence
        ]
        decoded_sentences.append(" ".join(decoded_tokens))
    return decoded_sentences


def _label_strings_from_truth(
    y_true: np.ndarray,
    *,
    label_names: list[str],
) -> np.ndarray:
    y_true = np.asarray(y_true)
    if y_true.ndim == 0:
        indices = np.asarray([int(y_true)])
    elif y_true.ndim == 1:
        indices = y_true.astype(int)
    elif y_true.shape[-1] == 1:
        indices = y_true.reshape(y_true.shape[0], -1)[:, 0].astype(int)
    else:
        indices = np.argmax(y_true, axis=-1).astype(int)
    clipped = np.clip(indices, 0, len(label_names) - 1)
    return _string_array([label_names[idx] for idx in clipped.tolist()])


def _label_strings_from_prediction(
    y_pred: np.ndarray,
    *,
    label_names: list[str],
) -> np.ndarray:
    y_pred = np.asarray(y_pred)
    if y_pred.ndim == 0:
        indices = np.asarray([int(float(y_pred) >= 0.5)])
    elif y_pred.ndim == 1:
        indices = (y_pred >= 0.5).astype(int)
    elif y_pred.shape[-1] == 1:
        indices = (y_pred.reshape(y_pred.shape[0], -1)[:, 0] >= 0.5).astype(int)
    else:
        indices = np.argmax(y_pred, axis=-1).astype(int)
    clipped = np.clip(indices, 0, len(label_names) - 1)
    return _string_array([label_names[idx] for idx in clipped.tolist()])


def _text_payload(
    *,
    dataset_name: str,
    dataset: Any,
    sample_indices: np.ndarray,
    x_data: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str,
) -> SampleDisplayPayload:
    inverted_word_index = getattr(dataset, "inverted_word_index", None)
    if inverted_word_index is None:
        raise ValueError(
            f"{dataset_name} export needs dataset.inverted_word_index to build sample display text."
        )

    input_tokens = _select_samples(x_data, sample_indices)
    decoded_text = _decode_sentences(inverted_word_index, input_tokens)
    label_names = TEXT_LABEL_NAMES[dataset_name]

    shared_arrays = {
        "sample_display_schema_version": np.asarray(1, dtype=np.int32),
        "sample_display_dataset": _string_scalar(dataset_name),
        "sample_display_kind": _string_scalar("text_classification"),
        "sample_display_split": _string_scalar(split),
        "sample_display_label_names": _string_array(label_names),
    }
    per_sample_arrays = {
        "sample_display_sample_idx": sample_indices.astype(np.int32),
        "sample_display_input_text": _string_array(decoded_text),
        "sample_display_input_tokens": input_tokens,
        "sample_display_target_true": _select_samples(y_true, sample_indices),
        "sample_display_target_pred": _select_samples(y_pred, sample_indices),
        "sample_display_target_label": _label_strings_from_truth(
            _select_samples(y_true, sample_indices),
            label_names=label_names,
        ),
        "sample_display_prediction_label": _label_strings_from_prediction(
            _select_samples(y_pred, sample_indices),
            label_names=label_names,
        ),
    }
    return SampleDisplayPayload(shared_arrays=shared_arrays, per_sample_arrays=per_sample_arrays)


def _diabetes_payload(
    *,
    sample_indices: np.ndarray,
    x_data: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str,
) -> SampleDisplayPayload:
    feature_values = _select_samples(x_data, sample_indices)
    feature_names = DIABETES_FEATURE_NAMES[: feature_values.shape[-1]]

    shared_arrays = {
        "sample_display_schema_version": np.asarray(1, dtype=np.int32),
        "sample_display_dataset": _string_scalar("diabetes"),
        "sample_display_kind": _string_scalar("tabular_classification"),
        "sample_display_split": _string_scalar(split),
        "sample_display_feature_names": _string_array(feature_names),
        "sample_display_label_names": _string_array(DIABETES_LABEL_NAMES),
    }
    per_sample_arrays = {
        "sample_display_sample_idx": sample_indices.astype(np.int32),
        "sample_display_input_table": feature_values,
        "sample_display_target_true": _select_samples(y_true, sample_indices),
        "sample_display_target_pred": _select_samples(y_pred, sample_indices),
        "sample_display_target_label": _label_strings_from_truth(
            _select_samples(y_true, sample_indices),
            label_names=DIABETES_LABEL_NAMES,
        ),
        "sample_display_prediction_label": _label_strings_from_prediction(
            _select_samples(y_pred, sample_indices),
            label_names=DIABETES_LABEL_NAMES,
        ),
    }
    return SampleDisplayPayload(shared_arrays=shared_arrays, per_sample_arrays=per_sample_arrays)


def _sequence_payload(
    *,
    dataset_name: str,
    sample_indices: np.ndarray,
    x_display: np.ndarray,
    y_display: np.ndarray,
    y_pred: np.ndarray,
    split: str,
    input_names: list[str],
    target_names: list[str],
    display_kind: str,
    extra_shared_arrays: dict[str, np.ndarray] | None = None,
) -> SampleDisplayPayload:
    input_series = _select_samples(x_display, sample_indices)
    target_series = _select_samples(y_display, sample_indices)
    pred_series = _select_samples(y_pred, sample_indices)

    shared_arrays = {
        "sample_display_schema_version": np.asarray(1, dtype=np.int32),
        "sample_display_dataset": _string_scalar(dataset_name),
        "sample_display_kind": _string_scalar(display_kind),
        "sample_display_split": _string_scalar(split),
        "sample_display_input_names": _string_array(input_names),
        "sample_display_target_names": _string_array(target_names),
    }
    if extra_shared_arrays is not None:
        shared_arrays.update(extra_shared_arrays)

    per_sample_arrays = {
        "sample_display_sample_idx": sample_indices.astype(np.int32),
        "sample_display_input_series": input_series,
        "sample_display_target_true": target_series,
        "sample_display_target_pred": pred_series,
    }
    return SampleDisplayPayload(shared_arrays=shared_arrays, per_sample_arrays=per_sample_arrays)


def build_sample_display_payload(
    *,
    dataset_name: str,
    dataset: Any | None,
    split: str,
    sample_indices: np.ndarray,
    x_data: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    x_raw: np.ndarray | None = None,
    y_raw: np.ndarray | None = None,
    climate_site: str | None = None,
) -> SampleDisplayPayload:
    sample_indices = np.asarray(sample_indices, dtype=np.int32)
    if sample_indices.ndim != 1:
        raise ValueError("sample_indices must be a 1D array.")

    if dataset_name in TEXT_LABEL_NAMES:
        if dataset is None:
            raise ValueError(
                f"{dataset_name} sample display export needs a dataset instance."
            )
        return _text_payload(
            dataset_name=dataset_name,
            dataset=dataset,
            sample_indices=sample_indices,
            x_data=x_data,
            y_true=y_true,
            y_pred=y_pred,
            split=split,
        )

    if dataset_name == "diabetes":
        return _diabetes_payload(
            sample_indices=sample_indices,
            x_data=x_raw if x_raw is not None else x_data,
            y_true=y_true,
            y_pred=y_pred,
            split=split,
        )

    if dataset_name == "climate":
        x_display = x_raw if x_raw is not None else x_data
        y_display = y_raw if y_raw is not None else y_true
        n_input_channels = int(x_display.shape[-1])
        n_target_channels = int(y_display.shape[-1])
        input_names = CLIMATE_INPUT_NAMES[:n_input_channels]
        if len(input_names) < n_input_channels:
            input_names = _channel_names("ig", n_input_channels)
        target_names = CLIMATE_TARGET_NAMES[:n_target_channels]
        if len(target_names) < n_target_channels:
            target_names = _channel_names("target", n_target_channels)
        extra = {}
        if climate_site is not None:
            extra["sample_display_site"] = _string_scalar(climate_site)
        return _sequence_payload(
            dataset_name=dataset_name,
            sample_indices=sample_indices,
            x_display=x_display,
            y_display=y_display,
            y_pred=y_pred,
            split=split,
            input_names=input_names,
            target_names=target_names,
            display_kind="time_series_regression",
            extra_shared_arrays=extra,
        )

    if dataset_name == "peaks":
        x_display = x_raw if x_raw is not None else x_data
        y_display = y_raw if y_raw is not None else y_true
        input_names = _channel_names("input", int(x_display.shape[-1]))
        target_last_dim = 1 if y_display.ndim < 3 else int(y_display.shape[-1])
        target_names = _channel_names("target", target_last_dim)
        return _sequence_payload(
            dataset_name=dataset_name,
            sample_indices=sample_indices,
            x_display=x_display,
            y_display=y_display,
            y_pred=y_pred,
            split=split,
            input_names=input_names,
            target_names=target_names,
            display_kind="sequence_prediction",
        )

    x_display = x_raw if x_raw is not None else x_data
    y_display = y_raw if y_raw is not None else y_true
    shared_arrays = {
        "sample_display_schema_version": np.asarray(1, dtype=np.int32),
        "sample_display_dataset": _string_scalar(dataset_name),
        "sample_display_kind": _string_scalar("generic"),
        "sample_display_split": _string_scalar(split),
    }
    per_sample_arrays = {
        "sample_display_sample_idx": sample_indices.astype(np.int32),
        "sample_display_input_array": _select_samples(x_display, sample_indices),
        "sample_display_target_true": _select_samples(y_display, sample_indices),
        "sample_display_target_pred": _select_samples(y_pred, sample_indices),
    }
    return SampleDisplayPayload(shared_arrays=shared_arrays, per_sample_arrays=per_sample_arrays)
