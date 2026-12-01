"""Helpers shared by the pipeline commands: run configs and where artifacts live. Not a command."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.datasets.answer_keys import six_dragon_grace_windows, six_dragon_stem_pairs, solo_clip_pairs, solo_split_pairs
from src.notes.midi import midi_to_note_table
from src.transcribe.classic_pitch import decode_classic_pitch_notes
from src.transcribe.onsets_frames import decode_notes


def load_run_config(config_path: str | Path) -> DictConfig:
    """One run's full config, as written by src/launch/make_run_config.py into experiments/<exp>/configs/."""
    return OmegaConf.load(config_path)


def list_answer_key_items(config, six_dragon_splits: list[str], with_solo: bool) -> pd.DataFrame:
    """(audio, reference MIDI) pairs: six dragon stems of the given splits, plus the solo clips if asked.

    Solo clips: exp002's test clips (``with_solo``, ``run.solo``), and / or the ``run.solo_split.splits`` of a
    training split table (e.g. its val, for picking thresholds).
    """
    six_dragon = config.run.six_dragon
    tables = [six_dragon_stem_pairs(six_dragon.quality_table, six_dragon.match_table, six_dragon.midi_dir,
                                    list(six_dragon_splits), config.datasets.separation, config.datasets.instruments)]
    if with_solo:
        solo = config.run.solo
        tables.append(solo_clip_pairs(solo.clips_table, solo.partition, solo.reference_check_table,
                                      solo.max_reference_transposition))
    solo_split = config.run.get("solo_split")
    if solo_split and solo_split.get("splits"):
        tables.append(solo_split_pairs(solo_split.table, list(solo_split.splits)))
    return pd.concat(tables, ignore_index=True)


def list_training_items(config, splits: list[str], datasets: list[str]) -> pd.DataFrame:
    """Training or validation items of the given splits: six dragon stems, solo clips (``run.solo_split.table``) and / or
    pseudo-labelled stems (``run.pseudo_labels.table``)."""
    tables, six_dragon = [], config.run.six_dragon
    if "six_dragon" in datasets:
        tables.append(six_dragon_stem_pairs(six_dragon.quality_table, six_dragon.match_table, six_dragon.midi_dir,
                                            list(splits), config.datasets.separation, config.datasets.instruments))
    if "solo" in datasets:
        tables.append(solo_split_pairs(config.run.solo_split.table, list(splits)))
    if "pseudo" in datasets:  # pseudo-labelled stems (pseudo_label_stems); train split only
        pseudo = pd.read_parquet(config.run.pseudo_labels.table)
        tables.append(pseudo[pseudo["split"].isin(list(splits))].drop(columns=["note_count", "duration_seconds"]))
    unknown = set(datasets) - {"six_dragon", "solo", "pseudo"}
    if unknown:
        raise ValueError(f"unknown training datasets: {sorted(unknown)}")
    return pd.concat(tables, ignore_index=True)


def instrument_mean(scores: pd.DataFrame, column: str) -> float:
    """Mean over instruments of the per-instrument mean (every instrument counts the same)."""
    return float(scores.groupby("instrument")[column].mean().mean())


def selection_scores(scores: pd.DataFrame, column: str) -> dict[str, float]:
    """The selection score (mean over datasets of each one's instrument mean) and each dataset's own, keyed by name."""
    per_dataset = {f"{column}_{key}": instrument_mean(group, column) for key, group in scores.groupby("answer_key")}
    return {column: float(np.mean(list(per_dataset.values()))), **per_dataset}


def item_grace_windows(item: dict, config) -> np.ndarray:
    """``(n, 2)`` seconds left out of training and scoring: the six dragon grace-note windows; none for solo."""
    if item["answer_key"] != "six_dragon":
        return np.zeros((0, 2))
    answer_keys = config.datasets.answer_keys
    return six_dragon_grace_windows(config.run.six_dragon.aligned_cache_dir, item["source_id"], item["instrument"],
                                    answer_keys.grace_window_seconds_before, answer_keys.grace_window_seconds_after)


def load_label_cleanup(config) -> pd.DataFrame | None:
    """The training-label clean-up table (``run.label_cleanup.table``): ``item_id``, ``start_seconds``,
    ``end_seconds`` (windows left out of the training loss; an end of inf with start 0 drops the item), ``reason``.
    None when the run has none (every run before exp030)."""
    cleanup = config.run.get("label_cleanup")
    if not cleanup or not cleanup.get("table"):
        return None
    return pd.read_parquet(cleanup.table)


def apply_label_cleanup(items: pd.DataFrame, cleanup: pd.DataFrame | None) -> pd.DataFrame:
    """``items`` minus the ones the clean-up table drops whole (a window from 0 to inf)."""
    if cleanup is None:
        return items
    dropped = cleanup.loc[(cleanup["start_seconds"] <= 0) & np.isinf(cleanup["end_seconds"]), "item_id"]
    return items[~items["item_id"].isin(set(dropped))].reset_index(drop=True)


def item_training_windows(item: dict, config, cleanup: pd.DataFrame | None) -> np.ndarray:
    """``(n, 2)`` seconds left out of the training loss: the grace windows plus the clean-up table's windows."""
    windows = item_grace_windows(item, config)
    if cleanup is None:
        return windows
    extra = cleanup.loc[cleanup["item_id"] == item["item_id"], ["start_seconds", "end_seconds"]].to_numpy(float)
    return np.concatenate([windows, extra.reshape(-1, 2)])


def item_reference_notes(item: dict) -> pd.DataFrame:
    """The reference note table of one item: its part of the reference MIDI, or every track if it has no part."""
    notes = midi_to_note_table(item["reference_midi_path"])
    # A missing part can come back as NaN instead of None after a pandas round trip
    part = item["reference_part"] if isinstance(item["reference_part"], str) else None
    return notes if part is None else notes[notes["part"] == part].reset_index(drop=True)


def decode_model_outputs(outputs: dict[str, np.ndarray], instrument: str, config,
                         onset_threshold: float | None = None) -> pd.DataFrame:
    """Note table of one item's stored model outputs (float32), by the decoder of the model ``run.model`` names
    (missing = onsets_frames, every run before ClassicPitch), at ``onset_threshold`` if given, else the recipe's."""
    model = config.run.get("model", "onsets_frames")
    recipe = config.transcribe[model]
    if onset_threshold is not None:
        recipe = OmegaConf.merge(recipe, {"onset_threshold": float(onset_threshold)})
    if model == "classic_pitch":
        return decode_classic_pitch_notes(outputs["onset"], outputs["frame"], instrument, recipe)
    return decode_notes(outputs["onset"], outputs["frame"], outputs["velocity"], instrument, recipe)


def cached_audio_path(config, item: dict) -> Path:
    """Where one item's mono audio at the model's sample rate is cached."""
    return Path(config.run.audio_cache_dir) / item["answer_key"] / f"{item['item_id']}.npy"


def active_f0_tracker(config) -> DictConfig:
    """The recipe of the tracker ``run.f0_tracker`` names (hop, sample rate, …), from ``features.f0``."""
    return config.features.f0[config.run.f0_tracker]


def f0_path(out_dir: str | Path, file_id: str) -> Path:
    """Where one file's f0 track is stored."""
    return Path(out_dir) / f"{file_id}.npz"
