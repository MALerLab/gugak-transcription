"""Command: the training-loss audit. Runs trained Onsets and Frames weights over their own training items (and the
never-seen val + test items as a control) and measures, per note and per window, how well the labels fit.

Each item gets exactly the labels and the grace-window mask training used (``transcribe.onsets_frames_training``'s
label settings), so the loss here is the training loss. Per note it adds the label-fit view
(src/evaluate/label_fit.py): onset heard or not, timing offset, a better-fitting key. Six dragon notes also get
their score position (exp001's per-stem note table).

Writes to <tables_dir>/:
- ``notes.parquet``: one row per reference note.
- ``windows.parquet``: one row per item × ``window_seconds`` window: loss per head (mean per unmasked frame), note
  counts, missed notes, unlabelled detections, timing and pitch suspects.
- ``items.parquet``: the same per item.

Usage: python -m src.pipelines.audit_training_loss --config experiments/<exp>/configs/audit_training_loss.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from src.audio.io import load_mono_resampled_cached
from src.datasets.answer_keys import six_dragon_score_positions
from src.evaluate.label_fit import LOSS_HEADS, frame_losses, note_fit, unlabelled_detections, window_index
from src.pipelines.common import (cached_audio_path, item_grace_windows, item_reference_notes, list_training_items,
                                  load_run_config)
from src.transcribe.onsets_frames import LogMel, decode_notes, instrument_indices, load_onsets_frames
from src.transcribe.onsets_frames_training import stem_labels

ITEM_COLUMNS = ["item_id", "answer_key", "source_id", "instrument", "split", "genre_family"]


def score_positions(item: dict, notes: pd.DataFrame, config) -> pd.DataFrame:
    """Six dragon notes' score-side columns (``onset_quarter``, ``is_grace``, ``piece``), aligned to ``notes``' rows."""
    empty = pd.DataFrame({"onset_quarter": np.nan, "is_grace": False, "piece": None}, index=notes.index)
    if item["answer_key"] != "six_dragon":
        return empty
    score = six_dragon_score_positions(config.run.six_dragon.aligned_cache_dir, item["source_id"], item["instrument"])
    ordered = notes.sort_values(["start", "pitch"], kind="stable")
    if len(score) != len(ordered) or not np.allclose(score["start"].to_numpy(), ordered["start"].to_numpy(), atol=2e-3):
        print(f"warning: {item['item_id']}: score positions don't line up with the MIDI, left empty", flush=True)
        return empty
    score.index = ordered.index
    return score.loc[notes.index, ["onset_quarter", "is_grace", "piece"]]


def summarise(notes: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Per group: label-fit counts and shares over the notes outside the grace windows."""
    kept = notes[~notes["in_mask"]]
    return kept.groupby(group).agg(
        note_count=("pitch", "size"),
        missed_share=("missed", "mean"),
        timing_suspect_share=("timing_suspect", "mean"),
        median_abs_timing_offset_seconds=("abs_timing_offset_seconds", "median"),
        pitch_suspect_share=("pitch_suspect", "mean"),
        note_onset_loss=("note_onset_loss", "mean"),
    )


def main(config_path: str) -> None:
    config = load_run_config(config_path)
    run, transcribe_config, training = config.run, config.transcribe.onsets_frames, config.transcribe.onsets_frames_training
    fit = config.evaluate.label_fit
    hop_seconds = transcribe_config.hop_length / transcribe_config.sample_rate
    tables_dir = Path(run.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    thresholds = pd.read_parquet(run.onset_thresholds_table).set_index("instrument")["onset_threshold"]
    items = list_training_items(config, list(run.splits), list(run.datasets))
    if run.limit_items:
        items = items.groupby(["answer_key", "split"], group_keys=False).head(run.limit_items).reset_index(drop=True)
    if "genre_family" not in items:
        items["genre_family"] = None
    print(items.groupby(["answer_key", "split"]).size(), flush=True)
    print(f"weights: {transcribe_config.finetuned_weights_path}; labels {training.onset_label_shape}, "
          f"half width {training.onset_label_half_width_frames}", flush=True)

    device = torch.device(run.device)
    model = load_onsets_frames(transcribe_config).to(device).eval()
    log_mel = LogMel(transcribe_config).to(device)
    note_tables, window_tables = [], []
    for item in tqdm(items.to_dict("records"), desc="audit", mininterval=30):
        audio = load_mono_resampled_cached(item["audio_path"], transcribe_config.sample_rate, cached_audio_path(config, item))
        notes = item_reference_notes(item)
        windows = item_grace_windows(item, config)
        labels = stem_labels(notes, windows, len(audio), transcribe_config, training)
        with torch.no_grad():
            mel = log_mel(torch.from_numpy(np.clip(audio, -1, 1)).to(device)[None, :-1])
            onset, offset, _, frame, velocity = model(mel, instrument_indices(transcribe_config, [item["instrument"]], device))
        outputs = {"onset": onset[0].cpu().numpy(), "offset": offset[0].cpu().numpy(), "frame": frame[0].cpu().numpy()}
        losses = frame_losses(outputs, labels)
        mask = labels["mask"]
        threshold = float(thresholds[item["instrument"]])
        meta = {column: item.get(column) for column in ITEM_COLUMNS}

        # Per note
        fitted = note_fit(notes, outputs["onset"], outputs["frame"], hop_seconds, transcribe_config.min_midi, fit)
        notes = pd.concat([notes, fitted, score_positions(item, notes, config)], axis=1)
        start_frames = np.clip(np.round(notes["start"].to_numpy() / hop_seconds).astype(int), 0, len(mask) - 1)
        notes["in_mask"] = ~mask[start_frames] if len(notes) else []
        notes["missed"] = notes["onset_peak"] < threshold
        notes["abs_timing_offset_seconds"] = notes["timing_offset_seconds"].abs()
        notes["timing_suspect"] = notes["abs_timing_offset_seconds"] > config.evaluate.transcription.onset_tolerance_seconds
        notes["pitch_suspect"] = (notes["best_shift"] != 0) & (notes["frame_best_shift"] > 0.5) & (notes["frame_own"] < 0.2)
        onset_cell_loss = -np.log(np.clip(outputs["onset"].astype(np.float32), 1e-7, 1))  # loss of a "start here" target
        keys = notes["pitch"].to_numpy(int) - transcribe_config.min_midi
        valid = (keys >= 0) & (keys < onset_cell_loss.shape[1])
        notes["note_onset_loss"] = np.where(valid, onset_cell_loss[start_frames, np.clip(keys, 0, onset_cell_loss.shape[1] - 1)], np.nan)
        notes["window"] = window_index(notes["start"], fit.window_seconds)
        note_tables.append(notes.assign(**meta))

        # Per window
        estimates = decode_notes(outputs["onset"], outputs["frame"], velocity[0].cpu().numpy(), item["instrument"],
                                 OmegaConf.merge(transcribe_config, {"onset_threshold": threshold}))
        estimate_frames = np.clip(np.round(estimates["start"].to_numpy() / hop_seconds).astype(int), 0, len(mask) - 1)
        estimates = estimates[mask[estimate_frames]]
        estimates["unlabelled"] = unlabelled_detections(estimates, notes, config.evaluate.transcription.onset_tolerance_seconds)
        frame_window = window_index(np.arange(len(mask)) * hop_seconds, fit.window_seconds)
        frame_table = pd.DataFrame({"window": frame_window, "kept": mask,
                                    **{f"{head}_loss": np.where(mask, losses[head], np.nan) for head in LOSS_HEADS}})
        per_window = frame_table.groupby("window").agg(frames=("kept", "size"), kept_frames=("kept", "sum"),
                                                       **{f"{head}_loss": (f"{head}_loss", "mean") for head in LOSS_HEADS})
        per_window = per_window.join(summarise(notes, ["window"]))
        estimate_windows = window_index(estimates["start"], fit.window_seconds)
        per_window["estimate_count"] = pd.Series(estimate_windows).value_counts()
        per_window["unlabelled_count"] = pd.Series(estimate_windows[estimates["unlabelled"].to_numpy()]).value_counts()
        per_window[["note_count", "estimate_count", "unlabelled_count"]] = (
            per_window[["note_count", "estimate_count", "unlabelled_count"]].fillna(0).astype(int))
        per_window["window_start_seconds"] = per_window.index * fit.window_seconds
        window_tables.append(per_window.reset_index().assign(**meta))

    notes = pd.concat(note_tables, ignore_index=True)
    windows = pd.concat(window_tables, ignore_index=True)
    windows["loss"] = windows[[f"{head}_loss" for head in LOSS_HEADS]].sum(axis=1, min_count=1)
    kept = windows[windows["kept_frames"] > 0]
    def item_row(group: pd.DataFrame) -> pd.Series:  # frame-weighted mean loss per item
        weighted = {column: np.average(group[column], weights=group["kept_frames"])
                    for column in [f"{head}_loss" for head in LOSS_HEADS] + ["loss"]}
        return pd.Series({**weighted, "unlabelled_count": group["unlabelled_count"].sum(),
                          "estimate_count": group["estimate_count"].sum()})

    item_table = kept.groupby("item_id").apply(item_row)
    item_table = item_table.join(summarise(notes, ["item_id"]))
    item_table = items[ITEM_COLUMNS].set_index("item_id").join(item_table).reset_index()
    notes.to_parquet(tables_dir / "notes.parquet")
    windows.to_parquet(tables_dir / "windows.parquet")
    item_table.to_parquet(tables_dir / "items.parquet")
    print(item_table.groupby(["answer_key", "split", "instrument"])[["loss", "missed_share", "pitch_suspect_share",
                                                                    "timing_suspect_share"]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/audit_training_loss.yaml")
    main(parser.parse_args().config)
