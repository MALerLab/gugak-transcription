"""Label fit: how well a trained transcription model's outputs agree with each training label.

Used to find bad labels (the training-loss audit, src/pipelines/audit_training_loss.py). A model trained on
mostly-right labels learns the common case; where its outputs and a label still disagree after training, the
label is suspect. Two views:
- per frame: the training loss itself (binary cross-entropy per head, summed over keys), masked as in training;
- per note: does the onset head fire on the note's key near its start, where does it peak instead (timing),
  and does the frame head prefer another key over the note's middle (pitch).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOSS_HEADS = ("onset", "offset", "frame")


def frame_losses(outputs: dict[str, np.ndarray], labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-frame binary cross-entropy of each head, summed over keys: ``{head: (frames,)}``. Mask not applied."""
    losses = {}
    for head in LOSS_HEADS:
        probability = np.clip(outputs[head].astype(np.float32), 1e-7, 1 - 1e-7)
        target = labels[head].astype(np.float32)
        losses[head] = -(target * np.log(probability) + (1 - target) * np.log(1 - probability)).sum(axis=1)
    return losses


def note_fit(notes: pd.DataFrame, onset: np.ndarray, frame: np.ndarray, hop_seconds: float, min_pitch: int,
             config) -> pd.DataFrame:
    """One row per note of ``notes`` (same order): how the model's onset and frame heads fit it.

    Columns:
        onset_peak: highest onset-head value on the note's key within ±``onset_match_frames`` of its start.
        onset_peak_any_key: the same over every key (the model hears *a* start here, maybe on another key).
        timing_offset_seconds: where the onset head peaks on the note's key within ±``timing_search_seconds``,
            minus the label's start (positive = the sound starts after the label); NaN if that peak is below
            ``timing_peak_minimum``.
        frame_own: mean frame-head value on the note's key over the note's middle.
        best_shift / frame_best_shift: the key shift among ``pitch_shifts`` with the highest such mean, and that mean.

    Args:
        notes: note table (``pitch``, ``start``, ``duration`` in seconds).
        onset, frame: (frames, keys) model outputs.
        hop_seconds: frame hop.
        min_pitch: MIDI number of key 0.
        config: the `configs/evaluate/label_fit.yaml` settings.
    """
    num_frames, num_keys = onset.shape
    match, search = config.onset_match_frames, int(round(config.timing_search_seconds / hop_seconds))
    shifts = np.array(list(config.pitch_shifts))
    middle_from, middle_to = config.note_middle
    rows = []
    for pitch, start, duration in zip(notes["pitch"].to_numpy(int), notes["start"].to_numpy(float),
                                      notes["duration"].to_numpy(float)):
        key, exact = pitch - min_pitch, start / hop_seconds
        centre = int(round(exact))
        row = {"onset_peak": np.nan, "onset_peak_any_key": np.nan, "timing_offset_seconds": np.nan,
               "frame_own": np.nan, "best_shift": 0, "frame_best_shift": np.nan}
        if not 0 <= key < num_keys or not 0 <= centre < num_frames:
            rows.append(row)
            continue
        near = slice(max(centre - match, 0), min(centre + match + 1, num_frames))
        row["onset_peak"] = float(onset[near, key].max())
        row["onset_peak_any_key"] = float(onset[near].max())
        low, high = max(centre - search, 0), min(centre + search + 1, num_frames)
        trace = onset[low:high, key].astype(np.float32)
        if trace.max() >= config.timing_peak_minimum:
            row["timing_offset_seconds"] = float((low + int(trace.argmax()) - exact) * hop_seconds)
        first = int(np.floor((start + middle_from * duration) / hop_seconds))
        last = max(int(np.ceil((start + middle_to * duration) / hop_seconds)), first + 1)
        span = frame[max(first, 0):min(last, num_frames)].astype(np.float32)
        if len(span):
            means = span.mean(axis=0)
            row["frame_own"] = float(means[key])
            valid = [(shift, means[key + shift]) for shift in shifts if 0 <= key + shift < num_keys]
            if valid:
                best_shift, best_mean = max(valid, key=lambda pair: pair[1])
                row["best_shift"], row["frame_best_shift"] = int(best_shift), float(best_mean)
        rows.append(row)
    return pd.DataFrame(rows, index=notes.index)


def unlabelled_detections(estimates: pd.DataFrame, notes: pd.DataFrame, tolerance_seconds: float) -> np.ndarray:
    """Per estimated note: True if no reference note of the same pitch starts within ±``tolerance_seconds``.

    A cheap stand-in for unmatched estimates (no one-to-one matching): where a trained model keeps writing notes
    the labels don't have, the labels may be missing notes, or placed elsewhere.
    """
    unmatched = np.ones(len(estimates), bool)
    reference = notes.groupby("pitch")["start"].apply(lambda starts: np.sort(starts.to_numpy(float)))
    for index, (pitch, start) in enumerate(zip(estimates["pitch"].to_numpy(int), estimates["start"].to_numpy(float))):
        if pitch not in reference.index:
            continue
        starts = reference[pitch]
        position = np.searchsorted(starts, start)
        nearest = min((abs(starts[i] - start) for i in (position - 1, position) if 0 <= i < len(starts)), default=np.inf)
        unmatched[index] = nearest > tolerance_seconds
    return unmatched


def window_index(times_seconds: np.ndarray, window_seconds: float) -> np.ndarray:
    """Which fixed-length window each time falls in (0, 1, 2, …)."""
    return np.floor(np.asarray(times_seconds, float) / window_seconds).astype(int)
