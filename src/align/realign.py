"""Re-align a stem's timed score notes to its audio with a transcription model's outputs.

exp001 timed the six dragon MusicXML with hand-made features (chroma + DLNCO, MrMsDTW). A fine-tuned
Onsets and Frames model "hears" notes better than those features, so its outputs re-time the same notes:

1. Render the stem's notes on their current timing as a piano roll (frames + onsets), on the model's frame grid.
2. DTW between that roll and the model's frame and onset probabilities, in a band around the current timing
   (both axes are audio time, so the current timing is the diagonal), with a mild pull back to the diagonal.
3. Optionally snap each onset group (the notes sharing one score position) to the nearest strong model onset
   peak at its pitches, within a small window and without crossing its neighbours.
4. Re-time every note through the new group times: starts land on them, ends follow by interpolation.

The idea follows NoteEM (Maman & Bermano 2022): align the score with the transcriber's own predictions,
retrain on the result, repeat. Only the timing changes: same notes, same pitches, same grace-note rule.
"""
from __future__ import annotations

import numba
import numpy as np
import pandas as pd


def score_rolls(notes: pd.DataFrame, num_frames: int, hop_seconds: float, min_midi: int, num_keys: int,
                onset_half_width_frames: float) -> tuple[np.ndarray, np.ndarray]:
    """(frame roll, onset roll), each ``(num_frames, num_keys)``, of non-grace notes on their current timing.

    The onset roll is a triangle around each exact start, as the model was trained to output.
    """
    frame_roll = np.zeros((num_frames, num_keys), dtype=np.float32)
    onset_roll = np.zeros((num_frames, num_keys), dtype=np.float32)
    frames = np.arange(num_frames)
    for start, end, pitch in zip(notes["start"], notes["start"] + notes["duration"], notes["pitch"]):
        key = int(pitch) - min_midi
        if not 0 <= key < num_keys:
            continue
        frame_roll[int(round(start / hop_seconds)):max(int(round(end / hop_seconds)), int(round(start / hop_seconds)) + 1), key] = 1.0
        exact = start / hop_seconds
        near = slice(max(int(np.floor(exact - onset_half_width_frames)), 0),
                     min(int(np.ceil(exact + onset_half_width_frames)) + 1, num_frames))
        triangle = np.clip(1.0 - np.abs(frames[near] - exact) / onset_half_width_frames, 0.0, 1.0)
        onset_roll[near, key] = np.maximum(onset_roll[near, key], triangle)
    return frame_roll, onset_roll


def banded_cost(model_frame: np.ndarray, model_onset: np.ndarray, frame_roll: np.ndarray, onset_roll: np.ndarray,
                band_frames: int, frame_weight: float, onset_weight: float, diagonal_weight: float) -> np.ndarray:
    """Cost of matching audio frame i to score frame j = i + d, for every d in [-band, band]: ``(num_frames, 2·band+1)``.

    Cost = frame_weight · Σ|model frame − score frame| + onset_weight · Σ|model onset − score onset| (summed over keys)
    + diagonal_weight · (d / band)², the pull back to the current timing. Outside the stem: infinite.
    """
    num_frames = model_frame.shape[0]
    offsets = np.arange(-band_frames, band_frames + 1)
    cost = np.full((num_frames, len(offsets)), np.inf, dtype=np.float64)
    for column, offset in enumerate(offsets):
        audio = np.arange(max(0, -offset), min(num_frames, num_frames - offset))
        score = audio + offset
        frame_term = np.abs(model_frame[audio] - frame_roll[score]).sum(axis=1)
        onset_term = np.abs(model_onset[audio] - onset_roll[score]).sum(axis=1)
        cost[audio, column] = (frame_weight * frame_term + onset_weight * onset_term
                               + diagonal_weight * (offset / band_frames) ** 2)
    return cost


@numba.njit(cache=True)
def _banded_dtw(cost: np.ndarray, band_frames: int) -> np.ndarray:
    """Banded DTW from (0, 0) to (N−1, N−1), steps (1,1), (2,1), (1,2) (local tempo 0.5–2×).

    ``cost[i, d]`` is audio frame i against score frame i + d − band. Returns the path as (audio, score) rows.
    """
    num_frames, width = cost.shape
    accumulated = np.full((num_frames, width), np.inf)
    accumulated[0, band_frames] = cost[0, band_frames]
    for i in range(1, num_frames):
        for column in range(width):
            here = cost[i, column]
            if not np.isfinite(here):
                continue
            best = np.inf
            # (1,1): previous (i−1, j−1) has the same offset
            best = min(best, accumulated[i - 1, column] + here)
            # (2,1): audio twice as slow; previous (i−2, j−1) has offset + 1, cost of (i−1, j) counted too
            if i >= 2 and column + 1 < width:
                best = min(best, accumulated[i - 2, column + 1] + cost[i - 1, column + 1] + here)
            # (1,2): audio twice as fast; previous (i−1, j−2) has offset − 1, cost of (i, j−1) counted too
            if column >= 1:
                middle = cost[i, column - 1]
                best = min(best, accumulated[i - 1, column - 1] + middle + here)
            accumulated[i, column] = best
    # Backtrack from the last frame on the diagonal
    path_audio, path_score = [num_frames - 1], [num_frames - 1]
    i, column = num_frames - 1, band_frames
    while i > 0:
        here = cost[i, column]
        target = accumulated[i, column]
        if abs(accumulated[i - 1, column] + here - target) < 1e-6 * max(1.0, abs(target)):
            i -= 1
        elif i >= 2 and column + 1 < width and abs(accumulated[i - 2, column + 1] + cost[i - 1, column + 1] + here - target) < 1e-6 * max(1.0, abs(target)):
            i, column = i - 2, column + 1
        else:
            i, column = i - 1, column - 1
        path_audio.append(i)
        path_score.append(i + column - band_frames)
    return np.stack((np.array(path_audio[::-1]), np.array(path_score[::-1])))


def dtw_time_map(cost: np.ndarray, band_frames: int, hop_seconds: float):
    """Current time (s) → new time (s) along the cheapest banded path; one audio time per score frame (mean)."""
    path = _banded_dtw(cost, band_frames)
    score_frames, inverse = np.unique(path[1], return_inverse=True)
    audio_frames = np.bincount(inverse, weights=path[0]) / np.bincount(inverse)
    return lambda seconds: np.interp(np.asarray(seconds) / hop_seconds, score_frames, audio_frames) * hop_seconds


def onset_groups(notes: pd.DataFrame) -> pd.DataFrame:
    """One row per score position of the part: ``onset_quarter``, current ``anchor`` time (s), ``keys`` (pitches).

    A group's anchor is its earliest start (the grace note's, when it has one): where its first attack sounds.
    """
    grouped = notes.groupby(notes["onset_quarter"].round(6), sort=True)
    return pd.DataFrame({"onset_quarter": list(grouped.groups),
                         "anchor": grouped["start"].min().to_numpy(),
                         "pitches": [sorted(set(group["pitch"].astype(int))) for _, group in grouped]})


def snap_anchors(anchors: np.ndarray, pitches: list[list[int]], model_onset: np.ndarray, hop_seconds: float,
                 min_midi: int, window_seconds: float, peak_threshold: float, min_gap_seconds: float) -> np.ndarray:
    """Move each anchor to the strongest model onset peak at its pitches within ±window, if one beats the threshold.

    Peaks are refined between frames by a parabola through the peak and its neighbours. Anchors keep their
    order: each stays at least ``min_gap_seconds`` after the previous (snapped) one and before the next.
    """
    num_frames, num_keys = model_onset.shape
    snapped = anchors.copy()
    for index, (anchor, group_pitches) in enumerate(zip(anchors, pitches)):
        keys = [p - min_midi for p in group_pitches if 0 <= p - min_midi < num_keys]
        lower = anchor - window_seconds
        upper = anchor + window_seconds
        if index > 0:
            lower = max(lower, snapped[index - 1] + min_gap_seconds)
        if index + 1 < len(anchors):
            upper = min(upper, anchors[index + 1] - min_gap_seconds)
        first, last = max(int(np.ceil(lower / hop_seconds)), 1), min(int(np.floor(upper / hop_seconds)), num_frames - 2)
        if not keys or last < first:
            snapped[index] = max(anchor, snapped[index - 1] + min_gap_seconds) if index > 0 else anchor
            continue
        strength = model_onset[:, keys].max(axis=1)
        peak = first + int(np.argmax(strength[first:last + 1]))
        if strength[peak] < peak_threshold:
            snapped[index] = max(anchor, snapped[index - 1] + min_gap_seconds) if index > 0 else anchor
            continue
        before, here, after = strength[peak - 1], strength[peak], strength[peak + 1]
        curvature = before - 2 * here + after
        fraction = 0.5 * (before - after) / curvature if curvature < 0 else 0.0
        snapped[index] = float(np.clip((peak + np.clip(fraction, -0.5, 0.5)) * hop_seconds, lower, upper))
    return snapped


def retime_notes(notes: pd.DataFrame, groups: pd.DataFrame, new_anchors: np.ndarray, grace_seconds: float) -> pd.DataFrame:
    """Re-time a part's notes from its groups' new anchors.

    Starts land on their group's anchor (a main note with a grace note keeps exp001's rule: it starts
    ``grace_seconds`` later). Ends map through the piecewise-linear current → new anchor map, so an end that
    met a later group's start still meets it; past the last anchor the last shift carries on.
    """
    old_anchors = groups["anchor"].to_numpy()
    shifts = new_anchors - old_anchors

    def anchor_map(seconds: np.ndarray) -> np.ndarray:
        return seconds + np.interp(seconds, old_anchors, shifts)

    retimed = notes.copy()
    anchor_of_note = pd.Series(new_anchors, index=groups["onset_quarter"].to_numpy())
    new_anchor = anchor_of_note.loc[notes["onset_quarter"].round(6).to_numpy()].to_numpy()
    is_grace = notes["is_grace"].to_numpy()
    end = np.where(is_grace, new_anchor + grace_seconds, anchor_map((notes["start"] + notes["duration"]).to_numpy()))
    # A main note sharing its score position with a grace note starts after it (src/notes/table.py)
    keys = pd.MultiIndex.from_arrays([notes["part"], notes["onset_quarter"].round(6)])
    delayed = keys.isin(keys[is_grace]) & ~is_grace
    start = np.where(delayed, np.minimum(new_anchor + grace_seconds, end - 1e-3), new_anchor)
    retimed["start"] = start
    retimed["duration"] = np.maximum(end - start, 1e-3)
    return retimed


def realign_part(notes: pd.DataFrame, model_onset: np.ndarray, model_frame: np.ndarray, config,
                 sounding_shift: int, grace_seconds: float, hop_seconds: float, min_midi: int) -> dict[str, pd.DataFrame]:
    """Re-time one stem's notes (one part of one song, written pitch, current timing) from the model's outputs.

    Args:
        notes: the part's timed note table (exp001's per-stem cache rows).
        model_onset, model_frame: ``(frames, keys)`` probabilities on the stem.
        config: the `configs/align/realign.yaml` settings.
        sounding_shift: semitones from written to sounding pitch (the model hears sounding pitch).
        grace_seconds: exp001's fixed grace-note length.
        hop_seconds, min_midi: the model's frame hop and lowest key.

    Returns:
        ``{"dtw": …, "snapped": …}``: the notes after the DTW step, and after the onset snap too.
    """
    model_onset, model_frame = model_onset.astype(np.float32), model_frame.astype(np.float32)
    num_frames, num_keys = model_onset.shape
    sounding = notes.assign(pitch=notes["pitch"] + sounding_shift)
    band_frames = int(round(config.band_seconds / hop_seconds))
    frame_roll, onset_roll = score_rolls(sounding[~sounding["is_grace"]], num_frames, hop_seconds, min_midi, num_keys,
                                         config.onset_half_width_frames)
    cost = banded_cost(model_frame, model_onset, frame_roll, onset_roll, band_frames, config.frame_weight,
                       config.onset_weight, config.diagonal_weight)
    time_map = dtw_time_map(cost, band_frames, hop_seconds)

    groups = onset_groups(sounding)
    dtw_anchors = np.maximum.accumulate(time_map(groups["anchor"].to_numpy()))
    snapped_anchors = snap_anchors(dtw_anchors, list(groups["pitches"]), model_onset, hop_seconds, min_midi,
                                   config.snap_window_seconds, config.snap_peak_threshold, config.min_gap_seconds)
    return {"dtw": retime_notes(notes, groups, dtw_anchors, grace_seconds),
            "snapped": retime_notes(notes, groups, snapped_anchors, grace_seconds)}
