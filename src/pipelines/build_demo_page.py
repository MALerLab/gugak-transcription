"""Command: the weekly demo page, a model's transcription against the real stem audio, one clip per instrument.

For each instrument, takes the test stem whose score sits closest to that instrument's median (so the clip is
typical, not cherry-picked), then the 30 s window whose own onset F1 is closest to the stem's score. Writes
<out_dir>/{index.html, clips.json, audio/<instrument>.mp3}, ready for publishing as one artifact
(page template: src/render/demo_page.html).

Usage: python -m src.pipelines.build_demo_page --config experiments/<exp>/configs/build_demo_page.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import mir_eval
import numpy as np
import pandas as pd

from src.evaluate.transcription import reference_notes
from src.pipelines.common import load_run_config

TEMPLATE = Path(__file__).parents[1] / "render" / "demo_page.html"
KOREAN_NAMES = {"daegeum": "대금", "piri": "피리", "haegeum": "해금", "ajaeng": "아쟁", "gayageum": "가야금",
                "geomungo": "거문고"}


def midi_to_hz(pitches: np.ndarray) -> np.ndarray:
    return 440.0 * 2 ** ((pitches - 69) / 12)


def matched_note_indices(label_intervals: np.ndarray, label_pitches: np.ndarray, predicted_intervals: np.ndarray,
                         predicted_pitches: np.ndarray, onset_tolerance_seconds: float,
                         pitch_tolerance_cents: float) -> tuple[set[int], set[int]]:
    """(matched label indices, matched prediction indices) under onset + pitch matching, offsets ignored."""
    if len(label_pitches) == 0 or len(predicted_pitches) == 0:
        return set(), set()
    pairs = mir_eval.transcription.match_notes(
        label_intervals, midi_to_hz(label_pitches), predicted_intervals, midi_to_hz(predicted_pitches),
        onset_tolerance=onset_tolerance_seconds, pitch_tolerance=pitch_tolerance_cents, offset_ratio=None)
    return {label for label, _ in pairs}, {prediction for _, prediction in pairs}


def notes_starting_in(intervals: np.ndarray, pitches: np.ndarray, start: float, end: float):
    keep = (intervals[:, 0] >= start) & (intervals[:, 0] < end)
    return intervals[keep], pitches[keep]


def onset_f1(label_count: int, predicted_count: int, matched_count: int) -> float:
    return 2 * matched_count / (label_count + predicted_count) if label_count + predicted_count else 0.0


def pick_typical_stems(scores: pd.DataFrame, score_column: str, exclude_songs: list[str]) -> pd.DataFrame:
    """Per instrument, the test stem whose score is closest to that instrument's median (excluded songs skipped)."""
    picks = []
    for instrument, stems in scores.groupby("instrument"):
        median = stems[score_column].median()
        usable = stems[~stems["source_id"].str[:4].isin(exclude_songs)]
        pick = usable.loc[(usable[score_column] - median).abs().idxmin()].copy()
        pick["instrument_median"] = median
        picks.append(pick)
    return pd.DataFrame(picks)


def pick_typical_window(label_intervals, label_pitches, predicted_intervals, predicted_pitches, target_f1: float,
                        duration_seconds: float, run) -> tuple[float, float]:
    """(window start, window F1): the window whose own onset F1 is closest to target_f1, with enough label notes."""
    best = None
    for start in np.arange(0.0, max(duration_seconds - run.clip_seconds, 0.0) + 1e-9, run.window_step_seconds):
        end = start + run.clip_seconds
        labels = notes_starting_in(label_intervals, label_pitches, start, end)
        predictions = notes_starting_in(predicted_intervals, predicted_pitches, start, end)
        if len(labels[1]) < run.min_label_notes:
            continue
        matched_labels, _ = matched_note_indices(*labels, *predictions, run.onset_tolerance_seconds,
                                                 run.pitch_tolerance_cents)
        window_f1 = onset_f1(len(labels[1]), len(predictions[1]), len(matched_labels))
        candidate = (abs(window_f1 - target_f1), -len(labels[1]), float(start), window_f1)
        best = candidate if best is None or candidate < best else best
    return best[2], best[3]


def note_rows(intervals: np.ndarray, pitches: np.ndarray, matched: set[int], window_start: float) -> list[list]:
    """[onset, offset, pitch, hit] per note, times relative to the window start."""
    return [[round(float(on - window_start), 4), round(float(off - window_start), 4), int(pitch), int(index in matched)]
            for index, ((on, off), pitch) in enumerate(zip(intervals, pitches))]


def cut_audio_clip(audio_path: str, start: float, seconds: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}",
                    "-i", audio_path, "-ac", "1", "-b:a", "160k", str(out_path)], check=True)


def build_clip(stem: pd.Series, run) -> dict:
    """One instrument's clip: window choice, matched notes, audio file."""
    label_intervals, label_pitches = reference_notes(stem["reference_midi_path"], stem["reference_part"])
    predicted_intervals, predicted_pitches = reference_notes(str(Path(run.prediction_midi_dir) / f"{stem['item_id']}.mid"))
    window_start, window_f1 = pick_typical_window(label_intervals, label_pitches, predicted_intervals, predicted_pitches,
                                                  stem[run.score_column], stem["duration_seconds"], run)
    window_end = window_start + run.clip_seconds
    labels = notes_starting_in(label_intervals, label_pitches, window_start, window_end)
    predictions = notes_starting_in(predicted_intervals, predicted_pitches, window_start, window_end)
    matched_labels, matched_predictions = matched_note_indices(*labels, *predictions, run.onset_tolerance_seconds,
                                                               run.pitch_tolerance_cents)
    audio_name = f"audio/{stem['instrument']}.mp3"
    cut_audio_clip(stem["audio_path"], window_start, run.clip_seconds, Path(run.out_dir) / audio_name)
    return {"item_id": stem["item_id"], "instrument": stem["instrument"],
            "instrument_korean": KOREAN_NAMES.get(stem["instrument"], stem["instrument"]),
            "song": stem["source_id"], "window_start": round(window_start, 2), "seconds": run.clip_seconds,
            "stem_f1": round(float(stem[run.score_column]), 3), "instrument_median_f1": round(float(stem["instrument_median"]), 3),
            "clip_f1": round(window_f1, 3), "audio": audio_name,
            "labels": note_rows(*labels, matched_labels, window_start),
            "predictions": note_rows(*predictions, matched_predictions, window_start)}


def main(run) -> None:
    scores = pd.read_parquet(run.scores_table)
    scores = scores[(scores["answer_key"] == run.answer_key) & (scores["split"] == run.split)]
    order = list(KOREAN_NAMES)
    stems = pick_typical_stems(scores, run.score_column, list(run.exclude_songs))
    stems = stems.sort_values("instrument", key=lambda column: column.map(order.index))
    clips = [build_clip(stem, run) for _, stem in stems.iterrows()]

    # Page data + template
    out_dir = Path(run.out_dir)
    overall = scores.groupby("instrument")[run.score_column].mean().mean()
    page_data = {"model_name": run.model_name, "key_name": run.key_name, "week": run.week,
                 "overall_f1": round(float(overall), 3), "clips": clips}
    (out_dir / "clips.json").write_text(json.dumps(page_data, ensure_ascii=False))
    shutil.copy(TEMPLATE, out_dir / "index.html")
    for clip in clips:
        print(f"{clip['instrument']:9s} {clip['song']}  stem {clip['stem_f1']:.3f} (median {clip['instrument_median_f1']:.3f})"
              f"  window {clip['window_start']:.0f}s  clip {clip['clip_f1']:.3f}  labels {len(clip['labels'])}"
              f"  predictions {len(clip['predictions'])}")
    print(f"overall {overall:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/build_demo_page.yaml")
    main(load_run_config(parser.parse_args().config).run)
