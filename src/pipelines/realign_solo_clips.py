"""Command: re-align the solo clips' MIDI with a transcription model's outputs, exp030's method (src/align/realign.py).

The solo MIDI has no score positions, so notes that start together (within 1 ms) form one onset group, and no note
counts as grace. Its pitch is already sounding (kept clips passed exp026's pitch checks), so no shift.

Reads the clips of ``run.solo_split.table`` (no ``drop_reason``) and the model's outputs on them from one or more predict
runs (``run.predictions_dirs``, items.parquet + .npz; a clip found in several takes the first). Writes, per variant
(``dtw``, ``snapped``, ``snapped_plucked`` = snapped for the ``run.snap_parts`` instruments, dtw for the rest):

- ``<labels_dir>/<variant>/<clip>.parquet`` + ``.mid``: the re-timed note table and its MIDI
- ``<tables_dir>/solo_split_<variant>.parquet``: the split table with ``midi_path`` on the re-aligned MIDI, every split
- ``<tables_dir>/solo_split_<variant>_<splits>_only.parquet``: the same, but only ``run.hybrid_realigned_splits`` clips
  point at the re-aligned MIDI; the others keep the original (e.g. train re-aligned, val and test unchanged)
- ``<tables_dir>/note_moves.parquet``: one row per note, its start before and after each variant

A clip without model outputs keeps its original MIDI in every table (counted in the log).

Usage: python -m src.pipelines.realign_solo_clips --config experiments/<exp>/configs/realign_solo_clips.yaml
"""
from __future__ import annotations

import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.align.realign import realign_part
from src.notes.midi import midi_to_note_table, note_table_to_midi
from src.pipelines.common import load_run_config

VARIANTS = ("dtw", "snapped", "snapped_plucked")


def realign_clip(clip: dict, prediction_path: str, config) -> pd.DataFrame:
    """Re-time one clip's notes, write every variant; returns the clip's note moves."""
    run = config.run
    transcribe_config = config.transcribe[run.transcriber]  # its frame grid: hop, sample rate, lowest key
    hop_seconds = transcribe_config.hop_length / transcribe_config.sample_rate
    notes = midi_to_note_table(clip["midi_path"])
    notes = notes.assign(part=clip["instrument"], onset_quarter=notes["start"].round(3), is_grace=False)
    outputs = np.load(prediction_path)
    by_variant = realign_part(notes, outputs["onset"], outputs["frame"], config.align.realign, 0,
                              config.notes.table.grace_seconds, hop_seconds, transcribe_config.min_midi)
    by_variant["snapped_plucked"] = by_variant["snapped" if clip["instrument"] in run.snap_parts else "dtw"]
    for variant in VARIANTS:
        folder = Path(run.labels_dir) / variant
        folder.mkdir(parents=True, exist_ok=True)
        by_variant[variant].to_parquet(folder / f"{clip['clip_id']}.parquet")
        note_table_to_midi(by_variant[variant], folder / f"{clip['clip_id']}.mid", dict(config.notes.midi.gm_programs),
                           config.notes.midi.score_velocity, {clip["instrument"]: 0})
    return pd.DataFrame({"clip_id": clip["clip_id"], "instrument": clip["instrument"], "split": clip["split"],
                         "pitch": notes["pitch"].to_numpy(), "old_start": notes["start"].to_numpy(),
                         **{f"{variant}_start": by_variant[variant]["start"].to_numpy() for variant in VARIANTS}})


def _job(args) -> pd.DataFrame | str:
    clip, prediction_path, config = args
    try:
        return realign_clip(clip, prediction_path, config)
    except Exception:
        return f"{clip['clip_id']}\n{traceback.format_exc()}"


def prediction_paths(predictions_dirs: list[str]) -> pd.Series:
    """clip id → its solo prediction file, from the given predict runs (the first run that has a clip wins)."""
    tables = [pd.read_parquet(Path(folder) / "items.parquet") for folder in predictions_dirs]
    items = pd.concat([table[table["answer_key"] == "solo"] for table in tables], ignore_index=True)
    return items.drop_duplicates("item_id").set_index("item_id")["prediction_path"]


def main(config_path: str) -> None:
    config = load_run_config(config_path)
    run = config.run
    clips = pd.read_parquet(run.solo_split.table)
    kept = clips[clips["drop_reason"].isna()]
    paths = prediction_paths(list(run.predictions_dirs))
    to_realign = kept[kept["clip_id"].isin(paths.index)]
    missing = kept[~kept["clip_id"].isin(paths.index)]
    print(f"re-aligning {len(to_realign)} clips {to_realign['split'].value_counts().to_dict()}; "
          f"no model outputs, kept as they are: {len(missing)} {missing['split'].value_counts().to_dict()}", flush=True)

    jobs = [(clip, paths[clip["clip_id"]], config) for clip in to_realign.to_dict("records")]
    moves, failed = [], []
    with ProcessPoolExecutor(run.num_workers) as pool:
        for result in pool.map(_job, jobs, chunksize=8):
            (failed if isinstance(result, str) else moves).append(result)
    for message in failed:
        print("FAILED", message, flush=True)
    moves = pd.concat(moves, ignore_index=True)
    tables_dir = Path(run.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    moves.to_parquet(tables_dir / "note_moves.parquet")

    # Split tables pointing at the re-aligned MIDI (all splits, and only the hybrid splits)
    done = set(moves["clip_id"])
    hybrid = "_".join(run.hybrid_realigned_splits)
    for variant in VARIANTS:
        realigned_midi = clips["clip_id"].map(lambda clip_id: str(Path(run.labels_dir) / variant / f"{clip_id}.mid"))
        is_done = clips["clip_id"].isin(done)
        clips.assign(midi_path=realigned_midi.where(is_done, clips["midi_path"])).to_parquet(
            tables_dir / f"solo_split_{variant}.parquet")
        in_hybrid = is_done & clips["split"].isin(list(run.hybrid_realigned_splits))
        clips.assign(midi_path=realigned_midi.where(in_hybrid, clips["midi_path"])).to_parquet(
            tables_dir / f"solo_split_{variant}_{hybrid}_only.parquet")

    # How far the notes moved, per instrument
    for variant in VARIANTS:
        move = (moves[f"{variant}_start"] - moves["old_start"]).abs() * 1000
        summary = move.groupby(moves["instrument"]).describe(percentiles=[0.5, 0.9])[["count", "50%", "90%", "max"]]
        print(f"--- {variant}: |move| in ms per instrument\n{summary.round(0)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} clips failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/realign_solo_clips.yaml")
    main(parser.parse_args().config)
