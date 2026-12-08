"""Command: re-align the six dragon labels of every usable stem with a transcription model's outputs.

Reads exp001's per-stem note tables (written pitch, current timing) and one predict run's outputs on the same
stems (predict_onsets_frames or predict_classic_pitch, named by ``run.transcriber``), re-times each part
(src/align/realign.py) and writes, per variant (``dtw``, ``snapped``, and ``snapped_plucked`` = snapped for the ``run.snap_parts`` instruments, dtw for the rest):

- ``<labels_dir>/<variant>/cache/aligned/<song>_per_stem.parquet``: the re-timed note tables, exp001's columns
  (grace windows for training and scoring come from these, as from exp001's)
- ``<labels_dir>/<variant>/aligned_midi/per_stem/<song>.mid``: the MIDI at sounding pitch, as exp001 wrote it
- ``<labels_dir>/<variant>_<splits>_only/``: the same folders where only those splits' songs are re-aligned and
  every other song links to ``run.hybrid_fallback``'s files (exp001's), e.g. train re-aligned, val and test unchanged
- ``<tables_dir>/note_moves.parquet``: one row per note, its start before and after each variant

Usage: python -m src.pipelines.realign_stems --config experiments/<exp>/configs/realign_stems.yaml
"""
from __future__ import annotations

import argparse
import os
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.align.realign import realign_part
from src.notes.midi import note_table_to_midi
from src.pipelines.common import load_run_config
from src.pipelines.write_listening import sounding_shifts

VARIANTS = ("dtw", "snapped", "snapped_plucked")


def label_set_paths(labels_dir: Path, variant: str, song_id: str) -> tuple[Path, Path]:
    """(note table, MIDI) paths of one song in one label set."""
    return (labels_dir / variant / "cache" / "aligned" / f"{song_id}_per_stem.parquet",
            labels_dir / variant / "aligned_midi" / "per_stem" / f"{song_id}.mid")


def realign_song(song_id: str, song_items: list[dict], shifts: dict, config) -> pd.DataFrame:
    """Re-time every predicted part of one song, write both variants; returns the song's note moves."""
    run = config.run
    old = pd.read_parquet(Path(run.six_dragon.aligned_cache_dir) / f"{song_id}_per_stem.parquet")
    transcribe_config = config.transcribe[run.transcriber]  # its frame grid: hop, sample rate, lowest key
    hop_seconds = transcribe_config.hop_length / transcribe_config.sample_rate
    piece = old["piece"].iloc[0]
    retimed, old_parts = {variant: [] for variant in VARIANTS}, []
    for part, notes in old.groupby("part", sort=False):
        notes = notes.reset_index(drop=True)
        old_parts.append(notes)
        item = next((item for item in song_items if item["instrument"] == part), None)
        if item is None:  # no stem prediction for this part: keep its timing
            for variant in VARIANTS:
                retimed[variant].append(notes)
            continue
        outputs = np.load(item["prediction_path"])
        by_variant = realign_part(notes, outputs["onset"], outputs["frame"], config.align.realign,
                                  shifts.get((piece, part), 0), config.notes.table.grace_seconds, hop_seconds,
                                  transcribe_config.min_midi)
        by_variant["snapped_plucked"] = by_variant["snapped" if part in run.snap_parts else "dtw"]
        for variant in VARIANTS:
            retimed[variant].append(by_variant[variant])

    labels_dir = Path(run.labels_dir)
    part_shift = {part: shifts.get((piece, part), 0) for part in old["part"].unique()}
    tables = {variant: pd.concat(retimed[variant], ignore_index=True) for variant in VARIANTS}
    for variant, table in tables.items():
        table_path, midi_path = label_set_paths(labels_dir, variant, song_id)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(table_path)
        note_table_to_midi(table, midi_path, dict(config.notes.midi.gm_programs), config.notes.midi.score_velocity,
                           part_shift)
    return note_moves(song_id, pd.concat(old_parts, ignore_index=True), tables)


def note_moves(song_id: str, old: pd.DataFrame, retimed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per note: its start before and after each variant (rows in the same order in every table)."""
    moves = old[["part", "onset_quarter", "pitch", "is_grace", "start"]].rename(columns={"start": "old_start"})
    for variant, table in retimed.items():
        moves[f"{variant}_start"] = table["start"].to_numpy()
    return moves.assign(song_id=song_id)


def _job(args) -> pd.DataFrame | str:
    song_id, song_items, shifts, config = args
    try:
        return realign_song(song_id, song_items, shifts, config)
    except Exception:
        return f"{song_id}\n{traceback.format_exc()}"


def link_hybrid_set(labels_dir: Path, variant: str, songs: pd.DataFrame, realigned_splits: list[str], config) -> None:
    """A label set where only ``realigned_splits`` songs are re-aligned; the others link to ``run.hybrid_fallback``."""
    hybrid = f"{variant}_{'_'.join(realigned_splits)}_only"
    fallback = config.run.hybrid_fallback
    original_cache, original_midi = Path(fallback.aligned_cache_dir), Path(fallback.midi_dir)
    for song_id, split in zip(songs["song_id"], songs["split"]):
        table_link, midi_link = label_set_paths(labels_dir, hybrid, song_id)
        if split in realigned_splits:
            table_source, midi_source = label_set_paths(labels_dir, variant, song_id)
        else:
            table_source, midi_source = original_cache / f"{song_id}_per_stem.parquet", original_midi / f"{song_id}.mid"
        for link, source in ((table_link, table_source), (midi_link, midi_source)):
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            os.symlink(source.resolve(), link)


def main(config_path: str) -> None:
    config = load_run_config(config_path)
    run = config.run
    items = pd.read_parquet(Path(run.predictions_dir) / "items.parquet")
    items = items[items["answer_key"] == "six_dragon"]
    shifts = sounding_shifts(pd.read_parquet(run.six_dragon.alignment_quality_table))
    songs = items.groupby("source_id")["split"].first().rename_axis("song_id").reset_index()
    print(f"re-aligning {len(items)} stems of {len(songs)} songs", flush=True)

    jobs = [(song_id, items[items["source_id"] == song_id].to_dict("records"), shifts, config) for song_id in songs["song_id"]]
    moves, failed = [], []
    with ProcessPoolExecutor(run.num_workers) as pool:
        for result in pool.map(_job, jobs):
            (failed if isinstance(result, str) else moves).append(result)
    for message in failed:
        print("FAILED", message, flush=True)
    moves = pd.concat(moves, ignore_index=True).merge(songs, on="song_id")
    Path(run.tables_dir).mkdir(parents=True, exist_ok=True)
    moves.to_parquet(Path(run.tables_dir) / "note_moves.parquet")
    for variant in VARIANTS:
        link_hybrid_set(Path(run.labels_dir), variant, songs, list(run.hybrid_realigned_splits), config)

    # How far the notes moved, per instrument (non-grace notes)
    main_notes = moves[~moves["is_grace"]]
    for variant in VARIANTS:
        move = (main_notes[f"{variant}_start"] - main_notes["old_start"]).abs() * 1000
        summary = move.groupby(main_notes["part"]).describe(percentiles=[0.5, 0.9])[["count", "50%", "90%", "max"]]
        print(f"--- {variant}: |move| in ms per instrument\n{summary.round(0)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} songs failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/realign_stems.yaml")
    main(parser.parse_args().config)
