"""Command: do the six dragon labels run early or late against their stems, steadily or wandering?

Shifts each reference's notes against two judges of the audio (src/evaluate/label_timing.py): a
tracked f0 curve (every instrument) and detected onsets (plucked instruments). Six dragon = exp001's
aligned MIDI on single stems, every split, both label sets (per-stem and per-song alignment). The
solo answer key (clips against their own MIDI, timed independently of exp001) is the control: a
judge that is itself early or late shows up there too.

Writes <f0_dir>/<answer key>/<item_id>.npz (tracked once per audio; files already there are skipped,
so an interrupted run resumes) and, in <tables_dir>: items.parquet (best shift per item × label set
× judge), curves.parquet (score per shift), windows.parquet (best pitch shift per window).

Usage: python -m src.pipelines.audit_label_timing --config experiments/<exp>/configs/audit_label_timing.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.datasets.answer_keys import six_dragon_stem_pairs, solo_clip_pairs
from src.evaluate.label_timing import best_shift
from src.pipelines.common import audit_items, load_run_config, track_items


def list_items(config) -> pd.DataFrame:
    """Every (audio, reference MIDI) pair: six dragon once per label set, plus the solo control."""
    run = config.run
    six_dragon = run.six_dragon
    tables = [six_dragon_stem_pairs(six_dragon.quality_table, six_dragon.match_table, midi_dir, list(six_dragon.splits),
                                    config.datasets.separation, config.datasets.instruments).assign(label_set=label_set)
              for label_set, midi_dir in six_dragon.label_sets.items()]
    solo = run.solo
    tables.append(solo_clip_pairs(solo.clips_table, solo.partition, solo.reference_check_table,
                                  solo.max_reference_transposition).assign(label_set="solo_midi"))
    return pd.concat(tables, ignore_index=True)


def summarise(item_table: pd.DataFrame, curve_table: pd.DataFrame) -> pd.DataFrame:
    """Per answer key × label set × judge × instrument: the best shift of the pooled curve and the item medians."""
    pitch = curve_table[curve_table["judge"] == "pitch"]
    pooled_pitch = (pitch.groupby(["answer_key", "label_set", "judge", "instrument", "shift_seconds"])[["hits", "scored"]]
                    .sum().assign(score=lambda t: t["hits"] / t["scored"].clip(lower=1))["score"])
    pooled_onsets = (curve_table[curve_table["judge"] == "onsets"]
                     .groupby(["answer_key", "label_set", "judge", "instrument", "shift_seconds"])["score"].mean())
    pooled = pd.concat([pooled_pitch, pooled_onsets]).reset_index()
    pooled_best = (pooled.groupby(["answer_key", "label_set", "judge", "instrument"])
                   .apply(lambda t: best_shift(t["shift_seconds"].to_numpy(), t["score"].to_numpy()), include_groups=False)
                   .rename("pooled_best_shift_seconds"))
    medians = item_table.groupby(["answer_key", "label_set", "judge", "instrument"]).agg(
        items=("item_id", "size"), items_peak_at_range_edge=("peak_at_range_edge", "sum"),
        median_item_best_shift_seconds=("best_shift_seconds", "median"),
        median_window_shift_iqr_seconds=("window_shift_iqr_seconds", "median"),
        median_window_shift_slope_seconds_per_minute=("window_shift_slope_seconds_per_minute", "median"))
    return medians.join(pooled_best).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/audit_label_timing.yaml")
    config = load_run_config(parser.parse_args().config)
    run = config.run
    items = list_items(config)
    if run.limit_items:
        items = items.groupby("label_set", group_keys=False).head(run.limit_items)
    print(items.groupby(["answer_key", "label_set", "instrument"]).size())
    track_items(items.drop_duplicates(["answer_key", "item_id"]), config)
    item_table, curve_table, window_table = audit_items(items, config)
    tables_dir = Path(run.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    item_table.to_parquet(tables_dir / "items.parquet")
    curve_table.to_parquet(tables_dir / "curves.parquet")
    window_table.to_parquet(tables_dir / "windows.parquet")
    summary = summarise(item_table, curve_table)
    summary.to_parquet(tables_dir / "summary_by_instrument.parquet")
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
