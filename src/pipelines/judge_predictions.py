"""Command: exp006's model-free judges on the notes several models predicted, side by side.

No answer key is involved: each model's predicted MIDI is shifted against the stem audio's f0 track (pitch judge,
every instrument) and its detected onsets (onset judge, plucked instruments), exactly as audit_label_timing does for
labels. The tie-breaker when two answer keys disagree on which model is better.

Reads, per model in ``run.models`` (name → its experiment folder): ``tables/scores.parquet`` (which items it was
scored on, their audio) and ``midi/<answer key>/<item_id>.mid`` (its predicted notes). Judges the items of
``run.answer_key`` in ``run.splits``; tracks f0 only where ``run.f0_dir`` has none yet.

Writes <tables_dir>/judges_predictions.parquet (one row per item × model × judge, column ``label_set`` = model name)
and prints the mean score at zero shift per judge × instrument × model.

Usage: python -m src.pipelines.judge_predictions --config experiments/<exp>/configs/judge_predictions.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.pipelines.common import audit_items, load_run_config, track_items


def list_items(config) -> pd.DataFrame:
    """Every scored item of every model, its predicted MIDI as the reference; ``label_set`` = the model's name."""
    run = config.run
    tables = []
    for name, experiment_dir in run.models.items():
        scores = pd.read_parquet(Path(experiment_dir) / "tables" / "scores.parquet")
        items = scores[(scores["answer_key"] == run.answer_key) & scores["split"].isin(list(run.splits))].copy()
        items["reference_midi_path"] = [str(Path(experiment_dir) / "midi" / run.answer_key / f"{item_id}.mid")
                                        for item_id in items["item_id"]]
        items["reference_part"] = None  # predicted MIDI: one instrument per file
        tables.append(items.assign(label_set=name))
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/judge_predictions.yaml")
    config = load_run_config(parser.parse_args().config)
    run = config.run
    items = list_items(config)
    if run.limit_items:
        items = items.groupby("label_set", group_keys=False).head(run.limit_items)
    print(items.groupby(["label_set", "instrument"]).size().unstack("label_set"))
    track_items(items.drop_duplicates(["answer_key", "item_id"]), config)
    item_table, _, _ = audit_items(items, config)
    tables_dir = Path(run.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    item_table.to_parquet(tables_dir / "judges_predictions.parquet")
    summary = item_table.groupby(["judge", "instrument", "label_set"])["score_at_zero"].mean().unstack("label_set")
    print(summary.round(3))
