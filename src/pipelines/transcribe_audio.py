"""Command: transcribe any audio files of one instrument into MIDI with ClassicPitch (stock or fine-tuned weights).

For audio outside the datasets (no answer key, no scoring). Writes <midi_dir>/<audio file name>.mid,
<note_tables_dir>/<audio file name>.parquet and <items_table>.

Usage: python -m src.pipelines.transcribe_audio --config experiments/<exp>/configs/transcribe_audio.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm

from src.audio.io import load_mono_resampled
from src.notes.midi import note_table_to_midi
from src.pipelines.common import load_run_config
from src.transcribe.classic_pitch import ClassicPitchTranscriber, decode_classic_pitch_notes


def transcribe_audio_file(audio_path: Path, transcriber: ClassicPitchTranscriber, instrument: str,
                          transcribe_config) -> tuple[pd.DataFrame, float]:
    """(note table, audio length in seconds) of one audio file."""
    audio = load_mono_resampled(audio_path, transcribe_config.sample_rate)
    outputs = transcriber.predict(audio)
    notes = decode_classic_pitch_notes(outputs["onset"], outputs["frame"], instrument, transcribe_config)
    return notes, len(audio) / transcribe_config.sample_rate


def main(config_path: str) -> None:
    config = load_run_config(config_path)
    run, transcribe_config = config.run, config.transcribe.classic_pitch
    if run.onset_threshold is not None:
        transcribe_config = OmegaConf.merge(transcribe_config, {"onset_threshold": float(run.onset_threshold)})
    audio_paths = [Path(path) for path in run.audio_paths]
    if len({path.stem for path in audio_paths}) < len(audio_paths):
        raise ValueError("two audio files share a name: their outputs would overwrite each other")
    print(f"weights: {transcribe_config.finetuned_weights_path or transcribe_config.checkpoint_path}", flush=True)
    print(f"instrument: {run.instrument} · onset threshold: {transcribe_config.onset_threshold}", flush=True)
    transcriber = ClassicPitchTranscriber(transcribe_config, run.device)
    gm_programs = dict(config.notes.midi.gm_programs)
    rows = []
    for audio_path in tqdm(audio_paths, desc="transcribe"):
        notes, duration_seconds = transcribe_audio_file(audio_path, transcriber, run.instrument, transcribe_config)
        note_table_path = Path(run.note_tables_dir) / f"{audio_path.stem}.parquet"
        note_table_path.parent.mkdir(parents=True, exist_ok=True)
        notes.to_parquet(note_table_path)
        midi_path = Path(run.midi_dir) / f"{audio_path.stem}.mid"
        note_table_to_midi(notes, midi_path, gm_programs)
        rows.append({"audio_path": str(audio_path), "instrument": run.instrument, "midi_path": str(midi_path),
                     "note_table_path": str(note_table_path), "duration_seconds": duration_seconds,
                     "note_count": len(notes)})
    items = pd.DataFrame(rows)
    Path(run.items_table).parent.mkdir(parents=True, exist_ok=True)
    items.to_parquet(run.items_table)
    print(items[["audio_path", "duration_seconds", "note_count", "midi_path"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/transcribe_audio.yaml")
    main(parser.parse_args().config)
