"""ClassicPitch (Venohr & Weiß, ISMIR 2026): instrument-agnostic transcription, run from its own code in externals/.

The model, its HCQT input and its note decoder are imported from the cloned repo (``external_code_dir``), never copied
here (CC BY-NC 4.0, and this repo is public). Checkpoints are read without Lightning: they hold only tensors and
omegaconf hyperparameters.
"""
from __future__ import annotations

import collections
import functools
import sys
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode


@functools.cache
def import_external_classic_pitch(external_code_dir: str | Path) -> SimpleNamespace:
    """The repo's model class, HCQT and decoder functions.

    Its modules live in a package called ``src``, like ours: our ``src`` modules are set aside while its are imported,
    then put back. The imported functions keep working, since they hold their own references.
    """
    code_dir = str(Path(external_code_dir).resolve())
    ours = {name: module for name, module in sys.modules.items() if name == "src" or name.startswith("src.")}
    for name in ours:
        del sys.modules[name]
    sys.path.insert(0, code_dir)
    try:
        from src.data.utils import audio_to_hcqt
        from src.model.assembler import Assembler
        from src.postprocess.postprocess import output_to_note_events
    finally:
        sys.path.remove(code_dir)
        for name in [name for name in sys.modules if name == "src" or name.startswith("src.")]:
            del sys.modules[name]
        sys.modules.update(ours)
    return SimpleNamespace(Assembler=Assembler, audio_to_hcqt=audio_to_hcqt, output_to_note_events=output_to_note_events)


def read_classic_pitch_checkpoint(checkpoint_path: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """(model config, model weights) of a ClassicPitch Lightning checkpoint, unpickling only tensors and omegaconf."""
    safe_classes = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, collections.defaultdict, typing.Any,
                    dict, list, int]
    with torch.serialization.safe_globals(safe_classes):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = {name.removeprefix("model."): tensor for name, tensor in checkpoint["state_dict"].items()}
    return checkpoint["hyper_parameters"]["model_config"], weights


def load_classic_pitch(config, external) -> torch.nn.Module:
    """The model of ``config.checkpoint_path``, with ``config.finetuned_weights_path`` on top if set."""
    model_config, weights = read_classic_pitch_checkpoint(config.checkpoint_path)
    model = external.Assembler(model_config)
    model.load_state_dict(weights)
    if config.finetuned_weights_path:
        model.load_state_dict(torch.load(config.finetuned_weights_path, map_location="cpu", weights_only=True))
    return model


def hcqt_settings(config) -> SimpleNamespace:
    """The HCQT parameters the repo's ``audio_to_hcqt`` takes."""
    return SimpleNamespace(min_note=config.min_midi, harmonics=list(config.harmonics), hop_length=config.hop_length,
                           n_bins=config.n_bins, bins_per_octave=config.bins_per_octave)


def predict_chunked(model: torch.nn.Module, hcqt: np.ndarray, config, device: str) -> dict[str, np.ndarray]:
    """Frame and onset probabilities ``(keys, frames)`` of a whole HCQT, in overlapping chunks.

    Same chunking as the repo's ``predict_full_track``: chunks of ``chunk_frames``, each later chunk's first
    ``chunk_overlap_frames`` dropped when stitching.
    """
    hcqt_tensor = torch.as_tensor(hcqt, dtype=torch.float32, device=device)
    total_frames = hcqt_tensor.shape[-1]
    step = config.chunk_frames - config.chunk_overlap_frames
    starts = list(range(0, total_frames, step))
    padding = max(0, starts[-1] + config.chunk_frames - total_frames)
    hcqt_tensor = torch.nn.functional.pad(hcqt_tensor, (0, padding))
    chunks = torch.stack([hcqt_tensor[..., start:start + config.chunk_frames] for start in starts])
    # Batched forward passes
    logits: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for first in range(0, len(chunks), config.batch_size):
            for name, value in model(chunks[first:first + config.batch_size]).items():
                logits.setdefault(name, []).append(value.float().cpu())
    # Stitch the chunks back together
    outputs = {}
    for name, pieces in logits.items():
        stacked = torch.cat(pieces)
        kept = [stacked[index] if index == 0 else stacked[index][..., config.chunk_overlap_frames:]
                for index in range(len(starts))]
        outputs[name] = torch.sigmoid(torch.cat(kept, dim=-1)[..., :total_frames]).numpy()
    return outputs


class ClassicPitchTranscriber:
    """ClassicPitch on mono audio at ``config.sample_rate``; outputs in this repo's ``(frames, keys)`` layout."""

    def __init__(self, config, device: str):
        self.config, self.device = config, device
        self.external = import_external_classic_pitch(str(config.external_code_dir))
        self.model = load_classic_pitch(config, self.external).to(device).eval()

    def predict(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """The model's onset and frame probabilities, each ``(frames, keys)``."""
        return predict_from_hcqt(self.model, compute_hcqt(audio, self.config), self.config, self.device)


def compute_hcqt(audio: np.ndarray, config) -> np.ndarray:
    """The model's input ``(harmonics, bins, frames)`` of mono audio at ``config.sample_rate``, by the repo's code
    (its tuning estimate of the whole audio included)."""
    external = import_external_classic_pitch(str(config.external_code_dir))
    hcqt, _, _ = external.audio_to_hcqt(audio, config.sample_rate, hcqt_settings(config))
    return hcqt


def predict_from_hcqt(model: torch.nn.Module, hcqt: np.ndarray, config, device: str) -> dict[str, np.ndarray]:
    """Onset and frame probabilities, each ``(frames, keys)``, of a whole HCQT."""
    outputs = predict_chunked(model, hcqt, config, device)
    return {"onset": outputs["onset"].T, "frame": outputs["frame"].T}


def decode_classic_pitch_notes(onset: np.ndarray, frame: np.ndarray, part: str, config) -> pd.DataFrame:
    """Note table of stored ``(frames, keys)`` outputs, by the repo's decoder. Velocity = mean frame probability × 127."""
    frame_times = np.arange(len(onset)) * config.hop_length / config.sample_rate
    output_to_note_events = import_external_classic_pitch(str(config.external_code_dir)).output_to_note_events
    events = output_to_note_events({"onset": onset.T, "frame": frame.T}, frame_times,
                                   onset_threshold=config.onset_threshold, frame_threshold=config.frame_threshold,
                                   min_frames=config.min_frames, frames_below_threshold=config.frames_below_threshold,
                                   midi_offset=config.min_midi)
    rows = [{"part": part, "pitch": int(pitch), "velocity": int(np.clip(amplitude * 127, 1, 127)),
             "start": float(start), "duration": float(end - start)} for start, end, pitch, amplitude in events]
    table = pd.DataFrame(rows, columns=["part", "pitch", "velocity", "start", "duration"])
    return table.sort_values("start", kind="stable").reset_index(drop=True)
