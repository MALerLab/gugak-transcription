"""Fine-tuning ClassicPitch on single stems: label rolls, HCQT patches, the masked loss, one training step.

Follows the paper's training (Venohr & Weiß, ISMIR 2026) where it can: random 100-frame HCQT patches, frame BCE plus
an onset BCE that weights onsets up and tolerates small shifts. One change for gugak, as in our Onsets and Frames
fine-tune: frames inside a time mask (the six dragon grace-note windows, padding) count for no loss term.
The loss is re-implemented here after the paper repo's ``src/loss.py`` (that code stays in externals/), plus the mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.notes.roll import note_table_to_label_rolls, windows_to_frame_mask


def stem_labels(notes: pd.DataFrame, windows: np.ndarray, num_frames: int, transcribe_config,
                training_config) -> dict[str, np.ndarray]:
    """One stem's onset and frame rolls (``(frames, keys)`` uint8) and frame mask (``(frames,)`` bool), on the HCQT's frames.

    Args:
        notes: the stem's reference note table (one part).
        windows: ``(n, 2)`` seconds left out of the loss.
        num_frames: the stem's HCQT length.
        transcribe_config: `configs/transcribe/classic_pitch.yaml` settings.
        training_config: `configs/transcribe/classic_pitch_training.yaml` settings.
    """
    hop_seconds = transcribe_config.hop_length / transcribe_config.sample_rate
    num_keys = transcribe_config.n_bins // (transcribe_config.bins_per_octave // 12)
    rolls = note_table_to_label_rolls(notes, num_frames, hop_seconds, transcribe_config.min_midi, num_keys,
                                      training_config.onset_label_frames, training_config.offset_label_frames)
    return {"onset": rolls["onset"], "frame": rolls["frame"], "mask": windows_to_frame_mask(windows, num_frames, hop_seconds)}


class HcqtPatchSampler:
    """All training stems' HCQTs held on ``storage_device``; draws random fixed-length patches, stems weighted by
    length, and hands each batch over on ``device``.

    A stem shorter than a patch is padded with zeros and masked there; its weight is its real length.
    ``storage_device`` = ``device`` is fastest; ``cpu`` keeps the ~15 GB of HCQTs off a small GPU.
    """

    def __init__(self, hcqts: list[np.ndarray], labels: list[dict[str, np.ndarray]], segment_frames: int,
                 device: torch.device, seed: int, storage_device: torch.device):
        self.hcqts, self.labels, frames = [], [], []
        self.device = device
        for hcqt, labels_i in zip(hcqts, labels):
            frames.append(hcqt.shape[-1])
            extra = max(0, segment_frames + 1 - hcqt.shape[-1])
            if extra:
                hcqt = np.pad(hcqt, [(0, 0), (0, 0), (0, extra)])
                labels_i = {name: np.pad(array, [(0, extra)] + [(0, 0)] * (array.ndim - 1)) for name, array in labels_i.items()}
            self.hcqts.append(torch.from_numpy(hcqt).to(storage_device))
            self.labels.append({name: torch.from_numpy(array).to(storage_device) for name, array in labels_i.items()})
        frames = np.array(frames, dtype=float)
        self.padded_count = int((frames <= segment_frames).sum())
        self.stem_weights = frames / frames.sum()
        self.segment_frames = segment_frames
        self.generator = np.random.default_rng(seed)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """A batch: ``hcqt`` (batch, harmonics, bins, frames) float, rolls (batch, keys, frames), ``mask`` (batch, frames)."""
        stems = self.generator.choice(len(self.hcqts), size=batch_size, p=self.stem_weights)
        batch = {"hcqt": [], "onset": [], "frame": [], "mask": []}
        for stem in stems:
            start = int(self.generator.integers(0, self.hcqts[stem].shape[-1] - self.segment_frames))
            batch["hcqt"].append(self.hcqts[stem][..., start:start + self.segment_frames])
            for name in ("onset", "frame"):
                batch[name].append(self.labels[stem][name][start:start + self.segment_frames].T)
            batch["mask"].append(self.labels[stem]["mask"][start:start + self.segment_frames])
        return {name: torch.stack(values).to(self.device).float() for name, values in batch.items()}


def shift_tolerant_onset_loss(onset_logits: torch.Tensor, onset_labels: torch.Tensor, positive_weight: float,
                              tolerance_frames: int) -> torch.Tensor:
    """Per-cell onset loss ``(batch, keys, frames)``: BCE on the prediction max-pooled over ±``tolerance_frames``,
    onsets weighted by ``positive_weight``, and non-onset cells within ±2 × tolerance of an onset not penalised."""
    probabilities = torch.sigmoid(onset_logits)
    batch, keys, frames = probabilities.shape
    if tolerance_frames:
        probabilities = F.max_pool1d(probabilities.reshape(batch * keys, 1, frames), 2 * tolerance_frames + 1, stride=1,
                                     padding=tolerance_frames).reshape(batch, keys, frames)
    near_onset = F.max_pool1d(onset_labels.reshape(batch * keys, 1, frames), 4 * tolerance_frames + 1, stride=1,
                              padding=2 * tolerance_frames).reshape(batch, keys, frames)
    positive = positive_weight * onset_labels * torch.log(probabilities.clamp(min=1e-8))
    negative = (1 - near_onset) * (1 - onset_labels) * torch.log((1 - probabilities).clamp(min=1e-8))
    return -(positive + negative)


def unmasked_cells(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """How many (key, frame) cells of a batch the loss counts: unmasked frames × keys, at least 1."""
    return (batch["mask"].sum() * batch["frame"].shape[1]).clamp(min=1.0)


def masked_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], training_config,
                cells: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """Frame BCE + shift-tolerant onset loss, each summed over unmasked (key, frame) cells and divided by ``cells``
    (default: this batch's unmasked cells, i.e. the mean)."""
    mask = batch["mask"][:, None, :]
    cells = unmasked_cells(batch) if cells is None else cells
    frame_cells = F.binary_cross_entropy_with_logits(outputs["frame"].float(), batch["frame"], reduction="none")
    onset_cells = shift_tolerant_onset_loss(outputs["onset"].float(), batch["onset"],
                                            training_config.onset_positive_weight, training_config.onset_tolerance_frames)
    parts = {"frame": (frame_cells * mask).sum() / cells, "onset": (onset_cells * mask).sum() / cells}
    return parts["frame"] + parts["onset"], {name: float(value.detach()) for name, value in parts.items()}


def training_step(model, optimizer, batch: dict[str, torch.Tensor], training_config) -> dict[str, float]:
    """One optimiser step on a batch; returns the loss terms.

    The batch goes through the model in ``micro_batches`` slices, their gradients summed. Each slice's loss is divided
    by the whole batch's unmasked cells, so the gradient is the one-pass gradient (ClassicPitch has no batch-dependent
    layers), in a fraction of the GPU memory.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    cells = unmasked_cells(batch)
    totals = {"loss": 0.0, "frame": 0.0, "onset": 0.0}
    for rows in torch.tensor_split(torch.arange(len(batch["hcqt"])), training_config.micro_batches):
        micro_batch = {name: value[rows] for name, value in batch.items()}
        loss, parts = masked_loss(model(micro_batch["hcqt"]), micro_batch, training_config, cells)
        loss.backward()
        for name, value in {"loss": float(loss.detach()), **parts}.items():
            totals[name] += value
    torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.clip_gradient_norm)
    optimizer.step()
    return totals
