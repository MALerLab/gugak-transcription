"""Command: fine-tune ClassicPitch (a stock checkpoint) on six dragon stems and / or solo clips.

The run side mirrors finetune_onsets_frames: same items (``run.train_datasets``, grace windows left out of the loss),
same validation (onset F1 with the grace-note windows left out, mean of instrument means per dataset, then the mean
over datasets, at ``run.validation_onset_threshold``), moving average of the weights, best weights kept, early stop.
The model side follows the paper's training: HCQT patches, its combined loss (src/transcribe/classic_pitch_training.py).

HCQTs are computed once per item by the repo's code (whole item, its tuning estimate included, as at inference) and
cached as float16 ``.npy`` in ``run.hcqt_cache_dir``.

Writes <weights_dir>/best.pt + last.pt (state dicts) and <tables_dir>/training_log.parquet, validation_log.parquet.

Usage: python -m src.pipelines.finetune_classic_pitch --config experiments/<exp>/configs/finetune_classic_pitch.yaml
"""
from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from src.audio.io import load_mono_resampled_cached
from src.evaluate.transcription import estimated_notes, masked_and_unmasked_scores
from src.pipelines.common import (cached_audio_path, item_grace_windows, item_reference_notes, list_training_items,
                                  load_run_config, selection_scores)
from src.transcribe.classic_pitch import (compute_hcqt, decode_classic_pitch_notes, import_external_classic_pitch,
                                          load_classic_pitch, predict_from_hcqt)
from src.transcribe.classic_pitch_training import HcqtPatchSampler, stem_labels, training_step


def _cached_hcqt_job(args) -> np.ndarray:
    """One item's HCQT (float16), computed once and cached (runs in a worker process)."""
    audio_path, audio_cache_path, hcqt_cache_path, transcribe_config = args
    hcqt_cache_path = Path(hcqt_cache_path)
    if hcqt_cache_path.exists():
        return np.load(hcqt_cache_path)
    torch.set_num_threads(1)
    audio = load_mono_resampled_cached(audio_path, transcribe_config.sample_rate, audio_cache_path)
    hcqt = compute_hcqt(audio, transcribe_config).astype(np.float16)
    hcqt_cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = hcqt_cache_path.with_name(hcqt_cache_path.name + ".partial.npy")
    np.save(temporary_path, hcqt)
    temporary_path.replace(hcqt_cache_path)  # never leave a half-written cache file behind
    return hcqt


def load_items_hcqt(items: pd.DataFrame, config) -> list[np.ndarray]:
    """Every item's HCQT, from the cache or computed in ``run.num_workers`` processes."""
    jobs = [(item["audio_path"], cached_audio_path(config, item),
             Path(config.run.hcqt_cache_dir) / item["answer_key"] / f"{item['item_id']}.npy", config.transcribe.classic_pitch)
            for item in items.to_dict("records")]
    with ProcessPoolExecutor(config.run.num_workers) as pool:
        return list(tqdm(pool.map(_cached_hcqt_job, jobs, chunksize=4), total=len(jobs), desc="hcqt", mininterval=30))


def _score_validation_item(args) -> dict:
    """One validation item's scores from its model outputs (runs in a worker process)."""
    item, outputs, transcribe_config, config = args
    notes = decode_classic_pitch_notes(outputs["onset"], outputs["frame"], item["instrument"], transcribe_config)
    reference = item_reference_notes(item)
    reference_intervals = np.stack([reference["start"], reference["start"] + reference["duration"].clip(lower=1e-3)], 1)
    return {"item_id": item["item_id"], "answer_key": item["answer_key"], "instrument": item["instrument"],
            **masked_and_unmasked_scores(reference_intervals, reference["pitch"].to_numpy(float),
                                         *estimated_notes(notes), item_grace_windows(item, config),
                                         config.evaluate.transcription)}


@torch.no_grad()
def validate(model, items: pd.DataFrame, hcqts: list[np.ndarray], config, pool: ProcessPoolExecutor) -> pd.DataFrame:
    """Transcribe and score every validation item; one row per item. The model runs here, the scoring in ``pool``."""
    model.eval()
    transcribe_config = OmegaConf.merge(config.transcribe.classic_pitch,
                                        {"onset_threshold": float(config.run.validation_onset_threshold)})
    device = str(next(model.parameters()).device)
    jobs = [(item, predict_from_hcqt(model, hcqt.astype(np.float32), transcribe_config, device), transcribe_config, config)
            for item, hcqt in zip(items.to_dict("records"), hcqts)]
    return pd.DataFrame(list(pool.map(_score_validation_item, jobs, chunksize=4)))


def main(config_path: str) -> None:
    config = load_run_config(config_path)
    run, training = config.run, config.transcribe.classic_pitch_training
    transcribe_config = config.transcribe.classic_pitch
    torch.manual_seed(training.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(run.device)
    weights_dir, tables_dir = Path(run.weights_dir), Path(run.tables_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Items, HCQTs, labels
    train_items = list_training_items(config, list(run.train_splits), list(run.train_datasets))
    val_items = list_training_items(config, list(run.validation_splits), list(run.validation_datasets))
    if run.limit_items:
        train_items = train_items.groupby("answer_key", group_keys=False).head(run.limit_items).reset_index(drop=True)
        val_items = val_items.groupby("answer_key", group_keys=False).head(run.limit_items).reset_index(drop=True)
    print(f"train items {train_items['answer_key'].value_counts().to_dict()}, "
          f"val items {val_items['answer_key'].value_counts().to_dict()}", flush=True)
    train_hcqts = load_items_hcqt(train_items, config)
    val_hcqts = load_items_hcqt(val_items, config)
    train_labels = [stem_labels(item_reference_notes(item), item_grace_windows(item, config), hcqt.shape[-1],
                                transcribe_config, training)
                    for item, hcqt in zip(train_items.to_dict("records"), train_hcqts)]
    masked_share = 1 - np.concatenate([labels["mask"] for labels in train_labels]).mean()
    seconds = pd.Series([hcqt.shape[-1] for hcqt in train_hcqts]) * transcribe_config.hop_length / transcribe_config.sample_rate
    hours = seconds.groupby(train_items["answer_key"].to_numpy()).sum() / 3600
    print(f"train audio {hours.sum():.2f} h {hours.round(2).to_dict()}, frames masked {masked_share:.3f}", flush=True)
    sampler = HcqtPatchSampler(train_hcqts, train_labels, training.segment_frames, device, training.seed,
                               run.training_data_device)
    del train_hcqts
    print(f"items shorter than a patch, padded: {sampler.padded_count}", flush=True)

    # 2. Model, optimiser, the zero-shot val score as the starting point
    # Validation scoring runs in worker processes (spawned: this process holds a CUDA context)
    pool = ProcessPoolExecutor(run.num_workers, mp_context=multiprocessing.get_context("spawn"))
    model = load_classic_pitch(transcribe_config, import_external_classic_pitch(str(transcribe_config.external_code_dir)))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, training.learning_rate_decay_steps,
                                                training.learning_rate_decay_rate)
    validation_rows, training_rows = [], []
    scores = validate(model, val_items, val_hcqts, config, pool)
    selection = selection_scores(scores, run.selection_metric)
    best_score = selection[run.selection_metric]
    validation_rows.append({"step": 0, **selection, **selection_scores(scores, "onset_f1")})
    torch.save(model.state_dict(), weights_dir / "best.pt")
    best_step, best_weights, validations_without_gain, best_by_kind = 0, "live", 0, {}
    print(f"step 0 val {run.selection_metric} {best_score:.4f} {selection}", flush=True)

    # Optional moving average of the weights: validated next to the live weights, the better one is kept
    ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(training.ema_decay),
                                               use_buffers=True) if training.ema_decay else None)

    # 3. Train, validate, keep the best
    started = time.time()
    for step in range(1, training.max_steps + 1):
        losses = training_step(model, optimizer, sampler.sample(training.batch_size), training)
        scheduler.step()
        if ema is not None:
            ema.update_parameters(model)
        if step % training.log_every_steps == 0:
            training_rows.append({"step": step, "seconds": time.time() - started,
                                  "learning_rate": scheduler.get_last_lr()[0], **losses})
            print(f"step {step} loss {losses['loss']:.4f} frame {losses['frame']:.4f} onset {losses['onset']:.4f} "
                  f"({time.time() - started:.0f} s)", flush=True)
        if step % training.validate_every_steps:
            continue
        candidates = {"live": model} if ema is None else {"live": model, "ema": ema.module}
        gained = False
        for weights, candidate in candidates.items():
            scores = validate(candidate, val_items, val_hcqts, config, pool)
            selection = selection_scores(scores, run.selection_metric)
            score = selection[run.selection_metric]
            validation_rows.append({"step": step, "weights": weights, **selection, **selection_scores(scores, "onset_f1")})
            if ema is not None and score > best_by_kind.get(weights, -1.0):  # each kind's own best too, for comparisons
                best_by_kind[weights] = score
                torch.save(candidate.state_dict(), weights_dir / f"best_{weights}.pt")
            if score > best_score:
                best_score, best_step, best_weights, gained = score, step, weights, True
                torch.save(candidate.state_dict(), weights_dir / "best.pt")
            per_dataset = ", ".join(f"{name.removeprefix(run.selection_metric + '_')} {value:.4f}"
                                    for name, value in selection.items() if name != run.selection_metric)
            print(f"step {step} val{'' if weights == 'live' else ' ema'} {run.selection_metric} {score:.4f} [{per_dataset}] "
                  f"(best {best_score:.4f} at {best_step})", flush=True)
        validations_without_gain = 0 if gained else validations_without_gain + 1
        pd.DataFrame(training_rows).to_parquet(tables_dir / "training_log.parquet")
        pd.DataFrame(validation_rows).to_parquet(tables_dir / "validation_log.parquet")
        if validations_without_gain >= training.patience:
            print(f"no val gain for {training.patience} validations, stopping", flush=True)
            break
    torch.save(model.state_dict(), weights_dir / "last.pt")
    pd.DataFrame(training_rows).to_parquet(tables_dir / "training_log.parquet")
    pd.DataFrame(validation_rows).to_parquet(tables_dir / "validation_log.parquet")
    pool.shutdown()
    print(f"done: best val {run.selection_metric} {best_score:.4f} at step {best_step} ({best_weights} weights)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="experiments/<exp>/configs/finetune_classic_pitch.yaml")
    main(parser.parse_args().config)
