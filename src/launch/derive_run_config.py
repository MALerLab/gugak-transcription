"""Write a run config derived from an earlier run's config, so the only differences are the ones listed.

The way to set up a follow-up run (same recipe, one thing changed) without rebuilding from configs/, whose defaults
may have moved since. A new run from the recipes is make_run_config.py.

Usage: python -m src.launch.derive_run_config <source run config> <new run config> "<header line>"
           [--replace <old text>=<new text> ...] [--set <dotted.key>=<yaml value> ...]
  --replace: plain text replacement over the whole file first (e.g. the source experiment's folder → the new one)
  --set: then set one key; the value is parsed as YAML and replaces what was there (dicts and lists whole)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from omegaconf import OmegaConf


def derive_run_config(source_path: str, new_path: str, header: str, replacements: list[str], settings: list[str]) -> None:
    """Copy the source run config with the listed replacements and key settings; refuse to overwrite."""
    out_path = Path(new_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; it may be what an earlier run read")
    text = Path(source_path).read_text()
    for replacement in replacements:
        old_text, new_text = replacement.split("=", 1)
        text = text.replace(old_text, new_text)
    config = OmegaConf.create(text)
    for setting in settings:
        key, value = setting.split("=", 1)
        OmegaConf.update(config, key, yaml.safe_load(value), merge=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"# {header}\n" + OmegaConf.to_yaml(config))
    print(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("new")
    parser.add_argument("header")
    parser.add_argument("--replace", nargs="*", default=[], dest="replacements")
    parser.add_argument("--set", nargs="*", default=[], dest="settings")
    arguments = parser.parse_args()
    derive_run_config(arguments.source, arguments.new, arguments.header, arguments.replacements, arguments.settings)
