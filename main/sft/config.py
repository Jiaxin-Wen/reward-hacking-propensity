"""Configuration of an SFT run: a small dataclass tree read from a YAML recipe plus dotted `key=value` overrides.

    cfg = load_config("configs/sft/rank32.yaml", ["optim.lr=1e-4", "max_steps=4"])

There are no presets. Every hyperparameter of a recipe is written in its YAML. A key the dataclasses do not know and
a missing recipe value are errors. So is an option of the other trainer or the other optimizer that is set to anything
but its default, because it would be ignored. Only options with a default (max_steps, snapshot_every_steps,
save_adam_second_moments, export_final, ...) may be left out.
"""

from __future__ import annotations

import copy
import dataclasses
import typing
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

OPTIMIZERS = ("adamw", "sgd")


@dataclass
class ModelConfig:
    name_or_path: str  # Hugging Face id or local snapshot directory of the base model


@dataclass
class LoraConfig:
    rank: int
    alpha: float  # the update is scaled by alpha / rank
    init_seed: int  # seed of the adapter initialisation; separate from `seed`, so runs share it
    # Which nn.Linear modules get an adapter, as shell-style patterns on the dotted module name. Give exactly one of
    # the two: an include list (only the matching linears) or an exclude list (every linear except the matching ones).
    target_modules: List[str] = field(default_factory=list)
    exclude_modules: List[str] = field(default_factory=list)
    freeze_a: bool = False  # keep every A at its initialisation and train B only


@dataclass
class DataConfig:
    max_length: int  # rows are cut to this many tokens from the right
    batch_size: int  # sequences per optimizer step
    micro_batch_size: int  # sequences per forward / backward pass; gradients accumulate over the batch
    num_epochs: int
    sort_batch_by_length: bool = False  # order each batch by length before cutting it into micro-batches


@dataclass
class OptimConfig:
    name: str  # adamw | sgd
    lr: float  # peak learning rate
    warmup_steps: int  # linear warmup, then cosine decay to 0 at the last step of the full run
    grad_clip_norm: float  # clip the global gradient norm to this value; 0 disables clipping
    weight_decay: float
    beta1: Optional[float] = None  # adamw only
    beta2: Optional[float] = None  # adamw only
    eps: Optional[float] = None  # adamw only
    momentum: Optional[float] = None  # sgd only


@dataclass
class TrainConfig:
    seed: int  # batch order and run-time random state
    model: ModelConfig
    data: DataConfig
    optim: OptimConfig
    lora: Optional[LoraConfig] = None  # LoRA trainer only
    # Stop after this many optimizer steps. The learning-rate schedule keeps the horizon of the full run, so a stopped
    # run is a prefix of the full one (same batches, same learning rates).
    max_steps: Optional[int] = None
    snapshot_every_steps: int = 0  # LoRA trainer: also save the adapter every N steps (epoch ends always are)
    ce_chunk_tokens: Optional[int] = None  # full trainer: supervised tokens per chunk of the head + cross-entropy
    save_adam_second_moments: bool = False  # full trainer: after training, write AdamW's second moments to adam_v/
    export_final: bool = True  # full trainer: write the trained model to hf_final/ (off for dry runs)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def validate(self) -> None:
        """Cross-field rules; raises ValueError on the first violation."""
        o, d = self.optim, self.data
        if o.name not in OPTIMIZERS:
            raise ValueError(f"optim.name must be one of {OPTIMIZERS}, got {o.name!r}")
        used = {"adamw": ("beta1", "beta2", "eps"), "sgd": ("momentum",)}
        for name, keys in used.items():
            for key in keys:
                value = getattr(o, key)
                if name == o.name and value is None:
                    raise ValueError(f"optim.{key} is required for optim.name={o.name}")
                if name != o.name and value is not None:
                    raise ValueError(f"optim.{key} is not used by optim.name={o.name}; remove it")
        for key, low in (("max_length", 2), ("batch_size", 1), ("micro_batch_size", 1), ("num_epochs", 1)):
            if getattr(d, key) < low:
                raise ValueError(f"data.{key} must be >= {low}, got {getattr(d, key)}")
        for key in ("lr", "grad_clip_norm", "weight_decay"):
            if getattr(o, key) < 0:
                raise ValueError(f"optim.{key} must be >= 0, got {getattr(o, key)}")
        if o.warmup_steps < 0 or self.snapshot_every_steps < 0:
            raise ValueError("optim.warmup_steps and snapshot_every_steps must be >= 0")
        if self.ce_chunk_tokens is not None and self.ce_chunk_tokens < 1:
            raise ValueError(f"ce_chunk_tokens must be >= 1, got {self.ce_chunk_tokens}")
        if self.max_steps is not None and self.max_steps < 0:
            raise ValueError(f"max_steps must be >= 0 or null, got {self.max_steps}")
        if self.lora is not None:
            lo = self.lora
            if lo.rank < 1:
                raise ValueError(f"lora.rank must be >= 1, got {lo.rank}")
            if bool(lo.target_modules) == bool(lo.exclude_modules):
                raise ValueError("give exactly one of lora.target_modules (include list) and lora.exclude_modules")

    def require_lora_recipe(self) -> None:
        """The LoRA trainer's view of the config: a lora section, and no full-trainer option moved off its default."""
        if self.lora is None:
            raise ValueError("the LoRA trainer needs a `lora:` section")
        if self.save_adam_second_moments or self.ce_chunk_tokens is not None or not self.export_final:
            raise ValueError("save_adam_second_moments, ce_chunk_tokens and export_final belong to the full-parameter trainer")

    def require_full_recipe(self) -> None:
        """The full-parameter trainer's view of the config: no adapter settings, no LoRA-trainer option moved off its
        default, AdamW, a head chunk size."""
        if self.lora is not None:
            raise ValueError("the full-parameter trainer has no adapter: remove the `lora:` section")
        if self.snapshot_every_steps:
            raise ValueError("snapshot_every_steps belongs to the LoRA trainer")
        if self.ce_chunk_tokens is None:
            raise ValueError("the full-parameter trainer needs ce_chunk_tokens")
        if self.optim.name != "adamw":
            raise ValueError("the full-parameter trainer implements AdamW only")


def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _unwrap_optional(tp: Any) -> Any:
    """T for Optional[T], else the type itself."""
    if typing.get_origin(tp) is typing.Union:
        return [a for a in typing.get_args(tp) if a is not type(None)][0]
    return tp


def _coerce(value: Any, tp: Any, key: str) -> Any:
    """`value` as the declared type `tp` of config key `key`, or ValueError. Nothing is converted silently except
    numbers written in a form YAML reads as text (1e-5) and integers given for a float."""
    if typing.get_origin(tp) is typing.Union:
        return None if value is None else _coerce(value, _unwrap_optional(tp), key)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ValueError(f"{key}: expected a section, got {value!r}")
        return _build(tp, value, key + ".")
    if typing.get_origin(tp) is list:
        (item,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ValueError(f"{key}: expected a list, got {value!r}")
        return [_coerce(v, item, f"{key}[{i}]") for i, v in enumerate(value)]
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if tp is bool and isinstance(value, bool):
        return value
    if tp is int and is_number and isinstance(value, int):
        return value
    if tp is float and is_number:
        return float(value)
    if tp is float and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    if tp is str and isinstance(value, str):
        return value
    raise ValueError(f"{key}: expected {_type_name(tp)}, got {value!r}")


def _build(cls: Any, raw: Dict[str, Any], prefix: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        known = [prefix + k for k in fields]
        raise ValueError(f"unknown config key(s) {[prefix + k for k in unknown]}; known: {known}")
    kwargs = {}
    for name, f in fields.items():
        if name in raw:
            kwargs[name] = _coerce(raw[name], hints[name], prefix + name)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ValueError(f"missing config key {prefix + name}")
    return cls(**kwargs)


def _declared_type(key: str) -> Any:
    """Declared type of a dotted config key (ValueError if there is no such key)."""
    tp: Any = TrainConfig
    for part in key.split("."):
        tp = _unwrap_optional(tp)
        if not dataclasses.is_dataclass(tp) or part not in typing.get_type_hints(tp):
            raise ValueError(f"unknown config key {key!r}")
        tp = typing.get_type_hints(tp)[part]
    return tp


def apply_overrides(raw: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """A copy of the nested config dict with dotted `key=value` overrides applied, e.g. `optim.lr=1e-4`,
    `max_steps=null`, `lora.target_modules=["*.layers.24.mlp.down_proj"]`. Values are read as YAML, except for text
    keys, which are taken verbatim."""
    import yaml

    out = copy.deepcopy(raw)
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {item!r}")
        value = text if _declared_type(key) is str else yaml.safe_load(text)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"override {item!r}: {part!r} is not a section")
        node[parts[-1]] = value
    return out


def config_from_dict(raw: Dict[str, Any]) -> TrainConfig:
    """A validated TrainConfig from a nested dict (the parsed YAML)."""
    cfg = _build(TrainConfig, raw)
    cfg.validate()
    return cfg


def load_config(path: str, overrides: Sequence[str] = ()) -> TrainConfig:
    """Read a YAML recipe, apply the overrides, and validate."""
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return config_from_dict(apply_overrides(raw, overrides))
