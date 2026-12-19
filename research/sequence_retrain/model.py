"""Small research-only causal Transformer for frozen paper-replay experiments.

Feature clocks are when bytes were usable, not exchange/block time. The caller
must verify clock provenance, split chronology, maturity and execution evidence.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from statistics import fmean, pstdev
from typing import Iterable, Sequence

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    torch = nn = F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def _need_torch():
    if torch is None:
        raise RuntimeError("Transformer research needs PyTorch; see sequence-transformer.md") from _TORCH_IMPORT_ERROR


def _time(x, name):
    if type(x) is not int or x < 0:
        raise ValueError(f"{name} must be a nonnegative integer on the verified availability clock")


def _number(x, name):
    if not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number")
    return float(x)


@dataclass(frozen=True)
class SequenceExample:
    steps: tuple[tuple[float, ...], ...]
    step_times: tuple[int, ...]
    decision_time: int
    net_return: float | None = None
    exit_available: bool | None = None
    label_ready_time: int | None = None

    def __post_init__(self):
        _time(self.decision_time, "decision_time")
        rows = tuple(tuple(_number(v, "feature") for v in x) for x in self.steps)
        times = tuple(self.step_times)
        if not rows or len(rows) != len(times) or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("history must be nonempty, rectangular and have one clock per row")
        for t in times:
            _time(t, "step_time")
        if any(a > b for a, b in zip(times, times[1:])) or times[-1] >= self.decision_time:
            raise ValueError("features must be chronological and strictly known before decision_time")
        if self.exit_available is not None and type(self.exit_available) is not bool:
            raise ValueError("exit_available is True, False (observed), or None (censored)")
        if self.net_return is not None:
            object.__setattr__(self, "net_return", _number(self.net_return, "net_return"))
            if self.exit_available is not True:
                raise ValueError("priced return requires an observed executable exit")
        if (self.exit_available is None) != (self.label_ready_time is None):
            raise ValueError("observed outcomes must carry a label_ready_time; censored outcomes must not")
        if self.label_ready_time is not None:
            _time(self.label_ready_time, "label_ready_time")
            if self.label_ready_time <= self.decision_time:
                raise ValueError("labels must arrive strictly after the decision")
        object.__setattr__(self, "steps", rows)
        object.__setattr__(self, "step_times", times)


@dataclass(frozen=True)
class Prediction:
    expected_net_return: float
    exit_probability: float | None


@dataclass(frozen=True)
class FitAudit:
    input_examples: int
    mature_examples: int
    priced_examples: int
    observed_exit_examples: int
    observed_no_exit_examples: int
    censored_examples: int
    at_or_after_cutoff: int
    not_mature_at_cutoff: int
    diagnostic_priced_only: bool


@dataclass(frozen=True)
class _Scaler:
    mean: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def from_rows(cls, rows):
        columns = tuple(zip(*rows))
        return cls(tuple(fmean(c) for c in columns), tuple(max(pstdev(c), 1e-8) for c in columns))


if nn is not None:
    class CausalTransformer(nn.Module):
        def __init__(self, feature_dim: int, max_steps: int):
            super().__init__()
            dim = 32
            self.input = nn.Linear(feature_dim + 1, dim)
            self.position = nn.Embedding(max_steps, dim)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    dim, 4, dim_feedforward=64, dropout=0.0, activation="gelu",
                    batch_first=True, norm_first=True,
                ),
                num_layers=2,
                norm=nn.LayerNorm(dim),
                enable_nested_tensor=False,
            )
            self.head = nn.Linear(dim, 2)

        def forward_tokens(self, x, lengths):
            pos = torch.arange(x.size(1), device=x.device)
            future = pos.unsqueeze(0) > pos.unsqueeze(1)
            padding = pos.unsqueeze(0) >= lengths.unsqueeze(1)
            return self.head(self.encoder(
                self.input(x) + self.position(pos),
                mask=future,
                src_key_padding_mask=padding,
            ))

        def forward(self, x, lengths):
            out = self.forward_tokens(x, lengths)
            return out[torch.arange(x.size(0), device=x.device), lengths - 1]
else:
    CausalTransformer = None


def _device(value):
    d = torch.device(value)
    if d.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda[:index]")
    if d.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; explicitly select --device cpu")
    return d


def _batch(examples, scaler, device, max_steps):
    xs = [e.steps[-max_steps:] for e in examples]
    raw = torch.zeros((len(xs), max(map(len, xs)), len(scaler.mean) + 1), dtype=torch.float32)
    for i, (seq, ex) in enumerate(zip(xs, examples)):
        if len(seq[0]) != len(scaler.mean):
            raise ValueError("feature dimension mismatch between training and prediction")
        normalized = [tuple(max(-12.0, min(12.0, (v - mu) / sd)) for v, mu, sd in zip(row, scaler.mean, scaler.scale))
                      + (math.log1p(ex.decision_time - t),)
                      for row, t in zip(seq, ex.step_times[-max_steps:])]
        raw[i, :len(seq)] = torch.tensor(normalized, dtype=torch.float32)
    return raw.to(device), torch.tensor([len(x) for x in xs], dtype=torch.long, device=device)


@dataclass
class TransformerCandidate:
    model: object
    feature_scaler: _Scaler
    return_mean: float
    return_scale: float
    max_steps: int
    cutoff: int
    seed: int
    audit: FitAudit
    device: object
    schema: str = "meme.sequence-transformer.v1"

    def predict(self, examples: Iterable[SequenceExample], *, batch_size: int = 128) -> list[Prediction]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows = tuple(examples)
        self.model.eval()
        result = []
        with torch.inference_mode():
            for i in range(0, len(rows), batch_size):
                x, lengths = _batch(rows[i:i + batch_size], self.feature_scaler, self.device, self.max_steps)
                out = self.model(x, lengths)
                values = torch.stack((out[:, 0] * self.return_scale + self.return_mean, out[:, 1].sigmoid()), dim=1)
                if not torch.isfinite(values).all():
                    raise RuntimeError("nonfinite model output")
                result.extend(Prediction(v, None if self.audit.diagnostic_priced_only else p) for v, p in values.cpu().tolist())
        return result

    def save(self, path: str | Path):
        """Write a new manually chosen research artifact, refusing overwrite."""
        dest = Path(path)
        # Exclusive create protects existing artifacts (including any active
        # files) from replacement. A failed write is never left as a candidate.
        with dest.open("xb") as out:
            try:
                torch.save({
                    "schema": self.schema,
                    "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "feature_scaler": asdict(self.feature_scaler),
                    "return_mean": self.return_mean, "return_scale": self.return_scale,
                    "max_steps": self.max_steps, "cutoff": self.cutoff, "seed": self.seed,
                    "audit": asdict(self.audit),
                }, out)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu"):
        """Read a local trusted candidate without general pickle execution."""
        _need_torch()
        selected = _device(device)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "meme.sequence-transformer.v1":
            raise ValueError("unrecognized research candidate format")
        scaler = _Scaler(**payload["feature_scaler"])
        model = CausalTransformer(len(scaler.mean), payload["max_steps"])
        model.load_state_dict(payload["model"], strict=True)
        return cls(
            model.to(selected).eval(), scaler, payload["return_mean"], payload["return_scale"],
            payload["max_steps"], payload["cutoff"], payload["seed"], FitAudit(**payload["audit"]), selected,
        )


def fit_transformer(
    train: Sequence[SequenceExample], train_cutoff: int, *, device: str = "cpu", seed: int = 2026,
    epochs: int = 8, batch_size: int = 128, max_steps: int = 32, diagnostic_priced_only: bool = False,
) -> TransformerCandidate:
    """Fit pre-cutoff windows; never score or accept a held-out cohort here.

    Both heads train by default. Explicit diagnostic_priced_only mode estimates
    conditional returns only, exposes no exit probability and cannot support
    a paper-entry policy that relies on quote availability.
    """
    _need_torch()
    _time(train_cutoff, "train_cutoff")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2^63)")
    if any(type(n) is not int or n < 1 for n in (epochs, batch_size, max_steps)):
        raise ValueError("epochs, batch_size and max_steps must be positive")
    if max_steps > 128:
        raise ValueError("max_steps must be at most 128 for this bounded research model")
    if type(diagnostic_priced_only) is not bool:
        raise ValueError("diagnostic_priced_only must be a boolean")
    rows = tuple(train)
    before = [e for e in rows if e.decision_time < train_cutoff]
    mature = [e for e in before if e.label_ready_time is not None and e.label_ready_time < train_cutoff]
    priced = [e for e in mature if e.net_return is not None]
    yes = sum(e.exit_available is True for e in mature)
    no = sum(e.exit_available is False for e in mature)
    if not priced:
        raise ValueError("no priced labels matured strictly before train_cutoff")
    if not diagnostic_priced_only and (not yes or not no):
        raise ValueError("availability not identifiable: both observed classes are required")
    train_rows = priced if diagnostic_priced_only else mature
    dim = len(train_rows[0].steps[0])
    if any(len(e.steps[0]) != dim for e in train_rows):
        raise ValueError("inconsistent feature dimensions")
    if dim > 256:
        raise ValueError("feature dimension must be at most 256")
    scaler = _Scaler.from_rows(row for e in train_rows for row in e.steps[-max_steps:])
    y = [e.net_return for e in priced]
    avg, scale = fmean(y), max(pstdev(y), 1e-8)
    d = _device(device)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    devices = [d.index if d.index is not None else torch.cuda.current_device()] if d.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        model = CausalTransformer(dim, max_steps).to(d)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
        model.train()
        for _ in range(epochs):
            order = torch.randperm(len(train_rows), generator=rng).tolist()
            for i in range(0, len(order), batch_size):
                batch = [train_rows[j] for j in order[i:i + batch_size]]
                x, lengths = _batch(batch, scaler, d, max_steps)
                out = model(x, lengths)
                mask = [j for j, e in enumerate(batch) if e.net_return is not None]
                loss = out.new_zeros(())
                if mask:
                    target = torch.tensor([(batch[j].net_return - avg) / scale for j in mask],
                                          dtype=torch.float32, device=d)
                    # MSE targets conditional expectation, not a robust median.
                    loss = F.mse_loss(out[mask, 0], target)
                if not diagnostic_priced_only:
                    avail = torch.tensor([float(e.exit_available) for e in batch], dtype=torch.float32, device=d)
                    loss = loss + F.binary_cross_entropy_with_logits(out[:, 1], avail)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
    audit = FitAudit(len(rows), len(mature), len(priced), yes, no,
                     sum(e.label_ready_time is None for e in before), len(rows) - len(before),
                     sum(e.label_ready_time is not None and e.label_ready_time >= train_cutoff for e in before),
                     diagnostic_priced_only)
    return TransformerCandidate(model.eval(), scaler, avg, scale, max_steps, train_cutoff, seed, audit, d)
