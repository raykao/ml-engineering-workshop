"""Sequence models for Day 32: a memory task, gradient-flow probes and a seq2seq bottleneck."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn

VOCAB = 10
PAD_GO = VOCAB  # extra token index used as the decoder's "go" symbol


def recall_batch(batch: int, length: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random digit sequences; the label is the FIRST digit (it must survive `length` steps)."""
    x = torch.randint(0, VOCAB, (batch, length), generator=gen)
    return x, x[:, 0]


def make_rnn(cell: str, input_size: int, hidden: int) -> nn.RNNBase:
    """`lstm1` is an LSTM whose forget-gate bias starts at 1 so it remembers by default."""
    layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "lstm1": nn.LSTM, "gru": nn.GRU}[cell](
        input_size, hidden, batch_first=True
    )
    if cell == "lstm1":
        with torch.no_grad():
            layer.bias_ih_l0[hidden : 2 * hidden] = 1.0  # PyTorch gate order: input, forget, cell, output
    return layer


class Recaller(nn.Module):
    """Embedding -> recurrent layer -> linear head reading only the final hidden state."""

    def __init__(self, cell: str, hidden: int = 64, emb: int = 16):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, emb)
        self.rnn = make_rnn(cell, emb, hidden)
        self.head = nn.Linear(hidden, VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.embed(x))
        return self.head(out[:, -1])


@dataclass
class RecallResult:
    cell: str
    length: int
    accuracy: float
    seconds: float
    params: int


def train_recaller(
    cell: str, length: int, steps: int = 700, batch: int = 32, lr: float = 1e-2, seed: int = 0
) -> RecallResult:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Recaller(cell)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for _ in range(steps):
        x, y = recall_batch(batch, length, gen)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    seconds = time.perf_counter() - start
    test_gen = torch.Generator().manual_seed(12345)
    with torch.no_grad():
        x, y = recall_batch(2000, length, test_gen)
        acc = (model(x).argmax(-1) == y).float().mean().item()
    return RecallResult(cell, length, acc, seconds, sum(p.numel() for p in model.parameters()))


def gradient_vs_lag(cell: str, length: int = 60, seed: int = 0) -> list[float]:
    """||d h_T / d x_t|| for every input position t of an UNTRAINED recurrent layer.

    The result is indexed by lag = T - 1 - t, so index 0 is the most recent input.
    """
    torch.manual_seed(seed)
    rnn = make_rnn(cell, 16, 64)
    x = torch.randn(32, length, 16, requires_grad=True)
    out, _ = rnn(x)
    out[:, -1].sum().backward()
    norms = x.grad.norm(dim=-1).mean(dim=0)  # mean over batch, norm over features
    return norms.flip(0).tolist()


class Seq2Seq(nn.Module):
    """GRU encoder -> ONE fixed-size vector -> GRU decoder. No attention, by design."""

    def __init__(self, hidden: int = 128, emb: int = 32):
        super().__init__()
        self.embed = nn.Embedding(VOCAB + 1, emb)
        self.encoder = nn.GRU(emb, hidden, batch_first=True)
        self.decoder = nn.GRU(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        _, state = self.encoder(self.embed(src))  # state: (1, B, hidden) is ALL the decoder sees
        out, _ = self.decoder(self.embed(tgt_in), state)
        return self.head(out)

    @torch.no_grad()
    def greedy(self, src: torch.Tensor) -> torch.Tensor:
        _, state = self.encoder(self.embed(src))
        tok = torch.full((src.shape[0], 1), PAD_GO, dtype=torch.long)
        outs = []
        for _ in range(src.shape[1]):
            out, state = self.decoder(self.embed(tok), state)
            tok = self.head(out).argmax(-1)
            outs.append(tok)
        return torch.cat(outs, dim=1)


@dataclass
class ReverseResult:
    length: int
    token_accuracy: float
    exact_match: float
    seconds: float
    by_position: list[float]


def train_reverser(length: int, steps: int = 600, batch: int = 64, lr: float = 3e-3, seed: int = 0) -> ReverseResult:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Seq2Seq()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for _ in range(steps):
        src = torch.randint(0, VOCAB, (batch, length), generator=gen)
        tgt = src.flip(1)
        tgt_in = torch.cat([torch.full((batch, 1), PAD_GO), tgt[:, :-1]], dim=1)  # teacher forcing
        loss = loss_fn(model(src, tgt_in).reshape(-1, VOCAB), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    seconds = time.perf_counter() - start
    test_gen = torch.Generator().manual_seed(999)
    src = torch.randint(0, VOCAB, (1000, length), generator=test_gen)
    hit = model.greedy(src) == src.flip(1)
    return ReverseResult(
        length, hit.float().mean().item(), hit.all(dim=1).float().mean().item(), seconds,
        hit.float().mean(dim=0).tolist(),
    )
