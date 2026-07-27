#!/usr/bin/env python3
"""Two-node DeepSpeed mock training smoke test.

Synthetic-token TinyGPT-style model. No external dataset required.
Runs under torchrun and initializes DeepSpeed ZeRO-1.
"""

import argparse
import os
import time

import deepspeed
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, hidden_size: int, num_layers: int, num_heads: int):
        super().__init__()
        self.seq_len = seq_len
        self.token = nn.Embedding(vocab_size, hidden_size)
        self.pos = nn.Embedding(seq_len, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch, seq = tokens.shape
        pos = torch.arange(seq, device=tokens.device).unsqueeze(0).expand(batch, seq)
        x = self.token(tokens) + self.pos(pos)
        x = self.blocks(x)
        x = self.ln(x)
        logits = self.head(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepspeed_config", required=True)
    parser.add_argument("--train-iters", type=int, default=20)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    args = parser.parse_args()

    deepspeed.init_distributed(dist_backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", local_rank)

    torch.manual_seed(1234 + rank)
    model = TinyGPT(args.vocab_size, args.seq_length, args.hidden_size, args.num_layers, args.num_heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    engine, optimizer, _, _ = deepspeed.initialize(
        args=args,
        model=model,
        optimizer=optimizer,
        model_parameters=model.parameters(),
    )

    if rank == 0:
        print(f"DeepSpeed version: {deepspeed.__version__}", flush=True)
        print(f"torch: {torch.__version__} cuda={torch.version.cuda}", flush=True)
        print(f"world_size={world} local_batch={args.micro_batch_size} seq={args.seq_length}", flush=True)
        print("training ...", flush=True)

    start = time.time()
    for it in range(1, args.train_iters + 1):
        tokens = torch.randint(args.vocab_size, (args.micro_batch_size, args.seq_length), device=device)
        labels = torch.randint(args.vocab_size, (args.micro_batch_size, args.seq_length), device=device)
        loss = engine(tokens, labels)
        engine.backward(loss)
        engine.step()

        avg_loss = loss.detach().float()
        dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
        avg_loss /= world
        if rank == 0:
            elapsed = time.time() - start
            print(f"iteration {it:03d} | loss {avg_loss.item():.6f} | elapsed {elapsed:.1f}s", flush=True)

    dist.barrier()
    if rank == 0:
        print("=== DeepSpeed mock training done ===", flush=True)


if __name__ == "__main__":
    main()
