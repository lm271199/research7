"""ResNet-18 全参数微调与随机初始化对照。"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, models

RUNS = {"main": (5, True, 1e-5), "transfer": (10, True, 1e-4),
        "scratch": (10, False, 1e-3)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
BATCH = 16


def sample(root, divisor):
    datasets.FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        *datasets.FashionMNIST.mirrors,
    ]
    rng = np.random.default_rng(42)
    for train in (True, False):
        data = datasets.FashionMNIST(root, train=train, download=True)
        ids = rng.choice(len(data), len(data) // divisor, replace=False)
        yield data.data[ids].to(DEVICE), data.targets[ids].to(DEVICE)


def batches(split, training):
    images, labels = split
    ids = (torch.randperm(len(labels), device=DEVICE) if training
           else torch.arange(len(labels), device=DEVICE))
    for idx in ids.split(BATCH):
        # 批量放大灰度图并复制成三个通道，保持像素范围为 0 到 1。
        x = F.interpolate(images[idx, None].float(), size=(224, 224),
                          mode="bilinear", align_corners=False)
        x = x.div_(255).expand(-1, 3, -1, -1)
        yield x.contiguous(memory_format=torch.channels_last), labels[idx]


def run_epoch(model, split, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=DEVICE)
    predictions = []
    with torch.set_grad_enabled(training):
        for x, y in batches(split, training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=AMP):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.append(logits.argmax(1))
            total += loss.detach() * len(y)
    avg = total.item() / len(split[1])
    if training:
        return avg
    pred = torch.cat(predictions)
    matrix = torch.bincount((10 * split[1] + pred).cpu(), minlength=100)
    return avg, matrix.numpy().reshape(10, 10)


def experiment(name, root, out):
    divisor, pretrained, lr = RUNS[name]
    train, test = sample(root, divisor)
    torch.manual_seed(42)
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.to(DEVICE, memory_format=torch.channels_last)
    count = sum(p.numel() for p in model.parameters())
    (out / "model.txt").write_text(f"{model}\nTrainable parameters: {count:,}\n",
                                    encoding="utf-8")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=DEVICE == "cuda")
    with (out / f"{name}.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "test_loss", "accuracy"])
        for epoch in range(1, 11):
            start = time.monotonic()
            train_loss = run_epoch(model, train, optimizer)
            test_loss, cm = run_epoch(model, test)
            acc = cm.trace() / cm.sum()
            log.writerow([epoch, train_loss, test_loss, acc])
            f.flush()
            print(f"{name} {epoch}/10 train={train_loss:.4f} test={test_loss:.4f} "
                  f"acc={acc:.2%} {time.monotonic()-start:.1f}s", flush=True)
    np.savetxt(out / f"{name}_matrix.csv", cm, fmt="%d", delimiter=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--run", choices=RUNS)
    args = parser.parse_args()
    results = Path("results")
    results.mkdir(exist_ok=True)
    print(torch.__version__, DEVICE, "bf16:", AMP, flush=True)
    for key in ([args.run] if args.run else RUNS):
        experiment(key, args.data, results)

