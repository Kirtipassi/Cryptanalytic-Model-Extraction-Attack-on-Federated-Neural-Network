"""
Federated CIFAR-10 training for the dense ReLU architecture used in the
hard-label extraction experiment.

This is a reproducible *simulation* of cross-device federated learning.  Raw
client data stays logically partitioned by client; the server receives only
weighted model updates and performs FedAvg.  It creates a global checkpoint in
the exact {layer_dims, W, b} format consumed by the paper-style extraction
scripts, while never modifying their original checkpoints or results.

Scenarios:
  iid       - balanced random client partitions
  dirichlet - non-IID class-skew partitions with Dirichlet alpha
  both      - run both separately and write a comparison summary
"""

import argparse
import copy
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LAYER_DIMS = [3072, 256, 256, 256, 64, 10]
OUT_ROOT = "federated_dense_cifar10"
SEED = 20260725


def parse_args():
    parser = argparse.ArgumentParser(
        description="FedAvg training for the extraction-compatible CIFAR-10 dense model")
    parser.add_argument("--scenario", choices=("iid", "dirichlet", "both"),
                        default="both", help="client-data partition experiment")
    parser.add_argument("--data", default="cifar10_data.npz",
                        help="CIFAR-10 npz with x_train/y_train/x_test/y_test")
    parser.add_argument("--clients", type=int, default=20,
                        help="total simulated clients (default: 20)")
    parser.add_argument("--clients-per-round", type=int, default=5,
                        help="clients sampled each FedAvg round (default: 5)")
    parser.add_argument("--rounds", type=int, default=100,
                        help="federated rounds per scenario (default: 100)")
    parser.add_argument("--local-epochs", type=int, default=1,
                        help="local client epochs (default: 1)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5,
                        help="smaller means more non-IID class skew (default: 0.5)")
    parser.add_argument("--min-client-samples", type=int, default=100,
                        help="minimum examples in every non-IID client")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fresh", action="store_true",
                        help="start a new run for the selected scenario(s); originals remain untouched")
    return parser.parse_args()


class DenseCifarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linears = nn.ModuleList([
            nn.Linear(input_size, output_size)
            for input_size, output_size in zip(LAYER_DIMS[:-1], LAYER_DIMS[1:])
        ])

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = F.relu(layer(x))
        return self.linears[-1](x)


def choose_device(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Put cifar10_data.npz beside this script. "
            "Existing extraction files are not changed.")
    with np.load(path) as data:
        required = ("x_train", "y_train", "x_test", "y_test")
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        x_train = np.asarray(data["x_train"], dtype=np.float32)
        y_train = np.asarray(data["y_train"], dtype=np.int64)
        x_test = np.asarray(data["x_test"], dtype=np.float32)
        y_test = np.asarray(data["y_test"], dtype=np.int64)
    if x_train.shape[1:] != (LAYER_DIMS[0],):
        raise ValueError(f"Expected flattened CIFAR inputs of length {LAYER_DIMS[0]}")
    return x_train, y_train, x_test, y_test


def iid_partition(n_examples, clients, rng):
    shuffled = rng.permutation(n_examples)
    return [chunk.astype(np.int64) for chunk in np.array_split(shuffled, clients)]


def dirichlet_partition(labels, clients, alpha, minimum, rng):
    """Standard class-wise Dirichlet partition with a minimum client size."""
    if alpha <= 0:
        raise ValueError("--dirichlet-alpha must be positive")
    classes = int(labels.max()) + 1
    for _ in range(200):
        buckets = [[] for _ in range(clients)]
        for label in range(classes):
            indices = np.where(labels == label)[0]
            rng.shuffle(indices)
            proportions = rng.dirichlet(np.full(clients, alpha))
            boundaries = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
            for client, part in enumerate(np.split(indices, boundaries)):
                buckets[client].extend(part.tolist())
        result = [np.asarray(bucket, dtype=np.int64) for bucket in buckets]
        if min(len(part) for part in result) >= minimum:
            for part in result:
                rng.shuffle(part)
            return result
    raise RuntimeError(
        "Could not satisfy --min-client-samples. Increase --dirichlet-alpha "
        "or decrease --min-client-samples.")


def save_partition(path, partitions, labels, scenario, alpha):
    arrays = {f"client_{index:03d}": value for index, value in enumerate(partitions)}
    arrays["label_histograms"] = np.stack([
        np.bincount(labels[indices], minlength=10) for indices in partitions
    ])
    arrays["metadata"] = np.asarray(json.dumps({
        "scenario": scenario, "clients": len(partitions), "dirichlet_alpha": alpha,
    }))
    np.savez_compressed(path, **arrays)


def load_partition(path, clients):
    with np.load(path, allow_pickle=False) as data:
        partitions = [np.asarray(data[f"client_{index:03d}"], dtype=np.int64)
                      for index in range(clients)]
        histograms = np.asarray(data["label_histograms"], dtype=np.int64)
    return partitions, histograms


def clone_state_dict(state):
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def fedavg(client_states, sample_counts):
    total = float(sum(sample_counts))
    if total <= 0:
        raise RuntimeError("FedAvg received no client examples")
    averaged = {}
    for name in client_states[0]:
        value = torch.zeros_like(client_states[0][name])
        for state, count in zip(client_states, sample_counts):
            value.add_(state[name], alpha=float(count) / total)
        averaged[name] = value
    return averaged


def local_train(global_state, x_train, y_train, client_indices, args, device, rng):
    model = DenseCifarModel().to(device)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum)
    shuffled = np.asarray(client_indices, dtype=np.int64).copy()
    for _ in range(args.local_epochs):
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), args.batch_size):
            indices = shuffled[start:start + args.batch_size]
            x = x_train[indices].to(device, non_blocking=True)
            y = y_train[indices].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
    return clone_state_dict(model.state_dict()), len(client_indices)


@torch.no_grad()
def evaluate(model, x_test, y_test, device, batch_size=512):
    model.eval()
    correct = total = 0
    total_loss = 0.0
    for start in range(0, len(x_test), batch_size):
        x = x_test[start:start + batch_size].to(device, non_blocking=True)
        y = y_test[start:start + batch_size].to(device, non_blocking=True)
        logits = model(x)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=1) == y).sum())
        total += len(y)
    return total_loss / total, correct / total


def export_extraction_checkpoint(model, path, config, test_accuracy):
    """Exact checkpoint schema required by TargetNetwork in the attack code."""
    checkpoint = {
        "layer_dims": list(LAYER_DIMS),
        "W": [layer.weight.detach().cpu().to(torch.float64).clone()
              for layer in model.linears],
        "b": [layer.bias.detach().cpu().to(torch.float64).clone()
              for layer in model.linears],
        "training_method": "FedAvg simulated federated learning",
        "federated_config": config,
        "test_accuracy": float(test_accuracy),
    }
    torch.save(checkpoint, path)


def plot_training(history, path, scenario):
    if not history:
        return
    rounds = [entry["round"] for entry in history]
    accuracies = [entry["test_accuracy"] for entry in history]
    losses = [entry["test_loss"] for entry in history]
    figure, left = plt.subplots(figsize=(8.5, 4.8))
    left.plot(rounds, accuracies, color="#1f77b4", marker="o", label="test accuracy")
    left.set_xlabel("Federated round")
    left.set_ylabel("Test accuracy", color="#1f77b4")
    left.tick_params(axis="y", labelcolor="#1f77b4")
    left.set_ylim(0, 1)
    right = left.twinx()
    right.plot(rounds, losses, color="#d62728", marker="s", label="test loss")
    right.set_ylabel("Cross-entropy loss", color="#d62728")
    right.tick_params(axis="y", labelcolor="#d62728")
    figure.suptitle(f"FedAvg Dense CIFAR-10: {scenario}")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_partition(histograms, path, scenario):
    figure, axis = plt.subplots(figsize=(9, 5.2))
    image = axis.imshow(histograms, aspect="auto", interpolation="nearest", cmap="Blues")
    axis.set_title(f"Client label distribution: {scenario}")
    axis.set_xlabel("CIFAR-10 class")
    axis.set_ylabel("Client")
    axis.set_xticks(range(10))
    figure.colorbar(image, ax=axis, label="training examples")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def write_scenario_summary(path, scenario, args, sizes, histograms, history, accuracy,
                           checkpoint_path):
    divider = "=" * 72
    lines = [
        divider,
        f"FEDERATED LEARNING SUMMARY - {scenario.upper()}",
        "Dense CIFAR-10 architecture compatible with hard-label extraction",
        divider,
        f"Network                            : {LAYER_DIMS}",
        f"Federated algorithm                : FedAvg",
        f"Clients / selected per round       : {args.clients} / {args.clients_per_round}",
        f"Rounds / local epochs              : {args.rounds} / {args.local_epochs}",
        f"Learning rate / momentum           : {args.lr} / {args.momentum}",
        f"Partition                          : {scenario}",
        f"Dirichlet alpha                    : {args.dirichlet_alpha if scenario == 'dirichlet' else 'n/a'}",
        f"Client samples min/median/max      : {min(sizes)}/{int(np.median(sizes))}/{max(sizes)}",
        f"Client label-support min/max       : {(histograms > 0).sum(axis=1).min()}/{(histograms > 0).sum(axis=1).max()}",
        f"Final test accuracy                : {accuracy:.4f}",
        f"Evaluations recorded               : {len(history)}",
        "-" * 72,
        "EXTRACTION INTERFACE",
        f"Global checkpoint                  : {checkpoint_path}",
        "Checkpoint format                  : {layer_dims, W, b}; compatible with TargetNetwork",
        "Threat-model note                  : FedAvg hides client data from peers in this simulation,",
        "                                    but a released hard-label global model can still be queried.",
        divider,
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def run_scenario(scenario, args, x_train, y_train, x_test, y_test, device, seed):
    scenario_name = ("iid" if scenario == "iid"
                     else f"dirichlet_alpha_{args.dirichlet_alpha:g}")
    root = os.path.join(OUT_ROOT, scenario_name)
    checkpoint_dir = os.path.join(root, "checkpoints")
    figure_dir = os.path.join(root, "figures")
    result_dir = os.path.join(root, "results")
    for directory in (checkpoint_dir, figure_dir, result_dir):
        os.makedirs(directory, exist_ok=True)
    partition_path = os.path.join(checkpoint_dir, "client_partition.npz")
    state_path = os.path.join(checkpoint_dir, "fedavg_state.pt")
    global_path = os.path.join(checkpoint_dir, "fedavg_global.pt")
    rng = np.random.default_rng(seed)

    if os.path.exists(partition_path) and not args.fresh:
        partitions, histograms = load_partition(partition_path, args.clients)
    else:
        if scenario == "iid":
            partitions = iid_partition(len(y_train), args.clients, rng)
        else:
            partitions = dirichlet_partition(
                y_train, args.clients, args.dirichlet_alpha,
                args.min_client_samples, rng)
        save_partition(partition_path, partitions, y_train, scenario,
                       args.dirichlet_alpha)
        _, histograms = load_partition(partition_path, args.clients)
    sizes = [len(indices) for indices in partitions]

    # Fair comparison: IID and non-IID scenarios begin from identical weights.
    torch.manual_seed(SEED + 10_000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + 10_000)
    model = DenseCifarModel().to(device)
    history = []
    start_round = 0
    if os.path.exists(state_path) and not args.fresh:
        saved = torch.load(state_path, map_location="cpu")
        if saved.get("scenario") != scenario or saved.get("clients") != args.clients:
            raise RuntimeError("Existing checkpoint configuration differs. Use --fresh for a new scenario run.")
        model.load_state_dict(saved["global_state"])
        model.to(device)
        history = saved.get("history", [])
        start_round = int(saved.get("round", 0))
        if saved.get("numpy_rng_state") is not None:
            rng.bit_generator.state = saved["numpy_rng_state"]
        print(f"Resuming {scenario_name} at round {start_round}/{args.rounds}")

    for round_number in range(start_round + 1, args.rounds + 1):
        selected = rng.choice(args.clients, size=args.clients_per_round,
                              replace=False).astype(int)
        global_state = clone_state_dict(model.state_dict())
        updates, counts = [], []
        for client in selected:
            local_state, count = local_train(
                global_state, x_train, y_train, partitions[client], args, device, rng)
            updates.append(local_state)
            counts.append(count)
        model.load_state_dict(fedavg(updates, counts))
        model.to(device)

        should_evaluate = (round_number % args.eval_every == 0 or
                           round_number == 1 or round_number == args.rounds)
        if should_evaluate:
            loss, accuracy = evaluate(model, x_test, y_test, device)
            history.append({"round": round_number, "test_loss": loss,
                            "test_accuracy": accuracy,
                            "selected_clients": selected.tolist()})
            print(f"{scenario_name:24s} | round {round_number:3d}/{args.rounds} | "
                  f"test_acc={accuracy:.4f} | loss={loss:.4f} | "
                  f"clients={selected.tolist()}")
        if round_number % args.checkpoint_every == 0 or round_number == args.rounds:
            torch.save({
                "scenario": scenario, "clients": args.clients, "round": round_number,
                "global_state": clone_state_dict(model.state_dict()),
                "history": history, "numpy_rng_state": rng.bit_generator.state,
            }, state_path)

    _, final_accuracy = evaluate(model, x_test, y_test, device)
    config = {
        "scenario": scenario, "clients": args.clients,
        "clients_per_round": args.clients_per_round, "rounds": args.rounds,
        "local_epochs": args.local_epochs, "batch_size": args.batch_size,
        "lr": args.lr, "momentum": args.momentum,
        "dirichlet_alpha": args.dirichlet_alpha if scenario == "dirichlet" else None,
        "seed": seed,
    }
    export_extraction_checkpoint(model, global_path, config, final_accuracy)
    plot_training(history, os.path.join(figure_dir, "fedavg_training.png"), scenario_name)
    plot_partition(histograms, os.path.join(figure_dir, "client_label_distribution.png"), scenario_name)
    with open(os.path.join(result_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump({"config": config, "test_accuracy": final_accuracy,
                   "history": history, "client_sizes": sizes}, handle, indent=2)
    write_scenario_summary(os.path.join(result_dir, "final_summary.txt"), scenario,
                           args, sizes, histograms, history, final_accuracy, global_path)
    return {"scenario": scenario_name, "test_accuracy": final_accuracy,
            "checkpoint": global_path, "history": history}


def write_comparison(summaries):
    divider = "=" * 72
    lines = [divider, "FEDERATED LEARNING COMPARISON - DENSE CIFAR-10", divider]
    for item in summaries:
        lines.append(f"{item['scenario']:24s} | test_accuracy={item['test_accuracy']:.4f}")
        lines.append(f"  extraction-compatible checkpoint: {item['checkpoint']}")
    lines += ["-" * 72,
              "Next experiment: run the same hard-label extraction protocol against",
              "each exported global checkpoint and compare query cost, signature", 
              "precision, recovered neurons, and sign confidence.", divider]
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "comparison_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    if args.clients < 2:
        raise ValueError("--clients must be at least 2")
    if not 1 <= args.clients_per_round <= args.clients:
        raise ValueError("--clients-per-round must be between 1 and --clients")
    if args.rounds < 1 or args.local_epochs < 1:
        raise ValueError("--rounds and --local-epochs must be positive")
    set_seed(SEED)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    device = choose_device(args.device)
    x_train_np, y_train_np, x_test_np, y_test_np = load_data(args.data)
    # CPU tensors share the NumPy buffers. Only current mini-batches move to GPU.
    x_train = torch.from_numpy(x_train_np)
    y_train = torch.from_numpy(y_train_np)
    x_test = torch.from_numpy(x_test_np)
    y_test = torch.from_numpy(y_test_np)
    scenarios = [args.scenario] if args.scenario != "both" else ["iid", "dirichlet"]
    print("=" * 72)
    print("FEDERATED FedAvg TRAINING - EXTRACTION-COMPATIBLE DENSE CIFAR-10")
    print(f"Device: {device} | scenarios: {scenarios}")
    print("The original centralized model and extraction results will not be changed.")
    print("=" * 72)
    summaries = []
    for offset, scenario in enumerate(scenarios):
        summaries.append(run_scenario(
            scenario, args, x_train, y_train, x_test, y_test, device, SEED + offset))
    write_comparison(summaries)
    print(f"\nCompleted. Results: {OUT_ROOT}")


if __name__ == "__main__":
    main()
