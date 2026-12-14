import gc
import json
import os
import random
import time

import datasets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from skimage.feature import local_binary_pattern
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from config import config
from gnn import SimpleGAT, SimpleGNN
from graph_convert import graph_to_data
from process_dataset import run_lsc, run_slic

CACHE_DIR = "cache"
RESULTS_DIR = "results"
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

CONFIGS = [
    {"name": "gcn_h64",    "model_type": "gcn", "hidden": 64,  "heads": 1},
    {"name": "gat_h64_k1", "model_type": "gat", "hidden": 64,  "heads": 1},
    {"name": "gat_h64_k2", "model_type": "gat", "hidden": 64,  "heads": 2},
    {"name": "gcn_h256",   "model_type": "gcn", "hidden": 256, "heads": 1},
    {"name": "gat_h64_k4", "model_type": "gat", "hidden": 64,  "heads": 4},
    {"name": "gcn_h512",   "model_type": "gcn", "hidden": 512, "heads": 1},
    {"name": "gat_h64_k8", "model_type": "gat", "hidden": 64,  "heads": 8},
]
METHODS = ["slic", "lsc"]
SEEDS = [0, 1, 2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_segments(img, method):
    seg = run_slic(img) if method == "slic" else run_lsc(img)
    _, inv = np.unique(seg, return_inverse=True)
    return inv.reshape(seg.shape).astype(np.int32)


def get_features(img, seg):
    h, w = seg.shape
    n = int(seg.max()) + 1
    flat = seg.ravel()
    counts = np.bincount(flat, minlength=n).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)

    rgb = img.reshape(-1, 3).astype(np.float32) / 255.0
    mean_rgb = np.column_stack([
        np.bincount(flat, weights=rgb[:, c], minlength=n) / safe_counts for c in range(3)
    ])

    ys, xs = np.mgrid[0:h, 0:w]
    cx = (np.bincount(flat, weights=xs.ravel(), minlength=n) / safe_counts) / w
    cy = (np.bincount(flat, weights=ys.ravel(), minlength=n) / safe_counts) / h

    gray = img.mean(axis=2).astype(np.uint8)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform").ravel().astype(np.int32)
    lbp = np.clip(lbp, 0, 9)
    hist = np.bincount(flat * 10 + lbp, minlength=n * 10).reshape(n, 10).astype(np.float32)
    hist /= np.maximum(hist.sum(axis=1, keepdims=True), 1.0)

    return np.column_stack([mean_rgb, cx, cy, hist]).astype(np.float32)


def get_edges(seg):
    n = int(seg.max()) + 1
    pairs = [
        (seg[:, :-1], seg[:, 1:]),
        (seg[:-1, :], seg[1:, :]),
        (seg[:-1, :-1], seg[1:, 1:]),
        (seg[:-1, 1:], seg[1:, :-1]),
    ]
    u_list, v_list = [], []
    for a, b in pairs:
        m = a != b
        if m.any():
            u_list.append(a[m])
            v_list.append(b[m])
    if not u_list:
        return np.empty((2, 0), dtype=np.int64)
    u = np.concatenate(u_list)
    v = np.concatenate(v_list)
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    uniq = np.unique(lo * n + hi)
    e0, e1 = uniq // n, uniq % n
    src = np.concatenate([e0, e1])
    dst = np.concatenate([e1, e0])
    return np.stack([src, dst], axis=0).astype(np.int64)


def build_graphs(hf_split, method):
    out = []
    for sample in hf_split:
        img = np.array(sample["image"].convert("RGB"))
        seg = get_segments(img, method)
        nf = get_features(img, seg)
        ei = get_edges(seg)
        out.append(graph_to_data(nf, ei, sample["label"]))
    return out


def compute_graph_stats(graphs, elapsed):
    nodes = np.array([g.num_nodes for g in graphs], dtype=float)
    edges = np.array([g.num_edges / 2.0 for g in graphs], dtype=float)
    # NOTE: `g.num_edges` counts BOTH directions of every undirected edge
    # (get_edges() appends each adjacency pair twice, src->dst and dst->src).
    # Dividing that by num_nodes therefore gives 2x the true undirected
    # average degree, so the "avg_degree_mean" field below is misleading as a
    # literal degree. The real mean degree is half this value — use
    # "undirected_edges_mean" / "nodes_mean" if you want the true number.
    deg = np.array([g.num_edges / max(1, g.num_nodes) for g in graphs], dtype=float)
    return {
        "total_graphs": len(graphs),
        "nodes_mean": float(nodes.mean()),
        "nodes_std": float(nodes.std()),
        "nodes_min": int(nodes.min()),
        "nodes_max": int(nodes.max()),
        "undirected_edges_mean": float(edges.mean()),
        "undirected_edges_std": float(edges.std()),
        "avg_degree_mean": float(deg.mean()),
        "avg_degree_std": float(deg.std()),
        "nan_graphs": sum(int(torch.isnan(g.x).any()) for g in graphs),
        "total_build_time_sec": float(elapsed),
        "ms_per_image": float(elapsed / len(graphs) * 1000.0),
    }


def ensure_graph_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    missing = [m for m in METHODS if not os.path.exists(os.path.join(CACHE_DIR, f"graphs_{m}.pt"))]
    if not missing:
        return

    datasets.disable_progress_bar()
    raw = load_dataset(config["dataset_name"], revision="refs/convert/parquet")
    labels = np.array(raw["train"]["label"])
    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=0.15, random_state=42, stratify=labels
    )
    class_names = raw["train"].features["label"].names

    all_stats = {}
    stats_path = os.path.join(RESULTS_DIR, "graph_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            all_stats = json.load(f)

    for method in missing:
        t0 = time.time()
        train_val = build_graphs(raw["train"], method)
        test = build_graphs(raw["test"], method)
        elapsed = time.time() - t0
        stats = compute_graph_stats(train_val + test, elapsed)
        all_stats[method] = stats
        torch.save({
            "method": method,
            "train_val_graphs": train_val,
            "test_graphs": test,
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "class_names": class_names,
            "stats": stats,
        }, os.path.join(CACHE_DIR, f"graphs_{method}.pt"))
        del train_val, test
        gc.collect()

    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)


def load_cached_split(method):
    data = torch.load(os.path.join(CACHE_DIR, f"graphs_{method}.pt"), weights_only=False)
    tv = data["train_val_graphs"]
    train_g = [tv[i] for i in data["train_indices"]]
    val_g = [tv[i] for i in data["val_indices"]]
    return train_g, val_g, data["test_graphs"], data["class_names"]


def pack_batches(graphs, batch_size, shuffle, device):
    n = len(graphs)
    order = np.random.permutation(n) if shuffle else np.arange(n)
    batches = []
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        xs, eis, bvec, ys = [], [], [], []
        offset = 0
        for b_i, g_i in enumerate(idx):
            g = graphs[g_i]
            xs.append(g.x)
            eis.append(g.edge_index + offset)
            bvec.append(torch.full((g.num_nodes,), b_i, dtype=torch.long))
            ys.append(g.y)
            offset += g.num_nodes
        batches.append((
            torch.cat(xs, dim=0).to(device, non_blocking=True),
            torch.cat(eis, dim=1).to(device, non_blocking=True),
            torch.cat(bvec, dim=0).to(device, non_blocking=True),
            torch.cat(ys, dim=0).to(device, non_blocking=True),
        ))
    return batches


@torch.no_grad()
def eval_batches(model, batches):
    model.eval()
    preds, targets = [], []
    for x, ei, b, y in batches:
        preds.append(model(x, ei, b).argmax(dim=1))
        targets.append(y)
    return torch.cat(targets).cpu().numpy(), torch.cat(preds).cpu().numpy()


def run_experiment(data_pools, method, cfg, seed, device, patience=50):
    set_seed(seed)
    train_pools, val_batches, test_batches, n_test = data_pools[method]

    if cfg["model_type"] == "gcn":
        model = SimpleGNN(15, hidden=cfg["hidden"], num_classes=4).to(device)
    else:
        model = SimpleGAT(15, hidden=cfg["hidden"], num_classes=4, heads=cfg["heads"]).to(device)

    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_acc, best_ep, wait = -1.0, 0.0, 0, 0
    best_state = None
    history = {"train_loss": [], "val_acc": [], "val_f1": []}
    t0 = time.time()

    for ep in range(1, config["epochs"] + 1):
        model.train()
        epoch_batches = train_pools[(ep - 1) % len(train_pools)]
        total_loss = torch.zeros(1, device=device)
        for bi in np.random.permutation(len(epoch_batches)):
            x, ei, b, y = epoch_batches[bi]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, ei, b), y)
            loss.backward()
            opt.step()
            total_loss += loss.detach()

        yt, yp = eval_batches(model, val_batches)
        v_acc = float(accuracy_score(yt, yp))
        v_f1 = float(f1_score(yt, yp, average="macro"))
        history["train_loss"].append(float((total_loss / len(epoch_batches)).item()))
        history["val_acc"].append(v_acc)
        history["val_f1"].append(v_f1)

        if v_f1 > best_f1:
            best_f1, best_acc, best_ep, wait = v_f1, v_acc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            break

    train_time = time.time() - t0
    model.load_state_dict(best_state)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.time()
    yt, yp = eval_batches(model, test_batches)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.time() - t_inf) / n_test * 1000.0

    prec, rec, f1_c, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2, 3], zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])

    if seed == 0:
        torch.save(best_state, os.path.join(MODELS_DIR, f"{method}_{cfg['name']}_s{seed}.pt"))

    return {
        "method": method,
        "config": cfg["name"],
        "model_type": cfg["model_type"],
        "hidden": cfg["hidden"],
        "heads": cfg["heads"],
        "params": int(params),
        "seed": int(seed),
        "best_epoch": int(best_ep),
        "epochs_run": int(ep),
        "train_time_sec": float(train_time),
        "infer_ms_per_graph": float(infer_ms),
        "val_acc": float(best_acc),
        "val_macro_f1": float(best_f1),
        "test_acc": float(accuracy_score(yt, yp)),
        "test_macro_f1": float(f1_score(yt, yp, average="macro")),
        "test_weighted_f1": float(f1_score(yt, yp, average="weighted")),
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1_c.tolist(),
        "confusion_matrix": cm.tolist(),
        "history": history,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    missing_runs = [
        (seed, m, cfg)
        for seed in SEEDS for m in METHODS for cfg in CONFIGS
        if not os.path.exists(os.path.join(RUNS_DIR, f"{m}_{cfg['name']}_s{seed}.json"))
    ]

    data_pools = {}
    if missing_runs:
        ensure_graph_cache()
        for m in METHODS:
            tr, va, te, _ = load_cached_split(m)
            set_seed(0)
            data_pools[m] = (
                [pack_batches(tr, config["batch_size"], True, device) for _ in range(6)],
                pack_batches(va, 64, False, device),
                pack_batches(te, 64, False, device),
                len(te),
            )

    records = []
    for seed in SEEDS:
        for m in METHODS:
            for cfg in CONFIGS:
                out_path = os.path.join(RUNS_DIR, f"{m}_{cfg['name']}_s{seed}.json")
                if os.path.exists(out_path):
                    with open(out_path) as f:
                        res = json.load(f)
                else:
                    res = run_experiment(data_pools, m, cfg, seed, device)
                    with open(out_path, "w") as f:
                        json.dump(res, f)
                records.append({k: v for k, v in res.items() if k != "history"})
                print(f"{m:4s} | {cfg['name']:10s} | s{seed} | acc={res['test_acc']:.4f} | f1={res['test_macro_f1']:.4f}")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, "all_runs_summary.csv"), index=False)


if __name__ == "__main__":
    main()