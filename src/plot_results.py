import json
import os

import datasets
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from skimage.segmentation import mark_boundaries
from torch_geometric.nn import global_mean_pool

from config import config
from gnn import SimpleGAT
from graph_convert import graph_to_data
from run_experiments import get_edges, get_features, get_segments

RESULTS_DIR = "results"
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
FIG_DIR = "figures"

CLASS_LABELS = ["No Tumour", "Glioma", "Meningioma", "Pituitary"]
CONFIG_ORDER = ["gcn_h64", "gat_h64_k1", "gat_h64_k2", "gcn_h256", "gat_h64_k4", "gcn_h512", "gat_h64_k8"]
SEEDS = [0, 1, 2]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_runs():
    runs = {}
    for m in ["slic", "lsc"]:
        for cfg in CONFIG_ORDER:
            runs[(m, cfg)] = []
            for s in SEEDS:
                with open(os.path.join(RUNS_DIR, f"{m}_{cfg}_s{s}.json")) as f:
                    runs[(m, cfg)].append(json.load(f))
    return runs


def agg_metric(runs, m, cfg, key):
    vals = [r[key] for r in runs[(m, cfg)]]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def save_fig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_head_scaling(runs):
    heads = [1, 2, 4, 8]
    gat_cfgs = ["gat_h64_k1", "gat_h64_k2", "gat_h64_k4", "gat_h64_k8"]
    gcn_x = [1, 4, 8]
    gcn_cfgs = ["gcn_h64", "gcn_h256", "gcn_h512"]
    colors = {"slic": "#1f77b4", "lsc": "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))
    for ax, key, ylabel in zip(axes, ["test_acc", "test_macro_f1"], ["Test Accuracy (%)", "Test Macro-F1 (%)"]):
        for m, mk_gat, mk_gcn in [("slic", "o", "^"), ("lsc", "s", "D")]:
            g_means = [agg_metric(runs, m, c, key)[0] * 100 for c in gat_cfgs]
            g_stds = [agg_metric(runs, m, c, key)[1] * 100 for c in gat_cfgs]
            ax.errorbar(heads, g_means, yerr=g_stds, marker=mk_gat, capsize=3, lw=1.6,
                        color=colors[m], label=f"{m.upper()} + GAT")

            c_means = [agg_metric(runs, m, c, key)[0] * 100 for c in gcn_cfgs]
            c_stds = [agg_metric(runs, m, c, key)[1] * 100 for c in gcn_cfgs]
            ax.errorbar(gcn_x, c_means, yerr=c_stds, marker=mk_gcn, capsize=3, lw=1.3,
                        ls="--", color=colors[m], alpha=0.8, label=f"{m.upper()} + GCN (param-matched)")

        ax.set_xscale("log", base=2)
        ax.set_xticks(heads)
        ax.set_xticklabels(["1\n(~5.5K)", "2\n(~20K)", "4\n(~71K)", "8\n(~274K)"])
        ax.set_xlabel("GAT Heads $K$ (and Parameter-Matched GCN Width)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(83.5, 97.5)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.13))
    plt.tight_layout()
    save_fig(fig, "fig1_head_scaling")


def plot_learning_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    specs = [
        ("gcn_h64", "GCN (h=64)", "#7f7f7f", "--"),
        ("gcn_h512", "GCN (h=512)", "#1f77b4", "-."),
        ("gat_h64_k1", "GAT (K=1)", "#ff7f0e", ":"),
        ("gat_h64_k4", "GAT (K=4)", "#2ca02c", "-"),
        ("gat_h64_k8", "GAT (K=8)", "#d62728", "-"),
    ]
    for cfg, label, col, ls in specs:
        for ax, hkey, scale in [(axes[0], "train_loss", 1.0), (axes[1], "val_f1", 100.0)]:
            seqs = [r["history"][hkey] for r in runs[("lsc", cfg)]]
            max_len = max(len(s) for s in seqs)
            mat = np.full((len(seqs), max_len), np.nan)
            for i, s in enumerate(seqs):
                mat[i, :len(s)] = np.array(s) * scale
            mean, std = np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)
            ep = np.arange(1, max_len + 1)
            ax.plot(ep, mean, label=label, color=col, ls=ls, lw=1.4)
            ax.fill_between(ep, mean - std, mean + std, color=col, alpha=0.12)

    axes[0].set_title("Training Loss (LSC Graphs)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.25)
    axes[1].set_title("Validation Macro-F1 (LSC Graphs)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_ylim(55, 98)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.9)
    plt.tight_layout()
    save_fig(fig, "fig2_learning_curves")


def plot_confusion_matrices(runs):
    specs = [
        ("lsc", "gcn_h64", f"LSC + GCN (h=64)\n{agg_metric(runs, 'lsc', 'gcn_h64', 'test_acc')[0]*100:.2f}% Acc"),
        ("lsc", "gcn_h512", f"LSC + GCN (h=512)\n{agg_metric(runs, 'lsc', 'gcn_h512', 'test_acc')[0]*100:.2f}% Acc"),
        ("lsc", "gat_h64_k8", f"LSC + GAT (K=8)\n{agg_metric(runs, 'lsc', 'gat_h64_k8', 'test_acc')[0]*100:.2f}% Acc"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45))
    for ax, (m, cfg, title) in zip(axes, specs):
        cm_sum = np.sum([np.array(r["confusion_matrix"]) for r in runs[(m, cfg)]], axis=0)
        cm_norm = cm_sum / cm_sum.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["NoT", "Gli", "Men", "Pit"], rotation=30, ha="right")
        ax.set_yticklabels(["NoT", "Gli", "Men", "Pit"] if ax == axes[0] else [])
        ax.set_xlabel("Predicted")
        if ax == axes[0]:
            ax.set_ylabel("True Class")
        for i in range(4):
            for j in range(4):
                val = cm_norm[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=7, color="white" if val > 55 else "black")
    plt.tight_layout()
    save_fig(fig, "fig3_confusion_matrices")


def plot_per_class_f1(runs):
    specs = [
        ("lsc", "gcn_h64", "LSC + GCN (h=64)", "#8c8c8c"),
        ("lsc", "gcn_h512", "LSC + GCN (h=512)", "#1f77b4"),
        ("slic", "gat_h64_k8", "SLIC + GAT (K=8)", "#ff7f0e"),
        ("lsc", "gat_h64_k8", "LSC + GAT (K=8)", "#d62728"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(4)
    w = 0.2
    for idx, (m, cfg, label, col) in enumerate(specs):
        f1s = np.array([r["per_class_f1"] for r in runs[(m, cfg)]]) * 100.0
        ax.bar(x + (idx - 1.5) * w, f1s.mean(axis=0), width=w, yerr=f1s.std(axis=0, ddof=1),
               capsize=2, color=col, label=label, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_LABELS, rotation=15, ha="right")
    ax.set_ylabel("Per-Class F1-Score (%)")
    ax.set_ylim(65, 102)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=False, fontsize=7)
    plt.tight_layout()
    save_fig(fig, "fig4_per_class_f1")


def forward_with_attention(model, x, edge_index):
    x1 = model.relu(model.conv1(x, edge_index))
    x2, (att_ei, alpha) = model.conv2(x1, edge_index, return_attention_weights=True)
    x2 = model.relu(x2)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    return model.lin(global_mean_pool(x2, batch)), att_ei, alpha


def plot_attention_maps():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleGAT(15, hidden=64, num_classes=4, heads=8).to(device)
    state = torch.load(os.path.join(MODELS_DIR, "lsc_gat_h64_k8_s0.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()

    datasets.disable_progress_bar()
    test_hf = load_dataset(config["dataset_name"], split="test", revision="refs/convert/parquet")

    selected = {}
    with torch.no_grad():
        for sample in test_hf:
            label = int(sample["label"])
            if label in selected:
                continue
            w, h = sample["image"].size
            if not (0.95 <= w / h <= 1.05):
                continue
            img = np.array(sample["image"].convert("RGB"))
            seg = get_segments(img, "lsc")
            g = graph_to_data(get_features(img, seg), get_edges(seg), label)
            logits, att_ei, alpha = forward_with_attention(model, g.x.to(device), g.edge_index.to(device))
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(probs.argmax().item())
            conf = float(probs[pred].item())
            if pred == label and conf > 0.95:
                src, dst = att_ei[0], att_ei[1]
                mask = src != dst
                att_mean = alpha[mask].mean(dim=1)
                node_att = torch.zeros(g.num_nodes, device=device)
                node_deg = torch.zeros(g.num_nodes, device=device)
                node_att.scatter_add_(0, src[mask], att_mean)
                node_deg.scatter_add_(0, src[mask], torch.ones_like(att_mean))
                att_np = (node_att / node_deg.clamp(min=1.0)).cpu().numpy()
                att_np = (att_np - att_np.min()) / (att_np.max() - att_np.min() + 1e-8)
                selected[label] = (img, seg, conf, att_np)
            if len(selected) == 4:
                break

    fig, axes = plt.subplots(3, 4, figsize=(7.16, 5.8))
    row_titles = ["Original MRI", "LSC Superpixels", "GAT-8 Attention Map"]
    for col, cls_id in enumerate(range(4)):
        img, seg, conf, att_np = selected[cls_id]
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"{CLASS_LABELS[cls_id]} ({conf*100:.1f}%)", fontsize=8.5, pad=4)
        axes[1, col].imshow(mark_boundaries(img, seg, color=(1, 1, 0)))
        axes[2, col].imshow(img)
        im = axes[2, col].imshow(att_np[seg], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for sp in axes[row, col].spines.values():
                sp.set_visible(False)
            if col == 0:
                axes[row, col].set_ylabel(row_titles[row], fontsize=8, labelpad=6)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.12, wspace=0.06, hspace=0.06)
    cbar_ax = fig.add_axes([0.22, 0.065, 0.56, 0.022])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Normalized Degree-Averaged Attention Weight (Layer 2, 8-Head Mean)", fontsize=7.5)
    save_fig(fig, "fig5_attention_maps")


def main():
    runs = load_runs()
    plot_head_scaling(runs)
    plot_learning_curves(runs)
    plot_confusion_matrices(runs)
    plot_per_class_f1(runs)
    plot_attention_maps()
    print(f"Saved all 5 figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()