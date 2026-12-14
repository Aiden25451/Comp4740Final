# Brain Tumour MRI Classification with Graph Neural Networks

Classify brain tumour MRI scans using a **Graph Neural Network (GNN)** built on top of **superpixel segmentation**.

Each MRI image is turned into a graph where:

- **Nodes** = superpixels (segmented regions of the image).
- **Edges** = adjacency between superpixels that share a boundary (a Region Adjacency Graph, or RAG).
- **Node features** = mean RGB colour, normalized centroid position, and a Local Binary Pattern (LBP) histogram.
- **Prediction** = one of 4 tumour classes.

The pipeline is:

```
MRI image ──► superpixel segmentation ──► region adjacency graph ──► GNN classifier ──► tumour class
```

## How It Works

1. **Load the dataset** from Hugging Face (`Simezu/brain-tumour-MRI-scan`).
2. **Segment** each image into superpixels using one of the supported methods.
3. **Build a graph** — superpixels become nodes, shared boundaries become edges, and hand-crafted features are extracted per node.
4. **Train** a two-layer GNN — a Graph Convolutional Network (`SimpleGNN`) or a Graph Attention Network (`SimpleGAT`) — to classify each graph.

## Project Structure

```
.
├── src/
│   ├── config.py            # All tunable settings live here
│   ├── process_dataset.py   # Superpixel segmentation (SLIC, Felzenszwalb, Quickshift, LSC)
│   ├── graph_convert.py     # Superpixels → graph + node features
│   ├── gnn.py               # The GNN models (SimpleGNN, SimpleGAT)
│   ├── train.py             # Single-run training + evaluation loop
│   ├── run_experiments.py   # Sweep driver (2 methods x 7 configs x 3 seeds)
│   ├── plot_results.py      # Generate the paper figures (fig1–fig5)
│   └── test_visual.py       # Visualize superpixels for a sample image
├── results/                 # Local (gitignored) run metrics + models
├── figures/                 # Local (gitignored) generated figures
├── public_results/          # Shareable copy of selected results (tracked)
├── requirements.txt         # Pinned dependencies
└── README.md
```

## Prerequisites

- **Python 3.12**
- A CUDA-capable GPU is recommended but not required (the model falls back to CPU automatically).

## Setup

1. **Create a virtual environment** at the project root:

   ```bash
   python3 -m venv .venv
   ```

2. **Activate it**:

   ```bash
   # Linux / macOS
   source .venv/bin/activate

   # Windows
   .venv\Scripts\activate
   ```

3. **Install the dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

> **Note:** `requirements.txt` pins exact versions, including PyTorch with CUDA 13 packages. If you're on a CPU-only machine, you can install the CPU build of PyTorch separately and then install the remaining requirements to save disk space.

## Usage

Run the scripts from the project root.

### Training

```bash
python src/train.py
```

This downloads the dataset, preprocesses it into graphs, trains the model, and prints per-epoch loss and test accuracy.

### Switching Superpixel Methods

Edit `src/config.py` and change `superpixel_method`:

```python
"superpixel_method": "slic",
```

Supported values:

| Method         | Description                             |
| -------------- | --------------------------------------- |
| `slic`         | SLIC (default, fast, predictable count) |
| `felzenszwalb` | Felzenszwalb (no segment count needed)  |
| `quickshift`   | Quickshift (kernel-size based)          |
| `lsc`          | OpenCV LSC (linear spectral clustering) |

Run training separately for each method to compare results.

### Switching Models

Edit `src/config.py` and change `model_type`:

```python
"model_type": "gat",
```

Supported values:

| Model | Description                                       |
| ----- | ------------------------------------------------- |
| `gcn` | Graph Convolutional Network (`SimpleGNN`)         |
| `gat` | Graph Attention Network (`SimpleGAT`)             |

The default is `gat`. When using `gat`, you can tune the number of attention heads via `gat_heads` (the GCN ignores this setting).

### Visualizing Superpixels

To see the superpixels produced for a sample image:

```bash
python src/test_visual.py
```

This writes the following to the `output/` folder:

```
output/original.png
output/superpixels.png
```

### Visualizing the Graph

`src/graph_convert.py` also includes a demo that renders the original image, the superpixel boundaries, and the RAG graph overlaid:

```bash
python src/graph_convert.py
```

Outputs `output/graph_viz.png`.

### Running the experiment sweep

`src/run_experiments.py` trains and evaluates every combination of
superpixel method (`slic`, `lsc`), model config (`gcn_h64` … `gat_h64_k8`),
and random seed (0, 1, 2):

```bash
python src/run_experiments.py
```

It writes per-run metrics to `results/runs/*.json`, trained checkpoints to
`results/models/*.pt`, and an aggregate `results/all_runs_summary.csv`.
Already-completed runs are skipped, so it is safe to re-run.

### Generating the figures

```bash
python src/plot_results.py
```

Reads `results/` and writes the five paper figures to `figures/`:
`fig1_head_scaling`, `fig2_learning_curves`, `fig3_confusion_matrices`,
`fig4_per_class_f1`, and `fig5_attention_maps` (each as `.pdf` + `.png`).

## Configuration

All settings are in `src/config.py`:

```python
config = {
    "dataset_name": "Simezu/brain-tumour-MRI-scan",
    "train_size": 4000,
    "test_size": 1500,
    "segments": 128,
    "batch_size": 32,
    "epochs": 400,
    "lr": 1e-3,
    "num_proc": 8,
    "model_type": "gat",
    "gat_heads": 4,
    "superpixel_method": "lsc",
    "lsc_ratio": 0.075,
    "lsc_iterations": 10,
}
```

| Key                 | Description                                        |
| ------------------- | -------------------------------------------------- |
| `dataset_name`      | Hugging Face dataset identifier                    |
| `train_size`        | Number of training samples                         |
| `test_size`         | Number of test samples                             |
| `segments`          | Target number of superpixels (SLIC / LSC)          |
| `batch_size`        | Batch size for the data loaders                    |
| `epochs`            | Number of training epochs                          |
| `lr`                | Learning rate                                      |
| `num_proc`          | Parallel workers for preprocessing                 |
| `model_type`        | Model to train: `gcn` or `gat`                     |
| `gat_heads`         | Number of attention heads for the GAT              |
| `superpixel_method` | One of `slic`, `felzenszwalb`, `quickshift`, `lsc` |
| `lsc_ratio`         | Compactness ratio for LSC                          |
| `lsc_iterations`    | Number of LSC iterations                           |

For faster experimentation, lower the sizes and epoch count:

```python
"train_size": 500,
"test_size": 100,
"segments": 64,
"epochs": 10,
```

## Output

During training, the model prints a per-epoch summary:

```
Epoch | Loss   | Test Acc
------+--------+---------
   1  | 1.2345 | 0.4500
  ...
```

Use the test accuracy to compare performance across superpixel methods.

## Private vs. public results

Results and figures are written to gitignored *local* folders so that large
or experimental outputs never enter version control:

- `results/` — run metrics, trained checkpoints, and summaries (gitignored)
- `figures/` — generated plots (gitignored)

When you want to share a subset, copy it into `public_results/`, which is
explicitly tracked by git (see `.gitignore`):

```bash
cp -r results/* public_results/results/
cp -r figures/* public_results/figures/
```

You decide exactly what gets shared by choosing what to copy into
`public_results/`. See `public_results/README.md` for details.
