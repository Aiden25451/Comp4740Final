config = {
    "dataset_name": "Simezu/brain-tumour-MRI-scan",
    "train_size": 4000,
    "test_size": 1500,
    "segments": 128,
    "batch_size": 32,
    "epochs": 400,
    "lr": 1e-3,
    "num_proc": 24,
    "model_type": "gat",  # "gcn" or "gat"
    "gat_heads": 4,  # attention heads for GAT (ignored by GCN)
    "superpixel_method": "lsc",  # "slic", "felzenszwalb", "quickshift" , "LSC"
    # LSC params
    "lsc_ratio": 0.075,
    "lsc_iterations": 10,
}
