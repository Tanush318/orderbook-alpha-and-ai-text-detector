27_mlp_two_seed (17 Nov, Kaggle, about 1 h 50 min). Train-only SWA MLPs, seeds 42 and 7; judged on locked validation 300-749.
Result: two MLPs + 300 fewer trees (equal inference time) vs the v9 recipe: -0.0007 [-0.0013, +0.0000] -> NOT adopted.
Seed 42 reproduced v9's train-only SWA MLP exactly (0.3964 alone on 0-299, as in 24_mlp_variants).
mlp_swa_seed7.zip / mlp_swa_seed42.zip are npz files (Kaggle renamed them); kept for the record only.
