# v12 (Kaggle submission `v12_submit`, public 0.44026, 22 Nov)
v11 + new main trees (lr 0.05, min 500 per leaf, bagging 0.8, t0 1062 / t1 868 trees, train + validation; notebooks `33_train_v12_t0/t1`)
+ batched 4-thread prediction. Locked check of the new trees: +0.0016 [-0.0002, +0.0032]. Rehearsal 15.1 min, no switch.
Kaggle dataset `iml-final-v12` = the 8 model files here (not the logs or this README). Same files as `25nov_package/`.
