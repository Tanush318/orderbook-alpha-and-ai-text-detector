# v13 (Kaggle submission `v13_submit`, 22 Nov)
v12 with learning rate 0.03 main trees (t0 1319, t1 1337 trees; train + validation; notebooks `34_train_v13_t0/t1`); MLP, Ridge,
memory, blend weights and governor = v12. Locked check (train-only trees): +0.0012 [-0.0003, +0.0026] over v12's trees;
blend weights confirmed by 5-fold CV. Local dry run 37 s / 24 sequences (v12 29 s).
Kaggle dataset `iml-final-v13` = the 8 model files here (not the logs or this README).
