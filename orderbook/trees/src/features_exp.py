"""Names used by the experiment notebook (04_experiments). All the feature code now lives in features.py;
this file only re-exports it with "build everything" defaults, so experiments can test any group."""
from features import (RAW_COLS, N_RAW, ALL_GROUPS, V1_GROUPS, GROUPS, EMA_SPANS, LONG_SPAN, VOL_SPANS,
                      group_names, feature_names, group_columns, build_vectorized as _build, OnlineFeatures,
                      KEEP_IDX, V4_GROUPS, EVERY_GROUP, group_names)


def build_vectorized(X, groups=ALL_GROUPS):
    return _build(X, groups)


class OnlineFeaturesExp(OnlineFeatures):
    def __init__(self, groups=ALL_GROUPS):
        super().__init__(groups)
