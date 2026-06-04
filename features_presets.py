"""Competition feature entry: columns + builders (backed by ``feature_2``).

Choose a feature **preset** before other imports take effect:

- **Environment:** ``FEATURE_PRESET=doc_suggested``
- **CLI:** baselines call ``apply_feature_preset_from_argv()`` first; then use
  ``python baseline_mlp.py --feature-preset plus_index ...``

Presets: ``from feature_2 import list_feature_presets`` (or ``FEATURE_PRESETS``).
"""
from __future__ import annotations

import os

from feature_2 import (
    DEFAULT_FEATURE_PRESET,
    TARGET_COLUMN,
    FORWARD_HORIZON,
    build_features,
    feature_columns_for_preset,
    list_feature_presets,
    prediction_frame,
    training_frame,
)

_preset = os.environ.get("FEATURE_PRESET", DEFAULT_FEATURE_PRESET).strip().lower()
FEATURE_COLUMNS = feature_columns_for_preset(_preset)

__all__ = [
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "FORWARD_HORIZON",
    "build_features",
    "training_frame",
    "prediction_frame",
    "feature_columns_for_preset",
    "list_feature_presets",
]
