"""
Nicholai feature experiment entrypoint.

Until this file defines its own panel builders, it delegates to ``features_1``
so ``--features-module features_1_nicholai`` works in a fresh clone.
Replace with Nicholai-specific FEATURE_COLUMNS and feature code when ready.
"""

from features_1 import *  # noqa: F403
