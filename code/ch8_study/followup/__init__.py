"""E4 contextual reuse and fixed-controller E5A producer transfer."""

import os

# These official backbones use PyTorch; unrelated TF/Flax stacks stay unloaded.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

__version__ = "1.0.0"
