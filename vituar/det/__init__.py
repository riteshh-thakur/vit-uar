"""ViT-UAR for MMDetection: registers the ViTUAR backbone and the BARIS-style mask head / RoI head."""
from .backbone import ViTUAR  # noqa: F401
from . import heads  # noqa: F401
