from .vit_uwa import ViTUWA
from .vit_baseline import ViTBaseline

# UniPerceiverUWA / BEiTUWA (L-size Mask2Former configs) import a class renamed upstream (EdgeAwareModule ->
# DetailAwareModule); they are not needed for the DeiT T/S/B UperNet runs, so their import failure is tolerated.
try:
    from .uniperceiver_uwa import UniPerceiverUWA
except ImportError:
    UniPerceiverUWA = None
try:
    from .beit_uwa import BEiTUWA
except ImportError:
    BEiTUWA = None


__all__ = ['ViTBaseline', 'ViTUWA', 'UniPerceiverUWA', 'BEiTUWA']
