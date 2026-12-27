from importlib import import_module
from typing import TYPE_CHECKING

from .size import ImageSize

if TYPE_CHECKING:
    from .resizing import (
        ContentPosition,
        FixedScaleResizer,
        FixedSizeResizer,
        ImagePlacement,
        ImageResizer,
        Interpolation,
        LongSideResizer,
        PaddedResizer,
        ShortSideResizer,
        SizeRounding,
    )

__all__ = [
    "ContentPosition",
    "FixedScaleResizer",
    "FixedSizeResizer",
    "ImagePlacement",
    "ImageResizer",
    "ImageSize",
    "Interpolation",
    "LongSideResizer",
    "PaddedResizer",
    "ShortSideResizer",
    "SizeRounding",
]


def __getattr__(name: str) -> object:
    """Import the resizers on first use, so that ``ImageSize`` does not load PyTorch and OpenCV."""
    if name in __all__:
        value: object = getattr(import_module(".resizing", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
