from importlib import import_module
from typing import TYPE_CHECKING

from .size import ImageSize

if TYPE_CHECKING:
    from .channels import ChannelConverter
    from .cropping import (
        CropAlignment,
        CropRegions,
        LoadedImages,
        OpenCvSampler,
        ResamplingCropper,
        SamplingLibrary,
        TorchSampler,
        WholePixelCropper,
    )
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

# Imported on first access, so that ``ImageSize`` loads neither PyTorch nor OpenCV.
_LAZY_MODULES: dict[str, str] = {
    "ChannelConverter": ".channels",
    "ContentPosition": ".resizing",
    "CropAlignment": ".cropping",
    "CropRegions": ".cropping",
    "FixedScaleResizer": ".resizing",
    "FixedSizeResizer": ".resizing",
    "ImagePlacement": ".resizing",
    "ImageResizer": ".resizing",
    "Interpolation": ".resizing",
    "LoadedImages": ".cropping",
    "LongSideResizer": ".resizing",
    "OpenCvSampler": ".cropping",
    "PaddedResizer": ".resizing",
    "ResamplingCropper": ".cropping",
    "SamplingLibrary": ".cropping",
    "ShortSideResizer": ".resizing",
    "SizeRounding": ".resizing",
    "TorchSampler": ".cropping",
    "WholePixelCropper": ".cropping",
}

__all__ = [
    "ChannelConverter",
    "ContentPosition",
    "CropAlignment",
    "CropRegions",
    "FixedScaleResizer",
    "FixedSizeResizer",
    "ImagePlacement",
    "ImageResizer",
    "ImageSize",
    "Interpolation",
    "LoadedImages",
    "LongSideResizer",
    "OpenCvSampler",
    "PaddedResizer",
    "ResamplingCropper",
    "SamplingLibrary",
    "ShortSideResizer",
    "SizeRounding",
    "TorchSampler",
    "WholePixelCropper",
]


def __getattr__(name: str) -> object:
    """Import everything but ``ImageSize`` on first use."""
    module_name: str | None = _LAZY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value: object = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
