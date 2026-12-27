from dataclasses import dataclass
from typing import override

from image_size import ImageSize

from ..placement import ImagePlacement
from ..resizer import ImageResizer


@dataclass(frozen=True, kw_only=True)
class FixedSizeResizer(ImageResizer):
    """
    Stretches every image to one size, whatever its aspect ratio.

    Attributes
    ----------
    size : ImageSize
        Size of every resized image.
    """

    size: ImageSize

    @override
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        return ImagePlacement.of_sizes(image_size, self.size)
