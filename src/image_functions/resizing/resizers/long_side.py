from dataclasses import dataclass
from typing import override

from image_size import ImageSize

from ..placement import ImagePlacement
from ..resizer import ImageResizer
from ..size_rounding import SizeRounding


@dataclass(frozen=True, kw_only=True)
class LongSideResizer(ImageResizer):
    """
    Gives the longer side of every image one length and keeps the aspect ratio.

    Attributes
    ----------
    length : int
        Length of the longer side in pixels.
    is_enlarging : bool
        Whether images with a shorter longer side are enlarged; otherwise they stay as they are.
    rounding : SizeRounding
        How the other side is rounded.

    Raises
    ------
    ValueError
        If ``length`` is not positive.
    """

    length: int
    is_enlarging: bool = True
    rounding: SizeRounding = SizeRounding.HALF_UP

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"length must be positive. got {self.length}")

    @override
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        side: int = max(image_size.width, image_size.height)
        if side < self.length and not self.is_enlarging:
            return ImagePlacement.of_sizes(image_size, image_size)
        return ImagePlacement.of_sizes(image_size, self.rounding.with_side(image_size, side, self.length))
