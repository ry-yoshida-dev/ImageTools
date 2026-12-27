from dataclasses import dataclass
from typing import override

from image_size import ImageSize

from ..placement import ImagePlacement
from ..resizer import ImageResizer
from ..size_rounding import SizeRounding


@dataclass(frozen=True, kw_only=True)
class ShortSideResizer(ImageResizer):
    """
    Gives the shorter side of every image one length and keeps the aspect ratio.

    Attributes
    ----------
    length : int
        Length of the shorter side in pixels.
    max_long_side : int | None
        Longest the other side may get: images it would exceed get this longer side instead, and a shorter side below
        ``length``. None sets no limit.
    is_enlarging : bool
        Whether images with a shorter shorter side are enlarged; otherwise they stay as they are, up to
        ``max_long_side``.
    rounding : SizeRounding
        How the other side is rounded.

    Raises
    ------
    ValueError
        If ``length`` is not positive or ``max_long_side`` is below it.
    """

    length: int
    max_long_side: int | None = None
    is_enlarging: bool = True
    rounding: SizeRounding = SizeRounding.HALF_UP

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"length must be positive. got {self.length}")
        if self.max_long_side is not None and self.max_long_side < self.length:
            raise ValueError(f"max_long_side must not be below length. got {self.max_long_side} < {self.length}")

    @override
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        side: int = min(image_size.width, image_size.height)
        length: int = self.length if self.is_enlarging else min(side, self.length)
        size: ImageSize = self.rounding.with_side(image_size, side, length)
        if self.max_long_side is not None and max(size.width, size.height) > self.max_long_side:
            size = self.rounding.with_side(image_size, max(image_size.width, image_size.height), self.max_long_side)
        return ImagePlacement.of_sizes(image_size, size)
