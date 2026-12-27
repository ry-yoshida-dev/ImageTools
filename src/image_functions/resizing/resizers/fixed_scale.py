import math
from dataclasses import dataclass
from typing import override

from image_size import ImageSize

from ..placement import ImagePlacement
from ..resizer import ImageResizer
from ..size_rounding import SizeRounding


@dataclass(frozen=True, kw_only=True)
class FixedScaleResizer(ImageResizer):
    """
    Enlarges or shrinks every image by the same factor.

    Attributes
    ----------
    scale : float
        Factor of both sides: 0.5 halves them.
    rounding : SizeRounding
        How the new sides are rounded.

    Raises
    ------
    ValueError
        If ``scale`` is not positive and finite.
    """

    scale: float
    rounding: SizeRounding = SizeRounding.HALF_UP

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"scale must be positive and finite. got {self.scale}")

    @override
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        return ImagePlacement.of_sizes(
            image_size,
            ImageSize(
                width=self.rounding.round(image_size.width * self.scale),
                height=self.rounding.round(image_size.height * self.scale),
            ),
        )
