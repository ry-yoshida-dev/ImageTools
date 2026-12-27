from dataclasses import dataclass
from typing import override

import numpy as np
import torch
from array_type import NumericArray
from image_size import ImageSize

from ..content_position import ContentPosition
from ..placement import ImagePlacement
from ..resizer import ImageResizer
from ..size_rounding import SizeRounding


@dataclass(frozen=True, kw_only=True)
class PaddedResizer(ImageResizer):
    """
    Brings every image to one size with its aspect ratio kept: scaled until it fits, with a border on the rest.

    Attributes
    ----------
    size : ImageSize
        Size of every result, border included.
    border_value : float
        Value of the border in every channel, a whole number for images of integers.
    position : ContentPosition
        Where the image lies in the result.
    rounding : SizeRounding
        How the sides of the scaled image are rounded.
    is_rounding_compensated : bool
        Whether the scales of ``placement`` are the ratios of the rounded sides, which differ a little between x and y
        and map coordinates exactly; otherwise both are the scale from before the rounding, as some networks were
        evaluated with.
    """

    size: ImageSize
    border_value: float = 0.0
    position: ContentPosition = ContentPosition.CENTER
    rounding: SizeRounding = SizeRounding.HALF_UP
    is_rounding_compensated: bool = True

    @override
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        scale: float = min(self.size.width / image_size.width, self.size.height / image_size.height)
        content: ImageSize = ImageSize(
            width=self.rounding.round(image_size.width * scale), height=self.rounding.round(image_size.height * scale)
        )
        return ImagePlacement(
            size=content,
            scale_x=content.width / image_size.width if self.is_rounding_compensated else scale,
            scale_y=content.height / image_size.height if self.is_rounding_compensated else scale,
            left=self.position.offset(self.size.width - content.width),
            top=self.position.offset(self.size.height - content.height),
        )

    @override
    def _resize_array(self, image: NumericArray) -> NumericArray:
        content: NumericArray = super()._resize_array(image)
        if np.issubdtype(image.dtype, np.integer):
            limits: np.iinfo[np.integer] = np.iinfo(image.dtype.name)
            self._check_border(int(limits.min), int(limits.max))
        framed: NumericArray = np.full(
            (self.size.height, self.size.width, *image.shape[2:]), self.border_value, dtype=image.dtype
        )
        framed[self._content_slices(ImageSize(width=image.shape[1], height=image.shape[0]))] = content
        return framed

    @override
    def _resize_tensor(self, image: torch.Tensor) -> torch.Tensor:
        content: torch.Tensor = super()._resize_tensor(image)
        if not image.is_floating_point():
            limits: torch.iinfo = torch.iinfo(image.dtype)
            self._check_border(limits.min, limits.max)
        framed: torch.Tensor = image.new_full((*image.shape[:-2], self.size.height, self.size.width), self.border_value)
        rows, columns = self._content_slices(ImageSize(width=image.shape[-1], height=image.shape[-2]))
        framed[..., rows, columns] = content
        return framed

    def _content_slices(self, image_size: ImageSize) -> tuple[slice, slice]:
        place: ImagePlacement = self.placement(image_size)
        return (
            slice(place.top, place.top + place.size.height),
            slice(place.left, place.left + place.size.width),
        )

    def _check_border(self, lowest: int, highest: int) -> None:
        if not float(self.border_value).is_integer() or not lowest <= self.border_value <= highest:
            raise ValueError(f"border_value must be a whole number from {lowest} to {highest}. got {self.border_value}")
