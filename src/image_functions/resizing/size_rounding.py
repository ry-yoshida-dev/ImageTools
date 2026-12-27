from enum import StrEnum

from image_size import ImageSize


class SizeRounding(StrEnum):
    """
    How the side of a resized image becomes a whole number of pixels.

    Attributes
    ----------
    CUT_OFF : str
        The fraction is cut off: 22.8 becomes 22.
    HALF_UP : str
        To the nearest number, halves up: 22.5 becomes 23.
    """

    CUT_OFF = "cut_off"
    HALF_UP = "half_up"

    def round(self, side: float) -> int:
        """
        Round the side of an image.

        Parameters
        ----------
        side : float
            Positive number of pixels.

        Returns
        -------
        int
            Whole number of pixels, at least 1.
        """
        match self:
            case SizeRounding.CUT_OFF:
                return max(1, int(side))
            case SizeRounding.HALF_UP:
                return max(1, int(side + 0.5))

    def with_side(self, image_size: ImageSize, side: int, length: int) -> ImageSize:
        """
        Scale a size until one of its sides has a length, which that side gets exactly.

        Parameters
        ----------
        image_size : ImageSize
            Size to scale.
        side : int
            Width or height of ``image_size``.
        length : int
            Length that side gets.

        Returns
        -------
        ImageSize
            Size with the same aspect ratio, up to the rounding.
        """
        return ImageSize(
            width=self.round(image_size.width * length / side), height=self.round(image_size.height * length / side)
        )
