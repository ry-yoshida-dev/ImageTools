from dataclasses import dataclass

from image_size import ImageSize


@dataclass(frozen=True, kw_only=True)
class ImagePlacement:
    """
    Where an image lies in its resized version, to map coordinates between the two.

    A point (x, y) of the image is at ``(x * scale_x + left, y * scale_y + top)``, measured from pixel edges.

    Attributes
    ----------
    size : ImageSize
        Size the image was resized to, without any border.
    scale_x : float
        Resized pixels per image pixel along x.
    scale_y : float
        Resized pixels per image pixel along y.
    left : int
        Width of the border on the left in pixels.
    top : int
        Height of the border above in pixels.
    """

    size: ImageSize
    scale_x: float
    scale_y: float
    left: int = 0
    top: int = 0

    @classmethod
    def of_sizes(cls, image_size: ImageSize, resized_size: ImageSize) -> "ImagePlacement":
        """
        Place an image that fills its resized version.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.
        resized_size : ImageSize
            Size it was resized to.

        Returns
        -------
        ImagePlacement
            Placement whose scales are the ratios of the two sizes.
        """
        return cls(
            size=resized_size,
            scale_x=resized_size.width / image_size.width,
            scale_y=resized_size.height / image_size.height,
        )
