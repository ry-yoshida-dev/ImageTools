import numpy as np
from array_type import NumericArray
from PIL import Image

from .interpolation import Interpolation


class PILPixels:
    """
    The pixels of PIL images as arrays, and back, so PIL images are resized like arrays instead of by Pillow, whose
    filters differ.
    """

    _MODES: frozenset[str] = frozenset({"L", "LA", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV", "I;16", "F"})
    _PALETTE_MODE: str = "P"

    @classmethod
    def read(cls, image: Image.Image, interpolation: Interpolation) -> NumericArray:
        """
        Copy the pixels of an image.

        Parameters
        ----------
        image : Image.Image
            Image to read.
        interpolation : Interpolation
            How new pixels will be computed from them.

        Returns
        -------
        NumericArray
            Array of shape (H, W) or (H, W, C); the palette indices of a palette image.

        Raises
        ------
        ValueError
            If pixels of the mode of the image cannot be interpolated. Those of a palette image can only be with
            ``Interpolation.NEAREST``.
        """
        is_palette_kept: bool = image.mode == cls._PALETTE_MODE and interpolation is Interpolation.NEAREST
        if image.mode not in cls._MODES and not is_palette_kept:
            raise ValueError(
                f"images of mode {image.mode} cannot be resized with {interpolation.value} interpolation. "
                + "convert the image first, e.g. with PILImageContainer.from_pil"
            )
        return np.array(image)

    @classmethod
    def write(cls, pixels: NumericArray, source: Image.Image) -> Image.Image:
        """
        Make an image of pixels.

        Parameters
        ----------
        pixels : NumericArray
            Array of shape (H, W) or (H, W, C), with the channels and type ``read`` gave for ``source``.
        source : Image.Image
            Image whose mode, palette and transparent color the new one gets.

        Returns
        -------
        Image.Image
            The new image.
        """
        image: Image.Image = Image.frombytes(source.mode, (pixels.shape[1], pixels.shape[0]), pixels.tobytes())
        palette: list[int] | None = source.getpalette()
        if palette is not None:
            image.putpalette(palette)
        if "transparency" in source.info:
            image.info["transparency"] = source.info["transparency"]
        return image
