from enum import StrEnum
from typing import overload

import cv2
import numpy as np
import torch
from array_type import NumericArray
from image_size import ImageSize


class Interpolation(StrEnum):
    """
    How the pixels of a resized image are computed: by OpenCV for arrays, by PyTorch on their device for tensors.

    Attributes
    ----------
    NEAREST : str
        The nearest pixel, for masks and label maps, whose values must not be mixed.
    BILINEAR : str
        Between the 2 x 2 nearest pixels, without antialiasing.
    BICUBIC : str
        Between the 4 x 4 nearest pixels, without antialiasing.
    AREA : str
        The mean of the pixels a new one covers, for shrinking without moiré. Where a new pixel covers fractions of
        pixels, OpenCV weights them and PyTorch counts them whole.
    """

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    AREA = "area"

    @overload
    def resample(self, image: NumericArray, size: ImageSize) -> NumericArray: ...

    @overload
    def resample(self, image: torch.Tensor, size: ImageSize) -> torch.Tensor: ...

    def resample(self, image: NumericArray | torch.Tensor, size: ImageSize) -> NumericArray | torch.Tensor:
        """
        Compute an image at another size.

        Parameters
        ----------
        image : NumericArray | torch.Tensor
            Array of shape (H, W) or (H, W, C), or tensor of shape (..., C, H, W).
        size : ImageSize
            Size of the result.

        Returns
        -------
        NumericArray | torch.Tensor
            The resized image, of the same type; integers are rounded, halves up.

        Raises
        ------
        ValueError
            If the image has another number of dimensions.
        """
        if isinstance(image, np.ndarray):
            return self._resample_array(image, size)
        return self._resample_tensor(image, size)

    def _resample_array(self, image: NumericArray, size: ImageSize) -> NumericArray:
        if image.ndim not in (2, 3):
            raise ValueError(f"an array must have shape (H, W) or (H, W, C). got {image.shape}")
        resized: NumericArray = np.asarray(
            cv2.resize(image, (size.width, size.height), interpolation=self._opencv_flag), dtype=image.dtype
        )
        # OpenCV drops the axis of a single channel.
        return resized.reshape(size.height, size.width, *image.shape[2:])

    def _resample_tensor(self, image: torch.Tensor, size: ImageSize) -> torch.Tensor:
        if image.ndim < 3:
            raise ValueError(f"a tensor must have shape (..., C, H, W). got {tuple(image.shape)}")
        is_floating: bool = image.is_floating_point()
        batch: torch.Tensor = image.reshape(-1, *image.shape[-3:])
        resized: torch.Tensor = torch.nn.functional.interpolate(
            batch if is_floating else batch.float(),
            size=(size.height, size.width),
            mode=self.value,
            align_corners=False if self in (Interpolation.BILINEAR, Interpolation.BICUBIC) else None,
        )
        if not is_floating:
            limits: torch.iinfo = torch.iinfo(image.dtype)
            resized = torch.floor(resized + 0.5).clamp(limits.min, limits.max).to(image.dtype)
        return resized.reshape(*image.shape[:-2], size.height, size.width)

    @property
    def _opencv_flag(self) -> int:
        match self:
            case Interpolation.NEAREST:
                return cv2.INTER_NEAREST
            case Interpolation.BILINEAR:
                return cv2.INTER_LINEAR
            case Interpolation.BICUBIC:
                return cv2.INTER_CUBIC
            case Interpolation.AREA:
                return cv2.INTER_AREA
