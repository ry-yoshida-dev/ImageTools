from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np
import torch
from array_type import NumericArray
from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    ImageBatch,
    ImageContainerType,
    ImageInput,
    PILImageContainer,
    TensorImageContainer,
)
from image_size import ImageSize
from PIL import Image

from .interpolation import Interpolation
from .pil_pixels import PILPixels
from .placement import ImagePlacement


@dataclass(frozen=True, kw_only=True)
class ImageResizer(ABC):
    """
    Resizes images by one rule, which subclasses define by the size an image gets.

    Images are PIL images, the containers of ``image_container``, arrays of shape (H, W) or (H, W, C), or tensors of
    shape (..., C, H, W).

    Attributes
    ----------
    interpolation : Interpolation
        How the pixels are computed.
    """

    interpolation: Interpolation = Interpolation.BILINEAR

    @abstractmethod
    def placement(self, image_size: ImageSize) -> ImagePlacement:
        """
        Tell what resizing does to an image of a size, without resizing one.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.

        Returns
        -------
        ImagePlacement
            Size it gets, and how to map coordinates.
        """

    @overload
    def resize(self, image: Image.Image) -> Image.Image: ...

    @overload
    def resize(self, image: PILImageContainer) -> PILImageContainer: ...

    @overload
    def resize(self, image: ArrayImageContainer) -> ArrayImageContainer: ...

    @overload
    def resize(self, image: TensorImageContainer) -> TensorImageContainer: ...

    @overload
    def resize(self, image: NumericArray) -> NumericArray: ...

    @overload
    def resize(self, image: torch.Tensor) -> torch.Tensor: ...

    def resize(
        self, image: Image.Image | ImageContainerType | NumericArray | torch.Tensor
    ) -> Image.Image | ImageContainerType | NumericArray | torch.Tensor:
        """
        Resize an image.

        Parameters
        ----------
        image : Image.Image | ImageContainerType | NumericArray | torch.Tensor
            Image of any of the types above.

        Returns
        -------
        Image.Image | ImageContainerType | NumericArray | torch.Tensor
            The resized image, of the type of ``image``: a PIL image keeps its mode, a container its channel order and a
            tensor its device. Arrays and tensors may be ``image`` itself when nothing changes.

        Raises
        ------
        ValueError
            If an array or tensor has another number of dimensions, or a PIL image a mode that cannot be interpolated.
        """
        if isinstance(image, Image.Image):
            return PILPixels.write(self._resize_array(PILPixels.read(image, self.interpolation)), image)
        if isinstance(image, PILImageContainer):
            return PILImageContainer(value=self.resize(image.value), channel_order=image.channel_order)
        if isinstance(image, ArrayImageContainer):
            resized: NumericArray = self._resize_array(image.value)
            return ArrayImageContainer(value=resized.astype(np.uint8, copy=False), channel_order=image.channel_order)
        if isinstance(image, TensorImageContainer):
            return TensorImageContainer(value=self._resize_tensor(image.value), channel_order=image.channel_order)
        if isinstance(image, torch.Tensor):
            return self._resize_tensor(image)
        return self._resize_array(image)

    def resize_batch(
        self,
        images: Sequence[ImageInput] | Sequence[torch.Tensor],
        *,
        channel_order: ChannelOrder = ChannelOrder.RGB,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        Resize images of any sizes into one batch, for resizers that give all of them one size.

        Parameters
        ----------
        images : Sequence[ImageInput] | Sequence[torch.Tensor]
            PIL images of any mode and containers of any channel order, which are converted to ``channel_order``, or
            ``uint8`` tensors of shape (3, H, W), which are taken to have it.
        channel_order : ChannelOrder
            Order of the three channels of the batch.
        device : torch.device | None
            Device to resize on, which images elsewhere are copied to first; None takes that of the first image.

        Returns
        -------
        torch.Tensor
            ``uint8`` batch of shape (B, 3, H, W) on ``device``.

        Raises
        ------
        ValueError
            If there are no images, one cannot be converted, or the resized images differ in size.
        """
        if not images:
            raise ValueError("images must hold at least one image.")
        resized: list[torch.Tensor] = []
        for image in images:
            # A batch of one is not padded: it only converts the image and brings it to the device.
            single: ImageBatch = (
                ImageBatch.from_tensors([image], channel_order=channel_order, device=device)
                if isinstance(image, torch.Tensor)
                else ImageBatch.from_inputs([image], channel_order=channel_order, device=device)
            )
            device = single.device
            resized.append(self._resize_tensor(single.pixels[0]))
        shapes: set[tuple[int, ...]] = {tuple(image.shape) for image in resized}
        if len(shapes) > 1:
            raise ValueError(f"the resized images must have one size. got shapes {sorted(shapes)}")
        return torch.stack(resized)

    def _resize_array(self, image: NumericArray) -> NumericArray:
        if image.ndim not in (2, 3):
            raise ValueError(f"an array must have shape (H, W) or (H, W, C). got {image.shape}")
        image_size: ImageSize = ImageSize(width=image.shape[1], height=image.shape[0])
        size: ImageSize = self.placement(image_size).size
        return image if size == image_size else self.interpolation.resample(image, size)

    def _resize_tensor(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim < 3:
            raise ValueError(f"a tensor must have shape (..., C, H, W). got {tuple(image.shape)}")
        image_size: ImageSize = ImageSize(width=image.shape[-1], height=image.shape[-2])
        size: ImageSize = self.placement(image_size).size
        return image if size == image_size else self.interpolation.resample(image, size)
