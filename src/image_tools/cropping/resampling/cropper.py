from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from array_type import FloatArray, UInt8Array
from image_container import ArrayImageContainer, ChannelOrder, HighBitDepth, ImageBatch, ImageInput, ImageSizes

from ...size import ImageSize
from .options import CropAlignment, SamplingLibrary
from .regions import CropRegions
from .samplers import OpenCvSampler, TorchSampler

type LoadedImages = ImageBatch | list[UInt8Array]
"""Images ready to be cropped: a batch on a device, or RGB arrays of shape (H, W, 3) on the host."""


@dataclass(frozen=True, kw_only=True)
class ResamplingCropper:
    """
    Cuts regions out of images and brings them to one size in the same step, with bilinear interpolation.

    ``load`` puts images where ``library`` crops them: ``OPENCV`` crops on the host and uploads only the crops,
    ``TORCH`` uploads the images and crops on the device. An ``ImageBatch`` is always cropped on its device.

    Attributes
    ----------
    size : ImageSize
        Size of the crops.
    alignment : CropAlignment
        How crop pixels align with the regions.
    library : SamplingLibrary
        Library cropping the images given to ``load``.
    fill_value : float
        Value of crop pixels outside the image.
    """

    size: ImageSize
    alignment: CropAlignment = CropAlignment.STANDARD
    library: SamplingLibrary = SamplingLibrary.TORCH
    fill_value: float = 0.0

    def load(self, images: Sequence[ImageInput], device: torch.device) -> LoadedImages:
        """
        Convert images to 8-bit RGB where ``library`` crops them.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images of any 8-bit mode, transparent ones composited over white, or image containers of any channel
            order.
        device : torch.device
            Device the crops are needed on.

        Returns
        -------
        LoadedImages
            An ``ImageBatch`` on ``device`` for ``TORCH``, host arrays for ``OPENCV``.

        Raises
        ------
        ValueError
            If a PIL image has a high bit depth, which nobody told how to scale to 8 bits.
        """
        match self.library:
            case SamplingLibrary.TORCH:
                return ImageBatch.from_inputs(images, device=device, high_bit_depth=HighBitDepth.RAISE)
            case SamplingLibrary.OPENCV:
                return [
                    ArrayImageContainer.from_input(
                        image, channel_order=ChannelOrder.RGB, high_bit_depth=HighBitDepth.RAISE
                    ).value
                    for image in images
                ]

    @staticmethod
    def host_sizes(images: LoadedImages) -> ImageSizes:
        """
        Sizes of the images on the host.

        Parameters
        ----------
        images : LoadedImages
            The images.

        Returns
        -------
        ImageSizes
            (width, height) of each image, shape (B, 2).
        """
        if isinstance(images, ImageBatch):
            return images.sizes
        return np.array([(image.shape[1], image.shape[0]) for image in images], dtype=np.int64).reshape(-1, 2)

    @staticmethod
    def region_sizes(images: LoadedImages) -> torch.Tensor:
        """
        Sizes of the images on the device their regions are needed on: that of a batch, the CPU for host arrays.

        Parameters
        ----------
        images : LoadedImages
            The images.

        Returns
        -------
        torch.Tensor
            ``int64`` (width, height) of each image, shape (B, 2).
        """
        if isinstance(images, ImageBatch):
            return images.device_sizes
        return torch.as_tensor(ResamplingCropper.host_sizes(images))

    @staticmethod
    def channel_order(images: LoadedImages) -> ChannelOrder:
        """
        Channel order of the images, which their crops keep.

        Parameters
        ----------
        images : LoadedImages
            The images.

        Returns
        -------
        ChannelOrder
            That of a batch, RGB for host arrays.
        """
        return images.channel_order if isinstance(images, ImageBatch) else ChannelOrder.RGB

    def crop(
        self, images: LoadedImages, regions: CropRegions, image_indices: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Make one crop per region, from the image its index names.

        Parameters
        ----------
        images : LoadedImages
            The images.
        regions : CropRegions
            Regions, on the device of :meth:`region_sizes`.
        image_indices : torch.Tensor
            ``int64`` image of each region, shape (N,), on the device of the regions.
        device : torch.device
            Device the crops of host arrays are copied to; those of a batch stay on its device.

        Returns
        -------
        torch.Tensor
            ``float32`` crops of shape (N, 3, height, width) with whole values from 0 to 255.

        Raises
        ------
        IndexError
            If an image index is negative or not below the number of images. Only indices on the CPU are checked, so
            that the host never waits for a device.
        """
        if image_indices.device.type == "cpu" and bool(((image_indices < 0) | (image_indices >= len(images))).any()):
            raise IndexError(f"image_indices must be from 0 to {len(images) - 1}. got {image_indices.numpy()}")
        if isinstance(images, ImageBatch):
            to_image: torch.Tensor = regions.crop_to_image(self.size, self.alignment)
            return TorchSampler.sample(images, image_indices, to_image, self.size, self.fill_value)
        to_crop: FloatArray = regions.image_to_crop(self.size, self.alignment).double().numpy()
        crops: UInt8Array = OpenCvSampler.sample(images, image_indices.numpy(), to_crop, self.size, self.fill_value)
        return ImageBatch.from_tensor(torch.as_tensor(crops).permute(0, 3, 1, 2), device=device).pixels.float()
