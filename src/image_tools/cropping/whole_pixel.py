import numpy as np
import torch
from array_type import Float64Array, Int64Array
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ImageBatch


class WholePixelCropper:
    """
    Cuts boxes out of images as they are, without resizing: for models whose own preprocessing resizes the crops.

    A crop holds every pixel its box touches inside the image, and at least one pixel, the nearest, for a box that is
    empty or outside the image, so every box keeps its row.
    """

    @staticmethod
    def crop(images: ImageBatch, boxes: Boxes2D[torch.Tensor], image_indices: torch.Tensor) -> list[torch.Tensor]:
        """
        Cut out every box. The host waits for the device once, for the corners of all boxes.

        Parameters
        ----------
        images : ImageBatch
            Images of any sizes.
        boxes : Boxes2D[torch.Tensor]
            Boxes of any format in image pixels, shape (N, 4), on any device.
        image_indices : torch.Tensor
            ``int64`` image of each box, shape (N,), on the device of the boxes.

        Returns
        -------
        list[torch.Tensor]
            ``uint8`` view of shape (3, h, w) into the images for each box, in the channel order of the images.

        Raises
        ------
        ValueError
            If ``boxes`` does not have shape (N, 4) or ``image_indices`` shape (N,), or a coordinate is not a number.
        IndexError
            If an image index is negative or not below the number of images.
        """
        if boxes.value.ndim != 2 or image_indices.shape != boxes.value.shape[:1]:
            raise ValueError(
                "boxes must have shape (N, 4) and image_indices (N,). "
                + f"got {tuple(boxes.value.shape)} and {tuple(image_indices.shape)}"
            )
        corners: torch.Tensor = boxes.to_format(Box2DFormat.XYXY)
        # At least float32: half precision does not hold every image index.
        corners = corners.to(torch.promote_types(corners.dtype, torch.float32))
        table: Float64Array = torch.cat((image_indices.unsqueeze(1).to(corners), corners), dim=1).cpu().double().numpy()
        indices: Int64Array = table[:, 0].astype(np.int64)
        image_count: int = len(images.sizes)
        if np.any((indices < 0) | (indices >= image_count)):
            raise IndexError(
                f"image_indices must be from 0 to {image_count - 1}. got {indices.min()} to {indices.max()}"
            )
        bounds: Float64Array = table[:, 1:]
        if np.isnan(bounds).any():
            raise ValueError(f"boxes must be numbers. got nan in rows {np.flatnonzero(np.isnan(bounds).any(axis=1))}")
        # Clipped before the conversion to integers, which infinite and huge coordinates do not have.
        sizes: Int64Array = images.sizes[indices]
        starts: Int64Array = np.clip(np.floor(bounds[:, :2]), 0, sizes - 1).astype(np.int64)
        ends: Int64Array = np.clip(np.ceil(bounds[:, 2:]), starts + 1, sizes).astype(np.int64)
        return [
            images.pixels[index, :, top:bottom, left:right]
            for index, (left, top), (right, bottom) in zip(
                indices.tolist(), starts.tolist(), ends.tolist(), strict=True
            )
        ]
