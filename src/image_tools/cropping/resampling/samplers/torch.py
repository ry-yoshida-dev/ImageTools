import torch
import torch.nn.functional as functional
from image_container import ImageBatch

from ....size import ImageSize


class TorchSampler:
    """
    Computes the pixels of crops on the device of the images, all crops of all images in one call.

    The images are placed in one zero canvas, each followed by a zero row and column, and the canvas is viewed as a
    single tall image, so one call samples crops of any number of images of any sizes; samples a full pixel or more
    outside their own image are masked, which reproduces a constant border exactly.

    Crop pixel ``(x', y')`` is sampled at image pixel ``A @ (x', y', 1)`` with OpenCV's convention that integer
    coordinates are pixel centers, which ``align_corners=False`` expresses as ``(2 x + 1) / W - 1``. Bilinear
    interpolation with a zero border then equals ``cv2.warpAffine`` with ``INTER_LINEAR`` and a constant border, up to
    OpenCV's 1/32-pixel quantization of source positions; pixels outside the image take ``fill_value``, since sampling
    ``image - fill_value`` with a zero border and adding it back is the same as a constant border of that value.
    """

    @staticmethod
    def sample(
        images: ImageBatch,
        image_indices: torch.Tensor,
        crop_to_image: torch.Tensor,
        size: ImageSize,
        fill_value: float = 0.0,
    ) -> torch.Tensor:
        """
        Sample one crop per affine map, each from the image its index names.

        Parameters
        ----------
        images : ImageBatch
            Images of any sizes on one device.
        image_indices : torch.Tensor
            ``int64`` image of each crop, shape (M,), on the device of the images.
        crop_to_image : torch.Tensor
            Maps from crop to image pixels, shape (M, 2, 3).
        size : ImageSize
            Size of the crops.
        fill_value : float
            Value of crop pixels outside the image.

        Returns
        -------
        torch.Tensor
            ``float32`` crops of shape (M, 3, height, width), rounded to integers as OpenCV rounds its
            8-bit output, in the channel order of the images.
        """
        device: torch.device = images.device
        count: int = int(crop_to_image.shape[0])
        if count == 0:
            return torch.empty((0, 3, size.height, size.width), dtype=torch.float32, device=device)
        canvas: torch.Tensor = TorchSampler._canvas(images, fill_value)
        image_count, _, slot_height, slot_width = canvas.shape
        tall: torch.Tensor = canvas.permute(1, 0, 2, 3).reshape(1, 3, image_count * slot_height, slot_width)
        matrices: torch.Tensor = crop_to_image.to(device=device, dtype=torch.float32)
        xs: torch.Tensor = torch.arange(size.width, dtype=torch.float32, device=device)
        ys: torch.Tensor = torch.arange(size.height, dtype=torch.float32, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        points: torch.Tensor = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1)
        source: torch.Tensor = torch.einsum("mij,hwj->mhwi", matrices, points)
        own_sizes: torch.Tensor = images.device_sizes[image_indices].to(torch.float32)[:, None, None, :]
        is_inside: torch.Tensor = ((source > -1.0) & (source < own_sizes)).all(dim=-1)
        row_offsets: torch.Tensor = (image_indices.to(torch.float32) * slot_height)[:, None, None]
        tall_x: torch.Tensor = (2.0 * source[..., 0] + 1.0) / slot_width - 1.0
        tall_y: torch.Tensor = (2.0 * (source[..., 1] + row_offsets) + 1.0) / (image_count * slot_height) - 1.0
        grid: torch.Tensor = torch.stack((tall_x, tall_y), dim=-1).reshape(1, count * size.height, size.width, 2)
        sampled: torch.Tensor = functional.grid_sample(
            tall, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        crops: torch.Tensor = sampled.reshape(3, count, size.height, size.width).permute(1, 0, 2, 3)
        crops = torch.where(is_inside[:, None], crops, 0.0) + fill_value
        return torch.round(crops).clamp(0.0, 255.0).contiguous()

    @staticmethod
    def _canvas(images: ImageBatch, fill_value: float) -> torch.Tensor:
        values: torch.Tensor = images.pixels.float() - fill_value
        if images.is_padded:
            values = torch.where(images.valid_mask()[:, None], values, 0.0)
        return functional.pad(values, (0, 1, 0, 1))
