import torch
from image_container import ImageBatch

from ....size import ImageSize


class TorchSampler:
    """
    Computes the pixels of crops on the device of the images, all crops of all images in one call.

    Each crop pixel blends the four image pixels around its source position, read straight from the ``uint8`` images, so
    neither the number nor the size of the images costs memory or precision. A neighbor outside its own image, padding
    included, counts as ``fill_value``.

    Crop pixel ``(x', y')`` is sampled at image pixel ``A @ (x', y', 1)``, where integer coordinates are pixel centers.
    This equals ``cv2.warpAffine`` with ``INTER_LINEAR`` and a constant border, up to OpenCV's 1/32-pixel quantization
    of source positions.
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
        matrices: torch.Tensor = crop_to_image.to(device=device, dtype=torch.float32)[..., None, None]
        xs: torch.Tensor = torch.arange(size.width, dtype=torch.float32, device=device)
        ys: torch.Tensor = torch.arange(size.height, dtype=torch.float32, device=device)[:, None]
        source: torch.Tensor = matrices[:, :, 0] * xs + matrices[:, :, 1] * ys + matrices[:, :, 2]
        last: torch.Tensor = images.device_sizes[image_indices].to(torch.float32)[..., None, None] - 1.0
        near: torch.Tensor = source.floor()
        far: torch.Tensor = near + 1.0
        # Neighbors outside the image have no weight, so that only the fill value remains, and look up any pixel of it.
        near_weights: torch.Tensor = torch.where((near >= 0.0) & (near <= last), far - source, 0.0)
        far_weights: torch.Tensor = torch.where((far >= 0.0) & (far <= last), source - near, 0.0)
        # Pixels are looked up by their position in memory, in 32 bits where those reach, which is the fastest way.
        slot_height, slot_width = images.pixels.shape[2:]
        pixels: torch.Tensor = images.pixels.reshape(-1)
        position_type: torch.dtype = torch.int32 if pixels.numel() <= torch.iinfo(torch.int32).max else torch.int64
        near_x, near_y = TorchSampler._inside(near, last).to(position_type)[:, :, None].unbind(dim=1)
        far_x, far_y = TorchSampler._inside(far, last).to(position_type)[:, :, None].unbind(dim=1)
        channels: torch.Tensor = torch.arange(3, dtype=position_type, device=device)[:, None, None]
        slots: torch.Tensor = image_indices.to(position_type)[:, None, None, None] * 3 + channels
        crops: torch.Tensor = torch.full(
            (count, 3, size.height, size.width), fill_value, dtype=torch.float32, device=device
        )
        for y, weight_y in ((near_y, near_weights[:, 1:]), (far_y, far_weights[:, 1:])):
            rows: torch.Tensor = (slots * slot_height + y) * slot_width
            for x, weight_x in ((near_x, near_weights[:, :1]), (far_x, far_weights[:, :1])):
                values: torch.Tensor = pixels.index_select(0, (rows + x).reshape(-1)).view(crops.shape)
                crops.addcmul_(values.to(torch.float32) - fill_value, weight_x * weight_y)
        return crops.round_().clamp_(0.0, 255.0)

    @staticmethod
    def _inside(positions: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        # Positions that are not a number, which no limit changes, become the first one.
        return positions.clamp(min=0.0).minimum(last).nan_to_num(nan=0.0)
