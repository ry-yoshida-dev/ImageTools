from __future__ import annotations

from dataclasses import dataclass

import torch
from geometry.planar import Box2DFormat, Boxes2D

from ...size import ImageSize
from .options import CropAlignment


@dataclass(frozen=True, eq=False)
class CropRegions:
    """
    Which part of an image each crop shows, and the maps of points between the two.

    A region may reach past the image. Everything is computed on the device and in the floating-point type of the
    tensors.

    Attributes
    ----------
    center : torch.Tensor
        Region centers (x, y) in image pixels, shape (N, 2).
    scale : torch.Tensor
        Region sizes (width, height) in image pixels, shape (N, 2).

    Raises
    ------
    ValueError
        If the tensors do not have shape (N, 2) or differ in shape, dtype or device.
    """

    center: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self) -> None:
        if self.center.ndim != 2 or self.center.shape[1] != 2 or self.center.shape != self.scale.shape:
            raise ValueError(f"center and scale must share a shape (N, 2). got {self.center.shape}, {self.scale.shape}")
        if self.center.dtype != self.scale.dtype or self.center.device != self.scale.device:
            raise ValueError("center and scale must share a dtype and a device.")

    @classmethod
    def from_boxes(cls, boxes: Boxes2D[torch.Tensor], size: ImageSize, padding: float = 1.0) -> CropRegions:
        """
        Regions around boxes of any format, enlarged and widened or heightened to the aspect ratio of the crops.

        This is mmpose's ``GetBBoxCenterScale`` followed by ``TopdownAffine._fix_aspect_ratio``, and transformers'
        ``box_to_center_and_scale`` without its division by ``normalize_factor`` (200), which its warp undoes: the size
        is multiplied by ``padding``, then the shorter side relative to the aspect ratio of ``size`` is extended.
        mmpose pads before fixing the aspect ratio and transformers after, which gives the same region.

        Parameters
        ----------
        boxes : Boxes2D[torch.Tensor]
            Floating-point boxes of shape (N, 4), on any device.
        size : ImageSize
            Size of the crops.
        padding : float
            Factor enlarging each box; 1 keeps it.

        Returns
        -------
        CropRegions
            One region per box, on the device and in the dtype of ``boxes``.

        Raises
        ------
        ValueError
            If ``boxes`` does not have shape (N, 4) or is not floating point, or ``padding`` is not positive.
        """
        values: torch.Tensor = boxes.value
        if values.ndim != 2 or not values.is_floating_point():
            raise ValueError(f"boxes must be floating point of shape (N, 4). got {values.dtype} {tuple(values.shape)}")
        if not padding > 0.0:
            raise ValueError(f"padding must be positive. got {padding}")
        centered: torch.Tensor = boxes.to_format(Box2DFormat.UVWH)
        aspect_ratio: float = size.width / size.height
        padded: torch.Tensor = centered[:, 2:] * padding
        width: torch.Tensor = padded[:, 0]
        height: torch.Tensor = padded[:, 1]
        is_wide: torch.Tensor = width > height * aspect_ratio
        scale: torch.Tensor = torch.stack(
            (torch.where(is_wide, width, height * aspect_ratio), torch.where(is_wide, width / aspect_ratio, height)),
            dim=1,
        )
        return cls(center=centered[:, :2], scale=scale)

    @classmethod
    def letterbox(cls, image_sizes: torch.Tensor, size: ImageSize) -> CropRegions:
        """
        Regions showing whole images, scaled to fit and centered on a border.

        This is mmpose's ``BottomupResize`` with ``resize_mode='fit'`` and ``use_udp=False``. ``PaddedResizer`` differs
        in that it rounds the scaled image and its border to whole pixels.

        Parameters
        ----------
        image_sizes : torch.Tensor
            Floating-point (width, height) of each image, shape (N, 2).
        size : ImageSize
            Size of the crops.

        Returns
        -------
        CropRegions
            One region per image, covering the image and the border around it.
        """
        image_width: torch.Tensor = image_sizes[:, 0]
        image_height: torch.Tensor = image_sizes[:, 1]
        ratio: torch.Tensor = image_width / image_height
        resized_width: torch.Tensor = torch.clamp(size.height * ratio, max=float(size.width))
        resized_height: torch.Tensor = torch.clamp(size.width / ratio, max=float(size.height))
        scale: torch.Tensor = torch.stack(
            (image_width * size.width / resized_width, image_height * size.height / resized_height), dim=1
        )
        return cls(center=image_sizes * 0.5, scale=scale)

    def __len__(self) -> int:
        return int(self.center.shape[0])

    def __getitem__(self, rows: slice) -> CropRegions:
        return CropRegions(center=self.center[rows], scale=self.scale[rows])

    def crop_to_image(self, size: ImageSize, alignment: CropAlignment) -> torch.Tensor:
        """
        Affine maps from crop pixels to image pixels.

        Parameters
        ----------
        size : ImageSize
            Size of the crops.
        alignment : CropAlignment
            How crop pixels align with the region.

        Returns
        -------
        torch.Tensor
            Matrices of shape (N, 2, 3), each ``[[sx, 0, tx], [0, sy, ty]]`` with ``x = sx * x' + tx``.
        """
        factor_x: torch.Tensor = self.scale[:, 0] / alignment.pixel_span(size.width)
        factor_y: torch.Tensor = self.scale[:, 1] / alignment.pixel_span(size.height)
        offsets: torch.Tensor = self.center - self.scale * 0.5
        return self._matrices(factor_x, offsets[:, 0], factor_y, offsets[:, 1])

    def image_to_crop(self, size: ImageSize, alignment: CropAlignment) -> torch.Tensor:
        """
        Affine maps from image pixels to crop pixels, the matrices ``cv2.warpAffine`` takes.

        Parameters
        ----------
        size : ImageSize
            Size of the crops.
        alignment : CropAlignment
            How crop pixels align with the region.

        Returns
        -------
        torch.Tensor
            Matrices of shape (N, 2, 3), the inverses of :meth:`crop_to_image`.
        """
        forward: torch.Tensor = self.crop_to_image(size, alignment)
        factor_x: torch.Tensor = forward[:, 0, 0]
        factor_y: torch.Tensor = forward[:, 1, 1]
        return self._matrices(
            1.0 / factor_x, -forward[:, 0, 2] / factor_x, 1.0 / factor_y, -forward[:, 1, 2] / factor_y
        )

    def fractions_to_image(self, fractions: torch.Tensor) -> torch.Tensor:
        """
        Map points given as fractions of the regions to image pixels.

        Parameters
        ----------
        fractions : torch.Tensor
            Points of shape (N, K, 2), each region's points relative to its top-left corner and size.

        Returns
        -------
        torch.Tensor
            Image pixel coordinates of shape (N, K, 2), in the dtype of the regions.
        """
        scale: torch.Tensor = self.scale[:, None, :]
        return fractions.to(self.scale.dtype) * scale + self.center[:, None, :] - scale * 0.5

    def points_to_image(self, points: torch.Tensor, size: ImageSize) -> torch.Tensor:
        """
        Map points from pixels of ``STANDARD`` crops to image pixels.

        Parameters
        ----------
        points : torch.Tensor
            Points of shape (N, K, 2) in crop pixels, K per region.
        size : ImageSize
            Size of the crops.

        Returns
        -------
        torch.Tensor
            Points of shape (N, K, 2) in image pixels, in the dtype of the regions.
        """
        values: torch.Tensor = points.to(self.scale.dtype)
        return self.fractions_to_image(torch.stack((values[..., 0] / size.width, values[..., 1] / size.height), dim=-1))

    def boxes_to_image(self, boxes: torch.Tensor, size: ImageSize) -> torch.Tensor:
        """
        Map corner boxes from pixels of ``STANDARD`` crops to image pixels.

        Parameters
        ----------
        boxes : torch.Tensor
            Boxes of shape (N, M, 4) as x1, y1, x2, y2 in crop pixels, M per region.
        size : ImageSize
            Size of the crops.

        Returns
        -------
        torch.Tensor
            Boxes of shape (N, M, 4) in image pixels.
        """
        corners: torch.Tensor = boxes.reshape(boxes.shape[0], -1, 2)
        return self.points_to_image(corners, size).reshape(boxes.shape)

    @staticmethod
    def _matrices(
        factor_x: torch.Tensor, offset_x: torch.Tensor, factor_y: torch.Tensor, offset_y: torch.Tensor
    ) -> torch.Tensor:
        zeros: torch.Tensor = torch.zeros_like(factor_x)
        rows_x: torch.Tensor = torch.stack((factor_x, zeros, offset_x), dim=1)
        rows_y: torch.Tensor = torch.stack((zeros, factor_y, offset_y), dim=1)
        return torch.stack((rows_x, rows_y), dim=1)
