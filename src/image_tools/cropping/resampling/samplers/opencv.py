from collections.abc import Sequence

import cv2
import numpy as np
from array_type import FloatArray, IndexArray, UInt8Array

from ....size import ImageSize


class OpenCvSampler:
    """
    Computes the pixels of crops on the host, with one ``cv2.warpAffine`` call per crop.

    The calls are those of mmpose's ``TopdownAffine`` and ``BottomupResize`` and of rtmlib's ``top_down_affine``.
    """

    @staticmethod
    def sample(
        images: Sequence[UInt8Array],
        image_indices: IndexArray,
        image_to_crop: FloatArray,
        size: ImageSize,
        fill_value: float = 0.0,
    ) -> UInt8Array:
        """
        Sample one crop per affine map, each from the image its index names.

        Parameters
        ----------
        images : Sequence[UInt8Array]
            Images of shape (H, W, 3).
        image_indices : IndexArray
            Image of each crop, shape (M,).
        image_to_crop : FloatArray
            Maps from image to crop pixels, shape (M, 2, 3).
        size : ImageSize
            Size of the crops.
        fill_value : float
            Value of crop pixels outside the image.

        Returns
        -------
        UInt8Array
            Crops of shape (M, height, width, 3), bilinearly interpolated (``cv2.INTER_LINEAR``).
        """
        crops: UInt8Array = np.empty((image_to_crop.shape[0], size.height, size.width, 3), dtype=np.uint8)
        for index, (image_index, matrix) in enumerate(zip(image_indices, image_to_crop, strict=True)):
            crops[index] = cv2.warpAffine(
                images[int(image_index)],
                np.asarray(matrix, dtype=np.float64),
                (size.width, size.height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(fill_value, fill_value, fill_value),
            )
        return crops
