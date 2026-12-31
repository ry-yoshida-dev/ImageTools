import cv2
import numpy as np
from array_type import UInt8Array


class ChannelConverter:
    """
    Converts arrays in the channel order of OpenCV: grayscale, BGR or BGRA, of shape (H, W) or (H, W, C).

    An array does not tell its channel order, so one in RGB is taken for BGR and gives wrong gray levels.
    """

    @staticmethod
    def to_grayscale(image: UInt8Array) -> UInt8Array:
        """
        Reduce an image to a single channel.

        Parameters
        ----------
        image : UInt8Array
            Array of shape (H, W), or (H, W, C) with 1, 3 or 4 channels.

        Returns
        -------
        UInt8Array
            Array of shape (H, W): ``image`` itself if it has that shape.

        Raises
        ------
        ValueError
            If the array has another number of dimensions or channels.
        """
        match ChannelConverter._channel_count(image):
            case None:
                return image
            case 1:
                return np.ascontiguousarray(image[:, :, 0])
            case 3:
                return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
            case 4:
                return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY), dtype=np.uint8)
            case channel_count:
                raise ValueError(f"an image must have 1, 3 or 4 channels. got {channel_count}")

    @staticmethod
    def to_bgr(image: UInt8Array) -> UInt8Array:
        """
        Bring an image to three color channels, without transparency.

        Parameters
        ----------
        image : UInt8Array
            Array of shape (H, W), or (H, W, C) with 1, 3 or 4 channels.

        Returns
        -------
        UInt8Array
            Array of shape (H, W, 3): ``image`` itself if it has that shape.

        Raises
        ------
        ValueError
            If the array has another number of dimensions or channels.
        """
        match ChannelConverter._channel_count(image):
            case None | 1:
                return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
            case 3:
                return image
            case 4:
                return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
            case channel_count:
                raise ValueError(f"an image must have 1, 3 or 4 channels. got {channel_count}")

    @staticmethod
    def _channel_count(image: UInt8Array) -> int | None:
        """Length of the channel axis, or None for an array without one."""
        if image.ndim not in (2, 3):
            raise ValueError(f"an array must have shape (H, W) or (H, W, C). got {image.shape}")
        return None if image.ndim == 2 else image.shape[2]
