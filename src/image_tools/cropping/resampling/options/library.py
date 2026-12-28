from enum import Enum


class SamplingLibrary(Enum):
    """
    Which library computes the pixels of crops of images on the host: OpenCV there, or PyTorch on the device.

    Images that are an ``ImageBatch`` already are always sampled with ``TORCH``, on their device.

    Attributes
    ----------
    OPENCV : str
        ``cv2.warpAffine`` with bilinear interpolation and a constant border, as mmpose and rtmlib crop. OpenCV
        quantizes source positions to 1/32 pixel and rounds to 8 bits.
    TORCH : str
        ``torch.nn.functional.grid_sample`` with bilinear interpolation and a constant border, so only the original
        images are copied to the device; the result is rounded to integers as OpenCV does. Inside smooth images it
        matches ``OPENCV`` to within one intensity level.
    """

    OPENCV = "opencv"
    TORCH = "torch"
