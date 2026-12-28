from enum import Enum


class CropAlignment(Enum):
    """
    Whether a crop spans pixel edges or pixel centers, by which points are mapped between it and the image.

    Both map the region's center to the crop's center; they differ in which crop coordinates the region's edges reach.
    A model learned one of them, and the wrong one shifts its points by a fraction of a crop pixel.

    Attributes
    ----------
    STANDARD : str
        The region of width ``s`` spans crop coordinates ``[0, W]``: image ``x = x' * s / W + c - s / 2``. mmpose's
        ``get_warp_matrix`` (``TopdownAffine`` with ``use_udp=False``).
    UNBIASED : str
        Unbiased data processing (Huang et al., CVPR 2020): the region spans pixel centers ``[0, W - 1]``, so image
        ``x = x' * s / (W - 1) + c - s / 2``. mmpose's ``get_udp_warp_matrix`` and transformers' ViTPose processor
        (``get_warp_matrix`` with ``size - 1``).
    """

    STANDARD = "standard"
    UNBIASED = "unbiased"

    def pixel_span(self, side: int) -> float:
        """
        Crop coordinate the far edge of the region maps to.

        Parameters
        ----------
        side : int
            Width or height of the crop in pixels.

        Returns
        -------
        float
            ``side`` for ``STANDARD``, ``side - 1`` for ``UNBIASED``.
        """
        match self:
            case CropAlignment.STANDARD:
                return float(side)
            case CropAlignment.UNBIASED:
                return float(side - 1)
