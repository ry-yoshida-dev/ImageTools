from enum import StrEnum


class ContentPosition(StrEnum):
    """
    Where an image lies in a larger frame.

    Attributes
    ----------
    TOP_LEFT : str
        In the top left corner, with the border on the right and below.
    CENTER : str
        In the middle; an odd border is one pixel wider on the right and below.
    """

    TOP_LEFT = "top_left"
    CENTER = "center"

    def offset(self, border: int) -> int:
        """
        Divide a border between the two sides of the image.

        Parameters
        ----------
        border : int
            Pixels the frame is wider, or higher, than the image.

        Returns
        -------
        int
            Pixels on the left, or above.
        """
        match self:
            case ContentPosition.TOP_LEFT:
                return 0
            case ContentPosition.CENTER:
                return border // 2
