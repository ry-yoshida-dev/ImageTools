import numpy as np
import pytest
from array_type import UInt8Array

from image_tools import ChannelConverter

BLUE_GREEN_RED: UInt8Array = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
GRAY_LEVELS: list[list[int]] = [[29, 150, 76]]


def with_alpha(image: UInt8Array) -> UInt8Array:
    return np.dstack([image, np.full(image.shape[:2], 7, dtype=np.uint8)])


def test_colors_are_weighted_as_bgr() -> None:
    assert ChannelConverter.to_grayscale(BLUE_GREEN_RED).tolist() == GRAY_LEVELS
    assert ChannelConverter.to_grayscale(with_alpha(BLUE_GREEN_RED)).tolist() == GRAY_LEVELS


def test_gray_images_get_three_equal_channels() -> None:
    gray: UInt8Array = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for image in (gray, gray[:, :, None]):
        assert np.array_equal(ChannelConverter.to_bgr(image), np.dstack([gray] * 3))
        assert np.array_equal(ChannelConverter.to_grayscale(image), gray)


def test_transparency_is_dropped() -> None:
    assert np.array_equal(ChannelConverter.to_bgr(with_alpha(BLUE_GREEN_RED)), BLUE_GREEN_RED)


def test_images_with_the_wanted_channels_are_returned_unchanged() -> None:
    assert ChannelConverter.to_bgr(BLUE_GREEN_RED) is BLUE_GREEN_RED
    gray: UInt8Array = BLUE_GREEN_RED[:, :, 0]
    assert ChannelConverter.to_grayscale(gray) is gray


@pytest.mark.parametrize("shape", [(4,), (1, 2, 3, 3), (4, 4, 2), (4, 4, 5)])
def test_other_shapes_are_refused(shape: tuple[int, ...]) -> None:
    image: UInt8Array = np.zeros(shape, dtype=np.uint8)
    with pytest.raises(ValueError, match="must have"):
        _ = ChannelConverter.to_grayscale(image)
    with pytest.raises(ValueError, match="must have"):
        _ = ChannelConverter.to_bgr(image)
