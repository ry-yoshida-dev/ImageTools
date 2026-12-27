import pytest
from dataclass_initializer import DataclassInitializer
from image_size import ImageSize

from image_functions import (
    ContentPosition,
    FixedScaleResizer,
    FixedSizeResizer,
    ImagePlacement,
    ImageResizer,
    Interpolation,
    LongSideResizer,
    PaddedResizer,
    ShortSideResizer,
    SizeRounding,
)

SQUARE: ImageSize = ImageSize(64, 64)


@pytest.mark.parametrize(
    ("resizer", "image", "expected"),
    [
        (FixedScaleResizer(scale=0.5), (101, 40), (51, 20)),
        (FixedScaleResizer(scale=0.5, rounding=SizeRounding.CUT_OFF), (101, 40), (50, 20)),
        (FixedScaleResizer(scale=0.01), (101, 40), (1, 1)),
        (FixedScaleResizer(scale=3.0), (7, 5), (21, 15)),
        (FixedSizeResizer(size=SQUARE), (101, 40), (64, 64)),
        (LongSideResizer(length=50), (100, 40), (50, 20)),
        (LongSideResizer(length=50), (4, 10), (20, 50)),
        (LongSideResizer(length=50, is_enlarging=False), (4, 10), (4, 10)),
        (ShortSideResizer(length=20), (100, 40), (50, 20)),
        (ShortSideResizer(length=20, max_long_side=30), (100, 40), (30, 12)),
        (ShortSideResizer(length=20, is_enlarging=False), (30, 10), (30, 10)),
        (ShortSideResizer(length=20, max_long_side=25, is_enlarging=False), (50, 10), (25, 5)),
        (PaddedResizer(size=SQUARE), (128, 32), (64, 16)),
        (PaddedResizer(size=SQUARE), (8, 16), (32, 64)),
    ],
)
def test_sizes(resizer: ImageResizer, image: tuple[int, int], expected: tuple[int, int]) -> None:
    place: ImagePlacement = resizer.placement(ImageSize(*image))
    assert place.size == ImageSize(*expected)
    assert (place.scale_x, place.scale_y) == (expected[0] / image[0], expected[1] / image[1])


@pytest.mark.parametrize("rounding", SizeRounding)
def test_the_chosen_side_gets_its_exact_length(rounding: SizeRounding) -> None:
    for side in range(1, 2000, 7):
        image: ImageSize = ImageSize(side, 3 * side)
        assert LongSideResizer(length=640, rounding=rounding).placement(image).size.height == 640
        assert ShortSideResizer(length=640, rounding=rounding).placement(image).size.width == 640


def test_borders_and_uncompensated_scales() -> None:
    image: ImageSize = ImageSize(30, 7)
    centered: ImagePlacement = PaddedResizer(size=ImageSize(96, 65)).placement(image)
    assert (centered.size, centered.left, centered.top) == (ImageSize(96, 22), 0, 21)
    assert (centered.scale_x, centered.scale_y) == (3.2, 22 / 7)
    corner: ImagePlacement = PaddedResizer(
        size=ImageSize(96, 65), position=ContentPosition.TOP_LEFT, is_rounding_compensated=False
    ).placement(image)
    assert (corner.left, corner.top, corner.scale_x, corner.scale_y) == (0, 0, 3.2, 3.2)


def test_impossible_settings_are_refused() -> None:
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale"):
            FixedScaleResizer(scale=scale)
    with pytest.raises(ValueError, match="length"):
        LongSideResizer(length=0)
    with pytest.raises(ValueError, match="length"):
        ShortSideResizer(length=0)
    with pytest.raises(ValueError, match="max_long_side"):
        ShortSideResizer(length=20, max_long_side=10)


def test_builds_from_a_config_section() -> None:
    built: PaddedResizer = DataclassInitializer.build(
        PaddedResizer,
        {"size": {"width": 64, "height": 64}, "interpolation": "area", "position": "top_left", "rounding": "cut_off"},
    )
    assert built == PaddedResizer(
        size=SQUARE,
        interpolation=Interpolation.AREA,
        position=ContentPosition.TOP_LEFT,
        rounding=SizeRounding.CUT_OFF,
    )
