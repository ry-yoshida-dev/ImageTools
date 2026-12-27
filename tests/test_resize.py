import numpy as np
import pytest
import torch
from array_type import UInt8Array
from image_container import (
    ArrayImageContainer,
    ChannelOrder,
    ImageInput,
    PILImageContainer,
    TensorImageContainer,
)
from image_size import ImageSize
from PIL import Image

from image_functions import (
    ContentPosition,
    FixedScaleResizer,
    FixedSizeResizer,
    Interpolation,
    PaddedResizer,
)

SIZE: ImageSize = ImageSize(width=12, height=6)


@pytest.fixture
def image() -> UInt8Array:
    return np.random.default_rng(5).integers(0, 256, (10, 14, 3), dtype=np.uint8)


def as_tensor(image: UInt8Array) -> torch.Tensor:
    return torch.as_tensor(image).permute(2, 0, 1)


@pytest.mark.parametrize("interpolation", Interpolation)
@pytest.mark.parametrize("size", [ImageSize(7, 5), ImageSize(28, 20)])
def test_tensors_are_resized_as_arrays(image: UInt8Array, interpolation: Interpolation, size: ImageSize) -> None:
    resizer: FixedSizeResizer = FixedSizeResizer(size=size, interpolation=interpolation)
    array: UInt8Array = resizer.resize(image).astype(np.uint8)
    tensor: torch.Tensor = resizer.resize(as_tensor(image))
    assert tensor.dtype is torch.uint8 and array.shape == (size.height, size.width, 3)
    np.testing.assert_allclose(tensor.permute(1, 2, 0).numpy().astype(int), array.astype(int), atol=1)


def test_bilinear_pixels_lie_between_pixel_centers(image: UInt8Array) -> None:
    resized: torch.Tensor = FixedSizeResizer(size=ImageSize(11, 4)).resize(as_tensor(image).double())
    for row in range(4):
        for column in range(11):
            y: float = min(max((row + 0.5) * 10 / 4 - 0.5, 0.0), 9.0)
            x: float = min(max((column + 0.5) * 14 / 11 - 0.5, 0.0), 13.0)
            top, left = min(int(y), 8), min(int(x), 12)
            corners: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = image[top : top + 2, left : left + 2].astype(
                np.float64
            )
            above, below = corners[:, 0] * (1 - x + left) + corners[:, 1] * (x - left)
            np.testing.assert_allclose(resized[:, row, column].numpy(), above * (1 - y + top) + below * (y - top))


@pytest.mark.parametrize("channels", [None, 1, 3])
def test_arrays_keep_their_axes(channels: int | None) -> None:
    shape: tuple[int, ...] = (10, 14) if channels is None else (10, 14, channels)
    assert FixedScaleResizer(scale=0.5).resize(np.zeros(shape, dtype=np.float32)).shape == (5, 7, *shape[2:])
    padded = PaddedResizer(size=SIZE).resize(np.zeros(shape, dtype=np.float32))
    assert padded.shape == (6, 12, *shape[2:]) and padded.dtype == np.float32


def test_an_image_of_the_right_size_is_returned_as_it_is(image: UInt8Array) -> None:
    assert FixedScaleResizer(scale=1.0).resize(image) is image
    np.testing.assert_array_equal(PaddedResizer(size=ImageSize(14, 10)).resize(image), image)


@pytest.mark.parametrize("position", ContentPosition)
def test_the_border_surrounds_the_image(position: ContentPosition) -> None:
    resizer: PaddedResizer = PaddedResizer(size=SIZE, border_value=114.0, position=position)
    left: int = 0 if position is ContentPosition.TOP_LEFT else 3
    expected: UInt8Array = np.full((6, 12, 3), 114, dtype=np.uint8)
    expected[:, left : left + 6] = 7
    white: UInt8Array = np.full((3, 3, 3), 7, dtype=np.uint8)
    np.testing.assert_array_equal(resizer.resize(white), expected)
    np.testing.assert_array_equal(resizer.resize(as_tensor(white)).permute(1, 2, 0).numpy(), expected)


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV", "I;16", "F"])
def test_pil_images_are_resized_as_their_arrays(image: UInt8Array, mode: str) -> None:
    source: Image.Image
    if mode == "I;16":
        source = Image.fromarray(image[:, :, 0].astype(np.uint16) * 200)
    elif mode == "LAB":
        source = Image.frombytes("LAB", (14, 10), image.tobytes())
    else:
        source = Image.fromarray(image).convert(mode)
    for resizer in (FixedScaleResizer(scale=0.5), PaddedResizer(size=SIZE, border_value=9.0)):
        resized: Image.Image = resizer.resize(source)
        assert resized.mode == mode
        np.testing.assert_array_equal(np.array(resized), resizer.resize(np.array(source)))


def test_palette_images_keep_their_palette_and_are_not_interpolated(image: UInt8Array) -> None:
    source: Image.Image = Image.fromarray(image).quantize(16)
    source.info["transparency"] = 3
    resized: Image.Image = FixedScaleResizer(scale=2.0, interpolation=Interpolation.NEAREST).resize(source)
    assert (resized.mode, resized.size, resized.info["transparency"]) == ("P", (28, 20), 3)
    np.testing.assert_array_equal(np.array(resized.convert("RGBA"))[::2, ::2], np.array(source.convert("RGBA")))
    with pytest.raises(ValueError, match="mode P"):
        FixedScaleResizer(scale=2.0).resize(source)


def test_containers_keep_their_type_and_channel_order(image: UInt8Array) -> None:
    resizer: PaddedResizer = PaddedResizer(size=SIZE)
    array: ArrayImageContainer = resizer.resize(ArrayImageContainer(image, ChannelOrder.BGR))
    pil: PILImageContainer = resizer.resize(PILImageContainer(Image.fromarray(image), ChannelOrder.RGB))
    tensor: TensorImageContainer = resizer.resize(TensorImageContainer(as_tensor(image), ChannelOrder.LAB))
    assert array.channel_order is ChannelOrder.BGR
    assert pil.channel_order is ChannelOrder.RGB
    assert tensor.channel_order is ChannelOrder.LAB
    np.testing.assert_array_equal(array.value, resizer.resize(image))
    np.testing.assert_array_equal(np.array(pil.value), array.value)
    assert torch.equal(tensor.value, resizer.resize(as_tensor(image)))


def test_a_batch_converts_images_of_every_type(image: UInt8Array) -> None:
    resizer: PaddedResizer = PaddedResizer(size=SIZE, border_value=9.0)
    rgb: torch.Tensor = as_tensor(image)
    images: list[ImageInput] = [
        Image.fromarray(image),
        Image.fromarray(image).convert("RGBA"),
        ArrayImageContainer(image[:, :, ::-1].copy(), ChannelOrder.BGR),
        TensorImageContainer(rgb.flip(0), ChannelOrder.BGR),
        Image.fromarray(image[:4, :5]),
    ]
    batch: torch.Tensor = resizer.resize_batch(images)
    assert batch.shape == (5, 3, 6, 12) and batch.dtype is torch.uint8
    for row in batch[:4]:
        assert torch.equal(row, resizer.resize(rgb))
    assert torch.equal(batch[4], resizer.resize(rgb[:, :4, :5]))
    assert torch.equal(resizer.resize_batch(images, channel_order=ChannelOrder.BGR), batch.flip(1))
    assert torch.equal(resizer.resize_batch([rgb, rgb[:, :4, :5]]), batch[[0, 4]])


def test_images_that_do_not_fit_are_refused(image: UInt8Array) -> None:
    resizer: PaddedResizer = PaddedResizer(size=SIZE)
    tensor: torch.Tensor = as_tensor(image)
    with pytest.raises(ValueError, match="at least one"):
        resizer.resize_batch([])
    with pytest.raises(ValueError, match="one size"):
        FixedScaleResizer(scale=0.5).resize_batch([tensor, tensor[:, :4]])
    with pytest.raises(ValueError, match="shape"):
        resizer.resize(tensor[0])
    with pytest.raises(ValueError, match="shape"):
        resizer.resize(image[0, 0])
    for border in (0.5, 256.0):
        with pytest.raises(ValueError, match="border_value"):
            PaddedResizer(size=SIZE, border_value=border).resize(image)
        with pytest.raises(ValueError, match="border_value"):
            PaddedResizer(size=SIZE, border_value=border).resize(tensor)
