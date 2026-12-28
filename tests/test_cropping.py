import math

import numpy as np
import pytest
import torch
from array_type import BoolArray, FloatArray, IndexArray, UInt8Array
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ArrayImageContainer, ChannelOrder, ImageBatch, ImageInput
from PIL import Image

from image_tools import (
    CropAlignment,
    CropRegions,
    ImageSize,
    LoadedImages,
    OpenCvSampler,
    ResamplingCropper,
    SamplingLibrary,
    TorchSampler,
    WholePixelCropper,
)

SIZE: ImageSize = ImageSize(width=48, height=64)
DEVICES: list[object] = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


def boxes() -> Boxes2D[torch.Tensor]:
    """Boxes that are tall, wide, tiny, and reaching past the image borders."""
    corners: list[list[float]] = [
        [10.0, 12.0, 40.0, 90.0],
        [5.5, 20.25, 95.0, 50.75],
        [60.0, 60.0, 63.0, 61.0],
        [-15.0, -8.0, 30.0, 70.0],
        [70.0, 40.0, 140.0, 130.0],
    ]
    return Boxes2D(torch.tensor(corners, dtype=torch.float64), Box2DFormat.XYXY)


def smooth_images() -> list[UInt8Array]:
    """
    Make smooth 8-bit RGB images of three sizes.

    OpenCV quantizes source positions to 1/32 pixel, which moves a smooth image by far less than one gray level.
    """
    images: list[UInt8Array] = []
    for index, (height, width) in enumerate(((90, 120), (200, 64), (150, 150))):
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
        channels: list[FloatArray] = [
            127.5 + 100.0 * np.sin(xs / (9.0 + channel + index)) * np.cos(ys / (13.0 - channel)) for channel in range(3)
        ]
        images.append(np.clip(np.stack(channels, axis=-1), 0, 255).round().astype(np.uint8))
    return images


def image_tensors() -> list[torch.Tensor]:
    return [torch.as_tensor(image).permute(2, 0, 1) for image in smooth_images()]


def test_whole_pixel_crops_hold_every_pixel_a_box_touches() -> None:
    images: list[torch.Tensor] = image_tensors()
    batch: ImageBatch = ImageBatch.from_tensors(images)
    indices: torch.Tensor = torch.tensor([2, 0, 1, 0, 1])
    crops: list[torch.Tensor] = WholePixelCropper.crop(batch, boxes(), indices)
    # The last box starts right of the 64 pixels of image 1, and keeps the nearest column.
    expected: list[torch.Tensor] = [
        images[2][:, 12:90, 10:40],
        images[0][:, 20:51, 5:95],
        images[1][:, 60:61, 60:63],
        images[0][:, 0:70, 0:30],
        images[1][:, 40:130, 63:64],
    ]
    for crop, pixels in zip(crops, expected, strict=True):
        assert torch.equal(crop, pixels)
    centered: Boxes2D[torch.Tensor] = boxes().with_format(Box2DFormat.UVWH)
    assert [crop.shape for crop in WholePixelCropper.crop(batch, centered, indices)] == [crop.shape for crop in crops]
    assert WholePixelCropper.crop(batch, boxes()[:0], indices[:0]) == []


def test_boxes_without_a_visible_part_keep_one_pixel() -> None:
    image: torch.Tensor = image_tensors()[0]
    corners: list[list[float]] = [
        [-9.0, -9.0, -4.0, -4.0],
        [500.0, 500.0, 600.0, 600.0],
        [7.0, 5.0, 7.0, 5.0],
        [-math.inf, -math.inf, math.inf, math.inf],
    ]
    crops: list[torch.Tensor] = WholePixelCropper.crop(
        ImageBatch.from_tensors([image]),
        Boxes2D(torch.tensor(corners), Box2DFormat.XYXY),
        torch.zeros(4, dtype=torch.int64),
    )
    expected: list[torch.Tensor] = [image[:, :1, :1], image[:, -1:, -1:], image[:, 5:6, 7:8], image]
    for crop, pixels in zip(crops, expected, strict=True):
        assert torch.equal(crop, pixels)


def test_whole_pixel_crops_need_an_image_index_per_box() -> None:
    with pytest.raises(ValueError, match="image_indices"):
        WholePixelCropper.crop(ImageBatch.from_tensors(image_tensors()), boxes(), torch.tensor([0]))


@pytest.mark.parametrize("index", [-1, 3])
def test_whole_pixel_crops_refuse_an_index_without_an_image(index: int) -> None:
    with pytest.raises(IndexError, match="image_indices"):
        WholePixelCropper.crop(ImageBatch.from_tensors(image_tensors()), boxes(), torch.tensor([0, 1, 2, index, 0]))


def test_whole_pixel_crops_refuse_boxes_that_are_not_numbers() -> None:
    corners: torch.Tensor = torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, math.nan, 4.0, 4.0]])
    with pytest.raises(ValueError, match=r"nan in rows \[1\]"):
        WholePixelCropper.crop(
            ImageBatch.from_tensors(image_tensors()), Boxes2D(corners, Box2DFormat.XYXY), torch.tensor([0, 1])
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_boxes_of_half_precision_keep_their_image(dtype: torch.dtype) -> None:
    count: int = 2051
    values: torch.Tensor = (torch.arange(count) % 251).to(torch.uint8)
    batch: ImageBatch = ImageBatch.from_tensor(values[:, None, None, None].expand(count, 3, 2, 2))
    corners: torch.Tensor = torch.tensor([[0.0, 0.0, 2.0, 2.0]], dtype=dtype).expand(2, 4)
    crops: list[torch.Tensor] = WholePixelCropper.crop(
        batch, Boxes2D(corners, Box2DFormat.XYXY), torch.tensor([257, 2049])
    )
    assert [int(crop[0, 0, 0]) for crop in crops] == [257 % 251, 2049 % 251]


@pytest.mark.parametrize("alignment", list(CropAlignment))
def test_maps_are_inverse_and_place_centers(alignment: CropAlignment) -> None:
    regions: CropRegions = CropRegions.from_boxes(boxes(), SIZE, 1.25)
    forward: torch.Tensor = regions.crop_to_image(SIZE, alignment)
    inverse: torch.Tensor = regions.image_to_crop(SIZE, alignment)
    bottom: torch.Tensor = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float64).expand(len(regions), 1, 3)
    composed: torch.Tensor = torch.cat((forward, bottom), 1) @ torch.cat((inverse, bottom), 1)
    torch.testing.assert_close(composed, torch.eye(3, dtype=torch.float64).expand_as(composed))
    # The region's center lands on the crop's center: W / 2 for STANDARD, (W - 1) / 2 for UNBIASED.
    span: torch.Tensor = torch.tensor(
        (alignment.pixel_span(SIZE.width), alignment.pixel_span(SIZE.height)), dtype=torch.float64
    )
    centers: torch.Tensor = (inverse[:, :, :2] @ regions.center[:, :, None]).squeeze(-1) + inverse[:, :, 2]
    torch.testing.assert_close(centers, (span / 2).expand_as(centers))
    # Fractions of the region map back through the same affine map as crop pixels divided by the span.
    fractions: torch.Tensor = torch.rand(len(regions), 4, 2, dtype=torch.float64)
    mapped: torch.Tensor = torch.einsum("nij,nkj->nki", forward[:, :, :2], fractions * span) + forward[:, None, :, 2]
    torch.testing.assert_close(regions.fractions_to_image(fractions), mapped)


def test_regions_enclose_their_boxes_in_the_aspect_ratio_of_the_crops() -> None:
    regions: CropRegions = CropRegions.from_boxes(boxes(), SIZE)
    centered: torch.Tensor = boxes().to_format(Box2DFormat.UVWH)
    torch.testing.assert_close(regions.center, centered[:, :2])
    torch.testing.assert_close(regions.scale[:, 0] / regions.scale[:, 1], torch.full((5,), 0.75, dtype=torch.float64))
    excess: torch.Tensor = regions.scale - centered[:, 2:]
    assert bool((excess > -1e-9).all()) and bool((excess.min(dim=1).values.abs() < 1e-9).all())


def test_letterbox_regions_map_the_scaled_image_back() -> None:
    size: ImageSize = ImageSize(width=640, height=320)
    regions: CropRegions = CropRegions.letterbox(torch.tensor([[320.0, 320.0], [1280.0, 320.0]]), size)
    # A square image fills the 320 middle columns, a wide one the 160 middle rows.
    corners: torch.Tensor = torch.tensor([[[160.0, 0.0, 480.0, 320.0]], [[0.0, 80.0, 640.0, 240.0]]])
    expected: torch.Tensor = torch.tensor([[[0.0, 0.0, 320.0, 320.0]], [[0.0, 0.0, 1280.0, 320.0]]])
    torch.testing.assert_close(regions.boxes_to_image(corners, size), expected)
    torch.testing.assert_close(regions.points_to_image(corners[..., :2], size), expected[..., :2])


def inside_mask(to_image: FloatArray, image_indices: IndexArray, margin: float) -> BoolArray:
    """Crop pixels sampled at least ``margin`` pixels inside their own image, shape (N, H, W)."""
    ys, xs = np.mgrid[0 : SIZE.height, 0 : SIZE.width].astype(np.float64)
    source_x: FloatArray = to_image[:, 0, 0, None, None] * xs + to_image[:, 0, 2, None, None]
    source_y: FloatArray = to_image[:, 1, 1, None, None] * ys + to_image[:, 1, 2, None, None]
    sizes: FloatArray = np.asarray([image.shape[:2] for image in smooth_images()], dtype=np.float64)[image_indices]
    heights: FloatArray = sizes[:, 0, None, None]
    widths: FloatArray = sizes[:, 1, None, None]
    return (
        (source_x >= margin)
        & (source_x <= widths - 1.0 - margin)
        & (source_y >= margin)
        & (source_y <= heights - 1.0 - margin)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("alignment", list(CropAlignment))
@pytest.mark.parametrize("fill_value", [0.0, 114.0])
def test_both_libraries_compute_the_same_pixels(device: str, alignment: CropAlignment, fill_value: float) -> None:
    image_indices: IndexArray = np.asarray([0, 0, 1, 2, 2], dtype=np.int64)
    regions: CropRegions = CropRegions.from_boxes(boxes(), SIZE, 1.25)
    to_crop: FloatArray = regions.image_to_crop(SIZE, alignment).numpy()
    to_image: torch.Tensor = regions.crop_to_image(SIZE, alignment)
    expected: UInt8Array = OpenCvSampler.sample(smooth_images(), image_indices, to_crop, SIZE, fill_value)
    crops: torch.Tensor = TorchSampler.sample(
        ImageBatch.from_tensors(image_tensors(), device=torch.device(device)),
        torch.as_tensor(image_indices).to(device),
        to_image.to(device),
        SIZE,
        fill_value,
    )
    assert crops.dtype == torch.float32
    assert crops.shape == (5, 3, SIZE.height, SIZE.width)
    sampled: FloatArray = crops.permute(0, 2, 3, 1).cpu().numpy()
    differences: FloatArray = np.abs(sampled - expected.astype(np.float32)).max(axis=-1)
    # Inside the images, the 1/32-pixel quantization of OpenCV's source positions and the rounding of both sides to
    # integers differ by at most one gray level on these smooth images.
    interior: BoolArray = inside_mask(to_image.numpy(), image_indices, 1.0)
    assert int(interior.sum()) > 1000
    assert float(differences[interior].max()) <= 1.0
    # Within one pixel of an image edge, values blend with the border over one pixel, so the quantization of the
    # position moves them by up to |value - fill| / 32 + 1 gray levels; farther outside both sides give the fill.
    assert float(differences.max()) <= 255.0 / 32.0 + 1.0
    outside: BoolArray = ~inside_mask(to_image.numpy(), image_indices, -1.0)
    np.testing.assert_array_equal(sampled.max(axis=-1)[outside], fill_value)
    np.testing.assert_array_equal(expected.max(axis=-1)[outside], fill_value)


def test_padding_a_batch_changes_no_crop() -> None:
    image: torch.Tensor = image_tensors()[2]
    images: list[torch.Tensor] = [image, image.flip(1)]
    to_image: torch.Tensor = CropRegions.from_boxes(boxes()[:3], SIZE, 1.25).crop_to_image(SIZE, CropAlignment.STANDARD)
    indices: torch.Tensor = torch.tensor([0, 1, 1])
    even: ImageBatch = ImageBatch.from_tensor(torch.stack(images))
    padded: ImageBatch = ImageBatch.from_tensors([*images, torch.full((3, 200, 180), 255, dtype=torch.uint8)])
    assert padded.is_padded and not even.is_padded
    expected: torch.Tensor = TorchSampler.sample(even, indices, to_image, SIZE)
    torch.testing.assert_close(TorchSampler.sample(padded, indices, to_image, SIZE), expected, rtol=0.0, atol=1.0)
    assert TorchSampler.sample(even, indices[:0], to_image[:0], SIZE).shape == (0, 3, SIZE.height, SIZE.width)


def test_the_number_of_images_changes_no_crop() -> None:
    pixels: torch.Tensor = torch.randint(0, 256, (1, 3, 1080, 64), dtype=torch.uint8)
    to_image: torch.Tensor = torch.tensor([[[0.2, 0.0, 11.3], [0.0, 0.25, 670.7]]], dtype=torch.float64)
    alone: torch.Tensor = TorchSampler.sample(ImageBatch.from_tensor(pixels), torch.tensor([0]), to_image, SIZE)
    many: ImageBatch = ImageBatch.from_tensor(pixels.expand(500, -1, -1, -1))
    assert torch.equal(TorchSampler.sample(many, torch.tensor([499]), to_image, SIZE), alone)


@pytest.mark.parametrize("value", [math.nan, math.inf, 1e30])
def test_regions_nowhere_in_the_image_are_filled(value: float) -> None:
    batch: ImageBatch = ImageBatch.from_tensors(image_tensors())
    to_image: torch.Tensor = torch.tensor([[[1.0, 0.0, value], [0.0, 1.0, 0.0]]])
    assert bool((TorchSampler.sample(batch, torch.tensor([1]), to_image, SIZE, 114.0) == 114.0).all())


@pytest.mark.parametrize("library", list(SamplingLibrary))
@pytest.mark.parametrize("index", [-1, 1])
def test_resampled_crops_refuse_an_index_without_an_image(library: SamplingLibrary, index: int) -> None:
    cropper: ResamplingCropper = ResamplingCropper(size=SIZE, library=library)
    loaded: LoadedImages = cropper.load([Image.fromarray(smooth_images()[0])], torch.device("cpu"))
    regions: CropRegions = CropRegions(center=torch.tensor([[27.0, 37.0]]), scale=torch.tensor([[48.0, 64.0]]))
    with pytest.raises(IndexError, match="image_indices"):
        cropper.crop(loaded, regions, torch.tensor([index]), torch.device("cpu"))


@pytest.mark.parametrize("library", list(SamplingLibrary))
def test_a_region_of_the_size_of_the_crop_copies_pixels(library: SamplingLibrary) -> None:
    rgb: UInt8Array = smooth_images()[0]
    cropper: ResamplingCropper = ResamplingCropper(size=SIZE, library=library)
    loaded: LoadedImages = cropper.load([Image.fromarray(rgb)], torch.device("cpu"))
    regions: CropRegions = CropRegions(center=torch.tensor([[27.0, 37.0]]), scale=torch.tensor([[48.0, 64.0]]))
    crops: torch.Tensor = cropper.crop(loaded, regions, torch.tensor([0]), torch.device("cpu"))
    assert cropper.channel_order(loaded) is ChannelOrder.RGB
    torch.testing.assert_close(crops[0], image_tensors()[0][:, 5:69, 3:51].float())


@pytest.mark.parametrize("library", list(SamplingLibrary))
def test_images_of_every_kind_load_as_the_same_rgb_pixels(library: SamplingLibrary) -> None:
    cropper: ResamplingCropper = ResamplingCropper(size=SIZE, library=library)
    rgb: UInt8Array = smooth_images()[0]
    opaque: UInt8Array = np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
    images: list[ImageInput] = [
        Image.fromarray(rgb),
        Image.fromarray(opaque),
        ArrayImageContainer(value=np.ascontiguousarray(rgb[..., ::-1]), channel_order=ChannelOrder.BGR),
    ]
    loaded: LoadedImages = cropper.load(images, torch.device("cpu"))
    pixels: list[UInt8Array] = (
        [image.permute(1, 2, 0).numpy() for image in loaded.pixels] if isinstance(loaded, ImageBatch) else loaded
    )
    for image in pixels:
        np.testing.assert_array_equal(image, rgb)
    np.testing.assert_array_equal(ResamplingCropper.host_sizes(loaded), [(120, 90)] * 3)
    np.testing.assert_array_equal(ResamplingCropper.region_sizes(loaded).numpy(), [(120, 90)] * 3)
    with pytest.raises(ValueError):
        cropper.load([Image.fromarray(np.zeros((8, 8), dtype=np.uint16))], torch.device("cpu"))


def test_regions_refuse_unusable_values() -> None:
    with pytest.raises(ValueError, match="shape"):
        CropRegions.from_boxes(Boxes2D(torch.zeros((2, 3, 4)), Box2DFormat.XYXY), SIZE)
    with pytest.raises(ValueError, match="floating point"):
        CropRegions.from_boxes(Boxes2D(torch.zeros((3, 4), dtype=torch.int64), Box2DFormat.XYXY), SIZE)
    with pytest.raises(ValueError, match="padding"):
        CropRegions.from_boxes(boxes(), SIZE, 0.0)
    with pytest.raises(ValueError, match="share a shape"):
        CropRegions(center=torch.zeros((2, 2)), scale=torch.zeros((3, 2)))
    with pytest.raises(ValueError, match="dtype"):
        CropRegions(center=torch.zeros((2, 2)), scale=torch.zeros((2, 2), dtype=torch.float64))
