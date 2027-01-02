# ImageTools

## Overview

`image_tools` holds what every package that works with images needs, whatever the images are for: `ImageSize`, the validated width and height of an image, resizing, cropping of boxes, and conversion of channels. The resizers take PIL images, the containers of [ImageContainer](https://github.com/ry-yoshida-dev/ImageContainer), NumPy arrays of shape (H, W) or (H, W, C) and PyTorch tensors of shape (..., C, H, W), and return the same type; tensors stay on their device.

| Resizer | Size of the result | Aspect ratio |
| ------- | ------------------ | ------------ |
| `FixedScaleResizer` | the image's, times one factor | kept |
| `FixedSizeResizer` | one size | not kept |
| `LongSideResizer` | one length of the longer side | kept |
| `ShortSideResizer` | one length of the shorter side, with an optional limit for the longer | kept |
| `PaddedResizer` | one size, with a border | kept |

## Installation

Requires Python 3.12+.

```bash
uv pip install image-tools --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

```python
from image_tools import FixedScaleResizer, ImageSize, Interpolation, PaddedResizer

half = FixedScaleResizer(scale=0.5, interpolation=Interpolation.AREA).resize(image)  # PIL in, PIL out

resizer = PaddedResizer(size=ImageSize(width=640, height=640), border_value=114.0)
batch = resizer.resize_batch(images)  # PIL images or containers of any sizes -> RGB tensor (B, 3, 640, 640)
```

PIL images and arrays are resized by OpenCV, tensors by PyTorch on their device, so their pixels can differ slightly.

`ImageSize.from_image` reads the size of a PIL image.

Map a point found in a resized image back:

```python
place = resizer.placement(ImageSize(width=1920, height=1080))
x, y = (x - place.left) / place.scale_x, (y - place.top) / place.scale_y
```

Cut boxes out of an `ImageBatch` of `image_container`, with `boxes` as a `Boxes2D` of [Geometry](https://github.com/ry-yoshida-dev/Geometry) and the image of each in `image_indices`:

```python
from image_tools import CropRegions, ImageSize, ResamplingCropper, WholePixelCropper

crops = WholePixelCropper.crop(images, boxes, image_indices)  # unchanged pixels, one (3, h, w) tensor per box

cropper = ResamplingCropper(size=ImageSize(width=192, height=256))
regions = CropRegions.from_boxes(boxes, cropper.size, padding=1.25)
batch = cropper.crop(images, regions, image_indices, images.device)  # (N, 3, 256, 192)
image_points = regions.points_to_image(crop_points, cropper.size)  # (N, K, 2), crop -> image pixels
```

Bring an array in the channel order of OpenCV to the channels an algorithm needs:

```python
from image_tools import ChannelConverter

gray = ChannelConverter.to_grayscale(image)  # grayscale, BGR or BGRA -> (H, W)
color = ChannelConverter.to_bgr(image)  # grayscale, BGR or BGRA -> (H, W, 3)
```

See [resizing](src/image_tools/resizing/README.md), [cropping](src/image_tools/cropping/README.md) and [channels](src/image_tools/channels/README.md).
