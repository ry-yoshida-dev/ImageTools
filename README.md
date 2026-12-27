# ImageTools

## Overview

`image_tools` holds what every package that works with images needs, whatever the images are for: `ImageSize`, the validated width and height of an image, and resizing. The resizers take PIL images, the containers of [ImageContainer](https://github.com/ry-yoshida-dev/ImageContainer), NumPy arrays of shape (H, W) or (H, W, C) and PyTorch tensors of shape (..., C, H, W), and return the same type; tensors stay on their device.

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
pip install image-tools --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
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

See [resizing](src/image_tools/resizing/README.md).
