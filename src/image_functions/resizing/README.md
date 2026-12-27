# resizing

## Overview

Resizing of images by a rule. A resizer is a dataclass of its rule; `resize` takes a PIL image, a container of `image_container`, a NumPy array or a PyTorch tensor and returns the same type, `resize_batch` makes one batch of images of any sizes, and `placement` tells how to map coordinates such as boxes between the image and its resized version.

## Components

| Component | Description |
| --------- | ----------- |
| [resizer.py](./resizer.py) | `ImageResizer`, the abstract base class. |
| [resizers/](./resizers/README.md) | A resizer for each rule. |
| [placement.py](./placement.py) | `ImagePlacement`, where an image lies in its resized version. |
| [interpolation.py](./interpolation.py) | `Interpolation`, how pixels are computed. |
| [pil_pixels.py](./pil_pixels.py) | `PILPixels`, the pixels of PIL images as arrays, and back. |
| [size_rounding.py](./size_rounding.py) | `SizeRounding`, how a side becomes a whole number of pixels. |
| [content_position.py](./content_position.py) | `ContentPosition`, where an image lies in a larger frame. |
