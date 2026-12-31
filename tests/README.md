# tests

## Overview

Unit tests of `image_tools`.

## Components

| Component | Description |
| --------- | ----------- |
| [test_channels.py](./test_channels.py) | Conversions between grayscale, BGR and BGRA, and refused shapes. |
| [test_cropping.py](./test_cropping.py) | Crops of both kinds, regions and the maps back to the image, and both sampling libraries against each other. |
| [test_package_import.py](./test_package_import.py) | What importing the package loads, and its public names. |
| [test_placement.py](./test_placement.py) | Sizes, scales and borders of every resizer, and refused settings. |
| [test_resize.py](./test_resize.py) | Pixels of every image type, borders, batches and refused images. |
| [test_size.py](./test_size.py) | Sizes read from images, and refused sides. |
