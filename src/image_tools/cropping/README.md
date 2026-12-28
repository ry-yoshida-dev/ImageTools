# cropping

## Overview

Cutting boxes out of images, for models that look at one object at a time.

## Components

| Component | Description |
| --------- | ----------- |
| [whole_pixel.py](./whole_pixel.py) | `WholePixelCropper`, the unchanged pixels of each box, in the size of the box. |
| [resampling/](./resampling/README.md) | `ResamplingCropper`, crops of one size, and the way back to the image. |
