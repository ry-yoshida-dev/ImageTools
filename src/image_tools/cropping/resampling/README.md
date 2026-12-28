# resampling

## Overview

Regions of images brought to one size in the same step as they are cut out, and points found in the crops mapped back to the image.

## Components

| Component | Description |
| --------- | ----------- |
| [cropper.py](./cropper.py) | `ResamplingCropper`, crops of one size, from regions of any size and position. |
| [regions.py](./regions.py) | `CropRegions`, which part of an image each crop shows, and how to map points back. |
| [options/](./options/README.md) | Choices a cropper is made with: alignment and library. |
| [samplers/](./samplers/README.md) | The computation of the pixels by each library. |
