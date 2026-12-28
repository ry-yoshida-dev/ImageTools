# samplers

## Overview

The pixels of crops of one size, computed by each `SamplingLibrary`.

## Components

| Component | Description |
| --------- | ----------- |
| [torch.py](./torch.py) | `TorchSampler`, on the device of the images, all crops of all images in one call. |
| [opencv.py](./opencv.py) | `OpenCvSampler`, on the host, one `cv2.warpAffine` call per crop. |
