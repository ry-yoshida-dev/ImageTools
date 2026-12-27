# resizers

## Overview

One resizer for each rule that decides the size an image gets.

## Components

| Component | Description |
| --------- | ----------- |
| [fixed_scale.py](./fixed_scale.py) | `FixedScaleResizer`, by the same factor for every image. |
| [fixed_size.py](./fixed_size.py) | `FixedSizeResizer`, stretched to one size. |
| [long_side.py](./long_side.py) | `LongSideResizer`, to one length of the longer side. |
| [short_side.py](./short_side.py) | `ShortSideResizer`, to one length of the shorter side, with an optional limit for the longer. |
| [padded.py](./padded.py) | `PaddedResizer`, to one size with the aspect ratio kept and a border on the rest. |
