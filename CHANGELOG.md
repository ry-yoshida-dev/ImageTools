# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.2.1] - 2026-12-28

### Fixed

- `WholePixelCropper.crop` raises `IndexError` for a negative image index, which cropped the box out of the images
  counted from the last.

## [0.2.0] - 2026-12-28

### Added

- `WholePixelCropper`, which cuts boxes out of images without resizing them.
- `ResamplingCropper`, `CropRegions`, `CropAlignment`, `SamplingLibrary`, `OpenCvSampler` and `TorchSampler`, moved here
  from `pose_estimation.input_sampling`: regions of images brought to one size, and points mapped back.

### Changed

- `geometry` is installed, whose `Boxes2D` holds the boxes to crop.

## [0.1.1] - 2026-12-28

### Fixed

- `from image_tools import ImageSize` loads neither PyTorch nor OpenCV; the resizers load them on first use.

## [0.1.0] - 2026-12-28

### Added

- `ImageSize`, moved here from the package `image-size`.
- `FixedScaleResizer`, `FixedSizeResizer`, `LongSideResizer`, `ShortSideResizer` and `PaddedResizer`, for PIL images, the
  containers of `image_container`, NumPy arrays and PyTorch tensors.
- `ImagePlacement`, which maps coordinates between an image and its resized version.
