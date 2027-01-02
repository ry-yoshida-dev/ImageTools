# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.4.0] - 2027-01-01

### Added

- `ChannelConverter`: grayscale, BGR and BGRA arrays to grayscale or BGR, moved here from ImageKeypoint.

## [0.3.0] - 2026-12-28

### Changed

- **Breaking:** `WholePixelCropper.crop` raises `ValueError` for boxes with coordinates that are not numbers, which gave
  the pixel at the top left of the image.
- **Breaking:** `ResamplingCropper.crop` raises `IndexError` for image indices on the CPU without an image. An index of -1
  gave a crop of the last image with OpenCV and an empty one with PyTorch.

### Fixed

- `TorchSampler` reads the pixels of crops straight from the images. It copied all images into one `float32` canvas, four
  times their memory, whose height cost precision: crops of the last of 500 images were off by up to 7 gray levels.
- `WholePixelCropper.crop` took the wrong image for boxes of half precision, from index 257 with `bfloat16` and 2049 with
  `float16`.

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
