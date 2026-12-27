import subprocess
import sys

import pytest

import image_tools


def test_image_size_loads_neither_pytorch_nor_opencv() -> None:
    code: str = "import sys; from image_tools import ImageSize; print(sorted({'torch', 'cv2'} & set(sys.modules)))"
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_every_public_name_can_be_imported() -> None:
    assert all(getattr(image_tools, name) is not None for name in image_tools.__all__)
    with pytest.raises(AttributeError, match="Missing"):
        _ = getattr(image_tools, "Missing")  # noqa: B009
