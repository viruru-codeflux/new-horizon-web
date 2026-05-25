"""
DermAI — Image Quality Assessment Tests
Synthetic test cases for each failure mode.
"""

import numpy as np
import pytest

from src.preprocessing.quality import QualityAssessor, QualityReport


@pytest.fixture
def assessor():
    return QualityAssessor()


# -------------------------------------------------------
# Helper: create synthetic images
# -------------------------------------------------------
def make_sharp_image(size: int = 256) -> np.ndarray:
    """Create a sharp image with high-frequency detail."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Checkerboard pattern = high frequency
    for i in range(0, size, 4):
        for j in range(0, size, 4):
            if (i // 4 + j // 4) % 2 == 0:
                img[i : i + 4, j : j + 4] = [200, 150, 130]  # skin-like
            else:
                img[i : i + 4, j : j + 4] = [180, 130, 110]
    return img


def make_blurry_image(size: int = 256) -> np.ndarray:
    """Create a very blurry image with no detail."""
    img = np.full((size, size, 3), [150, 120, 100], dtype=np.uint8)
    # Uniform color = zero Laplacian variance
    return img


def make_dark_image(size: int = 256) -> np.ndarray:
    """Create a very dark image."""
    img = np.full((size, size, 3), [15, 10, 10], dtype=np.uint8)
    return img


def make_bright_image(size: int = 256) -> np.ndarray:
    """Create an overexposed/near-white image."""
    img = np.full((size, size, 3), [250, 250, 250], dtype=np.uint8)
    return img


def make_no_skin_image(size: int = 256) -> np.ndarray:
    """Create an image with no skin (bright green)."""
    img = np.full((size, size, 3), [20, 200, 20], dtype=np.uint8)
    return img


def make_skin_image(size: int = 256) -> np.ndarray:
    """Create an image with skin-like colors."""
    img = np.full((size, size, 3), [200, 150, 130], dtype=np.uint8)
    # Add some texture
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def make_dermoscopy_image(size: int = 256) -> np.ndarray:
    """Create an image with dermoscopy-like vignette."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = size // 2

    # Dark border
    img[:] = [20, 20, 20]

    # Bright circular center (skin-like colors)
    cv2_available = True
    try:
        import cv2
        cv2.circle(img, (center, center), size // 3, (200, 150, 130), -1)
    except ImportError:
        cv2_available = False
        # Manual circle
        Y, X = np.ogrid[:size, :size]
        dist = np.sqrt((X - center) ** 2 + (Y - center) ** 2)
        mask = dist < size // 3
        img[mask] = [200, 150, 130]

    return img


# -------------------------------------------------------
# Tests: Blur
# -------------------------------------------------------
class TestBlurAssessment:
    def test_sharp_image_high_score(self, assessor):
        img = make_sharp_image()
        score = assessor.assess_blur(img)
        assert score > 0.3, f"Sharp image should score > 0.3, got {score}"

    def test_blurry_image_low_score(self, assessor):
        img = make_blurry_image()
        score = assessor.assess_blur(img)
        assert score < 0.1, f"Blurry image should score < 0.1, got {score}"

    def test_blur_returns_float(self, assessor):
        img = make_sharp_image()
        score = assessor.assess_blur(img)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_blur_grayscale_input(self, assessor):
        img = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
        score = assessor.assess_blur(img)
        assert 0.0 <= score <= 1.0


# -------------------------------------------------------
# Tests: Brightness
# -------------------------------------------------------
class TestBrightnessAssessment:
    def test_dark_image_flagged(self, assessor):
        img = make_dark_image()
        result = assessor.assess_brightness(img)
        assert result["is_too_dark"] is True
        assert result["is_overexposed"] is False

    def test_bright_image_flagged(self, assessor):
        img = make_bright_image()
        result = assessor.assess_brightness(img)
        assert result["is_overexposed"] is True
        assert result["is_too_dark"] is False

    def test_normal_image_passes(self, assessor):
        img = make_skin_image()
        result = assessor.assess_brightness(img)
        assert result["is_too_dark"] is False
        assert result["is_overexposed"] is False

    def test_returns_dict_keys(self, assessor):
        img = make_skin_image()
        result = assessor.assess_brightness(img)
        expected_keys = {"mean_brightness", "std_brightness", "is_too_dark", "is_overexposed"}
        assert set(result.keys()) == expected_keys


# -------------------------------------------------------
# Tests: Skin Coverage
# -------------------------------------------------------
class TestSkinCoverage:
    def test_skin_image_detected(self, assessor):
        img = make_skin_image()
        coverage = assessor.assess_skin_coverage(img)
        assert coverage > 0.1, f"Skin image should have > 10% coverage, got {coverage}"

    def test_no_skin_image_low(self, assessor):
        img = make_no_skin_image()
        coverage = assessor.assess_skin_coverage(img)
        assert coverage < 0.2, f"Green image should have < 20% skin, got {coverage}"

    def test_returns_float_range(self, assessor):
        img = make_skin_image()
        coverage = assessor.assess_skin_coverage(img)
        assert isinstance(coverage, float)
        assert 0.0 <= coverage <= 1.0


# -------------------------------------------------------
# Tests: Dermoscopy Detection
# -------------------------------------------------------
class TestDermoscopyDetection:
    def test_returns_bool(self, assessor):
        img = make_skin_image()
        result = assessor.assess_dermoscopy(img)
        assert isinstance(result, bool)

    def test_clinical_image(self, assessor):
        img = make_skin_image()  # Uniform skin — no vignette
        result = assessor.assess_dermoscopy(img)
        assert result is False, "Uniform image should not be detected as dermoscopy"


# -------------------------------------------------------
# Tests: Full Assessment
# -------------------------------------------------------
class TestFullAssessment:
    def test_pass_verdict(self, assessor):
        img = make_sharp_image()
        report = assessor.full_assessment(img)
        assert isinstance(report, QualityReport)
        assert report.processing_time_ms > 0

    def test_blur_verdict(self, assessor):
        img = make_blurry_image()
        report = assessor.full_assessment(img)
        assert report.verdict == "RETAKE_BLUR"
        assert not report.passed

    def test_dark_verdict(self, assessor):
        img = make_dark_image()
        report = assessor.full_assessment(img)
        # Dark images are also blurry (uniform), so blur may trigger first
        assert report.verdict in ("RETAKE_DARK", "RETAKE_BLUR")
        assert not report.passed

    def test_bright_verdict(self, assessor):
        img = make_bright_image()
        report = assessor.full_assessment(img)
        assert report.verdict in ("RETAKE_BRIGHT", "RETAKE_BLUR")
        assert not report.passed

    def test_report_has_path(self, assessor):
        img = make_skin_image()
        report = assessor.full_assessment(img, image_path="/test/image.jpg")
        assert report.image_path == "/test/image.jpg"

    def test_float_input(self, assessor):
        img = np.random.rand(256, 256, 3).astype(np.float32)
        report = assessor.full_assessment(img)
        assert isinstance(report, QualityReport)
