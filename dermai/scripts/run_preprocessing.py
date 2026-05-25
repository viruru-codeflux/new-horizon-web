"""
DermAI — Preprocessing CLI Tool
Run the full preprocessing pipeline on a single image and save the results.
Usage: python scripts/run_preprocessing.py --image path/to/image.jpg --output-dir results/
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# Add project root to path so we can import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.segmentation import IntelligentPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_preprocessing")


def parse_args():
    parser = argparse.ArgumentParser(description="DermAI Preprocessing Tool")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="preprocessing_results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--seg-model", type=str, default=None, help="Path to segmentation model weights"
    )
    parser.add_argument(
        "--det-model", type=str, default=None, help="Path to detection model weights"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing image: {image_path}")

    # 1. Initialize Preprocessor
    preprocessor = IntelligentPreprocessor(
        segmentation_model_path=args.seg_model,
        detection_model_path=args.det_model,
    )

    # 2. Run Pipeline
    try:
        result = preprocessor.process(image_path)
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        return

    # 3. Print Report
    print("\n" + "=" * 50)
    print("PREPROCESSING REPORT")
    print("=" * 50)
    print(f"Image: {image_path.name}")
    if result.quality_report:
        print(f"Quality Verdict: {result.quality_report.verdict}")
        print(f"  - Blurry: {result.quality_report.is_blurry}")
        print(f"  - Dark: {result.quality_report.is_dark}")
        print(f"  - Skin Coverage: {result.quality_report.skin_coverage:.2%}")
    
    if result.lesion_bbox:
        bbox = result.lesion_bbox
        print(f"Lesion Detection: [{bbox.x1}, {bbox.y1}, {bbox.x2}, {bbox.y2}] (conf={bbox.confidence:.2f})")
    
    print("\nTimings (ms):")
    for step, t in result.time_per_step.items():
        print(f"  - {step:18}: {t:>8.2f}")
    print(f"  - TOTAL             : {result.total_time_ms:>8.2f}")
    print("=" * 50 + "\n")

    # 4. Save results
    # a. Segmentation mask
    if result.segmentation_mask is not None:
        cv2.imwrite(str(output_dir / "mask.png"), result.segmentation_mask)
        logger.info(f"Saved mask to {output_dir / 'mask.png'}")

    # b. Processed scales (save the numpy images)
    for scale_name, scale_data in result.scales_dict.items():
        # Scale data contains 'numpy_image' (uint8 RGB)
        img_bgr = cv2.cvtColor(scale_data["numpy_image"], cv2.COLOR_RGB2BGR)
        filename = f"scale_{scale_name}.jpg"
        cv2.imwrite(str(output_dir / filename), img_bgr)
        logger.info(f"Saved scale '{scale_name}' to {output_dir / filename}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
