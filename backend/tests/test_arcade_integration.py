"""Unit and Integration Tests for ARCADE Model & Checkpoint Integration.

Phase 1 Verification:
1. Separate checkpoint paths configuration for vessel and experimental stenosis-candidate models.
2. Checkpoint metadata validation and strict state-dict loading.
3. Model caching in AIEngine for ARCADE models.
4. Input validation and error handling (dimensions, NaN, negative values, thresholds, mismatched tasks).
5. X-ray inference using ArcadeUNet and xray_preprocessing on synthetic inputs and real ARCADE images.
6. Preservation of existing CT inference methods and functionality.
7. Clear distinction and disclaimers for experimental stenosis-candidate model.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.ml.config import config
from app.ml.models.arcade_unet import ArcadeUNet
from app.services.ai_engine import ai_engine

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# =====================================================================
# 1. Checkpoint Presence & Configuration Tests
# =====================================================================

def test_arcade_checkpoints_presence_and_paths():
    """Verify separate checkpoint paths exist and point to valid weight files."""
    vessel_path = config.paths.arcade_vessel_checkpoint
    stenosis_path = config.paths.arcade_stenosis_checkpoint

    assert vessel_path.exists(), f"Missing vessel checkpoint at {vessel_path}"
    assert stenosis_path.exists(), f"Missing stenosis candidate checkpoint at {stenosis_path}"

    # Check that they are separate files with non-trivial size (> 5 MB)
    assert vessel_path.stat().st_size > 5_000_000, "Vessel checkpoint file size suspiciously small"
    assert stenosis_path.stat().st_size > 5_000_000, "Stenosis candidate checkpoint file size suspiciously small"

    # Verify config references
    assert config.model.arcade_vessel_checkpoint == "best_segmentation_model.pt"
    assert config.model.arcade_stenosis_checkpoint == "stenosis_candidate_model.pt"
    assert "arcade_vessel" in config.model.checkpoints
    assert "arcade_stenosis" in config.model.checkpoints


# =====================================================================
# 2. Checkpoint Metadata Validation Tests
# =====================================================================

def test_arcade_checkpoint_metadata_valid():
    """Verify metadata structure and task annotation of real checkpoints."""
    vessel_ckpt = torch.load(
        config.paths.arcade_vessel_checkpoint, map_location="cpu", weights_only=True
    )
    validated_vessel = ai_engine.validate_arcade_checkpoint(
        vessel_ckpt, expected_task="vessel_segmentation"
    )
    assert validated_vessel["task"] == "vessel_segmentation"
    assert validated_vessel["dataset"] == "ARCADE"
    assert validated_vessel["architecture"] == "U-Net"
    assert validated_vessel["base_channels"] == 16
    assert validated_vessel["size"] == 128

    stenosis_ckpt = torch.load(
        config.paths.arcade_stenosis_checkpoint, map_location="cpu", weights_only=True
    )
    validated_stenosis = ai_engine.validate_arcade_checkpoint(
        stenosis_ckpt, expected_task="stenosis_candidate_segmentation"
    )
    assert validated_stenosis["task"] == "stenosis_candidate_segmentation"
    assert validated_stenosis["dataset"] == "ARCADE"
    assert validated_stenosis["architecture"] == "U-Net"
    assert validated_stenosis["base_channels"] == 16
    assert validated_stenosis["size"] == 128


def test_arcade_checkpoint_metadata_validation_errors():
    """Verify validation fails appropriately for corrupted or invalid checkpoint metadata."""
    # 1. Non-dict input
    with pytest.raises(ValueError, match="Invalid checkpoint format"):
        ai_engine.validate_arcade_checkpoint(["not", "a", "dict"])

    # 2. Missing state_dict
    with pytest.raises(ValueError, match="missing valid 'state_dict'"):
        ai_engine.validate_arcade_checkpoint({"architecture": "U-Net"})

    # 3. Missing required metadata field
    incomplete_ckpt = {
        "architecture": "U-Net",
        "base_channels": 16,
        "size": 128,
        # missing task and dataset
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="missing required metadata field"):
        ai_engine.validate_arcade_checkpoint(incomplete_ckpt)

    # 4. Unsupported architecture
    bad_arch_ckpt = {
        "architecture": "ResNet50",
        "base_channels": 16,
        "size": 128,
        "task": "vessel_segmentation",
        "dataset": "ARCADE",
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="Unsupported checkpoint architecture"):
        ai_engine.validate_arcade_checkpoint(bad_arch_ckpt)

    # 5. Invalid base_channels
    bad_channels_ckpt = {
        "architecture": "U-Net",
        "base_channels": -16,
        "size": 128,
        "task": "vessel_segmentation",
        "dataset": "ARCADE",
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="Invalid checkpoint base_channels"):
        ai_engine.validate_arcade_checkpoint(bad_channels_ckpt)

    # 6. Unexpected dataset
    bad_dataset_ckpt = {
        "architecture": "U-Net",
        "base_channels": 16,
        "size": 128,
        "task": "vessel_segmentation",
        "dataset": "ImageCAS",
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="Unexpected checkpoint dataset"):
        ai_engine.validate_arcade_checkpoint(bad_dataset_ckpt)

    # 7. Unknown task
    bad_task_ckpt = {
        "architecture": "U-Net",
        "base_channels": 16,
        "size": 128,
        "task": "calcium_scoring",
        "dataset": "ARCADE",
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="Unknown checkpoint task"):
        ai_engine.validate_arcade_checkpoint(bad_task_ckpt)

    # 8. Expected task mismatch
    vessel_ckpt = {
        "architecture": "U-Net",
        "base_channels": 16,
        "size": 128,
        "task": "vessel_segmentation",
        "dataset": "ARCADE",
        "state_dict": {},
    }
    with pytest.raises(ValueError, match="Checkpoint task mismatch"):
        ai_engine.validate_arcade_checkpoint(
            vessel_ckpt, expected_task="stenosis_candidate_segmentation"
        )


# =====================================================================
# 3. Strict State Dictionary Loading Tests
# =====================================================================

def test_strict_state_dict_loading():
    """Verify that state_dict is loaded strictly and fails when keys mismatch."""
    vessel_path = config.paths.arcade_vessel_checkpoint
    model, ckpt = ai_engine.load_arcade_checkpoint(vessel_path)

    assert isinstance(model, ArcadeUNet)
    assert not model.training, "Model should be set to eval mode"

    # Strict loading failure on missing key
    corrupted_state_dict = dict(ckpt["state_dict"])
    corrupted_state_dict.pop("head.weight")

    test_model = ArcadeUNet(base=16)
    with pytest.raises(RuntimeError, match="Missing key"):
        test_model.load_state_dict(corrupted_state_dict, strict=True)

    # Strict loading failure on unexpected extra key
    extra_state_dict = dict(ckpt["state_dict"])
    extra_state_dict["extra_unwanted_layer.weight"] = torch.zeros(10)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        test_model.load_state_dict(extra_state_dict, strict=True)


# =====================================================================
# 4. AIEngine Model Loading & Caching Tests
# =====================================================================

def test_ai_engine_load_arcade_models_and_caching():
    """Verify loading via AIEngine and in-memory singleton caching."""
    # 1. Load vessel model
    model_vessel = ai_engine.load_model("arcade_vessel")
    assert isinstance(model_vessel, ArcadeUNet)
    assert not model_vessel.training

    # Cache check
    model_vessel_2 = ai_engine.load_model("arcade_vessel")
    assert model_vessel is model_vessel_2, "arcade_vessel must be cached"

    # Alias check: 'arcade_unet' should resolve to vessel model
    model_alias = ai_engine.load_model("arcade_unet")
    assert model_alias is model_vessel, "arcade_unet alias must resolve to cached vessel model"

    # 2. Load stenosis candidate model
    model_stenosis = ai_engine.load_model("arcade_stenosis")
    assert isinstance(model_stenosis, ArcadeUNet)
    assert not model_stenosis.training
    assert model_stenosis is not model_vessel, "Vessel and stenosis models must be distinct instances"

    # Cache check for stenosis
    model_stenosis_2 = ai_engine.load_model("arcade_stenosis")
    assert model_stenosis is model_stenosis_2, "arcade_stenosis must be cached"


# =====================================================================
# 5. X-ray Inference Tests on Synthetic Inputs
# =====================================================================

def test_predict_xray_vessel_synthetic():
    """Verify vessel inference output contract on synthetic 2D array and PIL Image."""
    dummy_frame = np.random.uniform(0.0, 255.0, size=(256, 256)).astype(np.float32)

    res = ai_engine.predict_xray_vessel(dummy_frame, threshold=0.50)

    assert res["model_name"] == "arcade_vessel"
    assert res["modality"] == "xray"
    assert res["task"] == "vessel_segmentation"
    assert res["is_experimental"] is False
    assert res["threshold"] == 0.50
    assert res["device"] == "cpu"
    assert res["inference_duration_ms"] > 0

    assert res["probability_map_128"].shape == (128, 128)
    assert res["mask_128"].shape == (128, 128)
    assert res["probability_map_128"].min() >= 0.0
    assert res["probability_map_128"].max() <= 1.0

    # Binary mask must contain only 0 and 255
    unique_vals = set(np.unique(res["mask_128"]))
    assert unique_vals.issubset({0, 255})

    # Native resolution output check
    assert res["mask_native"].shape == (256, 256)
    assert res["probability_map_native"].shape == (256, 256)

    # Test PIL Image input
    pil_frame = Image.fromarray(dummy_frame.astype(np.uint8))
    res_pil = ai_engine.predict_xray_vessel(pil_frame, threshold=0.50)
    assert res_pil["input_dimensions"]["original_shape"] == [256, 256]


def test_predict_xray_stenosis_synthetic():
    """Verify stenosis-candidate inference output contract and experimental disclaimer."""
    dummy_frame = np.random.uniform(0.0, 255.0, size=(128, 128)).astype(np.float32)

    res = ai_engine.predict_xray_stenosis(dummy_frame, threshold=0.50)

    assert res["model_name"] == "arcade_stenosis"
    assert res["modality"] == "xray"
    assert res["task"] == "stenosis_candidate_segmentation"
    assert res["is_experimental"] is True
    assert "clinical_disclaimer" in res
    assert "Experimental" in res["clinical_disclaimer"]
    assert res["probability_map_128"].shape == (128, 128)
    assert res["mask_128"].shape == (128, 128)


# =====================================================================
# 6. Real ARCADE Image Inference Tests
# =====================================================================

def test_inference_on_real_arcade_images():
    """Run actual inference on real ARCADE angiography frames for both models."""
    sample_path = FIXTURES_DIR / "arcade_sample_1.png"
    syntax_path = FIXTURES_DIR / "arcade_syntax_sample_1.png"

    image_paths = [p for p in (sample_path, syntax_path) if p.exists()]
    if not image_paths:
        pytest.skip("No real ARCADE test image available in fixtures.")

    for test_image_path in image_paths:
        img = Image.open(test_image_path)
        img_arr = np.array(img)
        orig_shape = img_arr.shape

        # 1. Run Vessel Segmentation
        res_vessel = ai_engine.predict_xray_vessel(img, threshold=0.50)

        assert res_vessel["model_name"] == "arcade_vessel"
        assert res_vessel["task"] == "vessel_segmentation"
        assert res_vessel["is_experimental"] is False
        assert res_vessel["input_dimensions"]["original_shape"] == list(orig_shape)
        assert res_vessel["mask_native"].shape == orig_shape
        assert res_vessel["probability_map_native"].shape == orig_shape
        assert res_vessel["inference_duration_ms"] > 0
        assert res_vessel["foreground_pixels_native"] > 0, "Vessel model should segment vessels"

        # 2. Run Stenosis Candidate Segmentation
        res_stenosis = ai_engine.predict_xray_stenosis(img, threshold=0.50)

        assert res_stenosis["model_name"] == "arcade_stenosis"
        assert res_stenosis["task"] == "stenosis_candidate_segmentation"
        assert res_stenosis["is_experimental"] is True
        assert "clinical_disclaimer" in res_stenosis
        assert res_stenosis["input_dimensions"]["original_shape"] == list(orig_shape)
        assert res_stenosis["mask_native"].shape == orig_shape
        assert res_stenosis["inference_duration_ms"] > 0

        # Output benchmark logging
        print(f"\n[Real ARCADE Image: {test_image_path.name}]")
        print(f"  Input Shape: {orig_shape}")
        print(
            f"  Vessel Model: {res_vessel['foreground_pixels_native']} foreground pixels "
            f"in {res_vessel['inference_duration_ms']:.1f} ms"
        )
        print(
            f"  Stenosis Model: {res_stenosis['foreground_pixels_native']} foreground pixels "
            f"in {res_stenosis['inference_duration_ms']:.1f} ms (Experimental candidate detection)"
        )


# =====================================================================
# 7. Error Handling & Contract Enforcement Tests
# =====================================================================

def test_xray_inference_error_handling():
    """Verify robust error handling for invalid inputs, models, and parameters."""
    valid_frame = np.ones((128, 128), dtype=np.float32) * 100.0

    # 1. Invalid threshold
    with pytest.raises(ValueError, match="Threshold must be between"):
        ai_engine.predict_xray_frame(valid_frame, threshold=-0.1)

    with pytest.raises(ValueError, match="Threshold must be between"):
        ai_engine.predict_xray_frame(valid_frame, threshold=1.5)

    # 2. Unsupported X-ray model
    with pytest.raises(ValueError, match="Unsupported X-ray model"):
        ai_engine.predict_xray_frame(valid_frame, model_name="resnet50")

    # 3. NaN in input frame
    with pytest.raises(ValueError, match="NaN or infinite"):
        bad_nan = valid_frame.copy()
        bad_nan[10, 10] = np.nan
        ai_engine.predict_xray_vessel(bad_nan)

    # 4. Negative pixel values in input frame
    with pytest.raises(ValueError, match="non-negative"):
        bad_neg = valid_frame.copy()
        bad_neg[5, 5] = -10.0
        ai_engine.predict_xray_vessel(bad_neg)

    # 5. Invalid frame dimensions (1D or 4D)
    with pytest.raises(ValueError, match="Expected a 2D grayscale frame"):
        ai_engine.predict_xray_vessel(np.ones(100, dtype=np.float32))

    # 6. Dimensions too small (< 8)
    with pytest.raises(ValueError, match="too small"):
        ai_engine.predict_xray_vessel(np.ones((6, 6), dtype=np.float32))

    # 7. Calling CT predict_slice with X-ray model name raises helpful error
    with pytest.raises(ValueError, match="is an X-ray model"):
        ai_engine.predict_slice(valid_frame, model_name="arcade_vessel")

    with pytest.raises(ValueError, match="is an X-ray model"):
        ai_engine.predict_slice(valid_frame, model_name="arcade_stenosis")


# =====================================================================
# 8. Preservation of CT Inference Tests
# =====================================================================

def test_ct_inference_fully_preserved():
    """Verify that existing CT inference methods continue to work normally."""
    dummy_ct = np.random.uniform(-100.0, 700.0, size=(128, 128)).astype(np.float32)

    res_att = ai_engine.predict_slice(dummy_ct, model_name="attention_unet", threshold=0.50)
    assert res_att["model_name"] == "attention_unet"
    assert res_att["mask_128"].shape == (128, 128)

    res_unet = ai_engine.predict_slice(dummy_ct, model_name="unet", threshold=0.50)
    assert res_unet["model_name"] == "unet"
    assert res_unet["mask_128"].shape == (128, 128)
