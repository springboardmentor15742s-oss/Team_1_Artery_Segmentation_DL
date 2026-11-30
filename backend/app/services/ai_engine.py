"""AI Inference Engine Service.

Provides a thread-safe, cached singleton inference engine for 2D artery segmentation.
Supports:
- CT Axial Slices: Attention U-Net (default) and Standard U-Net executing on CPU.
- X-ray Angiography Frames: ARCADE U-Net for vessel segmentation and experimental stenosis candidates.
"""
import logging
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from app.ml.config import config
from app.ml.models import build_model
from app.ml.preprocessing import postprocess_prediction, prepare_slice_tensor
from app.ml.xray_geometry import analyze_xray_geometry
from app.ml.xray_preprocessing import (
    normalize_xray_frame,
    postprocess_xray_prediction,
    prepare_xray_tensor,
)

log = logging.getLogger("artery.ai_engine")


class AIEngine:
    """In-memory cached AI inference engine for coronary artery segmentation."""

    _models: dict[str, torch.nn.Module] = {}
    _device: str = "cpu"

    # Canonical aliases mapping for flexible model name lookups
    _MODEL_ALIASES: dict[str, str] = {
        "standard_unet": "unet",
        "att_unet": "attention_unet",
        "attentionunet": "attention_unet",
        "arcade": "arcade_vessel",
        "arcade_unet": "arcade_vessel",
        "arcade_vessel_segmentation": "arcade_vessel",
        "best_segmentation_model": "arcade_vessel",
        "arcade_stenosis_candidate": "arcade_stenosis",
        "stenosis_candidate_model": "arcade_stenosis",
        "stenosis_candidate": "arcade_stenosis",
    }

    @classmethod
    def get_supported_models(cls) -> list[str]:
        return list(config.model.available_models)

    @classmethod
    def validate_arcade_checkpoint(
        cls,
        checkpoint: Any,
        expected_task: str | None = None,
    ) -> dict[str, Any]:
        """Validate metadata and state dictionary structure of an ARCADE checkpoint.

        Ensures checkpoint is a dictionary containing:
        - 'architecture': 'U-Net'
        - 'base_channels': positive integer (expected 16)
        - 'size': input image dimension (expected 128)
        - 'task': 'vessel_segmentation' or 'stenosis_candidate_segmentation'
        - 'dataset': 'ARCADE'
        - 'state_dict': mapping of model parameters
        """
        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Invalid checkpoint format: expected dict, got {type(checkpoint).__name__}"
            )

        if "state_dict" not in checkpoint or not isinstance(checkpoint["state_dict"], dict):
            raise ValueError("Checkpoint is missing valid 'state_dict' parameter mapping.")

        required_keys = ["architecture", "base_channels", "size", "task", "dataset"]
        for key in required_keys:
            if key not in checkpoint:
                raise ValueError(f"Checkpoint is missing required metadata field: '{key}'.")

        arch = str(checkpoint["architecture"]).strip()
        if arch.lower() not in ("u-net", "unet", "arcadeunet", "arcade_unet"):
            raise ValueError(
                f"Unsupported checkpoint architecture: '{checkpoint['architecture']}'."
            )

        base_channels = checkpoint["base_channels"]
        if not isinstance(base_channels, int) or base_channels <= 0:
            raise ValueError(
                f"Invalid checkpoint base_channels: {base_channels} (must be positive integer)."
            )

        if checkpoint["dataset"] != "ARCADE":
            raise ValueError(
                f"Unexpected checkpoint dataset: '{checkpoint['dataset']}' (expected 'ARCADE')."
            )

        task = checkpoint["task"]
        valid_tasks = ("vessel_segmentation", "stenosis_candidate_segmentation")
        if task not in valid_tasks:
            raise ValueError(
                f"Unknown checkpoint task: '{task}'. Valid tasks: {valid_tasks}."
            )

        if expected_task is not None and task != expected_task:
            raise ValueError(
                f"Checkpoint task mismatch: expected '{expected_task}', got '{task}'."
            )

        return checkpoint

    @classmethod
    def load_arcade_checkpoint(
        cls,
        checkpoint_path: str | Path,
        expected_task: str | None = None,
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Safely load an ARCADE model from an explicit checkpoint path with strict validation."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(
                f"ARCADE checkpoint file not found: {path}."
            )

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cls.validate_arcade_checkpoint(ckpt, expected_task=expected_task)

        base_filters = ckpt.get("base_channels", config.model.base_filters)
        model = build_model("arcade_unet", base=base_filters)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        return model, ckpt

    @classmethod
    def load_model(cls, model_name: str = "attention_unet") -> torch.nn.Module:
        """Load and cache model weights in memory on CPU.

        Subsequent calls return the cached model instance immediately.
        Supports:
        - CT models: 'attention_unet', 'unet'
        - X-ray models: 'arcade_vessel', 'arcade_stenosis', 'arcade_unet'
        """
        model_key = model_name.lower().replace("-", "_")
        canonical_name = cls._MODEL_ALIASES.get(model_key, model_key)

        if canonical_name in cls._models:
            if model_key != canonical_name and model_key not in cls._models:
                cls._models[model_key] = cls._models[canonical_name]
            return cls._models[canonical_name]

        if canonical_name not in config.model.checkpoints:
            raise ValueError(
                f"Unsupported model '{model_name}'. Available: {list(config.model.checkpoints.keys())}"
            )

        ckpt_filename = config.model.checkpoints[canonical_name]
        ckpt_path = config.paths.checkpoints_dir / ckpt_filename

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint file not found: {ckpt_path}. Ensure model weights are present."
            )

        log.info("Loading %s checkpoint from %s onto CPU...", canonical_name, ckpt_path.name)
        t0 = time.perf_counter()

        # Handle ARCADE checkpoints
        if canonical_name in ("arcade_vessel", "arcade_stenosis"):
            expected_task = (
                "vessel_segmentation"
                if canonical_name == "arcade_vessel"
                else "stenosis_candidate_segmentation"
            )
            model, _ = cls.load_arcade_checkpoint(ckpt_path, expected_task=expected_task)
        else:
            # CT models (attention_unet, unet)
            model = build_model(canonical_name, base=config.model.base_filters)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            model.load_state_dict(state_dict, strict=True)
            model.eval()

        # CPU thread limits
        torch.set_num_threads(config.hardware.num_threads)

        cls._models[canonical_name] = model
        if model_key != canonical_name:
            cls._models[model_key] = model

        duration = (time.perf_counter() - t0) * 1000.0
        log.info("Successfully loaded and cached %s in %.1f ms", canonical_name, duration)
        return model

    @classmethod
    def preload_defaults(cls) -> None:
        """Pre-load the default Attention U-Net model during application startup."""
        cls.load_model(config.model.default_model)

    @classmethod
    def predict_slice(
        cls,
        slice_data: np.ndarray | Image.Image,
        model_name: str = "attention_unet",
        threshold: float = 0.50,
        source: Literal["raw_hu", "platform_normalized", "image_uint8", "auto"] = "auto",
        return_native_resolution: bool = True,
    ) -> dict[str, Any]:
        """Execute single-slice deep learning inference on axial CT data.

        Parameters:
            slice_data: 2D numpy array or PIL Image representing an axial CT slice.
            model_name: 'attention_unet' (default) or 'unet'.
            threshold: Decision probability threshold tau in [0.0, 1.0].
            source: Source intensity range ('raw_hu', 'platform_normalized', 'image_uint8', 'auto').
            return_native_resolution: Whether to resample outputs back to original slice dimensions.

        Returns:
            Dictionary containing binary masks, probability maps, duration, and metadata.
        """
        model_key = model_name.lower().replace("-", "_")
        canonical_name = cls._MODEL_ALIASES.get(model_key, model_key)
        if canonical_name in ("arcade_vessel", "arcade_stenosis"):
            raise ValueError(
                f"Model '{model_name}' is an X-ray model. "
                "Please use predict_xray_frame() or predict_xray_vessel()."
            )

        if isinstance(slice_data, Image.Image):
            arr = np.asarray(slice_data.convert("L"), dtype=np.float32)
        else:
            arr = np.asarray(slice_data, dtype=np.float32)

        if arr.ndim != 2:
            raise ValueError(f"Inference requires a 2D slice, but got array with shape {arr.shape}")
        if min(arr.shape) < 8:
            raise ValueError(f"Input slice dimensions {arr.shape} are too small for segmentation.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input slice contains NaN or infinite values.")

        # 1. Fetch cached model
        model = cls.load_model(model_name)

        # 2. Input tensor preparation (HU windowing and 128x128 resize)
        tensor, orig_shape = prepare_slice_tensor(arr, source=source)

        # 3. CPU forward pass under torch.inference_mode()
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Post-processing (probability mapping and thresholding)
        target_orig = orig_shape if return_native_resolution else None
        prob_128, mask_128, prob_orig, mask_orig = postprocess_prediction(
            logits, original_shape=target_orig, threshold=threshold
        )

        fg_128 = int((mask_128 > 0).sum())
        fg_native = int((mask_orig > 0).sum()) if mask_orig is not None else fg_128

        return {
            "model_name": model_name,
            "threshold": threshold,
            "device": cls._device,
            "inference_duration_ms": round(inference_time_ms, 2),
            "input_dimensions": {
                "original_shape": [int(s) for s in orig_shape],
                "model_shape": [config.preprocessing.image_size, config.preprocessing.image_size],
            },
            "foreground_pixels_128": fg_128,
            "foreground_pixels_native": fg_native,
            "mask_128": mask_128,
            "probability_map_128": prob_128,
            "mask_native": mask_orig if mask_orig is not None else mask_128,
            "probability_map_native": prob_orig if prob_orig is not None else prob_128,
        }

    @classmethod
    def predict_xray_frame(
        cls,
        frame_data: np.ndarray | Image.Image,
        model_name: str = "arcade_vessel",
        threshold: float = 0.50,
        return_native_resolution: bool = True,
    ) -> dict[str, Any]:
        """Execute single-frame X-ray angiography deep learning inference.

        Parameters:
            frame_data: 2D numpy array or PIL Image representing an X-ray angiography frame.
            model_name: 'arcade_vessel' (default) or 'arcade_stenosis'.
            threshold: Decision probability threshold tau in [0.0, 1.0].
            return_native_resolution: Whether to resample outputs back to original frame dimensions.

        Returns:
            Dictionary containing binary masks, probability maps, duration, and metadata.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}")

        model_key = model_name.lower().replace("-", "_")
        canonical_name = cls._MODEL_ALIASES.get(model_key, model_key)

        if canonical_name == "arcade_stenosis":
            task = "stenosis_candidate_segmentation"
            is_experimental = True
        elif canonical_name in ("arcade_vessel", "arcade_unet"):
            canonical_name = "arcade_vessel"
            task = "vessel_segmentation"
            is_experimental = False
        else:
            raise ValueError(
                f"Unsupported X-ray model '{model_name}'. Available: ['arcade_vessel', 'arcade_stenosis']"
            )

        # 1. Fetch cached model
        model = cls.load_model(canonical_name)

        # 2. Input tensor preparation (frame normalization and 128x128 resize)
        tensor, orig_shape = prepare_xray_tensor(
            frame_data, target_size=config.preprocessing.image_size
        )

        if min(orig_shape) < 8:
            raise ValueError(f"Input frame dimensions {orig_shape} are too small for segmentation.")

        # 3. CPU forward pass under torch.inference_mode()
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor)
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Post-processing (probability mapping and thresholding)
        target_orig = orig_shape if return_native_resolution else None
        prob_128, mask_128, prob_orig, mask_orig = postprocess_xray_prediction(
            logits, original_shape=target_orig, threshold=threshold
        )

        fg_128 = int((mask_128 > 0).sum())
        fg_native = int((mask_orig > 0).sum()) if mask_orig is not None else fg_128

        result = {
            "model_name": canonical_name,
            "modality": "xray",
            "task": task,
            "is_experimental": is_experimental,
            "threshold": threshold,
            "device": cls._device,
            "inference_duration_ms": round(inference_time_ms, 2),
            "input_dimensions": {
                "original_shape": [int(s) for s in orig_shape],
                "model_shape": [config.preprocessing.image_size, config.preprocessing.image_size],
            },
            "foreground_pixels_128": fg_128,
            "foreground_pixels_native": fg_native,
            "mask_128": mask_128,
            "probability_map_128": prob_128,
            "mask_native": mask_orig if mask_orig is not None else mask_128,
            "probability_map_native": prob_orig if prob_orig is not None else prob_128,
        }
        if is_experimental:
            result["clinical_disclaimer"] = (
                "Experimental stenosis candidate segmentation. "
                "Research/screening use only; not for clinical diagnosis or stenosis quantification."
            )
        return result

    @classmethod
    def predict_xray_vessel(
        cls,
        frame_data: np.ndarray | Image.Image,
        threshold: float = 0.50,
        return_native_resolution: bool = True,
    ) -> dict[str, Any]:
        """Execute X-ray angiography vessel segmentation using ArcadeUNet."""
        return cls.predict_xray_frame(
            frame_data=frame_data,
            model_name="arcade_vessel",
            threshold=threshold,
            return_native_resolution=return_native_resolution,
        )

    @classmethod
    def predict_xray_stenosis(
        cls,
        frame_data: np.ndarray | Image.Image,
        threshold: float = 0.50,
        return_native_resolution: bool = True,
    ) -> dict[str, Any]:
        """Execute experimental X-ray stenosis-candidate segmentation using ArcadeUNet.

        NOTE: The stenosis checkpoint is experimental and has previously reported weak
        Dice performance. This method does not claim clinical stenosis detection or accuracy.
        """
        return cls.predict_xray_frame(
            frame_data=frame_data,
            model_name="arcade_stenosis",
            threshold=threshold,
            return_native_resolution=return_native_resolution,
        )

    @classmethod
    def explain_xray_vessel(
        cls,
        frame_data: np.ndarray | Image.Image,
    ) -> dict[str, Any]:
        """Generate a global vessel-segmentation Grad-CAM explanation.

        This is deliberately separate from :meth:`predict_xray_frame`: normal
        inference remains under ``torch.inference_mode()``, while this path
        performs its own gradient-enabled forward pass over ``ArcadeUNet.dec0``.
        The scalar target is the mean sigmoid vessel probability over the model
        output, so this explains the global vessel-segmentation response rather
        than a stenosis diagnosis or a selected lesion.
        """
        model = cls.load_model("arcade_vessel")
        target_layer = getattr(model, "dec0", None)
        if target_layer is None:
            raise RuntimeError("ArcadeUNet.dec0 is unavailable for Grad-CAM.")

        tensor, orig_shape = prepare_xray_tensor(
            frame_data, target_size=config.preprocessing.image_size
        )
        if min(orig_shape) < 8:
            raise ValueError(
                f"Input frame dimensions {orig_shape} are too small for explanation."
            )

        captured: dict[str, torch.Tensor] = {}

        def capture_activation(_module: torch.nn.Module, _inputs: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("Grad-CAM target layer returned a non-tensor output.")
            captured["activation"] = output

        handle = target_layer.register_forward_hook(capture_activation)
        started = time.perf_counter()
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(tensor)
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.ndim != 4
                    or logits.shape[0] != 1
                    or logits.shape[1] != 1
                    or not torch.isfinite(logits).all()
                ):
                    raise RuntimeError(
                        "Grad-CAM model output must be finite logits shaped [1, 1, H, W]."
                    )

                activation = captured.get("activation")
                if (
                    activation is None
                    or activation.ndim != 4
                    or activation.shape[0] != 1
                    or not torch.isfinite(activation).all()
                ):
                    raise RuntimeError(
                        "Grad-CAM target activation must be finite and 4-dimensional."
                    )

                target = torch.sigmoid(logits).mean()
                gradients = torch.autograd.grad(
                    target, activation, retain_graph=False, create_graph=False
                )[0]
                if not torch.isfinite(gradients).all():
                    raise RuntimeError("Grad-CAM gradients contain non-finite values.")

                weights = gradients.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
                cam = torch.nn.functional.interpolate(
                    cam,
                    size=(config.preprocessing.image_size, config.preprocessing.image_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]

            cam_np = cam.detach().cpu().numpy().astype(np.float32)
        finally:
            handle.remove()

        if cam_np.size == 0 or not np.all(np.isfinite(cam_np)):
            raise RuntimeError("Grad-CAM heatmap is empty or contains non-finite values.")
        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max <= cam_min:
            raise ValueError("Grad-CAM heatmap is constant; explanation is unavailable.")
        cam_np = np.clip((cam_np - cam_min) / (cam_max - cam_min), 0.0, 1.0)

        heatmap_native = np.asarray(
            Image.fromarray(cam_np, mode="F").resize(
                (orig_shape[1], orig_shape[0]), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        original = (normalize_xray_frame(frame_data) * 255.0).astype(np.uint8)
        original_rgb = np.repeat(original[..., None], 3, axis=2).astype(np.float32)
        heat_rgb = cls._jet_colormap(heatmap_native)
        overlay = np.clip(original_rgb * 0.55 + heat_rgb * 0.45, 0, 255).astype(np.uint8)

        result = {
            "method": "Grad-CAM",
            "model_name": "arcade_vessel",
            "model_architecture": "ArcadeUNet",
            "target_layer": "dec0",
            "target_type": "vessel_global",
            "target_description": "Mean sigmoid vessel-segmentation output over the model image.",
            "normalization": "per-image min-max",
            "input_dimensions": {
                "original_shape": [int(s) for s in orig_shape],
                "model_shape": [config.preprocessing.image_size, config.preprocessing.image_size],
            },
            "explanation_duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "heatmap_native": heatmap_native,
            "overlay_native": overlay,
        }

        # Geometry is deliberately downstream of Grad-CAM.  If it fails, the
        # neural attribution remains available with an explicit unavailable
        # geometry status rather than being presented as a complete analysis.
        try:
            vessel_prediction = cls.predict_xray_vessel(
                frame_data,
                threshold=0.50,
                return_native_resolution=True,
            )
            geometry = analyze_xray_geometry(
                vessel_prediction["mask_native"],
                image_arr=frame_data,
            )
            result.update(
                geometry_status="success",
                geometry_error=None,
                geometry=geometry,
            )
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            log.warning("X-ray geometry analysis unavailable: %s", exc)
            result.update(
                geometry_status="unavailable",
                geometry_error=str(exc),
                geometry=None,
            )
        return result

    @staticmethod
    def _jet_colormap(values: np.ndarray) -> np.ndarray:
        """Convert normalized [0, 1] values to an RGB jet-like heatmap."""
        values = np.asarray(values, dtype=np.float32)
        red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
        green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
        blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
        return (np.stack((red, green, blue), axis=-1) * 255.0).astype(np.float32)


# Convenience module-level singleton instance
ai_engine = AIEngine
