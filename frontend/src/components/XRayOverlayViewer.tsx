import { useEffect, useState } from "react";
import type { XRayAnalysisResult } from "../api/types";
import { tintGrayscaleMask } from "../utils/xrayOverlay";
import Icon from "./Icon";

interface XRayOverlayViewerProps {
  previewUrl: string | null;
  fileName: string | null;
  result: XRayAnalysisResult | null;
  analyzing: boolean;
}

const VESSEL_COLOR: [number, number, number] = [0, 210, 255]; // Cyan
const STENOSIS_COLOR: [number, number, number] = [255, 82, 82]; // Coral red (experimental)

export default function XRayOverlayViewer({
  previewUrl,
  fileName,
  result,
  analyzing,
}: XRayOverlayViewerProps) {
  const [showVessel, setShowVessel] = useState(true);
  const [showStenosis, setShowStenosis] = useState(true);
  const [vesselOpacity, setVesselOpacity] = useState(0.65);
  const [stenosisOpacity, setStenosisOpacity] = useState(0.75);

  const [vesselOverlayUrl, setVesselOverlayUrl] = useState<string | null>(null);
  const [stenosisOverlayUrl, setStenosisOverlayUrl] = useState<string | null>(null);
  const [renderError, setRenderError] = useState("");

  useEffect(() => {
    if (!result) {
      setVesselOverlayUrl(null);
      setStenosisOverlayUrl(null);
      setRenderError("");
      return;
    }

    const ctrl = new AbortController();
    setRenderError("");

    Promise.all([
      tintGrayscaleMask(result.vessel_segmentation.mask_png_base64, VESSEL_COLOR, ctrl.signal),
      tintGrayscaleMask(result.stenosis_candidate.mask_png_base64, STENOSIS_COLOR, ctrl.signal),
    ])
      .then(([vesselUrl, stenosisUrl]) => {
        setVesselOverlayUrl(vesselUrl);
        setStenosisOverlayUrl(stenosisUrl);
      })
      .catch((err: Error) => {
        if (err.name !== "AbortError") {
          setRenderError(err.message || "Could not decode overlay masks.");
        }
      });

    return () => ctrl.abort();
  }, [result]);

  return (
    <div className="viewer">
      <div className="viewer-toolbar">
        <strong>X-ray angiography review</strong>
        <span>
          {fileName ?? "No frame selected"}
          {result ? ` · ${result.original_dimensions.width} × ${result.original_dimensions.height} px` : ""}
        </span>
      </div>

      <div className="viewer-screen">
        {previewUrl ? (
          <div className="xray-canvas-frame">
            <img
              src={previewUrl}
              alt={fileName ? `Uploaded X-ray angiography: ${fileName}` : "Uploaded X-ray angiography"}
              className="xray-base-img"
            />
            {result && showVessel && vesselOverlayUrl && (
              <img
                src={vesselOverlayUrl}
                alt="Coronary vessel segmentation overlay"
                className="xray-overlay-img"
                style={{ opacity: vesselOpacity }}
              />
            )}
            {result && showStenosis && stenosisOverlayUrl && (
              <img
                src={stenosisOverlayUrl}
                alt="Experimental stenosis-candidate overlay"
                className="xray-overlay-img"
                style={{ opacity: stenosisOpacity }}
              />
            )}
          </div>
        ) : (
          <div className="viewer-placeholder">
            <Icon name="image" />
            <strong>No X-ray frame loaded</strong>
            <span>Upload a PNG, JPEG, BMP, or TIFF coronary angiogram to preview and run ARCADE analysis.</span>
          </div>
        )}
      </div>

      {analyzing && (
        <p className="hint" role="status">Running ARCADE vessel and experimental stenosis-candidate inference…</p>
      )}
      {renderError && <p className="panel panel-error" role="alert">{renderError}</p>}

      {result && (
        <>
          <div className="viewer-controls xray-overlay-controls">
            <div className="xray-control-group">
              <button
                type="button"
                className={`btn btn-secondary ${showVessel ? "active-toggle" : ""}`}
                aria-pressed={showVessel}
                onClick={() => setShowVessel((v) => !v)}
              >
                <span className="legend-swatch xray-vessel-swatch" />
                {showVessel ? "Hide Vessel" : "Show Vessel"}
              </button>
              <label className="grow">
                Vessel opacity ({Math.round(vesselOpacity * 100)}%)
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={vesselOpacity}
                  disabled={!showVessel}
                  onChange={(e) => setVesselOpacity(Number(e.target.value))}
                />
              </label>
            </div>

            <div className="xray-control-group">
              <button
                type="button"
                className={`btn btn-secondary ${showStenosis ? "active-toggle" : ""}`}
                aria-pressed={showStenosis}
                onClick={() => setShowStenosis((v) => !v)}
              >
                <span className="legend-swatch xray-stenosis-swatch" />
                {showStenosis ? "Hide Stenosis (Exp.)" : "Show Stenosis (Exp.)"}
              </button>
              <label className="grow">
                Stenosis opacity ({Math.round(stenosisOpacity * 100)}%)
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={stenosisOpacity}
                  disabled={!showStenosis}
                  onChange={(e) => setStenosisOpacity(Number(e.target.value))}
                />
              </label>
            </div>
          </div>

          <div className="viewer-legend">
            <span><i className="legend-swatch xray-vessel-swatch" /> Vessel segmentation (ARCADE U-Net)</span>
            <span>
              <i className="legend-swatch xray-stenosis-swatch" /> Stenosis candidate
              <strong className="experimental-tag">Experimental</strong>
            </span>
          </div>
        </>
      )}
    </div>
  );
}
