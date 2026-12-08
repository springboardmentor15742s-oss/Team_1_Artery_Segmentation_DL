import { useEffect, useState, type ChangeEvent } from "react";
import { api, ApiError } from "../api/client";
import type { XRayAnalysisResult, XRayExplainResult } from "../api/types";
import { useAuth } from "../auth";
import XRayOverlayViewer from "../components/XRayOverlayViewer";
import { base64PngToDataUri } from "../utils/xrayOverlay";

const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"];
const MAX_CLIENT_UPLOAD_MB = 50;

function formatError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 401) return "Your session has expired. Please log in again.";
    if (err.status === 403) {
      return "Access denied (403): only clinician, researcher, or administrator accounts can run X-ray analysis.";
    }
    if (err.status === 413) return "Uploaded image exceeds the server size limit.";
    return err.message;
  }
  if (err instanceof TypeError) {
    return "Network error: unable to reach the backend server. Please verify the API is running.";
  }
  return err instanceof Error ? err.message : "X-ray analysis failed.";
}

function XaiImage({ src, alt }: { src: string | null | undefined; alt: string }) {
  if (!src) return null;
  return (
    <div className="xai-card">
      <strong>{alt}</strong>
      <img className="xai-image" src={base64PngToDataUri(src)} alt={alt} />
    </div>
  );
}

export function XaiSection({ explanation }: { explanation: XRayExplainResult }) {
  const geometry = explanation.geometry;
  return (
    <section className="xai-panel">
      <div className="section-head">
        <div>
          <h2>Explainability and geometry</h2>
          <p className="hint">Native-resolution visualizations aligned to the uploaded X-ray.</p>
        </div>
        <span className="status-badge analyzed">{explanation.explanation_duration_ms.toFixed(1)} ms</span>
      </div>
      <div className="xai-notice"><strong>Neural Grad-CAM:</strong> attribution for the global vessel-probability target. Geometry views are derived from the vessel mask and are not neural attributions.</div>
      <div className="xai-meta-grid">
        <div><span>Method</span><strong>{explanation.method}</strong></div>
        <div><span>Model</span><strong>{explanation.model_name} · {explanation.model_architecture}</strong></div>
        <div><span>Target layer</span><strong>{explanation.target_layer}</strong></div>
        <div><span>Target type</span><strong>{explanation.target_type}</strong></div>
        <div><span>Target</span><strong>{explanation.target_description}</strong></div>
        <div><span>Normalization</span><strong>{explanation.normalization}</strong></div>
      </div>

      <h3>Grad-CAM · neural-network attribution</h3>
      <div className="xai-grid">
        <XaiImage src={explanation.heatmap_png_base64} alt="Grad-CAM heatmap" />
        <XaiImage src={explanation.overlay_png_base64} alt="Grad-CAM original-image overlay" />
      </div>

      <div className={`xai-status ${explanation.geometry_status === "success" ? "" : "xai-status-unavailable"}`} role="status">
        <strong>Geometry status: {explanation.geometry_status}</strong>
        {explanation.geometry_error && <span> {explanation.geometry_error}</span>}
      </div>

      {geometry && explanation.geometry_status === "success" && (
        <>
          <h3>Geometry-derived narrowing candidates</h3>
          <p className="hint">These experimental candidates come from vessel-mask geometry. They are not confirmed stenosis diagnoses.</p>
          <div className="xai-grid">
            <XaiImage src={explanation.centerline_overlay_png_base64} alt="Centerline overlay" />
            <XaiImage src={explanation.candidate_heatmap_png_base64} alt="Experimental candidate heatmap" />
            <XaiImage src={explanation.candidate_localization_png_base64} alt="Candidate-localization overlay" />
          </div>
          <div className="xai-meta-grid">
            <div><span>Mask shape</span><strong>{geometry.mask_shape.join(" × ")} px</strong></div>
            <div><span>Geometry method</span><strong>{geometry.geometry_method}</strong></div>
            <div><span>Centerline status</span><strong>{geometry.centerline_status}</strong></div>
            <div><span>Components</span><strong>{geometry.mask_components} mask / {geometry.centerline_components} centerline</strong></div>
            <div><span>Topology</span><strong>{geometry.endpoints} endpoints · {geometry.branchpoints} branchpoints</strong></div>
            <div><span>Candidate pixels</span><strong>{geometry.candidate_pixels}</strong></div>
            <div><span>Reference percentile</span><strong>{geometry.reference_percentile.toFixed(1)}%</strong></div>
            <div><span>Narrowing fraction</span><strong>{geometry.narrowing_radius_fraction.toFixed(2)}</strong></div>
            <div><span>Aggregate reference radius</span><strong>{geometry.aggregate_reference_radius_px == null ? "Unavailable" : `${geometry.aggregate_reference_radius_px.toFixed(2)} px`}</strong></div>
            <div><span>Minimum centerline length</span><strong>{geometry.min_centerline_pixels} px</strong></div>
            <div><span>Physical calibration</span><strong>{geometry.physical_measurements_available ? "Available" : "Not available"}</strong></div>
          </div>
          <details className="xai-details"><summary>Component radius profiles</summary><pre className="xai-json">{JSON.stringify(geometry.component_profiles, null, 2)}</pre></details>
          <details className="xai-details"><summary>Candidate regions and topology interpretation</summary><p className="hint">{geometry.branchpoint_interpretation}</p><pre className="xai-json">{JSON.stringify(geometry.candidate_regions, null, 2)}</pre></details>
          <p className="xai-disclaimer">{geometry.explainability_distinction} {geometry.disclaimer}</p>
        </>
      )}
      <p className="xai-disclaimer">{explanation.disclaimer}</p>
    </section>
  );
}

export default function XRayAnalysis() {
  const { canWrite } = useAuth();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<XRayAnalysisResult | null>(null);
  const [xaiLoading, setXaiLoading] = useState(false);
  const [xaiError, setXaiError] = useState("");
  const [xaiResult, setXaiResult] = useState<XRayExplainResult | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setError("");
    setResult(null);
    setXaiResult(null);
    setXaiError("");

    const ext = file.name.includes(".") ? file.name.slice(file.name.lastIndexOf(".")).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      setSelectedFile(null);
      setError(`Unsupported file type '${ext || "unknown"}'. Allowed formats: ${ALLOWED_EXTENSIONS.join(", ")}.`);
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setError("The selected file is empty (0 bytes). Please choose a valid X-ray image.");
      return;
    }

    if (file.size > MAX_CLIENT_UPLOAD_MB * 1024 * 1024) {
      setSelectedFile(null);
      setError(`File exceeds the ${MAX_CLIENT_UPLOAD_MB} MB upload limit.`);
      return;
    }

    setSelectedFile(file);
  }

  async function onAnalyze() {
    if (!selectedFile) return;
    setAnalyzing(true);
    setError("");
    setXaiResult(null);
    setXaiError("");
    try {
      const response = await api.analyzeXray(selectedFile, threshold);
      setResult(response);
    } catch (err) {
      setError(formatError(err));
    } finally {
      setAnalyzing(false);
    }
  }

  async function onExplain() {
    if (!selectedFile) return;
    setXaiLoading(true);
    setXaiError("");
    try {
      setXaiResult(await api.explainXray(selectedFile));
    } catch (err) {
      setXaiError(formatError(err));
    } finally {
      setXaiLoading(false);
    }
  }

  return (
    <div className="page-shell xray-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">2D X-ray Angiography · ARCADE U-Net</p>
          <h1>X-ray Image Analysis</h1>
          <p className="page-description">
            Upload a coronary angiography frame for ARCADE vessel segmentation and experimental stenosis-candidate screening.
          </p>
        </div>
        <span className="status-badge">Research prototype</span>
      </header>

      {!canWrite && (
        <p className="panel panel-error" role="alert">
          Your current role has read-only access. Clinician, researcher, or administrator permissions are required to run X-ray analysis.
        </p>
      )}

      {error && (
        <p className="panel panel-error" role="alert">
          {error}
        </p>
      )}

      <div className="panel upload-panel">
        <div className="section-head">
          <div>
            <h2>Angiography frame upload</h2>
            <p className="hint">Accepted formats: PNG, JPEG, BMP, TIFF. The original image is kept in browser state for overlay alignment.</p>
          </div>
          {selectedFile && (
            <span className="status-badge">
              {selectedFile.name} · {(selectedFile.size / 1024).toFixed(1)} KB
            </span>
          )}
        </div>

        <div className="xray-upload-row">
          <label className="grow">
            Choose X-ray angiography image
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,image/png,image/jpeg,image/bmp,image/tiff"
              onChange={onFileChange}
              disabled={analyzing || !canWrite}
            />
          </label>

          <label>
            Threshold ({threshold.toFixed(2)})
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={threshold}
              disabled={analyzing || !canWrite}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </label>

          <button
            type="button"
            className="btn"
            disabled={!selectedFile || analyzing || !canWrite}
            onClick={onAnalyze}
          >
            {analyzing ? "Analyzing…" : "Run X-ray Analysis"}
          </button>
        </div>
      </div>

      <XRayOverlayViewer
        previewUrl={previewUrl}
        fileName={selectedFile?.name ?? null}
        result={result}
        analyzing={analyzing}
      />

      {result && (
        <div className="panel">
          <div className="section-head">
            <div>
              <h2>ARCADE Inference Summary</h2>
              <p className="hint">
                Modality: {result.modality.toUpperCase()} · Device: {result.device.toUpperCase()} · Model input:{" "}
                {result.model_input_shape.join(" × ")} px
              </p>
            </div>
            <span className="status-badge analyzed">Total: {result.total_inference_duration_ms.toFixed(1)} ms</span>
          </div>

          <div className="xray-disclaimer-box" role="note">
            <strong>Experimental Stenosis Notice:</strong> {result.disclaimer}
          </div>

          <div className="facts-grid">
            <div className="fact-pill">
              <span>Original dimensions</span>
              <strong>{result.original_dimensions.width} × {result.original_dimensions.height} px</strong>
            </div>
            <div className="fact-pill">
              <span>Vessel model</span>
              <strong>{result.vessel_segmentation.model_name} ({result.vessel_segmentation.inference_duration_ms.toFixed(1)} ms)</strong>
            </div>
            <div className="fact-pill">
              <span>Vessel foreground</span>
              <strong>{result.vessel_segmentation.foreground_pixels_native} px (native)</strong>
            </div>
            <div className="fact-pill">
              <span>Stenosis model (Exp.)</span>
              <strong>{result.stenosis_candidate.model_name} ({result.stenosis_candidate.inference_duration_ms.toFixed(1)} ms)</strong>
            </div>
            <div className="fact-pill">
              <span>Stenosis foreground (Exp.)</span>
              <strong>{result.stenosis_candidate.foreground_pixels_native} px (native)</strong>
            </div>
            <div className="fact-pill">
              <span>Applied threshold</span>
              <strong>{result.vessel_segmentation.threshold.toFixed(2)}</strong>
            </div>
          </div>

          <div className="xray-mask-grid">
            <div className="xray-mask-card">
              <div className="xray-mask-header">
                <strong>Vessel Segmentation Mask</strong>
                <span>{result.vessel_segmentation.task}</span>
              </div>
              <img
                src={base64PngToDataUri(result.vessel_segmentation.mask_png_base64)}
                alt="Decoded vessel segmentation binary mask"
                className="xray-mask-thumb"
              />
            </div>

            <div className="xray-mask-card experimental">
              <div className="xray-mask-header">
                <strong>
                  Stenosis-Candidate Mask <span className="experimental-tag">Experimental</span>
                </strong>
                <span>{result.stenosis_candidate.task}</span>
              </div>
              <img
                src={base64PngToDataUri(result.stenosis_candidate.mask_png_base64)}
                alt="Decoded experimental stenosis-candidate binary mask"
                className="xray-mask-thumb"
              />
            </div>
          </div>
          <div className="xai-actions">
            <div>
              <h3>Explain this X-ray</h3>
              <p className="hint">Runs Grad-CAM and native-resolution vessel-mask geometry separately from ordinary inference.</p>
            </div>
            <button type="button" className="btn btn-secondary" disabled={!selectedFile || xaiLoading || !canWrite} onClick={onExplain}>
              {xaiLoading ? "Generating explanation…" : "Generate XAI explanation"}
            </button>
          </div>
          {xaiError && <p className="panel panel-error" role="alert">{xaiError}</p>}
          {xaiResult && <XaiSection explanation={xaiResult} />}
        </div>
      )}
    </div>
  );
}
