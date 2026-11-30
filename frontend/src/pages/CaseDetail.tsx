import { useCallback, useEffect, useState, type ChangeEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { api, ApiError } from "../api/client";
import type { AnalysisModel, AnalysisResult, Case, Patient, XRayExplainResult } from "../api/types";
import { useAuth } from "../auth";
import SliceViewer from "../components/SliceViewer";
import Icon from "../components/Icon";
import { XaiSection } from "./XRayAnalysis";
import { formatLocalDateTime } from "../utils/datetime";

const mb = (n: number) => `${(n / 1024 / 1024).toFixed(1)} MB`;
const measurement = (mm: number | null, px: number | null) => {
  if (mm !== null && px !== null) return `${mm} mm (${px} px)`;
  if (mm !== null) return `${mm} mm`;
  if (px !== null) return `${px} px`;
  return "Not available";
};

export default function CaseDetail() {
  const id = Number(useParams().id);
  const { canWrite } = useAuth();
  const [kase, setKase] = useState<Case | null>(null);
  const [patient, setPatient] = useState<Patient | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisLoading, setAnalysisLoading] = useState(true);
  const [modelName, setModelName] = useState<AnalysisModel>("attention_unet");
  // X-ray specific state
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.5);
  const [xrayAnalyzing, setXrayAnalyzing] = useState(false);
  const [xaiResult, setXaiResult] = useState<XRayExplainResult | null>(null);
  const [xaiLoading, setXaiLoading] = useState(false);
  const [xaiError, setXaiError] = useState("");

  const load = useCallback(async () => {
    setError("");
    setXaiError("");
    setAnalysisLoading(true);
    try {
      const currentCase = await api.getCase(id);
      setKase(currentCase);
      try {
        const patients = await api.listPatients();
        setPatient(patients.find((item) => item.id === currentCase.patient_id) ?? null);
      } catch (patientError) {
        setError(patientError instanceof Error ? `Patient details unavailable: ${patientError.message}` : "Patient details unavailable");
      }
      try {
        setAnalysis(await api.getAnalysis(id));
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) setAnalysis(null);
        else throw e;
      }
      if (currentCase.modality === "coronary_angiography") {
        setXaiLoading(true);
        try {
          setXaiResult(await api.getCaseXrayExplanation(id));
        } catch (e) {
          if (e instanceof ApiError && e.status === 404) setXaiResult(null);
          else if (e instanceof ApiError && e.status === 409) {
            setXaiResult(null);
            setXaiError(e.message);
          } else throw e;
        } finally {
          setXaiLoading(false);
        }
      } else {
        setXaiResult(null);
        setXaiLoading(false);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load case details");
    } finally {
      setAnalysisLoading(false);
    }
  }, [id]);
  useEffect(() => { load(); }, [load]);

  const latest = kase?.images.at(-1);

  async function onFile(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      await api.uploadImage(id, file);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function onAnalyze() {
    if (!latest?.processed_shape) return;
    setAnalyzing(true);
    setError("");
    try {
      await api.analyzeCase(id, { image_id: latest.id, model_name: modelName });
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setAnalyzing(false);
    }
  }

  // X-ray file selection handler
  function onXrayFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setXrayFile(f);
    e.target.value = "";
  }

  // X-ray analysis handler
  async function onRunXrayAnalysis() {
    if (!xrayFile) return;
    setXrayAnalyzing(true);
    setError("");
    try {
      await api.analyzeCaseXray(id, xrayFile, threshold);
      // After analysis, reload case and analysis
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "X-ray analysis failed");
    } finally {
      setXrayAnalyzing(false);
    }
  }

  async function onGenerateXai(regenerate = false) {
    setXaiLoading(true);
    setXaiError("");
    try {
      setXaiResult(await api.createCaseXrayExplanation(id, regenerate));
    } catch (err) {
      setXaiError(err instanceof Error ? err.message : "X-ray explanation failed");
    } finally {
      setXaiLoading(false);
    }
  }

  if (!kase) return error ? <p className="error" role="alert">{error}</p> : <p>Loading…</p>;

  return (
    <div className="page-shell case-detail-page">
      <header className="page-header case-header">
        <div>
          <p className="eyebrow">Imaging case · {patient?.patient_code ?? `Patient ${kase.patient_id}`}</p>
          <h1>{kase.case_code}</h1>
          <p className="page-description">Review source imaging, processing metadata, and AI-assisted research results.</p>
        </div>
        <span className={`status-badge ${kase.status}`}>{kase.status}</span>
      </header>

      <div className="facts-grid">
        <div className="fact-pill"><span>Patient code</span><strong>{patient?.patient_code ?? `Patient ${kase.patient_id}`}</strong></div>
        <div className="fact-pill"><span>Age</span><strong>{patient?.age ?? "Not recorded"}</strong></div>
        <div className="fact-pill"><span>Modality</span><strong>{kase.modality.toUpperCase()}</strong></div>
        <div className="fact-pill"><span>Scan date</span><strong>{kase.scan_date ?? "-"}</strong></div>
        <div className="fact-pill"><span>Dominance</span><strong>{kase.coronary_dominance ?? "-"}</strong></div>
        <div className="fact-pill"><span>Image quality</span><strong>{kase.image_quality ?? "-"}</strong></div>
        <div className="fact-pill"><span>Model version</span><strong>{kase.model_version ?? "none yet"}</strong></div>
      </div>

      <div className="breadcrumb-link"><Link to="/cases">← All cases</Link></div>
      {error && <p className="panel panel-error" role="alert">{error}</p>}
      {kase.modality !== "coronary_angiography" && canWrite && (
        <div className="panel upload-panel">
          <div className="section-head">
            <div>
              <h2>Imaging volume</h2>
              <p className="hint">Add a NIfTI volume or zipped DICOM series to this case.</p>
            </div>
            <span className="status-badge">{kase.images.length} {kase.images.length === 1 ? "image" : "images"}</span>
          </div>
          <label>Choose CT volume (.nii, .nii.gz, or .zip)
            <input type="file" accept=".nii,.gz,.zip" onChange={onFile} disabled={uploading} />
          </label>
          {uploading && <p className="hint" role="status">Uploading and preprocessing. Large volumes can take a minute.</p>}
        </div>
      )}
      {/* X-ray upload for coronary angiography */}
      {kase?.modality === "coronary_angiography" && canWrite && (
        <div className="panel upload-panel">
          <div className="section-head">
            <div>
              <h2>Coronary Angiography Image</h2>
              <p className="hint">Upload a single X‑ray image for ARCADE analysis.</p>
            </div>
          </div>
          <label>Choose X‑ray image (.png,.jpg,.jpeg,.bmp,.tif,.tiff)
            <input type="file" accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff" onChange={onXrayFile} disabled={xrayAnalyzing || uploading} />
          </label>
          <label>
            Threshold: {threshold.toFixed(2)}
            <input type="range" min="0.1" max="0.9" step="0.05" value={threshold} onChange={(e) => setThreshold(parseFloat(e.target.value))} disabled={xrayAnalyzing} />
          </label>
          <button type="button" className="btn btn-primary" onClick={onRunXrayAnalysis} disabled={xrayAnalyzing || !xrayFile}>
            <Icon name="analysis" /> {xrayAnalyzing ? "Running X‑ray analysis…" : "Run X‑ray analysis"}
          </button>
          {xrayAnalyzing && <p className="hint" role="status">Running ARCADE segmentation. Please wait…</p>}
        </div>
      )}
      {kase.modality === "coronary_angiography" && (
        <section className="panel analysis-results" aria-labelledby="xray-results-title">
          <div className="section-head">
            <h2 id="xray-results-title">X-ray analysis results</h2>
            {analysis && <span className={`status-badge ${analysis.status === "failed" ? "failed" : "analyzed"}`}>{analysis.status}</span>}
          </div>
          {analysisLoading ? (
            <p className="hint" role="status">Loading saved X-ray analysis…</p>
          ) : analysis ? (
            <>
              <dl className="analysis-metrics">
                <dt>Model</dt>
                <dd>{analysis.model_name}</dd>
                <dt>Inference time</dt>
                <dd>{analysis.inference_duration_ms == null ? "Not available" : `${analysis.inference_duration_ms} ms`}</dd>
                <dt>Saved at</dt>
                <dd>{formatLocalDateTime(analysis.created_at)}</dd>
              </dl>
              {analysis.error_message && <p className="error">{analysis.error_message}</p>}
              <p className="hint">{analysis.disclaimer}</p>
              {analysis.stenosis_measurements && <div className="panel"><h3>Experimental geometry-based narrowing</h3><p className="hint">This is a pixel-space research estimator from vessel and stenosis-candidate masks, not a trained clinical classifier.</p><dl className="analysis-metrics"><dt>Overall status</dt><dd>{analysis.stenosis_measurements.assessment_status}</dd><dt>Overall severity</dt><dd>{analysis.stenosis_measurements.overall_severity ?? "Not assessable"}</dd><dt>Overall narrowing</dt><dd>{analysis.stenosis_measurements.overall_percentage_narrowing == null ? "Not assessable" : `${analysis.stenosis_measurements.overall_percentage_narrowing}%`}</dd><dt>Candidates</dt><dd>{analysis.stenosis_measurements.candidate_count ?? analysis.stenosis_measurements.candidates.length}</dd></dl>{analysis.stenosis_measurements.candidates.map((candidate) => <div className="panel" key={candidate.candidate_id}><strong>{candidate.candidate_id}</strong><div className="results-grid"><span>Status</span><strong>{candidate.assessment_status}</strong><span>Reference diameter</span><strong>{candidate.reference_diameter_px == null ? "Not available" : `${candidate.reference_diameter_px} px`}</strong><span>Minimum diameter</span><strong>{candidate.minimum_diameter_px == null ? "Not available" : `${candidate.minimum_diameter_px} px`}</strong><span>Narrowing</span><strong>{candidate.percentage_narrowing == null ? "Not assessable" : `${candidate.percentage_narrowing}%`}</strong><span>Severity</span><strong>{candidate.severity ?? "Not assessable"}</strong></div>{candidate.limitations.length > 0 && <p className="hint">{candidate.limitations.join(" ")}</p>}</div>)}<p className="hint">{analysis.stenosis_measurements.disclaimer}</p></div>}
            </>
          ) : (
            <p className="empty">No saved X-ray analysis is available for this case yet. Upload an angiography image and run the analysis.</p>
          )}
        </section>
      )}
      {kase.modality === "coronary_angiography" && (
        <section className="panel analysis-results" aria-labelledby="xai-results-title">
          <div className="section-head">
            <div>
              <h2 id="xai-results-title">Persistent X-ray explainability</h2>
              <p className="hint">Saved Grad-CAM and geometry explanations are retrieved for this case and image.</p>
            </div>
            {xaiResult?.persisted && <span className="status-badge analyzed">Saved</span>}
          </div>
          {xaiLoading ? (
            <p className="hint" role="status">Loading saved XAI analysis…</p>
          ) : xaiResult ? (
            <>
              <div className="xai-actions">
              <p className="hint">Created {xaiResult.created_at ? formatLocalDateTime(xaiResult.created_at) : "previously"} for image {xaiResult.image_id ?? "unknown"}.</p>
                {canWrite && <button type="button" className="btn btn-secondary" onClick={() => onGenerateXai(true)} disabled={xaiLoading}>Regenerate explanation</button>}
              </div>
              <XaiSection explanation={xaiResult} />
            </>
          ) : (
            <>
              {xaiError && <p className="panel panel-error" role="alert">{xaiError}</p>}
              <p className="empty">No current saved XAI analysis is available for this case.</p>
              {canWrite && <button type="button" className="btn btn-primary" onClick={() => onGenerateXai()} disabled={xaiLoading || !analysis}>Generate and save XAI explanation</button>}
            </>
          )}
        </section>
      )}
      {kase.modality !== "coronary_angiography" && (
      kase.images.length === 0 ? (
        <>
          <p className="empty">No volume uploaded yet. Upload a CT volume to enable AI analysis.</p>
          {analysisLoading && <p className="hint">Checking for a saved analysis…</p>}
        </>
      ) : (
        <>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Format</th><th>Size</th><th>Original</th><th>Voxel spacing (mm)</th><th>Processed</th></tr></thead>
              <tbody>
                {kase.images.map((im) => (
                  <tr key={im.id}>
                    <td>{im.file_format}</td><td>{mb(im.size_bytes)}</td>
                    <td>{im.original_shape?.join(" x ")}</td><td>{im.voxel_spacing_mm?.join(" x ")}</td>
                    <td>{im.processed_shape?.join(" x ")} at {im.processed_spacing_mm?.[0]} mm</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {latest && (
            <>
              {canWrite && (
                <section className="panel analysis-actions" aria-labelledby="analysis-action-title">
                  <div>
                    <h2 id="analysis-action-title">Run research analysis</h2>
                    <p className="hint">Single-slice segmentation and geometric estimates for research review.</p>
                  </div>
                  <div className="analysis-controls">
                    <label>Model
                      <select value={modelName} onChange={(e) => setModelName(e.target.value as AnalysisModel)} disabled={analyzing}>
                        <option value="attention_unet">Attention U-Net</option>
                        <option value="unet">U-Net</option>
                      </select>
                    </label>
                    <button type="button" className="btn btn-primary" onClick={onAnalyze} disabled={analyzing || uploading || !latest.processed_shape}>
                      <Icon name="analysis" /> {analyzing ? "Running analysis…" : "Run analysis"}
                    </button>
                  </div>
                  {!latest.processed_shape && <p className="hint">This image is not processed yet; analysis is unavailable.</p>}
                  {analyzing && <p className="hint" role="status">Running segmentation on one axial slice. Please wait…</p>}
                </section>
              )}
              {analysisLoading && <p className="hint" role="status">Loading saved analysis…</p>}
              {!analysisLoading && !analysis && !error && (
                <p className="empty">No saved AI analysis is available for this case yet.</p>
              )}
              {analysis && (
                <section className="panel analysis-results" aria-labelledby="analysis-results-title">
                  <div className="section-head"><h2 id="analysis-results-title">Analysis results</h2><span className={`status-badge ${analysis.status === "failed" ? "failed" : "analyzed"}`}>{analysis.status}</span></div>
                  <p className="hint">Research estimates returned by the analysis service. Unavailable measurements are shown explicitly.</p>
                  {analysis.image_id !== latest.id && (
                    <p className="hint">These saved results are for image {analysis.image_id}, not the latest uploaded image.</p>
                  )}
                  {analysis.status === "failed" && analysis.error_message && (
                    <p className="error" role="alert">{analysis.error_message}</p>
                  )}
                  <dl className="analysis-metrics">
                    <dt>Selected model</dt><dd>{analysis.model_name}</dd>
                    <dt>Analysis status</dt><dd>{analysis.status}</dd>
                    <dt>Axial slice</dt><dd>{analysis.slice_index ?? "Not available"}</dd>
                    <dt>Inference time</dt><dd>{analysis.inference_duration_ms === null ? "Not available" : `${analysis.inference_duration_ms} ms`}</dd>
                    <dt>Segmentation foreground</dt><dd>{analysis.foreground_pixels ?? "Not available"} pixels</dd>
                    <dt>Centerline status</dt><dd>{analysis.centerline_status ?? "Not available"}</dd>
                    <dt>Centerline length</dt><dd>{analysis.centerline_px === null ? "Not available" : `${analysis.centerline_px} px`}</dd>
                    <dt>Mean vessel diameter</dt><dd>{measurement(analysis.mean_diameter_mm, analysis.mean_diameter_px)}</dd>
                    <dt>Minimum lumen diameter</dt><dd>{measurement(analysis.mld_mm, analysis.mld_px)}</dd>
                    <dt>Reference diameter</dt><dd>{measurement(analysis.reference_diameter_mm, analysis.reference_diameter_px)}</dd>
                    <dt>Estimated geometric diameter narrowing</dt>
                    <dd>{analysis.stenosis_pct === null ? "Not available" : `${analysis.stenosis_pct}%`}</dd>
                    <dt>Research severity category</dt><dd>{analysis.severity_category ?? "Not available"}</dd>
                    <dt>Pixel spacing</dt><dd>{analysis.pixel_spacing_mm === null ? "Not available" : `${analysis.pixel_spacing_mm} mm`}</dd>
                  </dl>
                  <p className="hint">{analysis.disclaimer}</p>
                </section>
              )}
              <SliceViewer
                key={latest.id}
                image={latest}
                analysis={analysis?.image_id === latest.id ? analysis : null}
              />
            </>
          )}
        </>
      )
      )}
    </div>
  );
}
