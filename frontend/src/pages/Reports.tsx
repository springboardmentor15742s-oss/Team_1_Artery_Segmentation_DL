import { useEffect, useState } from "react";
import { api, ApiError } from "../api/client";
import type { AnalysisResult, Case } from "../api/types";
import { formatLocalDate, formatLocalDateTime } from "../utils/datetime";
import Icon from "../components/Icon";

type ReportFormat = "json" | "csv";

export default function Reports() {
  const [cases, setCases] = useState<Case[]>([]);
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [analysisError, setAnalysisError] = useState("");
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const [downloading, setDownloading] = useState<ReportFormat | null>(null);

  useEffect(() => {
    let active = true;
    api.listCases()
      .then((result) => {
        if (!active) return;
        setCases(result);
        setSelectedCaseId(result[0]?.id ?? null);
      })
      .catch((err: Error) => {
        if (!active) return;
        setError(err.message || "Unable to load case list for reports");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (selectedCaseId === null) {
      setAnalysis(null);
      setAnalysisError("");
      setAnalysisLoading(false);
      return;
    }

    let active = true;
    setAnalysis(null);
    setAnalysisLoading(true);
    setAnalysisError("");

    api.getAnalysis(selectedCaseId)
      .then((result) => {
        if (!active) return;
        setAnalysis(result);
      })
      .catch((err: Error) => {
        if (!active) return;
        setAnalysis(null);
        if (!(err instanceof ApiError && err.status === 404))
          setAnalysisError(err.message || "Could not load analysis results");
      })
      .finally(() => {
        if (active) setAnalysisLoading(false);
      });

    return () => { active = false; };
  }, [selectedCaseId]);

  const selectedCase = cases.find((item) => item.id === selectedCaseId) ?? null;
  const canDownload = analysis?.status === "success" && !analysisLoading;

  async function handleDownload(format: ReportFormat) {
    if (selectedCaseId === null || !canDownload || downloading !== null) return;

    setDownloading(format);
    setDownloadError("");

    try {
      const blob = format === "json"
        ? await api.downloadCaseReportJson(selectedCaseId)
        : await api.downloadCaseReportCsv(selectedCaseId);

      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `case_report_${selectedCaseId}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : "Report download failed",
      );
    } finally {
      setDownloading(null);
    }
  }

  return (
    <div className="page-shell reports-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Documentation</p>
          <h1>Report workspace</h1>
          <p className="page-description">
            Review case metadata and persisted analysis results, then export a structured report.
          </p>
        </div>
        <div className="header-actions report-export-actions" aria-label="Export report">
          <button
            type="button"
            className="btn btn-secondary export-action"
            disabled={!canDownload || downloading !== null}
            onClick={() => handleDownload("json")}
          >
            <Icon name="reports" /> <span>{downloading === "json" ? "Preparing JSON…" : "Export JSON"}</span>
          </button>
          <button
            type="button"
            className="btn btn-primary export-action"
            disabled={!canDownload || downloading !== null}
            onClick={() => handleDownload("csv")}
          >
            <Icon name="reports" /> <span>{downloading === "csv" ? "Preparing CSV…" : "Download CSV"}</span>
          </button>
        </div>
      </header>

      {error && <div className="panel panel-error" role="alert">{error}</div>}
      {downloadError && <div className="panel panel-error" role="alert">{downloadError}</div>}

      {loading ? (
        <div className="panel empty-state">Loading reports…</div>
      ) : cases.length === 0 ? (
        <div className="panel empty-state">No cases available for report generation yet.</div>
      ) : (
        <>
          <section className="panel">
            <div className="section-head">
              <h2>Choose a case</h2>
              <span className="muted">{cases.length} available</span>
            </div>
            <label className="toolbar-field">
              Case
              <select
                value={selectedCaseId ?? ""}
                onChange={(e) => {
                  setSelectedCaseId(Number(e.target.value));
                  setDownloadError("");
                }}
              >
                {cases.map((item) => (
                  <option key={item.id} value={item.id}>{item.case_code}</option>
                ))}
              </select>
            </label>
            <p className="muted">
              Downloads are available after a successful analysis has been saved.
            </p>
          </section>

          {analysisError && <p className="panel panel-error" role="alert">{analysisError}</p>}
          {analysisLoading && (
            <div className="panel loading-state" role="status">
              Loading persisted analysis…
            </div>
          )}

          {selectedCase && (
            <>
              <div className="panel report-heading">
                <div>
                  <p className="eyebrow">Case summary</p>
                  <h2>{selectedCase.case_code}</h2>
                  <span className={`status-badge ${selectedCase.status}`}>
                    {selectedCase.status}
                  </span>
                </div>
                <span className="muted">
                  Created {formatLocalDate(selectedCase.created_at)}
                </span>
              </div>

              <div className="content-grid two-column">
                <section className="panel">
                  <div className="section-head"><h2>Analysis summary</h2></div>
                  <div className="results-grid">
                    <div><span className="label">Case</span><strong>{selectedCase.case_code}</strong></div>
                    <div><span className="label">Status</span><strong>{selectedCase.status}</strong></div>
                    <div><span className="label">Model</span><strong>{analysis?.model_name ?? "Not available"}</strong></div>

                    {selectedCase.modality === "coronary_angiography" ? (
                      <>
                        <div><span className="label">Analysis status</span><strong>{analysis?.status ?? "Not available"}</strong></div>
                        <div><span className="label">Inference duration</span><strong>{analysis?.inference_duration_ms == null ? "Not available" : `${analysis.inference_duration_ms} ms`}</strong></div>
                        <div><span className="label">Analysis date</span><strong>{formatLocalDateTime(analysis?.created_at)}</strong></div>
                      </>
                    ) : (
                      <>
                        <div><span className="label">Severity category</span><strong>{analysis?.severity_category ?? "Not available"}</strong></div>
                        <div><span className="label">Estimated narrowing</span><strong>{analysis?.stenosis_pct == null ? "Not available" : `${analysis.stenosis_pct}%`}</strong></div>
                        <div><span className="label">Minimum lumen diameter</span><strong>{analysis?.mld_mm == null ? "Not available" : `${analysis.mld_mm} mm`}</strong></div>
                        <div><span className="label">Reference diameter</span><strong>{analysis?.reference_diameter_mm == null ? "Not available" : `${analysis.reference_diameter_mm} mm`}</strong></div>
                        <div><span className="label">Analysis date</span><strong>{formatLocalDateTime(analysis?.created_at)}</strong></div>
                      </>
                    )}
                  </div>

                  {selectedCase.modality === "coronary_angiography" && (
                    <p className="research-note">
                      X-ray vessel segmentation and stenosis candidate outputs are experimental research results.
                      Geometric stenosis measurements and clinical severity classifications are not provided.
                    </p>
                  )}
                </section>

                <section className="panel">
                  <div className="section-head"><h2>Scan metadata</h2></div>
                  <div className="results-grid">
                    <div><span className="label">Modality</span><strong>{selectedCase.modality}</strong></div>
                    <div><span className="label">Scan date</span><strong>{selectedCase.scan_date ?? "Not set"}</strong></div>
                    <div><span className="label">Anatomical region</span><strong>{selectedCase.anatomical_region ?? "Not set"}</strong></div>
                    <div><span className="label">Image quality</span><strong>{selectedCase.image_quality ?? "Not set"}</strong></div>
                    <div><span className="label">Uploaded images</span><strong>{selectedCase.images.length}</strong></div>
                    <div><span className="label">Processed shape</span><strong>{selectedCase.images[0]?.processed_shape?.join(" × ") ?? "Not processed"}</strong></div>
                  </div>
                </section>
              </div>
            </>
          )}

          <section className="panel research-note">
            Archery AI provides AI-assisted research and decision-support outputs. These results are not a standalone clinical diagnosis and must be reviewed and interpreted by a qualified healthcare professional.
          </section>
        </>
      )}
    </div>
  );
}
