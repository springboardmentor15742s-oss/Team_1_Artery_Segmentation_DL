import { useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import type { AnalysisResult, Case } from "../api/types";
import { formatLocalDateTime } from "../utils/datetime";

function formatValue(value: number | null | undefined, suffix = "") {
  if (value === null || value === undefined) return "Not available yet";
  return `${value}${suffix}`;
}

export default function StenosisDashboard() {
  const [cases, setCases] = useState<Case[]>([]);
  const [analyses, setAnalyses] = useState<Record<number, AnalysisResult>>({});
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [xrayImages, setXrayImages] = useState<{
    original: string;
    vesselMask: string;
    stenosisMask: string;
  } | null>(null);
  const [xrayImagesError, setXrayImagesError] = useState("");

  useEffect(() => {
    let active = true;
    api.listCases()
      .then(async (result) => {
        if (!active) return;
        const analyzedCases = result.filter((item) => item.status === "analyzed");
        setCases(analyzedCases);
        setSelectedCaseId(analyzedCases[0]?.id ?? null);

        const loaded = await Promise.all(
          analyzedCases.map(async (item) => {
            try {
              return { caseId: item.id, analysis: await api.getAnalysis(item.id) };
            } catch (err) {
              return {
                caseId: item.id,
                error: err instanceof Error ? err.message : "Unable to load analysis result",
              };
            }
          }),
        );

        const nextAnalyses: Record<number, AnalysisResult> = {};
        loaded.forEach((entry) => {
          if ("analysis" in entry && entry.analysis) nextAnalyses[entry.caseId] = entry.analysis;
        });
        const failed = loaded.filter((entry): entry is { caseId: number; error: string } => "error" in entry);
        if (active) {
          setAnalyses(nextAnalyses);
          if (failed.length) setError(`Could not load ${failed.length} analysis result${failed.length === 1 ? "" : "s"}: ${failed[0].error}`);
        }
      })
      .catch((err: Error) => {
        if (!active) return;
        setError(err.message || "Unable to load stenosis data");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => { active = false; };
  }, []);

  const selectedCase = cases.find((item) => item.id === selectedCaseId) ?? null;
  const selectedAnalysis = selectedCase ? analyses[selectedCase.id] ?? null : null;

  useEffect(() => {
    if (!selectedCase || selectedCase.modality !== "coronary_angiography") {
      setXrayImages(null);
      setXrayImagesError("");
      return;
    }

    let active = true;
    let urls: string[] = [];
    const controller = new AbortController();

    setXrayImages(null);
    setXrayImagesError("");

    Promise.all([
      api.xrayResultUrl(selectedCase.id, "original", controller.signal),
      api.xrayResultUrl(selectedCase.id, "vessel-mask", controller.signal),
      api.xrayResultUrl(selectedCase.id, "stenosis-mask", controller.signal),
    ])
      .then(([original, vesselMask, stenosisMask]) => {
        urls = [original, vesselMask, stenosisMask];

        if (!active) {
          urls.forEach((url) => URL.revokeObjectURL(url));
          return;
        }

        setXrayImages({ original, vesselMask, stenosisMask });
      })
      .catch((err: Error) => {
        if (active && err.name !== "AbortError") {
          setXrayImagesError(err.message || "Unable to load saved X-ray images");
        }
      });

    return () => {
      active = false;
      controller.abort();
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [selectedCase?.id, selectedCase?.modality]);
  const summary = useMemo(() => {
    const values = cases
      .filter((item) => item.modality !== "coronary_angiography")
      .map((item) => analyses[item.id])
      .filter((result): result is AnalysisResult =>
        result != null && result.stenosis_pct !== null
      );
    const average = values.length
      ? values.reduce((sum, result) => sum + (result.stenosis_pct ?? 0), 0) / values.length
      : null;

    const categories = {
      Severe: values.filter((value) => (value.severity_category ?? "").toLowerCase().includes("severe")).length,
      Moderate: values.filter((value) => (value.severity_category ?? "").toLowerCase().includes("moderate")).length,
      Mild: values.filter((value) => (value.severity_category ?? "").toLowerCase().includes("mild")).length,
    };

    return { average, categories, measured: values.length };
  }, [analyses, cases]);

  return (
    <div className="page-shell stenosis-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Research outputs</p>
          <h1>Geometric measurements</h1>
          <p className="page-description">Review available case-level estimates returned by the analysis service. Missing measurements are not inferred.</p>
        </div>
      </header>

      {error && <div className="panel panel-error">{error}</div>}
      {loading ? (
        <div className="panel empty-state">Loading stenosis analysis…</div>
      ) : cases.length === 0 ? (
        <div className="panel empty-state"><strong>No analyzed cases</strong><span>Run an analysis from a case detail page to see backend-returned measurements here.</span></div>
      ) : (
        <>
          <section className="panel case-selector">
            <div className="section-head">
              <h2>Select analysis</h2>
            </div>
            <label className="toolbar-field">
              Analyzed case
              <select value={selectedCaseId ?? ""} onChange={(e) => setSelectedCaseId(Number(e.target.value))}>
                {cases.map((item) => (
                  <option key={item.id} value={item.id}>{item.case_code}</option>
                ))}
              </select>
            </label>
          </section>

          {selectedCase?.modality === "coronary_angiography" ? (
            selectedAnalysis ? (
              <section className="panel">
                <div className="section-head">
                  <h2>Coronary angiography research output</h2>
                  <span className={`status-badge ${selectedAnalysis.status === "failed" ? "failed" : "analyzed"}`}>
                    {selectedAnalysis.status}
                  </span>
                </div>
                <div className="results-grid">
                  <div><span className="label">Model pipeline</span><strong>{selectedAnalysis.model_name}</strong></div>
                  <div><span className="label">Inference duration</span><strong>{selectedAnalysis.inference_duration_ms == null ? "Not available" : `${selectedAnalysis.inference_duration_ms} ms`}</strong></div>
                  <div><span className="label">Analysis date</span><strong>{formatLocalDateTime(selectedAnalysis.created_at)}</strong></div>
                </div>
                {xrayImagesError && (
                  <div className="panel panel-error">{xrayImagesError}</div>
                )}

                {!xrayImages && !xrayImagesError && (
                  <p className="hint">Loading saved X-ray result images...</p>
                )}

                {xrayImages && (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                      gap: "16px",
                      marginTop: "20px",
                    }}
                  >
                    <div className="panel">
                      <h3>Original angiography image</h3>
                      <img
                        src={xrayImages.original}
                        alt="Original coronary angiography"
                        style={{ width: "100%", maxHeight: "320px", objectFit: "contain" }}
                      />
                    </div>
                    <div className="panel">
                      <h3>Vessel segmentation mask</h3>
                      <img
                        src={xrayImages.vesselMask}
                        alt="ARCADE vessel segmentation mask"
                        style={{ width: "100%", maxHeight: "320px", objectFit: "contain" }}
                      />
                    </div>
                    <div className="panel">
                      <h3>Stenosis candidate mask</h3>
                      <img
                        src={xrayImages.stenosisMask}
                        alt="Experimental stenosis candidate mask"
                        style={{ width: "100%", maxHeight: "320px", objectFit: "contain" }}
                      />
                    </div>
                  </div>
                )}
                <p className="research-note">
                  Vessel segmentation, candidate localization, and geometry-based severity estimates are experimental research results.
                  They are not clinical diagnoses or official CAD-RADS classifications.
                </p>
                {selectedAnalysis.stenosis_measurements && <div className="panel"><h3>Geometry-based candidate assessment</h3><p className="hint">Status: {selectedAnalysis.stenosis_measurements.assessment_status}. Pixel units only; candidates without valid widths remain non-assessable.</p><p className="hint">Reference method: {selectedAnalysis.stenosis_measurements.reference_selection ?? "Not available"} {selectedAnalysis.stenosis_measurements.reference_window_px == null ? "" : `(${selectedAnalysis.stenosis_measurements.reference_window_px} px window)`}</p>{selectedAnalysis.stenosis_measurements.candidates.map((candidate) => <div className="results-grid" key={candidate.candidate_id}><strong>{candidate.candidate_id}</strong><span>{candidate.assessment_status}</span><span>Reference: {candidate.reference_diameter_px == null ? "Not available" : `${candidate.reference_diameter_px} px`}</span><span>Minimum: {candidate.minimum_diameter_px == null ? "Not available" : `${candidate.minimum_diameter_px} px`}</span><span>{candidate.percentage_narrowing == null ? "Not assessable" : `${candidate.percentage_narrowing}%`}</span><strong>{candidate.severity ?? "No severity"}</strong>{candidate.limitations.length > 0 && <span>{candidate.limitations.join(" ")}</span>}</div>)}</div>}
                <p className="hint">{selectedAnalysis.disclaimer}</p>
              </section>
            ) : (
              <div className="panel empty-state">
                <strong>Analysis result unavailable</strong>
                <span>No saved X-ray analysis is available for this case.</span>
              </div>
            )
          ) : selectedAnalysis ? (
            <>
              <section className="panel stenosis-summary">
                <div className="stenosis-primary">
                  <span className="label">Estimated diameter narrowing</span>
                  <strong>{formatValue(selectedAnalysis.stenosis_pct, "%")}</strong>
                  <small>Single case-level geometric estimate · not a clinically confirmed diagnosis.</small>
                </div>
                <div className="stenosis-details">
                  <div className="results-grid">
                    <div><span className="label">Severity category</span><strong>{selectedAnalysis.severity_category ?? "Not available"}</strong></div>
                    <div><span className="label">Minimum lumen diameter</span><strong>{formatValue(selectedAnalysis.mld_mm, " mm")}</strong></div>
                    <div><span className="label">Reference diameter</span><strong>{formatValue(selectedAnalysis.reference_diameter_mm, " mm")}</strong></div>
                    <div><span className="label">Mean diameter</span><strong>{formatValue(selectedAnalysis.mean_diameter_mm, " mm")}</strong></div>
                    <div><span className="label">Pixel spacing</span><strong>{formatValue(selectedAnalysis.pixel_spacing_mm, " mm")}</strong></div>
                    <div><span className="label">Centerline status</span><strong>{selectedAnalysis.centerline_status ?? "Not available"}</strong></div>
                  </div>
                </div>
              </section>

              <div className="content-grid two-column">
                <section className="panel">
                  <div className="section-head"><h2>Analysis provenance</h2><span className={`status-badge ${selectedAnalysis.status === "failed" ? "failed" : "analyzed"}`}>{selectedAnalysis.status}</span></div>
                  <div className="results-grid">
                    <div><span className="label">Model</span><strong>{selectedAnalysis.model_name}</strong></div>
                    <div><span className="label">Axial slice</span><strong>{selectedAnalysis.slice_index === null ? "Not available" : selectedAnalysis.slice_index + 1}</strong></div>
                    <div><span className="label">Foreground pixels</span><strong>{formatValue(selectedAnalysis.foreground_pixels)}</strong></div>
                    <div><span className="label">Inference duration</span><strong>{selectedAnalysis.inference_duration_ms === null ? "Not available" : `${selectedAnalysis.inference_duration_ms} ms`}</strong></div>
                  </div>
                </section>
                <section className="panel">
                  <div className="section-head"><h2>Across analyzed cases</h2></div>
                  <div className="metric-grid compact">
                    <div className="metric-card teal"><div className="metric-name">Mean estimated narrowing</div><div className="metric-value">{summary.average === null ? "—" : `${summary.average.toFixed(1)}%`}</div><div className="metric-subtitle">{summary.measured} available measurements</div></div>
                    <div className="metric-card amber"><div className="metric-name">Severe category</div><div className="metric-value">{summary.categories.Severe}</div><div className="metric-subtitle">Backend severity label</div></div>
                    <div className="metric-card blue"><div className="metric-name">Moderate category</div><div className="metric-value">{summary.categories.Moderate}</div><div className="metric-subtitle">Backend severity label</div></div>
                    <div className="metric-card slate"><div className="metric-name">Mild category</div><div className="metric-value">{summary.categories.Mild}</div><div className="metric-subtitle">Backend severity label</div></div>
                  </div>
                </section>
              </div>
            </>
          ) : (
            <div className="panel empty-state"><strong>Analysis result unavailable</strong><span>No measurements are available for the selected case.</span></div>
          )}

          {selectedCase?.modality !== "coronary_angiography" && <section className="panel research-note">
            Vessel-wise measurements are not available in the current API response. Values shown are case-level estimates only and must be reviewed by a qualified healthcare professional.
          </section>}
        </>
      )}
    </div>
  );
}
