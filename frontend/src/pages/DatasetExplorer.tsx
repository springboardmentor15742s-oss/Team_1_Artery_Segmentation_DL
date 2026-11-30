import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { DatasetSample, DatasetSummary } from "../api/types";

export default function DatasetExplorer() {
  const [datasetId, setDatasetId] = useState("arcade_syntax");
  const [split, setSplit] = useState("all");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [samples, setSamples] = useState<DatasetSample[]>([]);
  const [total, setTotal] = useState(0);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [previews, setPreviews] = useState<Record<string, { image?: string; annotation?: string }>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true); setError("");
    void api.listDatasets().then(async (data) => {
      const selected = data.items.find((item) => item.dataset_id === datasetId) ?? data.items[0];
      if (!selected) throw new Error("No datasets are available");
      if (active) setSummary(selected);
      return api.listDatasetSamples(selected.dataset_id, { split, search: query, page, pageSize: 25 });
    }).then((data) => { if (active) { setSamples(data.items); setTotal(data.total); } }).catch((err: Error) => { if (active) setError(err.message); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [datasetId, split, query, page]);

  const loadPreview = async (sample: DatasetSample) => {
    if (previews[sample.sample_id]) return;
    try {
      const [image, annotation] = await Promise.all([api.datasetPreviewUrl(datasetId, sample.sample_id, "image"), api.datasetPreviewUrl(datasetId, sample.sample_id, "annotation")]);
      setPreviews((current) => ({ ...current, [sample.sample_id]: { image, annotation } }));
    } catch (err) { setError(err instanceof Error ? err.message : "Unable to load preview"); }
  };
  const pages = Math.max(1, Math.ceil(total / 25));

  return <div className="page-shell dataset-page">
    <header className="page-header"><div><p className="eyebrow">Research data</p><h1>Dataset Explorer</h1><p className="page-description">Authenticated inventory of the source ARCADE polygon annotations.</p></div></header>
    {summary?.quality_warnings.map((warning) => <div className="panel panel-warning" key={warning}>{warning}</div>)}
    <div className="metric-grid compact dataset-summary"><div className="metric-card blue"><div className="metric-name">Dataset images</div><div className="metric-value">{summary?.image_count ?? "—"}</div></div><div className="metric-card green"><div className="metric-name">Annotation records</div><div className="metric-value">{summary?.annotation_count ?? "—"}</div></div><div className="metric-card slate"><div className="metric-name">Visible records</div><div className="metric-value">{total}</div><div className="metric-subtitle">Source records, not patient cases</div></div></div>
    <section className="panel"><div className="toolbar"><label className="toolbar-field">Dataset<select value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setPage(1); }}><option value="arcade_syntax">ARCADE Syntax</option><option value="arcade_stenosis">ARCADE Stenosis</option></select></label><label className="toolbar-field">Split<select value={split} onChange={(e) => { setSplit(e.target.value); setPage(1); }}><option value="all">All</option><option value="train">Train</option><option value="val">Validation</option><option value="test">Test</option></select></label><label className="toolbar-field search-field">Search<input value={query} onChange={(e) => { setQuery(e.target.value); setPage(1); }} placeholder="Filename or sample ID" /></label></div></section>
    {error && <div className="panel panel-error">{error}</div>}
    {loading ? <div className="panel empty-state">Loading dataset…</div> : samples.length === 0 ? <div className="panel empty-state">No dataset records match this filter.</div> : <div className="dataset-grid">{samples.map((sample) => <article key={sample.sample_id} className="dataset-card" onClick={() => void loadPreview(sample)}>{previews[sample.sample_id]?.image && <img className="dataset-preview" src={previews[sample.sample_id]?.image} alt={`${sample.file_name} source`} />}{previews[sample.sample_id]?.annotation && <img className="dataset-preview" src={previews[sample.sample_id]?.annotation} alt={`${sample.file_name} polygon annotation`} />}<div className="dataset-body"><div className="dataset-meta"><strong>{sample.file_name}</strong><span className={`status-badge ${sample.split}`}>{sample.split}</span></div><div className="dataset-row"><span>Dimensions</span><strong>{sample.width} × {sample.height}</strong></div><div className="dataset-row"><span>Annotations</span><strong>{sample.annotation_count}</strong></div><div className="dataset-row"><span>Categories</span><strong>{sample.categories.map((category) => String(category.name ?? category.id ?? "Unknown")).join(", ") || "None"}</strong></div><div className="dataset-note">Source polygon annotation; not a model prediction.</div></div></article>)}</div>}
    {!loading && total > 0 && <div className="toolbar"><button type="button" disabled={page <= 1} onClick={() => setPage((value) => value - 1)}>Previous</button><span>Page {page} of {pages}</span><button type="button" disabled={page >= pages} onClick={() => setPage((value) => value + 1)}>Next</button></div>}
  </div>;
}
