import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { AnalysisResult, Axis, ImageInfo } from "../api/types";
import Icon from "./Icon";

function sliceCount(shape: number[], axis: Axis): number {
  const [x, y, z] = shape;
  return axis === "axial" ? z : axis === "coronal" ? y : x;
}

export default function SliceViewer({ image, analysis }: { image: ImageInfo; analysis: AnalysisResult | null }) {
  const shape = image.processed_shape;
  const [axis, setAxis] = useState<Axis>("axial");
  const count = shape ? sliceCount(shape, axis) : 0;
  const [index, setIndex] = useState(Math.floor(count / 2));
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [showOverlay, setShowOverlay] = useState(false);
  const [overlaySrc, setOverlaySrc] = useState<string | null>(null);
  const [overlayError, setOverlayError] = useState("");
  const [overlayLoading, setOverlayLoading] = useState(false);
  const [overlayOpacity, setOverlayOpacity] = useState(0.75);
  const axialCount = shape?.[2] ?? 0;
  const overlayIndex = analysis?.slice_index ?? Math.floor(axialCount / 2);
  const overlayAvailable = !!analysis && analysis.image_id === image.id && analysis.status !== "failed";
  const overlayMatchesSlice = axis === "axial" && index === overlayIndex;
  const displayIndex = Math.min(index, count - 1);

  function changeAxis(nextAxis: Axis) {
    setAxis(nextAxis);
    setIndex(Math.floor(sliceCount(shape ?? [], nextAxis) / 2));
  }

  useEffect(() => {
    if (!count) {
      setSrc(null);
      return;
    }
    const ctrl = new AbortController();
    let url: string | null = null;
    setSrc(null);
    setError("");
    api.sliceUrl(image.id, axis, displayIndex, ctrl.signal)
      .then((u) => { url = u; setSrc(u); setError(""); })
      .catch((e: Error) => { if (e.name !== "AbortError") setError(e.message); });
    return () => { ctrl.abort(); if (url) URL.revokeObjectURL(url); };
  }, [image.id, axis, displayIndex, count]);

  useEffect(() => {
    if (!showOverlay || !overlayAvailable || !overlayMatchesSlice || !analysis) {
      setOverlaySrc(null);
      setOverlayError("");
      setOverlayLoading(false);
      return;
    }

    const ctrl = new AbortController();
    let url: string | null = null;
    let active = true;
    setOverlaySrc(null);
    setOverlayError("");
    setOverlayLoading(true);
    api.overlayUrl(image.id, analysis.id, ctrl.signal)
      .then((u) => { url = u; setOverlaySrc(u); })
      .catch((e: Error) => { if (e.name !== "AbortError") setOverlayError(e.message); })
      .finally(() => { if (active) setOverlayLoading(false); });
    return () => {
      active = false;
      ctrl.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [showOverlay, overlayAvailable, overlayMatchesSlice, image.id, analysis]);

  if (!shape || !count) return <div className="panel empty-state">This volume has no processed slices to display.</div>;
  return (
    <div className="viewer">
      <div className="viewer-toolbar">
        <strong>Image review</strong>
        <span>{axis[0].toUpperCase() + axis.slice(1)} plane · {count} available slices</span>
      </div>
      <div className="viewer-screen">
        <div className="viewer-layer-stack">
          {src ? <img src={src} alt={`${axis} slice ${displayIndex + 1}`} className="base-image" /> : (
            <div className="viewer-placeholder" role={error ? "alert" : "status"}>
              <Icon name={error ? "image" : "scan"} />
              <strong>{error ? "Slice unavailable" : "Loading image slice"}</strong>
              <span>{error || "Retrieving the selected scan from the imaging service…"}</span>
            </div>
          )}
          {showOverlay && overlaySrc && (
            <img
              src={overlaySrc}
              alt={`AI segmentation overlay for slice ${displayIndex + 1}`}
              className="overlay-layer"
              style={{ opacity: overlayOpacity }}
            />
          )}
        </div>
      </div>

      <div className="viewer-controls">
        <label>Plane
          <select value={axis} onChange={(e) => changeAxis(e.target.value as Axis)}>
            <option value="axial">Axial</option><option value="coronal">Coronal</option>
            <option value="sagittal">Sagittal</option>
          </select>
        </label>
        <div className="slice-navigation" aria-label="Slice navigation">
          <button type="button" className="btn btn-secondary" aria-label="Previous slice" disabled={displayIndex <= 0} onClick={() => setIndex(displayIndex - 1)}><Icon name="arrow" style={{ transform: "rotate(180deg)" }} /></button>
          <span className="slice-count">Slice {displayIndex + 1} / {count}</span>
          <button type="button" className="btn btn-secondary" aria-label="Next slice" disabled={displayIndex >= count - 1} onClick={() => setIndex(displayIndex + 1)}><Icon name="arrow" /></button>
        </div>
        <label className="grow">Navigate slices
          <input aria-label="Navigate slices" type="range" min={0} max={count - 1} value={displayIndex} onChange={(e) => setIndex(Number(e.target.value))} />
        </label>
        {overlayAvailable && (
          <button
            type="button"
            className="btn btn-secondary"
            aria-pressed={showOverlay}
            onClick={() => {
              if (!showOverlay) {
                setAxis("axial");
                setIndex(overlayIndex);
              }
              setShowOverlay(!showOverlay);
            }}
          >
            {showOverlay ? "Hide AI overlay" : "Show AI overlay"}
          </button>
        )}
      </div>

      {overlayAvailable && (
        <div className="viewer-legend">
          <div className="legend-item"><span className="legend-swatch ct" />CT image</div>
          <div className="legend-item"><span className="legend-swatch overlay" />AI segmentation mask</div>
        </div>
      )}

      {overlayAvailable && showOverlay && (
        <label className="slider-label">
          Overlay opacity
          <input type="range" min={0.2} max={1} step={0.05} value={overlayOpacity} onChange={(e) => setOverlayOpacity(Number(e.target.value))} />
        </label>
      )}

      {showOverlay && !overlayMatchesSlice && <p className="hint">The saved overlay is available on axial slice {overlayIndex + 1}; select it to view the segmentation.</p>}
      {overlayLoading && <p className="hint" role="status">Loading segmentation overlay…</p>}
      {overlayError && <p className="error" role="alert">Could not load segmentation overlay: {overlayError}</p>}
    </div>
  );
}
