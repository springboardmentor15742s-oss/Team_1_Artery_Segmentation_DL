/**
 * UploadPage.jsx — Medical Image Upload
 * =======================================
 * Allows researchers and clinicians to upload a retinal fundus image
 * (from the DRIVE dataset or similar) to the platform.
 *
 * What this page does:
 * 1. Shows a form to enter case details (name, modality, region)
 * 2. Lets the user pick an image file (PNG, JPG, TIFF supported)
 * 3. Sends the file + details to the FastAPI backend
 * 4. Shows success or error messages clearly
 */

import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import apiClient, { getErrorMessage } from '../api/client.js';

// Maximum allowed file size: 50 MB
const MAX_FILE_SIZE_MB = 50;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;

// Accepted image formats for retinal / medical images
const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/tiff', 'image/bmp'];
const ACCEPTED_EXTENSIONS = '.png, .jpg, .jpeg, .tif, .tiff, .bmp';

export default function UploadPage() {
  const navigate = useNavigate();

  // Form fields
  const [caseName,        setCaseName]        = useState('');
  const [modality,        setModality]        = useState('Retinal Fundus');
  const [anatomicalRegion, setAnatomicalRegion] = useState('Retina');
  const [notes,           setNotes]           = useState('');
  const [selectedFile,    setSelectedFile]    = useState(null);
  const [preview,         setPreview]         = useState(null);  // image preview URL

  // UI state
  const [loading,  setLoading]  = useState(false);
  const [error,    setError]    = useState('');
  const [success,  setSuccess]  = useState('');
  const [fileError, setFileError] = useState('');

  // ---------- File selection handler ----------
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    setFileError('');
    setPreview(null);
    setSelectedFile(null);

    if (!file) return;

    // Check file type
    if (!ACCEPTED_TYPES.includes(file.type) && !file.name.match(/\.(tif|tiff)$/i)) {
      setFileError(`Unsupported file type. Please select: ${ACCEPTED_EXTENSIONS}`);
      return;
    }

    // Check file size
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setFileError(`File is too large. Maximum allowed size is ${MAX_FILE_SIZE_MB} MB.`);
      return;
    }

    setSelectedFile(file);

    // Show a preview for PNG/JPG files
    if (file.type === 'image/png' || file.type === 'image/jpeg') {
      const reader = new FileReader();
      reader.onload = (ev) => setPreview(ev.target.result);
      reader.readAsDataURL(file);
    }
  };

  // ---------- Form submission ----------
  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setSuccess('');

    if (!selectedFile) {
      setError('Please select an image file before uploading.');
      return;
    }

    setLoading(true);

    try {
      // Use FormData to send both file and text fields together
      const formData = new FormData();
      formData.append('file',             selectedFile);
      formData.append('case_name',        caseName);
      formData.append('modality',         modality);
      formData.append('anatomical_region', anatomicalRegion);
      formData.append('notes',            notes);

      await apiClient.post('/api/cases/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      setSuccess('✅ Image uploaded successfully! Redirecting to cases list...');
      setTimeout(() => navigate('/cases'), 2000);

    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  // ---------- Helper: human-readable file size ----------
  const formatBytes = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="page-content animate-fade-in">
      {/* Page Header */}
      <div className="page-header">
        <h1 className="page-title">Upload Medical Image</h1>
        <p className="page-subtitle">
          Upload a retinal fundus image for vessel segmentation analysis.
          Only de-identified research images should be uploaded.
        </p>
      </div>

      {/* Alerts */}
      {error   && <div className="alert alert-error"   style={{ marginBottom: '1.5rem' }}>⚠️ {error}</div>}
      {success && <div className="alert alert-success" style={{ marginBottom: '1.5rem' }}>{success}</div>}

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', alignItems: 'start' }}>

        {/* ---- Upload Form ---- */}
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: '1.5rem' }}>Case Details</h2>

          <form onSubmit={handleSubmit}>
            {/* Case Name */}
            <div className="form-group">
              <label className="form-label" htmlFor="case-name">Case Name *</label>
              <input
                id="case-name"
                type="text"
                className="form-input"
                placeholder="e.g. DRIVE_Training_01"
                value={caseName}
                onChange={e => setCaseName(e.target.value)}
                required
              />
              <span className="form-hint">A short, descriptive name for this imaging case.</span>
            </div>

            {/* Modality */}
            <div className="form-group">
              <label className="form-label" htmlFor="modality">Imaging Modality *</label>
              <select
                id="modality"
                className="form-input"
                value={modality}
                onChange={e => setModality(e.target.value)}
                required
              >
                <option value="Retinal Fundus">Retinal Fundus Photography</option>
                <option value="CT Angiography">CT Angiography (CTA)</option>
                <option value="Coronary Angiography">Coronary Angiography</option>
                <option value="MRI">MRI</option>
                <option value="Other">Other</option>
              </select>
            </div>

            {/* Anatomical Region */}
            <div className="form-group">
              <label className="form-label" htmlFor="region">Anatomical Region *</label>
              <select
                id="region"
                className="form-input"
                value={anatomicalRegion}
                onChange={e => setAnatomicalRegion(e.target.value)}
                required
              >
                <option value="Retina">Retina</option>
                <option value="Coronary">Coronary Arteries</option>
                <option value="Carotid">Carotid Arteries</option>
                <option value="Cerebral">Cerebral Vessels</option>
                <option value="Other">Other</option>
              </select>
            </div>

            {/* Notes */}
            <div className="form-group">
              <label className="form-label" htmlFor="notes">Notes (optional)</label>
              <textarea
                id="notes"
                className="form-input"
                placeholder="Any additional information about this case..."
                value={notes}
                onChange={e => setNotes(e.target.value)}
                rows={3}
                style={{ resize: 'vertical' }}
              />
            </div>

            {/* File Upload */}
            <div className="form-group">
              <label className="form-label" htmlFor="image-file">Image File *</label>
              <input
                id="image-file"
                type="file"
                className="form-input"
                accept={ACCEPTED_EXTENSIONS}
                onChange={handleFileChange}
                style={{ padding: '0.4rem' }}
              />
              <span className="form-hint">
                Accepted: PNG, JPG, TIFF, BMP. Max size: {MAX_FILE_SIZE_MB} MB.
              </span>
              {fileError && (
                <div className="alert alert-error" style={{ marginTop: '0.5rem', fontSize: '0.85rem' }}>
                  ⚠️ {fileError}
                </div>
              )}
            </div>

            {/* Selected file info */}
            {selectedFile && (
              <div className="alert alert-info" style={{ marginBottom: '1rem', fontSize: '0.85rem' }}>
                📁 <strong>{selectedFile.name}</strong> — {formatBytes(selectedFile.size)}
              </div>
            )}

            {/* Submit Button */}
            <button
              type="submit"
              className={`btn btn-primary btn-lg w-full ${loading ? 'btn-loading' : ''}`}
              disabled={loading || !!fileError || !selectedFile}
            >
              {loading ? 'Uploading...' : '⬆️ Upload Image'}
            </button>
          </form>

          {/* Disclaimer */}
          <div className="alert alert-info" style={{ marginTop: '1.5rem', fontSize: '0.8rem' }}>
            🔬 <strong>Research use only.</strong> Do not upload images containing
            real patient-identifiable information. Use only de-identified or
            synthetic datasets approved for research.
          </div>
        </div>

        {/* ---- Preview Panel ---- */}
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: '1.5rem' }}>Image Preview</h2>

          {preview ? (
            <div style={{ textAlign: 'center' }}>
              <img
                src={preview}
                alt="Selected medical image preview"
                style={{
                  maxWidth: '100%',
                  maxHeight: '380px',
                  borderRadius: '8px',
                  border: '1px solid var(--color-border)',
                  objectFit: 'contain',
                }}
              />
              <p style={{ marginTop: '0.75rem', fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>
                Preview of selected image (PNG/JPG only)
              </p>
            </div>
          ) : (
            <div className="empty-state" style={{ padding: '3rem 1rem' }}>
              <span className="empty-state-icon">🖼️</span>
              <p className="empty-state-title">No image selected</p>
              <p className="empty-state-text">
                Select a PNG or JPG file to see a preview here.
                TIFF files will upload without a preview.
              </p>
            </div>
          )}

          {/* What happens after upload */}
          <div style={{ marginTop: '2rem' }}>
            <h3 style={{ fontSize: 'var(--text-sm)', fontWeight: 600, marginBottom: '0.75rem', color: 'var(--color-text-secondary)' }}>
              📋 What happens after upload?
            </h3>
            <ol style={{ fontSize: '0.82rem', color: 'var(--color-text-muted)', paddingLeft: '1.2rem', lineHeight: 1.8 }}>
              <li>File is validated and safely stored on the server</li>
              <li>Case metadata is saved to the database</li>
              <li>Basic preprocessing pipeline runs automatically</li>
              <li>Status changes to <strong>ready</strong> when complete</li>
              <li>🤖 AI segmentation available in <strong>Milestone 2</strong></li>
            </ol>
          </div>
        </div>

      </div>
    </div>
  );
}
