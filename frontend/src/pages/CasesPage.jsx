/**
 * CasesPage.jsx — Case Management
 * ==================================
 * Lists all imaging cases uploaded by the current user.
 * Allows searching, filtering by status, and deleting cases.
 */

import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import apiClient, { getErrorMessage } from '../api/client.js';

function StatusBadge({ status }) {
  const classMap = {
    uploaded:      'badge-uploaded',
    preprocessing: 'badge-processing',
    ready:         'badge-ready',
    analyzing:     'badge-analyzing',
    analyzed:      'badge-analyzed',
    failed:        'badge-failed',
  };
  return <span className={`badge ${classMap[status] || 'badge-uploaded'}`}>{status}</span>;
}

function formatBytes(bytes) {
  if (!bytes) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function CasesPage() {
  const [cases, setCases]         = useState([]);
  const [total, setTotal]         = useState(0);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState('');
  const [deleteId, setDeleteId]   = useState(null);
  const [searchTerm, setSearch]   = useState('');
  const [statusFilter, setStatus] = useState('');
  const [deleting, setDeleting]   = useState(false);

  useEffect(() => { fetchCases(); }, [statusFilter]);

  const fetchCases = async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ limit: 100 });
      if (statusFilter) params.append('status_filter', statusFilter);
      const response = await apiClient.get(`/api/cases?${params}`);
      setCases(response.data.cases || []);
      setTotal(response.data.total || 0);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (caseId) => {
    setDeleting(true);
    try {
      await apiClient.delete(`/api/cases/${caseId}`);
      setCases(prev => prev.filter(c => c.id !== caseId));
      setDeleteId(null);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setDeleting(false);
    }
  };

  // Filter by search term on the client side
  const filtered = cases.filter(c =>
    c.case_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
    c.modality.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div className="page-content animate-fade-in">
      <div className="page-header">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <h1 className="page-title">Imaging Cases</h1>
            <p className="page-subtitle">
              {total} case{total !== 1 ? 's' : ''} in your workspace
            </p>
          </div>
          <Link to="/upload" className="btn btn-primary">
            ⬆️ Upload New Case
          </Link>
        </div>
      </div>

      {error && <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>⚠️ {error}</div>}

      {/* Filters */}
      <div style={{ display: 'flex', gap: '1rem', marginBottom: '1.5rem', flexWrap: 'wrap' }}>
        <input
          type="text"
          className="form-input"
          placeholder="🔍 Search by case name or modality..."
          value={searchTerm}
          onChange={e => setSearch(e.target.value)}
          style={{ maxWidth: '340px' }}
        />
        <select
          className="form-input"
          value={statusFilter}
          onChange={e => setStatus(e.target.value)}
          style={{ maxWidth: '180px' }}
        >
          <option value="">All statuses</option>
          <option value="uploaded">Uploaded</option>
          <option value="ready">Ready</option>
          <option value="analyzing">Analyzing</option>
          <option value="analyzed">Analyzed</option>
          <option value="failed">Failed</option>
        </select>
        <button className="btn btn-secondary btn-sm" onClick={fetchCases}>
          🔄 Refresh
        </button>
      </div>

      {/* Table */}
      {loading ? (
        <div className="loading-overlay">
          <div className="spinner"></div>
          <span>Loading cases...</span>
        </div>
      ) : filtered.length === 0 ? (
        <div className="empty-state">
          <span className="empty-state-icon">🗂️</span>
          <p className="empty-state-title">No cases found</p>
          <p className="empty-state-text">
            {searchTerm ? 'Try a different search term.' : 'Upload your first medical image to get started.'}
          </p>
          {!searchTerm && <Link to="/upload" className="btn btn-primary">Upload Image</Link>}
        </div>
      ) : (
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Case Name</th>
                <th>Modality</th>
                <th>Region</th>
                <th>File Size</th>
                <th>Status</th>
                <th>Uploaded</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map(c => (
                <tr key={c.id}>
                  <td style={{ fontFamily: 'var(--font-mono)', fontSize: 'var(--text-xs)', color: 'var(--color-text-muted)' }}>
                    #{c.id}
                  </td>
                  <td style={{ fontWeight: 600 }}>{c.case_name}</td>
                  <td style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-sm)' }}>
                    {c.modality}
                  </td>
                  <td style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-sm)' }}>
                    {c.anatomical_region}
                  </td>
                  <td style={{ color: 'var(--color-text-muted)', fontSize: 'var(--text-xs)', fontFamily: 'var(--font-mono)' }}>
                    {formatBytes(c.file_size_bytes)}
                  </td>
                  <td><StatusBadge status={c.status} /></td>
                  <td style={{ color: 'var(--color-text-muted)', fontSize: 'var(--text-xs)' }}>
                    {new Date(c.created_at).toLocaleDateString()}
                  </td>
                  <td>
                    <button
                      className="btn btn-danger btn-sm"
                      onClick={() => setDeleteId(c.id)}
                      title="Delete case"
                    >
                      🗑️
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {deleteId && (
        <div className="modal-overlay" onClick={() => setDeleteId(null)}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <h2 className="modal-title">🗑️ Delete Case?</h2>
            <p style={{ color: 'var(--color-text-secondary)', marginBottom: '1.5rem' }}>
              This will permanently delete the case and its uploaded image file. This action cannot be undone.
            </p>
            <div style={{ display: 'flex', gap: '1rem', justifyContent: 'flex-end' }}>
              <button className="btn btn-secondary" onClick={() => setDeleteId(null)}>
                Cancel
              </button>
              <button
                className={`btn btn-danger ${deleting ? 'btn-loading' : ''}`}
                onClick={() => handleDelete(deleteId)}
                disabled={deleting}
              >
                {deleting ? 'Deleting...' : 'Delete Permanently'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
