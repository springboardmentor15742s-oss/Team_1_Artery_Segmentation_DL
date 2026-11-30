/**
 * DashboardPage.jsx — Main Dashboard
 * =====================================
 * The home page after login.
 * Shows summary statistics: total cases, cases by status, recent activity.
 */

import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import apiClient, { getErrorMessage } from '../api/client.js';

export default function DashboardPage() {
  const [cases, setCases]       = useState([]);
  const [loading, setLoading]   = useState(true);
  const [error, setError]       = useState('');

  const user = JSON.parse(localStorage.getItem('user') || '{}');

  useEffect(() => {
    fetchCases();
  }, []);

  const fetchCases = async () => {
    try {
      const response = await apiClient.get('/api/cases?limit=100');
      setCases(response.data.cases || []);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  // Compute statistics from the cases list
  const stats = {
    total:       cases.length,
    uploaded:    cases.filter(c => c.status === 'uploaded').length,
    ready:       cases.filter(c => c.status === 'ready').length,
    analyzing:   cases.filter(c => c.status === 'analyzing').length,
    analyzed:    cases.filter(c => c.status === 'analyzed').length,
    failed:      cases.filter(c => c.status === 'failed').length,
  };

  // Get the 5 most recent cases for the "recent activity" section
  const recentCases = cases.slice(0, 5);

  const getStatusBadgeClass = (status) => {
    const map = {
      uploaded:    'badge-uploaded',
      preprocessing: 'badge-processing',
      ready:       'badge-ready',
      analyzing:   'badge-analyzing',
      analyzed:    'badge-analyzed',
      failed:      'badge-failed',
    };
    return map[status] || 'badge-uploaded';
  };

  if (loading) {
    return (
      <div className="page-content">
        <div className="loading-overlay">
          <div className="spinner"></div>
          <span>Loading dashboard...</span>
        </div>
      </div>
    );
  }

  return (
    <div className="page-content animate-fade-in">
      {/* Page Header */}
      <div className="page-header">
        <h1 className="page-title">
          Welcome back, <span className="text-gradient">{user.username || 'Researcher'}</span> 👋
        </h1>
        <p className="page-subtitle">
          Here's your artery imaging case overview for today.
        </p>
      </div>

      {/* Error */}
      {error && <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>⚠️ {error}</div>}

      {/* Statistics Cards */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon" style={{ background: 'rgba(6,182,212,0.15)' }}>📊</div>
          <div className="stat-value">{stats.total}</div>
          <div className="stat-label">Total Cases</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon" style={{ background: 'rgba(16,185,129,0.15)' }}>✅</div>
          <div className="stat-value">{stats.ready}</div>
          <div className="stat-label">Ready for Analysis</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon" style={{ background: 'rgba(59,130,246,0.15)' }}>📤</div>
          <div className="stat-value">{stats.uploaded}</div>
          <div className="stat-label">Recently Uploaded</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon" style={{ background: 'rgba(139,92,246,0.15)' }}>🤖</div>
          <div className="stat-value">{stats.analyzed}</div>
          <div className="stat-label">Analyzed</div>
        </div>
      </div>

      {/* Quick Actions + Recent Activity (two-column layout) */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr', gap: '1.5rem', alignItems: 'start' }}>
        {/* Quick Actions */}
        <div className="card">
          <div className="section-header" style={{ marginBottom: '1.25rem' }}>
            <h2 className="section-title">Quick Actions</h2>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <Link to="/upload" className="btn btn-primary" style={{ justifyContent: 'flex-start' }}>
              ⬆️ Upload New Image
            </Link>
            <Link to="/cases" className="btn btn-secondary" style={{ justifyContent: 'flex-start' }}>
              🗂️ View All Cases
            </Link>
            <Link to="/profile" className="btn btn-secondary" style={{ justifyContent: 'flex-start' }}>
              👤 Manage Profile
            </Link>
          </div>

          {/* AI Analysis placeholder */}
          <div className="alert alert-info" style={{ marginTop: '1.5rem', fontSize: '0.8rem' }}>
            🔬 <strong>AI Segmentation</strong> — Coming in Milestone 2.
            Current status: data pipeline ready.
          </div>
        </div>

        {/* Recent Cases */}
        <div className="card">
          <div className="section-header">
            <h2 className="section-title">Recent Cases</h2>
            <Link to="/cases" className="btn btn-secondary btn-sm">View All</Link>
          </div>

          {recentCases.length === 0 ? (
            <div className="empty-state" style={{ padding: '3rem 1rem' }}>
              <span className="empty-state-icon">🖼️</span>
              <p className="empty-state-title">No cases yet</p>
              <p className="empty-state-text">Upload your first medical image to get started.</p>
              <Link to="/upload" className="btn btn-primary">Upload Image</Link>
            </div>
          ) : (
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Case Name</th>
                    <th>Modality</th>
                    <th>Status</th>
                    <th>Uploaded</th>
                  </tr>
                </thead>
                <tbody>
                  {recentCases.map(c => (
                    <tr key={c.id}>
                      <td style={{ fontWeight: 500 }}>{c.case_name}</td>
                      <td style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-xs)' }}>
                        {c.modality}
                      </td>
                      <td>
                        <span className={`badge ${getStatusBadgeClass(c.status)}`}>
                          {c.status}
                        </span>
                      </td>
                      <td style={{ color: 'var(--color-text-secondary)', fontSize: 'var(--text-xs)' }}>
                        {new Date(c.created_at).toLocaleDateString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
