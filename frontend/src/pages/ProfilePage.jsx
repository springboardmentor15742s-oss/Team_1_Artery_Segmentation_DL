/**
 * ProfilePage.jsx — User Profile & Account Management
 * =====================================================
 * Shows the currently logged-in user's details.
 * Allows them to update their username and view account info.
 * Also provides a logout button.
 */

import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';

export default function ProfilePage() {
  const navigate = useNavigate();

  // Load user info saved at login from localStorage
  const storedUser = JSON.parse(localStorage.getItem('user') || '{}');

  const [username, setUsername] = useState(storedUser.username || '');
  const [success,  setSuccess]  = useState('');
  const [error,    setError]    = useState('');

  // ---------- Logout ----------
  const handleLogout = () => {
    localStorage.removeItem('access_token');
    localStorage.removeItem('user');
    navigate('/login');
  };

  // ---------- Save profile (UI only for Milestone 1) ----------
  const handleSave = (e) => {
    e.preventDefault();
    setError('');
    setSuccess('');

    if (!username.trim()) {
      setError('Username cannot be empty.');
      return;
    }

    // Update the stored user object so the Dashboard greeting updates too
    const updated = { ...storedUser, username: username.trim() };
    localStorage.setItem('user', JSON.stringify(updated));
    setSuccess('Profile updated successfully!');
  };

  return (
    <div className="page-content animate-fade-in">
      {/* Page Header */}
      <div className="page-header">
        <h1 className="page-title">My Profile</h1>
        <p className="page-subtitle">View and manage your account details.</p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', alignItems: 'start' }}>

        {/* ---- Account Info Card ---- */}
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: '1.5rem' }}>Account Information</h2>

          {error   && <div className="alert alert-error"   style={{ marginBottom: '1rem' }}>⚠️ {error}</div>}
          {success && <div className="alert alert-success" style={{ marginBottom: '1rem' }}>✅ {success}</div>}

          <form onSubmit={handleSave}>
            {/* Username */}
            <div className="form-group">
              <label className="form-label" htmlFor="profile-username">Username</label>
              <input
                id="profile-username"
                type="text"
                className="form-input"
                value={username}
                onChange={e => setUsername(e.target.value)}
              />
            </div>

            {/* Email — read-only */}
            <div className="form-group">
              <label className="form-label">Email Address</label>
              <input
                type="email"
                className="form-input"
                value={storedUser.email || '—'}
                readOnly
                style={{ cursor: 'not-allowed', opacity: 0.7 }}
              />
              <span className="form-hint">Email cannot be changed after registration.</span>
            </div>

            {/* Role — read-only */}
            <div className="form-group">
              <label className="form-label">Role</label>
              <input
                type="text"
                className="form-input"
                value={storedUser.role ? storedUser.role.charAt(0).toUpperCase() + storedUser.role.slice(1) : '—'}
                readOnly
                style={{ cursor: 'not-allowed', opacity: 0.7 }}
              />
              <span className="form-hint">Role is assigned at registration.</span>
            </div>

            <button type="submit" className="btn btn-primary" style={{ marginTop: '0.5rem' }}>
              💾 Save Changes
            </button>
          </form>
        </div>

        {/* ---- Session & Security Card ---- */}
        <div className="card">
          <h2 className="section-title" style={{ marginBottom: '1.5rem' }}>Session & Security</h2>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>

            {/* Logged in as */}
            <div style={{ padding: '1rem', background: 'var(--color-surface-raised)', borderRadius: '8px' }}>
              <p style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)', marginBottom: '0.25rem' }}>
                Currently logged in as
              </p>
              <p style={{ fontWeight: 600 }}>
                {storedUser.username || 'Unknown'} ({storedUser.email || '—'})
              </p>
            </div>

            {/* Token info */}
            <div className="alert alert-info" style={{ fontSize: '0.82rem' }}>
              🔐 You are authenticated using a <strong>JWT token</strong>.
              Tokens expire automatically. If you are logged out unexpectedly,
              simply sign in again.
            </div>

            {/* Logout button */}
            <button
              className="btn btn-danger btn-lg"
              onClick={handleLogout}
              style={{ marginTop: '0.5rem' }}
            >
              🚪 Sign Out
            </button>

            {/* Placeholder note */}
            <div className="alert alert-info" style={{ fontSize: '0.8rem' }}>
              🔧 <strong>Password change</strong> and <strong>2FA</strong> features
              are planned for a future milestone.
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
