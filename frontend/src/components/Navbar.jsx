/**
 * Navbar.jsx — Navigation Bar
 * =============================
 * The top navigation bar shown on all authenticated pages.
 * Shows the brand logo, navigation links, and user avatar with logout.
 */

import React, { useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import apiClient from '../api/client.js';

export default function Navbar() {
  const navigate = useNavigate();
  const [showUserMenu, setShowUserMenu] = useState(false);

  // Get user info from localStorage (saved at login)
  const user = JSON.parse(localStorage.getItem('user') || '{}');
  const initials = user.username
    ? user.username.slice(0, 2).toUpperCase()
    : 'U';

  const handleLogout = async () => {
    try {
      await apiClient.post('/api/auth/logout');
    } catch {
      // Ignore — backend logout is fire-and-forget
    } finally {
      // Always clear the local token and redirect
      localStorage.removeItem('access_token');
      localStorage.removeItem('user');
      navigate('/login');
    }
  };

  return (
    <nav className="navbar">
      {/* Brand / Logo */}
      <NavLink to="/" className="navbar-brand">
        <div className="navbar-brand-icon">🫀</div>
        <span>
          Artery<span className="text-gradient">AI</span>
        </span>
      </NavLink>

      {/* Navigation Links */}
      <div className="navbar-nav">
        <NavLink
          to="/"
          end
          className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
        >
          📊 Dashboard
        </NavLink>
        <NavLink
          to="/cases"
          className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
        >
          🗂️ Cases
        </NavLink>
        <NavLink
          to="/upload"
          className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
        >
          ⬆️ Upload
        </NavLink>
      </div>

      {/* User Actions */}
      <div className="navbar-actions" style={{ position: 'relative' }}>
        {/* User role badge */}
        <span
          className="badge"
          style={{
            background: 'rgba(6,182,212,0.15)',
            color: '#22d3ee',
            fontSize: '0.7rem'
          }}
        >
          {user.role || 'researcher'}
        </span>

        {/* Avatar + dropdown */}
        <div
          className="user-avatar"
          onClick={() => setShowUserMenu(!showUserMenu)}
          title={user.username || 'User'}
        >
          {initials}
        </div>

        {/* Dropdown menu */}
        {showUserMenu && (
          <div
            style={{
              position: 'absolute',
              top: '48px',
              right: 0,
              background: 'var(--color-bg-secondary)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-lg)',
              padding: '0.5rem',
              minWidth: '180px',
              boxShadow: 'var(--shadow-lg)',
              zIndex: 101,
              animation: 'slideUp var(--transition-fast)',
            }}
            onMouseLeave={() => setShowUserMenu(false)}
          >
            <div style={{
              padding: '0.75rem 1rem',
              borderBottom: '1px solid var(--color-border)',
              marginBottom: '0.5rem'
            }}>
              <div style={{ fontWeight: 600, fontSize: 'var(--text-sm)' }}>
                {user.username}
              </div>
              <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-muted)' }}>
                {user.email}
              </div>
            </div>
            <NavLink
              to="/profile"
              className="nav-link"
              style={{ display: 'flex', width: '100%' }}
              onClick={() => setShowUserMenu(false)}
            >
              👤 My Profile
            </NavLink>
            <button
              className="nav-link btn-danger"
              style={{
                width: '100%',
                justifyContent: 'flex-start',
                background: 'transparent',
                border: 'none',
                borderRadius: 'var(--radius-md)',
                color: '#f87171',
                fontSize: 'var(--text-sm)',
                padding: '0.5rem 1rem',
                cursor: 'pointer',
              }}
              onClick={handleLogout}
            >
              🚪 Logout
            </button>
          </div>
        )}
      </div>
    </nav>
  );
}
