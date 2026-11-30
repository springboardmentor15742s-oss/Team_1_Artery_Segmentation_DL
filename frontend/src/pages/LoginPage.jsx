/**
 * LoginPage.jsx — User Login
 * ===========================
 * The login page where users enter their email and password.
 * On success, saves the JWT token and user info to localStorage,
 * then redirects to the Dashboard.
 */

import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import apiClient, { getErrorMessage } from '../api/client.js';

export default function LoginPage() {
  const navigate = useNavigate();

  // Form field values
  const [email, setEmail]       = useState('');
  const [password, setPassword] = useState('');

  // UI state
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState('');

  const handleLogin = async (e) => {
    e.preventDefault();  // Prevent default form submit (page reload)
    setLoading(true);
    setError('');

    try {
      const response = await apiClient.post('/api/auth/login', { email, password });
      const { access_token, user } = response.data;

      // Save the token and user info so we stay logged in across page refreshes
      localStorage.setItem('access_token', access_token);
      localStorage.setItem('user', JSON.stringify(user));

      // Redirect to the dashboard
      navigate('/');
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="auth-card animate-fade-in">
        {/* Logo */}
        <div className="auth-logo">
          <div className="auth-logo-icon">🫀</div>
          <h1 className="auth-title">
            Welcome to <span className="text-gradient">ArteryAI</span>
          </h1>
          <p className="auth-subtitle">
            Sign in to access the medical image analysis platform
          </p>
        </div>

        {/* Error message */}
        {error && (
          <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
            ⚠️ {error}
          </div>
        )}

        {/* Login form */}
        <form className="auth-form" onSubmit={handleLogin}>
          <div className="form-group">
            <label className="form-label" htmlFor="login-email">
              Email Address
            </label>
            <input
              id="login-email"
              type="email"
              className="form-input"
              placeholder="researcher@hospital.org"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoComplete="email"
              autoFocus
            />
          </div>

          <div className="form-group">
            <label className="form-label" htmlFor="login-password">
              Password
            </label>
            <input
              id="login-password"
              type="password"
              className="form-input"
              placeholder="Enter your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              autoComplete="current-password"
            />
          </div>

          <button
            type="submit"
            className={`btn btn-primary btn-lg w-full ${loading ? 'btn-loading' : ''}`}
            disabled={loading}
            style={{ marginTop: '0.5rem' }}
          >
            {loading ? 'Signing in...' : '🔐 Sign In'}
          </button>
        </form>

        {/* Divider */}
        <div className="auth-divider">or</div>

        {/* Info box */}
        <div className="alert alert-info" style={{ fontSize: '0.8rem' }}>
          🔬 This platform is for authorized medical researchers and clinicians only.
          All uploads are de-identified for research purposes.
        </div>

        {/* Switch to register */}
        <p className="auth-switch">
          Don't have an account?{' '}
          <Link to="/register">Create one here</Link>
        </p>
      </div>
    </div>
  );
}
