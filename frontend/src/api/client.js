/**
 * client.js — Axios API Client
 * ==============================
 * This file sets up a pre-configured Axios instance that is used
 * for ALL communication between the React frontend and FastAPI backend.
 *
 * Why use a centralized client instead of calling axios directly?
 * - All requests automatically include the JWT token (no repetition)
 * - Base URL is set once — easy to change for production
 * - Handles 401 "unauthorized" errors globally (auto-logout if token expires)
 * - Consistent error handling across the entire frontend
 */

import axios from 'axios';

// Base URL — in development, Vite proxies /api to http://localhost:8000
// so we just use '' (empty string = same origin as the frontend)
const API_BASE_URL = '';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000, // 30 seconds timeout
  headers: {
    'Content-Type': 'application/json',
  },
});

// ---- REQUEST INTERCEPTOR ----
// Runs before every request is sent.
// Automatically adds the JWT token from localStorage to the Authorization header.
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('access_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// ---- RESPONSE INTERCEPTOR ----
// Runs when a response is received.
// If the backend returns 401 (Unauthorized), the token has expired.
// We automatically clear localStorage and redirect to login.
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      // Token expired or invalid — log out the user
      localStorage.removeItem('access_token');
      localStorage.removeItem('user');
      // Redirect to login page (avoid import cycle by using window.location)
      if (window.location.pathname !== '/login') {
        window.location.href = '/login';
      }
    }
    return Promise.reject(error);
  }
);

// ---- Helper: extract error message ----
// FastAPI returns errors as { detail: "message" }
// This helper gives us a clean string to show in the UI
export function getErrorMessage(error) {
  if (error?.response?.data?.detail) {
    return error.response.data.detail;
  }
  if (error?.message) {
    return error.message;
  }
  return 'An unexpected error occurred. Please try again.';
}

export default apiClient;
