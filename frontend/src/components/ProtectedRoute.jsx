/**
 * ProtectedRoute.jsx — Authentication Guard
 * ==========================================
 * This component checks if the user is logged in before allowing
 * access to protected pages like Dashboard, Cases, Upload.
 *
 * How it works:
 * - It checks localStorage for an access_token
 * - If found → renders the requested page (via <Outlet />)
 * - If not found → redirects to /login
 *
 * This prevents unauthenticated users from accessing medical data pages.
 */

import React from 'react';
import { Navigate, Outlet } from 'react-router-dom';

export default function ProtectedRoute() {
  // Check if a JWT token exists in localStorage
  const token = localStorage.getItem('access_token');

  // If no token → redirect to login
  if (!token) {
    return <Navigate to="/login" replace />;
  }

  // Token exists → render the child route/page
  return <Outlet />;
}
