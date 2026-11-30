/**
 * App.jsx — Main Application with Routing
 * =========================================
 * This is the root component. It sets up React Router so the browser
 * URL determines which page to show:
 *
 *   /login       → LoginPage
 *   /register    → RegisterPage
 *   /            → Dashboard (protected — must be logged in)
 *   /cases       → Case list (protected)
 *   /upload      → Upload image (protected)
 *   /profile     → User profile (protected)
 *
 * "Protected" routes require a valid login token.
 * If not logged in, the user is redirected to /login.
 */

import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';

import LoginPage    from './pages/LoginPage.jsx';
import RegisterPage from './pages/RegisterPage.jsx';
import Dashboard    from './pages/DashboardPage.jsx';
import CasesPage    from './pages/CasesPage.jsx';
import UploadPage   from './pages/UploadPage.jsx';
import ProfilePage  from './pages/ProfilePage.jsx';
import ProtectedRoute from './components/ProtectedRoute.jsx';
import Navbar       from './components/Navbar.jsx';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        {/* Public routes — no login required */}
        <Route path="/login"    element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />

        {/* Protected routes — must be logged in */}
        <Route element={<ProtectedRoute />}>
          {/* Navbar is shown only for authenticated pages */}
          <Route element={<WithNavbar />}>
            <Route path="/"        element={<Dashboard />} />
            <Route path="/cases"   element={<CasesPage />} />
            <Route path="/upload"  element={<UploadPage />} />
            <Route path="/profile" element={<ProfilePage />} />
          </Route>
        </Route>

        {/* Catch-all: redirect unknown URLs to home */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}

// Layout wrapper that renders the Navbar above the child pages
import { Outlet } from 'react-router-dom';
function WithNavbar() {
  return (
    <>
      <Navbar />
      <div className="page-wrapper">
        <Outlet />
      </div>
    </>
  );
}
