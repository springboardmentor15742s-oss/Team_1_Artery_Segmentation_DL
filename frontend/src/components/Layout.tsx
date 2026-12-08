import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { ROLE_LABELS, useAuth } from "../auth";
import Icon, { type IconName } from "./Icon";
import { api } from "../api/client";

const navByRole: Record<string, { to: string; label: string }[]> = {
  clinician: [
    { to: "/dashboard", label: "Clinical Dashboard" },
    { to: "/patients", label: "Patients" },
    { to: "/cases", label: "Cases" },
    { to: "/image-analysis", label: "Image Analysis" },
    { to: "/stenosis-dashboard", label: "Stenosis Findings" },
    { to: "/reports", label: "Reports" },
    { to: "/notifications", label: "Notifications" },
  ],
  researcher: [
    { to: "/dashboard", label: "Research Dashboard" },
    { to: "/dataset-explorer", label: "Dataset Explorer" },
    { to: "/cases", label: "Cases" },
    { to: "/image-analysis", label: "Image Analysis" },
    { to: "/stenosis-dashboard", label: "Stenosis Analysis" },
    { to: "/reports", label: "Reports" },
    { to: "/notifications", label: "Notifications" },
  ],
  data_scientist: [
    { to: "/dashboard", label: "Model Dashboard" },
    { to: "/dataset-explorer", label: "Dataset Explorer" },
    { to: "/cases", label: "Model Performance" },
    { to: "/image-analysis", label: "Image Analysis" },
    { to: "/reports", label: "Segmentation Evaluation" },
    { to: "/notifications", label: "Explainability" },
    { to: "/reports", label: "System Logs" },
  ],
  admin: [
    { to: "/dashboard", label: "Admin Dashboard" },
    { to: "/patients", label: "User Management" },
    { to: "/cases", label: "Role Management" },
    { to: "/reports", label: "Processing Monitor" },
    { to: "/notifications", label: "Notifications" },
    { to: "/reports", label: "Audit Logs" },
    { to: "/settings", label: "System Settings" },
  ],
};

export default function Layout({ children }: { children: ReactNode }) {
  const { user, logout } = useAuth();
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [unreadCount, setUnreadCount] = useState(0);
  useEffect(() => {
    void api.getUnreadNotificationCount().then((data) => setUnreadCount(data.unread_count)).catch(() => setUnreadCount(0));
  }, [location.pathname]);
  const navItems = navByRole[user?.role ?? "researcher"] ?? navByRole.researcher;
  const routeLabels: Record<string, string> = {
    "/patients": "Patients",
    "/cases": "Cases",
    "/dataset-explorer": "Dataset Explorer",
    "/image-analysis": "X-ray Image Analysis",
    "/xray-analysis": "X-ray Image Analysis",
    "/stenosis-dashboard": "Stenosis analysis",
    "/reports": "Reports",
    "/notifications": "Notifications",
    "/settings": "Settings",
  };
  const pageName = location.pathname.startsWith("/cases/")
    ? "Case detail"
    : routeLabels[location.pathname] ?? navItems.find((item) => item.to === location.pathname)?.label ?? "Workspace";
  const iconFor = (path: string): IconName => ({
    "/dashboard": "dashboard",
    "/patients": "patients",
    "/cases": "cases",
    "/image-analysis": "image",
    "/stenosis-dashboard": "analysis",
    "/reports": "reports",
    "/notifications": "notifications",
    "/settings": "settings",
    "/dataset-explorer": "image",
  }[path] as IconName) ?? "cases";
  const initials = (user?.full_name ?? "User")
    .split(/\s+/)
    .map((part) => part[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  return (
    <div className="app-shell">
      {mobileOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
        <div className="brand-block">
          <div className="brand-mark" aria-hidden="true"><span /></div>
          <div>
            <strong>Archery <span>AI</span></strong>
            <small>Coronary imaging intelligence</small>
          </div>
        </div>

        <div className="nav-caption">Workspace</div>
        <nav className="sidebar-nav" aria-label="Primary navigation">
          {navItems.map((item) => (
            <NavLink
              key={item.to + item.label}
              to={item.to}
              className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}
              onClick={() => setMobileOpen(false)}
            >
              <Icon name={iconFor(item.to)} />
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-context">
          <span className="context-indicator" />
          <div><strong>Research environment</strong><small>AI-assisted review</small></div>
        </div>
        <div className="sidebar-footer">
          <div className="user-pill">
            <span className="avatar">{initials}</span>
            <span className="user-details"><strong>{user?.full_name ?? "Unknown user"}</strong><small>{user ? ROLE_LABELS[user.role] : "Researcher"}</small></span>
            <button type="button" className="logout-button" onClick={logout} aria-label="Log out"><Icon name="logout" /></button>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <button type="button" className="menu-button" aria-label="Toggle navigation" aria-expanded={mobileOpen} onClick={() => setMobileOpen((value) => !value)}>
            <Icon name="menu" />
          </button>
          <div className="topbar-location">
            <span className="topbar-root">Archery AI</span><span className="topbar-divider">/</span><strong>{pageName}</strong>
          </div>
          <div className="topbar-actions">
            <NavLink to="/notifications" className="notification-pill" aria-label="Notifications">
              <Icon name="notifications" />{unreadCount > 0 && <span className="notification-badge">{unreadCount > 99 ? "99+" : unreadCount}</span>}
            </NavLink>
            <div className="topbar-profile"><span className="avatar small">{initials}</span><span>{user?.full_name}</span></div>
          </div>
        </header>

        <main className="page">{children}</main>
        <footer className="disclaimer">Archery AI provides AI-assisted research and decision-support outputs. These results are not a standalone clinical diagnosis and must be reviewed and interpreted by a qualified healthcare professional.</footer>
      </div>
    </div>
  );
}
