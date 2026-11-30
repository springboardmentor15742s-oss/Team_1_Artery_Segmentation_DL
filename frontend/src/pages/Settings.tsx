import Icon from "../components/Icon";

export default function Settings() {
  return (
    <div className="page-shell settings-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Workspace</p>
          <h1>Settings</h1>
          <p className="page-description">Configuration available to this frontend application.</p>
        </div>
      </header>

      <section className="panel demo-banner">
        <strong>Settings are read-only</strong> — the backend does not currently expose an account or system configuration API.
      </section>

      <section className="panel">
        <div className="section-head"><h2>Service availability</h2><span className="muted">Frontend capabilities</span></div>
        <div className="settings-section">
          <div><h2>Account preferences</h2><p>Personal workspace and notification preferences.</p></div>
          <div className="settings-state"><span className="status-badge">Unavailable</span><span>No preferences endpoint is connected.</span></div>
        </div>
        <div className="settings-section">
          <div><h2>System configuration</h2><p>Storage, processing workers, and model registry.</p></div>
          <div className="settings-state"><span className="status-badge">Unavailable</span><span>Managed outside this frontend; no settings API is available.</span></div>
        </div>
        <div className="settings-section">
          <div><h2>Research safety</h2><p>Review and interpretation guidance.</p></div>
          <div className="settings-state"><Icon name="scan" /><span>AI outputs are decision-support estimates, not standalone clinical diagnoses.</span></div>
        </div>
      </section>
    </div>
  );
}
