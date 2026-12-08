import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Case, Patient } from "../api/types";
import MetricCard from "../components/MetricCard";
import { useAuth } from "../auth";
import Icon from "../components/Icon";
import { formatLocalDate, timestampMillis } from "../utils/datetime";

export default function Dashboard() {
  const { user } = useAuth();
  const [patients, setPatients] = useState<Patient[]>([]);
  const [cases, setCases] = useState<Case[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([api.listPatients(), api.listCases()])
      .then(([patientList, caseList]) => {
        if (!active) return;
        setPatients(patientList);
        setCases(caseList);
      })
      .catch((err: Error) => {
        if (!active) return;
        setError(err.message || "Unable to load dashboard data");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, []);

  const role = user?.role ?? "researcher";
  const title = role === "clinician" ? "Clinical workspace" : role === "data_scientist" ? "Model workspace" : role === "admin" ? "Administration overview" : "Research workspace";
  const summary = useMemo(() => ({
    scans: cases.reduce((total, item) => total + item.images.length, 0),
    processed: cases.reduce((total, item) => total + item.images.filter((image) => Boolean(image.processed_shape?.length)).length, 0),
    analyzed: cases.filter((item) => item.status === "analyzed").length,
    recentCases: [...cases].sort((a, b) => timestampMillis(b.created_at) - timestampMillis(a.created_at)).slice(0, 5),
  }), [cases]);
  const patientCodes = useMemo(() => new Map(patients.map((patient) => [patient.id, patient.patient_code])), [patients]);

  return (
    <div className="page-shell dashboard-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Workspace overview</p>
          <h1>{title}</h1>
          <p className="page-description">A clear view of your patient registry, imaging cases, and analysis workflow.</p>
        </div>
        <div className="header-actions">
          <Link to="/cases" className="btn btn-primary"><Icon name="cases" /> Browse cases</Link>
        </div>
      </header>

      {error && <div className="panel panel-error">{error}</div>}
      {loading ? (
        <div className="panel loading-state" role="status">Loading workspace data…</div>
      ) : (
        <>
          <div className="metric-grid dashboard-metrics">
            <MetricCard title="Patients returned" value={patients.length} subtitle="Registry response · up to 100 records" accent="blue" />
            <MetricCard title="Cases returned" value={cases.length} subtitle="Case response · up to 100 records" accent="teal" />
            <MetricCard title="Uploaded volumes" value={summary.scans} subtitle={`${summary.processed} with processed image data`} accent="slate" />
            <MetricCard title="Analyzed cases" value={summary.analyzed} subtitle="Backend status: analyzed" accent="violet" />
          </div>

          <div className="content-grid two-column">
            <section className="panel recent-panel">
              <div className="section-head">
                <h2>Recent cases</h2>
                <Link to="/cases" className="text-link">View all <Icon name="arrow" /></Link>
              </div>
              {summary.recentCases.length === 0 ? (
                <div className="empty-state"><strong>No cases yet</strong><span>Create a case to begin a research imaging workflow.</span><Link to="/cases" className="text-link">Go to cases <Icon name="arrow" /></Link></div>
              ) : (
                <div className="recent-case-list">
                  {summary.recentCases.map((item) => (
                    <Link key={item.id} to={`/cases/${item.id}`} className="recent-case-row">
                      <span className="case-icon"><Icon name="scan" /></span>
                      <span className="recent-case-main"><strong>{item.case_code}</strong><small>{patientCodes.get(item.patient_id) ?? `Patient ${item.patient_id}`} · {formatLocalDate(item.created_at)}</small></span>
                      <span className={`status-badge ${item.status}`}>{item.status}</span>
                      <Icon name="arrow" className="row-arrow" />
                    </Link>
                  ))}
                </div>
              )}
            </section>

            <section className="panel workflow-panel">
              <div className="section-head">
                <h2>Research workflow</h2>
                <span className="muted">Current records</span>
              </div>
              <div className="workflow-steps">
                <Link to="/patients"><span className="step-number">01</span><span><strong>Patient registry</strong><small>{patients.length} patient records</small></span><Icon name="arrow" /></Link>
                <Link to="/cases"><span className="step-number">02</span><span><strong>Imaging cases</strong><small>{cases.length} cases · {summary.scans} uploads</small></span><Icon name="arrow" /></Link>
                <Link to="/stenosis-dashboard"><span className="step-number">03</span><span><strong>Review analysis</strong><small>{summary.analyzed} cases marked analyzed</small></span><Icon name="arrow" /></Link>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
