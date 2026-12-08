import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Case, Patient } from "../api/types";
import { useAuth } from "../auth";

export default function Cases() {
  const { canWrite } = useAuth();
  const [cases, setCases] = useState<Case[]>([]);
  const [patients, setPatients] = useState<Patient[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize] = useState(8);
  const [showModal, setShowModal] = useState(false);
  const [form, setForm] = useState({ case_code: "", patient_id: "", scan_date: "" });

  const load = async () => {
    setError("");
    setLoading(true);
    try {
      const [caseList, patientList] = await Promise.all([api.listCases(), api.listPatients()]);
      setCases(caseList);
      setPatients(patientList);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load cases");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void load(); }, []);

  const filteredCases = useMemo(() => {
    const text = search.toLowerCase().trim();
    if (!text) return cases;
    return cases.filter((item) => {
      const patientCode = patients.find((patient) => patient.id === item.patient_id)?.patient_code ?? "";
      return [item.case_code, patientCode, item.status, item.modality].some((value) => String(value).toLowerCase().includes(text));
    });
  }, [cases, patients, search]);

  const totalPages = Math.max(1, Math.ceil(filteredCases.length / pageSize));
  const currentCases = filteredCases.slice((page - 1) * pageSize, page * pageSize);

  async function create(e: FormEvent) {
    e.preventDefault();
    setError("");
    setSaving(true);
    try {
      await api.createCase({
        case_code: form.case_code,
        patient_id: Number(form.patient_id),
        scan_date: form.scan_date || null,
      });
      setForm({ case_code: "", patient_id: "", scan_date: "" });
      setShowModal(false);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create the case");
    } finally {
      setSaving(false);
    }
  }

  const code = (id: number) => patients.find((p) => p.id === id)?.patient_code ?? `#${id}`;

  return (
    <div className="page-shell cases-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Case management</p>
          <h1>Cases</h1>
          <p className="page-description">Track imaging volumes, processing status, and case-level research analysis.</p>
        </div>
        {canWrite && (
          <div className="header-actions">
            <button type="button" className="btn btn-primary" onClick={() => setShowModal(true)}>Create case</button>
          </div>
        )}
      </header>

      {error && <p className="panel panel-error" role="alert">{error}</p>}
      <section className="panel">
        <div className="section-head"><h2>Imaging cases</h2><span className="muted">{filteredCases.length} shown · {cases.length} total</span></div>
        <div className="toolbar">
          <label className="toolbar-field search-field">
            Search
            <input type="search" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} placeholder="Case code, patient code, status" />
          </label>
        </div>
      </section>

      {loading ? (
        <div className="panel loading-state" role="status">Loading cases…</div>
      ) : filteredCases.length === 0 ? (
        <div className="panel empty-state"><strong>{cases.length ? "No matching cases" : "No cases yet"}</strong><span>{cases.length ? "Try another search term or create a case." : "Create a case to start a new imaging workflow."}</span></div>
      ) : (
        <>
          <div className="table-wrap">
            <table aria-label="Imaging cases">
              <thead><tr><th>Case</th><th>Patient</th><th>Modality</th><th>Scan date</th><th>Status</th></tr></thead>
              <tbody>
                {currentCases.map((c) => (
                  <tr key={c.id}>
                    <td><Link to={`/cases/${c.id}`}>{c.case_code}</Link></td>
                    <td>{code(c.patient_id)}</td><td>{c.modality.toUpperCase()}</td>
                    <td>{c.scan_date ?? "-"}</td>
                    <td><span className={`status-badge ${c.status}`}>{c.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="pagination">
            <button type="button" className="btn btn-secondary" disabled={page === 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>Previous</button>
            <span>Page {page} of {totalPages}</span>
            <button type="button" className="btn btn-secondary" disabled={page >= totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))}>Next</button>
          </div>
        </>
      )}

      {showModal && (
        <div className="modal-backdrop" onClick={() => setShowModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>Create case</h2>
              <button type="button" className="close-button" onClick={() => setShowModal(false)}>×</button>
            </div>
            <form onSubmit={create} className="stack-form">
              <label>Case code<input required placeholder="C-0001" value={form.case_code} onChange={(e) => setForm({ ...form, case_code: e.target.value })} /></label>
              <label>Patient
                <select required value={form.patient_id} onChange={(e) => setForm({ ...form, patient_id: e.target.value })}>
                  <option value="">Select a patient</option>
                  {patients.map((p) => <option key={p.id} value={p.id}>{p.patient_code}</option>)}
                </select>
              </label>
              <label>Scan date<input type="date" value={form.scan_date} onChange={(e) => setForm({ ...form, scan_date: e.target.value })} /></label>
              <div className="modal-actions">
                <button type="button" className="btn btn-secondary" onClick={() => setShowModal(false)}>Cancel</button>
                <button type="submit" className="btn btn-primary" disabled={saving}>{saving ? "Creating…" : "Create case"}</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
