import { useEffect, useMemo, useState, type FormEvent } from "react";
import { api } from "../api/client";
import type { Patient } from "../api/types";
import { useAuth } from "../auth";
import Icon from "../components/Icon";
import { formatLocalDate } from "../utils/datetime";

const genderOptions = ["Male", "Female", "Other", "Prefer not to say"];
const riskOptions = [
  "Hypertension", "Diabetes", "Dyslipidemia", "Coronary artery disease (CAD)",
  "Previous heart attack (myocardial infarction)", "Previous stroke", "Peripheral artery disease (PAD)",
  "Obesity", "Smoking / tobacco use", "Family history of cardiovascular disease", "Chronic kidney disease", "Other",
];
type PatientForm = { patient_code: string; age: string; gender: string; risks: string[]; otherRisk: string };

function parseRiskFactors(value: string | null | undefined): { risks: string[]; otherRisk: string } {
  if (!value?.trim()) return { risks: [], otherRisk: "" };
  const parts = value.split(/\s*;\s*/).map((part) => part.trim()).filter(Boolean);
  const risks = parts.filter((part) => riskOptions.includes(part));
  const custom = parts.filter((part) => !riskOptions.includes(part));
  const otherPart = parts.find((part) => part.toLowerCase().startsWith("other:"));
  if (otherPart) {
    risks.push("Other");
    custom.push(otherPart.slice(otherPart.indexOf(":") + 1).trim());
  }
  if (custom.length && !risks.includes("Other")) risks.push("Other");
  return { risks: [...new Set(risks)], otherRisk: custom.filter(Boolean).join("; ") };
}

function serializeRiskFactors(risks: string[], otherRisk: string) {
  return risks.filter((risk) => risk !== "Other").concat(risks.includes("Other") ? [`Other${otherRisk.trim() ? `: ${otherRisk.trim()}` : ""}`] : []).filter(Boolean).join("; ");
}

const blankForm = (): PatientForm => ({ patient_code: "", age: "", gender: "", risks: [], otherRisk: "" });

export default function Patients() {
  const { canWrite } = useAuth();
  const [patients, setPatients] = useState<Patient[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [showModal, setShowModal] = useState(false);
  const [editingPatient, setEditingPatient] = useState<Patient | null>(null);
  const [form, setForm] = useState<PatientForm>(blankForm);

  const load = async () => {
    setError(""); setLoading(true);
    try { setPatients(await api.listPatients()); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not load patients"); }
    finally { setLoading(false); }
  };
  useEffect(() => { void load(); }, []);

  const filteredPatients = useMemo(() => {
    const text = search.toLowerCase().trim();
    if (!text) return patients;
    return patients.filter((patient) => [patient.patient_code, patient.gender, patient.risk_factors].filter(Boolean).some((value) => String(value).toLowerCase().includes(text)));
  }, [patients, search]);
  const totalPages = Math.max(1, Math.ceil(filteredPatients.length / 8));
  const currentPatients = filteredPatients.slice((page - 1) * 8, page * 8);

  function openCreate() { setEditingPatient(null); setForm(blankForm()); setShowModal(true); setError(""); }
  function openEdit(patient: Patient) {
    const parsed = parseRiskFactors(patient.risk_factors);
    setEditingPatient(patient);
    setForm({ patient_code: patient.patient_code, age: patient.age == null ? "" : String(patient.age), gender: patient.gender ?? "", risks: parsed.risks, otherRisk: parsed.otherRisk });
    setShowModal(true); setError("");
  }
  function toggleRisk(risk: string) { setForm((current) => ({ ...current, risks: current.risks.includes(risk) ? current.risks.filter((value) => value !== risk) : [...current.risks, risk] })); }

  async function save(event: FormEvent) {
    event.preventDefault(); setError(""); setSaving(true);
    const payload = { patient_code: form.patient_code, age: form.age ? Number(form.age) : null, gender: form.gender || null, risk_factors: serializeRiskFactors(form.risks, form.otherRisk) || null };
    try { if (editingPatient) await api.updatePatient(editingPatient.id, payload); else await api.createPatient(payload); setShowModal(false); setEditingPatient(null); setForm(blankForm()); await load(); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not save the patient"); }
    finally { setSaving(false); }
  }

  return <div className="page-shell patients-page">
    <header className="page-header"><div><p className="eyebrow">Patient registry</p><h1>Patients</h1><p className="page-description">Manage pseudonymous patient records associated with imaging cases.</p></div>{canWrite && <div className="header-actions"><button type="button" className="btn btn-primary" onClick={openCreate}><Icon name="plus" /> Add patient</button></div>}</header>
    {error && <p className="panel panel-error" role="alert">{error}</p>}
    <section className="panel patient-toolbar-panel"><div className="section-head"><div><h2>Patient records</h2><p className="hint">Structured demographics and cardiovascular risk context.</p></div><span className="muted">{filteredPatients.length} shown · {patients.length} total</span></div><div className="toolbar"><label className="toolbar-field search-field">Search patients<input type="search" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} placeholder="Patient code, gender, risk factor" /></label></div></section>
    <p className="hint">Use pseudonymous codes only. Never enter names or other identifying details.</p>
    {loading ? <div className="panel loading-state" role="status">Loading patient records…</div> : filteredPatients.length === 0 ? <div className="panel empty-state"><strong>{patients.length ? "No matching patients" : "No patient records yet"}</strong><span>{patients.length ? "Try a different search term." : "Create a pseudonymous patient record to begin."}</span></div> : <><div className="table-wrap"><table aria-label="Patient records"><thead><tr><th>Code</th><th>Age</th><th>Gender</th><th>Risk factors</th><th>Created</th>{canWrite && <th>Action</th>}</tr></thead><tbody>{currentPatients.map((patient) => <tr key={patient.id}><td><strong>{patient.patient_code}</strong></td><td>{patient.age ?? "-"}</td><td>{patient.gender ?? "-"}</td><td><span className="patient-risk-summary">{patient.risk_factors ?? "No risk factors recorded"}</span></td><td>{formatLocalDate(patient.created_at)}</td>{canWrite && <td><button type="button" className="btn btn-secondary patient-edit-button" onClick={() => openEdit(patient)}><Icon name="settings" /> Edit</button></td>}</tr>)}</tbody></table></div><div className="pagination"><button type="button" className="btn btn-secondary" disabled={page === 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>Previous</button><span>Page {page} of {totalPages}</span><button type="button" className="btn btn-secondary" disabled={page >= totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))}>Next</button></div></>}
    {showModal && <div className="modal-backdrop" onClick={() => setShowModal(false)}><div className="modal-card patient-modal" onClick={(event) => event.stopPropagation()}><div className="modal-header"><div><p className="eyebrow">{editingPatient ? "Update record" : "New record"}</p><h2>{editingPatient ? `Edit ${editingPatient.patient_code}` : "Create patient"}</h2></div><button type="button" className="close-button" aria-label="Close patient form" onClick={() => setShowModal(false)}>×</button></div><form onSubmit={save} className="stack-form"><label>Patient code<input required placeholder="P-0001" value={form.patient_code} onChange={(e) => setForm({ ...form, patient_code: e.target.value })} /></label><div className="inline-fields"><label>Age<input type="number" min={0} max={130} value={form.age} onChange={(e) => setForm({ ...form, age: e.target.value })} /></label><label>Gender<select value={form.gender} onChange={(e) => setForm({ ...form, gender: e.target.value })}><option value="">Select gender</option>{genderOptions.map((option) => <option key={option} value={option}>{option}</option>)}</select></label></div><fieldset className="risk-fieldset"><legend>Risk factors</legend><p className="field-help">Select all that apply. Existing custom text is preserved under Other.</p><div className="risk-chip-grid">{riskOptions.map((risk) => <label className={`risk-chip ${form.risks.includes(risk) ? "selected" : ""}`} key={risk}><input type="checkbox" checked={form.risks.includes(risk)} onChange={() => toggleRisk(risk)} /><span>{risk}</span></label>)}</div>{form.risks.includes("Other") && <label className="other-risk-field">Other details<input value={form.otherRisk} onChange={(e) => setForm({ ...form, otherRisk: e.target.value })} placeholder="Specify another condition or risk factor" /></label>}<div className="selected-risk-summary"><span>Selected</span><strong>{form.risks.length ? form.risks.join(" · ") : "None"}</strong></div></fieldset><div className="modal-actions"><button type="button" className="btn btn-secondary" onClick={() => setShowModal(false)}>Cancel</button><button type="submit" className="btn btn-primary" disabled={saving}>{saving ? "Saving…" : editingPatient ? "Save changes" : "Save patient"}</button></div></form></div></div>}
  </div>;
}
