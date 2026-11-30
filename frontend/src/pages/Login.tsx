import { useMemo, useState, type FormEvent } from "react";
import { api } from "../api/client";
import { ROLE_LABELS, useAuth } from "../auth";
import type { Role } from "../api/types";
import Icon from "../components/Icon";

const passwordPattern = /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,}$/;
const requirements = [
  ["length", "8+ characters", (value: string) => value.length >= 8],
  ["upper", "Uppercase letter", (value: string) => /[A-Z]/.test(value)],
  ["lower", "Lowercase letter", (value: string) => /[a-z]/.test(value)],
  ["number", "Number", (value: string) => /\d/.test(value)],
  ["special", "Special character", (value: string) => /[^A-Za-z0-9]/.test(value)],
] as const;

function PasswordField({ label, value, onChange, autoComplete, showRules = false }: { label: string; value: string; onChange: (value: string) => void; autoComplete: string; showRules?: boolean }) {
  const [visible, setVisible] = useState(false);
  return <div className="password-field"><label>{label}<span className="input-with-action"><input type={visible ? "text" : "password"} required value={value} onChange={(e) => onChange(e.target.value)} autoComplete={autoComplete} /><button type="button" className="input-action" aria-label={visible ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`} onClick={() => setVisible((current) => !current)}><Icon name={visible ? "eyeOff" : "eye"} /></button></span></label>{showRules && <div className="password-rules" aria-live="polite">{requirements.map(([key, text, test]) => <span className={test(value) ? "met" : ""} key={key}><Icon name="check" />{text}</span>)}</div>}</div>;
}

export default function Login() {
  const { login } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [role, setRole] = useState<Role>("researcher");
  const [form, setForm] = useState({ email: "", password: "", confirmPassword: "", full_name: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const passwordValid = useMemo(() => passwordPattern.test(form.password), [form.password]);
  const matches = mode === "login" || form.password === form.confirmPassword;
  const set = (key: keyof typeof form) => (value: string) => setForm((current) => ({ ...current, [key]: value }));

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (mode === "register" && (!passwordValid || !matches)) return;
    setBusy(true); setError("");
    try { if (mode === "register") await api.register({ email: form.email, password: form.password, full_name: form.full_name, role }); await login(form.email, form.password); }
    catch (err) { setError(err instanceof Error ? err.message : "Something went wrong"); }
    finally { setBusy(false); }
  }

  return <div className="login"><div className="login-ambient"><span /><span /><span /></div><section className="login-intro"><div className="brand-lockup"><div className="brand-mark" aria-hidden="true"><span /></div><strong>Archery <em>AI</em></strong></div><p className="login-kicker">Coronary imaging intelligence</p><h2>Turn complex vessel data into confident research decisions.</h2><p>One workspace for segmentation, geometry-based narrowing estimates, and transparent explainability.</p><div className="login-proof"><span><Icon name="scan" /> Native-resolution analysis</span><span><Icon name="check" /> Research-first outputs</span></div></section><form onSubmit={submit} className="panel login-card"><div className="login-header"><div><p className="eyebrow">{mode === "login" ? "Welcome back" : "Research workspace"}</p><h1>{mode === "login" ? "Sign in" : "Create your account"}</h1><p className="login-subtitle">{mode === "login" ? "Continue your imaging review session." : "Set up a secure account in under a minute."}</p></div></div>{mode === "register" && <><label>Full name<input required value={form.full_name} onChange={(e) => set("full_name")(e.target.value)} autoComplete="name" placeholder="Dr. Alex Morgan" /></label><label>Workspace role<select value={role} onChange={(e) => setRole(e.target.value as Role)}>{Object.entries(ROLE_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label></>}<label>Email<input type="email" required value={form.email} onChange={(e) => set("email")(e.target.value)} autoComplete="email" placeholder="you@research.org" /></label><PasswordField label="Password" value={form.password} onChange={set("password")} autoComplete={mode === "login" ? "current-password" : "new-password"} showRules={mode === "register"} />{mode === "register" && <PasswordField label="Confirm password" value={form.confirmPassword} onChange={set("confirmPassword")} autoComplete="new-password" />}{mode === "register" && form.confirmPassword && !matches && <p className="field-error">Passwords do not match.</p>}{error && <p className="error login-error" role="alert">{error}</p>}<button type="submit" className="btn btn-primary login-submit" disabled={busy || (mode === "register" && (!passwordValid || !matches))}>{busy ? <><span className="spinner" />Working…</> : mode === "login" ? "Sign in to workspace" : "Create secure account"}<Icon name="arrow" /></button><div className="login-switch"><span>{mode === "login" ? "New to Archery AI?" : "Already registered?"}</span><button type="button" onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(""); }}>{mode === "login" ? "Create account" : "Sign in"}</button></div></form></div>;
}
