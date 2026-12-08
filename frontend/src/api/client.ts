import type {
  AnalysisRequest, AnalysisResult, Axis, Case, CaseIn, CaseUpdate, DatasetSample, DatasetSamplePage, DatasetSummary, ImageInfo, Notification, NotificationPage, Patient, PatientIn, Token, User, UserCreate, XRayAnalysisResult, XRayExplainResult,
} from "./types";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const TOKEN_KEY = "artery.token";

let token: string | null = localStorage.getItem(TOKEN_KEY);
let onUnauthorized: () => void = () => {};

export function setToken(value: string | null) {
  token = value;
  if (value) localStorage.setItem(TOKEN_KEY, value);
  else localStorage.removeItem(TOKEN_KEY);
}
export const hasToken = () => token !== null;
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function fail(res: Response): Promise<never> {
  if (res.status === 401 && token) {
    setToken(null);
    onUnauthorized();
  }
  let message = res.statusText || `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail))
      message = body.detail.map((d: { loc: (string | number)[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
  } catch {
    /* keep the status text */
  }
  throw new ApiError(res.status, message);
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  const res = await fetch(`${API}${path}`, { ...init, headers });
  if (!res.ok) return fail(res);
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const json = (method: string, data: unknown): RequestInit => ({ method, body: JSON.stringify(data) });
async function downloadReport(
  caseId: number,
  format: "json" | "csv",
): Promise<Blob> {
  const headers = new Headers();
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const res = await fetch(`${API}/api/cases/${caseId}/report/${format}`, { headers });
  if (!res.ok) return fail(res);
  return res.blob();
}

export const api = {
  register: (d: UserCreate) => request<User>("/api/auth/register", json("POST", d)),
  login: async (email: string, password: string) => {
    const t = await request<Token>("/api/auth/login", {
      method: "POST",
      body: new URLSearchParams({ username: email, password }),
    });
    setToken(t.access_token);
    return t.user;
  },
  me: () => request<User>("/api/auth/me"),

  listPatients: (skip = 0, limit = 100) =>
    request<Patient[]>(`/api/patients?skip=${skip}&limit=${limit}`),
  createPatient: (d: PatientIn) => request<Patient>("/api/patients", json("POST", d)),
  updatePatient: (id: number, d: PatientIn) => request<Patient>(`/api/patients/${id}`, json("PUT", d)),

  listCases: (patientId?: number) =>
    request<Case[]>(`/api/cases?limit=100${patientId ? `&patient_id=${patientId}` : ""}`),
  createCase: (d: CaseIn) => request<Case>("/api/cases", json("POST", d)),
  getCase: (id: number) => request<Case>(`/api/cases/${id}`),
  updateCase: (id: number, d: CaseUpdate) => request<Case>(`/api/cases/${id}`, json("PUT", d)),
  analyzeCase: (id: number, data: AnalysisRequest) =>
    request<AnalysisResult>(`/api/cases/${id}/analyze`, json("POST", data)),
  getAnalysis: (id: number) => request<AnalysisResult>(`/api/cases/${id}/analysis`),
  downloadCaseReportJson: (caseId: number) => downloadReport(caseId, "json"),
  downloadCaseReportCsv: (caseId: number) => downloadReport(caseId, "csv"),

  overlayUrl: async (imageId: number, analysisId: number, signal?: AbortSignal) => {
    const res = await fetch(`${API}/api/images/${imageId}/overlay?analysis_id=${analysisId}`, {
      headers: { Authorization: `Bearer ${token}` },
      signal,
    });
    if (!res.ok) return fail(res);
    return URL.createObjectURL(await res.blob());
  },

  xrayResultUrl: async (
    caseId: number,
    kind: "original" | "vessel-mask" | "stenosis-mask",
    signal?: AbortSignal,
  ) => {
    const res = await fetch(
      `${API}/api/cases/${caseId}/xray/results/${kind}`,
      {
        headers: { Authorization: `Bearer ${token}` },
        signal,
      },
    );
    if (!res.ok) return fail(res);
    return URL.createObjectURL(await res.blob());
  },
  uploadImage: (caseId: number, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ImageInfo>(`/api/cases/${caseId}/images`, { method: "POST", body: form });
  },

  analyzeXray: (file: File, threshold = 0.5) => {
    const form = new FormData();
    form.append("file", file);
    const qs = new URLSearchParams({ threshold: threshold.toFixed(2) });
    return request<XRayAnalysisResult>(`/api/xray/analyze?${qs.toString()}`, {
      method: "POST",
      body: form,
    });
  },

  explainXray: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<XRayExplainResult>("/api/xray/explain", { method: "POST", body: form });
  },

  getCaseXrayExplanation: (caseId: number) =>
    request<XRayExplainResult>(`/api/cases/${caseId}/xray/explain`),
  createCaseXrayExplanation: (caseId: number, regenerate = false) =>
    request<XRayExplainResult>(
      `/api/cases/${caseId}/xray/explain?regenerate=${String(regenerate)}`,
      { method: "POST" },
    ),

  listDatasets: () => request<{ items: DatasetSummary[] }>("/api/datasets"),
  listDatasetSamples: (datasetId: string, params: { split?: string; search?: string; page?: number; pageSize?: number } = {}) => {
    const query = new URLSearchParams();
    if (params.split && params.split !== "all") query.set("split", params.split);
    if (params.search) query.set("search", params.search);
    query.set("page", String(params.page ?? 1)); query.set("page_size", String(params.pageSize ?? 25));
    return request<DatasetSamplePage>(`/api/datasets/${encodeURIComponent(datasetId)}/samples?${query.toString()}`);
  },
  getDatasetSample: (datasetId: string, sampleId: string) => request<DatasetSample>(`/api/datasets/${encodeURIComponent(datasetId)}/samples/${encodeURIComponent(sampleId)}`),
  datasetPreviewUrl: async (datasetId: string, sampleId: string, kind: "image" | "annotation", signal?: AbortSignal) => {
    const res = await fetch(`${API}/api/datasets/${encodeURIComponent(datasetId)}/samples/${encodeURIComponent(sampleId)}/preview/${kind}`, { headers: { Authorization: `Bearer ${token}` }, signal });
    if (!res.ok) return fail(res);
    return URL.createObjectURL(await res.blob());
  },
  listNotifications: (page = 1, pageSize = 25) => request<NotificationPage>(`/api/notifications?page=${page}&page_size=${pageSize}`),
  getUnreadNotificationCount: () => request<{ unread_count: number }>("/api/notifications/unread-count"),
  markNotificationRead: (id: number) => request<Notification>(`/api/notifications/${id}/read`, { method: "PATCH" }),
  markAllNotificationsRead: () => request<{ updated: number }>("/api/notifications/read-all", { method: "POST" }),

  // New method for case‑linked X‑ray analysis
  analyzeCaseXray: (caseId: number, file: File, threshold = 0.5) => {
    const form = new FormData();
    form.append("file", file);
    const qs = new URLSearchParams({ threshold: threshold.toFixed(2) });
    return request<AnalysisResult>(`/api/cases/${caseId}/xray/analyze?${qs.toString()}`, {
      method: "POST",
      body: form,
    });
  },

  // <img src> cannot send an Authorization header, so fetch the PNG and use a blob URL.
  sliceUrl: async (imageId: number, axis: Axis, index: number, signal?: AbortSignal) => {
    const res = await fetch(`${API}/api/images/${imageId}/slice?axis=${axis}&index=${index}`, {
      headers: { Authorization: `Bearer ${token}` },
      signal,
    });
    if (!res.ok) return fail(res);
    return URL.createObjectURL(await res.blob()); // revoke with URL.revokeObjectURL when done
  },
};
