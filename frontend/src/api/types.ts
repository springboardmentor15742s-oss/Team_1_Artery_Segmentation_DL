// Mirrors backend/app/schemas/schemas.py. Regenerate precise types with `npm run gen:types`.
export type Role = "clinician" | "researcher" | "data_scientist" | "admin";
export type CaseStatus = "created" | "uploaded" | "preprocessed" | "analyzed" | "failed";
export type Axis = "axial" | "coronal" | "sagittal";

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: Role;
  is_active: boolean;
}
export interface Token {
  access_token: string;
  token_type: "bearer";
  user: User;
}
export interface UserCreate {
  email: string;
  full_name: string;
  password: string;
  role?: Role;
}
export interface PatientIn {
  patient_code: string;
  age?: number | null;
  gender?: string | null;
  medical_history?: string | null;
  risk_factors?: string | null;
  clinical_notes?: string | null;
}
export interface Patient extends PatientIn {
  id: number;
  created_at: string;
}
export interface CaseIn {
  case_code: string;
  patient_id: number;
  modality?: string;
  scan_date?: string | null;
  anatomical_region?: string | null;
  coronary_dominance?: string | null;
  image_quality?: string | null;
}
export type CaseUpdate = Partial<Omit<CaseIn, "case_code" | "patient_id">>;
export interface ImageInfo {
  id: number;
  case_id: number;
  file_format: string;
  size_bytes: number;
  original_shape: number[] | null; // [x, y, z]
  voxel_spacing_mm: number[] | null;
  processed_shape: number[] | null;
  processed_spacing_mm: number[] | null;
  uploaded_at: string;
}
export type AnalysisModel = "attention_unet" | "unet";
export interface AnalysisRequest {
  image_id: number;
  model_name?: AnalysisModel;
  slice_index?: number | null;
}
export interface AnalysisResult {
  id: number;
  case_id: number;
  image_id: number;
  model_name: string;
  status: string;
  slice_index: number | null;
  inference_duration_ms: number | null;
  foreground_pixels: number | null;
  centerline_status: string | null;
  centerline_px: number | null;
  mean_diameter_px: number | null;
  mean_diameter_mm: number | null;
  mld_px: number | null;
  mld_mm: number | null;
  reference_diameter_px: number | null;
  reference_diameter_mm: number | null;
  stenosis_pct: number | null;
  severity_category: string | null;
  stenosis_measurements: StenosisAssessment | null;
  pixel_spacing_mm: number | null;
  physical_spacing_available: boolean;
  error_message: string | null;
  created_at: string;
  disclaimer: string;
}

export interface StenosisCandidateMeasurement {
  candidate_id: string;
  location: Record<string, unknown>;
  assessment_status: string;
  reference_diameter_px: number | null;
  minimum_diameter_px: number | null;
  percentage_narrowing: number | null;
  severity: string | null;
  cad_rads_range: string | null;
  measurement_method: string;
  measurement_confidence: number | null;
  limitations: string[];
}
export interface StenosisAssessment {
  assessment_status: string;
  overall_severity: string | null;
  overall_percentage_narrowing: number | null;
  reference_percentile?: number;
  candidate_count?: number;
  assessable_candidate_count?: number;
  non_assessable_candidate_count?: number;
  vessel_component_count?: number;
  reference_selection?: string;
  reference_window_px?: number;
  branch_exclusion_radius_px?: number;
  minimum_reference_samples?: number;
  candidates: StenosisCandidateMeasurement[];
  measurement_method?: string;
  physical_measurements_available?: boolean;
  classification_reference?: string;
  disclaimer: string;
  error?: string;
}
export interface Case {
  id: number;
  case_code: string;
  patient_id: number;
  modality: string;
  scan_date: string | null;
  anatomical_region: string | null;
  coronary_dominance: string | null;
  image_quality: string | null;
  status: CaseStatus;
  model_version: string | null;
  created_at: string;
  images: ImageInfo[];
}

export interface XRayModelOutput {
  model_name: string;
  task: string;
  is_experimental: boolean;
  threshold: number;
  inference_duration_ms: number;
  foreground_pixels_128: number;
  foreground_pixels_native: number;
  mask_png_base64: string;
}

export interface XRayAnalysisResult {
  modality: string;
  device: string;
  original_dimensions: { height: number; width: number };
  model_input_shape: number[];
  total_inference_duration_ms: number;
  vessel_segmentation: XRayModelOutput;
  stenosis_candidate: XRayModelOutput;
  stenosis_assessment: StenosisAssessment | null;
  disclaimer: string;
}

export interface XRayGeometryMetadata {
  geometry_method: string;
  mask_shape: number[];
  centerline_pixels: number;
  centerline_components: number;
  mask_components: number;
  endpoints: number;
  branchpoints: number;
  branchpoint_interpretation: string;
  centerline_status: string;
  reference_percentile: number;
  aggregate_reference_radius_px: number | null;
  narrowing_radius_fraction: number;
  min_centerline_pixels: number;
  component_profiles: Array<Record<string, unknown>>;
  candidate_pixels: number;
  candidate_regions: Array<Record<string, unknown>>;
  explainability_distinction: string;
  physical_measurements_available: boolean;
  disclaimer: string;
}

export interface XRayExplainResult {
  modality: string;
  method: string;
  model_name: string;
  model_architecture: string;
  target_layer: string;
  target_type: string;
  target_description: string;
  normalization: string;
  original_dimensions: { height: number; width: number };
  model_input_shape: number[];
  explanation_duration_ms: number;
  heatmap_png_base64: string;
  overlay_png_base64: string;
  geometry_status: "success" | "unavailable";
  geometry_error: string | null;
  centerline_overlay_png_base64: string | null;
  candidate_heatmap_png_base64: string | null;
  candidate_localization_png_base64: string | null;
  geometry: XRayGeometryMetadata | null;
  explanation_id: number | null;
  case_id: number | null;
  image_id: number | null;
  created_at: string | null;
  persisted: boolean;
  disclaimer: string;
}

export interface DatasetSummary { dataset_id: string; task: string; display_name: string; splits: string[]; image_count: number; annotation_count: number; annotation_file_count: number; dimensions: { width: number; height: number } | null; quality_warnings: string[]; }
export interface DatasetSample { sample_id: string; dataset_id: string; task: string; split: string; file_name: string; image_id: number | string | null; width: number | null; height: number | null; image_format: string | null; annotation_count: number; has_annotations: boolean; annotation_file_available: boolean; categories: Array<Record<string, unknown>>; annotations?: Array<Record<string, unknown>> | null; }
export interface DatasetSamplePage { items: DatasetSample[]; total: number; page: number; page_size: number; }
export interface Notification { id: number; user_id: number; event_type: string; title: string; message: string; severity: string; case_id: number | null; image_id: number | null; analysis_id: number | null; xai_explanation_id: number | null; is_read: boolean; created_at: string; read_at: string | null; dedupe_key: string | null; }
export interface NotificationPage { items: Notification[]; total: number; page: number; page_size: number; unread_count: number; }
