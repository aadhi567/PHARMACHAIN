export type Role = 'RETAILER' | 'DISTRIBUTOR' | 'MANUFACTURER' | 'WASTE_FACILITY' | 'REGULATOR';

export interface User {
  id: string;
  name: string;
  email: string;
  role: Role;
  organization: string;
  organization_id?: string;
  location: string;
  created_at: string;
}

export interface Medicine {
  id: string;
  name: string;
  generic_name: string;
  brand_name: string;
  manufacturer: string;
  dosage: string;
  form: string;
  created_at: string;
}

export type BatchStatus =
  | 'REGISTERED'
  | 'ASSIGNED_TO_RETAILER'
  | 'ACTIVE'
  | 'EXPIRING_SOON'
  | 'EXPIRED'
  | 'RETURN_OVERDUE'
  | 'RETURN_REQUESTED'
  | 'PICKUP_CONFIRMED'
  | 'IN_TRANSIT'
  | 'RECEIVED_BY_MANUFACTURER'
  | 'AWAITING_DESTRUCTION'
  | 'DESTRUCTION_VERIFIED'
  | 'CLOSED'
  | 'SUSPICIOUS'
  | 'REENTRY_DETECTED';

export interface Batch {
  id: string;
  batch_number: string;
  medicine_id: string;
  manufacturer_id?: string;
  manufacturing_date: string;
  expiry_date: string;
  quantity: number;
  unit: string;
  status: BatchStatus;
  original_retailer_id?: string;
  current_location: string;
  product_id?: string;
  qr_payload?: string;
  assigned_retailer_name?: string;
  dosage_strength?: string;
  manufacturer_name?: string;
  created_at: string;
  updated_at?: string;
  medicine?: Medicine;
}

export interface BatchEvent {
  id: string;
  batch_id: string;
  event_type: string;
  actor_id?: string;
  actor_name?: string;
  organization_id?: string;
  organization_name?: string;
  location: string;
  quantity?: number;
  weight?: number;
  timestamp: string;
  metadata_json?: string;
  evidence_url?: string;
}

export interface ReturnRequest {
  id: string;
  batch_id: string;
  retailer_id: string;
  retailer_name?: string;
  quantity: number;
  reason: string;
  status: string;
  created_at: string;
  batch?: Batch;
}

export interface Pickup {
  id: string;
  return_request_id: string;
  distributor_id: string;
  distributor_name?: string;
  expected_quantity: number;
  actual_quantity: number;
  actual_weight?: number;
  pickup_time: string;
  status: string;
  evidence_url?: string;
}

export interface DestructionRecord {
  id: string;
  batch_id: string;
  manufacturer_id: string;
  waste_facility_id: string;
  waste_facility_name?: string;
  certificate_number: string;
  destruction_date: string;
  destroyed_quantity: number;
  certificate_url?: string;
  verification_status: string;
}

export interface FraudIncident {
  id: string;
  batch_id: string;
  incident_type: string;
  risk_score: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  description: string;
  detected_at: string;
  detected_by: string;
  status: 'OPEN' | 'UNDER_INVESTIGATION' | 'RESOLVED';
  evidence?: string;
  assigned_to?: string;
  batch?: Batch;
}

export interface Alert {
  id: string;
  incident_id?: string;
  recipient_role: Role;
  recipient_user_id?: string;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  message: string;
  read: boolean;
  created_at: string;
}

export interface ScanVerifyResponse {
  result: 'VERIFIED' | 'SUSPICIOUS' | 'FRAUD';
  risk_score: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  batch?: Batch;
  reasons: string[];
  checks: Record<string, boolean>;
  ml_anomaly_score: number;
  is_ml_anomaly: boolean;
  incident_id?: string;
  recommendation: string;
}

export interface OCRBoundingBox {
  label: string;
  text: string;
  confidence: number;
  box: [number, number, number, number];
  tampered?: boolean;
}

export interface OCRComparisonField {
  field_name: string;
  extracted_value: string;
  database_value: string;
  status: 'MATCH' | 'MISMATCH' | 'NOT_FOUND';
  is_discrepancy: boolean;
}

export interface OCRAnalyzeResponse {
  extracted_batch_number?: string;
  extracted_expiry_date?: string;
  extracted_mfg_date?: string;
  extracted_medicine_name?: string;
  extracted_manufacturer?: string;
  registered_expiry_date?: string;
  registered_medicine_name?: string;
  registered_manufacturer?: string;
  batch_status_in_db?: string;
  verdict: 'MATCH' | 'TAMPERING' | 'UNKNOWN';
  risk_score: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  recommendation?: string;
  is_tampered: boolean;
  tampering_description?: string;
  confidence_score: number;
  bounding_boxes: OCRBoundingBox[];
  comparison_table?: OCRComparisonField[];
}

export interface DashboardStats {
  total_batches: number;
  expiring_soon: number;
  expired: number;
  returns_in_progress: number;
  destroyed: number;
  suspicious_batches: number;
  critical_incidents: number;
  recovered_fraud: number;
  in_transit?: number;
  awaiting_destruction?: number;
  status_distribution: { status: string; count: number }[];
  fraud_by_type: { type: string; count: number }[];
  risk_distribution: { severity: string; count: number }[];
  recent_events: BatchEvent[];
}

export interface Product {
  id: string;
  product_id: string;
  medicine: string;
  dosage?: string;
  batch_id: string;
  manufacturer: string;
  assigned_retailer?: string;
  manufacturing_date: string;
  expiry_date: string;
  quantity: number;
  status: string;
  qr_payload: string;
  created_at: string;
}

export interface ProductRegisterRequest {
  medicine_name: string;
  strength?: string;
  batch_id: string;
  manufacturing_date: string;
  expiry_date: string;
  manufacturer: string;
  assigned_retailer?: string;
  quantity?: number;
  product_id?: string;
}

export interface RetailerVerifyRequest {
  product_id?: string;
  qr_detected: boolean;
  package_image_url?: string;
  printed_expiry_override?: string;
  medicine_name_ocr?: string;
  batch_ocr?: string;
  expiry_ocr?: string;
  manufacturer_ocr?: string;
  location?: string;
  scanner_role?: string;
}

export interface RetailerVerifyResponse {
  status_verdict: 'VERIFIED' | 'LABEL_TAMPERING' | 'UNKNOWN_PRODUCT' | 'EXPIRED' | 'REENTRY_FRAUD' | 'QR_NOT_DETECTED';
  title: string;
  product_id?: string;
  medicine_name?: string;
  batch_number?: string;
  registered_expiry?: string;
  detected_expiry?: string;
  manufacturer?: string;
  assigned_retailer?: string;
  lifecycle_status?: string;
  message: string;
  risk_score: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  checks: Record<string, any>;
  comparison: Array<{
    field: string;
    detected: string;
    registered: string;
    match: boolean;
  }>;
  incident_id?: string;
  recommendation: string;
}

export type { CanonicalMedicineRecord, MedicineVerificationResult } from '../utils/medicineRegistry';

// --- Regulatory AI Assistant (RAG) ---
export interface RagStatusResponse {
  status: 'ready' | 'index_missing';
  documents_indexed: number;
  chunks_indexed: number;
  embedding_dimension: number | null;
  embedding_model: string;
  embedding_model_loaded: boolean;
  reranker_model: string;
  reranker_model_loaded: boolean;
  generation_model: string;
  generation_model_loaded: boolean;
  device: string;
  index_created_at: string | null;
  disclaimer: string;
}

export interface RagDocumentInfo {
  document_name: string;
  document_type: string | null;
  year: number | null;
  total_pages: number | null;
  indexed_chunks: number;
  extraction_status: string | null;
}

export interface RagRetrievalResult {
  rank: number;
  chunk_id: string;
  document_name: string;
  document_type: string | null;
  section: string | null;
  page_start: number;
  page_end: number;
  year: number | null;
  text: string;
  token_count: number;
  retrieval_mode: string;
  bm25_score: number | null;
  dense_score: number | null;
  rrf_score: number | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  rerank_score: number | null;
  pre_rerank_rank: number | null;
}

export interface RagCitationItem {
  citation_id: number;
  document_name: string;
  document_type: string | null;
  section: string | null;
  page_range: string;
  year: number | null;
  supporting_excerpt: string;
  chunk_id: string;
}

export interface RagLatencyBreakdown {
  retrieval: number;
  reranking: number;
  generation: number;
  total: number;
}

export interface RagAskResponse {
  question: string;
  answer: string;
  abstained: boolean;
  generation_status:
    | 'not_requested'
    | 'verified'
    | 'abstained'
    | 'suppressed_unverified'
    | 'failed'
    | 'timeout';
  warning: string | null;
  disclaimer: string;
  citations: RagCitationItem[];
  retrieved_passages: RagRetrievalResult[];
  retrieval_mode: string;
  embedding_model: string;
  reranker_model: string | null;
  generation_model: string | null;
  invalid_citations_stripped: number[];
  latency_ms: RagLatencyBreakdown;
}

export interface RagAskRequest {
  question: string;
  mode: 'search' | 'generate';
  top_k?: number;
  rerank?: boolean;
}
