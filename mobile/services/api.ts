import axios from 'axios';

export const API_URL = 'http://localhost:8000';

export const api = axios.create({
  baseURL: API_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export interface Patient {
  id: string;
  name?: string;
  // add other fields as needed
}

export interface Prediction {
  id: string;
  patient_id: string;
  predicted_at: string;
  risk_12h: number;
  risk_24h: number;
  risk_48h: number;
  uncertainty: number;
  model_version: string;
  shap_values?: Record<string, number>;
}

export interface ShapValues {
  [feature: string]: number;
}

export interface CrashReportPayload {
  patient_id: string;
  s_covid_breath: number;
  s_covid_fatigue: number;
  s_covid_pain: number;
  s_covid_confusion: number;
  notes?: string;
}

export interface CrashReport {
  id: string;
  patient_id: string;
  s_covid_breath: number;
  s_covid_fatigue: number;
  s_covid_pain: number;
  s_covid_confusion: number;
  notes: string | null;
  reported_at: string;
}

export interface Measurement {
  id: string;
  patient_id: string;
  time: string;
  heart_rate?: number;
  rmssd?: number;
  average_spo2_value?: number;
  steps_count?: number;
}

export const getPatients = () => api.get<Patient[]>('/patients/');
export const getPatient = (patient_id: string) => api.get<Patient>(`/patients/${patient_id}`);
export const createPatient = (data: Partial<Patient>) => api.post<Patient>('/patients/', data);
// The API caps `limit` at 100; ask for the maximum so the trend chart has
// history to draw. Callers that only need the newest row still read [0].
export const getPredictions = (patient_id: string, limit = 100) =>
  api.get<Prediction[]>(`/predictions/${patient_id}?limit=${limit}`);
export const triggerInference = (patient_id: string) => api.post(`/predictions/run/${patient_id}`);
export const getShapValues = (patient_id: string) => api.get<ShapValues>(`/predictions/${patient_id}/shap`);

export const createCrashReport = (data: CrashReportPayload) => api.post<CrashReport>('/crash_reports/', data);
export const getCrashReports = (patient_id: string) => api.get<CrashReport[]>(`/crash_reports/${patient_id}`);
export const getMeasurements = (patient_id: string) => api.get<Measurement[]>(`/measurements/${patient_id}?limit=1`);
export const getPatientBaseline = (patient_id: string) => api.get<Record<string, number>>(`/patients/${patient_id}/baseline`);
export interface Anomaly {
  id: string;
  patient_id: string;
  detected_at: string;
  signal_name: string;
  severity: number;
}
export const getAnomalies = (patient_id: string) => api.get<Anomaly[]>(`/anomalies/${patient_id}`);
