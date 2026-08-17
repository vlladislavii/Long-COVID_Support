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

export interface Anomaly {
  id: string;
  patient_id: string;
  detected_at: string;
  signal: string;
  anomaly_score: number;
  threshold: number;
  is_confirmed: boolean;
}

export interface SymptomLogPayload {
  patient_id: string;
  fatigue: number;
  pain: number;
  brain_fog: number;
  pem_event: boolean;
  notes?: string;
}

export interface Measurement {
  id: string;
  patient_id: string;
  // define other fields as needed
}

export const getPatients = () => api.get<Patient[]>('/patients/');
export const getPatient = (patient_id: string) => api.get<Patient>(`/patients/${patient_id}`);
export const createPatient = (data: Partial<Patient>) => api.post<Patient>('/patients/', data);
export const getPredictions = (patient_id: string) => api.get<Prediction[]>(`/predictions/${patient_id}`);
export const triggerInference = (patient_id: string) => api.post(`/predictions/run/${patient_id}`);
export const getShapValues = (patient_id: string) => api.get<ShapValues>(`/predictions/${patient_id}/shap`);
export const getAnomalies = (patient_id: string) => api.get<Anomaly[]>(`/predictions/${patient_id}/anomalies`);
export const createSymptomLog = (data: SymptomLogPayload) => api.post('/symptoms/', data);
export const getMeasurements = (patient_id: string) => api.get<Measurement[]>(`/measurements/${patient_id}`);
