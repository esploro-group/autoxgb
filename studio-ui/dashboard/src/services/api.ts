import axios from 'axios'
import type {
  Dataset,
  Experiment,
  Model,
  PredictionResult,
  Suggestion,
  DashboardStats,
  TrainingProgress,
} from '@/types'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Optional bearer token (when the API runs with AUTOXGB_API_TOKENS_FILE).
// Stored in this browser only; set it with setApiToken() or in the devtools console:
//   localStorage.setItem('autoxgb.apiToken', '<token>')
const API_TOKEN_KEY = 'autoxgb.apiToken'

export const setApiToken = (token: string | null) => {
  if (token) localStorage.setItem(API_TOKEN_KEY, token)
  else localStorage.removeItem(API_TOKEN_KEY)
}

export const authHeaders = (): Record<string, string> => {
  const token = localStorage.getItem(API_TOKEN_KEY)
  return token ? { Authorization: `Bearer ${token}` } : {}
}

api.interceptors.request.use((config) => {
  const token = localStorage.getItem(API_TOKEN_KEY)
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// Dashboard
export const getDashboardStats = () =>
  api.get<DashboardStats>('/dashboard')

// Datasets
export const getDatasets = () =>
  api.get<Dataset[]>('/datasets')

export const getDataset = (id: number) =>
  api.get<Dataset>(`/datasets/${id}`)

export const uploadDataset = (formData: FormData) =>
  api.post<Dataset>('/datasets', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })

export const deleteDataset = (id: number) =>
  api.delete(`/datasets/${id}`)

export const analyzeDataset = (id: number) =>
  api.post<{ suggestions: Suggestion[] }>(`/datasets/${id}/analyze`)

export const getDatasetSuggestions = (id: number) =>
  api.get<Suggestion[]>(`/datasets/${id}/suggestions`)

// Experiments
export const getExperiments = () =>
  api.get<Experiment[]>('/experiments')

export const getExperiment = (id: number) =>
  api.get<Experiment>(`/experiments/${id}`)

// The API expects snake_case field names.
export const createExperiment = (data: Partial<Experiment>) =>
  api.post<Experiment>('/experiments', {
    dataset_id: data.datasetId,
    name: data.name,
    target_column: data.targetColumn,
    task: data.task,
    timestamp_column: data.timestampColumn ?? null,
    split_by: data.splitBy ?? 'row',
    cv: data.cv ?? 'walk_forward',
    label_horizon: data.labelHorizon ?? 0,
    embargo: data.embargo ?? 0,
    entity_column: data.entityColumn ?? null,
    gap: data.gap ?? 0,
    n_trials: data.nTrials,
    test_size: data.testSize,
    horizon: data.horizon,
    frequency: data.frequency,
  })

export const deleteExperiment = (id: number) =>
  api.delete(`/experiments/${id}`)

// Models
export const getModels = () =>
  api.get<Model[]>('/models')

export const getModel = (id: number) =>
  api.get<Model>(`/models/${id}`)

export const deleteModel = (id: number) =>
  api.delete(`/models/${id}`)

export const setModelActive = (id: number, isActive: boolean) =>
  api.patch(`/models/${id}/active`, { isActive })

export const downloadModel = (id: number) =>
  api.get<Blob>(`/models/${id}/download`, { responseType: 'blob' })

export const predictWithModel = (id: number, records: Record<string, unknown>[]) =>
  api.post<PredictionResult>(`/models/${id}/predict`, { data: records })

// Training (will use WebSocket in components)
export const getTrainingStatus = (experimentId: number) =>
  api.get<TrainingProgress>(`/train/${experimentId}/status`)

export const cancelTraining = (experimentId: number) =>
  api.post<Pick<TrainingProgress, 'experimentId' | 'status'>>(
    '/train/' + experimentId + '/cancel'
  )

export default api
