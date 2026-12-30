// Core types for AutoXGBoost Studio

export interface Dataset {
  id: number
  name: string
  filename: string
  filepath: string
  rows: number
  columns: number
  columnNames: string[]
  columnTypes: Record<string, string>
  fileSize: number
  uploadedAt: string
  description?: string
}

export type TaskType = 'auto' | 'classification' | 'regression' | 'forecasting'
export type ExperimentStatus =
  | 'pending' | 'queued' | 'running' | 'cancelling'
  | 'cancelled' | 'interrupted' | 'completed' | 'failed'

export interface Experiment {
  id: number
  name: string
  datasetId: number
  task: TaskType
  targetColumn: string
  timestampColumn?: string
  splitBy?: 'row' | 'period'
  cv?: 'walk_forward' | 'purged_kfold'
  labelHorizon?: number
  embargo?: number
  entityColumn?: string
  gap?: number | string
  nTrials: number
  testSize: number
  horizon?: number
  frequency?: string
  status: ExperimentStatus
  progress?: number
  message?: string
  metrics?: Record<string, number>
  bestParams?: Record<string, any>
  featureImportance?: FeatureImportance[]
  startedAt?: string
  completedAt?: string
  duration?: number
  createdAt: string
  notes?: string
}

export interface FeatureImportance {
  feature: string
  importance: number
}

export interface Model {
  id: number
  experimentId: number
  experimentName: string
  name: string
  task: TaskType | null
  metrics: Record<string, number>
  fileSize: number
  createdAt: string
  isActive: boolean
}

export interface PredictionResult {
  predictions: Array<number | string>
  // Classification only; columns follow `classes`.
  classes?: Array<number | string>
  probabilities?: number[][]
}

export interface Suggestion {
  id: number
  datasetId: number
  category: string
  priority: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
  title: string
  description: string
  action?: string
  impact?: string
  createdAt: string
}

export interface TrainingProgress {
  experimentId: number
  status: ExperimentStatus
  progress: number
  currentTrial?: number
  totalTrials?: number
  metrics?: Record<string, number>
  logs?: string[]
}

export interface DashboardStats {
  datasets: number
  experiments: number
  models: number
  completed: number
  recentExperiments: Experiment[]
  suggestions: Suggestion[]
}
