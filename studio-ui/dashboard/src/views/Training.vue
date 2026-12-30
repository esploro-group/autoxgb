<template>
  <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
    <!-- Configuration Panel -->
    <div class="lg:col-span-2 space-y-6">
      <div class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Configuration</h3>

        <div class="space-y-4">
          <!-- Dataset Selection -->
          <div>
            <label class="block text-sm font-medium mb-2">Dataset</label>
            <select v-model="config.datasetId" class="input" @change="onDatasetChange">
              <option :value="null">Select a dataset</option>
              <option v-for="dataset in datasetsStore.datasets" :key="dataset.id" :value="dataset.id">
                {{ dataset.name }} ({{ dataset.rows.toLocaleString() }} rows)
              </option>
            </select>
          </div>

          <!-- Target Column -->
          <div v-if="config.datasetId">
            <label class="block text-sm font-medium mb-2">Target Column</label>
            <select v-model="config.targetColumn" class="input">
              <option :value="null">Select target</option>
              <option v-for="col in selectedDatasetColumns" :key="col" :value="col">
                {{ col }}
              </option>
            </select>
          </div>

          <!-- Task Type -->
          <div v-if="config.targetColumn">
            <label class="block text-sm font-medium mb-2">Task Type</label>
            <div class="grid grid-cols-4 gap-2">
              <button
                v-for="task in taskOptions"
                :key="task"
                @click="config.task = task"
                :class="[
                  'btn',
                  config.task === task ? 'btn-primary' : 'btn-secondary',
                ]"
              >
                {{ task }}
              </button>
            </div>
          </div>

          <!-- Time-based validation -->
          <div v-if="config.targetColumn">
            <label class="block text-sm font-medium mb-2">
              Time column <span class="text-gray-400 font-normal">(optional)</span>
            </label>
            <select v-model="config.timestampColumn" class="input" data-testid="time-column">
              <option :value="null">None (random holdout)</option>
              <option v-for="col in selectedDatasetColumns" :key="col" :value="col">
                {{ col }}
              </option>
            </select>
            <p class="text-xs text-gray-500 mt-1">
              Choose a time column to tune on earlier data and hold out the latest observations.
            </p>
          </div>

          <div v-if="config.timestampColumn" class="space-y-3">
            <label class="block text-sm font-medium">
              Split by
              <select v-model="config.splitBy" class="input mt-2" data-testid="split-by">
                <option value="row">Rows</option>
                <option value="period">Distinct timestamps</option>
              </select>
            </label>
            <label class="block text-sm font-medium">
              Tuning strategy
              <select v-model="config.cv" class="input mt-2" data-testid="cv">
                <option value="walk_forward">Walk-forward</option>
                <option value="purged_kfold">Purged k-fold</option>
              </select>
            </label>
            <template v-if="usePurgedKFold">
              <p class="text-xs text-gray-500">
                Tuning may train on rows after each test window. Use the final holdout to assess
                performance on later data.
              </p>
              <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label class="block text-sm font-medium">
                  Label horizon
                  <input v-model.number="config.labelHorizon" type="number" min="0" step="1"
                    class="input mt-2" data-testid="label-horizon" />
                </label>
                <label class="block text-sm font-medium">
                  Embargo
                  <input v-model.number="config.embargo" type="number" min="0" step="1"
                    class="input mt-2" data-testid="embargo" />
                </label>
              </div>
              <p class="text-xs text-gray-500">
                The horizon sets how far each label extends. The embargo skips extra
                {{ config.splitBy === 'period' ? 'timestamps' : 'rows' }} after the last test label ends.
                Both values count {{ config.splitBy === 'period' ? 'distinct timestamps' : 'rows' }}.
              </p>
            </template>
            <label class="block text-sm font-medium">
              Entity ID <span class="text-gray-400 font-normal">(optional)</span>
              <select v-model="config.entityColumn" class="input mt-2" data-testid="entity-column">
                <option :value="null">No entity exclusion</option>
                <option v-for="col in entityColumns" :key="col" :value="col">{{ col }}</option>
              </select>
            </label>
            <p v-if="config.entityColumn" class="text-xs text-gray-500">
              Each training window excludes IDs found in its test window. The ID is never a feature.
            </p>
            <label class="block text-sm font-medium">
              Gap unit
              <select v-model="config.gapUnit" class="input mt-2" data-testid="gap-unit">
                <option value="count">{{ config.splitBy === 'period' ? 'Observed timestamps' : 'Rows' }}</option>
                <option value="duration">Elapsed time</option>
              </select>
            </label>
            <label class="block text-sm font-medium">
              Gap
              <input v-if="config.gapUnit === 'duration'" v-model.trim="config.duration" type="text"
                placeholder="1D or 36h" class="input mt-2" data-testid="duration-gap" />
              <input v-else v-model.number="config.gap" type="number" min="0" step="1"
                class="input mt-2" data-testid="gap" />
            </label>
            <p class="text-xs text-gray-500">
              <span v-if="usePurgedKFold">The gap applies only before the final holdout.</span>
              <span v-else>The gap is left out before each test window and the holdout.</span>
              <span v-if="config.gapUnit === 'duration'">
                Use a positive duration such as 1D. Rows exactly on the cutoff are excluded.
              </span>
              <span v-else-if="config.splitBy === 'period'">
                Rows with the same timestamp stay together. Missing dates do not count.
              </span>
            </p>
          </div>

          <!-- Hyperparameter Trials -->
          <div>
            <label class="block text-sm font-medium mb-2">
              Hyperparameter Trials: {{ config.nTrials }}
            </label>
            <input
              v-model.number="config.nTrials"
              type="range"
              min="10"
              max="200"
              step="10"
              class="w-full accent-primary-700"
            />
            <div class="flex justify-between text-xs text-gray-500 mt-1">
              <span>10 (faster)</span>
              <span>200 (better)</span>
            </div>
          </div>

          <!-- Test Size -->
          <div>
            <label class="block text-sm font-medium mb-2">
              Test Split: {{ Math.round(config.testSize * 100) }}%
              <span v-if="config.timestampColumn && config.splitBy === 'period'">of timestamps</span>
            </label>
            <input
              v-model.number="config.testSize"
              type="range"
              min="0.1"
              max="0.4"
              step="0.05"
              class="w-full accent-primary-700"
            />
          </div>

          <!-- Experiment Name -->
          <div>
            <label class="block text-sm font-medium mb-2">Experiment Name</label>
            <input v-model="config.name" type="text" class="input" placeholder="My Experiment" />
          </div>
        </div>

        <div class="mt-6">
          <button
            @click="startTraining"
            :disabled="!canTrain || training"
            class="btn btn-primary w-full disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <PlayCircleIcon v-if="!training" class="w-5 h-5 mr-2" />
            <span v-if="training">Training in progress...</span>
            <span v-else>Start Training</span>
          </button>
        </div>
      </div>

      <!-- Suggestions -->
      <div v-if="datasetsStore.suggestions.length" class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Suggestions</h3>
        <div class="space-y-3">
          <div
            v-for="suggestion in datasetsStore.suggestions.slice(0, 3)"
            :key="suggestion.id"
            class="p-3 bg-gray-50 dark:bg-gray-700 rounded-lg"
          >
            <div class="flex items-center mb-1">
              <span
                :class="[
                  'badge badge-xs',
                  {
                    'badge-error': suggestion.priority === 'CRITICAL',
                    'badge-warning': suggestion.priority === 'HIGH',
                  },
                ]"
              >
                {{ suggestion.priority }}
              </span>
            </div>
            <p class="text-sm font-medium">{{ suggestion.title }}</p>
            <p class="text-xs text-gray-500 mt-1">{{ suggestion.description }}</p>
          </div>
        </div>
      </div>
    </div>

    <!-- Status Panel -->
    <div class="space-y-6">
      <!-- Current Status -->
      <div class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Status</h3>

        <div v-if="experimentsStore.currentExperiment" class="space-y-4">
          <div class="flex items-center justify-between">
            <span class="text-sm text-gray-500">Status</span>
            <StatusBadge :status="experimentsStore.currentExperiment.status" showDot />
          </div>

          <!-- Progress Bar -->
          <div v-if="isTrainingActive(experimentsStore.currentExperiment.status)">
            <div class="mb-2">
              <div class="flex justify-between text-sm text-gray-500">
                <span>Progress</span>
                <span>{{ trainingProgress }}%</span>
              </div>
            </div>
            <div class="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
              <div
                class="bg-primary-600 h-2 rounded-full transition-all duration-500"
                :style="{ width: trainingProgress + '%' }"
              ></div>
            </div>
            <p class="text-xs text-gray-500 mt-2">
              {{ experimentsStore.currentExperiment.message }}
            </p>
            <button
              class="btn btn-secondary w-full mt-4 disabled:opacity-50"
              :disabled="trainingStore.loading || experimentsStore.currentExperiment.status === 'cancelling'"
              @click="requestCancellation"
            >
              {{ experimentsStore.currentExperiment.status === 'cancelling' ? 'Cancelling…' : 'Cancel training' }}
            </button>
          </div>
          <p
            v-if="experimentsStore.currentExperiment.status === 'interrupted'"
            class="text-sm text-gray-500"
          >
            Training stopped before completion. Start a new run to try again.
          </p>

          <!-- Results -->
          <div v-if="experimentsStore.currentExperiment.status === 'completed' && experimentsStore.currentExperiment.metrics">
            <h4 class="font-medium mb-2">Results</h4>
            <div class="space-y-2">
              <div
                v-for="(value, key) in experimentsStore.currentExperiment.metrics"
                :key="key"
                class="flex justify-between text-sm"
              >
                <span class="text-gray-500">{{ formatMetricName(key) }}</span>
                <span class="font-medium">{{ formatMetricValue(value) }}</span>
              </div>
            </div>

            <button
              @click="viewResults"
              class="btn btn-primary w-full mt-4"
            >
              View Full Results
            </button>
          </div>

          <!-- Error State -->
          <div v-if="experimentsStore.currentExperiment.status === 'failed'" class="p-3 bg-red-50 dark:bg-red-900/20 rounded-lg">
            <p class="text-sm text-red-700 dark:text-red-400">
              Training failed. Please check your configuration and try again.
            </p>
          </div>
        </div>

        <div v-else class="text-center py-8 text-gray-500">
          <ClockIcon class="w-12 h-12 mx-auto mb-3 opacity-50" />
          <p>No training in progress</p>
          <p class="text-sm mt-1">Configure and start training</p>
        </div>
      </div>

      <!-- Logs -->
      <div v-if="trainingStore.logs.length" class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Logs</h3>
        <div class="bg-gray-900 rounded-lg p-4 max-h-64 overflow-y-auto font-mono text-xs text-gray-300">
          <div v-for="(log, index) in trainingStore.logs" :key="index" class="mb-1">
            {{ log }}
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted, reactive, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useDatasetsStore } from '@/stores/datasets'
import { useExperimentsStore } from '@/stores/experiments'
import { isTrainingActive, useTrainingStore } from '@/stores/training'
import { getExperiment } from '@/services/api'
import { useUIStore } from '@/stores/ui'
import StatusBadge from '@/components/StatusBadge.vue'
import { PlayCircleIcon, ClockIcon } from '@heroicons/vue/24/outline'

const route = useRoute()
const router = useRouter()
const datasetsStore = useDatasetsStore()
const experimentsStore = useExperimentsStore()
const trainingStore = useTrainingStore()
const uiStore = useUIStore()

const training = ref(false)
const trainingProgress = computed(() => experimentsStore.currentExperiment?.progress ?? 0)
let pollTimer: number | undefined
let generation = 0

const config = reactive({
  datasetId: route.query.dataset ? Number(route.query.dataset) : null,
  targetColumn: null as string | null,
  task: 'Auto-detect',
  timestampColumn: null as string | null,
  entityColumn: null as string | null,
  splitBy: 'row' as 'row' | 'period',
  cv: 'walk_forward' as 'walk_forward' | 'purged_kfold',
  labelHorizon: 0,
  embargo: 0,
  gap: 0,
  gapUnit: 'count',
  duration: '1D',
  horizon: 30,
  frequency: 'D',
  nTrials: 50,
  testSize: 0.2,
  name: '',
})

const taskOptions = ['Auto-detect', 'classification', 'regression']

const selectedDataset = computed(() => {
  return datasetsStore.datasets.find((d) => d.id === config.datasetId)
})

const selectedDatasetColumns = computed(() => {
  if (!selectedDataset.value) return []
  return selectedDataset.value.columnNames
})

const entityColumns = computed(() =>
  selectedDatasetColumns.value.filter(col => col !== config.targetColumn && col !== config.timestampColumn)
)

watch(() => [config.datasetId, config.targetColumn, config.timestampColumn], () => {
  config.entityColumn = null
})

const usePurgedKFold = computed(() => !!config.timestampColumn && config.cv === 'purged_kfold')

const canTrain = computed(() => {
  const validGap = !config.timestampColumn || (config.gapUnit === 'duration'
    ? config.duration.length > 0
    : Number.isInteger(config.gap) && config.gap >= 0)
  const validPurging = !usePurgedKFold.value || [config.labelHorizon, config.embargo].every(
    value => Number.isInteger(value) && value >= 0
  )
  return config.datasetId && config.targetColumn && config.name && validGap && validPurging
})

async function onDatasetChange() {
  if (config.datasetId) {
    await datasetsStore.fetchSuggestions(config.datasetId)
  }
}

async function startTraining() {
  if (!canTrain.value) return

  training.value = true
  trainingStore.clearTraining()

  try {
    trainingStore.addLog('Starting training...')

    const experiment = await experimentsStore.createExperiment({
      name: config.name,
      datasetId: config.datasetId!,
      task: config.task === 'Auto-detect' ? 'auto' : config.task as any,
      targetColumn: config.targetColumn!,
      timestampColumn: config.timestampColumn || undefined,
      entityColumn: config.timestampColumn ? config.entityColumn ?? undefined : undefined,
      splitBy: config.timestampColumn ? config.splitBy : 'row',
      cv: config.timestampColumn ? config.cv : undefined,
      labelHorizon: usePurgedKFold.value ? config.labelHorizon : undefined,
      embargo: usePurgedKFold.value ? config.embargo : undefined,
      gap: config.timestampColumn ? (config.gapUnit === 'duration' ? config.duration : config.gap) : 0,
      nTrials: config.nTrials,
      testSize: config.testSize,
      horizon: config.horizon,
      frequency: config.frequency,
    })

    trainingStore.addLog(`Experiment #${experiment.id} created: ${config.name}`)

    await router.replace({ query: { ...route.query, experiment: experiment.id } })
  } catch (error: any) {
    uiStore.addNotification({
      type: 'error',
      title: 'Failed to start training',
      message: error.message || 'Unknown error',
    })
    trainingStore.addLog(`Error: ${error.message}`)
    training.value = false
  }
}

async function requestCancellation() {
  const exp = experimentsStore.currentExperiment
  if (!exp || trainingStore.loading) return
  try {
    const status = await trainingStore.requestCancellation(exp.id)
    if (experimentsStore.currentExperiment?.id === exp.id) {
      exp.status = status
      // Refresh the result too if training finished before cancellation.
      setupPolling(exp.id)
    }
  } catch (error: any) {
    uiStore.addNotification({
      type: 'error',
      title: 'Failed to cancel training',
      message: error.message || 'Check the current training status and retry.',
    })
  }
}

function setupPolling(experimentId: number) {
  stopPolling()
  training.value = true
  const current = generation
  let lastMessage = ''

  async function poll() {
    try {
      const { data: exp } = await getExperiment(experimentId)
      if (current !== generation) return
      experimentsStore.currentExperiment = exp
      if (exp.message && exp.message !== lastMessage) {
        lastMessage = exp.message
        trainingStore.addLog(exp.message)
      }
      if (!isTrainingActive(exp.status)) {
        stopPolling()
        if (exp.status === 'completed') {
          uiStore.addNotification({
            type: 'success',
            title: 'Training complete',
            message: exp.name + ' finished training',
          })
        } else if (exp.status === 'failed') {
          uiStore.addNotification({
            type: 'error',
            title: 'Training failed',
            message: 'Check logs for details',
          })
        }
        return
      }
    } catch (error: any) {
      if (current !== generation) return
      if (error.response?.status === 404) {
        stopPolling()
        experimentsStore.currentExperiment = null
        trainingStore.addLog('Experiment not found')
        return
      }
      // A local server restart can temporarily interrupt polling.
    }
    pollTimer = window.setTimeout(poll, 2000)
  }

  poll()
}

function stopPolling() {
  generation++
  window.clearTimeout(pollTimer)
  training.value = false
}

function viewResults() {
  if (experimentsStore.currentExperiment) {
    router.push(`/experiments`)
  }
}

function formatMetricName(key: string) {
  return key.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase())
}

function formatMetricValue(value: number) {
  return typeof value === 'number' ? value.toFixed(4) : value
}

onMounted(async () => {
  await datasetsStore.fetchDatasets()

  if (config.datasetId) {
    await datasetsStore.fetchSuggestions(config.datasetId)
  }
})

watch(() => route.query.experiment, (value) => {
  stopPolling()
  const id = Number(value)
  if (Number.isSafeInteger(id) && id > 0) {
    if (experimentsStore.currentExperiment?.id !== id) {
      experimentsStore.currentExperiment = null
      trainingStore.clearTraining()
    }
    setupPolling(id)
  }
}, { immediate: true })

onUnmounted(stopPolling)
</script>
