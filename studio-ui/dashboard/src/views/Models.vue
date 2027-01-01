<template>
  <div class="space-y-6">
    <!-- Header -->
    <div class="flex items-center justify-between">
      <div>
        <h2 class="text-2xl font-bold">Models</h2>
        <p class="text-gray-600 dark:text-gray-400 mt-1">
          Manage and deploy your trained models
        </p>
      </div>
    </div>

    <!-- Models Grid -->
    <div v-if="!modelsStore.loading && modelsStore.models.length" class="grid gap-4">
      <div
        v-for="model in modelsStore.models"
        :key="model.id"
        class="card p-6 hover:shadow-md transition-shadow"
      >
        <div class="flex items-start justify-between">
          <div class="flex items-start flex-1 min-w-0">
            <div class="p-3 bg-purple-100 dark:bg-purple-900 rounded-lg mr-4">
              <CubeIcon class="w-6 h-6 text-purple-600 dark:text-purple-400" />
            </div>
            <div class="flex-1 min-w-0">
              <div class="flex items-center gap-2 mb-2">
                <h3 class="font-semibold text-gray-900 dark:text-white truncate">
                  {{ model.name }}
                </h3>
                <span
                  :class="[
                    'badge badge-xs',
                    model.isActive ? 'badge-success' : 'bg-gray-200 text-gray-700 dark:bg-gray-700 dark:text-gray-300',
                  ]"
                >
                  {{ model.isActive ? 'Active' : 'Inactive' }}
                </span>
              </div>
              <p class="text-sm text-gray-500 dark:text-gray-400 mb-2">
                {{ model.experimentName }}
              </p>
              <div class="flex flex-wrap gap-2 text-xs text-gray-500 dark:text-gray-400">
                <span
                  :class="[
                    'badge badge-sm',
                    {
                      'bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200': model.task === 'classification',
                      'bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-200': model.task === 'regression',
                      'bg-purple-100 text-purple-800 dark:bg-purple-900 dark:text-purple-200': model.task === 'forecasting',
                    },
                  ]"
                >
                  {{ model.task ?? 'unknown task' }}
                </span>
                <span>{{ formatFileSize(model.fileSize) }}</span>
                <span>Created {{ formatDate(model.createdAt) }}</span>
              </div>
              <div v-if="Object.keys(model.metrics).length" class="mt-3 flex flex-wrap gap-3">
                <div
                  v-for="(value, key) in model.metrics"
                  :key="key"
                  class="text-sm"
                >
                  <span class="text-gray-500">{{ formatMetricName(String(key)) }}:</span>
                  <span class="font-medium ml-1">{{ formatMetric(value) }}</span>
                </div>
              </div>
            </div>
          </div>
          <div class="flex items-center space-x-2 ml-4">
            <button
              @click="toggleModelStatus(model)"
              :class="[
                'p-2 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700',
                model.isActive
                  ? 'text-green-600 dark:text-green-400'
                  : 'text-gray-400 hover:text-green-600 dark:hover:text-green-400',
              ]"
              :title="model.isActive ? 'Deactivate' : 'Activate'"
            >
              <CheckCircleIcon v-if="model.isActive" class="w-5 h-5" />
              <CircleStackIcon v-else class="w-5 h-5" />
            </button>
            <button
              @click="showTestModal(model)"
              class="p-2 text-gray-400 hover:text-blue-600 dark:hover:text-blue-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Test Prediction"
            >
              <BeakerIcon class="w-5 h-5" />
            </button>
            <button
              @click="downloadModel(model)"
              class="p-2 text-gray-400 hover:text-primary-600 dark:hover:text-primary-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Download"
            >
              <ArrowDownTrayIcon class="w-5 h-5" />
            </button>
            <button
              @click="deleteModel(model)"
              class="p-2 text-gray-400 hover:text-red-600 dark:hover:text-red-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Delete"
            >
              <TrashIcon class="w-5 h-5" />
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- Empty State -->
    <div v-else-if="!modelsStore.loading" class="card p-12 text-center">
      <CubeIcon class="w-16 h-16 mx-auto text-gray-300 dark:text-gray-600 mb-4" />
      <h3 class="text-lg font-medium text-gray-900 dark:text-white mb-2">No models yet</h3>
      <p class="text-gray-500 mb-4">Train an experiment to create your first model</p>
      <button @click="$router.push('/training')" class="btn btn-primary">
        <PlayCircleIcon class="w-5 h-5 mr-2" />
        Start Training
      </button>
    </div>

    <!-- Loading State -->
    <div v-if="modelsStore.loading" class="card p-12 text-center">
      <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
      <p class="text-gray-500 mt-4">Loading models...</p>
    </div>

    <!-- Test Prediction Modal -->
    <Teleport to="body">
      <div
        v-if="showTestPredictionModal && selectedModel"
        class="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4"
        @click.self="showTestPredictionModal = false"
      >
        <div class="card p-6 max-w-2xl w-full max-h-[90vh] overflow-y-auto">
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-lg font-semibold">Test Prediction - {{ selectedModel.name }}</h3>
            <button @click="showTestPredictionModal = false" class="text-gray-400 hover:text-gray-600">
              <XMarkIcon class="w-6 h-6" />
            </button>
          </div>

          <div class="space-y-4">
            <div>
              <label class="block text-sm font-medium mb-2">Input rows (JSON)</label>
              <textarea
                v-model="testInput"
                class="input font-mono text-sm"
                rows="8"
                placeholder='{\n  "feature1": 123,\n  "feature2": "value",\n  ...\n}'
              ></textarea>
              <p class="text-xs text-gray-500 mt-1">
                One JSON object of raw feature values, or an array of objects. Columns must match the training data.
              </p>
            </div>

            <div v-if="predictionResult" class="p-4 bg-gray-50 dark:bg-gray-700 rounded-lg">
              <h4 class="font-medium mb-2">Prediction Result</h4>
              <div
                v-for="(prediction, row) in predictionResult.predictions"
                :key="row"
                class="space-y-2 mb-3"
              >
                <div>
                  <span class="text-sm text-gray-500">
                    {{ predictionResult.predictions.length > 1 ? `Row ${row + 1}:` : 'Prediction:' }}
                  </span>
                  <span class="ml-2 font-semibold text-lg">{{ prediction }}</span>
                </div>
                <div v-if="predictionResult.probabilities && predictionResult.classes" class="space-y-1">
                  <div
                    v-for="(prob, i) in predictionResult.probabilities[row]"
                    :key="i"
                    class="flex items-center"
                  >
                    <span class="w-20 text-sm">{{ predictionResult.classes[i] }}</span>
                    <div class="flex-1 bg-gray-200 dark:bg-gray-600 rounded-full h-2 ml-2">
                      <div
                        class="bg-primary-500 h-2 rounded-full"
                        :style="{ width: prob * 100 + '%' }"
                      />
                    </div>
                    <span class="ml-2 text-sm">{{ (prob * 100).toFixed(1) }}%</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="flex justify-end space-x-2 mt-6">
            <button @click="showTestPredictionModal = false" class="btn btn-secondary">Close</button>
            <button
              @click="testPrediction"
              :disabled="testing || !testInput"
              class="btn btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <span v-if="testing">Testing...</span>
              <span v-else>Run Prediction</span>
            </button>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { formatDistanceToNow } from 'date-fns'
import { useModelsStore } from '@/stores/models'
import { useUIStore } from '@/stores/ui'
import type { Model, PredictionResult } from '@/types'
import {
  CubeIcon,
  BeakerIcon,
  ArrowDownTrayIcon,
  TrashIcon,
  PlayCircleIcon,
  CheckCircleIcon,
  CircleStackIcon,
  XMarkIcon,
} from '@heroicons/vue/24/outline'

const modelsStore = useModelsStore()
const uiStore = useUIStore()

const showTestPredictionModal = ref(false)
const selectedModel = ref<Model | null>(null)
const testInput = ref('')
const predictionResult = ref<PredictionResult | null>(null)
const testing = ref(false)

async function toggleModelStatus(model: Model) {
  try {
    await modelsStore.toggleModelStatus(model.id, !model.isActive)
    uiStore.addNotification({
      type: 'success',
      title: 'Model updated',
      message: `${model.name} is now ${!model.isActive ? 'active' : 'inactive'}`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Update failed',
      message: 'Failed to update model status',
    })
  }
}

function showTestModal(model: Model) {
  selectedModel.value = model
  testInput.value = ''
  predictionResult.value = null
  showTestPredictionModal.value = true
}

async function testPrediction() {
  if (!selectedModel.value || !testInput.value) return

  testing.value = true
  try {
    const parsed = JSON.parse(testInput.value)
    const records = Array.isArray(parsed) ? parsed : [parsed]
    const result = await modelsStore.testPrediction(selectedModel.value.id, records)
    predictionResult.value = result

    uiStore.addNotification({
      type: 'success',
      title: 'Prediction complete',
      message: 'Model prediction executed successfully',
    })
  } catch (error: any) {
    uiStore.addNotification({
      type: 'error',
      title: 'Prediction failed',
      message: error.response?.data?.detail || error.message || 'Invalid input or prediction error',
    })
  } finally {
    testing.value = false
  }
}

async function downloadModel(model: Model) {
  try {
    const response = await modelsStore.downloadModel(model.id)

    // Create download link
    const url = window.URL.createObjectURL(new Blob([response.data]))
    const link = document.createElement('a')
    link.href = url
    link.setAttribute('download', `autoxgb_model_${model.id}.pkl`)
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.URL.revokeObjectURL(url)

    uiStore.addNotification({
      type: 'success',
      title: 'Download started',
      message: `${model.name} is being downloaded`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Download failed',
      message: 'Failed to download model',
    })
  }
}

async function deleteModel(model: Model) {
  if (!confirm(`Delete "${model.name}"? This cannot be undone.`)) return

  try {
    await modelsStore.deleteModel(model.id)
    uiStore.addNotification({
      type: 'success',
      title: 'Model deleted',
      message: `${model.name} has been deleted`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Delete failed',
      message: 'Failed to delete model',
    })
  }
}

function formatFileSize(bytes: number) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB'
}

function formatDate(date: string) {
  return formatDistanceToNow(new Date(date), { addSuffix: true })
}

function formatMetric(value: unknown) {
  return typeof value === 'number' ? value.toFixed(4) : '-'
}

function formatMetricName(key: string) {
  return key.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase())
}

onMounted(() => {
  modelsStore.fetchModels()
})
</script>
