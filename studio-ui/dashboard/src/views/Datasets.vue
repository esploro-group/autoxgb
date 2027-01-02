<template>
  <div class="space-y-6">
    <!-- Header -->
    <div class="flex items-center justify-between">
      <div>
        <h2 class="text-2xl font-bold">Datasets</h2>
        <p class="text-gray-600 dark:text-gray-400 mt-1">
          Manage your datasets for training
        </p>
      </div>
      <button @click="showUploadModal = true" class="btn btn-primary">
        <ArrowUpTrayIcon class="w-5 h-5 mr-2" />
        Upload Dataset
      </button>
    </div>

    <!-- Dataset Grid -->
    <div v-if="!datasetsStore.loading && datasetsStore.datasets.length" class="grid gap-4">
      <div
        v-for="dataset in datasetsStore.datasets"
        :key="dataset.id"
        class="card p-6 hover:shadow-md transition-shadow"
      >
        <div class="flex items-center justify-between">
          <div class="flex items-center flex-1 min-w-0">
            <div class="p-3 bg-blue-100 dark:bg-blue-900 rounded-lg mr-4">
              <DocumentTextIcon class="w-6 h-6 text-blue-600 dark:text-blue-400" />
            </div>
            <div class="flex-1 min-w-0">
              <h3 class="font-semibold text-gray-900 dark:text-white truncate">
                {{ dataset.name }}
              </h3>
              <p class="text-sm text-gray-500 dark:text-gray-400">
                {{ dataset.rows.toLocaleString() }} rows × {{ dataset.columns }} columns
                • {{ formatFileSize(dataset.fileSize) }}
              </p>
              <p class="text-xs text-gray-400 mt-1">
                Uploaded {{ formatDate(dataset.uploadedAt) }}
              </p>
            </div>
          </div>
          <div class="flex items-center space-x-2">
            <button
              @click="previewDataset(dataset)"
              class="p-2 text-gray-400 hover:text-primary-600 dark:hover:text-primary-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Preview"
            >
              <EyeIcon class="w-5 h-5" />
            </button>
            <button
              @click="analyzeDataset(dataset)"
              class="p-2 text-gray-400 hover:text-green-600 dark:hover:text-green-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Analyze"
            >
              <MagnifyingGlassIcon class="w-5 h-5" />
            </button>
            <button
              @click="$router.push(`/training?dataset=${dataset.id}`)"
              class="p-2 text-gray-400 hover:text-purple-600 dark:hover:text-purple-400 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700"
              title="Train"
            >
              <PlayCircleIcon class="w-5 h-5" />
            </button>
            <button
              @click="deleteDataset(dataset)"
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
    <div v-else-if="!datasetsStore.loading" class="card p-12 text-center">
      <FolderIcon class="w-16 h-16 mx-auto text-gray-300 dark:text-gray-600 mb-4" />
      <h3 class="text-lg font-medium text-gray-900 dark:text-white mb-2">No datasets yet</h3>
      <p class="text-gray-500 mb-4">Upload a CSV or Parquet file to get started</p>
      <button @click="showUploadModal = true" class="btn btn-primary">
        <ArrowUpTrayIcon class="w-5 h-5 mr-2" />
        Upload Dataset
      </button>
    </div>

    <!-- Loading State -->
    <div v-if="datasetsStore.loading" class="card p-12 text-center">
      <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
      <p class="text-gray-500 mt-4">Loading datasets...</p>
    </div>

    <!-- Upload Modal -->
    <Teleport to="body">
      <div
        v-if="showUploadModal"
        class="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4"
        @click.self="showUploadModal = false"
      >
        <div class="card p-6 max-w-2xl w-full">
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-lg font-semibold">Upload Dataset</h3>
            <button @click="showUploadModal = false" class="text-gray-400 hover:text-gray-600">
              <XMarkIcon class="w-6 h-6" />
            </button>
          </div>

          <div class="space-y-4">
            <div>
              <label class="block text-sm font-medium mb-2">Dataset Name</label>
              <input v-model="uploadForm.name" type="text" class="input" placeholder="My Dataset" />
            </div>

            <div>
              <label class="block text-sm font-medium mb-2">File</label>
              <UploadZone
                accept=".csv,.parquet,.pq"
                :maxSizeMB="100"
                @file-selected="handleFileSelected"
              />
            </div>

            <div>
              <label class="block text-sm font-medium mb-2">Description (optional)</label>
              <textarea
                v-model="uploadForm.description"
                class="input"
                rows="3"
                placeholder="Describe your dataset..."
              ></textarea>
            </div>
          </div>

          <div class="flex justify-end space-x-2 mt-6">
            <button @click="showUploadModal = false" class="btn btn-secondary">Cancel</button>
            <button
              @click="uploadDataset"
              :disabled="!uploadForm.file || uploading"
              class="btn btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <span v-if="uploading">Uploading...</span>
              <span v-else>Upload</span>
            </button>
          </div>
        </div>
      </div>
    </Teleport>

    <!-- Preview Modal -->
    <Teleport to="body">
      <div
        v-if="showPreviewModal && selectedDataset"
        class="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4"
        @click.self="showPreviewModal = false"
      >
        <div class="card p-6 max-w-4xl w-full max-h-[90vh] overflow-y-auto">
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-lg font-semibold">{{ selectedDataset.name }}</h3>
            <button @click="showPreviewModal = false" class="text-gray-400 hover:text-gray-600">
              <XMarkIcon class="w-6 h-6" />
            </button>
          </div>

          <!-- Stats -->
          <div class="grid grid-cols-3 gap-4 mb-6">
            <div class="card p-3 bg-gray-50 dark:bg-gray-700">
              <p class="text-sm text-gray-500 dark:text-gray-400">Rows</p>
              <p class="text-xl font-semibold">{{ selectedDataset.rows.toLocaleString() }}</p>
            </div>
            <div class="card p-3 bg-gray-50 dark:bg-gray-700">
              <p class="text-sm text-gray-500 dark:text-gray-400">Columns</p>
              <p class="text-xl font-semibold">{{ selectedDataset.columns }}</p>
            </div>
            <div class="card p-3 bg-gray-50 dark:bg-gray-700">
              <p class="text-sm text-gray-500 dark:text-gray-400">Size</p>
              <p class="text-xl font-semibold">{{ formatFileSize(selectedDataset.fileSize) }}</p>
            </div>
          </div>

          <!-- Columns -->
          <div>
            <h4 class="font-medium mb-2">Columns</h4>
            <div class="flex flex-wrap gap-2">
              <span
                v-for="(type, col) in selectedDataset.columnTypes"
                :key="col"
                :class="[
                  'badge',
                  getTypeColor(type),
                ]"
              >
                {{ col }}: {{ type }}
              </span>
            </div>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { formatDistanceToNow } from 'date-fns'
import { useDatasetsStore } from '@/stores/datasets'
import { useUIStore } from '@/stores/ui'
import type { Dataset } from '@/types'
import UploadZone from '@/components/UploadZone.vue'
import {
  ArrowUpTrayIcon,
  DocumentTextIcon,
  EyeIcon,
  MagnifyingGlassIcon,
  PlayCircleIcon,
  TrashIcon,
  FolderIcon,
  XMarkIcon,
} from '@heroicons/vue/24/outline'

const datasetsStore = useDatasetsStore()
const uiStore = useUIStore()

const showUploadModal = ref(false)
const showPreviewModal = ref(false)
const selectedDataset = ref<Dataset | null>(null)
const uploading = ref(false)

const uploadForm = reactive({
  name: '',
  file: null as File | null,
  description: '',
})

function handleFileSelected(file: File) {
  uploadForm.file = file
  if (!uploadForm.name) {
    uploadForm.name = file.name.replace(/\.[^/.]+$/, '')
  }
}

async function uploadDataset() {
  if (!uploadForm.file) return

  uploading.value = true
  try {
    const formData = new FormData()
    formData.append('file', uploadForm.file)
    formData.append('name', uploadForm.name)
    formData.append('description', uploadForm.description)

    await datasetsStore.uploadDataset(formData)

    uiStore.addNotification({
      type: 'success',
      title: 'Dataset uploaded',
      message: `${uploadForm.name} has been uploaded successfully`,
    })

    showUploadModal.value = false
    uploadForm.name = ''
    uploadForm.file = null
    uploadForm.description = ''
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Upload failed',
      message: 'Failed to upload dataset. Please try again.',
    })
  } finally {
    uploading.value = false
  }
}

function previewDataset(dataset: Dataset) {
  selectedDataset.value = dataset
  showPreviewModal.value = true
}

async function analyzeDataset(dataset: Dataset) {
  try {
    await datasetsStore.analyzeDataset(dataset.id)
    uiStore.addNotification({
      type: 'success',
      title: 'Analysis complete',
      message: `Found ${datasetsStore.suggestions.length} suggestions`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Analysis failed',
      message: 'Failed to analyze dataset',
    })
  }
}

async function deleteDataset(dataset: Dataset) {
  if (!confirm(`Delete "${dataset.name}"? This cannot be undone.`)) return

  try {
    await datasetsStore.deleteDataset(dataset.id)
    uiStore.addNotification({
      type: 'success',
      title: 'Dataset deleted',
      message: `${dataset.name} has been deleted`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Delete failed',
      message: 'Failed to delete dataset',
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

function getTypeColor(type: string) {
  const colors: Record<string, string> = {
    int64: 'bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200',
    float64: 'bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-200',
    object: 'bg-purple-100 text-purple-800 dark:bg-purple-900 dark:text-purple-200',
    datetime64: 'bg-orange-100 text-orange-800 dark:bg-orange-900 dark:text-orange-200',
    bool: 'bg-red-100 text-red-800 dark:bg-red-900 dark:text-red-200',
  }
  return colors[type] || 'badge-info'
}

onMounted(() => {
  datasetsStore.fetchDatasets()
})
</script>
