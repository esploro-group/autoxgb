<template>
  <div class="max-w-4xl space-y-6">
    <div>
      <h2 class="text-2xl font-bold">Settings</h2>
      <p class="text-gray-600 dark:text-gray-400 mt-1">
        Manage your preferences and application settings
      </p>
    </div>

    <!-- Appearance -->
    <div class="card p-6">
      <h3 class="text-lg font-semibold mb-4">Appearance</h3>

      <div class="space-y-4">
        <div>
          <label class="block text-sm font-medium mb-2">Theme</label>
          <div class="flex space-x-2">
            <button
              @click="uiStore.setTheme('light')"
              :class="[
                'flex-1 btn',
                uiStore.theme === 'light' ? 'btn-primary' : 'btn-secondary',
              ]"
            >
              <SunIcon class="w-5 h-5 mr-2" />
              Light
            </button>
            <button
              @click="uiStore.setTheme('dark')"
              :class="[
                'flex-1 btn',
                uiStore.theme === 'dark' ? 'btn-primary' : 'btn-secondary',
              ]"
            >
              <MoonIcon class="w-5 h-5 mr-2" />
              Dark
            </button>
          </div>
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">Sidebar</label>
          <div class="flex items-center">
            <input
              type="checkbox"
              :checked="!uiStore.sidebarCollapsed"
              @change="uiStore.toggleSidebar"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Show sidebar expanded by default</span>
          </div>
        </div>
      </div>
    </div>

    <!-- API Configuration -->
    <div class="card p-6">
      <h3 class="text-lg font-semibold mb-4">API Configuration</h3>

      <div class="space-y-4">
        <div>
          <label class="block text-sm font-medium mb-2">API Base URL</label>
          <input
            v-model="settings.apiUrl"
            type="url"
            class="input"
            placeholder="http://localhost:8000"
          />
          <p class="text-xs text-gray-500 mt-1">
            The base URL for the AutoXGBoost API server
          </p>
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">API Timeout (seconds)</label>
          <input
            v-model.number="settings.apiTimeout"
            type="number"
            min="10"
            max="300"
            class="input"
          />
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">API Key (optional)</label>
          <input
            v-model="settings.apiKey"
            type="password"
            class="input"
            placeholder="Enter API key if required"
          />
        </div>
      </div>
    </div>

    <!-- Notifications -->
    <div class="card p-6">
      <h3 class="text-lg font-semibold mb-4">Notifications</h3>

      <div class="space-y-4">
        <div>
          <label class="block text-sm font-medium mb-2">Notification Duration (seconds)</label>
          <input
            v-model.number="settings.notificationDuration"
            type="number"
            min="1"
            max="30"
            class="input"
          />
          <p class="text-xs text-gray-500 mt-1">
            How long notifications stay visible (0 for manual dismiss)
          </p>
        </div>

        <div class="space-y-2">
          <div class="flex items-center">
            <input
              v-model="settings.notifications.training"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Training completion notifications</span>
          </div>
          <div class="flex items-center">
            <input
              v-model="settings.notifications.uploads"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Dataset upload notifications</span>
          </div>
          <div class="flex items-center">
            <input
              v-model="settings.notifications.errors"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Error notifications</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Training Defaults -->
    <div class="card p-6">
      <h3 class="text-lg font-semibold mb-4">Training Defaults</h3>

      <div class="space-y-4">
        <div>
          <label class="block text-sm font-medium mb-2">
            Default Trials: {{ settings.defaultTrials }}
          </label>
          <input
            v-model.number="settings.defaultTrials"
            type="range"
            min="10"
            max="200"
            step="10"
            class="w-full"
          />
          <div class="flex justify-between text-xs text-gray-500 mt-1">
            <span>10 (faster)</span>
            <span>200 (better)</span>
          </div>
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">
            Default Test Split: {{ Math.round(settings.defaultTestSize * 100) }}%
          </label>
          <input
            v-model.number="settings.defaultTestSize"
            type="range"
            min="0.1"
            max="0.4"
            step="0.05"
            class="w-full"
          />
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">Auto-save Models</label>
          <div class="flex items-center">
            <input
              v-model="settings.autoSaveModels"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Automatically save trained models</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Data Management -->
    <div class="card p-6">
      <h3 class="text-lg font-semibold mb-4">Data Management</h3>

      <div class="space-y-4">
        <div>
          <label class="block text-sm font-medium mb-2">Max Upload Size (MB)</label>
          <input
            v-model.number="settings.maxUploadSize"
            type="number"
            min="1"
            max="1000"
            class="input"
          />
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">Auto-delete Failed Experiments</label>
          <div class="flex items-center">
            <input
              v-model="settings.autoDeleteFailed"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Automatically delete failed experiments after 7 days</span>
          </div>
        </div>

        <div>
          <label class="block text-sm font-medium mb-2">Cache Dataset Previews</label>
          <div class="flex items-center">
            <input
              v-model="settings.cacheDatasetPreviews"
              type="checkbox"
              class="rounded-sm"
            />
            <span class="ml-2 text-sm">Cache dataset previews for faster loading</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Danger Zone -->
    <div class="card p-6 border-2 border-red-200 dark:border-red-800">
      <h3 class="text-lg font-semibold text-red-600 dark:text-red-400 mb-4">Danger Zone</h3>

      <div class="space-y-4">
        <div>
          <button @click="clearCache" class="btn btn-secondary">
            <TrashIcon class="w-5 h-5 mr-2" />
            Clear Cache
          </button>
          <p class="text-xs text-gray-500 mt-1">
            Clear all cached data and preferences
          </p>
        </div>

        <div>
          <button @click="resetSettings" class="btn btn-secondary">
            <ArrowPathIcon class="w-5 h-5 mr-2" />
            Reset to Defaults
          </button>
          <p class="text-xs text-gray-500 mt-1">
            Reset all settings to their default values
          </p>
        </div>

        <div>
          <button @click="exportData" class="btn btn-secondary">
            <ArrowDownTrayIcon class="w-5 h-5 mr-2" />
            Export Data
          </button>
          <p class="text-xs text-gray-500 mt-1">
            Export all experiments and datasets
          </p>
        </div>
      </div>
    </div>

    <!-- Save Button -->
    <div class="flex justify-end space-x-2">
      <button @click="resetChanges" class="btn btn-secondary">
        Cancel
      </button>
      <button @click="saveSettings" class="btn btn-primary">
        <CheckIcon class="w-5 h-5 mr-2" />
        Save Settings
      </button>
    </div>

    <!-- Version Info -->
    <div class="card p-4 bg-gray-50 dark:bg-gray-700">
      <div class="flex items-center justify-between text-sm">
        <div>
          <p class="text-gray-500 dark:text-gray-400">AutoXGBoost Dashboard</p>
          <p class="font-mono text-xs text-gray-400 mt-1">Version 1.0.0</p>
        </div>
        <div class="text-right">
          <p class="text-gray-500 dark:text-gray-400">API Status</p>
          <p :class="['font-medium', apiConnected ? 'text-green-600' : 'text-red-600']">
            {{ apiConnected ? 'Connected' : 'Disconnected' }}
          </p>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, onMounted } from 'vue'
import { useUIStore } from '@/stores/ui'
import {
  SunIcon,
  MoonIcon,
  TrashIcon,
  ArrowPathIcon,
  ArrowDownTrayIcon,
  CheckIcon,
} from '@heroicons/vue/24/outline'

const uiStore = useUIStore()

const apiConnected = ref(false)

const settings = reactive({
  apiUrl: 'http://localhost:8000',
  apiTimeout: 30,
  apiKey: '',
  notificationDuration: 5,
  notifications: {
    training: true,
    uploads: true,
    errors: true,
  },
  defaultTrials: 50,
  defaultTestSize: 0.2,
  autoSaveModels: true,
  maxUploadSize: 100,
  autoDeleteFailed: false,
  cacheDatasetPreviews: true,
})

const defaultSettings = { ...settings }

function saveSettings() {
  // Save to localStorage
  localStorage.setItem('autoxgb-settings', JSON.stringify(settings))

  uiStore.addNotification({
    type: 'success',
    title: 'Settings saved',
    message: 'Your settings have been saved successfully',
  })
}

function resetChanges() {
  Object.assign(settings, JSON.parse(localStorage.getItem('autoxgb-settings') || '{}'))
}

function resetSettings() {
  if (!confirm('Reset all settings to defaults? This cannot be undone.')) return

  Object.assign(settings, defaultSettings)
  localStorage.removeItem('autoxgb-settings')

  uiStore.addNotification({
    type: 'success',
    title: 'Settings reset',
    message: 'All settings have been reset to defaults',
  })
}

function clearCache() {
  if (!confirm('Clear all cached data? This cannot be undone.')) return

  localStorage.clear()

  uiStore.addNotification({
    type: 'success',
    title: 'Cache cleared',
    message: 'All cached data has been cleared',
  })

  // Reload page
  setTimeout(() => {
    window.location.reload()
  }, 1000)
}

async function exportData() {
  try {
    // Import necessary stores
    const { useExperimentsStore } = await import('@/stores/experiments')
    const { useModelsStore } = await import('@/stores/models')
    const { useDatasetsStore } = await import('@/stores/datasets')
    const { exportToJSON } = await import('@/utils/export')

    const experimentsStore = useExperimentsStore()
    const modelsStore = useModelsStore()
    const datasetsStore = useDatasetsStore()

    // Fetch all data if not already loaded
    if (!experimentsStore.experiments.length) {
      await experimentsStore.fetchExperiments()
    }
    if (!modelsStore.models.length) {
      await modelsStore.fetchModels()
    }
    if (!datasetsStore.datasets.length) {
      await datasetsStore.fetchDatasets()
    }

    const exportData = {
      version: '1.0.0',
      exportDate: new Date().toISOString(),
      experiments: experimentsStore.experiments,
      models: modelsStore.models,
      datasets: datasetsStore.datasets.map((d) => ({
        ...d,
        // Exclude large file data
        filepath: undefined,
      })),
    }

    exportToJSON(exportData)

    uiStore.addNotification({
      type: 'success',
      title: 'Export complete',
      message: 'All data has been exported successfully',
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Export failed',
      message: 'Failed to export data',
    })
  }
}

async function checkApiConnection() {
  try {
    // Ping API to check connection
    const response = await fetch(`${settings.apiUrl}/health`)
    apiConnected.value = response.ok
  } catch {
    apiConnected.value = false
  }
}

onMounted(() => {
  // Load settings from localStorage
  const saved = localStorage.getItem('autoxgb-settings')
  if (saved) {
    Object.assign(settings, JSON.parse(saved))
  }

  checkApiConnection()
})
</script>
