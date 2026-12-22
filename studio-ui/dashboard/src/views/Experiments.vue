<template>
  <div class="space-y-6">
    <!-- Header -->
    <div class="flex items-center justify-between">
      <div>
        <h2 class="text-2xl font-bold">Experiments</h2>
        <p class="text-gray-600 dark:text-gray-400 mt-1">
          Track and compare your training runs
        </p>
      </div>
      <div class="flex items-center space-x-2">
        <button
          v-if="experimentsStore.experiments.length"
          @click="exportAllExperiments"
          class="btn btn-secondary"
          title="Export all experiments"
        >
          <ArrowDownTrayIcon class="w-5 h-5 mr-2" />
          Export
        </button>
        <button
          v-if="experimentsStore.comparisonExperiments.length"
          @click="showComparisonModal = true"
          class="btn btn-secondary"
        >
          <ChartBarIcon class="w-5 h-5 mr-2" />
          Compare ({{ experimentsStore.comparisonExperiments.length }})
        </button>
        <button @click="$router.push('/training')" class="btn btn-primary">
          <PlusIcon class="w-5 h-5 mr-2" />
          New Experiment
        </button>
      </div>
    </div>

    <!-- Experiments Table -->
    <div v-if="!experimentsStore.loading && experimentsStore.experiments.length" class="card overflow-hidden">
      <div class="overflow-x-auto">
        <table class="w-full">
          <thead class="bg-gray-50 dark:bg-gray-800">
            <tr>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                <input
                  type="checkbox"
                  @change="toggleAll"
                  :checked="allSelected"
                  class="rounded"
                />
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Name
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Task
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Target
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Status
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Performance
              </th>
              <th class="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                Actions
              </th>
            </tr>
          </thead>
          <tbody class="bg-white dark:bg-gray-900 divide-y divide-gray-200 dark:divide-gray-700">
            <tr
              v-for="exp in experimentsStore.experiments"
              :key="exp.id"
              class="hover:bg-gray-50 dark:hover:bg-gray-800 transition-colors"
            >
              <td class="px-6 py-4 whitespace-nowrap">
                <input
                  type="checkbox"
                  :checked="isSelected(exp)"
                  @change="toggleSelection(exp)"
                  class="rounded"
                />
              </td>
              <td class="px-6 py-4">
                <div class="text-sm font-medium text-gray-900 dark:text-white">
                  {{ exp.name }}
                </div>
                <div class="text-xs text-gray-500">
                  {{ formatDate(exp.createdAt) }}
                </div>
              </td>
              <td class="px-6 py-4 whitespace-nowrap">
                <span
                  :class="[
                    'badge',
                    {
                      'bg-blue-100 text-blue-800 dark:bg-blue-900 dark:text-blue-200': exp.task === 'classification',
                      'bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-200': exp.task === 'regression',
                      'bg-purple-100 text-purple-800 dark:bg-purple-900 dark:text-purple-200': exp.task === 'forecasting',
                    },
                  ]"
                >
                  {{ exp.task }}
                </span>
              </td>
              <td class="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                {{ exp.targetColumn }}
              </td>
              <td class="px-6 py-4 whitespace-nowrap">
                <StatusBadge :status="exp.status" showDot />
              </td>
              <td class="px-6 py-4 whitespace-nowrap text-sm">
                <div v-if="exp.metrics && exp.status === 'completed'">
                  <template v-if="exp.task === 'classification'">
                    Acc: {{ formatMetric(asObj(exp.metrics).accuracy) }}
                  </template>
                  <template v-else-if="exp.task === 'regression'">
                    R²: {{ formatMetric(asObj(exp.metrics).r2_score) }}
                  </template>
                  <template v-else>-</template>
                </div>
                <span v-else class="text-gray-400">-</span>
              </td>
              <td class="px-6 py-4 whitespace-nowrap text-sm">
                <div class="flex items-center space-x-2">
                  <button
                    v-if="exp.status === 'completed'"
                    @click="viewDetails(exp)"
                    class="text-primary-600 hover:text-primary-900 dark:text-primary-400 dark:hover:text-primary-300"
                    title="View details"
                  >
                    <EyeIcon class="w-5 h-5" />
                  </button>
                  <button
                    v-if="exp.status === 'completed'"
                    @click="exportExperimentReport(exp)"
                    class="text-gray-600 hover:text-gray-900 dark:text-gray-400 dark:hover:text-gray-300"
                    title="Export report"
                  >
                    <DocumentArrowDownIcon class="w-5 h-5" />
                  </button>
                  <RouterLink
                    v-if="isTrainingActive(exp.status)"
                    :to="{ path: '/training', query: { experiment: exp.id } }"
                    class="text-primary-600 dark:text-primary-400"
                  >
                    View training
                  </RouterLink>
                  <button
                    v-else
                    @click="deleteExperiment(exp)"
                    class="text-red-600 hover:text-red-900 dark:text-red-400 dark:hover:text-red-300"
                    title="Delete"
                  >
                    <TrashIcon class="w-5 h-5" />
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Empty State -->
    <div v-else-if="!experimentsStore.loading" class="card p-12 text-center">
      <BeakerIcon class="w-16 h-16 mx-auto text-gray-300 dark:text-gray-600 mb-4" />
      <h3 class="text-lg font-medium text-gray-900 dark:text-white mb-2">No experiments yet</h3>
      <p class="text-gray-500 mb-4">Start training to create your first experiment</p>
      <button @click="$router.push('/training')" class="btn btn-primary">
        <PlusIcon class="w-5 h-5 mr-2" />
        New Experiment
      </button>
    </div>

    <!-- Loading -->
    <div v-if="experimentsStore.loading" class="card p-12 text-center">
      <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
      <p class="text-gray-500 mt-4">Loading experiments...</p>
    </div>

    <!-- Detail Modal -->
    <Teleport to="body">
      <div
        v-if="showDetailModal && selectedExperiment"
        class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4"
        @click.self="showDetailModal = false"
      >
        <div class="card p-6 max-w-4xl w-full max-h-[90vh] overflow-y-auto">
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-lg font-semibold">{{ selectedExperiment.name }}</h3>
            <button @click="showDetailModal = false" class="text-gray-400 hover:text-gray-600">
              <XMarkIcon class="w-6 h-6" />
            </button>
          </div>

          <!-- Metrics -->
          <div v-if="selectedExperiment.metrics" class="mb-6">
            <h4 class="font-medium mb-3">
              Metrics
              <span class="text-gray-500 font-normal">
                · {{ validationOf(selectedExperiment)?.holdout_label || 'holdout' }}
              </span>
            </h4>
            <div class="grid grid-cols-2 gap-3">
              <div
                v-for="(value, key) in flatMetrics(selectedExperiment)"
                :key="key"
                class="card p-3 bg-gray-50 dark:bg-gray-700"
              >
                <p class="text-sm text-gray-500 dark:text-gray-400">{{ formatMetricName(key) }}</p>
                <p class="text-lg font-semibold">{{ formatMetric(value) }}</p>
              </div>
            </div>
          </div>

          <!-- Validation scheme -->
          <div v-if="validationOf(selectedExperiment)" class="mb-6">
            <h4 class="font-medium mb-2">Validation</h4>
            <p class="text-sm text-gray-600 dark:text-gray-400 mb-3">
              {{ validationOf(selectedExperiment).description }}
              <template v-if="validationOf(selectedExperiment).holdout_period">
                · holdout {{ shortDate(validationOf(selectedExperiment).holdout_period[0]) }} →
                {{ shortDate(validationOf(selectedExperiment).holdout_period[1]) }}
              </template>
            </p>
            <table v-if="walkForwardOf(selectedExperiment)" class="w-full text-sm">
              <caption
                v-if="['walk_forward', 'purged_kfold'].includes(validationOf(selectedExperiment).strategy)"
                class="caption-bottom pt-2 text-left text-gray-600 dark:text-gray-400"
              >
                These folds were used for tuning, so their scores may be optimistic.
                Use the out-of-time holdout to assess performance.
              </caption>
              <thead>
                <tr class="border-b border-gray-200 dark:border-gray-700 text-left text-gray-500">
                  <th class="py-1 pr-4">Fold</th>
                  <th class="py-1 pr-4">Test window</th>
                  <th v-for="k in wfKeys(selectedExperiment)" :key="k" class="py-1 pr-4 text-right">
                    {{ formatMetricName(k) }}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="fold in walkForwardOf(selectedExperiment).folds"
                  :key="fold.fold"
                  class="border-b border-gray-100 dark:border-gray-800"
                >
                  <td class="py-1 pr-4">{{ fold.fold }}</td>
                  <td class="py-1 pr-4 text-gray-500">{{ foldWindow(selectedExperiment, fold.fold) }}</td>
                  <td v-for="k in wfKeys(selectedExperiment)" :key="k" class="py-1 pr-4 text-right tabular-nums">
                    {{ formatMetric(fold[k]) }}
                  </td>
                </tr>
                <tr class="font-semibold">
                  <td class="py-1 pr-4" colspan="2">Mean ± sd</td>
                  <td v-for="k in wfKeys(selectedExperiment)" :key="k" class="py-1 pr-4 text-right tabular-nums">
                    {{ formatMetric(walkForwardOf(selectedExperiment).mean[k]) }} ±
                    {{ formatMetric(walkForwardOf(selectedExperiment).std[k]) }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <!-- Feature Importance -->
          <div v-if="selectedExperiment.featureImportance" class="mb-6">
            <h4 class="font-medium mb-3">{{ importanceTitle(selectedExperiment) }}</h4>
            <div class="mb-4">
              <BarChart
                :data="getFeatureImportanceChartData(selectedExperiment)"
                :horizontal="true"
                :options="{
                  plugins: {
                    legend: { display: false },
                  },
                }"
              />
            </div>
          </div>

          <!-- Model card -->
          <div class="mb-6">
            <div class="flex items-center justify-between mb-3">
              <h4 class="font-medium">Model card</h4>
              <button
                v-if="!modelCard"
                @click="loadModelCard(selectedExperiment)"
                class="btn btn-secondary btn-sm"
                data-testid="load-model-card"
              >
                Generate model card
              </button>
              <button v-else @click="downloadModelCard(selectedExperiment)" class="btn btn-secondary btn-sm">
                Download .md
              </button>
            </div>
            <div
              v-if="modelCard"
              class="model-card prose-sm max-w-none border border-gray-200 dark:border-gray-700 rounded-lg p-4 bg-gray-50 dark:bg-gray-800"
              v-html="renderMarkdown(modelCard)"
            ></div>
          </div>

          <!-- Details -->
          <div class="grid grid-cols-2 gap-3 text-sm">
            <div>
              <span class="text-gray-500">Task:</span>
              <span class="ml-2 font-medium">{{ selectedExperiment.task }}</span>
            </div>
            <div>
              <span class="text-gray-500">Target:</span>
              <span class="ml-2 font-medium">{{ selectedExperiment.targetColumn }}</span>
            </div>
            <div>
              <span class="text-gray-500">Trials:</span>
              <span class="ml-2 font-medium">{{ asObj((selectedExperiment as any).config).n_trials }}</span>
            </div>
            <div v-if="selectedExperiment.duration">
              <span class="text-gray-500">Duration:</span>
              <span class="ml-2 font-medium">{{ formatDuration(selectedExperiment.duration) }}</span>
            </div>
          </div>
        </div>
      </div>
    </Teleport>

    <!-- Comparison Modal -->
    <Teleport to="body">
      <div
        v-if="showComparisonModal"
        class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4"
        @click.self="showComparisonModal = false"
      >
        <div class="card p-6 max-w-6xl w-full max-h-[90vh] overflow-y-auto">
          <div class="flex items-center justify-between mb-4">
            <h3 class="text-lg font-semibold">Compare Experiments</h3>
            <div class="flex items-center space-x-2">
              <button @click="experimentsStore.clearComparison()" class="btn btn-secondary btn-sm">
                Clear
              </button>
              <button @click="showComparisonModal = false" class="text-gray-400 hover:text-gray-600">
                <XMarkIcon class="w-6 h-6" />
              </button>
            </div>
          </div>

          <!-- Comparison Chart -->
          <div v-if="comparisonMetrics.length" class="mb-6">
            <h4 class="font-medium mb-3">Metrics Comparison</h4>
            <BarChart :data="getComparisonChartData()" />
          </div>

          <!-- Comparison Table -->
          <div class="overflow-x-auto">
            <table class="w-full text-sm">
              <thead>
                <tr class="border-b border-gray-200 dark:border-gray-700">
                  <th class="text-left py-2">Metric</th>
                  <th
                    v-for="exp in experimentsStore.comparisonExperiments"
                    :key="exp.id"
                    class="text-left py-2 px-4"
                  >
                    {{ exp.name }}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="metric in comparisonMetrics" :key="metric" class="border-b border-gray-100 dark:border-gray-800">
                  <td class="py-2 font-medium">{{ formatMetricName(metric) }}</td>
                  <td
                    v-for="exp in experimentsStore.comparisonExperiments"
                    :key="exp.id"
                    class="py-2 px-4"
                  >
                    <span v-if="exp.metrics">
                      {{ formatMetric(asObj(exp.metrics)[metric]) }}
                    </span>
                    <span v-else class="text-gray-400">-</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { formatDistanceToNow } from 'date-fns'
import { useExperimentsStore } from '@/stores/experiments'
import { isTrainingActive } from '@/stores/training'
import { useUIStore } from '@/stores/ui'
import type { Experiment } from '@/types'
import StatusBadge from '@/components/StatusBadge.vue'
import BarChart from '@/components/BarChart.vue'
import { exportToJSON, generateExperimentReport, downloadReport } from '@/utils/export'
import { authHeaders } from '@/services/api'
import {
  BeakerIcon,
  PlusIcon,
  ChartBarIcon,
  EyeIcon,
  TrashIcon,
  XMarkIcon,
  ArrowDownTrayIcon,
  DocumentArrowDownIcon,
} from '@heroicons/vue/24/outline'

const experimentsStore = useExperimentsStore()
const uiStore = useUIStore()

const showDetailModal = ref(false)
const showComparisonModal = ref(false)
const selectedExperiment = ref<Experiment | null>(null)

const allSelected = computed(() => {
  return experimentsStore.experiments.length > 0 &&
    experimentsStore.experiments.every((exp) => isSelected(exp))
})

const comparisonMetrics = computed(() => {
  const metrics = new Set<string>()
  experimentsStore.comparisonExperiments.forEach((exp) => {
    if (exp.metrics) {
      Object.keys(asObj(exp.metrics)).forEach((key) => metrics.add(key))
    }
  })
  return Array.from(metrics)
})

function isSelected(exp: Experiment) {
  return experimentsStore.comparisonExperiments.some((e) => e.id === exp.id)
}

function toggleSelection(exp: Experiment) {
  if (isSelected(exp)) {
    experimentsStore.removeFromComparison(exp.id)
  } else {
    experimentsStore.addToComparison(exp)
  }
}

function toggleAll() {
  if (allSelected.value) {
    experimentsStore.clearComparison()
  } else {
    experimentsStore.experiments.forEach((exp) => {
      if (!isSelected(exp)) {
        experimentsStore.addToComparison(exp)
      }
    })
  }
}

function viewDetails(exp: Experiment) {
  selectedExperiment.value = exp
  modelCard.value = ''
  showDetailModal.value = true
}

const modelCard = ref('')

// The API returns JSON columns already parsed; older exports may hold strings.
function asObj(value: any): any {
  if (value == null) return {}
  return typeof value === 'string' ? JSON.parse(value) : value
}

function flatMetrics(exp: Experiment): Record<string, number> {
  const m = asObj(exp.metrics)
  return Object.fromEntries(
    Object.entries(m).filter(([, v]) => typeof v === 'number')
  ) as Record<string, number>
}

function validationOf(exp: Experiment): any {
  return asObj((exp as any).config).validation || null
}

function walkForwardOf(exp: Experiment): any {
  return asObj((exp as any).config).walk_forward || null
}

function wfKeys(exp: Experiment) {
  const wf = walkForwardOf(exp)
  return wf ? Object.keys(wf.mean).filter((k) => k !== 'log_loss') : []
}

function shortDate(v: any) {
  return typeof v === 'string' ? v.slice(0, 10) : v
}

function foldWindow(exp: Experiment, fold: number) {
  const f = (validationOf(exp)?.folds || []).find((x: any) => x.fold === fold)
  return f ? `${shortDate(f.test_start)} → ${shortDate(f.test_end)}` : ''
}

function importanceTitle(exp: Experiment) {
  const fi = asObj(exp.featureImportance)
  return fi.length && fi[0].kind === 'mean_abs_shap'
    ? 'SHAP feature importance (mean |SHAP| on held-out rows)'
    : 'Feature importance'
}

async function loadModelCard(exp: Experiment) {
  try {
    const res = await fetch(`/api/experiments/${exp.id}/model-card`, { headers: authHeaders() })
    if (!res.ok) throw new Error(await res.text())
    modelCard.value = (await res.json()).markdown
  } catch (error) {
    uiStore.addNotification({ type: 'error', title: 'Model card failed', message: String(error) })
  }
}

function downloadModelCard(exp: Experiment) {
  downloadReport(modelCard.value, `${exp.name.replace(/\s+/g, '-').toLowerCase()}-model-card.md`)
}

function escapeHtml(s: string) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

// Minimal Markdown renderer for the model cards we generate ourselves
// (headings, bullet / numbered lists, bold, inline code). Input is escaped first.
function renderMarkdown(md: string) {
  const inline = (t: string) =>
    escapeHtml(t)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/`(.+?)`/g, '<code>$1</code>')
  const out: string[] = []
  let list: 'ul' | 'ol' | null = null
  const close = () => {
    if (list) out.push(`</${list}>`)
    list = null
  }
  for (const line of md.split('\n')) {
    const h = line.match(/^(#{1,4})\s+(.*)$/)
    const ul = line.match(/^\s*-\s+(.*)$/)
    const ol = line.match(/^\s*\d+\.\s+(.*)$/)
    if (h) {
      close()
      out.push(`<h${h[1].length + 1}>${inline(h[2])}</h${h[1].length + 1}>`)
    } else if (ul || ol) {
      const kind = ul ? 'ul' : 'ol'
      if (list !== kind) {
        close()
        out.push(`<${kind}>`)
        list = kind
      }
      out.push(`<li>${inline((ul || ol)![1])}</li>`)
    } else if (line.trim()) {
      close()
      out.push(`<p>${inline(line)}</p>`)
    } else {
      close()
    }
  }
  close()
  return out.join('\n')
}

async function deleteExperiment(exp: Experiment) {
  if (!confirm(`Delete "${exp.name}"? This cannot be undone.`)) return

  try {
    await experimentsStore.deleteExperiment(exp.id)
    uiStore.addNotification({
      type: 'success',
      title: 'Experiment deleted',
      message: `${exp.name} has been deleted`,
    })
  } catch (error) {
    uiStore.addNotification({
      type: 'error',
      title: 'Delete failed',
      message: 'Failed to delete experiment',
    })
  }
}

function formatDate(date: string) {
  return formatDistanceToNow(new Date(date), { addSuffix: true })
}

function formatMetric(value: number) {
  if (typeof value !== 'number') return '-'
  return Number.isInteger(value) && Math.abs(value) >= 1 ? value.toLocaleString() : value.toFixed(4)
}

function formatMetricName(key: string) {
  return key.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase())
}

function formatDuration(seconds: number) {
  if (seconds < 60) return `${seconds}s`
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`
}

function getFeatureImportanceChartData(experiment: Experiment) {
  if (!experiment.featureImportance) return { labels: [], datasets: [] }

  const features = asObj(experiment.featureImportance)
  const top10 = features.slice(0, 10) // largest first (top of the horizontal chart)

  return {
    labels: top10.map((f: any) => f.feature),
    datasets: [
      {
        label: 'Importance',
        data: top10.map((f: any) => f.importance),
        backgroundColor: 'rgba(20, 50, 79, 0.85)', // Esploro ink
        borderColor: 'rgb(20, 50, 79)',
        borderWidth: 1,
      },
    ],
  }
}

function getComparisonChartData() {
  const colors = [
    'rgba(59, 130, 246, 0.5)', // blue
    'rgba(16, 185, 129, 0.5)', // green
    'rgba(251, 146, 60, 0.5)', // orange
    'rgba(139, 92, 246, 0.5)', // purple
    'rgba(236, 72, 153, 0.5)', // pink
  ]

  const borderColors = [
    'rgb(59, 130, 246)',
    'rgb(16, 185, 129)',
    'rgb(251, 146, 60)',
    'rgb(139, 92, 246)',
    'rgb(236, 72, 153)',
  ]

  return {
    labels: comparisonMetrics.value,
    datasets: experimentsStore.comparisonExperiments.map((exp, idx) => ({
      label: exp.name,
      data: comparisonMetrics.value.map((metric) => {
        if (!exp.metrics) return 0
        const metrics = asObj(exp.metrics)
        return metrics[metric] || 0
      }),
      backgroundColor: colors[idx % colors.length],
      borderColor: borderColors[idx % borderColors.length],
      borderWidth: 1,
    })),
  }
}

function exportAllExperiments() {
  const exportData = {
    version: '1.0.0',
    exportDate: new Date().toISOString(),
    experiments: experimentsStore.experiments,
  }

  exportToJSON(exportData)

  uiStore.addNotification({
    type: 'success',
    title: 'Export complete',
    message: `Exported ${experimentsStore.experiments.length} experiments`,
  })
}

function exportExperimentReport(experiment: Experiment) {
  const report = generateExperimentReport(experiment)
  const filename = `${experiment.name.replace(/\s+/g, '-').toLowerCase()}-report.md`
  downloadReport(report, filename)

  uiStore.addNotification({
    type: 'success',
    title: 'Report downloaded',
    message: `${experiment.name} report saved as Markdown`,
  })
}

onMounted(() => {
  experimentsStore.fetchExperiments()
})
</script>

<style scoped>
.model-card :deep(h2) { font-size: 1.15rem; font-weight: 700; margin: 0.25rem 0 0.5rem; }
.model-card :deep(h3) { font-size: 1rem; font-weight: 600; margin: 1rem 0 0.4rem; }
.model-card :deep(h4) { font-size: 0.9rem; font-weight: 600; margin: 0.75rem 0 0.3rem; }
.model-card :deep(p) { font-size: 0.85rem; margin: 0.2rem 0; }
.model-card :deep(ul), .model-card :deep(ol) { font-size: 0.85rem; padding-left: 1.25rem; margin: 0.25rem 0; }
.model-card :deep(ul) { list-style: disc; }
.model-card :deep(ol) { list-style: decimal; }
.model-card :deep(code) { font-size: 0.8rem; background: rgba(0,0,0,0.05); padding: 0 0.25rem; border-radius: 3px; }
</style>
