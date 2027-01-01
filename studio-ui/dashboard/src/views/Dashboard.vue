<template>
  <div class="space-y-6">
    <!-- Stats Grid -->
    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
      <StatCard
        label="Datasets"
        :value="stats?.datasets || 0"
        :icon="FolderIcon"
        color="blue"
      />
      <StatCard
        label="Experiments"
        :value="stats?.experiments || 0"
        :icon="BeakerIcon"
        color="purple"
      />
      <StatCard
        label="Models"
        :value="stats?.models || 0"
        :icon="CubeIcon"
        color="green"
      />
      <StatCard
        label="Completed"
        :value="stats?.completed || 0"
        :icon="CheckCircleIcon"
        color="orange"
      />
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <!-- Quick Actions -->
      <div class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Quick Actions</h3>
        <div class="grid grid-cols-2 gap-4">
          <router-link
            to="/datasets"
            class="flex flex-col items-center p-4 rounded-lg border-2 border-gray-200 dark:border-gray-700 hover:border-primary-500 dark:hover:border-primary-500 transition-colors group"
          >
            <ArrowUpTrayIcon class="w-8 h-8 text-gray-400 group-hover:text-primary-600 dark:group-hover:text-primary-400" />
            <span class="mt-2 text-sm font-medium">Upload Dataset</span>
          </router-link>

          <router-link
            to="/training"
            class="flex flex-col items-center p-4 rounded-lg border-2 border-gray-200 dark:border-gray-700 hover:border-green-500 dark:hover:border-green-500 transition-colors group"
          >
            <PlayCircleIcon class="w-8 h-8 text-gray-400 group-hover:text-green-600 dark:group-hover:text-green-400" />
            <span class="mt-2 text-sm font-medium">Start Training</span>
          </router-link>

          <router-link
            to="/experiments"
            class="flex flex-col items-center p-4 rounded-lg border-2 border-gray-200 dark:border-gray-700 hover:border-purple-500 dark:hover:border-purple-500 transition-colors group"
          >
            <ChartBarIcon class="w-8 h-8 text-gray-400 group-hover:text-purple-600 dark:group-hover:text-purple-400" />
            <span class="mt-2 text-sm font-medium">View Experiments</span>
          </router-link>

          <router-link
            to="/models"
            class="flex flex-col items-center p-4 rounded-lg border-2 border-gray-200 dark:border-gray-700 hover:border-orange-500 dark:hover:border-orange-500 transition-colors group"
          >
            <CubeIcon class="w-8 h-8 text-gray-400 group-hover:text-orange-600 dark:group-hover:text-orange-400" />
            <span class="mt-2 text-sm font-medium">Saved Models</span>
          </router-link>
        </div>
      </div>

      <!-- Recent Activity -->
      <div class="card p-6">
        <h3 class="text-lg font-semibold mb-4">Recent Activity</h3>
        <div v-if="stats?.recentExperiments?.length" class="space-y-3">
          <div
            v-for="exp in stats.recentExperiments"
            :key="exp.id"
            class="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-700 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-600 transition-colors cursor-pointer"
            @click="$router.push(`/experiments`)"
          >
            <div class="flex-1 min-w-0">
              <p class="font-medium text-gray-900 dark:text-white truncate">
                {{ exp.name }}
              </p>
              <p class="text-sm text-gray-500 dark:text-gray-400">
                {{ exp.task }} • {{ formatDate(exp.createdAt) }}
              </p>
            </div>
            <StatusBadge :status="exp.status" showDot />
          </div>
        </div>
        <div v-else class="text-center py-8 text-gray-500">
          <BeakerIcon class="w-12 h-12 mx-auto mb-3 opacity-50" />
          <p>No experiments yet</p>
          <p class="text-sm mt-1">Start by uploading a dataset</p>
        </div>
      </div>
    </div>

    <!-- Suggestions -->
    <div v-if="stats?.suggestions?.length" class="card p-6">
      <div class="flex items-center justify-between mb-4">
        <h3 class="text-lg font-semibold">Suggestions</h3>
        <span class="badge badge-info">{{ stats.suggestions.length }} items</span>
      </div>
      <div class="space-y-3">
        <div
          v-for="suggestion in stats.suggestions.slice(0, 5)"
          :key="suggestion.id"
          class="flex items-start p-3 bg-gray-50 dark:bg-gray-700 rounded-lg"
        >
          <span
            :class="[
              'badge shrink-0',
              {
                'badge-error': suggestion.priority === 'CRITICAL',
                'badge-warning': suggestion.priority === 'HIGH',
                'bg-yellow-50 text-yellow-700 dark:bg-yellow-900 dark:text-yellow-200': suggestion.priority === 'MEDIUM',
                'badge-info': suggestion.priority === 'LOW',
              },
            ]"
          >
            {{ suggestion.priority }}
          </span>
          <div class="ml-3 flex-1">
            <p class="font-medium text-gray-900 dark:text-white">
              {{ suggestion.title }}
            </p>
            <p class="text-sm text-gray-500 dark:text-gray-400 mt-1">
              {{ suggestion.description }}
            </p>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { formatDistanceToNow } from 'date-fns'
import StatCard from '@/components/StatCard.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import type { DashboardStats } from '@/types'
import { getDashboardStats } from '@/services/api'
import {
  FolderIcon,
  BeakerIcon,
  CubeIcon,
  CheckCircleIcon,
  ArrowUpTrayIcon,
  PlayCircleIcon,
  ChartBarIcon,
} from '@heroicons/vue/24/outline'

const stats = ref<DashboardStats | null>(null)
const loading = ref(false)

async function fetchStats() {
  loading.value = true
  try {
    const response = await getDashboardStats()
    stats.value = response.data
  } catch (error) {
    console.error('Failed to fetch dashboard stats:', error)
  } finally {
    loading.value = false
  }
}

function formatDate(date: string) {
  return formatDistanceToNow(new Date(date), { addSuffix: true })
}

onMounted(() => {
  fetchStats()
})
</script>
