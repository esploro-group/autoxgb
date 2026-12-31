<template>
  <div class="min-h-screen flex">
    <!-- Sidebar -->
    <aside
      :class="[
        'fixed inset-y-0 left-0 z-50 bg-white dark:bg-gray-800 border-r border-gray-200 dark:border-gray-700 transition-all duration-300',
        uiStore.sidebarCollapsed ? 'w-16' : 'w-64',
      ]"
    >
      <div class="flex flex-col h-full">
        <!-- Logo -->
        <div class="flex items-center h-16 px-4 border-b border-gray-200 dark:border-gray-700">
          <div class="flex items-center space-x-3">
            <div class="w-8 h-8 bg-primary-600 rounded-lg flex items-center justify-center">
              <span class="text-white font-bold">A</span>
            </div>
            <h1
              v-if="!uiStore.sidebarCollapsed"
              class="text-lg font-bold text-gray-900 dark:text-white"
            >
              AutoXGBoost
            </h1>
          </div>
        </div>

        <!-- Navigation -->
        <nav class="flex-1 p-4 space-y-1 overflow-y-auto">
          <router-link
            v-for="item in navigation"
            :key="item.path"
            :to="item.path"
            custom
            v-slot="{ href, navigate, isActive, isExactActive }"
          >
            <a
              :href="href"
              @click="navigate"
              class="flex items-center px-3 py-2 text-sm font-medium rounded-lg transition-colors group"
              :class="[
                (item.path === '/' ? isExactActive : isActive)
                  ? 'bg-primary-50 text-primary-700 dark:bg-primary-900 dark:text-primary-200'
                  : 'text-gray-700 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-700',
              ]"
            >
            <component
              :is="item.icon"
              class="w-5 h-5 shrink-0"
              :class="[
                (item.path === '/' ? isExactActive : isActive)
                  ? 'text-primary-600 dark:text-primary-400'
                  : 'text-gray-400 group-hover:text-gray-600 dark:group-hover:text-gray-300',
              ]"
            />
            <span v-if="!uiStore.sidebarCollapsed" class="ml-3">{{ item.name }}</span>
            </a>
          </router-link>
        </nav>

        <!-- Footer -->
        <div class="p-4 border-t border-gray-200 dark:border-gray-700 space-y-2">
          <button
            @click="uiStore.toggleTheme"
            class="w-full flex items-center px-3 py-2 text-sm font-medium rounded-lg text-gray-700 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-700 transition-colors"
          >
            <component
              :is="uiStore.isDark ? SunIcon : MoonIcon"
              class="w-5 h-5 shrink-0"
            />
            <span v-if="!uiStore.sidebarCollapsed" class="ml-3">
              {{ uiStore.isDark ? 'Light' : 'Dark' }} Mode
            </span>
          </button>

          <button
            @click="uiStore.toggleSidebar"
            class="w-full flex items-center px-3 py-2 text-sm font-medium rounded-lg text-gray-700 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-700 transition-colors"
          >
            <component
              :is="uiStore.sidebarCollapsed ? ChevronRightIcon : ChevronLeftIcon"
              class="w-5 h-5 shrink-0"
            />
            <span v-if="!uiStore.sidebarCollapsed" class="ml-3">Collapse</span>
          </button>
        </div>
      </div>
    </aside>

    <!-- Main Content -->
    <main
      :class="[
        'flex-1 transition-all duration-300',
        uiStore.sidebarCollapsed ? 'ml-16' : 'ml-64',
      ]"
    >
      <!-- Top Bar -->
      <div class="h-16 bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700 flex items-center justify-between px-6">
        <h2 class="text-xl font-semibold text-gray-900 dark:text-white">
          {{ $route.meta.title || 'AutoXGBoost Studio' }}
        </h2>

        <div class="flex items-center space-x-4">
          <!-- Notifications would go here -->
          <span class="text-sm text-gray-500">v0.5.0</span>
        </div>
      </div>

      <!-- Page Content -->
      <div class="p-6">
        <router-view />
      </div>
    </main>

    <!-- Notifications -->
    <div class="fixed top-4 right-4 z-50 space-y-2">
      <TransitionGroup name="notification">
        <div
          v-for="notification in uiStore.notifications"
          :key="notification.id"
          :class="[
            'card p-4 shadow-lg max-w-sm dark:border-gray-700',
            {
              'border-l-4 border-green-500': notification.type === 'success',
              'border-l-4 border-red-500': notification.type === 'error',
              'border-l-4 border-yellow-500': notification.type === 'warning',
              'border-l-4 border-blue-500': notification.type === 'info',
            },
          ]"
        >
          <div class="flex items-start">
            <div class="flex-1">
              <h4 class="font-medium">{{ notification.title }}</h4>
              <p class="text-sm text-gray-600 dark:text-gray-400 mt-1">
                {{ notification.message }}
              </p>
            </div>
            <button
              @click="uiStore.removeNotification(notification.id)"
              class="ml-4 text-gray-400 hover:text-gray-600 dark:hover:text-gray-300"
            >
              <XMarkIcon class="w-5 h-5" />
            </button>
          </div>
        </div>
      </TransitionGroup>
    </div>

    <!-- Keyboard Shortcuts Modal -->
    <KeyboardShortcutsModal
      :show="showShortcutsModal"
      :shortcuts="shortcuts"
      @close="showShortcutsModal = false"
    />
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { useUIStore } from '@/stores/ui'
import { useGlobalShortcuts } from '@/composables/useKeyboardShortcuts'
import KeyboardShortcutsModal from '@/components/KeyboardShortcutsModal.vue'
import {
  HomeIcon,
  FolderIcon,
  PlayCircleIcon,
  BeakerIcon,
  CubeIcon,
  Cog6ToothIcon,
  SunIcon,
  MoonIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  XMarkIcon,
} from '@heroicons/vue/24/outline'

const uiStore = useUIStore()
const showShortcutsModal = ref(false)

const navigation = [
  { name: 'Dashboard', path: '/', icon: HomeIcon },
  { name: 'Datasets', path: '/datasets', icon: FolderIcon },
  { name: 'Training', path: '/training', icon: PlayCircleIcon },
  { name: 'Experiments', path: '/experiments', icon: BeakerIcon },
  { name: 'Models', path: '/models', icon: CubeIcon },
  { name: 'Settings', path: '/settings', icon: Cog6ToothIcon },
]

// Setup global keyboard shortcuts
const { shortcuts } = useGlobalShortcuts()

// Override the '?' shortcut to show modal
shortcuts.find((s) => s.key === '?')!.action = () => {
  showShortcutsModal.value = true
}
</script>

<style scoped>
.notification-enter-active,
.notification-leave-active {
  transition: all 0.3s ease;
}

.notification-enter-from {
  transform: translateX(100%);
  opacity: 0;
}

.notification-leave-to {
  transform: translateX(100%);
  opacity: 0;
}
</style>
