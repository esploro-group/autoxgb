<template>
  <Teleport to="body">
    <div
      v-if="show"
      class="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4"
      @click.self="$emit('close')"
    >
      <div class="card p-6 max-w-2xl w-full">
        <div class="flex items-center justify-between mb-6">
          <h3 class="text-xl font-semibold">Keyboard Shortcuts</h3>
          <button @click="$emit('close')" class="text-gray-400 hover:text-gray-600">
            <XMarkIcon class="w-6 h-6" />
          </button>
        </div>

        <div class="space-y-6">
          <!-- Navigation -->
          <div>
            <h4 class="font-medium mb-3 text-gray-700 dark:text-gray-300">Navigation</h4>
            <div class="space-y-2">
              <div
                v-for="shortcut in navigationShortcuts"
                :key="shortcut.key"
                class="flex items-center justify-between p-2 hover:bg-gray-50 dark:hover:bg-gray-700 rounded-sm"
              >
                <span class="text-sm">{{ shortcut.description }}</span>
                <kbd class="kbd">{{ formatKey(shortcut) }}</kbd>
              </div>
            </div>
          </div>

          <!-- Actions -->
          <div>
            <h4 class="font-medium mb-3 text-gray-700 dark:text-gray-300">Actions</h4>
            <div class="space-y-2">
              <div
                v-for="shortcut in actionShortcuts"
                :key="shortcut.key"
                class="flex items-center justify-between p-2 hover:bg-gray-50 dark:hover:bg-gray-700 rounded-sm"
              >
                <span class="text-sm">{{ shortcut.description }}</span>
                <kbd class="kbd">{{ formatKey(shortcut) }}</kbd>
              </div>
            </div>
          </div>
        </div>

        <div class="mt-6 pt-6 border-t border-gray-200 dark:border-gray-700">
          <p class="text-sm text-gray-500 text-center">
            Press <kbd class="kbd">?</kbd> anytime to show this help
          </p>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { XMarkIcon } from '@heroicons/vue/24/outline'
import type { KeyboardShortcut } from '@/composables/useKeyboardShortcuts'

const props = defineProps<{
  show: boolean
  shortcuts: KeyboardShortcut[]
}>()

defineEmits(['close'])

const navigationShortcuts = computed(() =>
  props.shortcuts.filter((s) =>
    ['h', 'd', 't', 'e', 'm', 'c', ','].includes(s.key.toLowerCase())
  )
)

const actionShortcuts = computed(() =>
  props.shortcuts.filter((s) =>
    !['h', 'd', 't', 'e', 'm', 'c', ','].includes(s.key.toLowerCase())
  )
)

function formatKey(shortcut: KeyboardShortcut): string {
  const parts = []
  if (shortcut.ctrl || shortcut.meta) parts.push('⌘')
  if (shortcut.shift) parts.push('⇧')
  if (shortcut.alt) parts.push('⌥')
  parts.push(shortcut.key.toUpperCase())
  return parts.join(' + ')
}
</script>

<style scoped>
@reference "../style.css";

.kbd {
  @apply px-2 py-1 text-xs font-mono bg-gray-100 dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-sm;
}
</style>
