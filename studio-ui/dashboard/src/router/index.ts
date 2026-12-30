import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      name: 'dashboard',
      component: () => import('@/views/Dashboard.vue'),
      meta: { title: 'Dashboard' },
    },
    {
      path: '/datasets',
      name: 'datasets',
      component: () => import('@/views/Datasets.vue'),
      meta: { title: 'Datasets' },
    },
    {
      path: '/training',
      name: 'training',
      component: () => import('@/views/Training.vue'),
      meta: { title: 'Training' },
    },
    {
      path: '/experiments',
      name: 'experiments',
      component: () => import('@/views/Experiments.vue'),
      meta: { title: 'Experiments' },
    },
    {
      path: '/models',
      name: 'models',
      component: () => import('@/views/Models.vue'),
      meta: { title: 'Models' },
    },
    {
      path: '/settings',
      name: 'settings',
      component: () => import('@/views/Settings.vue'),
      meta: { title: 'Settings' },
    },
  ],
})

// vue-router 5 warns on next() in a guard (R0025): returning nothing lets the navigation go on.
router.beforeEach((to) => {
  document.title = `${to.meta.title} - AutoXGBoost Studio` || 'AutoXGBoost Studio'
})

export default router
