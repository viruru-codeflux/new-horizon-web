'use client'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { api, type User } from './api'

interface AuthStore {
  user: User | null
  loading: boolean
  isAuthenticated: boolean
  _hasHydrated: boolean
  setUser: (user: User | null) => void
  setLoading: (loading: boolean) => void
  fetchUser: () => Promise<void>
  signOut: () => Promise<void>
}

export const useAuthStore = create<AuthStore>()(
  persist(
    (set, get) => ({
      user: null,
      loading: true,
      isAuthenticated: false,
      _hasHydrated: false,

      setUser: (user) => set({ user, isAuthenticated: !!user }),
      setLoading: (loading) => set({ loading }),

      fetchUser: async () => {
        set({ loading: true })
        try {
          const user = await api.me()
          set({ user, isAuthenticated: true, loading: false, _hasHydrated: true })
        } catch {
          set({ user: null, isAuthenticated: false, loading: false, _hasHydrated: true })
        }
      },

      signOut: async () => {
        try { await api.logout() } catch {}
        set({ user: null, isAuthenticated: false, loading: false })
        if (typeof window !== 'undefined') {
          // Clear the persisted zustand store so stale auth doesn't cause redirect loops
          localStorage.removeItem('dermai-auth')
          window.location.href = '/'
        }
      },
    }),
    {
      name: 'dermai-auth',
      // Only persist user, not loading/_hasHydrated state
      partialize: (state) => ({ user: state.user, isAuthenticated: state.isAuthenticated }),
    }
  )
)

// ── Hook for components ────────────────────────────────────────────────────
export function useAuth() {
  const { user, loading, isAuthenticated, _hasHydrated, fetchUser, signOut } = useAuthStore()
  return { user, loading, isAuthenticated, _hasHydrated, fetchUser, signOut }
}
