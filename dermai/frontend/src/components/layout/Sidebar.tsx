'use client'
import { useEffect } from 'react'
import { usePathname } from 'next/navigation'
import Link from 'next/link'
import { motion } from 'framer-motion'
import { useAuth } from '@/lib/auth'

const NAV = [
  { href: '/dashboard', icon: '🏠', label: 'Dashboard' },
  { href: '/analyze', icon: '🔬', label: 'Analyze' },
  { href: '/history', icon: '📋', label: 'History' },
  { href: '/appointments', icon: '📅', label: 'Appointments' },
  { href: '/doctors', icon: '🩺', label: 'Find Doctors' },
]

export default function Sidebar() {
  const { user, loading, fetchUser, signOut } = useAuth()
  const pathname = usePathname()

  // Fetch user on mount if not already loaded
  useEffect(() => {
    if (!user) fetchUser()
  }, [])

  return (
    <aside className="fixed left-0 top-0 hidden lg:flex w-64 bg-[#1B2838] min-h-screen flex-col text-white z-40">
      {/* Logo */}
      <div className="p-6 border-b border-white/10">
        <Link href="/" className="flex items-center gap-1">
          <span className="text-xl font-serif font-bold">DermAI</span>
          <span className="text-[#006D77] font-bold">●</span>
        </Link>
      </div>

      {/* User info */}
      <div className="p-4 border-b border-white/10">
        {loading ? (
          <div className="h-10 flex items-center gap-3">
             <div className="w-8 h-8 rounded-full bg-white/10 animate-pulse" />
             <div className="h-4 w-24 bg-white/10 rounded animate-pulse" />
          </div>
        ) : (
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-full bg-[#006D77] flex items-center justify-center text-sm font-bold">
              {user?.full_name?.[0]?.toUpperCase() || '?'}
            </div>
            <div className="overflow-hidden">
              <p className="text-sm font-medium truncate">{user?.full_name || 'User'}</p>
              <p className="text-xs text-white/50 capitalize">{user?.role}</p>
            </div>
          </div>
        )}
      </div>

      {/* Nav links */}
      <nav className="flex-1 px-4 py-6 space-y-1">
        {NAV.map(({ href, icon, label }) => {
          const active = pathname === href || pathname.startsWith(href + '/')
          return (
            <Link key={href} href={href}
              className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all duration-200 relative
                         ${active ? 'bg-white/10 text-white font-medium' : 'text-white/60 hover:bg-white/5 hover:text-white'}`}
            >
              {active && (
                <motion.div
                  layoutId="patientActiveNav"
                  className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-7 bg-[#006D77] rounded-r-full"
                  transition={{ type: 'spring', stiffness: 300, damping: 30 }}
                />
              )}
              <span>{icon}</span>
              <span>{label}</span>
            </Link>
          )
        })}
      </nav>

      {/* Switch to Doctor View */}
      {user?.role === 'doctor' && (
        <div className="p-4 border-t border-white/10">
          <Link
            href="/doctor"
            className="flex items-center gap-3 px-3 py-2.5 w-full rounded-lg text-sm text-indigo-300
                       hover:bg-white/10 hover:text-indigo-200 transition-colors"
          >
            <span>🩺</span>
            <span>Doctor View</span>
          </Link>
        </div>
      )}

      {/* Sign out */}

      <div className="p-4 border-t border-white/10">
        <button onClick={signOut}
          className="flex items-center gap-3 px-3 py-2.5 w-full rounded-lg text-sm text-white/50
                     hover:bg-white/10 hover:text-white/80 transition-colors"
        >
          <span>🚪</span>
          <span>Sign Out</span>
        </button>
      </div>
    </aside>
  )
}
