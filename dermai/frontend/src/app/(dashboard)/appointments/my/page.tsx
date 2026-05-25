'use client'

import { useEffect } from 'react'
import { useRouter } from 'next/navigation'

export default function MyAppointmentsRedirect() {
  const router = useRouter()

  useEffect(() => {
    router.replace('/appointments')
  }, [router])

  return (
    <div className="flex items-center justify-center min-h-[50vh] text-on-surface/50 font-semibold animate-pulse-soft">
      Redirecting to Appointments...
    </div>
  )
}
