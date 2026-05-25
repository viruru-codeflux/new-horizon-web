'use client'

import React, { useState, useEffect } from 'react'
import { useParams, useRouter } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { ArrowLeft, MapPin, Star, Calendar, CheckCircle, Navigation, ShieldCheck, User } from 'lucide-react'
import Link from 'next/link'
import { api } from '@/lib/api'
import { useQuery, useMutation } from '@tanstack/react-query'

type DoctorDetails = {
  id: string
  specialization: string
  clinic_name: string
  clinic_address: string
  city: string
  experience_years: number
  rating: number
  is_verified: boolean
  bio: string
  available_slots: string[]
  full_name: string
  avatar_url: string
}

export default function DoctorProfilePage() {
  const params = useParams()
  const router = useRouter()
  const doctorId = params.doctorId as string

  const [selectedSlot, setSelectedSlot] = useState<string | null>(null)
  const [notes, setNotes] = useState('')
  const [bookingStatus, setBookingStatus] = useState<'idle' | 'booking' | 'success'>('idle')

  const { data: doctor, isLoading } = useQuery({
    queryKey: ['doctor', doctorId],
    queryFn: () => api.getDoctor(doctorId),
    enabled: !!doctorId
  })

  const bookMutation = useMutation({
    mutationFn: (data: { doctor_id: string; slot_time: string; notes?: string }) => 
      api.bookAppointment(data),
    onSuccess: () => {
      setBookingStatus('success')
      setTimeout(() => router.push('/appointments/my'), 3000)
    },
    onError: () => {
      setBookingStatus('idle')
      alert('Failed to book appointment. Please try again.')
    }
  })

  const handleBook = () => {
    if (!selectedSlot) return
    setBookingStatus('booking')
    bookMutation.mutate({ doctor_id: doctorId, slot_time: selectedSlot, notes })
  }

  if (isLoading) {
    return (
      <div className="max-w-4xl mx-auto p-4 sm:p-6 lg:p-8 space-y-8 animate-pulse">
        <div className="h-8 bg-zinc-900 rounded w-24" />
        <div className="flex gap-8 items-start">
          <div className="w-48 h-48 rounded-2xl bg-zinc-900" />
          <div className="flex-1 space-y-4">
            <div className="h-10 bg-zinc-900 rounded w-1/2" />
            <div className="h-6 bg-zinc-900 rounded w-1/3" />
            <div className="h-24 bg-zinc-900 rounded w-full" />
          </div>
        </div>
      </div>
    )
  }

  if (!doctor) {
    return (
      <div className="max-w-4xl mx-auto py-20 text-center">
        <h2 className="text-2xl font-bold text-zinc-300">Doctor not found</h2>
        <Link href="/appointments" className="mt-4 text-teal-400 hover:text-teal-300">Return to search</Link>
      </div>
    )
  }

  const { available_slots } = doctor

  // Group slots by Date for better UI
  const groupedSlots = React.useMemo(() => {
    const groups: Record<string, string[]> = {}
    // Extract array of strings from available_slots which could be Record or Array
    let slotsArray: string[] = []
    if (Array.isArray(available_slots)) {
      slotsArray = available_slots
    } else if (available_slots && typeof available_slots === 'object') {
      slotsArray = Object.values(available_slots).flat() as string[]
    }
    
    // Sort chronologically first
    const sorted = [...slotsArray].sort()
    for (const slot of sorted) {
      const date = new Date(slot)
      // Format as "Fri, Apr 12"
      const dateKey = date.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' })
      if (!groups[dateKey]) groups[dateKey] = []
      groups[dateKey].push(slot)
    }
    return groups
  }, [available_slots])

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 lg:p-8 space-y-8 pb-32">
      <Link href="/appointments" className="inline-flex items-center text-sm text-zinc-400 hover:text-white transition-colors duration-200">
        <ArrowLeft className="w-4 h-4 mr-2" /> Back to Search
      </Link>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        
        {/* Left Column: Doctor Info */}
        <div className="lg:col-span-1 space-y-6">
          <motion.div 
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
            className="bg-zinc-900/50 rounded-3xl p-6 border border-white/5 text-center relative overflow-hidden"
          >
            <div className="absolute top-0 left-0 w-full h-32 bg-gradient-to-br from-teal-500/20 to-indigo-500/10 blur-3xl opacity-50" />
            
            <div className="relative inline-block mb-4">
              {doctor.avatar_url ? (
                <img src={doctor.avatar_url} alt={doctor.full_name} className="w-32 h-32 mx-auto rounded-full object-cover border-4 border-zinc-900 shadow-2xl" />
              ) : (
                <div className="w-32 h-32 mx-auto rounded-full bg-zinc-800 flex items-center justify-center border-4 border-zinc-900 shadow-2xl">
                   <User className="w-12 h-12 text-zinc-500" />
                </div>
              )}
              {doctor.is_verified && (
                <div className="absolute bottom-1 right-1 bg-teal-500 w-8 h-8 rounded-full flex items-center justify-center border-4 border-zinc-900 shadow-lg text-zinc-900" title="Verified Professional">
                   <ShieldCheck className="w-4 h-4" />
                </div>
              )}
            </div>
            
            <h1 className="text-2xl font-bold text-white relative">{doctor.full_name || 'Dr. Unknown'}</h1>
            <p className="text-teal-400 font-medium relative">{doctor.specialization}</p>
            
            <div className="flex items-center justify-center gap-4 mt-6 text-sm relative">
               <div className="flex items-center gap-1.5 text-zinc-300">
                 <Star className="w-5 h-5 text-yellow-500 fill-yellow-500/20" />
                 <span className="font-semibold text-lg">{doctor.rating}</span>
               </div>
               <div className="w-1 h-1 rounded-full bg-zinc-700" />
               <div className="text-zinc-400">
                 <span className="font-medium text-white">{doctor.experience_years}</span> Years Exp
               </div>
            </div>
          </motion.div>

          <motion.div 
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
            className="bg-zinc-900/50 rounded-3xl p-6 border border-white/5 space-y-4"
          >
            <h3 className="font-semibold text-white flex items-center gap-2">
              <Navigation className="w-4 h-4 text-teal-400" /> Contact Info
            </h3>
            <div className="space-y-3 text-sm text-zinc-400">
              <div>
                <p className="text-zinc-500 mb-1">Clinic Name</p>
                <p className="text-zinc-200">{doctor.clinic_name}</p>
              </div>
              <div className="flex items-start gap-2">
                <MapPin className="w-4 h-4 text-zinc-500 shrink-0 mt-0.5" />
                <p>{doctor.clinic_address}</p>
              </div>
            </div>
          </motion.div>
        </div>

        {/* Right Column: Bio & Booking */}
        <div className="lg:col-span-2 space-y-8">
          
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-4">
            <h2 className="text-xl font-bold text-white">About the Doctor</h2>
            <p className="text-zinc-300 leading-relaxed bg-zinc-900/30 p-5 rounded-2xl border border-white/5">
              {doctor.bio || 'This doctor has not provided a biography yet.'}
            </p>
          </motion.div>

          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.2 }}>
            <h2 className="text-xl font-bold text-white flex items-center gap-2 mb-6">
              <Calendar className="w-5 h-5 text-teal-400" /> Check Availability & Book
            </h2>
            
            {Object.keys(groupedSlots).length === 0 ? (
              <div className="bg-zinc-900/50 rounded-2xl p-8 text-center border border-white/5">
                <Calendar className="w-10 h-10 text-zinc-600 mx-auto mb-3" />
                <p className="text-zinc-400">No available slots at the moment.</p>
                <p className="text-sm text-zinc-500 mt-1">Please check back later.</p>
              </div>
            ) : (
              <div className="space-y-6">
                {Object.entries(groupedSlots).map(([dateLabel, slots]) => (
                  <div key={dateLabel} className="space-y-3">
                    <h3 className="text-sm font-semibold text-zinc-400 uppercase tracking-wider">{dateLabel}</h3>
                    <div className="flex flex-wrap gap-3">
                      {slots.map(slot => {
                        const dateObj = new Date(slot)
                        const timeString = dateObj.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })
                        const isSelected = selectedSlot === slot
                        
                        return (
                          <button
                            key={slot}
                            onClick={() => setSelectedSlot(slot)}
                            className={`px-4 py-2 rounded-xl text-sm font-medium transition-all duration-200 ${
                              isSelected 
                                ? 'bg-teal-500 text-zinc-950 shadow-[0_0_20px_rgba(20,184,166,0.3)] ring-2 ring-teal-400 ring-offset-2 ring-offset-zinc-950' 
                                : 'bg-zinc-800/80 text-zinc-300 hover:bg-zinc-700 hover:text-white border border-white/5'
                            }`}
                          >
                            {timeString}
                          </button>
                        )
                      })}
                    </div>
                  </div>
                ))}

                <AnimatePresence>
                  {selectedSlot && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      className="overflow-hidden"
                    >
                      <div className="mt-8 pt-8 border-t border-white/10 space-y-4">
                        <label className="block">
                          <span className="text-zinc-300 font-medium mb-2 block">Notes to the doctor (optional)</span>
                          <textarea 
                            className="w-full bg-zinc-900 border border-white/10 rounded-xl p-4 text-zinc-200 focus:outline-none focus:ring-2 focus:ring-teal-500/50 resize-none h-24"
                            placeholder="What issues are you experiencing?"
                            value={notes}
                            onChange={(e) => setNotes(e.target.value)}
                          />
                        </label>
                        
                        <button
                          onClick={handleBook}
                          disabled={bookingStatus !== 'idle'}
                          className="w-full py-4 rounded-xl bg-gradient-to-r from-teal-500 to-emerald-500 text-zinc-950 font-bold shadow-[0_0_30px_rgba(20,184,166,0.2)] hover:shadow-[0_0_40px_rgba(20,184,166,0.4)] transition-all disabled:opacity-50 disabled:cursor-not-allowed text-lg"
                        >
                          {bookingStatus === 'booking' ? 'Confirming...' : 
                           bookingStatus === 'success' ? 'Appointment Confirmed!' : 
                           `Confirm Booking for ${new Date(selectedSlot).toLocaleTimeString([], {hour:'numeric', minute:'2-digit'})}`}
                        </button>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            )}
            
          </motion.div>
        </div>
      </div>

      {/* Success Modal Overlay */}
      <AnimatePresence>
        {bookingStatus === 'success' && (
          <motion.div 
            initial={{ opacity: 0 }} animate={{ opacity: 1 }}
            className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-zinc-950/80 backdrop-blur-sm"
          >
            <motion.div 
              initial={{ scale: 0.9, y: 20 }} animate={{ scale: 1, y: 0 }}
              className="bg-zinc-900 border border-white/10 p-8 rounded-3xl max-w-sm w-full text-center space-y-4 shadow-2xl"
            >
              <div className="w-20 h-20 bg-teal-500/20 rounded-full flex items-center justify-center mx-auto mb-6">
                <CheckCircle className="w-10 h-10 text-teal-400" />
              </div>
              <h3 className="text-2xl font-bold text-white">Booking Confirmed!</h3>
              <p className="text-zinc-400">
                Your appointment with {doctor.full_name} is set for {new Date(selectedSlot!).toLocaleString()}.
              </p>
              <div className="pt-4">
                <div className="w-6 h-6 rounded-full border-2 border-teal-500 border-t-transparent animate-spin mx-auto" />
                <p className="text-xs text-zinc-500 mt-3">Redirecting to your appointments...</p>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
