'use client'

import React, { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Calendar, Clock, MapPin, Search, User, XCircle, CheckCircle, Activity, ChevronRight, AlertCircle, Plus } from 'lucide-react'
import Link from 'next/link'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api, Doctor, Appointment } from '@/lib/api'

export default function AppointmentsPage() {
  const queryClient = useQueryClient()
  
  // State for active tabs ('upcoming' vs 'past')
  const [activeTab, setActiveTab] = useState<'upcoming' | 'past'>('upcoming')
  
  // State for Book Appointment Modal
  const [isBookModalOpen, setIsBookModalOpen] = useState(false)
  const [selectedDoctorId, setSelectedDoctorId] = useState('')
  const [selectedSlot, setSelectedSlot] = useState('')
  const [notes, setNotes] = useState('')
  const [bookingError, setBookingError] = useState('')

  // 1. Fetch user's appointments
  const { data: appointments = [], isLoading: isApptsLoading } = useQuery({
    queryKey: ['appointments-my'],
    queryFn: () => api.getMyAppointments(),
  })

  // 2. Fetch verified doctors list (for booking form)
  const { data: doctors = [], isLoading: isDoctorsLoading } = useQuery({
    queryKey: ['doctors-list'],
    queryFn: () => api.getDoctors({}),
    enabled: isBookModalOpen,
  })

  // 3. Cancel Appointment Mutation
  const cancelMutation = useMutation({
    mutationFn: (id: string) => api.cancelAppointment(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['appointments-my'] })
    }
  })

  // 4. Book Appointment Mutation
  const bookMutation = useMutation({
    mutationFn: (data: { doctor_id: string; slot_time: string; notes?: string }) => 
      api.bookAppointment(data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['appointments-my'] })
      setIsBookModalOpen(false)
      setSelectedDoctorId('')
      setSelectedSlot('')
      setNotes('')
      setBookingError('')
    },
    onError: (err: any) => {
      setBookingError(err.message || 'Failed to book appointment. Please try again.')
    }
  })

  const handleCancel = async (id: string) => {
    if (!confirm('Are you sure you want to cancel this appointment?')) return
    
    try {
      await cancelMutation.mutateAsync(id)
    } catch (err) {
      console.error('Failed to cancel', err)
      alert("Failed to cancel appointment")
    }
  }

  const handleBookSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedDoctorId) {
      setBookingError('Please select a doctor.')
      return
    }
    if (!selectedSlot) {
      setBookingError('Please select an available slot.')
      return
    }
    setBookingError('')
    bookMutation.mutate({
      doctor_id: selectedDoctorId,
      slot_time: selectedSlot,
      notes: notes
    })
  }

  const now = new Date()
  
  // Upcoming are appointments in the future AND not cancelled
  const upcoming = appointments.filter(a => {
    const slot = new Date(a.slot_time)
    return slot >= now && a.status !== 'cancelled'
  })
  
  // Past are appointments in the past OR cancelled OR completed
  const past = appointments.filter(a => {
    const slot = new Date(a.slot_time)
    return slot < now || a.status === 'cancelled' || a.status === 'completed'
  })

  const displayedList = activeTab === 'upcoming' ? upcoming : past

  const selectedDoctor = doctors.find(d => d.id === selectedDoctorId)
  
  // Available slots for selected doctor
  const availableSlots: string[] = React.useMemo(() => {
    if (!selectedDoctor) return []
    const slots = selectedDoctor.available_slots
    if (Array.isArray(slots)) {
      return slots
    } else if (slots && typeof slots === 'object') {
      return Object.values(slots).flat() as string[]
    }
    return []
  }, [selectedDoctor])

  const getStatusBadge = (status: string) => {
    switch(status) {
      case 'pending':
        return (
          <span className="badge badge-risk-medium border border-yellow-500/20 text-xs font-semibold">
            Pending
          </span>
        )
      case 'confirmed':
        return (
          <span className="badge badge-risk-low border border-teal-500/20 text-xs font-semibold">
            Confirmed
          </span>
        )
      case 'cancelled':
        return (
          <span className="badge badge-risk-urgent border border-red-500/20 text-xs font-semibold">
            Cancelled
          </span>
        )
      case 'completed':
        return (
          <span className="px-3 py-1 bg-zinc-200 text-zinc-600 rounded-full text-xs font-semibold border border-zinc-300">
            Completed
          </span>
        )
      default:
        return null
    }
  }

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 lg:p-8 space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-3xl font-display text-navy">
            Medical Consultations
          </h1>
          <p className="text-sm text-on-surface/60">View, manage, and book appointments with verified dermatologists.</p>
        </div>
        
        <button 
          onClick={() => setIsBookModalOpen(true)}
          className="btn-primary flex items-center justify-center gap-2 self-start sm:self-auto"
        >
          <Plus className="w-5 h-5" /> Book New Appointment
        </button>
      </div>

      {/* Tabs */}
      <div className="flex p-1 bg-surface-container rounded-2xl w-fit border border-outline-variant/30">
        <button 
          onClick={() => setActiveTab('upcoming')}
          className={`px-6 py-2.5 rounded-xl font-semibold text-sm transition-all duration-300 ${activeTab === 'upcoming' ? 'bg-navy text-white shadow-card' : 'text-on-surface/60 hover:text-navy'}`}
        >
          Upcoming ({upcoming.length})
        </button>
        <button 
          onClick={() => setActiveTab('past')}
          className={`px-6 py-2.5 rounded-xl font-semibold text-sm transition-all duration-300 ${activeTab === 'past' ? 'bg-navy text-white shadow-card' : 'text-on-surface/60 hover:text-navy'}`}
        >
          Past / Cancelled
        </button>
      </div>

      {/* Appointments List */}
      <div className="space-y-4">
        <AnimatePresence mode="popLayout">
          {isApptsLoading ? (
            <div className="text-center py-20 text-on-surface/50 animate-pulse-soft font-semibold">
              Loading your appointments...
            </div>
          ) : displayedList.length > 0 ? (
            displayedList.map(item => {
              const date = new Date(item.slot_time)
              return (
                <motion.div
                  key={item.id}
                  layout
                  initial={{ opacity: 0, y: 12 }} 
                  animate={{ opacity: 1, y: 0 }} 
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="card bg-white border border-outline-variant/20 rounded-2xl p-6 flex flex-col md:flex-row gap-6 md:items-center hover:border-teal/30 hover:shadow-ambient transition-all duration-200"
                >
                  {/* Date Block */}
                  <div className="bg-surface-container-low rounded-2xl p-4 md:w-32 text-center shrink-0 border border-outline-variant/20 flex flex-row md:flex-col items-center md:justify-center justify-between gap-2 md:gap-0">
                    <p className="text-xs font-bold text-teal uppercase tracking-wider">{date.toLocaleDateString(undefined, {month: 'short'})}</p>
                    <p className="text-3xl font-bold text-navy my-1">{date.getDate()}</p>
                    <p className="text-xs font-medium text-on-surface/50">{date.toLocaleDateString(undefined, {weekday: 'short'})}</p>
                  </div>

                  {/* Details */}
                  <div className="flex-1 space-y-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <h3 className="text-xl font-semibold text-navy">{item.doctor_name || item.patient_name || 'Dermatologist'}</h3>
                      {getStatusBadge(item.status)}
                    </div>
                    
                    <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm text-on-surface/60">
                      <div className="flex items-center gap-1.5">
                        <Clock className="w-4 h-4 text-teal" /> 
                        {date.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}
                      </div>
                      <div className="flex items-center gap-1.5">
                        <MapPin className="w-4 h-4 text-teal" /> 
                        <span className="truncate max-w-xs">{item.clinic_address || 'Online Consultation'}</span>
                      </div>
                    </div>

                    {item.notes && (
                      <div className="bg-surface-container-low p-3.5 rounded-xl border border-outline-variant/10 text-sm text-on-surface/80 italic">
                        <span className="font-semibold not-italic text-navy/70 block mb-0.5 text-xs">Reason for consultation:</span>
                        "{item.notes}"
                      </div>
                    )}
                  </div>

                  {/* Actions */}
                  <div className="flex flex-row md:flex-col gap-3 shrink-0 self-start md:self-center w-full md:w-auto mt-4 md:mt-0">
                    {activeTab === 'upcoming' && item.status !== 'cancelled' && (
                      <button 
                        onClick={() => handleCancel(item.id)}
                        disabled={cancelMutation.isPending}
                        className="flex-1 md:flex-none flex items-center justify-center py-2.5 px-5 rounded-xl bg-red-500/10 text-red-600 hover:bg-red-500 hover:text-white border border-red-500/20 hover:border-transparent transition-all font-semibold text-sm disabled:opacity-50"
                      >
                        Cancel
                      </button>
                    )}
                    <Link href="/dashboard" className="flex-1 md:flex-none">
                      <button className="w-full flex items-center justify-center gap-2 py-2.5 px-5 rounded-xl bg-teal/10 text-teal hover:bg-teal hover:text-white border border-teal/20 hover:border-transparent transition-all font-semibold text-sm">
                        View Analysis <ChevronRight className="w-4 h-4" />
                      </button>
                    </Link>
                  </div>
                </motion.div>
              )
            })
          ) : (
            <motion.div 
              initial={{ opacity: 0 }} 
              animate={{ opacity: 1 }}
              className="py-20 flex flex-col items-center justify-center text-center space-y-4 bg-white/50 rounded-3xl border border-outline-variant/30 border-dashed"
            >
              <div className="w-16 h-16 rounded-full bg-surface-container flex items-center justify-center mb-2">
                <Calendar className="w-8 h-8 text-on-surface/40" />
              </div>
              <h3 className="text-xl font-semibold text-navy">No {activeTab} appointments</h3>
              <p className="text-sm text-on-surface/50 max-w-xs">You don't have any {activeTab} consultations scheduled at the moment.</p>
              
              {activeTab === 'upcoming' && (
                <button 
                  onClick={() => setIsBookModalOpen(true)}
                  className="mt-4 px-6 py-2.5 rounded-xl bg-teal/10 border border-teal/20 text-teal hover:bg-teal hover:text-white transition-colors text-sm font-semibold"
                >
                  Schedule an Appointment
                </button>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Book Appointment Modal */}
      <AnimatePresence>
        {isBookModalOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-navy/60 backdrop-blur-sm">
            <motion.div 
              initial={{ opacity: 0, scale: 0.95, y: 20 }} 
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white border border-outline-variant/20 p-6 sm:p-8 rounded-3xl max-w-lg w-full shadow-2xl relative overflow-hidden flex flex-col max-h-[90vh]"
            >
              <h2 className="text-2xl font-bold text-navy mb-4">Book New Appointment</h2>
              
              <form onSubmit={handleBookSubmit} className="space-y-5 overflow-y-auto pr-1 flex-1">
                {bookingError && (
                  <div className="bg-red-50 text-red-600 text-sm p-3.5 rounded-xl flex items-start gap-2 border border-red-100">
                    <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                    <span>{bookingError}</span>
                  </div>
                )}

                {/* Doctor Selection */}
                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-navy">Select Dermatologist</label>
                  {isDoctorsLoading ? (
                    <div className="h-11 bg-surface-container rounded-lg animate-pulse" />
                  ) : (
                    <select
                      className="input-field border-2 border-outline-variant/30 text-sm focus:border-teal"
                      value={selectedDoctorId}
                      onChange={(e) => {
                        setSelectedDoctorId(e.target.value)
                        setSelectedSlot('')
                      }}
                      required
                    >
                      <option value="">-- Select a doctor --</option>
                      {doctors.map(doc => (
                        <option key={doc.id} value={doc.id}>
                          {doc.full_name} ({doc.specialization} - {doc.city})
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                {/* Slot Selection */}
                {selectedDoctorId && (
                  <div className="space-y-3">
                    <label className="block text-sm font-semibold text-navy">Available Slots</label>
                    {availableSlots.length === 0 ? (
                      <p className="text-sm text-zinc-500 bg-surface-container-low p-4 rounded-xl text-center border border-outline-variant/10">
                        No available slots for this doctor.
                      </p>
                    ) : (
                      <div className="grid grid-cols-2 gap-2 max-h-48 overflow-y-auto p-1">
                        {availableSlots.map(slot => {
                          const sDate = new Date(slot)
                          const isSelected = selectedSlot === slot
                          return (
                            <button
                              key={slot}
                              type="button"
                              onClick={() => setSelectedSlot(slot)}
                              className={`p-3 rounded-xl text-xs font-semibold transition-all border text-left flex flex-col justify-center gap-1 ${
                                isSelected 
                                  ? 'bg-teal text-white border-transparent shadow-md' 
                                  : 'bg-surface-container-low text-navy border-outline-variant/30 hover:border-teal'
                              }`}
                            >
                              <span className={isSelected ? 'text-white/80' : 'text-on-surface/60'}>
                                {sDate.toLocaleDateString(undefined, {month: 'short', day: 'numeric', weekday: 'short'})}
                              </span>
                              <span className="text-sm">
                                {sDate.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}
                              </span>
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )}

                {/* Reason for Appointment */}
                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-navy">Reason for Visit</label>
                  <textarea
                    className="input-field border-2 border-outline-variant/30 text-sm focus:border-teal h-24 resize-none"
                    placeholder="Briefly describe the symptoms or reason for your consultation..."
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    required
                  />
                </div>

                {/* Action buttons */}
                <div className="flex gap-3 pt-4 border-t border-outline-variant/10">
                  <button
                    type="button"
                    onClick={() => {
                      setIsBookModalOpen(false)
                      setSelectedDoctorId('')
                      setSelectedSlot('')
                      setNotes('')
                      setBookingError('')
                    }}
                    className="flex-1 py-3 rounded-xl bg-surface-container text-navy hover:bg-surface-container-high transition-colors font-semibold text-sm"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={bookMutation.isPending || !selectedDoctorId || !selectedSlot}
                    className="flex-1 py-3 rounded-xl bg-teal text-white hover:bg-teal-light disabled:opacity-50 transition-colors font-semibold text-sm"
                  >
                    {bookMutation.isPending ? 'Booking...' : 'Book Appointment'}
                  </button>
                </div>
              </form>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  )
}
