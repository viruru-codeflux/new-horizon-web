"use client";

import { useAuth } from "@/lib/auth";
import Link from "next/link";
import { 
  Camera, 
  Clock, 
  Calendar, 
  ChevronRight, 
  ShieldCheck, 
  AlertCircle,
  Activity,
  User,
  MapPin,
  TrendingUp
} from "lucide-react";
import { motion } from "framer-motion";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

export default function DashboardPage() {
  const { user, loading: isAuthLoading } = useAuth();

  const { data: history, isLoading: isHistoryLoading } = useQuery({
    queryKey: ['history-summary'],
    queryFn: () => api.getHistory(3),
  })

  const { data: appointments = [], isLoading: isAppsLoading } = useQuery({
    queryKey: ['appointments-summary'],
    queryFn: () => api.getMyAppointments(),
  })

  const isLoading = isAuthLoading || isHistoryLoading || isAppsLoading;

  return (
    <div className="p-4 md:p-8 lg:p-12 max-w-7xl mx-auto space-y-10">
      {/* Welcome Header */}
      <header className="flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div>
          <motion.h1 
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            className="text-3xl md:text-4xl font-display text-navy mb-2"
          >
            Welcome back, <span className="text-emerald-600">{user?.full_name?.split(' ')[0] || "Guest"}</span>
          </motion.h1>
          <p className="text-on-surface/60">
            Here's what's happening with your skin health today.
          </p>
        </div>
        <Link href="/analyze" className="btn-primary flex items-center gap-2 py-3 px-6 rounded-full shadow-lg shadow-emerald-500/20">
          <Camera size={20} />
          Start New Scan
        </Link>
      </header>

      {/* Stats Overview */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: "Total Scans", value: history?.total || 0, icon: Activity, color: "text-blue-500", bg: "bg-blue-50" },
          { label: "High Risk", value: history?.analyses?.filter(a => ['HIGH', 'URGENT'].includes(a.risk_level)).length || 0, icon: AlertCircle, color: "text-rose-500", bg: "bg-rose-50" },
          { label: "Appointments", value: appointments.length, icon: Calendar, color: "text-emerald-500", bg: "bg-emerald-50" },
          { label: "Health Score", value: "85%", icon: TrendingUp, color: "text-amber-500", bg: "bg-amber-50" },
        ].map((stat, i) => (
          <motion.div 
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="bg-white border border-outline-variant/30 rounded-2xl p-5 flex items-center gap-4 hover:border-emerald-500/30 transition-colors"
          >
            <div className={`${stat.bg} ${stat.color} p-3 rounded-xl`}>
              <stat.icon size={24} />
            </div>
            <div>
              <p className="text-sm text-on-surface/50">{stat.label}</p>
              <p className="text-2xl font-bold text-navy">{stat.value}</p>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="grid lg:grid-cols-3 gap-8">
        {/* Main Actions & History */}
        <div className="lg:col-span-2 space-y-8">
          {/* Quick Actions */}
          <section>
            <h2 className="text-lg font-bold text-navy mb-4 flex items-center gap-2">
              Quick Actions
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Link href="/history" className="group bg-white border border-outline-variant/30 p-6 rounded-2xl hover:border-blue-500/30 transition-all flex items-start gap-4">
                <div className="bg-blue-50 text-blue-600 p-3 rounded-xl group-hover:bg-blue-600 group-hover:text-white transition-colors">
                  <Clock size={24} />
                </div>
                <div>
                  <h3 className="font-bold text-navy mb-1">Analysis History</h3>
                  <p className="text-sm text-on-surface/60">Review your past scans and AI findings.</p>
                </div>
              </Link>
              <Link href="/appointments" className="group bg-white border border-outline-variant/30 p-6 rounded-2xl hover:border-emerald-500/30 transition-all flex items-start gap-4">
                <div className="bg-emerald-50 text-emerald-600 p-3 rounded-xl group-hover:bg-emerald-600 group-hover:text-white transition-colors">
                  <User size={24} />
                </div>
                <div>
                  <h3 className="font-bold text-navy mb-1">Book Specialist</h3>
                  <p className="text-sm text-on-surface/60">Schedule a consultation with a dermatologist.</p>
                </div>
              </Link>
            </div>
          </section>

          {/* Recent History Preview */}
          <section>
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-lg font-bold text-navy flex items-center gap-2">
                Recent Scans
              </h2>
              <Link href="/history" className="text-sm text-emerald-600 hover:underline flex items-center gap-1 font-medium">
                View All <ChevronRight size={16} />
              </Link>
            </div>
            <div className="bg-white border border-outline-variant/30 rounded-2xl overflow-hidden">
              {history?.analyses?.length ? (
                <div className="divide-y divide-outline-variant/30">
                  {history.analyses.map(item => (
                    <div key={item.analysis_id} className="p-4 flex items-center gap-4 hover:bg-zinc-50 transition-colors">
                      <div className="w-12 h-12 bg-zinc-100 rounded-lg overflow-hidden flex-shrink-0">
                        {item.image_url ? (
                          <img src={item.image_url} alt="Scan" className="w-full h-full object-cover" />
                        ) : (
                          <div className="w-full h-full flex items-center justify-center text-zinc-400"><Camera size={20} /></div>
                        )}
                      </div>
                      <div className="flex-1 min-w-0">
                        <p className="font-bold text-navy truncate">{item.top_prediction}</p>
                        <p className="text-xs text-on-surface/50">{new Date(item.timestamp).toLocaleDateString()}</p>
                      </div>
                      <div className={`px-2 py-1 rounded text-xs font-bold ${
                        ['HIGH', 'URGENT'].includes(item.risk_level) ? 'bg-rose-100 text-rose-700' : 
                        item.risk_level === 'MEDIUM' ? 'bg-amber-100 text-amber-700' : 'bg-emerald-100 text-emerald-700'
                      }`}>
                        {item.risk_level}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="p-12 text-center text-on-surface/40">
                  <Camera className="mx-auto mb-2 opacity-20" size={48} />
                  <p>No scans yet</p>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Sidebar info: Appointments & Tips */}
        <div className="space-y-8">
          <section>
            <h2 className="text-lg font-bold text-navy mb-4 flex items-center gap-2">
              Upcoming Appointments
            </h2>
            <div className="space-y-3">
              {appointments?.filter(a => a.status !== 'cancelled').slice(0, 2).map(app => (
                <div key={app.id} className="bg-white border border-outline-variant/30 p-4 rounded-2xl shadow-sm">
                  <div className="flex items-center gap-3 mb-3">
                    <div className="bg-emerald-100 text-emerald-700 p-2 rounded-lg">
                      <Calendar size={18} />
                    </div>
                    <div>
                      <p className="font-bold text-sm text-navy">{new Date(app.slot_time).toLocaleDateString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</p>
                      <p className="text-xs text-on-surface/50">Consultation</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-3 pt-3 border-t border-outline-variant/30 text-xs">
                    <User size={14} className="text-zinc-400" />
                    <Link href={`/appointments/${app.doctor_id}`} className="font-medium text-on-surface/70 hover:text-emerald-600 hover:underline">
                      {app.doctor_name || "Doctor"}
                    </Link>
                  </div>
                  <div className="flex items-center gap-3 mt-2 text-xs">
                    <MapPin size={14} className="text-zinc-400" />
                    <span className="text-on-surface/50 truncate">{app.clinic_address || "Clinic Address"}</span>
                  </div>
                </div>
              ))}
              {appointments.length === 0 && (
                <div className="bg-zinc-50 border border-dashed border-outline-variant/50 p-6 rounded-2xl text-center text-on-surface/40">
                  <p className="text-sm">No appointments scheduled</p>
                  <Link href="/appointments" className="text-xs text-emerald-600 font-bold hover:underline mt-2 inline-block">Book Now</Link>
                </div>
              )}
            </div>
          </section>

          {/* Daily Tip / Shield info */}
          <section className="bg-navy rounded-3xl p-6 text-white overflow-hidden relative group">
            <ShieldCheck className="absolute -bottom-4 -right-4 w-24 h-24 text-white/10 group-hover:scale-110 transition-transform" />
            <h3 className="font-bold text-lg mb-2 flex items-center gap-2 italic">
              Health Tip
            </h3>
            <p className="text-sm text-white/80 leading-relaxed">
              Early detection is key. Perform a self-exam once a month and monitor any changing moles or spots.
            </p>
          </section>
        </div>
      </div>
    </div>
  );
}
