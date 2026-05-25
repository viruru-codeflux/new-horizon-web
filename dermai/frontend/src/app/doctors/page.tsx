"use client";

import { motion } from "framer-motion";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import Link from "next/link";
import { Search, MapPin, Star, Calendar, Stethoscope, Award, HeartHandshake } from "lucide-react";
import { useState } from "react";

export default function DoctorsPage() {
  const [searchCity, setSearchCity] = useState("");
  const [searchSpecialty, setSearchSpecialty] = useState("");

  // Fetch doctors dynamically from backend
  const { data: doctors = [], isLoading, error } = useQuery({
    queryKey: ["doctors-list-public", searchCity, searchSpecialty],
    queryFn: () => api.getDoctors({ city: searchCity || undefined, specialization: searchSpecialty || undefined }),
  });

  return (
    <div className="min-h-screen bg-[#fcfbf9] dark:bg-[#0b1329] text-navy dark:text-slate-200">
      {/* Premium Header */}
      <div className="px-6 lg:px-16 py-10 bg-white dark:bg-[#0f172a] border-b border-outline-variant/20 dark:border-slate-800 shadow-sm relative overflow-hidden">
        <div className="absolute top-0 right-0 w-64 h-64 bg-teal-500/5 dark:bg-emerald-500/5 blur-3xl rounded-full" />
        <div className="relative max-w-5xl">
          <h1 className="text-3xl lg:text-4xl font-display font-bold text-navy dark:text-white flex items-center gap-2">
            <Stethoscope className="w-8 h-8 text-teal-600 dark:text-emerald-400" />
            Find a Dermatologist
          </h1>
          <p className="text-sm lg:text-base text-on-surface/60 dark:text-slate-400 mt-2 max-w-xl">
            Book consultations with verified, clinical-precision skin specialists and dermatologists near you.
          </p>
        </div>
      </div>

      <div className="px-6 lg:px-16 py-8 max-w-7xl mx-auto space-y-8">
        {/* Advanced Filters */}
        <div className="bg-white dark:bg-[#1e293b] p-5 rounded-2xl border border-outline-variant/30 dark:border-slate-700 shadow-sm max-w-5xl flex flex-col md:flex-row gap-4 items-center">
          <div className="relative flex-1 w-full">
            <MapPin className="absolute left-4 top-3.5 w-5 h-5 text-slate-400" />
            <input 
              type="text" 
              placeholder="Search by city (e.g. Mumbai, Delhi)..." 
              value={searchCity}
              onChange={(e) => setSearchCity(e.target.value)}
              className="w-full bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl pl-12 pr-4 py-3 outline-none focus:border-teal-500 dark:focus:border-emerald-500 text-sm transition-all"
            />
          </div>
          <div className="relative flex-1 w-full">
            <Search className="absolute left-4 top-3.5 w-5 h-5 text-slate-400" />
            <input 
              type="text" 
              placeholder="Search by specialty (e.g. Cosmetic)..." 
              value={searchSpecialty}
              onChange={(e) => setSearchSpecialty(e.target.value)}
              className="w-full bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl pl-12 pr-4 py-3 outline-none focus:border-teal-500 dark:focus:border-emerald-500 text-sm transition-all"
            />
          </div>
        </div>

        {/* Results */}
        {isLoading ? (
          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6 max-w-5xl">
            {[1, 2, 3].map((n) => (
              <div key={n} className="card bg-white dark:bg-[#0f172a] border border-outline-variant/20 p-6 rounded-2xl space-y-4 animate-pulse">
                <div className="flex gap-4">
                  <div className="w-12 h-12 rounded-full bg-slate-200 dark:bg-slate-800" />
                  <div className="space-y-2 flex-1">
                    <div className="h-4 bg-slate-200 dark:bg-slate-800 rounded w-2/3" />
                    <div className="h-3 bg-slate-200 dark:bg-slate-800 rounded w-1/2" />
                  </div>
                </div>
                <div className="h-20 bg-slate-100 dark:bg-slate-800/50 rounded-xl" />
                <div className="h-10 bg-slate-200 dark:bg-slate-800 rounded-xl w-full" />
              </div>
            ))}
          </div>
        ) : error ? (
          <div className="text-center py-12 max-w-2xl bg-rose-50 dark:bg-rose-950/20 border border-rose-100 dark:border-rose-900/50 rounded-2xl p-6">
            <p className="text-sm font-semibold text-rose-600 dark:text-rose-400">Failed to load specialists.</p>
            <p className="text-xs text-rose-500 mt-1">Please ensure the backend server is running and try again.</p>
          </div>
        ) : doctors.length > 0 ? (
          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6 max-w-5xl">
            {doctors.map((d, i) => (
              <motion.div 
                key={d.id} 
                initial={{ opacity: 0, y: 20 }} 
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.05 }}
                className="bg-white dark:bg-[#0f172a] border border-outline-variant/20 dark:border-slate-800 p-6 rounded-2xl hover:scale-[1.02] hover:shadow-lg dark:hover:shadow-emerald-950/10 transition-all duration-200 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center gap-3 mb-4">
                    {d.avatar_url ? (
                      <img 
                        src={d.avatar_url} 
                        alt={d.full_name} 
                        className="w-12 h-12 rounded-full object-cover border border-slate-100 dark:border-slate-800" 
                      />
                    ) : (
                      <div className="w-12 h-12 rounded-full bg-teal-50 dark:bg-emerald-950/30 flex items-center justify-center text-xl text-teal-600 dark:text-emerald-400 font-bold border border-teal-100 dark:border-emerald-900">
                        {d.full_name?.charAt(0) || "🩺"}
                      </div>
                    )}
                    <div>
                      <h3 className="font-bold text-navy dark:text-white text-base">{d.full_name}</h3>
                      <p className="text-xs text-teal-600 dark:text-emerald-400 font-medium flex items-center gap-1">
                        <Award className="w-3.5 h-3.5" />
                        {d.specialization}
                      </p>
                    </div>
                  </div>

                  <p className="text-xs text-on-surface/70 dark:text-slate-400 line-clamp-2 mb-4 bg-slate-50 dark:bg-slate-900 p-3 rounded-xl border border-slate-100 dark:border-slate-800 italic">
                    "{d.bio || "No biography provided."}"
                  </p>

                  <div className="space-y-2 text-xs border-t border-slate-100 dark:border-slate-800 pt-3">
                    <div className="flex justify-between">
                      <span className="text-on-surface/60 dark:text-slate-400">Clinic Name</span>
                      <span className="font-semibold text-navy dark:text-slate-200">{d.clinic_name || "N/A"}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-on-surface/60 dark:text-slate-400">Experience</span>
                      <span className="font-semibold text-navy dark:text-slate-200">{d.experience_years} Years</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-on-surface/60 dark:text-slate-400 flex items-center gap-1">
                        <MapPin className="w-3.5 h-3.5 text-zinc-400" />
                        Location
                      </span>
                      <span className="font-semibold text-teal-700 dark:text-emerald-400">{d.city}</span>
                    </div>
                  </div>
                </div>

                <div className="mt-5">
                  <Link href={`/appointments/${d.id}`} className="block">
                    <button className="w-full py-3 bg-teal-600 hover:bg-teal-500 dark:bg-emerald-600 dark:hover:bg-emerald-500 text-white rounded-xl text-xs font-bold transition-all shadow-md hover:shadow-teal-500/10">
                      Book Appointment
                    </button>
                  </Link>
                </div>
              </motion.div>
            ))}
          </div>
        ) : (
          <div className="text-center py-20 bg-white dark:bg-[#0f172a] rounded-3xl border border-outline-variant/30 dark:border-slate-800 border-dashed max-w-5xl">
            <HeartHandshake className="w-12 h-12 text-slate-300 dark:text-slate-700 mx-auto mb-4" />
            <h3 className="text-lg font-bold text-navy dark:text-white">No doctors found</h3>
            <p className="text-sm text-on-surface/50 dark:text-slate-400 mt-1 max-w-sm mx-auto">
              We couldn't find any verified specialists matching your criteria. Try adjusting your search.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
