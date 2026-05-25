"use client";
import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { API } from "@/lib/api";

interface Patient {
  id: string;
  full_name: string | null;
  phone: string | null;
  avatar_url: string | null;
  total_appointments: number;
  last_appointment: string;
  statuses: string[];
}

interface Analysis {
  id: string;
  diagnosis: string;
  confidence: number;
  image_url: string;
  created_at: string;
}

export default function PatientsPage() {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [analyses, setAnalyses] = useState<Analysis[]>([]);
  const [loadingAnalyses, setLoadingAnalyses] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const res = await API.get("/api/v1/doctor/patients");
        if (res.ok) setPatients(await res.json());
      } catch {
        console.error("Failed to load patients");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const filtered = patients.filter(
    (p) =>
      p.full_name?.toLowerCase().includes(search.toLowerCase()) ||
      p.phone?.includes(search)
  );

  const handleExpand = async (patientId: string) => {
    if (expandedId === patientId) {
      setExpandedId(null);
      return;
    }
    setExpandedId(patientId);
    setLoadingAnalyses(true);
    try {
      const res = await API.get(
        `/api/v1/doctor/patients/${patientId}/analyses`
      );
      if (res.ok) setAnalyses(await res.json());
      else setAnalyses([]);
    } catch {
      setAnalyses([]);
    } finally {
      setLoadingAnalyses(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-navy flex items-center justify-center">
        <div className="w-10 h-10 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-navy p-6 lg:p-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="mb-6"
      >
        <h1 className="text-3xl font-display font-bold text-white">
          My Patients
        </h1>
        <p className="text-white/50 mt-1">
          {patients.length} patient{patients.length !== 1 ? "s" : ""} with
          appointments
        </p>
      </motion.div>

      {/* Search */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="mb-6"
      >
        <input
          type="text"
          placeholder="Search by name or phone…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="w-full max-w-md px-4 py-3 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 transition-colors"
        />
      </motion.div>

      {/* Patient List */}
      <div className="space-y-3">
        <AnimatePresence>
          {filtered.map((patient, i) => (
            <motion.div
              key={patient.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ delay: i * 0.05 }}
              className="rounded-2xl bg-white/[0.04] border border-white/10 overflow-hidden"
            >
              {/* Patient Row */}
              <button
                onClick={() => handleExpand(patient.id)}
                className="w-full flex items-center justify-between p-5 text-left hover:bg-white/[0.02] transition-colors"
              >
                <div className="flex items-center gap-4">
                  <div className="w-10 h-10 rounded-full bg-indigo-500/20 flex items-center justify-center text-lg">
                    {patient.avatar_url ? (
                      <img
                        src={patient.avatar_url}
                        alt=""
                        className="w-full h-full rounded-full object-cover"
                      />
                    ) : (
                      "👤"
                    )}
                  </div>
                  <div>
                    <p className="text-white font-medium">
                      {patient.full_name || "Unknown"}
                    </p>
                    <p className="text-white/40 text-sm">
                      {patient.phone || "No phone"}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-4">
                  <div className="text-right hidden sm:block">
                    <p className="text-white/40 text-xs">Appointments</p>
                    <p className="text-white font-semibold">
                      {patient.total_appointments}
                    </p>
                  </div>
                  <div className="text-right hidden sm:block">
                    <p className="text-white/40 text-xs">Last Visit</p>
                    <p className="text-white/70 text-sm">
                      {new Date(patient.last_appointment).toLocaleDateString(
                        "en-US",
                        { month: "short", day: "numeric" }
                      )}
                    </p>
                  </div>
                  <motion.svg
                    animate={{
                      rotate: expandedId === patient.id ? 180 : 0,
                    }}
                    className="w-5 h-5 text-white/30"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                    strokeWidth={2}
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M19 9l-7 7-7-7"
                    />
                  </motion.svg>
                </div>
              </button>

              {/* Expanded Analyses */}
              <AnimatePresence>
                {expandedId === patient.id && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.25 }}
                    className="border-t border-white/5 overflow-hidden"
                  >
                    <div className="p-5 bg-white/[0.02]">
                      <h3 className="text-sm font-semibold text-indigo-300 mb-3">
                        Analysis History
                      </h3>
                      {loadingAnalyses ? (
                        <div className="flex justify-center py-4">
                          <div className="w-6 h-6 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
                        </div>
                      ) : analyses.length === 0 ? (
                        <p className="text-white/30 text-sm py-4 text-center">
                          No analyses recorded
                        </p>
                      ) : (
                        <div className="grid gap-2">
                          {analyses.map((a) => (
                            <div
                              key={a.id}
                              className="flex items-center gap-4 p-3 rounded-lg bg-white/[0.03] border border-white/5"
                            >
                              <div className="w-10 h-10 rounded bg-indigo-500/10 flex items-center justify-center text-lg">
                                🔬
                              </div>
                              <div className="flex-1">
                                <p className="text-white/80 text-sm font-medium">
                                  {a.diagnosis || "Pending"}
                                </p>
                                <p className="text-white/40 text-xs">
                                  {new Date(a.created_at).toLocaleDateString()}
                                </p>
                              </div>
                              {a.confidence != null && (
                                <span className="px-2 py-1 rounded text-xs font-semibold bg-teal-500/20 text-teal-400">
                                  {a.confidence}%
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          ))}
        </AnimatePresence>

        {filtered.length === 0 && (
          <div className="text-center py-16">
            <p className="text-4xl mb-2">🔍</p>
            <p className="text-white/40">No patients found</p>
          </div>
        )}
      </div>
    </div>
  );
}
