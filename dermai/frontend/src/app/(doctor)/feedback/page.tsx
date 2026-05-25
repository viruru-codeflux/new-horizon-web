"use client";
import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { API } from "@/lib/api";

interface PatientAnalysis {
  id: string;
  full_name: string | null;
  phone: string | null;
  analyses: {
    id: string;
    diagnosis: string;
    confidence: number;
    image_url: string;
    created_at: string;
  }[];
}

export default function FeedbackPage() {
  const [patients, setPatients] = useState<
    { id: string; full_name: string | null; phone: string | null }[]
  >([]);
  const [selectedPatient, setSelectedPatient] = useState<string | null>(null);
  const [analyses, setAnalyses] = useState<
    {
      id: string;
      diagnosis: string;
      confidence: number;
      image_url: string;
      created_at: string;
    }[]
  >([]);
  const [loading, setLoading] = useState(true);
  const [loadingAnalyses, setLoadingAnalyses] = useState(false);

  // Feedback form state
  const [feedbackTarget, setFeedbackTarget] = useState<string | null>(null);
  const [correctDiagnosis, setCorrectDiagnosis] = useState("");
  const [confidence, setConfidence] = useState(80);
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [success, setSuccess] = useState(false);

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

  const loadAnalyses = async (patientId: string) => {
    setSelectedPatient(patientId);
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

  const submitFeedback = async () => {
    if (!feedbackTarget || !correctDiagnosis.trim()) return;
    setSubmitting(true);
    try {
      const res = await API.post("/api/v1/doctor/feedback", {
        analysis_id: feedbackTarget,
        correct_diagnosis: correctDiagnosis,
        confidence,
        notes: notes || null,
      });
      if (res.ok) {
        setSuccess(true);
        setTimeout(() => {
          setSuccess(false);
          setFeedbackTarget(null);
          setCorrectDiagnosis("");
          setConfidence(80);
          setNotes("");
        }, 2000);
      }
    } catch {
      console.error("Failed to submit feedback");
    } finally {
      setSubmitting(false);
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
          Feedback & Reviews
        </h1>
        <p className="text-white/50 mt-1">
          Review AI analyses and submit corrections
        </p>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Patient Selector */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="lg:col-span-4 rounded-2xl bg-white/[0.04] border border-white/10 p-5"
        >
          <h2 className="text-sm font-semibold text-white/60 mb-3 uppercase tracking-wider">
            Select Patient
          </h2>
          <div className="space-y-2 max-h-[60vh] overflow-y-auto">
            {patients.map((p) => (
              <button
                key={p.id}
                onClick={() => loadAnalyses(p.id)}
                className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all text-left ${
                  selectedPatient === p.id
                    ? "bg-indigo-500/20 border border-indigo-500/30 text-indigo-300"
                    : "bg-white/[0.02] border border-white/5 text-white/70 hover:bg-white/[0.06]"
                }`}
              >
                <div className="w-8 h-8 rounded-full bg-indigo-500/20 flex items-center justify-center text-sm">
                  👤
                </div>
                <div>
                  <p className="text-sm font-medium">
                    {p.full_name || "Unknown"}
                  </p>
                  <p className="text-xs text-white/40">{p.phone}</p>
                </div>
              </button>
            ))}
            {patients.length === 0 && (
              <p className="text-white/30 text-sm text-center py-6">
                No patients found
              </p>
            )}
          </div>
        </motion.div>

        {/* Analyses + Feedback */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.15 }}
          className="lg:col-span-8 space-y-4"
        >
          {!selectedPatient ? (
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-12 text-center">
              <p className="text-4xl mb-3">💬</p>
              <p className="text-white/40">
                Select a patient to view their analyses
              </p>
            </div>
          ) : loadingAnalyses ? (
            <div className="flex justify-center py-12">
              <div className="w-8 h-8 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
            </div>
          ) : analyses.length === 0 ? (
            <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-12 text-center">
              <p className="text-4xl mb-3">🔬</p>
              <p className="text-white/40">No analyses for this patient</p>
            </div>
          ) : (
            analyses.map((analysis) => (
              <div
                key={analysis.id}
                className="rounded-2xl bg-white/[0.04] border border-white/10 p-5"
              >
                <div className="flex items-start justify-between gap-4 mb-4">
                  <div>
                    <p className="text-white font-medium">
                      {analysis.diagnosis || "Unknown Diagnosis"}
                    </p>
                    <p className="text-white/40 text-sm mt-1">
                      {new Date(analysis.created_at).toLocaleDateString(
                        "en-US",
                        {
                          month: "long",
                          day: "numeric",
                          year: "numeric",
                        }
                      )}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {analysis.confidence != null && (
                      <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-teal-500/20 text-teal-400">
                        AI: {analysis.confidence}%
                      </span>
                    )}
                    <button
                      onClick={() =>
                        setFeedbackTarget(
                          feedbackTarget === analysis.id ? null : analysis.id
                        )
                      }
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                        feedbackTarget === analysis.id
                          ? "bg-purple-500/20 text-purple-400 border border-purple-500/30"
                          : "bg-white/[0.06] text-white/60 border border-white/10 hover:text-white"
                      }`}
                    >
                      {feedbackTarget === analysis.id
                        ? "Close"
                        : "Give Feedback"}
                    </button>
                  </div>
                </div>

                {/* Feedback Form */}
                <AnimatePresence>
                  {feedbackTarget === analysis.id && (
                    <motion.div
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: "auto", opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.2 }}
                      className="overflow-hidden"
                    >
                      <div className="pt-4 border-t border-white/5 space-y-4">
                        {success ? (
                          <motion.div
                            initial={{ scale: 0.9, opacity: 0 }}
                            animate={{ scale: 1, opacity: 1 }}
                            className="text-center py-6"
                          >
                            <p className="text-4xl mb-2">✅</p>
                            <p className="text-emerald-400 font-medium">
                              Feedback submitted!
                            </p>
                          </motion.div>
                        ) : (
                          <>
                            <div>
                              <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                                Correct Diagnosis
                              </label>
                              <input
                                type="text"
                                value={correctDiagnosis}
                                onChange={(e) =>
                                  setCorrectDiagnosis(e.target.value)
                                }
                                placeholder="e.g., Psoriasis, Eczema…"
                                className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm"
                              />
                            </div>
                            <div>
                              <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                                Confidence: {confidence}%
                              </label>
                              <input
                                type="range"
                                min={0}
                                max={100}
                                value={confidence}
                                onChange={(e) =>
                                  setConfidence(Number(e.target.value))
                                }
                                className="w-full accent-indigo-500"
                              />
                            </div>
                            <div>
                              <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                                Notes (optional)
                              </label>
                              <textarea
                                value={notes}
                                onChange={(e) => setNotes(e.target.value)}
                                placeholder="Additional observations…"
                                rows={3}
                                className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm resize-none"
                              />
                            </div>
                            <button
                              onClick={submitFeedback}
                              disabled={
                                submitting || !correctDiagnosis.trim()
                              }
                              className="px-6 py-2.5 rounded-xl bg-indigo-500 hover:bg-indigo-600 text-white font-medium text-sm transition-all disabled:opacity-50"
                            >
                              {submitting ? "Submitting…" : "Submit Feedback"}
                            </button>
                          </>
                        )}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            ))
          )}
        </motion.div>
      </div>
    </div>
  );
}
