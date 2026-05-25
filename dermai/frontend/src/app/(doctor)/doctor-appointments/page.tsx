"use client";
import { useState, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { API } from "@/lib/api";

interface Appointment {
  id: string;
  patient_id: string;
  status: string;
  slot_time: string;
  reason: string | null;
  patient_name: string | null;
  patient_phone: string | null;
  patient_avatar: string | null;
}

const TABS = ["all", "pending", "confirmed", "completed", "cancelled"] as const;
type Tab = (typeof TABS)[number];

const STATUS_STYLES: Record<string, string> = {
  pending: "bg-amber-500/20 text-amber-400",
  confirmed: "bg-emerald-500/20 text-emerald-400",
  completed: "bg-blue-500/20 text-blue-400",
  cancelled: "bg-red-500/20 text-red-400",
};

export default function DoctorAppointmentsPage() {
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState<Tab>("all");
  const [actionLoading, setActionLoading] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const url =
        tab === "all"
          ? "/api/v1/doctor/appointments"
          : `/api/v1/doctor/appointments?status_filter=${tab}`;
      const res = await API.get(url);
      if (res.ok) setAppointments(await res.json());
    } catch {
      console.error("Failed to load appointments");
    } finally {
      setLoading(false);
    }
  }, [tab]);

  useEffect(() => {
    setLoading(true);
    load();
  }, [load]);

  const updateStatus = async (id: string, status: string) => {
    setActionLoading(id);
    try {
      const res = await API.patch(`/api/v1/doctor/appointments/${id}`, {
        status,
      });
      if (res.ok) {
        setAppointments((prev) =>
          prev.map((a) => (a.id === id ? { ...a, status } : a))
        );
      }
    } catch {
      console.error("Failed to update status");
    } finally {
      setActionLoading(null);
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
          Appointments
        </h1>
        <p className="text-white/50 mt-1">
          Manage your appointment requests and schedule
        </p>
      </motion.div>

      {/* Tabs */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.1 }}
        className="flex gap-2 mb-6 overflow-x-auto pb-2"
      >
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-4 py-2 rounded-lg text-sm font-medium capitalize transition-all whitespace-nowrap ${
              tab === t
                ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                : "bg-white/[0.04] text-white/50 border border-white/5 hover:bg-white/[0.08]"
            }`}
          >
            {t}
          </button>
        ))}
      </motion.div>

      {/* Appointments List */}
      <div className="space-y-3">
        <AnimatePresence mode="popLayout">
          {appointments.map((appt, i) => (
            <motion.div
              key={appt.id}
              layout
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ delay: i * 0.03 }}
              className="rounded-2xl bg-white/[0.04] border border-white/10 p-5"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                {/* Patient Info */}
                <div className="flex items-center gap-4">
                  <div className="w-10 h-10 rounded-full bg-indigo-500/20 flex items-center justify-center text-lg shrink-0">
                    👤
                  </div>
                  <div>
                    <p className="text-white font-medium">
                      {appt.patient_name || "Unknown Patient"}
                    </p>
                    <p className="text-white/40 text-sm">
                      {appt.patient_phone || ""}
                    </p>
                    {appt.reason && (
                      <p className="text-white/30 text-xs mt-1 italic">
                        &quot;{appt.reason}&quot;
                      </p>
                    )}
                  </div>
                </div>

                {/* Date + Status */}
                <div className="flex items-center gap-3">
                  <div className="text-right">
                    <p className="text-white/80 text-sm">
                      {new Date(appt.slot_time).toLocaleDateString("en-US", {
                        weekday: "short",
                        month: "short",
                        day: "numeric",
                      })}
                    </p>
                    <p className="text-white/40 text-xs">
                      {new Date(appt.slot_time).toLocaleTimeString("en-US", {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </p>
                  </div>
                  <span
                    className={`px-2.5 py-1 rounded-md text-xs font-semibold ${
                      STATUS_STYLES[appt.status] ||
                      "bg-white/10 text-white/50"
                    }`}
                  >
                    {appt.status}
                  </span>
                </div>
              </div>

              {/* Actions */}
              {(appt.status === "pending" || appt.status === "confirmed") && (
                <div className="flex gap-2 mt-4 pt-4 border-t border-white/5">
                  {appt.status === "pending" && (
                    <button
                      onClick={() => updateStatus(appt.id, "confirmed")}
                      disabled={actionLoading === appt.id}
                      className="px-4 py-2 rounded-lg bg-emerald-500/20 text-emerald-400 hover:bg-emerald-500/30 border border-emerald-500/20 transition-all text-sm font-medium disabled:opacity-50"
                    >
                      ✓ Confirm
                    </button>
                  )}
                  {appt.status === "confirmed" && (
                    <button
                      onClick={() => updateStatus(appt.id, "completed")}
                      disabled={actionLoading === appt.id}
                      className="px-4 py-2 rounded-lg bg-blue-500/20 text-blue-400 hover:bg-blue-500/30 border border-blue-500/20 transition-all text-sm font-medium disabled:opacity-50"
                    >
                      ✓ Complete
                    </button>
                  )}
                  <button
                    onClick={() => updateStatus(appt.id, "cancelled")}
                    disabled={actionLoading === appt.id}
                    className="px-4 py-2 rounded-lg bg-red-500/10 text-red-400 hover:bg-red-500/20 border border-red-500/15 transition-all text-sm font-medium disabled:opacity-50"
                  >
                    ✕ Cancel
                  </button>
                </div>
              )}
            </motion.div>
          ))}
        </AnimatePresence>

        {appointments.length === 0 && (
          <div className="text-center py-16">
            <p className="text-4xl mb-2">📅</p>
            <p className="text-white/40">
              No {tab === "all" ? "" : tab} appointments
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
