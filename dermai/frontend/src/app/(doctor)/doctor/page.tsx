"use client";
import { useState, useEffect } from "react";
import Link from "next/link";
import { motion } from "framer-motion";
import { API } from "@/lib/api";

interface DashboardStats {
  total_patients: number;
  total_appointments: number;
  today_appointments: number;
  pending: number;
  confirmed: number;
  completed: number;
  feedback_given: number;
  rating: number;
  upcoming: { id: string; status: string; slot_time: string }[];
}

const StatCard = ({
  icon,
  label,
  value,
  color,
  delay,
}: {
  icon: string;
  label: string;
  value: string | number;
  color: string;
  delay: number;
}) => (
  <motion.div
    initial={{ opacity: 0, y: 20 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ delay }}
    className="relative overflow-hidden rounded-2xl bg-white/[0.04] border border-white/10 p-6 hover:border-white/20 transition-all group"
  >
    <div
      className={`absolute top-0 right-0 w-24 h-24 rounded-full blur-3xl opacity-20 group-hover:opacity-30 transition-opacity ${color}`}
    />
    <div className="flex items-center gap-4">
      <div
        className={`w-12 h-12 rounded-xl flex items-center justify-center text-2xl ${color} bg-opacity-20`}
      >
        {icon}
      </div>
      <div>
        <p className="text-sm text-white/50 font-label">{label}</p>
        <p className="text-2xl font-display font-bold text-white">{value}</p>
      </div>
    </div>
  </motion.div>
);

export default function DoctorDashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    (async () => {
      try {
        const res = await API.get("/api/v1/doctor/dashboard");
        if (res.ok) {
          setStats(await res.json());
        }
      } catch {
        console.error("Failed to load dashboard");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen bg-navy flex items-center justify-center">
        <div className="flex flex-col items-center gap-3">
          <div className="w-10 h-10 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
          <p className="text-white/50 text-sm">Loading dashboard…</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-navy p-6 lg:p-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="mb-8"
      >
        <h1 className="text-3xl font-display font-bold text-white">
          Doctor Dashboard
        </h1>
        <p className="text-white/50 mt-1">
          Welcome back — here&apos;s your overview for today
        </p>
      </motion.div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-8">
        <StatCard
          icon="👥"
          label="Total Patients"
          value={stats?.total_patients ?? 0}
          color="bg-blue-500"
          delay={0.1}
        />
        <StatCard
          icon="📅"
          label="Today's Appointments"
          value={stats?.today_appointments ?? 0}
          color="bg-teal-500"
          delay={0.15}
        />
        <StatCard
          icon="💬"
          label="Feedback Given"
          value={stats?.feedback_given ?? 0}
          color="bg-purple-500"
          delay={0.2}
        />
        <StatCard
          icon="⭐"
          label="Rating"
          value={stats?.rating?.toFixed(1) ?? "N/A"}
          color="bg-amber-500"
          delay={0.25}
        />
      </div>

      {/* Two-column layout */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upcoming Appointments */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="rounded-2xl bg-white/[0.04] border border-white/10 p-6"
        >
          <h2 className="text-lg font-display font-semibold text-white mb-4 flex items-center gap-2">
            <span>📋</span> Upcoming Appointments
          </h2>
          {!stats?.upcoming?.length ? (
            <p className="text-white/40 text-sm py-8 text-center">
              No upcoming appointments
            </p>
          ) : (
            <div className="space-y-3">
              {stats.upcoming.map((appt, i) => (
                <Link
                  href="/doctor-appointments"
                  key={appt.id}
                  className="flex items-center justify-between p-3 rounded-lg bg-white/[0.03] border border-white/5 hover:bg-white/[0.06] transition-colors block"
                >
                  <div className="flex items-center gap-3">
                    <div className="w-2 h-2 rounded-full bg-indigo-400" />
                    <span className="text-sm text-white/70">
                      {new Date(appt.slot_time).toLocaleDateString("en-US", {
                        weekday: "short",
                        month: "short",
                        day: "numeric",
                      })}
                    </span>
                    <span className="text-white/40 text-xs">
                      {new Date(appt.slot_time).toLocaleTimeString("en-US", {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </span>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded text-xs font-semibold ${
                      appt.status === "confirmed"
                        ? "bg-emerald-500/20 text-emerald-400"
                        : "bg-amber-500/20 text-amber-400"
                    }`}
                  >
                    {appt.status}
                  </span>
                </Link>
              ))}
            </div>
          )}
        </motion.div>

        {/* Appointment Breakdown */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.35 }}
          className="rounded-2xl bg-white/[0.04] border border-white/10 p-6"
        >
          <h2 className="text-lg font-display font-semibold text-white mb-4 flex items-center gap-2">
            <span>📊</span> Appointment Breakdown
          </h2>
          <div className="space-y-4 mt-6">
            {[
              {
                label: "Pending",
                count: stats?.pending ?? 0,
                color: "bg-amber-400",
              },
              {
                label: "Confirmed",
                count: stats?.confirmed ?? 0,
                color: "bg-emerald-400",
              },
              {
                label: "Completed",
                count: stats?.completed ?? 0,
                color: "bg-blue-400",
              },
            ].map((item) => (
              <div key={item.label}>
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-white/60">{item.label}</span>
                  <span className="text-white/80 font-medium">
                    {item.count}
                  </span>
                </div>
                <div className="h-2 rounded-full bg-white/5 overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{
                      width: `${
                        stats?.total_appointments
                          ? (item.count / stats.total_appointments) * 100
                          : 0
                      }%`,
                    }}
                    transition={{ duration: 0.8, delay: 0.5 }}
                    className={`h-full rounded-full ${item.color}`}
                  />
                </div>
              </div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Quick Actions */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
        className="mt-6 rounded-2xl bg-white/[0.04] border border-white/10 p-6"
      >
        <h2 className="text-lg font-display font-semibold text-white mb-4 flex items-center gap-2">
          <span>⚡</span> Quick Actions
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {[
            { href: "/patients", label: "View Patients", icon: "👥" },
            {
              href: "/doctor-appointments",
              label: "Manage Appointments",
              icon: "📅",
            },
            { href: "/feedback", label: "Give Feedback", icon: "💬" },
            { href: "/profile", label: "Update Profile", icon: "⚙️" },
          ].map((action) => (
            <a
              key={action.href}
              href={action.href}
              className="flex items-center gap-2 p-4 rounded-xl bg-white/[0.03] border border-white/5 hover:bg-indigo-500/10 hover:border-indigo-500/20 transition-all text-white/70 hover:text-indigo-300"
            >
              <span className="text-xl">{action.icon}</span>
              <span className="text-sm font-medium">{action.label}</span>
            </a>
          ))}
        </div>
      </motion.div>
    </div>
  );
}
