"use client";

import { useState, useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { Suspense } from "react";
import { useAuth } from "@/lib/auth";
import { api } from "@/lib/api";

function RegisterContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const queryRole = searchParams.get("role") || "user";
  const { isAuthenticated, loading, user, fetchUser, _hasHydrated } = useAuth();
  const existingRole = user?.role;

  // ── State ─────────────────────────────────────────────
  const [fullName, setFullName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  // If already has a profile (not new), redirect
  useEffect(() => {
    // Wait for initial auth check to complete before redirecting
    if (!_hasHydrated || loading) return;

    if (isAuthenticated && existingRole) {
      const target = 
        existingRole === "admin" ? "/admin/dashboard" :
        existingRole === "doctor" ? "/doctor" : "/dashboard";
      router.push(target);
    }
  }, [loading, _hasHydrated, isAuthenticated, existingRole, router]);

  // ── Submit ────────────────────────────────────────────
  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    if (!fullName.trim()) {
      setError("Please enter your name");
      return;
    }

    setSubmitting(true);
    try {
      await api.register({
        full_name: fullName.trim(),
        role: queryRole, // Set role dynamically based on selection
      });

      // Refresh auth state (new JWT cookie was set by backend)
      await fetchUser();

      // Redirect to correct dashboard based on role
      const dest = queryRole === "admin" ? "/admin/dashboard" : queryRole === "doctor" ? "/doctor" : "/dashboard";
      router.push(dest);
    } catch (err: any) {
      setError(err?.message || "Something went wrong. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="animate-pulse-soft text-teal font-display text-2xl">DermAI</div>
      </div>
    );
  }

  return (
    <div className="flex items-center justify-center min-h-screen px-4 py-8"
         style={{ background: "linear-gradient(145deg, #1B2838 0%, #00535B 50%, #006D77 100%)" }}>

      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        className="w-full max-w-md"
      >
        <div className="rounded-2xl p-8 sm:p-10"
             style={{
               background: "rgba(255,255,255,0.97)",
               backdropFilter: "blur(20px)",
               boxShadow: "0 25px 50px rgba(0,0,0,0.25)",
             }}>

          {/* Header */}
          <div className="text-center mb-8">
            <div className="inline-flex items-center justify-center w-14 h-14 rounded-2xl mb-3"
                 style={{ background: "linear-gradient(135deg, #006D77, #00535B)" }}>
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2">
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
                <circle cx="12" cy="7" r="4" />
              </svg>
            </div>
            <h1 className="text-2xl font-display text-navy">Welcome to DermAI</h1>
            <p className="text-sm mt-1" style={{ color: "#6F797A" }}>
              Please complete your profile to continue.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-6">
            <div>
              <label htmlFor="full-name"
                     className="block text-sm font-semibold mb-2"
                     style={{ color: "#1A1C1B" }}>
                Full Name
              </label>
              <input
                id="full-name"
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Enter your full name"
                className="w-full h-[50px] px-4 rounded-xl border-2 border-slate-200 outline-none focus:border-teal transition-all"
                autoFocus
                required
              />
            </div>

            <AnimatePresence>
              {error && (
                <motion.p
                  initial={{ opacity: 0, y: -10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="text-sm font-medium text-red-500 text-center"
                >
                  {error}
                </motion.p>
              )}
            </AnimatePresence>

            <button
              type="submit"
              disabled={submitting}
              className="w-full h-[50px] rounded-xl text-white font-semibold text-lg
                         transition-all disabled:opacity-50 disabled:cursor-not-allowed
                         cursor-pointer active:scale-[0.98]"
              style={{
                background: "linear-gradient(135deg, #00535B, #006D77)",
                boxShadow: "0 4px 16px rgba(0,109,119,0.3)",
              }}
            >
              {submitting ? "Creating profile..." : "Start Journey"}
            </button>
          </form>

          <p className="text-center text-xs mt-6 text-slate-400">
            Secure HIPAA-compliant {queryRole === 'admin' ? 'Admin' : queryRole === 'doctor' ? 'Professional' : 'Patient'} registration
          </p>
        </div>
      </motion.div>
    </div>
  );
}

export default function RegisterPage() {
  return (
    <Suspense fallback={
       <div className="flex items-center justify-center min-h-screen" style={{ background: "linear-gradient(145deg, #1B2838 0%, #00535B 50%, #006D77 100%)" }}>
         <div className="animate-pulse-soft text-teal font-display text-2xl">DermAI</div>
       </div>
    }>
      <RegisterContent />
    </Suspense>
  );
}
