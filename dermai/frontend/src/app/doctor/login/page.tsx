"use client";

import LoginPage from "@/app/login/page";
import { motion } from "framer-motion";

/**
 * Specialized Doctor Login Entry
 * This page wraps the main LoginPage but provides a professional medical context
 */
export default function DoctorLoginPage() {
  return (
    <div className="relative min-h-screen">
      {/* Professional Overlay */}
      <div className="absolute top-8 left-8 z-50 flex items-center gap-3">
        <div className="w-10 h-10 rounded-lg bg-blue-600 flex items-center justify-center text-white font-bold shadow-lg">
          🩺
        </div>
        <div>
          <h2 className="text-white font-display text-sm tracking-wide uppercase">Medical Portal</h2>
          <p className="text-white/50 text-[10px] font-medium tracking-widest">SECURE PROVIDER ACCESS</p>
        </div>
      </div>

      {/* Main Login Component */}
      <LoginPage />
      
      {/* Decorative Professional Elements */}
      <div className="fixed bottom-8 right-8 font-label text-[10px] text-white/20 uppercase tracking-[0.2em] pointer-events-none">
        DermAI Professional · v2.4.0 · encrypted
      </div>
    </div>
  );
}
