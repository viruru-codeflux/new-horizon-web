"use client";

import LoginPage from "@/app/login/page";
import { motion } from "framer-motion";

/**
 * Specialized Admin Login Entry
 * This page wraps the main LoginPage with a high-security, technical dashboard feel.
 */
export default function AdminLoginPage() {
  return (
    <div className="relative min-h-screen bg-slate-950 overflow-hidden">
      {/* Dynamic Grid Background Overlay */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:40px_40px] [mask-image:radial-gradient(ellipse_60%_50%_at_50%_0%,#000_70%,transparent_100%)] pointer-events-none" />

      {/* Security Status Panel */}
      <div className="absolute top-8 left-8 z-50 flex items-center gap-4">
        <div className="w-12 h-12 rounded-xl bg-emerald-500/20 border border-emerald-500/50 flex items-center justify-center text-emerald-400 text-xl shadow-[0_0_20px_rgba(16,185,129,0.2)]">
          🛡️
        </div>
        <div>
          <h2 className="text-white font-display text-sm font-bold tracking-widest uppercase">System Guard</h2>
          <div className="flex items-center gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            <p className="text-emerald-400/70 text-[10px] font-mono tracking-tighter">SECURE PROTOCOL ACTIVE</p>
          </div>
        </div>
      </div>

      {/* Main Login Component */}
      <LoginPage />
      
      {/* Technical Metadata Decoration */}
      <div className="fixed bottom-8 left-8 font-mono text-[10px] text-emerald-500/10 uppercase tracking-[0.2em] pointer-events-none select-none">
        0x53 0x45 0x43 0x55 0x52 0x45 0x20 0x41 0x43 0x43 0x45 0x53 0x53
      </div>
    </div>
  );
}
