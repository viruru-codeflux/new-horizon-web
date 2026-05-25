"use client";
import { motion } from "framer-motion";

const RISK = {
  GREEN:  { bg: "bg-risk-low",    text: "LOW RISK",    msg: "No immediate concern. Continue regular self-checks.", icon: "✅" },
  YELLOW: { bg: "bg-risk-medium", text: "MEDIUM RISK", msg: "Monitor closely. Schedule a routine check-up.", icon: "⚡" },
  ORANGE: { bg: "bg-risk-high",   text: "HIGH RISK",   msg: "Consult a dermatologist within 2 weeks.", icon: "⚠️" },
  RED:    { bg: "bg-risk-urgent", text: "URGENT",      msg: "Seek immediate dermatological consultation.", icon: "🚨" },
};

export default function RiskBanner({ level }: { level: string }) {
  const r = RISK[level as keyof typeof RISK] || RISK.GREEN;
  return (
    <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }}
      className={`${r.bg} rounded-xl px-6 py-5 text-white flex items-center gap-4`}>
      <span className="text-3xl">{r.icon}</span>
      <div>
        <div className="font-label text-xs uppercase tracking-[0.15em] text-white/80">Risk Assessment</div>
        <div className="text-xl font-bold">{r.text}</div>
        <div className="text-sm text-white/80 mt-0.5">{r.msg}</div>
      </div>
    </motion.div>
  );
}
