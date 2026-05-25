"use client";
import { motion } from "framer-motion";
import Link from "next/link";

const STEPS: Record<string, { icon: string; text: string; timeline: string; urgent: boolean }[]> = {
  RED: [
    { icon: "🚨", text: "Contact a dermatologist immediately", timeline: "Within 48 hours", urgent: true },
    { icon: "📸", text: "Take detailed follow-up photos from multiple angles", timeline: "Today", urgent: true },
    { icon: "📋", text: "Download and bring this report to your appointment", timeline: "Before visit", urgent: false },
  ],
  ORANGE: [
    { icon: "📅", text: "Schedule a dermatologist appointment", timeline: "Within 2 weeks", urgent: true },
    { icon: "📸", text: "Take follow-up photos weekly to track changes", timeline: "Weekly", urgent: false },
    { icon: "📄", text: "Download PDF report for your records", timeline: "Now", urgent: false },
  ],
  YELLOW: [
    { icon: "📅", text: "Schedule a routine dermatology check-up", timeline: "Within 1-2 months", urgent: false },
    { icon: "📸", text: "Monitor and re-analyze monthly", timeline: "Monthly", urgent: false },
    { icon: "☀️", text: "Use SPF 30+ sunscreen daily", timeline: "Ongoing", urgent: false },
  ],
  GREEN: [
    { icon: "👍", text: "Continue regular skin self-examinations", timeline: "Monthly", urgent: false },
    { icon: "📸", text: "Re-analyze if any changes observed", timeline: "As needed", urgent: false },
    { icon: "☀️", text: "Maintain sun protection habits", timeline: "Ongoing", urgent: false },
  ],
};

interface Props { riskLevel: string; uncertainty: any; }

export default function NextStepsGuide({ riskLevel, uncertainty }: Props) {
  const steps = STEPS[riskLevel] || STEPS.GREEN;

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5 }}
      className="card">
      <h3 className="font-display text-lg text-navy mb-4">Recommended Next Steps</h3>
      <div className="space-y-4">
        {steps.map((s, i) => (
          <motion.div key={i} initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.6 + i * 0.1 }}
            className="flex items-start gap-3">
            {/* Timeline dot */}
            <div className="flex flex-col items-center">
              <div className={`w-8 h-8 rounded-full flex items-center justify-center text-lg ${s.urgent ? "bg-risk-high/10" : "bg-surface-container"}`}>
                {s.icon}
              </div>
              {i < steps.length - 1 && <div className="w-px h-6 bg-outline-variant/30 mt-1" />}
            </div>
            <div className="flex-1 pb-2">
              <p className={`text-sm font-medium ${s.urgent ? "text-risk-high" : "text-on-surface"}`}>{s.text}</p>
              <p className="text-xs text-on-surface/50 mt-0.5">{s.timeline}</p>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="mt-4 pt-4 border-t border-outline-variant/20 flex gap-3">
        <Link href="/doctors" className="btn-primary text-sm flex-1 text-center">🩺 Find Dermatologist</Link>
        <Link href="/history" className="btn-secondary text-sm flex-1 text-center">📈 Save to Timeline</Link>
      </div>
    </motion.div>
  );
}
