"use client";
import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

interface Props { abcde: { asymmetry: number; border: number; color: number; diameter_mm: number; risk_level: string; concerning: string[]; }; }

const THRESHOLDS = { asymmetry: 0.3, border: 0.4, color: 0.35, diameter_mm: 6 };
const LABELS = [
  { key: "asymmetry", letter: "A", name: "Asymmetry", desc: "Uneven shape when divided in half" },
  { key: "border", letter: "B", name: "Border Irregularity", desc: "Ragged, blurred, or notched edges" },
  { key: "color", letter: "C", name: "Color Variability", desc: "Multiple colors or uneven distribution" },
  { key: "diameter_mm", letter: "D", name: "Diameter", desc: "Larger than 6mm (pencil eraser)" },
  { key: "evolution", letter: "E", name: "Evolution", desc: "Changes in size, shape, or color over time" },
];

export default function ABCDECard({ abcde }: Props) {
  const [open, setOpen] = useState(false);

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.4 }}
      className="card">
      <button onClick={() => setOpen(!open)} className="w-full flex justify-between items-center">
        <div className="flex items-center gap-3">
          <h3 className="font-display text-lg text-navy">ABCDE Analysis</h3>
          <span className={`badge text-[10px] ${
            abcde.risk_level === "HIGH" ? "badge-risk-high" : abcde.risk_level === "MEDIUM" ? "badge-risk-medium" : "badge-risk-low"
          }`}>{abcde.risk_level}</span>
        </div>
        <motion.span animate={{ rotate: open ? 180 : 0 }} className="text-on-surface/40">▼</motion.span>
      </button>

      <AnimatePresence>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
            <div className="mt-4 space-y-3">
              {LABELS.map((l) => {
                const val = l.key === "evolution" ? null : (abcde as any)[l.key];
                const threshold = (THRESHOLDS as any)[l.key];
                const concern = val !== null && threshold !== undefined && (l.key === "diameter_mm" ? val > threshold : val > threshold);

                return (
                  <div key={l.key} className="flex items-center gap-3 py-2 border-b border-outline-variant/10 last:border-0">
                    <div className={`w-8 h-8 rounded-lg flex items-center justify-center font-bold text-sm ${
                      concern ? "bg-risk-high/10 text-risk-high" : "bg-risk-low/10 text-risk-low"
                    }`}>{l.letter}</div>
                    <div className="flex-1">
                      <div className="text-sm font-medium text-on-surface">{l.name}</div>
                      <div className="text-xs text-on-surface/50">{l.desc}</div>
                    </div>
                    <div className="text-right">
                      <div className="text-sm font-mono font-bold text-on-surface">
                        {val !== null ? (l.key === "diameter_mm" ? `${val}mm` : val.toFixed(2)) : "N/A"}
                      </div>
                      <div className="text-xs">{val !== null ? (concern ? "⚠️" : "✅") : "—"}</div>
                    </div>
                  </div>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
