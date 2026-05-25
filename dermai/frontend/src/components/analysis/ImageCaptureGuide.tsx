"use client";
import { motion } from "framer-motion";

interface Props { onClose: () => void; }

const STEPS = [
  { icon: "💡", title: "Good Lighting", desc: "Use natural or bright indoor light. Avoid harsh shadows or flash.", good: "Evenly lit, natural light", bad: "Dark, harsh shadows" },
  { icon: "📏", title: "Hold Steady", desc: "Keep camera 15-20cm from the skin. Hold still to avoid blur.", good: "Clear, focused, right distance", bad: "Blurry, too close/far" },
  { icon: "🎯", title: "Center the Lesion", desc: "Position the affected area in the center of the frame. Fill 50-70% of the image.", good: "Centered, fills frame", bad: "Off-center, too small" },
];

export default function ImageCaptureGuide({ onClose }: Props) {
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
      className="fixed inset-0 bg-navy/50 backdrop-blur-sm z-50 flex items-center justify-center p-4"
      onClick={onClose}>
      <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
        className="bg-surface-container-lowest rounded-2xl max-w-xl w-full max-h-[90vh] overflow-y-auto shadow-ambient"
        onClick={(e) => e.stopPropagation()}>
        <div className="p-6 border-b border-outline-variant/20 flex justify-between items-center">
          <h2 className="text-xl font-display text-navy">📸 Capture Guidelines</h2>
          <button onClick={onClose} className="w-8 h-8 rounded-full bg-surface-container hover:bg-surface-container-high flex items-center justify-center transition-colors"
            aria-label="Close guide">✕</button>
        </div>
        <div className="p-6 space-y-6">
          {STEPS.map((s, i) => (
            <motion.div key={s.title} initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.15 }} className="flex gap-4">
              <div className="w-12 h-12 rounded-xl bg-teal/10 flex-shrink-0 flex items-center justify-center text-2xl">{s.icon}</div>
              <div>
                <h3 className="font-semibold text-navy">{s.title}</h3>
                <p className="text-sm text-on-surface/60 mb-2">{s.desc}</p>
                <div className="grid grid-cols-2 gap-2">
                  <div className="text-xs px-2 py-1 bg-risk-low/10 text-risk-low rounded">✓ {s.good}</div>
                  <div className="text-xs px-2 py-1 bg-risk-urgent/10 text-risk-urgent rounded">✗ {s.bad}</div>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
        <div className="p-6 border-t border-outline-variant/20">
          <button onClick={onClose} className="btn-primary w-full">Got it!</button>
        </div>
      </motion.div>
    </motion.div>
  );
}
