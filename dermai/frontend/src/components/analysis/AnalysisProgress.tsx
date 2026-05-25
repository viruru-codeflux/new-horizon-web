"use client";
import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const STEPS = [
  { label: "Enhancing image...", duration: 1200 },
  { label: "Analyzing patterns...", duration: 2000 },
  { label: "Checking confidence...", duration: 1000 },
  { label: "Preparing results...", duration: 800 },
];

const FACTS = [
  "Skin cancer is the most common cancer worldwide, but early detection leads to a 99% survival rate.",
  "The ABCDE rule helps identify suspicious moles: Asymmetry, Border, Color, Diameter, Evolution.",
  "UV exposure causes up to 90% of non-melanoma skin cancers. Daily sunscreen reduces risk by 40%.",
  "Regular self-examinations can help detect skin changes early. Check your skin monthly.",
];

interface Props { imagePreview: string; }

export default function AnalysisProgress({ imagePreview }: Props) {
  const [step, setStep] = useState(0);
  const [factIdx, setFactIdx] = useState(0);

  useEffect(() => {
    let elapsed = 0;
    const timers = STEPS.map((s, i) => {
      elapsed += i === 0 ? 0 : STEPS[i - 1].duration;
      return setTimeout(() => setStep(i), elapsed);
    });
    const factTimer = setInterval(() => setFactIdx((p) => (p + 1) % FACTS.length), 3000);
    return () => { timers.forEach(clearTimeout); clearInterval(factTimer); };
  }, []);

  const progress = ((step + 1) / STEPS.length) * 100;

  return (
    <div className="max-w-md w-full space-y-8">
      {/* Image with scan effect */}
      <div className="relative rounded-xl overflow-hidden shadow-ambient">
        <img src={imagePreview} alt="Analyzing" className="w-full aspect-square object-cover" />
        <div className="absolute inset-0 bg-navy/20" />
        <div className="scan-line" />
        <motion.div className="absolute inset-0"
          animate={{ background: ["rgba(0,109,119,0.05)", "rgba(0,109,119,0.15)", "rgba(0,109,119,0.05)"] }}
          transition={{ duration: 2, repeat: Infinity }} />
      </div>

      {/* Progress */}
      <div>
        <div className="flex justify-between text-xs font-label text-on-surface/50 uppercase tracking-wider mb-2">
          <span>Step {step + 1} of {STEPS.length}</span>
          <span>{Math.round(progress)}%</span>
        </div>
        <div className="progress-bar">
          <motion.div className="progress-fill bg-gradient-to-r from-teal-dark to-teal"
            animate={{ width: `${progress}%` }} transition={{ duration: 0.5, ease: "easeOut" }} />
        </div>
      </div>

      {/* Current step */}
      <AnimatePresence mode="wait">
        <motion.div key={step} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
          className="text-center">
          <div className="flex items-center justify-center gap-2">
            <motion.div className="w-2 h-2 rounded-full bg-teal"
              animate={{ scale: [1, 1.5, 1], opacity: [1, 0.5, 1] }}
              transition={{ duration: 1, repeat: Infinity }} />
            <span className="text-lg font-semibold text-navy">{STEPS[step].label}</span>
          </div>
        </motion.div>
      </AnimatePresence>

      {/* Rotating facts */}
      <AnimatePresence mode="wait">
        <motion.div key={factIdx} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          className="bg-surface-container-low rounded-lg p-4 text-center">
          <p className="text-xs font-label text-teal-dark uppercase tracking-wider mb-1">Did you know?</p>
          <p className="text-sm text-on-surface/70">{FACTS[factIdx]}</p>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
