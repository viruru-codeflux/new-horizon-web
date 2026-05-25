"use client";

import { useRef } from "react";
import Link from "next/link";
import { motion, useInView, Variants } from "framer-motion";

/* ───────────────────────── Data ───────────────────────── */
const STATS = [
  { value: "24+", label: "Conditions" },
  { value: "95%+", label: "Accuracy" },
  { value: "I–VI", label: "Fitzpatrick" },
  { value: "<3s", label: "Analysis" },
];

const STEPS = [
  {
    num: 1,
    title: "Upload",
    desc: "Take or upload a clear photo of your skin concern",
    icon: (
      <svg width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.8"
           strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
        <rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="12" cy="13" r="4" />
        <path d="M5 3v-.5A1.5 1.5 0 016.5 1h3A1.5 1.5 0 0111 2.5V3" />
      </svg>
    ),
  },
  {
    num: 2,
    title: "Analyse",
    desc: "Our hybrid AI model analyses 24 disease classes in under 3 seconds",
    icon: (
      <svg width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.8"
           strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
        <path d="M12 2a8 8 0 018 8c0 3-1.5 5.2-3.5 6.5L12 22l-4.5-5.5C5.5 15.2 4 13 4 10a8 8 0 018-8z" />
        <circle cx="12" cy="10" r="3" />
      </svg>
    ),
  },
  {
    num: 3,
    title: "Results",
    desc: "Get risk level, confidence scores, heatmap, and doctor referral",
    icon: (
      <svg width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.8"
           strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
        <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" />
        <polyline points="14 2 14 8 20 8" /><line x1="9" y1="15" x2="15" y2="15" />
        <line x1="9" y1="11" x2="15" y2="11" />
      </svg>
    ),
  },
];

const FEATURES = [
  {
    emoji: "🔬",
    title: "24 Disease Classes",
    desc: "Tier 1 critical + Tier 2 extended conditions with multi-class classification",
  },
  {
    emoji: "📊",
    title: "Uncertainty Scores",
    desc: "MC Dropout gives epistemic + aleatoric uncertainty quantification",
  },
  {
    emoji: "🗺️",
    title: "Grad-CAM Heatmaps",
    desc: "See exactly where the model is looking on your skin image",
  },
  {
    emoji: "🌍",
    title: "Skin Tone Fairness",
    desc: "Evaluated across all Fitzpatrick skin types I–VI for equitable analysis",
  },
  {
    emoji: "📄",
    title: "PDF Reports",
    desc: "Download full clinical-style analysis report with all findings",
  },
  {
    emoji: "👨‍⚕️",
    title: "Doctor Booking",
    desc: "Connect with verified dermatologists directly through our platform",
  },
];

const DOCTOR_BULLETS = [
  "View referred patient analyses with full AI report",
  "Provide diagnostic corrections to improve the AI",
  "Manage appointment availability and bookings",
];

/* ───────────────── Animation Variants ─────────────────── */
const fadeUp = {
  hidden: { opacity: 0, y: 30 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.6, delay: i * 0.1, ease: [0.22, 1, 0.36, 1] as [number, number, number, number] },
  }),
} satisfies Variants;

function SectionHeading({
  children,
  sub,
}: {
  children: React.ReactNode;
  sub?: string;
}) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true, margin: "-60px" });
  return (
    <div ref={ref} className="text-center mb-14">
      <motion.h2
        initial={{ opacity: 0, y: 20 }}
        animate={inView ? { opacity: 1, y: 0 } : {}}
        transition={{ duration: 0.6 }}
        className="text-3xl lg:text-4xl font-display text-navy"
      >
        {children}
      </motion.h2>
      {sub && (
        <motion.p
          initial={{ opacity: 0 }}
          animate={inView ? { opacity: 1 } : {}}
          transition={{ duration: 0.6, delay: 0.15 }}
          className="mt-3 text-on-surface/60 max-w-xl mx-auto text-base lg:text-lg"
        >
          {sub}
        </motion.p>
      )}
    </div>
  );
}

/* ───────────────── Results Mockup Card ────────────────── */
function ResultsMockup() {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.92, y: 20 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      transition={{ duration: 0.8, delay: 0.4, ease: [0.22, 1, 0.36, 1] }}
      className="relative"
    >
      <div
        className="rounded-2xl p-6 lg:p-8 relative overflow-hidden"
        style={{
          background: "rgba(255,255,255,0.95)",
          backdropFilter: "blur(20px)",
          boxShadow:
            "0 25px 60px rgba(0,0,0,0.12), 0 0 1px rgba(0,0,0,0.08)",
        }}
      >
        {/* Header */}
        <div className="flex items-center justify-between mb-5">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-teal/10 flex items-center justify-center">
              <svg width="16" height="16" fill="none" stroke="#006D77" strokeWidth="2" viewBox="0 0 24 24">
                <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
              </svg>
            </div>
            <span className="text-xs font-label font-semibold text-on-surface/50 uppercase tracking-wider">
              Analysis Result
            </span>
          </div>
          <motion.div
            initial={{ scale: 0 }}
            animate={{ scale: 1 }}
            transition={{ delay: 0.9, type: "spring", stiffness: 400 }}
            className="badge-risk-low text-[11px]"
          >
            LOW RISK
          </motion.div>
        </div>

        {/* Condition */}
        <h3 className="font-display text-lg text-navy mb-1">
          Melanocytic Nevi
        </h3>
        <p className="text-xs text-on-surface/50 mb-5">
          Benign mole — common, generally safe
        </p>

        {/* Confidence bars */}
        <div className="space-y-3">
          {[
            { label: "Melanocytic Nevi", val: 87.3, color: "#006D77" },
            { label: "Dermatofibroma", val: 6.2, color: "#82D3DE" },
            { label: "Vascular Lesion", val: 3.1, color: "#E29578" },
          ].map((bar, i) => (
            <div key={bar.label}>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-on-surface/70">
                  {bar.label}
                </span>
                <span className="font-label font-bold" style={{ color: bar.color }}>
                  {bar.val}%
                </span>
              </div>
              <div className="progress-bar">
                <motion.div
                  className="progress-fill"
                  initial={{ width: 0 }}
                  animate={{ width: `${bar.val}%` }}
                  transition={{ duration: 1.2, delay: 0.8 + i * 0.15, ease: "easeOut" }}
                  style={{ background: bar.color }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Uncertainty */}
        <div className="mt-5 pt-4 border-t border-surface-dim flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-teal/10 flex items-center justify-center text-xs">
            ±
          </div>
          <div>
            <p className="text-[11px] font-label font-semibold text-on-surface/50 uppercase tracking-wide">
              Uncertainty
            </p>
            <p className="text-sm font-semibold text-navy">
              Epistemic: 0.031 · Aleatoric: 0.012
            </p>
          </div>
        </div>
      </div>

      {/* Glow */}
      <div
        className="absolute -z-10 inset-0 rounded-2xl blur-2xl opacity-30"
        style={{
          background: "linear-gradient(135deg, #006D77 0%, #82D3DE 100%)",
          transform: "translate(8px, 8px)",
        }}
      />
    </motion.div>
  );
}

/* ───────────────────── Landing Page ───────────────────── */
export default function LandingPage() {
  return (
    <div className="overflow-x-hidden">
      {/* ═══════════ HERO ═══════════ */}
      <section className="relative min-h-[90vh] flex items-center overflow-hidden">
        {/* CSS grid background */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            backgroundImage: `
              linear-gradient(rgba(0,109,119,0.04) 1px, transparent 1px),
              linear-gradient(90deg, rgba(0,109,119,0.04) 1px, transparent 1px)
            `,
            backgroundSize: "64px 64px",
          }}
        />
        {/* Gradient wash */}
        <div className="absolute inset-0 bg-gradient-to-br from-teal/5 via-transparent to-coral/3 pointer-events-none" />

        <div className="max-w-7xl mx-auto px-5 lg:px-8 py-20 lg:py-0 grid lg:grid-cols-2 gap-12 lg:gap-16 items-center relative z-10">
          {/* ── Left Text ───────── */}
          <div>
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-teal/8 border border-teal/15 mb-6"
            >
              <span className="w-2 h-2 rounded-full bg-teal animate-pulse-soft" />
              <span className="text-xs font-label font-semibold text-teal uppercase tracking-wider">
                AI-Powered Screening
              </span>
            </motion.div>

            <motion.h1
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, delay: 0.1 }}
              className="text-4xl sm:text-5xl lg:text-[3.5rem] xl:text-6xl font-display text-navy leading-[1.1] tracking-tight"
            >
              AI-Powered Skin
              <br />
              Analysis.{" "}
              <span className="text-teal">Clinical Precision.</span>
            </motion.h1>

            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.25 }}
              className="mt-5 text-base lg:text-lg text-on-surface/65 max-w-lg leading-relaxed"
            >
              Upload a photo, get instant analysis for 24+ skin conditions with
              uncertainty scores and doctor referral.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: 0.4 }}
              className="mt-8 flex flex-wrap gap-3"
            >
              <Link
                href="/analyze"
                className="btn-primary text-base px-7 py-3.5 flex items-center gap-2"
                id="cta-analyze"
              >
                Analyze My Skin
                <svg width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2"
                     strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
                  <path d="M5 12h14M12 5l7 7-7 7" />
                </svg>
              </Link>
              <Link
                href="#how-it-works"
                className="btn-ghost text-base px-6 py-3.5 flex items-center gap-2 border border-outline-variant/30"
                id="cta-demo"
              >
                <svg width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2"
                     viewBox="0 0 24 24">
                  <polygon points="5 3 19 12 5 21 5 3" />
                </svg>
                Watch Demo
              </Link>
            </motion.div>
          </div>

          {/* ── Right Mockup ───── */}
          <div className="hidden lg:block">
            <ResultsMockup />
          </div>
        </div>
      </section>

      {/* ═══════════ TRUST BAR ═══════════ */}
      <section className="bg-navy-dark">
        <div className="max-w-7xl mx-auto">
          <div className="grid grid-cols-2 lg:grid-cols-4 divide-x divide-white/10">
            {STATS.map((s, i) => (
              <motion.div
                key={s.label}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.08, duration: 0.5 }}
                className="text-center py-7 px-4"
              >
                <div className="text-2xl lg:text-3xl font-bold text-teal-dim font-label">
                  {s.value}
                </div>
                <div className="text-[11px] text-white/45 font-label uppercase tracking-widest mt-1">
                  {s.label}
                </div>
              </motion.div>
            ))}
          </div>
          <p className="text-center text-[10px] text-white/30 pb-4 px-4">
            Research tool — not a substitute for medical diagnosis
          </p>
        </div>
      </section>

      {/* ═══════════ HOW IT WORKS ═══════════ */}
      <section id="how-it-works" className="py-20 lg:py-28 px-5 lg:px-8">
        <SectionHeading
          sub="From photo to clinical insight in three simple steps"
        >
          How It Works
        </SectionHeading>

        <div className="max-w-5xl mx-auto grid md:grid-cols-3 gap-6 lg:gap-8 relative">
          {/* Connecting line (desktop) */}
          <div className="hidden md:block absolute top-16 left-[16.66%] right-[16.66%] h-px bg-gradient-to-r from-teal/20 via-teal/40 to-teal/20" />

          {STEPS.map((step, i) => {
            const ref = useRef(null);
            const inView = useInView(ref, { once: true, margin: "-40px" });
            return (
              <motion.div
                ref={ref}
                key={step.title}
                initial="hidden"
                animate={inView ? "visible" : "hidden"}
                custom={i}
                variants={fadeUp}
                className="relative text-center group"
              >
                {/* Number badge */}
                <div className="relative inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-teal/8 text-teal mb-5 transition-colors group-hover:bg-teal/15">
                  {step.icon}
                  <span
                    className="absolute -top-2 -right-2 w-7 h-7 rounded-full flex items-center justify-center
                               text-xs font-bold text-white"
                    style={{
                      background: "linear-gradient(135deg, #006D77, #00868F)",
                    }}
                  >
                    {step.num}
                  </span>
                </div>
                <h3 className="font-display text-xl text-navy mb-2">
                  {step.title}
                </h3>
                <p className="text-sm text-on-surface/60 leading-relaxed max-w-xs mx-auto">
                  {step.desc}
                </p>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* ═══════════ FEATURES ═══════════ */}
      <section id="features" className="py-20 lg:py-28 px-5 lg:px-8 bg-surface-container-low/50">
        <SectionHeading sub="Everything you need for informed skin health awareness">
          Powerful Features
        </SectionHeading>

        <div className="max-w-6xl mx-auto grid sm:grid-cols-2 lg:grid-cols-3 gap-5 lg:gap-6">
          {FEATURES.map((f, i) => {
            const ref = useRef(null);
            const inView = useInView(ref, { once: true, margin: "-40px" });
            return (
              <motion.div
                ref={ref}
                key={f.title}
                initial="hidden"
                animate={inView ? "visible" : "hidden"}
                custom={i}
                variants={fadeUp}
                className="card group hover:-translate-y-1 transition-all duration-300 cursor-default"
                style={{ borderRadius: "1rem" }}
              >
                <div className="w-12 h-12 rounded-xl bg-teal/8 flex items-center justify-center text-2xl mb-4 group-hover:bg-teal/15 transition-colors">
                  {f.emoji}
                </div>
                <h3 className="font-display text-lg text-navy mb-2">
                  {f.title}
                </h3>
                <p className="text-sm text-on-surface/55 leading-relaxed">
                  {f.desc}
                </p>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* ═══════════ FOR DOCTORS ═══════════ */}
      <section id="for-doctors" className="py-20 lg:py-28 px-5 lg:px-8">
        <div className="max-w-6xl mx-auto grid lg:grid-cols-2 gap-12 lg:gap-20 items-center">
          {/* ── Left Text ── */}
          <div>
            <motion.span
              initial={{ opacity: 0 }}
              whileInView={{ opacity: 1 }}
              viewport={{ once: true }}
              className="inline-block text-xs font-label font-semibold text-teal uppercase tracking-widest mb-4"
            >
              For Dermatologists
            </motion.span>

            <motion.h2
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              className="text-3xl lg:text-4xl font-display text-navy mb-6"
            >
              A dedicated portal for dermatologists
            </motion.h2>

            <div className="space-y-4 mb-8">
              {DOCTOR_BULLETS.map((text, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -20 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: i * 0.12 }}
                  className="flex items-start gap-3"
                >
                  <div className="mt-0.5 w-6 h-6 rounded-full bg-teal/10 flex items-center justify-center flex-shrink-0">
                    <svg width="14" height="14" fill="none" stroke="#006D77" strokeWidth="2.5"
                         strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  </div>
                  <p className="text-on-surface/70 text-sm lg:text-base leading-relaxed">
                    {text}
                  </p>
                </motion.div>
              ))}
            </div>

            <Link
              href="/register?role=doctor"
              className="btn-primary inline-flex items-center gap-2 text-base px-7 py-3.5"
              id="cta-doctor-register"
            >
              Register as a Doctor
              <svg width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2"
                   strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
                <path d="M5 12h14M12 5l7 7-7 7" />
              </svg>
            </Link>
          </div>

          {/* ── Right Mockup ── */}
          <motion.div
            initial={{ opacity: 0, x: 30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.7 }}
          >
            <div
              className="rounded-2xl p-6 lg:p-8"
              style={{
                background: "linear-gradient(145deg, #1B2838 0%, #2A3B4E 100%)",
                boxShadow: "0 25px 60px rgba(0,0,0,0.15)",
              }}
            >
              {/* Mock header */}
              <div className="flex items-center gap-3 mb-6">
                <div className="w-10 h-10 rounded-xl bg-teal/20 flex items-center justify-center text-white text-lg">
                  🩺
                </div>
                <div>
                  <p className="text-white font-display text-lg">Doctor Dashboard</p>
                  <p className="text-white/40 text-xs font-label">Dr. Sharma · Dermatology</p>
                </div>
              </div>

              {/* Mock stats */}
              <div className="grid grid-cols-3 gap-3 mb-5">
                {[
                  { val: "12", label: "Pending" },
                  { val: "48", label: "Reviewed" },
                  { val: "4.9★", label: "Rating" },
                ].map((s) => (
                  <div
                    key={s.label}
                    className="rounded-xl p-3 text-center"
                    style={{ background: "rgba(255,255,255,0.05)" }}
                  >
                    <p className="text-xl font-bold text-teal-dim font-label">{s.val}</p>
                    <p className="text-[10px] text-white/40 font-label uppercase tracking-wider mt-0.5">
                      {s.label}
                    </p>
                  </div>
                ))}
              </div>

              {/* Mock list items */}
              <div className="space-y-2">
                {[
                  { name: "Patient #1042", condition: "Melanocytic Nevi", risk: "Low" },
                  { name: "Patient #1043", condition: "Basal Cell Carcinoma", risk: "High" },
                ].map((p) => (
                  <div
                    key={p.name}
                    className="flex items-center justify-between rounded-xl px-4 py-3"
                    style={{ background: "rgba(255,255,255,0.04)" }}
                  >
                    <div>
                      <p className="text-white text-sm font-medium">{p.name}</p>
                      <p className="text-white/40 text-xs">{p.condition}</p>
                    </div>
                    <span
                      className={`badge text-[10px] ${
                        p.risk === "Low" ? "badge-risk-low" : "badge-risk-high"
                      }`}
                    >
                      {p.risk}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* ═══════════ CTA ═══════════ */}
      <section className="mx-5 lg:mx-8 mb-16">
        <div
          className="max-w-5xl mx-auto rounded-3xl p-10 lg:p-16 text-center relative overflow-hidden"
          style={{
            background: "linear-gradient(135deg, #00535B 0%, #006D77 50%, #00868F 100%)",
          }}
        >
          {/* Decorative rings */}
          <div className="absolute -top-20 -right-20 w-60 h-60 rounded-full border border-white/10" />
          <div className="absolute -bottom-16 -left-16 w-40 h-40 rounded-full border border-white/5" />

          <h2 className="text-2xl lg:text-4xl font-display text-white mb-4 relative z-10">
            Ready to analyze?
          </h2>
          <p className="text-white/65 mb-8 max-w-md mx-auto relative z-10">
            Upload a photo and get your AI-powered skin analysis in seconds.
            No account required to try.
          </p>
          <Link
            href="/analyze"
            className="relative z-10 inline-flex items-center gap-2 px-8 py-4 bg-white text-teal-dark
                       rounded-xl font-bold text-base hover:bg-warm-cream transition-colors
                       hover:shadow-lg"
            id="cta-bottom-analyze"
          >
            Upload Photo
            <svg width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2"
                 strokeLinecap="round" strokeLinejoin="round" viewBox="0 0 24 24">
              <path d="M5 12h14M12 5l7 7-7 7" />
            </svg>
          </Link>
        </div>
      </section>

      {/* ═══════════ FOOTER ═══════════ */}
      <footer className="border-t border-surface-dim">
        <div className="max-w-7xl mx-auto px-5 lg:px-8 py-12">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
            {/* Logo & tagline */}
            <div>
              <div className="flex items-center gap-2 mb-2">
                <div
                  className="w-8 h-8 rounded-lg flex items-center justify-center text-white font-bold text-sm"
                  style={{ background: "linear-gradient(135deg, #006D77, #00868F)" }}
                >
                  D
                </div>
                <span className="font-display text-lg text-navy">
                  Derm<span className="text-teal">AI</span>
                </span>
              </div>
              <p className="text-xs text-on-surface/50 max-w-xs">
                AI-powered skin health analysis with clinical precision
              </p>
            </div>

            {/* Links */}
            <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm text-on-surface/60">
              <Link href="/about" className="hover:text-teal transition-colors">
                About
              </Link>
              <Link href="#" className="hover:text-teal transition-colors">
                Privacy Policy
              </Link>
              <Link href="#" className="hover:text-teal transition-colors">
                Terms
              </Link>
              <Link href="#" className="hover:text-teal transition-colors">
                Contact
              </Link>
            </div>
          </div>

          {/* Disclaimer */}
          <div
            className="mt-8 p-4 rounded-xl text-center"
            style={{ background: "rgba(220,53,69,0.06)" }}
          >
            <p className="text-xs font-semibold" style={{ color: "#DC3545" }}>
              ⚠️ DermAI is a research tool only. It is NOT a substitute for
              professional medical diagnosis. Always consult a qualified
              dermatologist.
            </p>
          </div>

          {/* Copyright */}
          <p className="text-center text-[11px] text-on-surface/35 mt-6">
            © 2025 DermAI — Research use only
          </p>
        </div>
      </footer>
    </div>
  );
}
