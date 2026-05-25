"use client";

import { motion } from "framer-motion";
import Link from "next/link";

/* ── Dataset Sources ──────────────────────────────────── */
const DATASETS = [
  {
    name: "ISIC 2019",
    images: "25,331",
    classes: "8",
    source: "International Skin Imaging Collaboration",
    url: "https://challenge.isic-archive.com/landing/2019/",
  },
  {
    name: "HAM10000",
    images: "10,015",
    classes: "7",
    source: "Medical University of Vienna",
    url: "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T",
  },
  {
    name: "Fitzpatrick17K",
    images: "16,577",
    classes: "114",
    source: "Groh et al. 2021",
    url: "https://github.com/mattgroh/fitzpatrick17k",
  },
  {
    name: "PAD-UFES-20",
    images: "2,298",
    classes: "6",
    source: "Federal University of Espírito Santo",
    url: "https://data.mendeley.com/datasets/zr7vgbcyr2/1",
  },
];

/* ── Tech Stack ───────────────────────────────────────── */
const TECH = [
  { area: "ML Framework", tools: "PyTorch 2.1, timm, albumentations, Hydra" },
  { area: "Model", tools: "EfficientNet-B4 + MC Dropout + Grad-CAM" },
  { area: "Backend", tools: "Python 3.10+, FastAPI, Uvicorn" },
  { area: "Frontend", tools: "Next.js 16, React 19, Tailwind v4, Framer Motion" },
  { area: "Database", tools: "Supabase (PostgreSQL + Storage)" },
  { area: "Auth", tools: "Custom OTP → JWT, httpOnly cookies" },
  { area: "Reports", tools: "ReportLab PDF generation" },
  { area: "Infra", tools: "Docker + nginx" },
];

const fadeUp = {
  initial: { opacity: 0, y: 24 },
  whileInView: { opacity: 1, y: 0 },
  viewport: { once: true },
  transition: { duration: 0.6 },
};

export default function AboutPage() {
  return (
    <div className="max-w-4xl mx-auto px-5 lg:px-8 py-16 lg:py-24">
      {/* ── Header ── */}
      <motion.div {...fadeUp} className="mb-14">
        <span className="inline-block text-xs font-label font-semibold text-teal uppercase tracking-widest mb-3">
          About DermAI
        </span>
        <h1 className="text-3xl lg:text-5xl font-display text-navy leading-tight mb-4">
          Bringing clinical AI to
          <br />
          <span className="text-teal">skin health awareness</span>
        </h1>
        <p className="text-base lg:text-lg text-on-surface/60 leading-relaxed max-w-2xl">
          DermAI is an open research project that uses state-of-the-art deep
          learning to screen skin lesions across 24+ disease classes. Our goal
          is to democratize access to dermatological insight — especially in
          underserved regions — while maintaining transparency about model
          limitations and uncertainty.
        </p>
      </motion.div>

      {/* ── Project Overview ── */}
      <motion.section {...fadeUp} className="mb-14">
        <h2 className="text-2xl font-display text-navy mb-4">
          Project Overview
        </h2>
        <div className="card space-y-4 text-sm text-on-surface/70 leading-relaxed">
          <p>
            DermAI combines a hybrid CNN architecture (EfficientNet-B4 backbone)
            with Monte Carlo Dropout for epistemic uncertainty estimation and
            Grad-CAM for visual explanations. The system classifies 24 skin
            conditions across two tiers — Tier 1 (critical, time-sensitive
            conditions like melanoma and BCC) and Tier 2 (extended common
            conditions).
          </p>
          <p>
            The platform includes a patient portal for uploading images and
            receiving analysis, a doctor portal for reviewing AI-flagged cases,
            providing diagnostic feedback, and managing appointments, and a full
            PDF clinical-style report generator.
          </p>
          <p>
            All predictions include confidence scores, uncertainty measures,
            heatmap overlays, and a risk stratification so users know when to
            seek professional consultation.
          </p>
        </div>
      </motion.section>

      {/* ── Dataset Sources ── */}
      <motion.section {...fadeUp} className="mb-14">
        <h2 className="text-2xl font-display text-navy mb-4">
          Dataset Sources
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="border-b-2 border-surface-dim">
                <th className="text-left py-3 px-4 font-label font-semibold text-on-surface/70 uppercase tracking-wider text-xs">
                  Dataset
                </th>
                <th className="text-left py-3 px-4 font-label font-semibold text-on-surface/70 uppercase tracking-wider text-xs">
                  Images
                </th>
                <th className="text-left py-3 px-4 font-label font-semibold text-on-surface/70 uppercase tracking-wider text-xs">
                  Classes
                </th>
                <th className="text-left py-3 px-4 font-label font-semibold text-on-surface/70 uppercase tracking-wider text-xs">
                  Source
                </th>
              </tr>
            </thead>
            <tbody>
              {DATASETS.map((d, i) => (
                <tr
                  key={d.name}
                  className={`border-b border-surface-dim/60 ${
                    i % 2 === 0 ? "bg-surface-container-lowest" : ""
                  }`}
                >
                  <td className="py-3 px-4 font-semibold text-navy">
                    <a
                      href={d.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-teal transition-colors underline-offset-2 hover:underline"
                    >
                      {d.name}
                    </a>
                  </td>
                  <td className="py-3 px-4 text-on-surface/60 font-label">
                    {d.images}
                  </td>
                  <td className="py-3 px-4 text-on-surface/60 font-label">
                    {d.classes}
                  </td>
                  <td className="py-3 px-4 text-on-surface/50 text-xs">
                    {d.source}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </motion.section>

      {/* ── Fairness Commitment ── */}
      <motion.section {...fadeUp} className="mb-14">
        <h2 className="text-2xl font-display text-navy mb-4">
          Fairness Commitment
        </h2>
        <div className="card text-sm text-on-surface/70 leading-relaxed space-y-3">
          <p>
            Dermatological AI has a documented history of bias towards lighter
            skin tones due to imbalanced training data. DermAI directly
            addresses this by incorporating the{" "}
            <strong className="text-navy">Fitzpatrick17K</strong> dataset,
            which is annotated with Fitzpatrick skin type labels (I–VI),
            enabling us to measure and mitigate performance disparities across
            all skin tones.
          </p>
          <p>
            We evaluate per-class accuracy, uncertainty calibration, and
            false-negative rates segmented by Fitzpatrick type. Any detected
            disparity triggers targeted augmentation and re-training. Our
            fairness reports are published alongside model accuracy metrics.
          </p>
        </div>
      </motion.section>

      {/* ── Tech Stack ── */}
      <motion.section {...fadeUp} className="mb-14">
        <h2 className="text-2xl font-display text-navy mb-4">
          Technology Stack
        </h2>
        <div className="grid sm:grid-cols-2 gap-3">
          {TECH.map((t) => (
            <div key={t.area} className="card py-4 px-5">
              <p className="text-[11px] font-label font-semibold text-teal uppercase tracking-widest mb-1">
                {t.area}
              </p>
              <p className="text-sm text-on-surface/70">{t.tools}</p>
            </div>
          ))}
        </div>
      </motion.section>

      {/* ── Medical Disclaimer ── */}
      <motion.section {...fadeUp}>
        <div
          className="rounded-2xl p-6 lg:p-8 text-center"
          style={{ background: "rgba(220,53,69,0.06)" }}
        >
          <h2
            className="text-lg font-display mb-3"
            style={{ color: "#DC3545" }}
          >
            ⚠️ Medical Disclaimer
          </h2>
          <p className="text-sm leading-relaxed max-w-2xl mx-auto" style={{ color: "#6F797A" }}>
            DermAI is intended as a <strong>research and awareness tool
            only</strong>. It does NOT provide medical diagnoses. AI-generated
            results should never replace consultation with a qualified
            dermatologist or healthcare professional. If you have a skin concern,
            please seek professional medical advice immediately. Model
            predictions carry inherent uncertainty and may be incorrect.
          </p>
          <Link
            href="/"
            className="inline-block mt-5 btn-ghost text-sm border border-outline-variant/30"
          >
            ← Back to Home
          </Link>
        </div>
      </motion.section>
    </div>
  );
}
