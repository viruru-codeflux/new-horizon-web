'use client'
import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { api, type AnalysisResult } from '@/lib/api'
import { useAuth } from '@/lib/auth'
import PredictionBreakdown from './PredictionBreakdown'
import GradCAMViewer from './GradCAMViewer'
import RiskBadge from '../shared/RiskBadge'

interface Props {
  results: AnalysisResult
  imagePreview?: string | null
  onDownloadPDF?: () => void
  onAnalyzeAgain?: () => void
}

export default function ResultsDashboard({ results, imagePreview, onDownloadPDF, onAnalyzeAgain }: Props) {
  const { user } = useAuth()
  const router = useRouter()
  const [activeModel, setActiveModel] = useState<string | null>(null)

  // ── "Track Progress" button state ─────────────────────────────────────
  const [isTracking, setIsTracking] = useState(false)
  const [isTracked, setIsTracked] = useState(false)
  const [trackError, setTrackError] = useState('')

  const handleTrack = async () => {
    if (!user || isTracked || isTracking) return
    setIsTracking(true)
    setTrackError('')
    try {
      await api.trackAnalysis({
        analysis_id: results.analysis_id,
        notes: 'Tracked from analysis results',
      })
      setIsTracked(true)
    } catch (err: unknown) {
      setTrackError(err instanceof Error ? err.message : 'Failed to track. Try again.')
    } finally {
      setIsTracking(false)
    }
  }

  // ── "Download PDF" button ──────────────────────────────────────────────
  const [isDownloading, setIsDownloading] = useState(false)

  const handleDownloadPDF = async () => {
    if (isDownloading) return
    setIsDownloading(true)
    try {
      const url = api.getReportUrl(results.analysis_id)
      window.open(url, '_blank')
    } finally {
      setTimeout(() => setIsDownloading(false), 2000)
    }
    onDownloadPDF?.()
  }

  const handleBookDoctor = () => {
    router.push('/appointments')
  }

  const mainPrediction = results.consensus_prediction || results.primary_prediction
  const isHighRisk = ['HIGH', 'URGENT'].includes(mainPrediction?.risk_level)
  const riskLevel = mainPrediction?.risk_level || 'UNKNOWN'

  const RISK_COLORS = {
    LOW:     'bg-gradient-to-br from-green-500/10 to-green-500/5 border-green-200/50 text-green-900',
    MEDIUM:  'bg-gradient-to-br from-yellow-500/10 to-yellow-500/5 border-yellow-200/50 text-yellow-900',
    HIGH:    'bg-gradient-to-br from-orange-500/10 to-orange-500/5 border-orange-200/50 text-orange-900',
    URGENT:  'bg-gradient-to-br from-red-500/10 to-red-500/5 border-red-200/50 text-red-900',
    UNKNOWN: 'bg-gradient-to-br from-gray-500/10 to-gray-500/5 border-gray-200/50 text-gray-900',
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 max-w-7xl mx-auto pb-12 items-start">
      {/* ── LEFT COLUMN: Image & Heatmap ── */}
      <div className="lg:col-span-5 space-y-6 lg:sticky lg:top-8">
        {(results.heatmap_url || imagePreview) && (
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5 }}
            className="bg-white rounded-3xl border border-outline-variant/30 shadow-lg p-6 overflow-hidden"
          >
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-navy">AI Attention Map</h3>
              <span className="text-xs font-medium px-2 py-1 bg-surface-container rounded-full text-on-surface/60">Interpretability</span>
            </div>
            <GradCAMViewer originalImage={imagePreview} heatmapUrl={results.heatmap_url} />
          </motion.div>
        )}
      </div>

      {/* ── RIGHT COLUMN: Diagnosis, Breakdown & Actions ── */}
      <div className="lg:col-span-7 space-y-8">
      {/* ── Primary Consensus Card ── */}
      <motion.div
        initial={{ opacity: 0, scale: 0.98, y: 20 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        className={`relative overflow-hidden rounded-3xl border p-8 shadow-xl backdrop-blur-xl ${RISK_COLORS[riskLevel as keyof typeof RISK_COLORS]}`}
      >
        <div className="absolute inset-0 bg-white/40" />
        <div className="relative z-10 flex flex-col md:flex-row items-start justify-between gap-6">
          <div className="flex-1">
            <div className="flex items-center gap-3 mb-3">
              <span className="px-3 py-1 bg-navy text-white text-xs font-bold tracking-wider rounded-full uppercase shadow-sm">
                Ensemble Consensus AI
              </span>
              {results.model_breakdown && (
                <span className="text-sm font-medium opacity-60">4-Model Aggregation</span>
              )}
            </div>
            
            <h2 className="text-4xl md:text-5xl font-serif font-bold tracking-tight mb-4">
              {mainPrediction?.disease}
            </h2>
            
            <div className="flex items-end gap-4">
              <div className="text-5xl font-display font-light">
                {(mainPrediction?.probability * 100).toFixed(1)}<span className="text-2xl">%</span>
              </div>
              <div className="text-sm font-medium opacity-70 mb-2 uppercase tracking-wide">
                Confidence
              </div>
            </div>
          </div>
          
          <div className="flex flex-col items-end gap-4">
            <RiskBadge level={riskLevel} size="large" />
            <div className="text-right mt-4 max-w-xs text-sm font-medium opacity-70 leading-relaxed">
              {results.explanation}
            </div>
          </div>
        </div>

        {results.disclaimer && (
          <div className="relative z-10 mt-6 pt-4 border-t border-current/10">
            <p className="text-xs font-medium opacity-60">{results.disclaimer}</p>
          </div>
        )}
      </motion.div>

      {/* ── 4-Model Breakdown Grid ── */}
      {results.model_breakdown && results.model_breakdown.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
        >
          <h3 className="text-xl font-display font-bold text-navy mb-4 px-2">Individual Model Analysis</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {results.model_breakdown.map((model, idx) => (
              <motion.div
                key={model.model_name}
                whileHover={{ scale: 1.02 }}
                onClick={() => setActiveModel(activeModel === model.model_name ? null : model.model_name)}
                className={`cursor-pointer rounded-2xl p-5 border transition-all duration-300 shadow-sm ${
                  activeModel === model.model_name 
                    ? 'bg-navy text-white border-navy shadow-md' 
                    : 'bg-white border-outline-variant/30 hover:border-teal/50'
                }`}
              >
                <div className="flex justify-between items-center mb-4">
                  <h4 className="font-semibold">{model.model_name}</h4>
                  <div className="text-lg font-bold">
                    {(model.top_predictions[0].probability * 100).toFixed(1)}%
                  </div>
                </div>
                
                <p className={`text-sm mb-4 ${activeModel === model.model_name ? 'text-white/80' : 'text-on-surface/60'}`}>
                  Top Match: <span className="font-medium">{model.top_predictions[0].disease || model.top_predictions[0].class_name}</span>
                </p>

                {/* Progress bar for top match */}
                <div className="w-full h-2 rounded-full overflow-hidden bg-black/10">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${model.top_predictions[0].probability * 100}%` }}
                    transition={{ duration: 1, delay: 0.2 + (idx * 0.1) }}
                    className={`h-full ${activeModel === model.model_name ? 'bg-white' : 'bg-teal'}`}
                  />
                </div>

                {/* Expanded Details */}
                <AnimatePresence>
                  {activeModel === model.model_name && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      className="mt-4 pt-4 border-t border-white/20"
                    >
                      <p className="text-xs uppercase tracking-wider mb-2 opacity-70">Differential Diagnosis</p>
                      <div className="space-y-2">
                        {model.top_predictions.slice(1, 4).map((p: any, i: number) => (
                          <div key={i} className="flex justify-between text-sm">
                            <span className="truncate pr-4">{p.disease || p.class_name}</span>
                            <span className="font-medium opacity-90">{(p.probability * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </motion.div>
            ))}
          </div>
        </motion.div>
      )}

      {/* ── Actions Row ── */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.3 }}
        className="grid grid-cols-1 md:grid-cols-2 gap-4"
      >
        <button
          onClick={handleTrack}
          disabled={isTracked || isTracking}
          className={`flex flex-col items-center justify-center gap-2 p-6 rounded-2xl border-2 transition-all font-semibold ${
            isTracked
              ? 'border-green-200 bg-green-50 text-green-700 cursor-default'
              : 'border-teal text-teal hover:bg-teal hover:text-white shadow-sm'
          } disabled:opacity-60`}
        >
          <span className="text-3xl mb-1">{isTracked ? '✓' : '📈'}</span>
          {isTracking ? 'Saving...' : isTracked ? 'Tracked Successfully' : 'Track Progress'}
        </button>

        <button
          onClick={handleDownloadPDF}
          disabled={isDownloading}
          className="flex flex-col items-center justify-center gap-2 p-6 rounded-2xl border-2 border-navy bg-navy text-white hover:bg-navy-light hover:border-navy-light transition-all font-semibold shadow-md disabled:opacity-60"
        >
          <span className="text-3xl mb-1">📄</span>
          {isDownloading ? 'Generating...' : 'Generate Full AI Report'}
        </button>

        <button
          onClick={handleBookDoctor}
          className={`md:col-span-2 flex items-center justify-center gap-3 p-5 rounded-2xl border-2 transition-all font-bold text-lg shadow-md ${
            isHighRisk
              ? 'border-error bg-error text-white hover:bg-error-dark animate-pulse'
              : 'border-outline-variant bg-surface-container text-navy hover:border-teal hover:text-teal'
          }`}
        >
          <span className="text-2xl">⚕️</span>
          {isHighRisk ? 'URGENT: Consult Dermatologist' : 'Find a Specialist'}
        </button>
        
        {trackError && <p className="md:col-span-2 text-sm text-error text-center font-medium mt-2">{trackError}</p>}
      </motion.div>
    </div>
  </div>
  );
}
