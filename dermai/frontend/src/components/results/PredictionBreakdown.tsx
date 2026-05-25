'use client'
import { motion } from 'framer-motion'
import type { Prediction } from '@/lib/api'

interface Props {
  predictions: Prediction[]
}

const RISK_COLORS: Record<string, { bar: string; text: string; bg: string }> = {
  LOW:     { bar: 'from-green-400 to-green-500',   text: 'text-green-700',  bg: 'bg-green-50' },
  MEDIUM:  { bar: 'from-yellow-400 to-yellow-500', text: 'text-yellow-700', bg: 'bg-yellow-50' },
  HIGH:    { bar: 'from-orange-400 to-orange-500', text: 'text-orange-700', bg: 'bg-orange-50' },
  URGENT:  { bar: 'from-red-400 to-red-500',       text: 'text-red-700',    bg: 'bg-red-50' },
  UNKNOWN: { bar: 'from-gray-300 to-gray-400',     text: 'text-gray-600',   bg: 'bg-gray-50' },
}

export default function PredictionBreakdown({ predictions }: Props) {
  if (!predictions?.length) return null

  return (
    <div className="space-y-4">
      {predictions.slice(0, 5).map((p, i) => {
        const colors = RISK_COLORS[p.risk_level] || RISK_COLORS.UNKNOWN
        const pct = Math.round(p.probability * 100)

        return (
          <motion.div
            key={p.disease}
            initial={{ opacity: 0, x: -12 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.4, delay: 0.2 + i * 0.1 }}
          >
            {/* Label row */}
            <div className="flex items-center justify-between mb-1.5">
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold text-gray-400 w-4">{i + 1}</span>
                <span className="text-sm font-medium text-[#1B2838]">{p.disease}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold text-[#1B2838]">{pct}%</span>
                <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${colors.bg} ${colors.text}`}>
                  {p.risk_level}
                </span>
              </div>
            </div>

            {/* Animated progress bar */}
            <div className="h-2.5 bg-gray-100 rounded-full overflow-hidden">
              <motion.div
                className={`h-full rounded-full bg-gradient-to-r ${colors.bar}`}
                initial={{ width: 0 }}
                animate={{ width: `${pct}%` }}
                transition={{
                  duration: 1.2,
                  delay: 0.4 + i * 0.15,   // stagger: each bar starts 150ms after previous
                  ease: 'easeOut',
                }}
              />
            </div>
          </motion.div>
        )
      })}
    </div>
  )
}
