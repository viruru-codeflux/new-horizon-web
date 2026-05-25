'use client'
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

interface Props {
  originalImage?: string | null
  heatmapUrl?: string
}

export default function GradCAMViewer({ originalImage, heatmapUrl }: Props) {
  const [showOverlay, setShowOverlay] = useState(true)
  const [opacity, setOpacity] = useState(0.5)
  const [lightboxOpen, setLightboxOpen] = useState(false)

  if (!originalImage && !heatmapUrl) return null

  return (
    <>
      <div className="space-y-3">
        {/* Image pair */}
        <div className="grid grid-cols-2 gap-3">
          {/* Original */}
          <div className="relative">
            <div className="text-xs font-medium text-gray-500 mb-1.5">Original</div>
            {originalImage && (
              <img
                src={originalImage}
                alt="Original skin image"
                className="w-full aspect-square object-cover rounded-xl"
              />
            )}
          </div>

          {/* Heatmap overlay */}
          <div className="relative">
            <div className="text-xs font-medium text-gray-500 mb-1.5">AI Attention</div>
            <div
              className="relative w-full aspect-square rounded-xl overflow-hidden cursor-pointer"
              onClick={() => setLightboxOpen(true)}
            >
              {originalImage && (
                <img
                  src={originalImage}
                  alt="Base"
                  className="absolute inset-0 w-full h-full object-cover"
                />
              )}
              {heatmapUrl && showOverlay && (
                <img
                  src={heatmapUrl}
                  alt="Heatmap"
                  className="absolute inset-0 w-full h-full object-cover"
                  style={{ opacity }}
                />
              )}
              <div className="absolute bottom-2 right-2 bg-black/50 text-white text-xs px-2 py-0.5 rounded-full">
                🔍 Expand
              </div>
            </div>
          </div>
        </div>

        {/* Controls */}
        <div className="flex items-center gap-4 text-sm">
          <button
            onClick={() => setShowOverlay(v => !v)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors
              ${showOverlay ? 'bg-[#006D77] text-white' : 'bg-gray-100 text-gray-600'}`}
          >
            {showOverlay ? 'Hide Overlay' : 'Show Overlay'}
          </button>

          {showOverlay && (
            <div className="flex items-center gap-2 flex-1">
              <span className="text-xs text-gray-500">Opacity</span>
              <input
                type="range"
                min="0.1" max="1" step="0.1"
                value={opacity}
                onChange={e => setOpacity(Number(e.target.value))}
                className="flex-1 accent-[#006D77]"
              />
              <span className="text-xs text-gray-500 w-8">{Math.round(opacity * 100)}%</span>
            </div>
          )}
        </div>
      </div>

      {/* Lightbox */}
      <AnimatePresence>
        {lightboxOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4"
            onClick={() => setLightboxOpen(false)}
          >
            <motion.div
              initial={{ scale: 0.9 }}
              animate={{ scale: 1 }}
              exit={{ scale: 0.9 }}
              className="relative max-w-lg w-full"
              onClick={e => e.stopPropagation()}
            >
              <div className="relative w-full aspect-square rounded-2xl overflow-hidden">
                {originalImage && (
                  <img src={originalImage} alt="Base" className="absolute inset-0 w-full h-full object-cover" />
                )}
                {heatmapUrl && (
                  <img src={heatmapUrl} alt="Heatmap" className="absolute inset-0 w-full h-full object-cover" style={{ opacity }} />
                )}
              </div>
              <button
                onClick={() => setLightboxOpen(false)}
                className="absolute -top-3 -right-3 w-8 h-8 bg-white rounded-full flex items-center justify-center shadow-lg text-gray-600 hover:text-gray-900"
              >
                ✕
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
