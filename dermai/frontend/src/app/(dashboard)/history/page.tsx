'use client'
import { useState } from 'react'
import { useInfiniteQuery } from '@tanstack/react-query'
import { motion, AnimatePresence } from 'framer-motion'
import { api, type HistoryEntry } from '@/lib/api'

const RISK_FILTERS = ['ALL', 'LOW', 'MEDIUM', 'HIGH', 'URGENT'] as const

export default function HistoryPage() {
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [riskFilter, setRiskFilter] = useState<string>('ALL')

  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } =
    useInfiniteQuery({
      queryKey: ['history'],
      queryFn: ({ pageParam }) => api.getHistory(20, pageParam as number),
      initialPageParam: 0,
      getNextPageParam: (lastPage, allPages) =>
        lastPage.analyses.length === 20 ? allPages.length * 20 : undefined,
    })

  const allEntries = data?.pages.flatMap(page => page.analyses) ?? []
  const filtered = riskFilter === 'ALL'
    ? allEntries
    : allEntries.filter(e => e.risk_level === riskFilter)

  if (isLoading) return <HistorySkeleton />

  return (
    <div className="max-w-2xl mx-auto py-6 space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-serif font-bold text-[#1B2838]">Analysis History</h1>
        <span className="text-sm text-gray-500">{allEntries.length} total</span>
      </div>

      {/* Risk filter chips */}
      <div className="flex gap-2 flex-wrap">
        {RISK_FILTERS.map(filter => (
          <button key={filter} onClick={() => setRiskFilter(filter)}
            className={`px-3 py-1 rounded-full text-xs font-medium transition-all
              ${riskFilter === filter ? 'bg-[#006D77] text-white' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'}`}
          >
            {filter}
          </button>
        ))}
      </div>

      {/* Timeline */}
      {filtered.length === 0 ? (
        <div className="text-center py-16 text-gray-400">
          <p className="text-4xl mb-3">📋</p>
          <p>No analyses yet. <a href="/analyze" className="text-[#006D77] underline">Analyze your first image</a></p>
        </div>
      ) : (
        <div className="relative">
          {/* Vertical line */}
          <div className="absolute left-4 top-0 bottom-0 w-px bg-gray-200" />

          <div className="space-y-4 pl-12">
            {filtered.map((entry, i) => {
              // Detect progression vs previous entry
              const prev = filtered[i + 1]
              const riskOrder = { LOW: 0, MEDIUM: 1, HIGH: 2, URGENT: 3 }
              const worsened = prev &&
                (riskOrder[entry.risk_level as keyof typeof riskOrder] ?? 0) >
                (riskOrder[prev.risk_level as keyof typeof riskOrder] ?? 0)

              return (
                <motion.div
                  key={entry.analysis_id}
                  initial={{ opacity: 0, x: -12 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.05 }}
                  className="relative"
                >
                  {/* Timeline dot */}
                  <div className={`absolute -left-12 mt-2 w-3 h-3 rounded-full border-2
                    ${entry.risk_level === 'URGENT' ? 'bg-red-400 border-red-200' :
                      entry.risk_level === 'HIGH' ? 'bg-orange-400 border-orange-200' :
                      entry.risk_level === 'MEDIUM' ? 'bg-yellow-400 border-yellow-200' :
                      'bg-green-400 border-green-200'}`}
                  />

                  {/* Card */}
                  <div
                    className="bg-white rounded-xl border border-gray-100 shadow-sm cursor-pointer
                               hover:border-[#006D77] transition-colors"
                    onClick={() => setExpandedId(expandedId === entry.analysis_id ? null : entry.analysis_id)}
                  >
                    <div className="p-4 flex items-center gap-4">
                      {entry.image_url && (
                        <img src={entry.image_url} alt="" className="w-12 h-12 rounded-lg object-cover flex-shrink-0" />
                      )}
                      <div className="flex-1 min-w-0">
                        <p className="font-medium text-[#1B2838] truncate">
                          {entry.top_prediction || 'Analysis'}
                        </p>
                        <p className="text-xs text-gray-500 mt-0.5">
                          {new Date(entry.timestamp).toLocaleDateString('en-US', {
                            day: 'numeric', month: 'short', year: 'numeric'
                          })}
                        </p>
                      </div>

                      <div className="flex items-center gap-2">
                        {worsened && (
                          <span className="text-xs bg-orange-100 text-orange-700 px-2 py-0.5 rounded-full font-medium">
                            ⚠️ Worsened
                          </span>
                        )}
                        <span className={`text-xs px-2 py-1 rounded-full font-medium
                          ${entry.risk_level === 'URGENT' ? 'bg-red-100 text-red-700' :
                            entry.risk_level === 'HIGH' ? 'bg-orange-100 text-orange-700' :
                            entry.risk_level === 'MEDIUM' ? 'bg-yellow-100 text-yellow-700' :
                            'bg-green-100 text-green-700'}`}
                        >
                          {entry.risk_level}
                        </span>
                        <span className="text-gray-300 text-lg">{expandedId === entry.analysis_id ? '▲' : '▼'}</span>
                      </div>
                    </div>

                    {/* Expanded detail */}
                    <AnimatePresence>
                      {expandedId === entry.analysis_id && (
                        <motion.div
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{ duration: 0.25 }}
                          className="overflow-hidden"
                        >
                          <div className="px-4 pb-4 border-t border-gray-100 pt-3 space-y-2">
                            <p className="text-sm text-gray-600">
                              Confidence: {(entry.confidence * 100).toFixed(1)}%
                            </p>
                            <a
                              href={api.getReportUrl(entry.analysis_id)}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1.5 text-xs text-[#006D77] font-medium hover:underline"
                              onClick={e => e.stopPropagation()}
                            >
                              📄 Download PDF Report
                            </a>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                </motion.div>
              )
            })}
          </div>
        </div>
      )}

      {/* Load more */}
      {hasNextPage && (
        <div className="text-center pt-2">
          <button
            onClick={() => fetchNextPage()}
            disabled={isFetchingNextPage}
            className="px-5 py-2 text-sm text-[#006D77] border border-[#006D77] rounded-xl hover:bg-[#006D77] hover:text-white transition-colors"
          >
            {isFetchingNextPage ? 'Loading...' : 'Load More'}
          </button>
        </div>
      )}
    </div>
  )
}

function HistorySkeleton() {
  return (
    <div className="max-w-2xl mx-auto py-6 space-y-4 animate-pulse">
      <div className="h-8 w-48 bg-gray-200 rounded" />
      {[1,2,3].map(i => <div key={i} className="h-20 bg-gray-100 rounded-xl" />)}
    </div>
  )
}
