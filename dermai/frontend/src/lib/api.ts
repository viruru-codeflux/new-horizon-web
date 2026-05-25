/**
 * DermAI API Client
 * Centralized, typed fetch wrapper for all FastAPI endpoints.
 * All calls include credentials (httpOnly cookie "dermai_token").
 */

const BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// ─── Core fetch wrapper ────────────────────────────────────────────────────

/**
 * @param skipAuthRedirect  If true, skip the auto-redirect to /login on 401.
 *                          Used by session-check calls (api.me) that expect 401
 *                          for unauthenticated users without triggering a loop.
 */
async function apiFetch<T = unknown>(
  path: string,
  options: RequestInit = {},
  skipAuthRedirect = false
): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    credentials: 'include',
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
  })

  if (res.status === 401) {
    // Only redirect to /login for non-session-check calls AND only if we're
    // not already on /login (prevents infinite redirect loop).
    if (
      !skipAuthRedirect &&
      typeof window !== 'undefined' &&
      window.location.pathname !== '/login' &&
      window.location.pathname !== '/register'
    ) {
      window.location.href = '/login'
    }
    throw new Error('Unauthorized')
  }

  if (res.status === 422) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body?.detail || 'Validation error')
  }

  if (!res.ok) {
    const text = await res.text().catch(() => `HTTP ${res.status}`)
    throw new Error(text)
  }

  // Handle empty responses (204 No Content)
  if (res.status === 204) return null as T
  return res.json() as T
}

// ─── Type definitions ──────────────────────────────────────────────────────
export interface RegisterPayload {
  full_name: string
  role: 'user' | 'doctor' | 'admin'
  specialization?: string
  clinic_name?: string
  city?: string
  years_experience?: number
}
export interface User {
  id: string
  phone: string
  role: 'user' | 'doctor' | 'admin'
  full_name?: string
  avatar_url?: string
}

export interface Prediction {
  disease: string
  probability: number
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'URGENT' | 'UNKNOWN'
}

export interface UncertaintyInfo {
  epistemic: number
  aleatoric: number
  confidence_tier: 'LOW' | 'MEDIUM' | 'HIGH' | 'ABSTAIN'
  confidence: number
  level?: string
  should_abstain?: boolean
}

export interface ModelBreakdown {
  model_name: string
  top_predictions: Prediction[]
}

export interface AnalysisResult {
  id: string
  analysis_id: string
  user_id?: string
  image_url?: string
  top_predictions: Prediction[]
  primary_prediction: Prediction
  consensus_prediction?: Prediction
  model_breakdown?: ModelBreakdown[]
  uncertainty: UncertaintyInfo
  is_ood: boolean
  heatmap_url?: string
  abcde: Record<string, unknown> | null
  processing_time_ms?: number
  model_version?: string
  risk_level: string
  disclaimer?: string
  created_at?: string
}

export interface HistoryEntry {
  analysis_id: string
  image_url?: string
  top_prediction: string
  confidence: number
  risk_level: string
  timestamp: string
}

export interface HistoryResponse {
  user_id: string
  analyses: HistoryEntry[]
  total: number
}

export interface Doctor {
  id: string
  full_name: string
  specialization: string
  experience_years: number
  clinic_name: string
  clinic_address?: string
  city: string
  bio: string
  rating: number
  is_verified: boolean
  avatar_url?: string
  available_slots: Record<string, string[]> | string[]
}

export interface Appointment {
  id: string
  slot_time: string
  status: 'pending' | 'confirmed' | 'cancelled' | 'completed'
  notes?: string
  doctor_name?: string
  clinic_address?: string
  patient_name?: string
  doctor_id: string
  patient_id: string
}

// ─── API Methods ───────────────────────────────────────────────────────────
export const api = {

  // ── Auth ──────────────────────────────────────────────────────────────
  /**
   * Check current session. Uses skipAuthRedirect=true because this is a
   * session probe — a 401 is expected for unauthenticated users and must
   * NOT trigger a redirect (that would cause an infinite loop).
   */
  me: async (): Promise<User> => {
    const res = await apiFetch<{
      user: User | null
      is_new_user: boolean
      phone: string
      role: string | null
      is_authenticated: boolean
    }>('/auth/me', {}, true)           // ← skipAuthRedirect = true
    if (!res.user) throw new Error('Not authenticated')
    return res.user
  },

  sendOtp: (phone: string) =>
    apiFetch<{ message: string; expires_in: number }>('/auth/send-otp', {
      method: 'POST',
      body: JSON.stringify({ phone }),
    }),

  verifyOtp: (phone: string, code: string) =>
    apiFetch<{ is_new_user: boolean; role: string | null }>('/auth/verify-otp', {
      method: 'POST',
      body: JSON.stringify({ phone, code }),
    }),

  register: (data: RegisterPayload) =>
    apiFetch<{ message: string; role: string }>('/auth/register', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  logout: () =>
    apiFetch('/auth/logout', { method: 'POST' }, true),  // ← skip redirect on logout too

  // ── Analysis ──────────────────────────────────────────────────────────
  /**
   * Upload image + metadata to FastAPI for analysis.
   * Uses FormData (NOT JSON) — do not set Content-Type header.
   */
  analyze: async (imageFile: File, metadata: Record<string, unknown> = {}): Promise<AnalysisResult> => {
    const form = new FormData()
    form.append('image', imageFile)
    form.append('metadata', JSON.stringify(metadata))

    const res = await fetch(`${BASE}/analyze`, {
      method: 'POST',
      body: form,
      credentials: 'include',
      // NOTE: Do NOT set Content-Type here — browser sets multipart boundary
    })

    if (res.status === 401) {
      if (typeof window !== 'undefined' && window.location.pathname !== '/login') {
        window.location.href = '/login'
      }
      throw new Error('Unauthorized')
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({}))
      throw new Error(err?.detail || `Analysis failed: ${res.status}`)
    }
    return res.json()
  },

  getAnalysis: (analysisId: string) =>
    apiFetch<AnalysisResult>(`/analyze/${analysisId}`),

  // ── History / Tracking ─────────────────────────────────────────────────
  /**
   * Get user's analysis history (paginated).
   */
  getHistory: (limit = 20, offset = 0) =>
    apiFetch<HistoryResponse>(`/history?limit=${limit}&offset=${offset}`),

  /**
   * Save an analysis to user's tracked history.
   * This is what the "Track Progress" button calls.
   */
  trackAnalysis: (data: { analysis_id: string; notes?: string }) =>
    apiFetch<{ success: boolean }>('/history/track', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  // ── Reports ────────────────────────────────────────────────────────────
  /**
   * Returns the URL to open/download the PDF report.
   * Use: window.open(api.getReportUrl(id)) or as <a href={...}>
   */
  getReportUrl: (analysisId: string): string =>
    `${BASE}/report/${analysisId}`,

  // ── Doctors & Appointments ─────────────────────────────────────────────
  getDoctors: (params: { city?: string; specialization?: string; rating?: number }) => {
    const searchParams = new URLSearchParams()
    if (params.city) searchParams.append('city', params.city)
    if (params.specialization) searchParams.append('specialization', params.specialization)
    if (params.rating !== undefined) searchParams.append('rating', String(params.rating))
    return apiFetch<Doctor[]>(`/appointments?${searchParams.toString()}`)
  },

  getDoctor: (doctorId: string) =>
    apiFetch<Doctor>(`/appointments/doctors/${doctorId}`),

  bookAppointment: (data: { doctor_id: string; slot_time: string; notes?: string }) =>
    apiFetch<Appointment>('/appointments', {
      method: 'POST',
      body: JSON.stringify(data),
    }),

  cancelAppointment: (appointmentId: string) =>
    apiFetch<Appointment>(`/appointments/${appointmentId}`, {
      method: 'PATCH',
      body: JSON.stringify({ status: 'cancelled' }),
    }),

  getMyAppointments: () =>
    apiFetch<Appointment[]>('/appointments/my'),

  // ── Doctor-specific ────────────────────────────────────────────────────
  getDoctorDashboard: () =>
    apiFetch<Record<string, unknown>>('/doctor/dashboard'),

  getDoctorAppointments: (filter: 'upcoming' | 'past' = 'upcoming') =>
    apiFetch<Appointment[]>(`/doctor/appointments?filter=${filter}`),

  getDoctorProfile: () =>
    apiFetch<Doctor>('/doctor/me'),

  updateDoctorProfile: (data: Partial<Doctor>) =>
    apiFetch<Doctor>('/doctor/profile', {
      method: 'PATCH',
      body: JSON.stringify(data),
    }),

  updateAvailability: (slots: Record<string, string[]>) =>
    apiFetch('/doctor/availability', {
      method: 'PATCH',
      body: JSON.stringify({ available_slots: slots }),
    }),

  getDoctorPatients: () =>
    apiFetch<HistoryEntry[]>('/doctor/patients'),

  submitFeedback: (data: {
    analysis_id: string
    correct_diagnosis?: string
    correction?: string
    severity?: string
    confidence?: number
    notes?: string
  }) =>
    apiFetch('/doctor/feedback', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}

// ─── Legacy API wrapper ────────────────────────────────────────────────────
// Some doctor pages (doc-dashboard, doctor-appointments, patients, feedback,
// profile) use `API.get(url)` / `API.post(url, body)` returning raw Response
// objects. This bridges them to the same cookie-authenticated fetch.
// URL paths like "/api/v1/doctor/dashboard" are mapped to "/doctor/dashboard".

function normalizeUrl(url: string): string {
  // Strip the "/api/v1" prefix if present — the backend routes don't have it
  return url.replace(/^\/api\/v1/, '')
}

export const API = {
  get: (url: string): Promise<Response> =>
    fetch(`${BASE}${normalizeUrl(url)}`, {
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
    }),

  post: (url: string, body?: unknown): Promise<Response> =>
    fetch(`${BASE}${normalizeUrl(url)}`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    }),

  patch: (url: string, body?: unknown): Promise<Response> =>
    fetch(`${BASE}${normalizeUrl(url)}`, {
      method: 'PATCH',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    }),

  delete: (url: string): Promise<Response> =>
    fetch(`${BASE}${normalizeUrl(url)}`, {
      method: 'DELETE',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
    }),
}

