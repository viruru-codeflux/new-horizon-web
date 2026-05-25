-- ============================================================
-- DermAI — Supabase Schema
-- Paste this into the Supabase SQL Editor and run.
-- ============================================================

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================================
-- 1. PROFILES — extends auth.users with app-specific data
-- ============================================================
CREATE TABLE IF NOT EXISTS public.profiles (
    id          UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    role        TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'doctor', 'admin')),
    phone       TEXT,
    full_name   TEXT,
    avatar_url  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE public.profiles IS 'User profiles linked 1:1 with auth.users';

-- ============================================================
-- 2. DOCTORS — extended profile for verified dermatologists
-- ============================================================
CREATE TABLE IF NOT EXISTS public.doctors (
    id                UUID PRIMARY KEY REFERENCES public.profiles(id) ON DELETE CASCADE,
    specialization    TEXT NOT NULL DEFAULT 'Dermatology',
    clinic_name       TEXT,
    clinic_address    TEXT,
    city              TEXT,
    experience_years  INTEGER DEFAULT 0,
    rating            NUMERIC(2,1) DEFAULT 0.0,
    is_verified       BOOLEAN NOT NULL DEFAULT false,
    bio               TEXT,
    available_slots   JSONB DEFAULT '[]'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON TABLE public.doctors IS 'Doctor-specific profile data; id references profiles.id';

-- ============================================================
-- 3. APPOINTMENTS
-- ============================================================
CREATE TABLE IF NOT EXISTS public.appointments (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id  UUID NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    doctor_id   UUID NOT NULL REFERENCES public.doctors(id) ON DELETE CASCADE,
    slot_time   TIMESTAMPTZ NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'confirmed', 'cancelled', 'completed')),
    notes       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_appointments_patient ON public.appointments(patient_id);
CREATE INDEX idx_appointments_doctor  ON public.appointments(doctor_id);
CREATE INDEX idx_appointments_status  ON public.appointments(status);

-- ============================================================
-- 4. ANALYSIS RECORDS — stores every AI skin analysis
-- ============================================================
CREATE TABLE IF NOT EXISTS public.analysis_records (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id     UUID NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
    image_url   TEXT NOT NULL,
    result      JSONB NOT NULL DEFAULT '{}'::jsonb,
    risk_level  TEXT CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'URGENT')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_analysis_user       ON public.analysis_records(user_id);
CREATE INDEX idx_analysis_risk       ON public.analysis_records(risk_level);
CREATE INDEX idx_analysis_created    ON public.analysis_records(created_at DESC);

COMMENT ON TABLE public.analysis_records IS 'Each row = one AI skin analysis result';

-- ============================================================
-- 5. FEEDBACK — doctor corrections on AI results
-- ============================================================
CREATE TABLE IF NOT EXISTS public.feedback (
    id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    analysis_id  UUID NOT NULL REFERENCES public.analysis_records(id) ON DELETE CASCADE,
    doctor_id    UUID NOT NULL REFERENCES public.doctors(id) ON DELETE CASCADE,
    correction   TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_feedback_analysis ON public.feedback(analysis_id);
CREATE INDEX idx_feedback_doctor   ON public.feedback(doctor_id);

-- ============================================================
-- ROW LEVEL SECURITY
-- ============================================================

-- Enable RLS on all tables
ALTER TABLE public.profiles         ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.doctors          ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.appointments     ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.feedback         ENABLE ROW LEVEL SECURITY;

-- ---------- PROFILES ----------
-- Users can read and update their own profile
CREATE POLICY "profiles_select_own"
    ON public.profiles FOR SELECT
    USING (auth.uid() = id);

CREATE POLICY "profiles_update_own"
    ON public.profiles FOR UPDATE
    USING (auth.uid() = id)
    WITH CHECK (auth.uid() = id);

CREATE POLICY "profiles_insert_own"
    ON public.profiles FOR INSERT
    WITH CHECK (auth.uid() = id);

-- Admin can see and manage all profiles
CREATE POLICY "profiles_admin_all"
    ON public.profiles FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = auth.uid() AND p.role = 'admin'
        )
    );

-- ---------- DOCTORS ----------
-- Anyone authenticated can read doctor listings (for search)
CREATE POLICY "doctors_select_public"
    ON public.doctors FOR SELECT
    USING (auth.role() = 'authenticated');

-- Doctors can update their own record
CREATE POLICY "doctors_update_own"
    ON public.doctors FOR UPDATE
    USING (auth.uid() = id)
    WITH CHECK (auth.uid() = id);

CREATE POLICY "doctors_insert_own"
    ON public.doctors FOR INSERT
    WITH CHECK (auth.uid() = id);

-- Admin can manage all doctors
CREATE POLICY "doctors_admin_all"
    ON public.doctors FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = auth.uid() AND p.role = 'admin'
        )
    );

-- ---------- APPOINTMENTS ----------
-- Patients see their own appointments
CREATE POLICY "appointments_patient_select"
    ON public.appointments FOR SELECT
    USING (auth.uid() = patient_id);

-- Doctors see their own appointments
CREATE POLICY "appointments_doctor_select"
    ON public.appointments FOR SELECT
    USING (auth.uid() = doctor_id);

-- Patients can create appointments
CREATE POLICY "appointments_patient_insert"
    ON public.appointments FOR INSERT
    WITH CHECK (auth.uid() = patient_id);

-- Both parties can update (confirm, cancel)
CREATE POLICY "appointments_update"
    ON public.appointments FOR UPDATE
    USING (auth.uid() = patient_id OR auth.uid() = doctor_id);

-- Admin can manage all appointments
CREATE POLICY "appointments_admin_all"
    ON public.appointments FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = auth.uid() AND p.role = 'admin'
        )
    );

-- ---------- ANALYSIS RECORDS ----------
-- Users see only their own analyses
CREATE POLICY "analysis_select_own"
    ON public.analysis_records FOR SELECT
    USING (auth.uid() = user_id);

CREATE POLICY "analysis_insert_own"
    ON public.analysis_records FOR INSERT
    WITH CHECK (auth.uid() = user_id);

-- Doctors can read analyses for patients with appointments
CREATE POLICY "analysis_doctor_view"
    ON public.analysis_records FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.appointments a
            WHERE a.doctor_id = auth.uid()
              AND a.patient_id = analysis_records.user_id
        )
    );

-- Admin can manage all analysis sessions
CREATE POLICY "analysis_admin_all"
    ON public.analysis_records FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = auth.uid() AND p.role = 'admin'
        )
    );

-- ---------- FEEDBACK ----------
-- Doctors can insert feedback
CREATE POLICY "feedback_doctor_insert"
    ON public.feedback FOR INSERT
    WITH CHECK (auth.uid() = doctor_id);

-- Doctors see their own feedback
CREATE POLICY "feedback_doctor_select"
    ON public.feedback FOR SELECT
    USING (auth.uid() = doctor_id);

-- Users see feedback on their analyses
CREATE POLICY "feedback_user_select"
    ON public.feedback FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.analysis_records ar
            WHERE ar.id = feedback.analysis_id
              AND ar.user_id = auth.uid()
        )
    );

-- Admin can manage all feedback pieces
CREATE POLICY "feedback_admin_all"
    ON public.feedback FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM public.profiles p
            WHERE p.id = auth.uid() AND p.role = 'admin'
        )
    );

-- ============================================================
-- AUTO-CREATE PROFILE ON SIGNUP (trigger)
-- ============================================================
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER SET search_path = public
AS $$
BEGIN
    INSERT INTO public.profiles (id, phone, full_name)
    VALUES (
        NEW.id,
        NEW.phone,
        COALESCE(NEW.raw_user_meta_data->>'full_name', '')
    );
    RETURN NEW;
END;
$$;

-- Drop if exists to allow re-running
DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;

CREATE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW
    EXECUTE FUNCTION public.handle_new_user();

-- ============================================================
-- STORAGE BUCKET for analysis images
-- ============================================================
-- Run this separately in the Supabase dashboard or via:
-- INSERT INTO storage.buckets (id, name, public)
-- VALUES ('analysis-images', 'analysis-images', false);

-- Storage RLS: users can upload/read their own images
-- CREATE POLICY "images_user_upload"
--     ON storage.objects FOR INSERT
--     WITH CHECK (auth.uid()::text = (storage.foldername(name))[1]);
-- CREATE POLICY "images_user_read"
--     ON storage.objects FOR SELECT
--     USING (auth.uid()::text = (storage.foldername(name))[1]);
