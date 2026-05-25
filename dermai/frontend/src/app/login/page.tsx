"use client";

import { useState, useEffect, useCallback, useRef, Suspense } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { useAuth } from "@/lib/auth";
import { api } from "@/lib/api";

// ── Country codes ───────────────────────────────────────
const COUNTRY_CODES = [
  { code: "+91", country: "IN", flag: "🇮🇳", label: "India" },
  { code: "+1",  country: "US", flag: "🇺🇸", label: "United States" },
  { code: "+44", country: "GB", flag: "🇬🇧", label: "United Kingdom" },
  { code: "+61", country: "AU", flag: "🇦🇺", label: "Australia" },
  { code: "+49", country: "DE", flag: "🇩🇪", label: "Germany" },
  { code: "+33", country: "FR", flag: "🇫🇷", label: "France" },
  { code: "+81", country: "JP", flag: "🇯🇵", label: "Japan" },
  { code: "+86", country: "CN", flag: "🇨🇳", label: "China" },
  { code: "+971",country: "AE", flag: "🇦🇪", label: "UAE" },
  { code: "+65", country: "SG", flag: "🇸🇬", label: "Singapore" },
  { code: "+82", country: "KR", flag: "🇰🇷", label: "South Korea" },
  { code: "+55", country: "BR", flag: "🇧🇷", label: "Brazil" },
];

const OTP_LENGTH = 6;
const RESEND_SECONDS = 60;
const MAX_ATTEMPTS = 5;

function LoginContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const redirectTo = searchParams.get("redirect") || "/dashboard";
  const { isAuthenticated, loading, user } = useAuth();
  const role = user?.role;

  // ── State ─────────────────────────────────────────────
  const [step, setStep] = useState<"phone" | "otp">("phone");
  const [roleType, setRoleType] = useState<"user" | "doctor" | "admin">("user");
  const [selectedCountry, setSelectedCountry] = useState(COUNTRY_CODES[0]);
  const [showCountryPicker, setShowCountryPicker] = useState(false);
  const [phoneNumber, setPhoneNumber] = useState("");
  const [error, setError] = useState("");
  const [otpError, setOtpError] = useState(false);
  const [otpDigits, setOtpDigits] = useState<string[]>(Array(OTP_LENGTH).fill(""));
  const [sending, setSending] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [resendTimer, setResendTimer] = useState(0);
  const [attempts, setAttempts] = useState(0);
  const otpRefs = useRef<(HTMLInputElement | null)[]>([]);
  // Guard against double-submit from auto-verify effect
  const verifyingRef = useRef(false);

  // ── Redirect if already authenticated ─────────────────
  useEffect(() => {
    if (isAuthenticated && role) {
      router.push(role === "doctor" ? "/doctor" : redirectTo);
    }
  }, [isAuthenticated, role, router, redirectTo]);

  // ── Resend countdown ──────────────────────────────────
  useEffect(() => {
    if (resendTimer <= 0) return;
    const interval = setInterval(() => {
      setResendTimer((t) => (t <= 1 ? 0 : t - 1));
    }, 1000);
    return () => clearInterval(interval);
  }, [resendTimer]);

  // ── Full E.164 phone ──────────────────────────────────
  const fullPhone = `${selectedCountry.code}${phoneNumber.replace(/\D/g, "")}`;

  // ── Masked phone for step 2 ───────────────────────────
  const maskedPhone = (() => {
    const digits = phoneNumber.replace(/\D/g, "");
    if (digits.length <= 4) return `${selectedCountry.code} ${digits}`;
    const visible = digits.slice(-4);
    const hidden = "•".repeat(digits.length - 4);
    return `${selectedCountry.code} ${hidden}${visible}`;
  })();

  // ── Get OTP string from digits array ──────────────────
  const getOtpString = useCallback(() => otpDigits.join(""), [otpDigits]);

  // ── Send OTP ──────────────────────────────────────────
  const handleSendOtp = async () => {
    setError("");

    const digits = phoneNumber.replace(/\D/g, "");
    if (digits.length < 6 || digits.length > 15) {
      setError("Please enter a valid phone number");
      return;
    }

    setSending(true);
    try {
      await api.sendOtp(fullPhone);
      setStep("otp");
      setOtpDigits(Array(OTP_LENGTH).fill(""));
      setResendTimer(RESEND_SECONDS);
      setAttempts(0);
      setError("");
      setOtpError(false);
      // Focus first OTP input after transition
      setTimeout(() => otpRefs.current[0]?.focus(), 100);
    } catch (err: any) {
      setError(err?.message || "Failed to send OTP. Please try again.");
    } finally {
      setSending(false);
    }
  };

  // ── Verify OTP ────────────────────────────────────────
  const handleVerify = useCallback(async (code: string) => {
    // Guard: prevent double submission
    if (verifyingRef.current) return;
    if (code.length !== OTP_LENGTH) return;

    if (attempts >= MAX_ATTEMPTS) {
      setError("Too many attempts. Please request a new code.");
      return;
    }

    setError("");
    setOtpError(false);
    setVerifying(true);
    verifyingRef.current = true;

    try {
      const result = await api.verifyOtp(fullPhone, code);

      if (result.is_new_user) {
        if (roleType === "doctor") {
          setError("Doctors cannot self-register. Contact the Administrator.");
          verifyingRef.current = false;
          return;
        }
        router.push(`/register?role=${roleType}`);
      } else {
        const targetPath =
          result.role === "admin" ? "/admin/dashboard" :
          result.role === "doctor" ? "/doctor" :
          redirectTo;
        router.push(targetPath);
      }
    } catch (err: any) {
      setAttempts((a) => a + 1);
      setOtpError(true);
      setOtpDigits(Array(OTP_LENGTH).fill(""));
      setError(err?.message || "Invalid code. Please check and try again.");
      verifyingRef.current = false;
      // Clear error animation after shake
      setTimeout(() => setOtpError(false), 600);
      // Refocus first input
      setTimeout(() => otpRefs.current[0]?.focus(), 100);
    } finally {
      setVerifying(false);
    }
  }, [fullPhone, attempts, router, redirectTo]);

  // ── Auto-verify when all digits filled ────────────────
  useEffect(() => {
    const code = otpDigits.join("");
    if (code.length === OTP_LENGTH && !verifyingRef.current) {
      handleVerify(code);
    }
  }, [otpDigits, handleVerify]);

  // ── OTP input handlers ────────────────────────────────
  const handleOtpChange = useCallback((index: number, value: string) => {
    // Only accept single digits
    if (value && !/^\d$/.test(value)) return;
    // Don't allow changes while verifying
    if (verifyingRef.current) return;

    setOtpDigits(prev => {
      const next = [...prev];
      next[index] = value;
      return next;
    });

    // Auto-advance to next input
    if (value && index < OTP_LENGTH - 1) {
      otpRefs.current[index + 1]?.focus();
    }
  }, []);

  const handleOtpKeyDown = useCallback((index: number, e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Backspace") {
      if (!otpDigits[index] && index > 0) {
        e.preventDefault();
        setOtpDigits(prev => {
          const next = [...prev];
          next[index - 1] = "";
          return next;
        });
        otpRefs.current[index - 1]?.focus();
      }
    } else if (e.key === "ArrowLeft" && index > 0) {
      otpRefs.current[index - 1]?.focus();
    } else if (e.key === "ArrowRight" && index < OTP_LENGTH - 1) {
      otpRefs.current[index + 1]?.focus();
    }
  }, [otpDigits]);

  const handleOtpPaste = useCallback((e: React.ClipboardEvent<HTMLInputElement>) => {
    e.preventDefault();
    const pasted = e.clipboardData.getData("text").replace(/\D/g, "").slice(0, OTP_LENGTH);
    if (!pasted) return;

    const newDigits = Array(OTP_LENGTH).fill("");
    for (let i = 0; i < pasted.length; i++) {
      newDigits[i] = pasted[i];
    }
    setOtpDigits(newDigits);

    // Focus the next empty input or the last one
    const focusIdx = Math.min(pasted.length, OTP_LENGTH - 1);
    otpRefs.current[focusIdx]?.focus();
  }, []);

  // ── Resend OTP ────────────────────────────────────────
  const handleResend = async () => {
    setError("");
    setOtpError(false);
    setOtpDigits(Array(OTP_LENGTH).fill(""));
    verifyingRef.current = false;
    setSending(true);
    try {
      await api.sendOtp(fullPhone);
      setResendTimer(RESEND_SECONDS);
      setAttempts(0);
      setTimeout(() => otpRefs.current[0]?.focus(), 100);
    } catch (err: any) {
      setError(err?.message || "Failed to resend. Please try again.");
    } finally {
      setSending(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="animate-pulse-soft text-teal font-display text-2xl">
          DermAI
        </div>
      </div>
    );
  }

  const themes = {
    user: {
      bg: "linear-gradient(145deg, #1B2838 0%, #00535B 50%, #006D77 100%)",
      accent: "#006D77",
      glow: "#E29578",
      label: "Patient Portal"
    },
    doctor: {
      bg: "linear-gradient(145deg, #0F172A 0%, #1E293B 50%, #334155 100%)",
      accent: "#3B82F6",
      glow: "#60A5FA",
      label: "Medical Professional"
    },
    admin: {
      bg: "linear-gradient(145deg, #020617 0%, #0F172A 50%, #1E1B4B 100%)",
      accent: "#10B981",
      glow: "#34D399",
      label: "DermAI Guard"
    }
  };

  const activeTheme = themes[roleType];

  return (
    <div className="flex items-center justify-center min-h-screen px-4 py-8 transition-all duration-700"
         style={{ background: activeTheme.bg }}>

      {/* Decorative background circles */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-32 -right-32 w-96 h-96 rounded-full opacity-10"
             style={{ background: "radial-gradient(circle, #E29578 0%, transparent 70%)" }} />
        <div className="absolute -bottom-48 -left-48 w-[500px] h-[500px] rounded-full opacity-8"
             style={{ background: "radial-gradient(circle, #006D77 0%, transparent 70%)" }} />
      </div>

      <motion.div
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="relative w-full max-w-md"
      >
        {/* Card */}
        <div className="rounded-2xl p-8 sm:p-10"
             style={{
               background: "rgba(255,255,255,0.97)",
               backdropFilter: "blur(20px)",
               boxShadow: "0 25px 50px rgba(0,0,0,0.25), 0 0 1px rgba(0,0,0,0.1)",
             }}>

          {/* Role Selector */}
          <div className="flex p-1 mb-8 rounded-xl bg-slate-100/50 backdrop-blur-sm border border-slate-200">
            {(['user', 'doctor', 'admin'] as const).map((r) => (
              <button
                key={r}
                onClick={() => setRoleType(r)}
                className={`flex-1 py-2 text-xs font-bold rounded-lg transition-all duration-300 capitalize
                          ${roleType === r ? 'bg-white shadow-sm text-navy scale-105' : 'text-slate-500 hover:text-navy'}`}
              >
                {r}
              </button>
            ))}
          </div>

          {/* Logo */}
          <div className="text-center mb-8">
            <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl mb-4"
                 style={{ background: `linear-gradient(135deg, ${activeTheme.accent} 0%, #00535B 100%)` }}>
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2"
                   strokeLinecap="round" strokeLinejoin="round">
                {roleType === 'admin' ? (
                  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                ) : roleType === 'doctor' ? (
                  <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
                ) : (
                  <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
                )}
              </svg>
            </div>
            <h1 className="text-2xl font-display text-navy">{activeTheme.label}</h1>
            <p className="text-sm mt-1" style={{ color: "#6F797A" }}>
              {roleType === 'admin' ? 'System Management Interface' : 'AI-powered skin health analysis'}
            </p>
          </div>

          <AnimatePresence mode="wait">
            {/* ── STEP 1: Phone Input ─────────────────── */}
            {step === "phone" && (
              <motion.div
                key="phone-step"
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 20 }}
                transition={{ duration: 0.3 }}
              >
                <label className="block text-sm font-semibold mb-2"
                       style={{ fontFamily: "var(--font-label)", color: "#1A1C1B" }}>
                  Phone Number
                </label>

                <div className="flex gap-2 mb-4">
                  {/* Country code selector */}
                  <div className="relative">
                    <button
                      type="button"
                      onClick={() => setShowCountryPicker(!showCountryPicker)}
                      className="flex items-center gap-1.5 px-3 h-[50px] rounded-xl border-2 border-transparent
                                 hover:border-teal/20 transition-colors text-sm font-medium"
                      style={{ background: "var(--color-surface-container-lowest)" }}
                      id="country-selector"
                    >
                      <span className="text-lg">{selectedCountry.flag}</span>
                      <span>{selectedCountry.code}</span>
                      <svg width="12" height="12" viewBox="0 0 12 12" fill="none"
                           className={`transition-transform ${showCountryPicker ? 'rotate-180' : ''}`}>
                        <path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" strokeWidth="1.5"
                              strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>

                    {/* Dropdown */}
                    <AnimatePresence>
                      {showCountryPicker && (
                        <motion.div
                          initial={{ opacity: 0, y: -8 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, y: -8 }}
                          className="absolute top-full left-0 mt-1 w-56 rounded-xl shadow-lg z-50
                                     max-h-48 overflow-y-auto border"
                          style={{
                            background: "white",
                            borderColor: "var(--color-outline-variant)",
                          }}
                        >
                          {COUNTRY_CODES.map((c) => (
                            <button
                              key={c.code}
                              className="flex items-center gap-2 w-full px-3 py-2.5 text-sm
                                         hover:bg-teal/5 transition-colors text-left"
                              onClick={() => {
                                setSelectedCountry(c);
                                setShowCountryPicker(false);
                              }}
                            >
                              <span className="text-lg">{c.flag}</span>
                              <span className="font-medium">{c.label}</span>
                              <span className="ml-auto text-xs" style={{ color: "#6F797A" }}>
                                {c.code}
                              </span>
                            </button>
                          ))}
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>

                  {/* Phone input */}
                  <input
                    type="tel"
                    id="phone-input"
                    value={phoneNumber}
                    onChange={(e) => {
                      setPhoneNumber(e.target.value.replace(/[^\d\s-]/g, ""));
                      setError("");
                    }}
                    placeholder="98765 43210"
                    className="flex-1 h-[50px] px-4 rounded-xl border-2 border-transparent
                               outline-none transition-all text-base font-medium"
                    style={{
                      background: "var(--color-surface-container-lowest)",
                      fontFamily: "var(--font-sans)",
                    }}
                    onFocus={(e) => (e.target.style.borderColor = "#006D77")}
                    onBlur={(e) => (e.target.style.borderColor = "transparent")}
                    onKeyDown={(e) => e.key === "Enter" && handleSendOtp()}
                    autoComplete="tel"
                    autoFocus
                  />
                </div>

                {/* Error */}
                <AnimatePresence>
                  {error && (
                    <motion.p
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      exit={{ opacity: 0, height: 0 }}
                      className="text-sm mb-3 font-medium"
                      style={{ color: "var(--color-risk-urgent)" }}
                    >
                      {error}
                    </motion.p>
                  )}
                </AnimatePresence>

                {/* Send OTP button */}
                <button
                  onClick={handleSendOtp}
                  disabled={sending || !phoneNumber.replace(/\D/g, "")}
                  id="send-otp-btn"
                  className="w-full h-[50px] rounded-xl text-white font-semibold text-base
                             transition-all disabled:opacity-50 disabled:cursor-not-allowed
                             cursor-pointer"
                  style={{
                    background: "linear-gradient(135deg, #00535B 0%, #006D77 100%)",
                    boxShadow: "0 4px 16px rgba(0,109,119,0.3)",
                  }}
                >
                  {sending ? (
                    <span className="flex items-center justify-center gap-2">
                      <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24" fill="none">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor"
                              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                      </svg>
                      Sending…
                    </span>
                  ) : (
                    "Send Verification Code"
                  )}
                </button>

                <p className="text-xs text-center mt-4" style={{ color: "#6F797A" }}>
                  We&apos;ll send a {OTP_LENGTH}-digit code to your phone via SMS
                </p>
              </motion.div>
            )}

            {/* ── STEP 2: OTP Input ───────────────────── */}
            {step === "otp" && (
              <motion.div
                key="otp-step"
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -20 }}
                transition={{ duration: 0.3 }}
              >
                {/* Back button */}
                <button
                  onClick={() => {
                    setStep("phone");
                    setError("");
                    setOtpError(false);
                    setOtpDigits(Array(OTP_LENGTH).fill(""));
                    setAttempts(0);
                    verifyingRef.current = false;
                  }}
                  className="flex items-center gap-1 text-sm font-medium mb-4 cursor-pointer
                             hover:text-teal transition-colors"
                  style={{ color: "#6F797A" }}
                  disabled={verifying}
                >
                  <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                    <path d="M10 12L6 8L10 4" stroke="currentColor" strokeWidth="1.5"
                          strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                  Change number
                </button>

                <p className="text-sm mb-1 font-medium" style={{ color: "#1A1C1B" }}>
                  Enter verification code
                </p>
                <p className="text-xs mb-5" style={{ color: "#6F797A" }}>
                  Sent to <span className="font-semibold text-teal">{maskedPhone}</span>
                </p>

                {/* OTP Digit Boxes */}
                <div
                  role="group"
                  aria-label="OTP verification code"
                  style={{ display: 'flex', gap: 10, justifyContent: 'center', marginBottom: 20 }}
                >
                  {Array.from({ length: OTP_LENGTH }).map((_, i) => {
                    const digit = otpDigits[i] || '';
                    const isDisabled = verifying || verifyingRef.current;
                    return (
                      <input
                        key={i}
                        ref={(el) => { otpRefs.current[i] = el; }}
                        type="text"
                        inputMode="numeric"
                        pattern="[0-9]"
                        maxLength={1}
                        value={digit}
                        disabled={isDisabled}
                        autoFocus={i === 0}
                        onChange={(e) => handleOtpChange(i, e.target.value)}
                        onKeyDown={(e) => handleOtpKeyDown(i, e)}
                        onPaste={handleOtpPaste}
                        onFocus={(e) => e.target.select()}
                        style={{
                          width: 48,
                          height: 56,
                          textAlign: 'center' as const,
                          fontSize: 22,
                          fontWeight: 700,
                          borderRadius: 12,
                          border: `2px solid ${otpError ? '#D32F2F' : digit ? '#006D77' : '#D1D5DB'}`,
                          outline: 'none',
                          background: isDisabled ? '#F3F4F6' : otpError ? '#FFF5F5' : '#FFFFFF',
                          color: otpError ? '#D32F2F' : '#1A1C1B',
                          transition: 'all 0.2s ease',
                          caretColor: '#006D77',
                          boxShadow: digit ? '0 0 0 3px rgba(0,109,119,0.08)' : 'none',
                          opacity: isDisabled ? 0.7 : 1,
                          cursor: isDisabled ? 'not-allowed' : 'text',
                        }}
                        aria-label={`Digit ${i + 1} of ${OTP_LENGTH}`}
                      />
                    );
                  })}
                </div>

                {/* Attempt counter */}
                {attempts > 0 && (
                  <p className="text-xs text-center mb-2" style={{ color: "#6F797A" }}>
                    {MAX_ATTEMPTS - attempts} attempt{MAX_ATTEMPTS - attempts !== 1 ? 's' : ''} remaining
                  </p>
                )}

                {/* Error */}
                <AnimatePresence>
                  {error && (
                    <motion.p
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      exit={{ opacity: 0, height: 0 }}
                      className="text-sm mb-3 font-medium text-center"
                      style={{ color: "var(--color-risk-urgent)" }}
                    >
                      {error}
                    </motion.p>
                  )}
                </AnimatePresence>

                {/* Verifying indicator */}
                {verifying && (
                  <div className="flex items-center justify-center gap-2 mb-3">
                    <svg className="animate-spin h-5 w-5 text-teal" viewBox="0 0 24 24" fill="none">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor"
                            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    <span className="text-sm text-teal font-medium">Verifying…</span>
                  </div>
                )}

                {/* Resend */}
                <div className="text-center mt-4">
                  {resendTimer > 0 ? (
                    <p className="text-xs" style={{ color: "#6F797A" }}>
                      Resend code in{" "}
                      <span className="font-semibold text-teal">
                        {Math.floor(resendTimer / 60)}:{String(resendTimer % 60).padStart(2, "0")}
                      </span>
                    </p>
                  ) : (
                    <button
                      onClick={handleResend}
                      disabled={sending}
                      className="text-sm font-semibold text-teal hover:underline cursor-pointer
                                 disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      Resend Code
                    </button>
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Footer */}
          <div className="mt-8 pt-6" style={{ borderTop: "1px solid var(--color-surface-dim)" }}>
            <p className="text-[10px] text-center leading-relaxed" style={{ color: "#6F797A" }}>
              By continuing, you agree to DermAI&apos;s{" "}
              <span className="underline cursor-pointer">Terms of Service</span> and{" "}
              <span className="underline cursor-pointer">Privacy Policy</span>.
              DermAI is not a substitute for professional medical diagnosis.
            </p>
          </div>
        </div>

        {/* Trust badges */}
        <div className="flex items-center justify-center gap-4 mt-6">
          {["HIPAA", "256-bit SSL", "SOC 2"].map((badge) => (
            <span key={badge} className="text-[10px] font-semibold tracking-wider uppercase
                                          px-2.5 py-1 rounded-full"
                  style={{
                    background: "rgba(255,255,255,0.1)",
                    color: "rgba(255,255,255,0.6)",
                    fontFamily: "var(--font-label)",
                  }}>
              {badge}
            </span>
          ))}
        </div>
      </motion.div>
    </div>
  );
}

export default function LoginPage() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-screen">
        <div className="animate-pulse-soft text-teal font-display text-2xl">DermAI</div>
      </div>
    }>
      <LoginContent />
    </Suspense>
  );
}
