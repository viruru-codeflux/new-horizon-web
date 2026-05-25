"use client";
import { useState, useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import ImageUploadZone from "@/components/analysis/ImageUploadZone";
import MetadataForm from "@/components/analysis/MetadataForm";
import AnalysisProgress from "@/components/analysis/AnalysisProgress";
import ResultsDashboard from "@/components/results/ResultsDashboard";
import ImageCaptureGuide from "@/components/analysis/ImageCaptureGuide";
import { api, type AnalysisResult, type HistoryEntry } from "@/lib/api";
import { useAuth } from "@/lib/auth";

type Stage = "upload" | "analyzing" | "results" | "error";

export default function AnalyzePage() {
  const { user } = useAuth();
  const [activeTab, setActiveTab] = useState<"upload" | "history">("upload");
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const [stage, setStage] = useState<Stage>("upload");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string>("");
  const [showGuide, setShowGuide] = useState(false);
  const [results, setResults] = useState<AnalysisResult | null>(null);
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    if (activeTab === "history" && user?.id) {
      setLoadingHistory(true);
      api.getHistory(50, 0)
        .then(res => setHistory(res.analyses))
        .catch(err => console.error("Failed to load history:", err))
        .finally(() => setLoadingHistory(false));
    }
  }, [activeTab, user?.id]);

  const handleSelectHistory = async (analysisId: string) => {
    try {
      setStage("analyzing");
      const analysisResult = await api.getAnalysis(analysisId);
      setImagePreview(analysisResult.image_url || "");
      setResults(analysisResult);
      setStage("results");
    } catch (err: unknown) {
      console.error("Failed to load past analysis:", err);
      const message = err instanceof Error ? err.message : "Failed to load past analysis.";
      setErrorMessage(message);
      setStage("error");
    }
  };

  // ── Handle image selection ──────────────────────────────────────────────
  const handleImageSelect = (file: File) => {
    // Client-side validation
    const validTypes = ["image/jpeg", "image/png", "image/webp", "image/heic"];
    if (!validTypes.includes(file.type)) {
      setErrorMessage("Please upload a JPG, PNG, WebP, or HEIC image.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setErrorMessage("Image must be under 10MB.");
      return;
    }
    setErrorMessage("");
    setImageFile(file);
    setImagePreview(URL.createObjectURL(file));
  };

  // ── Run analysis ───────────────────────────────────────────────────────
  const handleAnalyze = async () => {
    if (!imageFile) return;
    setStage("analyzing");

    try {
      // Collect metadata from the uncontrolled MetadataForm DOM elements
      const bodyLoc = (document.getElementById("body-loc") as HTMLSelectElement)?.value || "";
      const duration = (document.getElementById("duration") as HTMLSelectElement)?.value || "";
      const description = (document.getElementById("desc") as HTMLTextAreaElement)?.value || "";
      const checkboxes = document.querySelectorAll<HTMLInputElement>(
        'input[type="checkbox"]:checked'
      );
      const familyHistory = Array.from(checkboxes).map((cb) => {
        // Get the text label next to the checkbox
        return cb.parentElement?.textContent?.trim() || "";
      });

      const metadata: Record<string, unknown> = {
        body_location: bodyLoc,
        duration,
        description,
        family_history: familyHistory,
      };

      // Add user_id if authenticated
      if (user?.id) {
        metadata.user_id = user.id;
      }

      const analysisResult = await api.analyze(imageFile, metadata);

      setResults(analysisResult);
      setStage("results");
    } catch (err: unknown) {
      console.error("Analysis failed:", err);
      const message = err instanceof Error ? err.message : "Analysis failed. Please try again.";
      setErrorMessage(message);
      setStage("error");
    }
  };

  // ── Reset to start ─────────────────────────────────────────────────────
  const handleReset = () => {
    setStage("upload");
    setImageFile(null);
    setImagePreview("");
    setResults(null);
    setErrorMessage("");
  };

  return (
    <div className="min-h-screen">
      {/* Header */}
      <div className="px-6 lg:px-16 py-8 border-b border-outline-variant/20">
        <h1 className="text-2xl lg:text-3xl font-display text-navy">
          {stage === "upload"
            ? "New Analysis"
            : stage === "analyzing"
              ? "Analyzing..."
              : stage === "results"
                ? "Analysis Results"
                : "Analysis Error"}
        </h1>
        <p className="text-sm text-on-surface/60 mt-1">
          {stage === "upload"
            ? "Upload a clear photo of the affected skin area"
            : stage === "analyzing"
              ? "Please wait while we process your image"
              : stage === "results"
                ? "Review your AI-assisted analysis"
                : "Something went wrong during analysis"}
        </p>
      </div>

      {stage === "upload" && user && (
        <div className="px-6 lg:px-16 mt-6">
          <div className="flex space-x-4 border-b border-outline-variant/30">
            <button
              onClick={() => setActiveTab("upload")}
              className={`pb-3 font-semibold text-sm transition-all relative ${
                activeTab === "upload" ? "text-teal" : "text-on-surface/50 hover:text-on-surface"
              }`}
            >
              Upload Scan
              {activeTab === "upload" && (
                <motion.div layoutId="tab-indicator" className="absolute bottom-0 left-0 right-0 h-0.5 bg-teal" />
              )}
            </button>
            <button
              onClick={() => setActiveTab("history")}
              className={`pb-3 font-semibold text-sm transition-all relative ${
                activeTab === "history" ? "text-teal" : "text-on-surface/50 hover:text-on-surface"
              }`}
            >
              My Reports
              {activeTab === "history" && (
                <motion.div layoutId="tab-indicator" className="absolute bottom-0 left-0 right-0 h-0.5 bg-teal" />
              )}
            </button>
          </div>
        </div>
      )}

      <AnimatePresence mode="wait">
        {/* ── STAGE 1: Upload ── */}
        {stage === "upload" && (
          <motion.div
            key="upload"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.4 }}
            className="px-6 lg:px-16 py-8"
          >
            {activeTab === "upload" ? (
              <div className="grid lg:grid-cols-5 gap-8 max-w-6xl">
                {/* Upload zone — takes 3 cols */}
                <div className="lg:col-span-3 space-y-6">
                  <ImageUploadZone
                    onSelect={handleImageSelect}
                    preview={imagePreview}
                    onShowGuide={() => setShowGuide(true)}
                  />

                  {/* Error message */}
                  {errorMessage && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      className="p-3 bg-error-container rounded-lg text-sm text-error"
                    >
                      ⚠️ {errorMessage}
                    </motion.div>
                  )}

                  {/* Tips */}
                  <div className="grid grid-cols-3 gap-3">
                    {[
                      { icon: "💡", text: "Good lighting" },
                      { icon: "📏", text: "15-20cm away" },
                      { icon: "🎯", text: "Center lesion" },
                    ].map((t) => (
                      <div
                        key={t.text}
                        className="flex items-center gap-2 bg-surface-container-low rounded-lg px-3 py-2 text-xs text-on-surface/70"
                      >
                        <span>{t.icon}</span>
                        <span>{t.text}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Metadata form — takes 2 cols */}
                <div className="lg:col-span-2">
                  <MetadataForm />
                  <button
                    onClick={handleAnalyze}
                    disabled={!imageFile}
                    className={`w-full mt-6 py-4 rounded-md font-bold text-lg transition-all duration-300 ${
                      imageFile
                        ? "btn-primary"
                        : "bg-surface-container text-on-surface/30 cursor-not-allowed"
                    }`}
                  >
                    {imageFile ? "Analyze Now →" : "Upload an image first"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="max-w-6xl">
                {loadingHistory ? (
                  <div className="py-12 text-center text-on-surface/50">Loading history...</div>
                ) : history.length === 0 ? (
                  <div className="py-12 text-center text-on-surface/50 bg-surface-container-low rounded-xl">
                    No past reports found.
                  </div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {history.map((h) => (
                      <div
                        key={h.analysis_id}
                        onClick={() => handleSelectHistory(h.analysis_id)}
                        className="card p-4 cursor-pointer hover:border-teal transition-all flex flex-col items-start space-y-3"
                      >
                        <div className="w-full h-40 bg-surface-container rounded-md overflow-hidden relative">
                          {h.image_url ? (
                            <img src={h.image_url} alt="Scan" className="w-full h-full object-cover" />
                          ) : (
                            <div className="w-full h-full flex items-center justify-center text-on-surface/30">No Image</div>
                          )}
                        </div>
                        <div className="flex-1 w-full">
                          <h3 className="font-semibold text-navy truncate">{h.top_prediction || "Unknown Condition"}</h3>
                          <div className="flex justify-between items-center mt-2">
                            <span className="text-xs text-on-surface/60">
                              {new Date(h.timestamp).toLocaleDateString()}
                            </span>
                            <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                              h.risk_level === 'URGENT' ? 'bg-error text-white' :
                              h.risk_level === 'HIGH' ? 'bg-orange-500 text-white' :
                              h.risk_level === 'MEDIUM' ? 'bg-yellow-500 text-white' :
                              'bg-green-500 text-white'
                            }`}>
                              {h.risk_level}
                            </span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {showGuide && <ImageCaptureGuide onClose={() => setShowGuide(false)} />}
          </motion.div>
        )}

        {/* ── STAGE 2: Analyzing ── */}
        {stage === "analyzing" && (
          <motion.div
            key="analyzing"
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.96 }}
            transition={{ duration: 0.4 }}
            className="px-6 lg:px-16 py-16 flex justify-center"
          >
            <AnalysisProgress imagePreview={imagePreview} />
          </motion.div>
        )}

        {/* ── STAGE 3: Results ── */}
        {stage === "results" && results && (
          <motion.div
            key="results"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.5 }}
            className="px-6 lg:px-16 py-8"
          >
            <ResultsDashboard results={results} imagePreview={imagePreview} />

            {/* Analyze Again button */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.8 }}
              className="mt-6 text-center"
            >
              <button
                onClick={handleReset}
                className="px-6 py-3 text-sm text-teal hover:text-teal-dark font-semibold border border-teal/30 rounded-xl hover:bg-teal/5 transition-all"
              >
                ← Analyze Another Image
              </button>
            </motion.div>
          </motion.div>
        )}

        {/* ── ERROR State ── */}
        {stage === "error" && (
          <motion.div
            key="error"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="px-6 lg:px-16 py-16 flex justify-center"
          >
            <div className="max-w-md text-center space-y-6">
              <motion.div
                initial={{ scale: 0 }}
                animate={{ scale: 1 }}
                transition={{ type: "spring", damping: 15, delay: 0.1 }}
                className="text-6xl"
              >
                ⚠️
              </motion.div>
              <h2 className="text-xl font-display font-semibold text-navy">
                Analysis Failed
              </h2>
              <p className="text-sm text-on-surface/60">{errorMessage}</p>
              <button
                onClick={handleReset}
                className="btn-primary px-8 py-3 text-base"
              >
                Try Again
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
