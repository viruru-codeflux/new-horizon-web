"use client";

export default function DisclaimerBanner() {
  return (
    <div className="bg-coral-container/60 border border-coral/20 rounded-xl p-4 flex items-start gap-3" role="alert">
      <span className="text-lg flex-shrink-0">⚕️</span>
      <div>
        <p className="text-sm font-semibold text-coral-dark">Important Disclaimer</p>
        <p className="text-xs text-coral-dark/80 mt-1 leading-relaxed">
          DermAI provides AI-assisted analysis for <strong>awareness purposes only</strong>. This is <strong>NOT a medical diagnosis</strong>.
          AI predictions may be inaccurate or incomplete. Always consult a qualified dermatologist or healthcare professional
          for proper diagnosis, treatment recommendations, and medical advice. Do not delay seeking medical attention based on AI results.
        </p>
      </div>
    </div>
  );
}
