"use client";
import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";

interface Props {
  onSelect: (file: File) => void;
  preview: string;
  onShowGuide: () => void;
}

export default function ImageUploadZone({ onSelect, preview, onShowGuide }: Props) {
  const onDrop = useCallback((accepted: File[]) => {
    if (accepted.length > 0) onSelect(accepted[0]);
  }, [onSelect]);

  const { getRootProps, getInputProps, isDragActive, fileRejections } = useDropzone({
    onDrop, accept: { "image/*": [".jpg", ".jpeg", ".png", ".webp", ".heic"] },
    maxSize: 10 * 1024 * 1024, multiple: false,
  });

  return (
    <div>
      <div {...getRootProps()}
        className={`relative border-2 border-dashed rounded-xl transition-all duration-300 cursor-pointer overflow-hidden
          ${isDragActive ? "border-teal bg-teal/5 scale-[1.02]" : "border-outline-variant hover:border-teal hover:shadow-glow"}
          ${preview ? "aspect-auto" : "aspect-[4/3]"}`}>
        <input {...getInputProps()} aria-label="Upload skin photo" />

        <AnimatePresence mode="wait">
          {preview ? (
            <motion.div key="preview" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
              className="relative">
              <img src={preview} alt="Selected image" className="w-full rounded-lg object-contain max-h-[500px]" />
              <div className="absolute inset-0 bg-gradient-to-t from-navy/40 to-transparent rounded-lg" />
              <div className="absolute bottom-4 left-4 right-4 flex justify-between items-center">
                <span className="text-white text-sm font-medium bg-navy/60 backdrop-blur-sm rounded px-3 py-1">
                  ✓ Image selected
                </span>
                <span className="text-white/70 text-xs bg-navy/60 backdrop-blur-sm rounded px-2 py-1">
                  Click to change
                </span>
              </div>
            </motion.div>
          ) : (
            <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
              className="flex flex-col items-center justify-center h-full p-8 text-center">
              <motion.div animate={isDragActive ? { scale: 1.2 } : { scale: 1 }}
                className="w-16 h-16 rounded-2xl bg-teal/10 flex items-center justify-center text-3xl mb-4">
                📸
              </motion.div>
              <p className="text-lg font-semibold text-navy mb-1">
                {isDragActive ? "Drop your photo here" : "Upload or drag photo"}
              </p>
              <p className="text-sm text-on-surface/50 mb-4">JPG, PNG, WEBP, HEIC • Max 10MB</p>
              <p className="text-xs text-teal cursor-pointer hover:underline" onClick={(e) => { e.stopPropagation(); onShowGuide(); }}>
                📖 View capture guidelines
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {fileRejections.length > 0 && (
        <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }}
          className="mt-2 p-3 bg-error-container rounded-lg text-sm text-error">
          ⚠️ {fileRejections[0]?.errors[0]?.message || "Invalid file"}
        </motion.div>
      )}
    </div>
  );
}
