"use client";
import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { API } from "@/lib/api";

interface DoctorProfile {
  id: string;
  full_name: string | null;
  phone: string | null;
  specialization: string | null;
  license_number: string | null;
  bio: string | null;
  clinic_name: string | null;
  clinic_address: string | null;
  city: string | null;
  is_verified: boolean;
  rating: number;
  available_slots: string[] | null;
  experience_years: number | null;
}

export default function DoctorProfilePage() {
  const [profile, setProfile] = useState<DoctorProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  // Form state
  const [bio, setBio] = useState("");
  const [clinicName, setClinicName] = useState("");
  const [clinicAddress, setClinicAddress] = useState("");
  const [city, setCity] = useState("");
  const [slots, setSlots] = useState<string[]>([]);
  const [newSlot, setNewSlot] = useState("");

  useEffect(() => {
    (async () => {
      try {
        const res = await API.get("/api/v1/doctor/profile");
        if (res.ok) {
          const data = await res.json();
          setProfile(data);
          setBio(data.bio || "");
          setClinicName(data.clinic_name || "");
          setClinicAddress(data.clinic_address || "");
          setCity(data.city || "");
          setSlots(data.available_slots || []);
        }
      } catch {
        console.error("Failed to load profile");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const addSlot = () => {
    if (!newSlot.trim() || slots.includes(newSlot)) return;
    setSlots([...slots, newSlot]);
    setNewSlot("");
  };

  const removeSlot = (slot: string) => {
    setSlots(slots.filter((s) => s !== slot));
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const res = await API.patch("/api/v1/doctor/profile", {
        bio: bio || null,
        clinic_name: clinicName || null,
        clinic_address: clinicAddress || null,
        city: city || null,
        available_slots: slots,
      });
      if (res.ok) {
        setSaved(true);
        setTimeout(() => setSaved(false), 2000);
      }
    } catch {
      console.error("Failed to save profile");
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-navy flex items-center justify-center">
        <div className="w-10 h-10 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-navy p-6 lg:p-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="mb-8"
      >
        <h1 className="text-3xl font-display font-bold text-white">
          My Profile
        </h1>
        <p className="text-white/50 mt-1">
          Manage your professional profile and availability
        </p>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left — Read-only info card */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="rounded-2xl bg-white/[0.04] border border-white/10 p-6"
        >
          <div className="flex flex-col items-center text-center">
            <div className="w-20 h-20 rounded-full bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center text-3xl mb-4 shadow-lg shadow-indigo-500/30">
              🩺
            </div>
            <h2 className="text-xl font-display font-bold text-white">
              {profile?.full_name || "Doctor"}
            </h2>
            <p className="text-indigo-300 text-sm font-medium mt-1">
              {profile?.specialization || "General"}
            </p>
            <p className="text-white/40 text-xs mt-1">
              License: {profile?.license_number || "N/A"}
            </p>

            <div className="flex items-center gap-2 mt-4">
              <span
                className={`px-3 py-1 rounded-full text-xs font-bold ${
                  profile?.is_verified
                    ? "bg-emerald-500/20 text-emerald-400"
                    : "bg-amber-500/20 text-amber-400"
                }`}
              >
                {profile?.is_verified ? "✓ Verified" : "⏳ Pending"}
              </span>
              <span className="px-3 py-1 rounded-full text-xs font-bold bg-yellow-500/20 text-yellow-400">
                ⭐ {profile?.rating?.toFixed(1) || "0.0"}
              </span>
            </div>

            <div className="mt-4 pt-4 border-t border-white/5 w-full">
              <p className="text-white/30 text-xs uppercase tracking-wider font-semibold mb-1">
                Experience
              </p>
              <p className="text-white/70 text-sm">
                {profile?.experience_years ?? 0} years
              </p>
            </div>
          </div>
        </motion.div>

        {/* Right — Editable sections */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.15 }}
          className="lg:col-span-2 space-y-6"
        >
          {/* Bio & Clinic Info */}
          <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-6 space-y-5">
            <h3 className="text-sm font-semibold text-white/60 uppercase tracking-wider">
              Professional Info
            </h3>

            <div>
              <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                Bio
              </label>
              <textarea
                value={bio}
                onChange={(e) => setBio(e.target.value)}
                placeholder="Tell patients about yourself…"
                rows={3}
                className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm resize-none"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                  Clinic Name
                </label>
                <input
                  type="text"
                  value={clinicName}
                  onChange={(e) => setClinicName(e.target.value)}
                  placeholder="Your clinic name"
                  className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm"
                />
              </div>
              <div>
                <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                  City
                </label>
                <input
                  type="text"
                  value={city}
                  onChange={(e) => setCity(e.target.value)}
                  placeholder="City"
                  className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm"
                />
              </div>
            </div>

            <div>
              <label className="block text-white/60 text-xs font-semibold mb-1 uppercase tracking-wider">
                Clinic Address
              </label>
              <input
                type="text"
                value={clinicAddress}
                onChange={(e) => setClinicAddress(e.target.value)}
                placeholder="Full clinic address"
                className="w-full px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white placeholder-white/30 focus:outline-none focus:border-indigo-500/40 text-sm"
              />
            </div>
          </div>

          {/* Available Slots */}
          <div className="rounded-2xl bg-white/[0.04] border border-white/10 p-6 space-y-4">
            <h3 className="text-sm font-semibold text-white/60 uppercase tracking-wider">
              Available Slots
            </h3>

            <div className="flex gap-2">
              <input
                type="datetime-local"
                value={newSlot}
                onChange={(e) => setNewSlot(e.target.value)}
                className="flex-1 px-4 py-2.5 rounded-xl bg-white/[0.06] border border-white/10 text-white focus:outline-none focus:border-indigo-500/40 text-sm [color-scheme:dark]"
              />
              <button
                onClick={addSlot}
                disabled={!newSlot}
                className="px-4 py-2.5 rounded-xl bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-500/30 transition-all text-sm font-medium disabled:opacity-30"
              >
                + Add
              </button>
            </div>

            <div className="flex flex-wrap gap-2">
              {slots.map((slot) => (
                <span
                  key={slot}
                  className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/[0.06] border border-white/10 text-white/70 text-xs"
                >
                  {new Date(slot).toLocaleString("en-US", {
                    month: "short",
                    day: "numeric",
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                  <button
                    onClick={() => removeSlot(slot)}
                    className="text-red-400 hover:text-red-300 font-bold"
                  >
                    ×
                  </button>
                </span>
              ))}
              {slots.length === 0 && (
                <p className="text-white/30 text-sm">No slots added</p>
              )}
            </div>
          </div>

          {/* Save Button */}
          <button
            onClick={handleSave}
            disabled={saving}
            className={`w-full py-3 rounded-xl font-semibold text-sm transition-all ${
              saved
                ? "bg-emerald-500 text-white"
                : "bg-indigo-500 hover:bg-indigo-600 text-white"
            } disabled:opacity-50`}
          >
            {saved ? "✓ Saved!" : saving ? "Saving…" : "Save Changes"}
          </button>
        </motion.div>
      </div>
    </div>
  );
}
