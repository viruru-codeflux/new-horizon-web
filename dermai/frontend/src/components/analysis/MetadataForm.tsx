"use client";

const BODY_LOCATIONS = ["Head/Face", "Neck", "Chest", "Back", "Abdomen", "Upper Arm", "Lower Arm", "Hand", "Upper Leg", "Lower Leg", "Foot", "Other"];
const DURATIONS = ["Less than 1 week", "1-4 weeks", "1-3 months", "3-6 months", "6-12 months", "Over 1 year", "Not sure"];

export default function MetadataForm() {
  return (
    <div className="card space-y-5">
      <div>
        <h3 className="font-display text-lg text-navy mb-1">Additional Details</h3>
        <p className="text-xs text-on-surface/50">Optional — helps improve analysis accuracy</p>
      </div>

      <div>
        <label className="text-xs font-label font-semibold text-on-surface/70 uppercase tracking-wider" htmlFor="body-loc">Body Location</label>
        <select id="body-loc" className="input-field mt-1" defaultValue="">
          <option value="" disabled>Select area</option>
          {BODY_LOCATIONS.map((l) => <option key={l} value={l}>{l}</option>)}
        </select>
      </div>

      <div>
        <label className="text-xs font-label font-semibold text-on-surface/70 uppercase tracking-wider" htmlFor="duration">How long have you had this?</label>
        <select id="duration" className="input-field mt-1" defaultValue="">
          <option value="" disabled>Select duration</option>
          {DURATIONS.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>

      <div>
        <label className="text-xs font-label font-semibold text-on-surface/70 uppercase tracking-wider" htmlFor="desc">
          Description
        </label>
        <textarea id="desc" className="input-field mt-1 resize-none" rows={3}
          placeholder="Any symptoms? (itching, pain, bleeding, changes in size/color...)" />
      </div>

      <div>
        <label className="text-xs font-label font-semibold text-on-surface/70 uppercase tracking-wider">Family History</label>
        <div className="mt-2 grid grid-cols-2 gap-2">
          {["Skin cancer", "Melanoma", "Psoriasis", "Eczema"].map((h) => (
            <label key={h} className="flex items-center gap-2 text-sm text-on-surface/70 cursor-pointer hover:text-on-surface transition-colors">
              <input type="checkbox" className="w-4 h-4 rounded border-outline-variant text-teal focus:ring-teal" />
              {h}
            </label>
          ))}
        </div>
      </div>
    </div>
  );
}
