"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { useAuth } from "@/lib/auth";
import { useRouter } from "next/navigation";
import { 
  Users, 
  Stethoscope, 
  Heart, 
  LogOut, 
  Plus, 
  Search, 
  Trash2, 
  X,
  ShieldAlert,
  Edit2,
  Phone,
  Image as ImageIcon,
  MapPin,
  Briefcase,
  FileText
} from "lucide-react";

// ── Types ─────────────────────────────────────────────
interface DoctorDetail {
  id: string;
  specialization: string;
  clinic_name?: string;
  clinic_address?: string;
  city?: string;
  experience_years?: number;
  bio?: string;
  rating?: number;
  is_verified?: boolean;
}

interface Profile {
  id: string;
  phone: string;
  full_name: string;
  role: "user" | "doctor" | "admin";
  avatar_url?: string;
  created_at: string;
  doctors?: DoctorDetail[];
}

export default function AdminDashboard() {
  const { user, loading, signOut } = useAuth();
  const role = user?.role;
  const router = useRouter();

  const [users, setUsers] = useState<Profile[]>([]);
  const [loadingUsers, setLoadingUsers] = useState(true);
  const [search, setSearch] = useState("");
  const [activeTab, setActiveTab] = useState<"users" | "doctors">("doctors");
  const [showAddEditModal, setShowAddEditModal] = useState(false);
  const [selectedDoctorForEdit, setSelectedDoctorForEdit] = useState<Profile | null>(null);

  // ── Redirect Non-Admins ───────────────────────────
  useEffect(() => {
    if (!loading && role !== "admin") {
      router.push("/dashboard");
    }
  }, [loading, role, router]);

  // ── Fetch Users ─────────────────────────────────────
  const fetchUsers = async () => {
    setLoadingUsers(true);
    try {
      const res = await fetch("http://localhost:8000/admin/users", { credentials: 'include' });
      if (res.ok) {
        const data = await res.json();
        setUsers(data);
      }
    } catch (err) {
      console.error("Failed to load users:", err);
    } finally {
      setLoadingUsers(false);
    }
  };

  useEffect(() => {
    if (role === "admin") fetchUsers();
  }, [role]);

  // ── Stats ──────────────────────────────────────────────
  const stats = {
    total: users.length,
    doctors: users.filter(u => u.role === 'doctor').length,
    patients: users.filter(u => u.role === 'user').length,
  };

  // ── Filtered Users ───────────────────────────────────
  const getFilteredList = () => {
    let list = users;
    if (activeTab === "doctors") {
      list = users.filter(u => u.role === 'doctor');
    } else {
      list = users.filter(u => u.role !== 'doctor');
    }
    
    return list.filter(u => 
      u.full_name?.toLowerCase().includes(search.toLowerCase()) ||
      u.phone?.includes(search) ||
      (u.role === 'doctor' && u.doctors?.[0]?.specialization?.toLowerCase().includes(search.toLowerCase())) ||
      (u.role === 'doctor' && u.doctors?.[0]?.city?.toLowerCase().includes(search.toLowerCase()))
    );
  };

  const filteredList = getFilteredList();

  const handleDelete = async (id: string, name: string) => {
    if (!confirm(`Are you sure you want to delete ${name}? This cannot be undone.`)) return;
    
    try {
      const res = await fetch(`http://localhost:8000/admin/user/${id}`, { method: 'DELETE', credentials: 'include' });
      if (res.ok) {
        setUsers(prev => prev.filter(u => u.id !== id));
      } else {
         const err = await res.json();
         alert(err.detail || "Deletion failed");
      }
    } catch (err) {
      alert("Network error");
    }
  };

  const handleEditClick = (profile: Profile) => {
    setSelectedDoctorForEdit(profile);
    setShowAddEditModal(true);
  };

  const handleCreateClick = () => {
    setSelectedDoctorForEdit(null);
    setShowAddEditModal(true);
  };

  if (loading || role !== "admin") {
    return <div className="min-h-screen bg-slate-950 flex items-center justify-center text-emerald-500">Authenticating...</div>;
  }

  return (
    <div className="min-h-screen bg-[#020617] text-slate-200">
      {/* Navbar */}
      <nav className="border-b border-slate-800 bg-slate-900/50 backdrop-blur-md sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex justify-between items-center">
          <div className="flex items-center gap-2">
            <div className="w-10 h-10 rounded-lg bg-emerald-500 flex items-center justify-center shadow-lg shadow-emerald-500/20">
               <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04M12 2.944a11.955 11.955 0 01-8.618 3.04M12 2.944V22m0-19.056c1.323 0 2.59.352 3.69 1.003M12 2.944a11.955 11.955 0 01-8.618 3.04M12 2.944c-1.32 0-2.587.352-3.687 1.003" />
               </svg>
            </div>
            <span className="text-xl font-bold tracking-tight text-white">DermAI <span className="text-emerald-500">Guard</span></span>
          </div>
          <div className="flex items-center gap-4">
             <div className="text-right hidden sm:block">
                <p className="text-sm font-medium text-white">{user?.full_name}</p>
                <p className="text-xs text-slate-400">System Administrator</p>
             </div>
             <button 
               onClick={() => signOut()} 
               className="p-2 rounded-full hover:bg-rose-500/10 text-slate-400 hover:text-rose-500 transition-all duration-300 group"
               title="System Logout"
             >
                <LogOut className="w-5 h-5 group-hover:translate-x-0.5 transition-transform" />
             </button>
          </div>
        </div>
      </nav>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* Stats Row */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 mb-10">
          {[
            { label: 'Total Users', value: stats.total, icon: Users, color: 'blue' },
            { label: 'Doctors Registered', value: stats.doctors, icon: Stethoscope, color: 'emerald' },
            { label: 'Patients Registered', value: stats.patients, icon: Heart, color: 'rose' },
          ].map((s) => (
            <motion.div
              key={s.label}
              whileHover={{ y: -4, scale: 1.02 }}
              className="bg-slate-900 border border-slate-800 p-6 rounded-2xl relative overflow-hidden"
            >
              <div className="flex justify-between items-start">
                <div>
                  <p className="text-slate-400 text-sm font-medium">{s.label}</p>
                  <p className="text-3xl font-bold text-white mt-1">{s.value}</p>
                </div>
                <div className={`p-3 rounded-xl bg-slate-800 border border-slate-700`}>
                   <s.icon className={`w-5 h-5 text-emerald-500`} />
                </div>
              </div>
            </motion.div>
          ))}
        </div>

        {/* Navigation Tabs */}
        <div className="flex border-b border-slate-800 mb-8 gap-4">
          <button
            onClick={() => { setActiveTab("doctors"); setSearch(""); }}
            className={`pb-4 px-2 text-sm font-bold tracking-wide transition-all border-b-2 flex items-center gap-2 ${
              activeTab === "doctors" 
                ? "border-emerald-500 text-emerald-400" 
                : "border-transparent text-slate-400 hover:text-white"
            }`}
          >
            <Stethoscope className="w-4 h-4" />
            Doctors Registry ({stats.doctors})
          </button>
          <button
            onClick={() => { setActiveTab("users"); setSearch(""); }}
            className={`pb-4 px-2 text-sm font-bold tracking-wide transition-all border-b-2 flex items-center gap-2 ${
              activeTab === "users" 
                ? "border-emerald-500 text-emerald-400" 
                : "border-transparent text-slate-400 hover:text-white"
            }`}
          >
            <Users className="w-4 h-4" />
            Patients & Admins ({stats.total - stats.doctors})
          </button>
        </div>

        {/* Action Row */}
        <div className="flex flex-col sm:flex-row gap-4 mb-8 items-center justify-between">
           <div className="relative w-full sm:w-96">
              <input 
                type="text" 
                placeholder={activeTab === "doctors" ? "Search by name, city, specialty..." : "Search by name or phone..."}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 rounded-xl px-12 py-3 focus:outline-none focus:border-emerald-500 transition-all text-sm"
              />
              <Search className="absolute left-4 top-3.5 w-5 h-5 text-slate-500" />
           </div>
           {activeTab === "doctors" && (
             <button 
               onClick={handleCreateClick}
               className="w-full sm:w-auto bg-emerald-600 hover:bg-emerald-500 text-white font-bold py-3 px-6 rounded-xl flex items-center justify-center gap-2 transition-all shadow-lg shadow-emerald-600/20 group"
             >
               <Plus className="w-5 h-5 group-hover:rotate-90 transition-transform" />
               Add New Doctor
             </button>
           )}
        </div>

        {/* Listing Table */}
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl">
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead>
                <tr className="bg-slate-800/50 text-slate-400 text-xs uppercase tracking-wider">
                  <th className="px-6 py-4">Profile</th>
                  <th className="px-6 py-4">Role</th>
                  <th className="px-6 py-4">Specialization</th>
                  <th className="px-6 py-4">Clinic / Location</th>
                  <th className="px-6 py-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {filteredList.map((u) => {
                  const docInfo = u.doctors?.[0];
                  return (
                    <tr key={u.id} className="hover:bg-slate-800/30 transition-colors group">
                      <td className="px-6 py-4">
                        <div className="flex items-center gap-3">
                          {u.avatar_url ? (
                            <img src={u.avatar_url} alt={u.full_name} className="w-10 h-10 rounded-full object-cover border border-slate-800" />
                          ) : (
                            <div className="w-10 h-10 rounded-full bg-slate-800 flex items-center justify-center text-sm font-bold text-slate-300">
                              {u.full_name?.charAt(0) || "?"}
                            </div>
                          )}
                          <div>
                            <p className="text-sm font-semibold text-white">{u.full_name}</p>
                            <p className="text-xs text-slate-500">{u.phone}</p>
                          </div>
                        </div>
                      </td>
                      <td className="px-6 py-4">
                        <span className={`inline-flex px-2 py-1 rounded-md text-[10px] font-bold uppercase ${
                          u.role === 'admin' ? 'bg-amber-500/10 text-amber-500 border border-amber-500/20' :
                          u.role === 'doctor' ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' :
                          'bg-blue-500/10 text-blue-500 border border-blue-500/20'
                        }`}>
                          {u.role}
                        </span>
                      </td>
                      <td className="px-6 py-4 text-sm text-slate-400">
                         {u.role === 'doctor' ? docInfo?.specialization || 'Dermatology' : '—'}
                      </td>
                      <td className="px-6 py-4 text-sm text-slate-400">
                         {u.role === 'doctor' ? (
                           <div>
                             <p className="text-white font-medium">{docInfo?.clinic_name || "N/A"}</p>
                             <p className="text-xs text-slate-500">{docInfo?.city || "N/A"}</p>
                           </div>
                         ) : '—'}
                      </td>
                      <td className="px-6 py-4 text-right">
                         <div className="flex justify-end gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                            {u.role === 'doctor' && (
                              <button 
                                onClick={() => handleEditClick(u)}
                                className="p-2 text-blue-400 hover:bg-blue-500/10 rounded-lg transition-colors"
                                title="Edit Doctor Profile"
                              >
                                 <Edit2 className="w-4 h-4" />
                              </button>
                            )}
                            <button 
                              onClick={() => handleDelete(u.id, u.full_name)}
                              className="p-2 text-rose-500 hover:bg-rose-500/10 rounded-lg transition-colors"
                              title="Delete Account"
                            >
                               <Trash2 className="w-4 h-4" />
                            </button>
                         </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {!loadingUsers && filteredList.length === 0 && (
             <div className="py-20 text-center text-slate-500 text-sm">No accounts found matching your query.</div>
          )}
        </div>
      </main>

      {/* Add / Edit Doctor Modal */}
      <AnimatePresence>
        {showAddEditModal && (
           <div className="fixed inset-0 z-50 flex items-center justify-center p-4 overflow-y-auto">
              <motion.div 
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                onClick={() => setShowAddEditModal(false)}
                className="absolute inset-0 bg-slate-950/80 backdrop-blur-sm" 
              />
              <motion.div 
                initial={{ scale: 0.9, opacity: 0 }} 
                animate={{ scale: 1, opacity: 1 }} 
                exit={{ scale: 0.9, opacity: 0 }}
                className="relative w-full max-w-2xl bg-slate-900 border border-slate-800 rounded-3xl p-8 shadow-2xl z-10 my-8"
              >
                 <div className="flex justify-between items-center mb-6">
                    <h2 className="text-2xl font-bold text-white">
                      {selectedDoctorForEdit ? "Edit Doctor Profile" : "Create Doctor Account"}
                    </h2>
                    <button 
                      onClick={() => setShowAddEditModal(false)}
                      className="p-2 hover:bg-slate-800 rounded-full text-slate-400 hover:text-white transition-colors"
                    >
                      <X className="w-6 h-6" />
                    </button>
                 </div>
                 
                 <DoctorModalForm 
                   doctor={selectedDoctorForEdit} 
                   onSuccess={() => { setShowAddEditModal(false); fetchUsers(); }} 
                 />
              </motion.div>
           </div>
        )}
      </AnimatePresence>
    </div>
  );
}

interface DoctorModalFormProps {
  doctor: Profile | null;
  onSuccess: () => void;
}

function DoctorModalForm({ doctor, onSuccess }: DoctorModalFormProps) {
  const docInfo = doctor?.doctors?.[0];

  const [formData, setFormData] = useState({
    phone: doctor?.phone || '',
    full_name: doctor?.full_name || '',
    avatar_url: doctor?.avatar_url || '',
    specialization: docInfo?.specialization || 'Dermatology',
    clinic_name: docInfo?.clinic_name || '',
    clinic_address: docInfo?.clinic_address || '',
    city: docInfo?.city || '',
    experience_years: docInfo?.experience_years !== undefined ? String(docInfo.experience_years) : '0',
    bio: docInfo?.bio || ''
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onloadend = () => {
      setFormData(prev => ({
        ...prev,
        avatar_url: reader.result as string
      }));
    };
    reader.readAsDataURL(file);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError("");

    // Enforce phone format if creating
    if (!doctor && !formData.phone.startsWith("+")) {
      setError("Phone number must start with '+' followed by country code (e.g. +919876543210)");
      setSubmitting(false);
      return;
    }

    try {
      const url = doctor 
        ? `http://localhost:8000/admin/doctor/${doctor.id}` 
        : 'http://localhost:8000/admin/create-doctor';
      const method = doctor ? 'PATCH' : 'POST';

      const payload = {
        ...formData,
        experience_years: parseInt(formData.experience_years, 10) || 0
      };

      const res = await fetch(url, {
        method: method,
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify(payload)
      });

      if (res.ok) {
        onSuccess();
      } else {
        const err = await res.json();
        setError(err.detail || "Operation failed");
      }
    } catch {
      setError("Network error occurred");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4 max-h-[70vh] overflow-y-auto pr-2 custom-scrollbar">
       <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Full Name</label>
             <input 
               required 
               placeholder="Dr. Sarah Chen" 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm" 
               value={formData.full_name}
               onChange={e => setFormData({...formData, full_name: e.target.value})}
             />
          </div>
          <div>
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">
               Phone / Contact {doctor ? "(Read-only)" : "(E.164)"}
             </label>
             <input 
               required 
               disabled={!!doctor}
               placeholder="+919876543210" 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm disabled:opacity-50" 
               value={formData.phone}
               onChange={e => setFormData({...formData, phone: e.target.value})}
             />
          </div>
       </div>

       <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Specialization</label>
             <select 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm"
               value={formData.specialization}
               onChange={e => setFormData({...formData, specialization: e.target.value})}
             >
                <option>Dermatology</option>
                <option>Pediatric Dermatology</option>
                <option>Dermatopathology</option>
                <option>Cosmetic Dermatology</option>
                <option>General Practice</option>
             </select>
          </div>
          <div>
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Years of Experience</label>
             <input 
               type="number" 
               required 
               min="0"
               placeholder="8" 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm" 
               value={formData.experience_years}
               onChange={e => setFormData({...formData, experience_years: e.target.value})}
             />
          </div>
       </div>

       <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="md:col-span-2">
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Clinic Name</label>
             <input 
               placeholder="Skin Health Associates" 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm" 
               value={formData.clinic_name}
               onChange={e => setFormData({...formData, clinic_name: e.target.value})}
             />
          </div>
          <div>
             <label className="block text-xs font-bold text-slate-500 uppercase mb-1">City</label>
             <input 
               required
               placeholder="Mumbai" 
               className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm" 
               value={formData.city}
               onChange={e => setFormData({...formData, city: e.target.value})}
             />
          </div>
       </div>

       <div>
          <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Clinic Address</label>
          <input 
            placeholder="Flat 102, Building A, Linking Road" 
            className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm" 
            value={formData.clinic_address}
            onChange={e => setFormData({...formData, clinic_address: e.target.value})}
          />
       </div>

       {/* Photo Upload Section */}
       <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
          <label className="block text-xs font-bold text-slate-400 uppercase mb-2">Doctor Profile Photo</label>
          <div className="flex flex-col sm:flex-row gap-4 items-center">
             {formData.avatar_url ? (
                <img src={formData.avatar_url} alt="Preview" className="w-16 h-16 rounded-full object-cover border border-slate-700" />
             ) : (
                <div className="w-16 h-16 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center">
                   <ImageIcon className="w-6 h-6 text-slate-600" />
                </div>
             )}
             <div className="flex-1 w-full space-y-2">
                <input 
                  type="file" 
                  accept="image/*"
                  onChange={handleFileChange}
                  className="block w-full text-xs text-slate-500 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-slate-900 file:text-slate-300 hover:file:bg-slate-800"
                />
                <div className="flex items-center gap-2">
                   <span className="text-xs text-slate-600">or URL:</span>
                   <input 
                     placeholder="https://example.com/avatar.jpg" 
                     className="flex-1 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1 outline-none text-xs focus:border-emerald-500" 
                     value={formData.avatar_url.startsWith("data:") ? "" : formData.avatar_url}
                     onChange={e => setFormData({...formData, avatar_url: e.target.value})}
                   />
                </div>
             </div>
          </div>
       </div>

       <div>
          <label className="block text-xs font-bold text-slate-500 uppercase mb-1">Professional Bio</label>
          <textarea 
            placeholder="Dr. Chen specializes in advanced dermatological oncology and has over 8 years of clinical experience..." 
            className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 outline-none focus:border-emerald-500 text-sm h-24 resize-none" 
            value={formData.bio}
            onChange={e => setFormData({...formData, bio: e.target.value})}
          />
       </div>

       {error && <p className="text-rose-500 text-sm font-semibold mt-2">{error}</p>}
       
       <button 
         type="submit" 
         disabled={submitting}
         className="w-full bg-emerald-600 py-4 rounded-xl font-bold mt-4 hover:bg-emerald-500 transition-all disabled:opacity-50 text-white shadow-lg shadow-emerald-600/10"
       >
          {submitting ? "Processing..." : (doctor ? "Save Profile Changes" : "Finish & Create Profile")}
       </button>
    </form>
  );
}
