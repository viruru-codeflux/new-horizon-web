"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { useAuth } from "@/lib/auth";

const NAV = [
  { href: "/doctor", label: "Dashboard", icon: "📊" },
  { href: "/patients", label: "Patients", icon: "👥" },
  { href: "/doctor-appointments", label: "Appointments", icon: "📅" },
  { href: "/feedback", label: "Feedback", icon: "💬" },
  { href: "/profile", label: "Profile", icon: "⚙️" },
];

export default function DoctorSidebar() {
  const pathname = usePathname();
  const { user, signOut } = useAuth();
  const role = user?.role;

  const handleLogout = async () => {
    await signOut();
  };

  return (
    <aside className="hidden lg:flex lg:flex-col lg:fixed lg:inset-y-0 lg:w-64 bg-navy text-white z-40">
      {/* Logo */}
      <div className="flex items-center gap-3 px-6 py-6 border-b border-white/10">
        <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center text-xl font-bold shadow-lg shadow-indigo-500/20">
          D
        </div>
        <div>
          <h1 className="text-lg font-display tracking-tight">DermAI</h1>
          <p className="text-xs text-indigo-300 font-label font-semibold tracking-wide">
            Doctor Portal
          </p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-4 py-6 space-y-1">
        {NAV.map((item) => {
          const active = pathname === item.href || 
            (item.href !== '/doctor' && pathname.startsWith(item.href + '/'));
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`flex items-center gap-3 px-4 py-3 rounded-md transition-all duration-200 group relative ${
                active
                  ? "bg-indigo-500/20 text-indigo-300"
                  : "text-white/70 hover:bg-white/5 hover:text-white"
              }`}
            >
              {active && (
                <motion.div
                  layoutId="doctorActiveNav"
                  className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-8 bg-indigo-400 rounded-r-full"
                  transition={{ type: "spring", stiffness: 300, damping: 30 }}
                />
              )}
              <span className="text-lg">{item.icon}</span>
              <span className="font-medium text-sm">{item.label}</span>
            </Link>
          );
        })}

        {/* Divider — link to Patient View */}
        <div className="pt-4 mt-4 border-t border-white/10">
          <Link
            href="/dashboard"
            className="flex items-center gap-3 px-4 py-3 rounded-md text-white/50 hover:bg-white/5 hover:text-white/70 transition-all"
          >
            <span className="text-lg">🏠</span>
            <span className="font-medium text-sm">Patient View</span>
          </Link>
        </div>
      </nav>

      {/* Bottom Profile + Logout */}
      <div className="px-4 pb-3">
        <button
          onClick={handleLogout}
          className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-red-400 hover:bg-red-500/10 hover:text-red-300 border border-red-500/20 transition-all text-sm font-medium mb-3"
        >
          <svg
            xmlns="http://www.w3.org/2000/svg"
            className="w-4 h-4"
            fill="none"
            viewBox="0 0 24 24"
            stroke="currentColor"
            strokeWidth={2}
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1"
            />
          </svg>
          <span>Logout</span>
        </button>
      </div>
      <div className="px-6 py-4 border-t border-white/10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-indigo-500/30 flex items-center justify-center text-sm">
            🩺
          </div>
          <div>
            <p className="text-xs font-medium text-white/80 truncate max-w-[140px]">
              {user?.full_name || "Doctor"}
            </p>
            <p className="text-[10px] text-indigo-300/60 uppercase tracking-wider font-bold">
              {role || "Doctor"}
            </p>
          </div>
        </div>
      </div>
    </aside>
  );
}
