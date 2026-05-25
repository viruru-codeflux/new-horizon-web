"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  { href: "/doctor", label: "Dashboard", icon: "📊" },
  { href: "/patients", label: "Patients", icon: "👥" },
  { href: "/doctor-appointments", label: "Appts", icon: "📅" },
  { href: "/feedback", label: "Feedback", icon: "💬" },
  { href: "/dashboard", label: "Patient View", icon: "🏠" },
];

export default function DoctorMobileNav() {
  const pathname = usePathname();
  return (
    <nav className="lg:hidden fixed bottom-0 inset-x-0 bg-navy/95 backdrop-blur-xl border-t border-white/10 z-50">
      <div className="flex justify-around py-2">
        {TABS.map((t) => {
          const active = pathname === t.href ||
            (t.href !== '/doctor' && pathname.startsWith(t.href + '/'));
          return (
            <Link
              key={t.href}
              href={t.href}
              className={`flex flex-col items-center gap-0.5 py-1 px-2 rounded-lg transition-colors ${
                active ? "text-indigo-300" : "text-white/50"
              }`}
            >
              <span className="text-xl">{t.icon}</span>
              <span className="text-[10px] font-label font-semibold">
                {t.label}
              </span>
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
