"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useAuth } from "@/lib/auth";

const TABS = [
  { href: "/dashboard", label: "Dashboard", icon: "🏠" },
  { href: "/analyze", label: "Analyze", icon: "🔬" },
  { href: "/history", label: "History", icon: "📋" },
  { href: "/appointments", label: "Appts", icon: "📅" },
];

export default function MobileNav() {
  const pathname = usePathname();
  const { user } = useAuth();
  
  const activeTabs = user?.role === 'doctor' 
    ? [...TABS, { href: "/doctor", label: "Doc View", icon: "🩺" }] 
    : TABS;

  return (
    <nav className="lg:hidden fixed bottom-0 inset-x-0 bg-navy/95 backdrop-blur-xl border-t border-white/10 z-50">
      <div className="flex justify-around py-2">
        {activeTabs.map((t) => {
          const active = pathname === t.href || pathname.startsWith(t.href + '/');
          return (
            <Link key={t.href} href={t.href}
              className={`flex flex-col items-center gap-0.5 py-1 px-3 rounded-lg transition-colors ${
                active ? "text-teal-dim" : "text-white/50"
              }`}>
              <span className="text-xl">{t.icon}</span>
              <span className="text-[10px] font-label font-semibold">{t.label}</span>
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
