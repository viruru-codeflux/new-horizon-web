"use client";
import { useAuth } from "@/lib/auth";

export default function MobileHeader() {
  const { signOut } = useAuth();
  
  return (
    <header className="flex lg:hidden items-center justify-between p-4 bg-[#1B2838] text-white sticky top-0 z-50">
      <div className="flex items-center gap-2">
        <div className="w-8 h-8 rounded flex items-center justify-center font-bold text-sm shadow-md" style={{ background: "linear-gradient(135deg, #006D77, #00868F)" }}>
          D
        </div>
        <span className="font-display font-medium text-lg tracking-tight">DermAI</span>
      </div>
      <button 
        onClick={signOut} 
        className="text-xs font-semibold tracking-wide px-3 py-1.5 bg-red-500/10 text-red-400 hover:bg-red-500/20 rounded-lg transition-colors border border-red-500/20"
      >
        Sign Out
      </button>
    </header>
  );
}
