"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { useAuth } from "@/lib/auth";

const NAV_LINKS = [
  { href: "#features", label: "Features" },
  { href: "#how-it-works", label: "How It Works" },
  { href: "#for-doctors", label: "For Doctors" },
  { href: "/about", label: "About" },
];

export default function TopNavbar() {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const { isAuthenticated, user, signOut } = useAuth();
  const role = user?.role;
  const pathname = usePathname();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 50);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  // Close mobile menu on route change
  useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  const dashboardHref =
    role === "doctor" ? "/doctor" : "/dashboard";

  return (
    <>
      <header
        className="fixed top-0 left-0 right-0 z-50 transition-all duration-300"
        style={{
          background: scrolled
            ? "rgba(27,40,56,0.85)"
            : "rgba(27,40,56,0.4)",
          backdropFilter: scrolled ? "blur(20px) saturate(1.4)" : "blur(8px)",
          borderBottom: scrolled
            ? "1px solid rgba(255,255,255,0.08)"
            : "1px solid transparent",
        }}
      >
        <nav className="max-w-7xl mx-auto flex items-center justify-between px-5 lg:px-8 h-16 lg:h-[72px]">
          {/* ── Logo ──────────────────────────────── */}
          <Link
            href="/"
            className="flex items-center gap-2.5 group"
            id="navbar-logo"
          >
            <div
              className="w-9 h-9 rounded-lg flex items-center justify-center text-white font-bold text-base"
              style={{
                background: "linear-gradient(135deg, #006D77, #00868F)",
              }}
            >
              D
            </div>
            <span className="text-white font-display text-xl tracking-tight">
              Derm
              <span className="text-teal-dim">AI</span>
            </span>
          </Link>

          {/* ── Center links (desktop) ────────────── */}
          <div className="hidden lg:flex items-center gap-1">
            {NAV_LINKS.map((link) => (
              <Link
                key={link.label}
                href={link.href}
                className="px-4 py-2 text-sm font-medium text-white/70 hover:text-white
                           rounded-lg hover:bg-white/5 transition-all duration-200"
              >
                {link.label}
              </Link>
            ))}
          </div>

          {/* ── Right side (desktop) ──────────────── */}
          <div className="hidden lg:flex items-center gap-3">
            {isAuthenticated ? (
              <>
                <button
                  onClick={signOut}
                  className="px-4 py-2.5 text-sm font-medium text-white/80 hover:text-white
                             rounded-xl hover:bg-white/5 transition-all duration-200"
                >
                  Sign Out
                </button>
                <Link
                  href={dashboardHref}
                  className="px-5 py-2.5 text-sm font-semibold rounded-xl text-white
                             transition-all duration-200 hover:shadow-lg hover:scale-[1.02]"
                  style={{
                    background: "linear-gradient(135deg, #006D77, #00868F)",
                  }}
                  id="goto-dashboard-btn"
                >
                  Dashboard
                </Link>
              </>
            ) : (
              <>
                <Link
                  href="/login"
                  className="px-4 py-2.5 text-sm font-medium text-white/80 hover:text-white
                             rounded-xl hover:bg-white/5 transition-all duration-200"
                  id="signin-btn"
                >
                  Sign In
                </Link>
                <Link
                  href="/register"
                  className="px-5 py-2.5 text-sm font-semibold rounded-xl text-white
                             transition-all duration-200 hover:shadow-lg hover:scale-[1.02]"
                  style={{
                    background: "linear-gradient(135deg, #006D77, #00868F)",
                  }}
                  id="getstarted-btn"
                >
                  Get Started
                </Link>
              </>
            )}
          </div>

          {/* ── Hamburger (mobile) ────────────────── */}
          <button
            onClick={() => setMobileOpen(!mobileOpen)}
            className="lg:hidden flex flex-col items-center justify-center w-10 h-10
                       rounded-lg hover:bg-white/10 transition-colors"
            aria-label="Toggle menu"
            id="mobile-menu-toggle"
          >
            <span
              className="block h-0.5 w-5 bg-white transition-all duration-300"
              style={{
                transform: mobileOpen
                  ? "rotate(45deg) translate(2px, 2px)"
                  : "none",
              }}
            />
            <span
              className="block h-0.5 w-5 bg-white my-1 transition-all duration-300"
              style={{ opacity: mobileOpen ? 0 : 1 }}
            />
            <span
              className="block h-0.5 w-5 bg-white transition-all duration-300"
              style={{
                transform: mobileOpen
                  ? "rotate(-45deg) translate(2px, -2px)"
                  : "none",
              }}
            />
          </button>
        </nav>
      </header>

      {/* ── Mobile Drawer ──────────────────────── */}
      <AnimatePresence>
        {mobileOpen && (
          <>
            {/* Backdrop */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileOpen(false)}
              className="fixed inset-0 z-40 bg-black/40 backdrop-blur-sm lg:hidden"
            />
            {/* Drawer */}
            <motion.div
              initial={{ opacity: 0, y: -20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.25, ease: "easeOut" }}
              className="fixed top-16 left-0 right-0 z-50 lg:hidden"
              style={{
                background: "rgba(27,40,56,0.97)",
                backdropFilter: "blur(24px)",
                borderBottom: "1px solid rgba(255,255,255,0.08)",
              }}
            >
              <div className="flex flex-col py-4 px-5 gap-1">
                {NAV_LINKS.map((link) => (
                  <Link
                    key={link.label}
                    href={link.href}
                    onClick={() => setMobileOpen(false)}
                    className="px-4 py-3 text-base font-medium text-white/80 hover:text-white
                               hover:bg-white/5 rounded-xl transition-colors"
                  >
                    {link.label}
                  </Link>
                ))}

                <div className="h-px bg-white/10 my-3" />

                {isAuthenticated ? (
                  <>
                    <button
                      onClick={() => {
                        setMobileOpen(false);
                        signOut();
                      }}
                      className="px-4 py-3 text-base font-medium text-white/80 hover:text-white
                                 hover:bg-white/5 rounded-xl transition-colors text-center"
                    >
                      Sign Out
                    </button>
                    <Link
                      href={dashboardHref}
                      onClick={() => setMobileOpen(false)}
                      className="px-4 py-3 text-center text-base font-semibold rounded-xl text-white mt-1"
                      style={{
                        background:
                          "linear-gradient(135deg, #006D77, #00868F)",
                      }}
                    >
                      Dashboard
                    </Link>
                  </>
                ) : (
                  <>
                    <Link
                      href="/login"
                      onClick={() => setMobileOpen(false)}
                      className="px-4 py-3 text-base font-medium text-white/80 hover:text-white
                                 hover:bg-white/5 rounded-xl transition-colors text-center"
                    >
                      Sign In
                    </Link>
                    <Link
                      href="/register"
                      onClick={() => setMobileOpen(false)}
                      className="px-4 py-3 text-center text-base font-semibold rounded-xl text-white mt-1"
                      style={{
                        background:
                          "linear-gradient(135deg, #006D77, #00868F)",
                      }}
                    >
                      Get Started
                    </Link>
                  </>
                )}
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </>
  );
}
