/**
 * DermAI — Next.js Edge Middleware
 *
 * Route protection using custom JWT from `dermai_token` httpOnly cookie.
 * Decoded with `jose` (edge-compatible, no Node.js crypto needed).
 *
 * Public routes: /login, /register, /about, /contact, /, /api/*, /_next/*
 * Protected routes: /dashboard/*, /doctor/*, /analysis/*
 */
import { NextRequest, NextResponse } from "next/server";
import { jwtVerify } from "jose";

const JWT_SECRET = new TextEncoder().encode(
  process.env.DERMAI_JWT_SECRET || "change-me-in-production"
);

const COOKIE_NAME = "dermai_token";

// Routes that don't require auth
const PUBLIC_PATHS = [
  "/login",
  "/register",
  "/about",
  "/contact",
  "/",
];

function isPublicPath(path: string): boolean {
  if (PUBLIC_PATHS.includes(path)) return true;
  if (path.startsWith("/api/")) return true;
  if (path.startsWith("/_next/")) return true;
  if (path.startsWith("/favicon")) return true;
  if (/\.\w+$/.test(path)) return true; // static files
  return false;
}

export async function middleware(request: NextRequest) {
  const { pathname } = request.nextUrl;

  // Allow public paths through
  if (isPublicPath(pathname)) {
    // If user is already authenticated and visits /login, redirect them
    if (pathname === "/login" || pathname === "/register") {
      const token = request.cookies.get(COOKIE_NAME)?.value;
      if (token) {
        try {
          const { payload } = await jwtVerify(token, JWT_SECRET);

          // Temp JWT (new user) can access /register
          if (payload.is_new_user && pathname === "/register") {
            return NextResponse.next();
          }

          // Fully authenticated — redirect away from login/register
          if (!payload.is_new_user && payload.sub) {
            const role = payload.role as string;
            let dest = "/dashboard";
            if (role === "admin") dest = "/admin/dashboard";
            else if (role === "doctor") dest = "/doctor";
            return NextResponse.redirect(new URL(dest, request.url));
          }
        } catch {
          // Invalid token — clear it and let them through to login
          const response = NextResponse.next();
          response.cookies.delete(COOKIE_NAME);
          return response;
        }
      }
    }
    return NextResponse.next();
  }

  // ── Protected route: must have valid JWT ──────────────
  const token = request.cookies.get(COOKIE_NAME)?.value;

  if (!token) {
    return NextResponse.redirect(new URL("/login", request.url));
  }

  try {
    const { payload } = await jwtVerify(token, JWT_SECRET);

    // Temp JWT cannot access protected routes
    if (payload.is_new_user) {
      return NextResponse.redirect(new URL("/register", request.url));
    }

    // Role-based route protection
    const role = payload.role as string;

    // Admin-only routes
    if (pathname.startsWith("/admin") && role !== "admin") {
      return NextResponse.redirect(new URL("/dashboard", request.url));
    }

    // Doctor-only routes
    const doctorPaths = ["/doctor", "/patients", "/doctor-appointments", "/feedback", "/profile", "/doc-dashboard"];
    const isDoctorRoute = doctorPaths.some(p => pathname === p || pathname.startsWith(p + "/"));

    if (isDoctorRoute && role !== "doctor") {
      return NextResponse.redirect(new URL("/dashboard", request.url));
    }

    // User-only routes (dashboard, analysis, history)
    const isUserRoute = pathname.startsWith("/dashboard") || pathname.startsWith("/analysis") || pathname.startsWith("/history") || pathname.startsWith("/appointments");
    
    if (isUserRoute && role === "admin") {
       return NextResponse.redirect(new URL("/admin/dashboard", request.url));
    }

    if (isUserRoute && role !== "user" && role !== "doctor") {
      return NextResponse.redirect(new URL("/login", request.url));
    }

    return NextResponse.next();
  } catch {
    // Invalid/expired token — clear and redirect to login
    const response = NextResponse.redirect(new URL("/login", request.url));
    response.cookies.delete(COOKIE_NAME);
    return response;
  }
}

export const config = {
  matcher: [
    /*
     * Match all request paths except:
     * - _next/static (static files)
     * - _next/image (image optimization)
     * - favicon.ico
     */
    "/((?!_next/static|_next/image|favicon.ico).*)",
  ],
};
