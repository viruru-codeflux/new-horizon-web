import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Sign In — DermAI",
  description: "Sign in to DermAI with your phone number for AI-powered skin analysis.",
};

export default function LoginLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      {/* Login pages render without the sidebar/navbar */}
      {children}
    </>
  );
}
