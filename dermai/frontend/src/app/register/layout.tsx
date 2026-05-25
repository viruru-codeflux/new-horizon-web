import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Complete Registration — DermAI",
  description: "Set up your DermAI profile as a patient or doctor.",
};

export default function RegisterLayout({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}
