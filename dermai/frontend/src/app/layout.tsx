import type { Metadata } from "next";
import "./globals.css";
import { Providers } from "@/components/Providers";

export const metadata: Metadata = {
  title: "DermAI — AI-Powered Skin Analysis",
  description:
    "Upload a photo, get instant AI analysis for 24+ skin conditions with uncertainty scores, Grad-CAM heatmaps, and doctor referral.",
  keywords: [
    "skin analysis",
    "dermatology AI",
    "skin disease detection",
    "melanoma screening",
    "Grad-CAM",
    "dermatologist",
  ],
  openGraph: {
    title: "DermAI — AI-Powered Skin Analysis",
    description:
      "Clinical-precision AI skin analysis. 24+ conditions. Instant results.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="preconnect"
          href="https://fonts.gstatic.com"
          crossOrigin="anonymous"
        />
        <link
          href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=DM+Serif+Display&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="min-h-screen bg-warm-white antialiased">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
