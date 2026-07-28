import type { Metadata } from "next";
import { ThemeProvider } from "@/components/theme-provider";
import { Nav } from "@/components/nav";
import { Toaster } from "@/components/ui/toaster";
import "./globals.css";

export const metadata: Metadata = {
  title: "Reveal — Prompt-to-Prompt Studio",
  description:
    "Edit diffusion images by editing the prompt, powered by Google's Prompt-to-Prompt cross-attention control.",
};

// Font stack note: this project uses next/font/google in the reference
// design (Fraunces for display, Inter for body/UI, JetBrains Mono for
// numeric/technical data - seed, steps, guidance scale). That import is
// commented out here because this sandbox has no network route to
// fonts.gstatic.com to fetch them at build time; in a normal dev/CI
// environment with internet access, uncomment the block below and the
// CSS variables it defines will pick up automatically (see the
// `fontFamily` mapping in tailwind.config.ts).
//
// import { Fraunces, Inter, JetBrains_Mono } from "next/font/google";
// const fraunces = Fraunces({ subsets: ["latin"], variable: "--font-display" });
// const inter = Inter({ subsets: ["latin"], variable: "--font-sans" });
// const jbMono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono" });

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="font-sans antialiased" style={{
        // Fallback font stack while next/font is disabled in this sandbox -
        // see note above. Swap for the fraunces/inter/jbMono class names
        // once next/font/google is enabled.
        // @ts-expect-error -- CSS custom properties
        "--font-display": "Georgia, 'Iowan Old Style', serif",
        "--font-sans": "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "--font-mono": "'SFMono-Regular', Consolas, 'Liberation Mono', monospace",
      }}>
        <ThemeProvider>
          <Nav />
          <main className="mx-auto min-h-[calc(100vh-3.5rem)] max-w-6xl px-4 py-8">{children}</main>
          <Toaster />
        </ThemeProvider>
      </body>
    </html>
  );
}
