import type { Metadata } from "next";
import { JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";

const grotesk = Space_Grotesk({ variable: "--font-grotesk", subsets: ["latin"] });
const mono = JetBrains_Mono({ variable: "--font-jetbrains", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Grounded Notebook",
  description:
    "Ask questions of your own documents: hybrid retrieval, reranking, an abstention gate and cited LLM answers.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // suppressHydrationWarning: browser extensions add attributes to <html> (e.g. webcrx="")
    // before React loads. It only silences attribute mismatches on this one element.
    <html lang="en" className={`${grotesk.variable} ${mono.variable} h-full antialiased`} suppressHydrationWarning>
      <body className="h-full font-sans text-[15px]">{children}</body>
    </html>
  );
}
