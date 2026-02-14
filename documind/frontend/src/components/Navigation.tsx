"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Navigation() {
  const pathname = usePathname();

  const isActive = (path: string) => pathname === path;

  return (
    <header className="fixed top-0 left-0 right-0 z-50 border-b border-white/10 bg-black/80 backdrop-blur-md">
      <nav className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 py-4">
        <div className="flex items-center justify-between">
          <Link href="/" className="text-xl font-bold text-white tracking-tight">
            DocuMind <span className="text-[#0055FE]">AI</span>
          </Link>

          <div className="flex items-center gap-8">
            <Link
              href="/"
              className={`text-sm font-medium transition-colors ${
                isActive('/') ? 'text-white' : 'text-white/60 hover:text-white'
              }`}
            >
              Home
            </Link>
            <Link
              href="/documents"
              className={`text-sm font-medium transition-colors ${
                isActive('/documents') ? 'text-white' : 'text-white/60 hover:text-white'
              }`}
            >
              Documents
            </Link>
            <Link
              href="/upload"
              className={`text-sm font-medium transition-colors ${
                isActive('/upload') ? 'text-white' : 'text-white/60 hover:text-white'
              }`}
            >
              Upload
            </Link>
            <Link
              href="/upload"
              className="ml-2 rounded-lg bg-[#0055FE] px-5 py-2 text-sm font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105"
            >
              Get Started →
            </Link>
          </div>
        </div>
      </nav>
    </header>
  );
}
