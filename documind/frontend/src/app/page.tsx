"use client";

import Link from "next/link";

export default function Home() {
  return (
    <div className="min-h-screen bg-black">
      <div className="mx-auto max-w-7xl">
        {/* Hero Section */}
        <section className="px-6 sm:px-8 lg:px-12 pt-32 pb-20 sm:pt-40 sm:pb-24">
          <div className="mb-6">
            <span className="inline-flex items-center gap-2 rounded-full bg-[#0055FE]/10 border border-[#0055FE]/20 px-4 py-2">
              <span className="text-xs font-bold text-[#0055FE]">NEW</span>
              <span className="text-xs text-white/80">AI-Powered Document Analysis</span>
            </span>
          </div>

          <h1 className="mb-6 max-w-4xl text-5xl sm:text-6xl lg:text-7xl font-bold leading-tight tracking-tight text-white">
            Transform Your Documents
            <br />
            Into{" "}
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-[#0055FE] to-blue-400">
              Actionable Insights
            </span>
          </h1>

          <p className="mb-10 max-w-2xl text-lg sm:text-xl leading-relaxed text-white/70">
            Upload any PDF and let our AI analyze, summarize, and answer questions about your documents instantly.
            Powered by Claude AI and advanced RAG technology.
          </p>

          <div className="flex flex-wrap items-center gap-4">
            <Link
              href="/upload"
              className="rounded-lg bg-[#0055FE] px-8 py-4 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
            >
              Get Started Free →
            </Link>
            <Link
              href="/documents"
              className="rounded-lg border-2 border-white/20 px-8 py-4 text-base font-semibold text-white hover:border-white/40 hover:bg-white/5 transition-all"
            >
              View Documents
            </Link>
          </div>

          <div className="mt-16 flex items-center gap-4">
            <div className="h-px w-12 bg-gradient-to-r from-transparent via-white/30 to-transparent" />
            <p className="text-sm text-white/50">Powered by Claude AI & Pinecone</p>
          </div>
        </section>

        {/* Divider */}
        <div className="h-px w-full bg-gradient-to-r from-transparent via-white/10 to-transparent" />

        {/* About Section */}
        <section className="px-6 sm:px-8 lg:px-12 py-20 sm:py-24">
          <div className="grid lg:grid-cols-2 gap-12 lg:gap-16 items-center">
            <div className="order-2 lg:order-1 aspect-square flex items-center justify-center rounded-3xl bg-gradient-to-br from-[#0055FE]/20 via-blue-500/10 to-purple-600/20 border border-white/10 relative overflow-hidden">
              <div className="absolute inset-0 bg-[url('/grid.svg')] opacity-20" />
              <div className="relative text-7xl sm:text-8xl">📄</div>
            </div>

            <div className="order-1 lg:order-2">
              <div className="mb-6">
                <span className="inline-block rounded-full bg-white/5 border border-white/10 px-4 py-2 text-xs font-medium text-white/80">
                  HOW IT WORKS
                </span>
              </div>

              <h2 className="mb-6 text-4xl sm:text-5xl font-bold leading-tight tracking-tight text-white">
                Intelligent Document Processing
              </h2>

              <p className="mb-8 text-base sm:text-lg leading-relaxed text-white/70">
                Upload your PDFs and our advanced AI system will analyze every page, extract key information,
                and let you ask questions in natural language.
              </p>

              <div className="mb-10 space-y-4">
                <div className="flex items-start gap-4 p-4 rounded-xl bg-white/5 border border-white/10">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0055FE]">
                    <svg className="h-4 w-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                    </svg>
                  </div>
                  <div>
                    <h3 className="font-semibold text-white mb-1">AI-Powered Analysis</h3>
                    <p className="text-sm text-white/60">Advanced Claude AI processes and understands your documents</p>
                  </div>
                </div>
                <div className="flex items-start gap-4 p-4 rounded-xl bg-white/5 border border-white/10">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0055FE]">
                    <svg className="h-4 w-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                    </svg>
                  </div>
                  <div>
                    <h3 className="font-semibold text-white mb-1">Natural Language Q&A</h3>
                    <p className="text-sm text-white/60">Ask questions and get instant answers from your documents</p>
                  </div>
                </div>
              </div>

              <Link
                href="/upload"
                className="inline-block rounded-lg bg-[#0055FE] px-8 py-4 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
              >
                Start Analyzing Now
              </Link>
            </div>
          </div>
        </section>

        {/* Divider */}
        <div className="h-px w-full bg-gradient-to-r from-transparent via-white/10 to-transparent" />

        {/* Features Section */}
        <section className="px-6 sm:px-8 lg:px-12 py-20 sm:py-24">
          <div className="text-center mb-16">
            <div className="mb-6">
              <span className="inline-block rounded-full bg-white/5 border border-white/10 px-4 py-2 text-xs font-medium text-white/80">
                FEATURES
              </span>
            </div>

            <h2 className="mb-6 text-4xl sm:text-5xl font-bold leading-tight tracking-tight text-white max-w-3xl mx-auto">
              Everything You Need for
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-[#0055FE] to-blue-400"> Document Intelligence</span>
            </h2>
          </div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
            <div className="group rounded-2xl border border-white/10 bg-white/5 p-8 hover:border-[#0055FE]/50 hover:bg-white/10 transition-all">
              <div className="mb-6 flex h-14 w-14 items-center justify-center rounded-xl bg-[#0055FE]/20 text-4xl group-hover:scale-110 transition-transform">
                ⚡
              </div>
              <h3 className="mb-3 text-xl font-bold text-white">Instant Processing</h3>
              <p className="text-white/60">AI analysis begins the moment you upload. Get results in seconds, not hours.</p>
            </div>

            <div className="group rounded-2xl border border-white/10 bg-white/5 p-8 hover:border-[#0055FE]/50 hover:bg-white/10 transition-all">
              <div className="mb-6 flex h-14 w-14 items-center justify-center rounded-xl bg-[#0055FE]/20 text-4xl group-hover:scale-110 transition-transform">
                💡
              </div>
              <h3 className="mb-3 text-xl font-bold text-white">Smart Summaries</h3>
              <p className="text-white/60">Automatically extract key points, summaries, and critical information.</p>
            </div>

            <div className="group rounded-2xl border border-white/10 bg-white/5 p-8 hover:border-[#0055FE]/50 hover:bg-white/10 transition-all">
              <div className="mb-6 flex h-14 w-14 items-center justify-center rounded-xl bg-[#0055FE]/20 text-4xl group-hover:scale-110 transition-transform">
                🤖
              </div>
              <h3 className="mb-3 text-xl font-bold text-white">AI Q&A</h3>
              <p className="text-white/60">Ask anything about your documents and get accurate, contextual answers.</p>
            </div>
          </div>
        </section>

        {/* CTA Section */}
        <section className="px-6 sm:px-8 lg:px-12 py-24 sm:py-32 text-center">
          <div className="max-w-4xl mx-auto">
            <h2 className="mb-6 text-4xl sm:text-5xl lg:text-6xl font-bold leading-tight tracking-tight text-white">
              Ready to Transform Your
              <br />
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-[#0055FE] to-blue-400">
                Document Workflow?
              </span>
            </h2>
            <p className="mb-10 text-lg sm:text-xl text-white/70 max-w-2xl mx-auto">
              Join thousands of users who are already using AI to unlock insights from their documents
            </p>
            <Link
              href="/upload"
              className="inline-block rounded-lg bg-[#0055FE] px-10 py-4 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
            >
              Get Started for Free →
            </Link>
          </div>
        </section>
      </div>
    </div>
  );
}
