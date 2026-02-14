"use client";

import { useEffect, useState } from "react";
import Link from "next/link";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type DocumentItem = {
  id: number;
  filename: string;
  status: "READY" | "PROCESSING" | "FAILED";
  page_count?: number;
  has_summary?: boolean;
  created_at?: string;
};

export default function DocumentsPage() {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    loadDocs();
    // Poll for updates every 3 seconds
    const interval = setInterval(loadDocs, 3000);
    return () => clearInterval(interval);
  }, []);

  async function loadDocs() {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (!res.ok) {
        throw new Error(`Error fetching docs: ${res.statusText}`);
      }
      const data = await res.json();
      setDocs(data);
      setError("");
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const getStatusColor = (status: string) => {
    switch (status) {
      case "READY":
        return "bg-green-500/20 text-green-400 border-green-500/30";
      case "PROCESSING":
        return "bg-yellow-500/20 text-yellow-400 border-yellow-500/30";
      case "FAILED":
        return "bg-red-500/20 text-red-400 border-red-500/30";
      default:
        return "bg-gray-500/20 text-gray-400 border-gray-500/30";
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case "READY":
        return (
          <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
              clipRule="evenodd"
            />
          </svg>
        );
      case "PROCESSING":
        return (
          <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
            <circle
              className="opacity-25"
              cx="12"
              cy="12"
              r="10"
              stroke="currentColor"
              strokeWidth="4"
            />
            <path
              className="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
            />
          </svg>
        );
      case "FAILED":
        return (
          <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
              clipRule="evenodd"
            />
          </svg>
        );
      default:
        return null;
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-black">
        <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20">
          <div className="flex items-center justify-center min-h-[60vh]">
            <div className="text-center">
              <div className="w-16 h-16 mx-auto mb-4 rounded-full border-4 border-[#0055FE]/30 border-t-[#0055FE] animate-spin" />
              <p className="text-white/70 text-lg">Loading documents...</p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-black">
      <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20 sm:pt-40 sm:pb-24">
        {/* Header */}
        <div className="mb-12">
          <div className="mb-6">
            <span className="inline-block rounded-full bg-[#0055FE]/10 border border-[#0055FE]/20 px-4 py-2 text-xs font-bold text-[#0055FE]">
              MY DOCUMENTS
            </span>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-6">
            <div>
              <h1 className="mb-3 text-4xl sm:text-5xl lg:text-6xl font-bold leading-tight tracking-tight text-white">
                Your Documents
              </h1>
              <p className="text-lg sm:text-xl text-white/70">
                {docs.length} {docs.length === 1 ? "document" : "documents"} uploaded
              </p>
            </div>

            <Link
              href="/upload"
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0055FE] px-6 py-3 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
              </svg>
              Upload New
            </Link>
          </div>
        </div>

        {error && (
          <div className="mb-8 rounded-xl border border-red-500/50 bg-red-500/10 p-4 text-center">
            <p className="text-red-300 font-medium">{error}</p>
          </div>
        )}

        {/* Documents Grid */}
        {docs.length === 0 ? (
          <div className="text-center py-24 rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0">
            <div className="mx-auto mb-8 flex h-24 w-24 items-center justify-center rounded-2xl bg-[#0055FE]/20 border border-[#0055FE]/30">
              <svg
                className="w-12 h-12 text-[#0055FE]"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                />
              </svg>
            </div>
            <h3 className="mb-4 text-2xl font-bold text-white">
              No documents yet
            </h3>
            <p className="mb-8 text-white/70 max-w-md mx-auto">
              Upload your first PDF to get started with AI-powered document analysis
            </p>
            <Link
              href="/upload"
              className="inline-block rounded-lg bg-[#0055FE] px-8 py-4 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
            >
              Upload Your First Document
            </Link>
          </div>
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
            {docs.map((doc) => (
              <Link
                key={doc.id}
                href={doc.status === "READY" ? `/documents/${doc.id}` : "#"}
                className={`group rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-6 hover:border-[#0055FE]/50 hover:from-white/10 hover:to-white/5 transition-all ${
                  doc.status === "READY" ? "" : "pointer-events-none opacity-60"
                }`}
              >
                {/* Document Icon */}
                <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-xl bg-[#0055FE]/20 border border-[#0055FE]/30 group-hover:scale-110 transition-transform">
                  <svg
                    className="w-7 h-7 text-[#0055FE]"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                    />
                  </svg>
                </div>

                {/* Document Info */}
                <h3 className="mb-3 text-lg font-bold text-white truncate group-hover:text-[#0055FE] transition-colors">
                  {doc.filename}
                </h3>

                <div className="mb-4">
                  <span
                    className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold border ${getStatusColor(
                      doc.status
                    )}`}
                  >
                    {getStatusIcon(doc.status)}
                    {doc.status}
                  </span>
                </div>

                {/* Metadata */}
                <div className="space-y-2 text-sm text-white/60">
                  {doc.page_count && (
                    <div className="flex items-center gap-2">
                      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M7 21h10a2 2 0 002-2V9.414a1 1 0 00-.293-.707l-5.414-5.414A1 1 0 0012.586 3H7a2 2 0 00-2 2v14a2 2 0 002 2z"
                        />
                      </svg>
                      {doc.page_count} pages
                    </div>
                  )}
                  {doc.has_summary && (
                    <div className="flex items-center gap-2">
                      <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                        <path
                          fillRule="evenodd"
                          d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
                          clipRule="evenodd"
                        />
                      </svg>
                      AI analysis complete
                    </div>
                  )}
                </div>

                {doc.status === "READY" && (
                  <div className="mt-5 flex items-center gap-2 text-[#0055FE] font-semibold group-hover:gap-3 transition-all">
                    <span className="text-sm">View Document</span>
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M13 7l5 5m0 0l-5 5m5-5H6"
                      />
                    </svg>
                  </div>
                )}
              </Link>
            ))}
          </div>
        )}

        <div className="mt-12 text-center">
          <Link href="/" className="text-white/60 hover:text-white transition-colors inline-flex items-center gap-2">
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
            </svg>
            Back to Home
          </Link>
        </div>
      </div>
    </div>
  );
}