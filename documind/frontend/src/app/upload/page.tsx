"use client";

import { useState, useRef } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const router = useRouter();

  const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile && selectedFile.type === "application/pdf") {
      setFile(selectedFile);
      setError("");
    } else {
      setError("Please select a PDF file");
    }
  };

  const handleUpload = async () => {
    if (!file) return;

    setUploading(true);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      console.log("Uploading to:", `${API_URL}/documents`);
      const res = await fetch(`${API_URL}/documents`, {
        method: "POST",
        body: formData,
      });

      console.log("Response status:", res.status);

      if (!res.ok) {
        const errorData = await res.json();
        throw new Error(errorData.detail || "Upload failed");
      }

      const data = await res.json();
      router.push(`/documents/${data.doc_id}`);
    } catch (err: any) {
      console.error("Upload error:", err);
      setError(err.message || "Failed to connect to server. Make sure the backend is running on http://localhost:8000");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="min-h-screen bg-black">
      <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20 sm:pt-40 sm:pb-24">
        <div className="mx-auto max-w-3xl">
          <div className="mb-12 text-center">
            <span className="inline-block rounded-full bg-[#0055FE]/10 border border-[#0055FE]/20 px-4 py-2 text-xs font-bold text-[#0055FE] mb-6">
              UPLOAD DOCUMENT
            </span>

            <h1 className="mb-6 text-4xl sm:text-5xl lg:text-6xl font-bold leading-tight tracking-tight text-white">
              Upload Your Document
            </h1>

            <p className="text-lg sm:text-xl text-white/70 max-w-2xl mx-auto">
              Upload a PDF and let our AI analyze it instantly. Get summaries, insights, and ask questions.
            </p>
          </div>

          <div className="mt-12 rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-8 sm:p-12 backdrop-blur-sm">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf"
              onChange={handleFileSelect}
              className="hidden"
            />

            {!file ? (
              <div className="text-center">
                <div className="mx-auto mb-8 flex h-24 w-24 items-center justify-center rounded-2xl bg-gradient-to-br from-[#0055FE] to-blue-500 shadow-lg shadow-[#0055FE]/30">
                  <svg className="h-12 w-12 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                  </svg>
                </div>

                <h3 className="mb-3 text-2xl font-bold text-white">Drop your PDF here</h3>
                <p className="mb-8 text-white/60">or click to browse • Maximum file size: 50MB</p>

                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="rounded-lg bg-[#0055FE] px-8 py-4 text-base font-semibold text-white hover:bg-[#0055FE]/90 transition-all hover:scale-105 shadow-lg shadow-[#0055FE]/20"
                >
                  Select PDF File
                </button>
              </div>
            ) : (
              <div className="space-y-6">
                <div className="rounded-xl border border-white/20 bg-white/10 p-6">
                  <div className="flex items-center justify-between gap-4">
                    <div className="flex items-center gap-4 min-w-0">
                      <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-[#0055FE]">
                        <svg className="h-6 w-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                        </svg>
                      </div>
                      <div className="min-w-0">
                        <p className="text-white font-semibold truncate">{file.name}</p>
                        <p className="text-white/60 text-sm mt-0.5">
                          {(file.size / 1024 / 1024).toFixed(2)} MB
                        </p>
                      </div>
                    </div>
                    <button
                      onClick={() => setFile(null)}
                      disabled={uploading}
                      className="shrink-0 text-white/60 hover:text-white transition-colors disabled:opacity-50"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                      </svg>
                    </button>
                  </div>
                </div>

                <button
                  onClick={handleUpload}
                  disabled={uploading}
                  className="w-full rounded-lg bg-gradient-to-r from-[#0055FE] to-blue-500 px-8 py-4 text-base font-bold text-white hover:from-[#0055FE]/90 hover:to-blue-500/90 transition-all disabled:opacity-50 disabled:cursor-not-allowed shadow-lg shadow-[#0055FE]/30"
                >
                  {uploading ? (
                    <span className="flex items-center justify-center gap-3">
                      <svg className="animate-spin h-5 w-5" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                      </svg>
                      Uploading & Processing...
                    </span>
                  ) : (
                    "Upload & Process with AI →"
                  )}
                </button>
              </div>
            )}

            {error && (
              <div className="mt-6 rounded-xl border border-red-500/50 bg-red-500/10 p-4 text-center">
                <p className="text-red-300 font-medium">{error}</p>
              </div>
            )}
          </div>

          <div className="mt-8 text-center">
            <Link href="/documents" className="text-white/60 hover:text-white transition-colors inline-flex items-center gap-2">
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
              </svg>
              View All Documents
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
