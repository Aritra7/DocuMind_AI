"use client";

import { useParams, useRouter } from "next/navigation";
import { useState, useEffect, useRef } from "react";
import Link from "next/link";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Message = {
  role: "user" | "assistant";
  content: string;
};

export default function DocumentDetailPage() {
  const params = useParams();
  const router = useRouter();
  const docId = params?.id as string;
  const [doc, setDoc] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [isAsking, setIsAsking] = useState(false);
  const [activeTab, setActiveTab] = useState<"summary" | "qa">("summary");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    loadDoc();
    const interval = setInterval(loadDoc, 5000);
    return () => clearInterval(interval);
  }, [docId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function loadDoc() {
    try {
      const res = await fetch(`${API_URL}/documents/${docId}`);
      if (res.ok) {
        const data = await res.json();
        setDoc(data);
      } else {
        console.error("Failed to load document");
      }
    } catch (err) {
      console.error("Failed to load document:", err);
    } finally {
      setLoading(false);
    }
  }

  async function handleAskQuestion(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim() || isAsking) return;

    const userMessage: Message = { role: "user", content: question };
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsAsking(true);

    try {
      const res = await fetch(`${API_URL}/documents/${docId}/qa`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: userMessage.content }),
      });

      if (!res.ok) throw new Error("Failed to get answer");

      const data = await res.json();
      const assistantMessage: Message = {
        role: "assistant",
        content: data.answer,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err: any) {
      const errorMessage: Message = {
        role: "assistant",
        content: "Sorry, I couldn't process your question. Please try again.",
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsAsking(false);
    }
  }

  async function handleDelete() {
    if (!confirm("Are you sure you want to delete this document?")) return;

    try {
      const res = await fetch(`${API_URL}/documents/${docId}`, {
        method: "DELETE",
      });

      if (res.ok) {
        router.push("/documents");
      } else {
        alert("Failed to delete document");
      }
    } catch (err) {
      alert("Failed to delete document");
    }
  }

  if (loading) {
    return (
      <div className="min-h-screen bg-black">
        <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20">
          <div className="flex items-center justify-center min-h-[60vh]">
            <div className="text-center">
              <div className="w-16 h-16 mx-auto mb-4 rounded-full border-4 border-[#0055FE]/30 border-t-[#0055FE] animate-spin" />
              <p className="text-white/70 text-lg">Loading document...</p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!doc) {
    return (
      <div className="min-h-screen bg-black">
        <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20">
          <div className="text-center py-24 rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0">
            <h2 className="mb-6 text-4xl font-bold text-white">
              Document not found
            </h2>
            <Link
              href="/documents"
              className="text-white/60 hover:text-white transition-colors inline-flex items-center gap-2"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
              </svg>
              Back to documents
            </Link>
          </div>
        </div>
      </div>
    );
  }

  const isReady = doc.status.toUpperCase() === "READY";

  return (
    <div className="min-h-screen bg-black">
      <div className="mx-auto max-w-7xl px-6 sm:px-8 lg:px-12 pt-32 pb-20 sm:pt-40 sm:pb-24">
        {/* Header */}
        <div className="mb-12">
          <Link
            href="/documents"
            className="inline-flex items-center gap-2 text-white/60 hover:text-white transition-colors mb-8 group"
          >
            <svg className="w-4 h-4 group-hover:-translate-x-1 transition-transform" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
            </svg>
            Back to Documents
          </Link>

          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
            <div className="flex-1">
              <div className="mb-6">
                <span className="inline-block rounded-full bg-[#0055FE]/10 border border-[#0055FE]/20 px-4 py-2 text-xs font-bold text-[#0055FE]">
                  DOCUMENT DETAILS
                </span>
              </div>

              <h1 className="mb-6 text-3xl sm:text-4xl lg:text-5xl font-bold leading-tight tracking-tight text-white break-words">
                {doc.filename}
              </h1>

              <div className="flex items-center gap-4 flex-wrap">
                <span
                  className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold border ${
                    isReady
                      ? "bg-green-500/20 text-green-400 border-green-500/30"
                      : doc.status === "PROCESSING"
                      ? "bg-yellow-500/20 text-yellow-400 border-yellow-500/30"
                      : "bg-red-500/20 text-red-400 border-red-500/30"
                  }`}
                >
                  {isReady ? (
                    <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                      <path
                        fillRule="evenodd"
                        d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
                        clipRule="evenodd"
                      />
                    </svg>
                  ) : (
                    <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                  )}
                  {doc.status}
                </span>

                {doc.page_count && (
                  <span className="flex items-center gap-2 text-white/60">
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 21h10a2 2 0 002-2V9.414a1 1 0 00-.293-.707l-5.414-5.414A1 1 0 0012.586 3H7a2 2 0 00-2 2v14a2 2 0 002 2z" />
                    </svg>
                    {doc.page_count} {doc.page_count === 1 ? "page" : "pages"}
                  </span>
                )}

                {doc.created_at && (
                  <span className="flex items-center gap-2 text-white/60">
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" />
                    </svg>
                    {new Date(doc.created_at).toLocaleDateString()}
                  </span>
                )}
              </div>
            </div>

            <button
              onClick={handleDelete}
              className="inline-flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-6 py-3 text-sm font-semibold text-red-400 hover:bg-red-500/20 transition-all"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
              </svg>
              Delete Document
            </button>
          </div>
        </div>

        {/* Divider */}
        <div className="mb-12 h-px w-full bg-gradient-to-r from-transparent via-white/10 to-transparent" />

        {!isReady ? (
          <div className="rounded-2xl border border-yellow-500/30 bg-yellow-500/5 p-12 sm:p-16 text-center">
            <div className="w-16 h-16 mx-auto mb-6 rounded-full border-4 border-yellow-500/30 border-t-yellow-500 animate-spin" />
            <h3 className="mb-4 text-2xl sm:text-3xl font-bold text-white">
              {doc.status === "PROCESSING" ? "Processing Document..." : "Analyzing Document..."}
            </h3>
            <p className="text-lg text-white/70 max-w-md mx-auto">
              AI is analyzing your document. This usually takes a few moments. The page will update automatically.
            </p>
          </div>
        ) : (
          <>
            {/* Tabs */}
            <div className="mb-8 flex gap-2 border-b border-white/10">
              <button
                onClick={() => setActiveTab("summary")}
                className={`relative px-6 py-3 text-sm font-semibold transition-colors ${
                  activeTab === "summary" ? "text-white" : "text-white/60 hover:text-white"
                }`}
              >
                Summary & Insights
                {activeTab === "summary" && (
                  <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#0055FE]" />
                )}
              </button>
              <button
                onClick={() => setActiveTab("qa")}
                className={`relative px-6 py-3 text-sm font-semibold transition-colors ${
                  activeTab === "qa" ? "text-white" : "text-white/60 hover:text-white"
                }`}
              >
                Ask Questions
                {activeTab === "qa" && (
                  <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#0055FE]" />
                )}
              </button>
            </div>

            {/* Content */}
            {activeTab === "summary" ? (
              <div className="space-y-8">
                {/* Summary */}
                {doc.summary ? (
                  <div className="rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-8">
                    <div className="mb-6 flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#0055FE]/20">
                        <svg className="w-5 h-5 text-[#0055FE]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                        </svg>
                      </div>
                      <h2 className="text-2xl font-bold text-white">Document Summary</h2>
                    </div>
                    <p className="text-base leading-relaxed text-white/80 whitespace-pre-wrap">
                      {doc.summary}
                    </p>
                  </div>
                ) : (
                  <div className="rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-12 text-center">
                    <p className="text-white/60">No summary available yet</p>
                  </div>
                )}

                {/* Key Points */}
                {doc.key_points && doc.key_points.length > 0 && (
                  <div className="rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-8">
                    <div className="mb-6 flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#0055FE]/20">
                        <svg className="w-5 h-5 text-[#0055FE]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" />
                        </svg>
                      </div>
                      <h2 className="text-2xl font-bold text-white">Key Points</h2>
                    </div>
                    <ul className="space-y-3">
                      {doc.key_points.map((point: string, i: number) => (
                        <li key={i} className="flex items-start gap-3">
                          <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#0055FE] mt-0.5">
                            <svg className="w-3 h-3 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" />
                            </svg>
                          </div>
                          <span className="flex-1 text-base leading-relaxed text-white/80">{point}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-6">
                {/* Messages */}
                <div className="rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-white/0 p-6 min-h-[400px] max-h-[600px] overflow-y-auto">
                  {messages.length === 0 ? (
                    <div className="flex items-center justify-center h-full text-center">
                      <div>
                        <div className="mx-auto mb-6 flex h-16 w-16 items-center justify-center rounded-full bg-[#0055FE]/20">
                          <svg className="w-8 h-8 text-[#0055FE]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
                          </svg>
                        </div>
                        <h3 className="mb-2 text-xl font-bold text-white">Ask anything about this document</h3>
                        <p className="text-white/60">Start a conversation by asking a question below</p>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-4">
                      {messages.map((msg, i) => (
                        <div
                          key={i}
                          className={`flex gap-4 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                        >
                          {msg.role === "assistant" && (
                            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0055FE]">
                              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                              </svg>
                            </div>
                          )}
                          <div
                            className={`max-w-[80%] rounded-2xl px-6 py-4 ${
                              msg.role === "user"
                                ? "bg-[#0055FE] text-white"
                                : "bg-white/10 border border-white/10 text-white/90"
                            }`}
                          >
                            <p className="text-sm leading-relaxed whitespace-pre-wrap">{msg.content}</p>
                          </div>
                          {msg.role === "user" && (
                            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-white/10">
                              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                              </svg>
                            </div>
                          )}
                        </div>
                      ))}
                      {isAsking && (
                        <div className="flex gap-4 justify-start">
                          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0055FE]">
                            <svg className="w-5 h-5 text-white animate-pulse" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                            </svg>
                          </div>
                          <div className="max-w-[80%] rounded-2xl px-6 py-4 bg-white/10 border border-white/10">
                            <p className="text-sm text-white/60">Thinking...</p>
                          </div>
                        </div>
                      )}
                      <div ref={messagesEndRef} />
                    </div>
                  )}
                </div>

                {/* Question Input */}
                <form onSubmit={handleAskQuestion} className="flex gap-3">
                  <input
                    type="text"
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="Ask a question about this document..."
                    disabled={isAsking}
                    className="flex-1 rounded-xl border border-white/10 bg-white/5 px-6 py-4 text-white placeholder:text-white/40 focus:border-[#0055FE]/50 focus:bg-white/10 focus:outline-none disabled:opacity-50"
                  />
                  <button
                    type="submit"
                    disabled={!question.trim() || isAsking}
                    className="rounded-xl bg-[#0055FE] px-8 py-4 font-semibold text-white hover:bg-[#0055FE]/90 transition-all disabled:opacity-50 disabled:cursor-not-allowed hover:scale-105"
                  >
                    {isAsking ? (
                      <svg className="animate-spin h-5 w-5" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                      </svg>
                    ) : (
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8" />
                      </svg>
                    )}
                  </button>
                </form>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
