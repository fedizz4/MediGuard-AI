/**
 * Main Interactive Chat Window with Streaming SSE, Blinking Cursor,
 * Citation Badges, and Abort Controls.
 */

import React, { useState, useRef, useEffect } from "react";
import { Send, Square, Sparkles, Loader2, Info } from "lucide-react";
import { useChatStream, ChunkCitation } from "./useChatStream";
import { SourceDrawer } from "./SourceDrawer";

export const ChatWindow: React.FC = () => {
  const [inputPrompt, setInputPrompt] = useState("");
  const {
    messages,
    streamState,
    selectedCitation,
    setSelectedCitation,
    sendMessage,
    stopGeneration,
  } = useChatStream("/api/v1/chat/stream");

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Auto-scroll on new tokens
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamState]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputPrompt.trim() || streamState.status === "streaming" || streamState.status === "searching") {
      return;
    }
    const promptToSend = inputPrompt;
    setInputPrompt("");
    sendMessage(promptToSend);
  };

  const isStreaming = streamState.status === "streaming" || streamState.status === "searching" || streamState.status === "reranking";

  return (
    <div className="flex h-screen flex-col bg-slate-50 text-slate-900 font-sans">
      {/* Navigation Bar */}
      <header className="flex h-16 items-center justify-between border-b border-slate-200 bg-white px-8 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 text-white shadow">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold text-slate-900">MediGuard AI — Assistant Médical</h1>
            <p className="text-xs text-slate-500 font-medium">Pipeline RAG Hybride : Qdrant + BM25 + Cross-Encoder + Ollama/Mistral</p>
          </div>
        </div>

        {/* Global Latency Indicator */}
        <div className="flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-600">
          <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
          SSE Streaming Active
        </div>
      </header>

      {/* Messages Viewport */}
      <main className="flex-1 overflow-y-auto px-4 py-8">
        <div className="mx-auto max-w-4xl space-y-6">
          {messages.length === 0 && (
            <div className="my-20 flex flex-col items-center justify-center text-center">
              <div className="rounded-2xl bg-blue-50 p-6 shadow-inner">
                <Sparkles className="h-10 w-10 text-blue-600 mb-2 mx-auto" />
                <h2 className="text-lg font-bold text-slate-900">Posez une question médicale</h2>
                <p className="mt-1 max-w-md text-xs text-slate-500 leading-relaxed">
                 MediGuard AI interroge les protocoles HAS et dossiers patients, applique un reranking Cross-Encoder et cite ses sources médicales transparentes.
                </p>
              </div>
            </div>
          )}

          {messages.map((message) => (
            <div
              key={message.id}
              className={`flex flex-col ${
                message.role === "user" ? "items-end" : "items-start"
              }`}
            >
              <div
                className={`max-w-[85%] rounded-2xl p-5 shadow-sm ${
                  message.role === "user"
                    ? "bg-blue-600 text-white"
                    : "bg-white text-slate-800 border border-slate-200"
                }`}
              >
                <div className="text-sm leading-relaxed whitespace-pre-wrap">
                  {message.content}
                  {/* Blinking cursor during streaming */}
                  {message.role === "assistant" &&
                    isStreaming &&
                    message.content.length > 0 &&
                    message.id === messages[messages.length - 1]?.id && (
                      <span className="inline-block h-4 w-1.5 ml-1 bg-blue-600 animate-pulse align-middle" />
                    )}
                </div>

                {/* Citations Badges */}
                {message.citations && message.citations.length > 0 && (
                  <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-slate-400">Sources Citées :</span>
                    {message.citations.map((c, idx) => (
                      <button
                        key={c.chunk_id}
                        onClick={() => setSelectedCitation(c)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700 hover:bg-blue-100 transition shadow-2xs"
                      >
                        <span className="font-bold">[{idx + 1}]</span>
                        <span className="truncate max-w-[130px]">{c.document_id}</span>
                        <span className="text-[10px] opacity-75 font-mono">{Math.round(c.score * 100)}%</span>
                      </button>
                    ))}
                  </div>
                )}

                {/* Telemetry Footer */}
                {message.role === "assistant" && (message.ttft_ms || message.latency_ms) && (
                  <div className="mt-3 flex items-center gap-4 text-[11px] text-slate-400 font-mono">
                    {message.ttft_ms && <span>TTFT: <strong className="text-slate-600">{message.ttft_ms} ms</strong></span>}
                    {message.latency_ms && <span>Total: <strong className="text-slate-600">{message.latency_ms} ms</strong></span>}
                  </div>
                )}
              </div>
            </div>
          ))}

          {/* Status notification banner during retrieval/rerank */}
          {isStreaming && streamState.status !== "streaming" && (
            <div className="flex items-center gap-2 text-xs text-blue-600 bg-blue-50 border border-blue-200 rounded-lg px-4 py-2 w-fit">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>{streamState.statusMessage}</span>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </main>

      {/* Input Bar */}
      <footer className="border-t border-slate-200 bg-white p-4">
        <form onSubmit={handleSubmit} className="mx-auto flex max-w-4xl items-center gap-3">
          <input
            type="text"
            value={inputPrompt}
            onChange={(e) => setInputPrompt(e.target.value)}
            disabled={isStreaming}
            placeholder="Posez votre question médicale (ex: protocole AVC, thrombolyse, bilan biologique)..."            className="flex-1 rounded-xl border border-slate-300 px-4 py-3 text-sm focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:bg-slate-100"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={stopGeneration}
              className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-rose-700 transition"
            >
              <Square className="h-4 w-4 fill-white" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!inputPrompt.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-50 transition"
            >
              <Send className="h-4 w-4" />
              Envoyer
            </button>
          )}
        </form>
      </footer>

      {/* Side-over Inspection Drawer */}
      <SourceDrawer
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </div>
  );
};

