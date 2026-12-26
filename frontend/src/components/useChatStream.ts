import { useState, useCallback, useRef } from "react";

export interface ChunkCitation {
  chunk_id: string;
  document_id: string;
  score: number;
  content_snippet: string;
  metadata: Record<string, any>;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: ChunkCitation[];
  ttft_ms?: number;
  latency_ms?: number;
}

export interface StreamState {
  status: "idle" | "searching" | "reranking" | "streaming" | "done" | "error";
  statusMessage: string;
}

export const useChatStream = (endpoint: string) => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [streamState, setStreamState] = useState<StreamState>({
    status: "idle",
    statusMessage: "",
  });
  const [selectedCitation, setSelectedCitation] = useState<ChunkCitation | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const stopGeneration = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  const sendMessage = useCallback(
    async (prompt: string) => {
      const userMessage: Message = {
        id: crypto.randomUUID(),
        role: "user",
        content: prompt,
      };
      setMessages((prev) => [...prev, userMessage]);

      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: "",
        citations: [],
      };

      setStreamState({ status: "searching", statusMessage: "Recherche hybride en cours..." });
      abortControllerRef.current = new AbortController();

      try {
        const response = await fetch(`http://localhost:8000${endpoint}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, top_k: 5 }),
          signal: abortControllerRef.current.signal,
        });

        if (!response.ok) throw new Error("Erreur serveur");

        const reader = response.body?.getReader();
        if (!reader) throw new Error("Pas de stream");

        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            if (line.startsWith("data: ")) {
              const dataStr = line.slice(6).trim();
              if (!dataStr) continue;

              try {
                const data = JSON.parse(dataStr);

                switch (data.type) {
                  case "status":
                    setStreamState({
                      status: data.step === "retrieval" ? "searching" 
                             : data.step === "reranking" ? "reranking" 
                             : "streaming",
                      statusMessage: data.message,
                    });
                    break;

                  case "sources":
                    assistantMessage.citations = data.citations;
                    setMessages((prev) => {
                      const updated = [...prev];
                      const idx = updated.findIndex((m) => m.id === assistantMessage.id);
                      if (idx >= 0) updated[idx] = { ...assistantMessage };
                      else updated.push({ ...assistantMessage });
                      return updated;
                    });
                    break;

                  case "token":
                    assistantMessage.content += data.content;
                    setMessages((prev) => {
                      const updated = [...prev];
                      const idx = updated.findIndex((m) => m.id === assistantMessage.id);
                      if (idx >= 0) updated[idx] = { ...assistantMessage };
                      else updated.push({ ...assistantMessage });
                      return updated;
                    });
                    break;

                  case "done":
                    assistantMessage.latency_ms = data.total_latency_ms;
                    setStreamState({ status: "done", statusMessage: "Terminé" });
                    break;

                  case "error":
                    setStreamState({ status: "error", statusMessage: data.message });
                    break;
                }
              } catch (e) {
                console.error("Parse error:", e);
              }
            }
          }
        }
      } catch (error: any) {
        if (error.name !== "AbortError") {
          setStreamState({ status: "error", statusMessage: error.message });
        }
      }
    },
    [endpoint]
  );

  return {
    messages,
    streamState,
    selectedCitation,
    setSelectedCitation,
    sendMessage,
    stopGeneration,
  };
};