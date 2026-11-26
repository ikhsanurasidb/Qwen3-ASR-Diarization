import { useEffect, useRef, useState } from "react";
import type { Draft, Episode } from "./model";

interface Pending extends Draft {
  base_revision: number;
  operation_id: string;
  reviewed_ranges?: Record<string, { start_sample: number; end_sample: number }[]>;
  finalize?: boolean;
}
interface SavedDraft { base: number; draft: Draft; pending?: Pending }
type Status = "saved" | "pending" | "saving" | "conflict" | "error";
export const body = (episode: Draft): Draft => ({ turns: episode.turns, words: episode.words });
const equal = (a: Draft, b: Draft) => JSON.stringify(body(a)) === JSON.stringify(body(b));

export function useAutosave(
  episode: Episode | null, draft: Draft, applyDraft: (draft: Draft) => void,
) {
  const active = useRef<SavedDraft | null>(null);
  const acknowledged = useRef<Draft>({ turns: [], words: [] });
  const current = useRef(draft);
  const busy = useRef(false);
  const blocked = useRef(false);
  const [status, setStatus] = useState<Status>("saved");
  const [revision, setRevision] = useState(0);
  const [finalized, setFinalized] = useState(false);
  const [message, setMessage] = useState("");
  const key = episode && !episode.read_only ? `qwen-annotation:${episode.draft_key}` : null;

  function persist() {
    if (!key || !active.current) return;
    try {
      localStorage.setItem(key, JSON.stringify(active.current));
    } catch {
      setMessage("Draf tidak bisa dicadangkan di browser.");
    }
  }

  function restore(server: Episode): Draft {
    const baseline = body(server);
    acknowledged.current = baseline;
    setRevision(server.revision);
    setFinalized(server.finalized);
    if (server.read_only) {
      active.current = null;
      return baseline;
    }
    let local: SavedDraft | null = null;
    try {
      local = JSON.parse(localStorage.getItem(`qwen-annotation:${server.draft_key}`) ?? "null");
      if (!local || typeof local.base !== "number" || !Array.isArray(local.draft?.turns) ||
          !Array.isArray(local.draft?.words)) local = null;
    } catch { /* Storage may be disabled. */ }
    if (!local || (!local.pending && equal(local.draft, baseline))) {
      active.current = { base: server.revision, draft: baseline };
    } else {
      active.current = local;
      setStatus("pending");
    }
    return active.current.draft;
  }

  async function flush(finalize = false) {
    const state = active.current;
    if (!episode || episode.read_only || !state || busy.current || blocked.current) return;
    const latest = current.current;
    if (!finalize && !state.pending && equal(latest, acknowledged.current)) return;
    const full = [{ start_sample: 0, end_sample: episode.episode.sample_count }];
    const request: Pending = state.pending ?? {
      ...latest, base_revision: state.base, operation_id: crypto.randomUUID(),
      ...(finalize ? { finalize: true, reviewed_ranges: { diarization: full, transcript: full } } : {}),
    };
    active.current = { ...state, draft: latest, pending: request };
    persist();
    busy.current = true;
    setStatus("saving");
    try {
      const response = await fetch("./api/episode", {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
      if (response.status === 409) {
        blocked.current = true;
        setStatus("conflict");
        setMessage("Versi server berubah. Draf lokal masih tersedia.");
        return;
      }
      if (!response.ok) {
        const error = await response.json();
        if (response.status === 422 && active.current) {
          // The server rejected this payload without writing a revision.
          delete active.current.pending;
          persist();
        }
        throw new Error(typeof error.detail === "string" ? error.detail : "Penyimpanan gagal.");
      }
      const saved: Episode = await response.json();
      const moreEdits = !equal(current.current, request);
      const canonical = body(saved);
      acknowledged.current = canonical;
      active.current = { base: saved.revision, draft: moreEdits ? current.current : canonical };
      if (!moreEdits) {
        current.current = canonical;
        applyDraft(canonical);
      }
      setRevision(saved.revision);
      setFinalized(saved.finalized);
      setStatus(moreEdits ? "pending" : "saved");
      setMessage("");
      persist();
      if (moreEdits) window.setTimeout(() => void flush(), 0);
    } catch (error) {
      setStatus("error");
      setMessage(error instanceof Error ? error.message : "Penyimpanan gagal.");
    } finally {
      busy.current = false;
    }
  }

  useEffect(() => {
    current.current = draft;
    if (!episode || episode.read_only || !active.current) return;
    active.current.draft = draft;
    persist();
    if (blocked.current || busy.current || (!active.current.pending && equal(draft, acknowledged.current))) return;
    setStatus("pending");
    const timer = window.setTimeout(() => void flush(), 550);
    return () => window.clearTimeout(timer);
  }, [draft, episode]);

  useEffect(() => {
    const retry = () => void flush();
    window.addEventListener("online", retry);
    return () => window.removeEventListener("online", retry);
  }, [episode]);

  async function reload(keepLocal: boolean) {
    if (episode?.read_only) return;
    try {
      const response = await fetch("./api/episode");
      if (!response.ok) throw new Error("Versi server tidak dapat dimuat.");
      const server: Episode = await response.json();
      const canonical = body(server);
      const next = keepLocal ? current.current : canonical;
      acknowledged.current = canonical;
      if (keepLocal && key) {
        // Keep the server version available locally before replacing its draft.
        localStorage.setItem(`${key}:before-conflict-resolution`, JSON.stringify(server));
      }
      active.current = { base: server.revision, draft: next };
      blocked.current = false;
      setStatus(keepLocal ? "pending" : "saved");
      setRevision(server.revision);
      setFinalized(server.finalized);
      setMessage("");
      current.current = next;
      applyDraft({ ...next });
      persist();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Versi server tidak dapat dimuat.");
    }
  }

  return { restore, flush, reload, status, revision, finalized, message };
}
