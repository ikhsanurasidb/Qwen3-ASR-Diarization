import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { checkWords, timeLabel, type Draft, type Episode, type Turn, type Word } from "./model";
import { usePlayer } from "./player";
import { useAutosave } from "./autosave";
import { Timeline } from "./Timeline";
import { Transcript } from "./Transcript";
import "./style.css";

function App() {
  const [episode, setEpisode] = useState<Episode | null>(null);
  const [draft, setDraft] = useState<Draft>({ turns: [], words: [] });
  const history = useRef<Draft[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [looping, setLooping] = useState(false);
  const [message, setMessage] = useState("");
  const [loadError, setLoadError] = useState("");
  const player = usePlayer();
  const sync = useAutosave(episode, draft, setDraft);
  const [reviewed, setReviewed] = useState({ diarization: false, transcript: false });
  const [exporting, setExporting] = useState(false);
  const [exportMessage, setExportMessage] = useState("");
  const readOnly = episode?.read_only === true;

  async function exportSnapshot() {
    if (readOnly) return;
    setExporting(true);
    setExportMessage("");
    try {
      const response = await fetch(`./api/export/${sync.revision}`, { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Ekspor gagal.");
      const score = result.scores;
      setExportMessage(`Ekspor revisi ${result.revision}: ${result.path}` + (score
        ? ` · DER ${score.der["0.0"].rate ?? "—"} · WER ${score.wer.rate ?? "—"} · cpWER ${score.cpwer.rate ?? "—"}`
        : ""));
    } catch (error) {
      setExportMessage(error instanceof Error ? error.message : "Ekspor gagal.");
    } finally {
      setExporting(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void fetch("./api/episode", { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error("Episode gagal dimuat.");
      const state: Episode = await response.json();
      setEpisode(state);
      const restored = sync.restore(state);
      setDraft(restored);
      setSelected(restored.turns[0]?.turn_id ?? null);
    }).catch(() => {
      if (!controller.signal.aborted) setLoadError("Episode gagal dimuat. Periksa server lokal.");
    });
    return () => controller.abort();
  }, []);

  const turns = useMemo(() => [...draft.turns].sort((a, b) =>
    a.start_sample - b.start_sample || a.end_sample - b.end_sample || a.turn_id.localeCompare(b.turn_id)
  ), [draft.turns]);
  const turn = turns.find(item => item.turn_id === selected);
  const rate = episode?.episode.sample_rate_hz ?? 16000;
  const sampleCount = episode?.episode.sample_count ?? 0;
  const speakers = episode?.speakers ?? [];
  const words = draft.words.filter(word => word.turn_id === selected && selected !== null);
  const unassigned = draft.words.filter(word => word.turn_id === null);
  const overlapStart = turn ? Math.max(
    turn.start_sample, Math.round(player.time * rate)
  ) : 0;

  function remember() {
    if (readOnly) return;
    history.current = [...history.current.slice(-49), draft];
  }

  function edit(next: Draft) {
    if (readOnly) return;
    remember();
    setDraft({ ...next, words: checkWords(next.words, next.turns) });
  }

  function stopLoop() {
    setLooping(false);
    player.setLoop(null);
  }

  function select(item: Turn) {
    setSelected(item.turn_id);
    setMessage("");
    stopLoop();
    player.seek(item.start_sample / rate, true);
  }

  function undo() {
    const previous = history.current.pop();
    if (!previous) return;
    setDraft(previous);
    if (!previous.turns.some(item => item.turn_id === selected)) {
      setSelected(previous.turns[0]?.turn_id ?? null);
    }
    stopLoop();
    setMessage("Perubahan terakhir dibatalkan.");
  }

  function updateTurn(item: Turn, change: Partial<Turn>, record = true) {
    if (readOnly) return;
    if (record) remember();
    if (looping) stopLoop();
    setDraft(current => {
      const next = current.turns.map(original =>
        original.turn_id === item.turn_id ? { ...original, ...change } : original);
      return { turns: next, words: checkWords(current.words, next) };
    });
  }

  function addTurn() {
    if (!sampleCount || !speakers.length) return;
    const start = Math.min(sampleCount - 1, Math.round(player.time * rate));
    const next: Turn = {
      turn_id: crypto.randomUUID(), speaker_id: turn?.speaker_id ?? speakers[0],
      start_sample: start, end_sample: Math.min(sampleCount, start + rate),
      kind: "speech", text: "", text_source: "human", timing_source: "human",
    };
    edit({ ...draft, turns: [...draft.turns, next] });
    select(next);
  }

  function split() {
    if (!turn || overlapStart <= turn.start_sample || overlapStart >= turn.end_sample) return;
    const right = { ...turn, turn_id: crypto.randomUUID(), start_sample: overlapStart, text: "" };
    const nextWords = draft.words.map(word => {
      if (word.turn_id !== turn.turn_id) return word;
      if (word.start_sample !== null && word.start_sample >= overlapStart) {
        return { ...word, turn_id: right.turn_id };
      }
      if (word.end_sample === null || word.end_sample > overlapStart) {
        return { ...word, turn_id: null, needs_review: true };
      }
      return word;
    });
    const left = { ...turn, end_sample: overlapStart };
    const leftWords = nextWords.filter(word => word.turn_id === left.turn_id);
    const rightWords = nextWords.filter(word => word.turn_id === right.turn_id);
    if (words.length && words.map(word => word.text).join(" ") === turn.text.trim()) {
      left.text = leftWords.map(word => word.text).join(" ");
      right.text = rightWords.map(word => word.text).join(" ");
    }
    edit({ turns: [...draft.turns.filter(item => item.turn_id !== turn.turn_id), left, right], words: nextWords });
    stopLoop();
    setMessage("Giliran dibagi. Periksa teks kedua bagian dan kata yang belum ditetapkan.");
  }

  const nextTurn = turn && turns.slice(turns.indexOf(turn) + 1).find(item => item.speaker_id === turn.speaker_id);
  function merge() {
    if (!turn || !nextTurn) return;
    const gap = Math.max(0, nextTurn.start_sample - turn.end_sample) / rate;
    if (gap > 0 && !window.confirm(`Gabungkan giliran termasuk jeda ${gap.toFixed(3)} detik?`)) return;
    const merged = { ...turn, end_sample: Math.max(turn.end_sample, nextTurn.end_sample),
      text: [turn.text, nextTurn.text].filter(Boolean).join(" ") };
    edit({
      turns: [...draft.turns.filter(item => item.turn_id !== turn.turn_id && item.turn_id !== nextTurn.turn_id), merged],
      words: draft.words.map(word => word.turn_id === nextTurn.turn_id ? { ...word, turn_id: turn.turn_id } : word),
    });
    stopLoop();
  }

  function remove() {
    if (!turn || !window.confirm("Hapus giliran ini beserta kata yang terkait?")) return;
    const remaining = draft.turns.filter(item => item.turn_id !== turn.turn_id);
    edit({ turns: remaining, words: draft.words.filter(word => word.turn_id !== turn.turn_id) });
    setSelected(remaining[0]?.turn_id ?? null);
    stopLoop();
  }

  function editWord(word: Word, change: Partial<Word>, record = true) {
    if (record) remember();
    setDraft(current => ({
      ...current,
      words: checkWords(current.words.map(item => item.word_id === word.word_id
        ? { ...item, ...change } : item), current.turns),
    }));
  }

  function playRange(start: number, end: number) {
    if (end <= start) return;
    setLooping(true);
    player.setLoop({ start: start / rate, end: end / rate });
    player.seek(start / rate, true);
    player.play();
  }

  function toggleLoop() {
    if (looping) {
      stopLoop();
      return;
    }
    if (!turn) return;
    playRange(turn.start_sample, turn.end_sample);
  }

  const intersecting = turn ? turns.find(item =>
    item.speaker_id !== turn.speaker_id && item.start_sample < turn.end_sample && turn.start_sample < item.end_sample
  ) : undefined;

  return <>
    <header className="topbar">
      <div className="shell heading">
        <div><p className="eyebrow">Qwen3 ASR · Anotasi lokal</p><h1>{readOnly ? "Hasil inference" : "Editor anotasi podcast"}</h1></div>
      {episode && <div className="episode"><strong>{episode.episode.episode_id}</strong>
          <span>{readOnly ? "Baca saja" : `Revisi ${sync.revision} · ${sync.finalized ? "Snapshot final" : "Draf"}`}</span></div>}
      </div>
    </header>
    <main className="shell">
      {episode && !readOnly && <section className="panel sync-bar" aria-label="Penyimpanan draf">
        <div className="sync-controls">
          <span role="status">{
            { saved: "Tersimpan", pending: "Menunggu autosave", saving: "Menyimpan…", conflict: "Konflik revisi", error: "Gagal menyimpan" }[sync.status]
          }</span>
          {sync.status === "error" && <button onClick={() => void sync.flush()}>Coba lagi</button>}
          {sync.status === "conflict" && <>
            <button onClick={() => { if (window.confirm("Ganti draf lokal dengan versi server?")) void sync.reload(false); }}>Muat versi server</button>
            <button onClick={() => { if (window.confirm("Terapkan draf lokal sebagai revisi baru di atas versi server?")) void sync.reload(true); }}>Terapkan draf lokal</button>
          </>}
          <button disabled={sync.status !== "saved" || exporting} onClick={() => void exportSnapshot()}>
            {episode.scoring_available ? "Ekspor & skor" : "Ekspor revisi"}
          </button>
        </div>
        <div className="sync-controls">
          <label><input type="checkbox" checked={reviewed.diarization} onChange={e => setReviewed(old => ({ ...old, diarization: e.target.checked }))} /> Diarisasi ditinjau</label>
          <label><input type="checkbox" checked={reviewed.transcript} onChange={e => setReviewed(old => ({ ...old, transcript: e.target.checked }))} /> Transkrip ditinjau</label>
          <button disabled={sync.status !== "saved" || sync.finalized || !reviewed.diarization || !reviewed.transcript}
            onClick={() => void sync.flush(true)}>Finalisasi</button>
        </div>
        {(sync.message || exportMessage) && <p className="muted">{sync.message || exportMessage}</p>}
      </section>}
      {(loadError || player.error) && <p role="alert" className="notice">{loadError || player.error}</p>}
      <section className="panel audio-panel" aria-labelledby="audio-title">
        <div className="section-head"><h2 id="audio-title">Audio &amp; lajur pembicara</h2>
          <span className="muted">{speakers.length || "—"} pembicara</span></div>
        <div className="transport">
          <button className="primary" disabled={!player.ready}
            onClick={() => player.playing ? player.pause() : player.play()}>{player.playing ? "Jeda" : "Putar"}</button>
          <button disabled={!turn || !player.ready} aria-pressed={looping} onClick={toggleLoop}>Ulang giliran</button>
          <button disabled={!turn || !intersecting || !player.ready} onClick={() => {
            if (turn && intersecting) playRange(Math.max(turn.start_sample, intersecting.start_sample),
              Math.min(turn.end_sample, intersecting.end_sample));
          }}>Ulang overlap</button>
          <div className="clock"><time data-testid="current-time">{timeLabel(player.time)}</time>
            <span> / {timeLabel(player.duration)}</span></div>
          <label className="inline">Kecepatan <select defaultValue="1" onChange={event => player.setRate(Number(event.target.value))}>
            {[0.5, 0.75, 1, 1.25, 1.5, 2].map(speed => <option key={speed} value={speed}>{speed}×</option>)}
          </select></label>
          <label className="inline zoom">Zoom <input type="range" min="1" max="900" value={player.zoom}
            disabled={!player.ready} onChange={event => player.changeZoom(Number(event.target.value))} /></label>
        </div>
        <div className="wave-row"><span className="wave-label">WAV</span><div className="wave" ref={player.host}>
          {!player.ready && !player.error && <span className="loading">Memuat waveform…</span>}
        </div></div>
        <Timeline speakers={speakers} turns={turns} viewport={player.viewport} time={player.time} rate={rate}
          readOnly={readOnly}
          sampleCount={sampleCount} selected={selected} select={select} seek={seconds => { stopLoop(); player.seek(seconds); }}
          resize={(item, side, sample) => updateTurn(item, { [side]: sample }, false)} beginEdit={remember} />
        <div className="navigation">
          <button disabled={!player.ready} onClick={() => player.moveViewport(-1)}>Sebelumnya</button>
          <input type="range" aria-label="Posisi audio" min="0" max={player.duration || 1} step="0.001"
            value={Math.min(player.time, player.duration)} disabled={!player.ready}
            onChange={event => { stopLoop(); player.seek(Number(event.target.value), true); }} />
          <button disabled={!player.ready} onClick={() => player.moveViewport(1)}>Berikutnya</button>
        </div>
      </section>
      <div className="workspace">
        <section className="panel" aria-labelledby="transcript-title">
          <div className="section-head"><h2 id="transcript-title">Transkrip</h2>
            <span className="muted">{turns.length} giliran</span></div>
          {turns.length ? <Transcript turns={turns} time={player.time} rate={rate} speakers={speakers}
            selected={selected} select={select} /> : <p className="empty">{episode ? "Belum ada giliran." : "Memuat episode…"}</p>}
        </section>
        <section className="panel" aria-labelledby="inspect-title">
          <div className="section-head"><h2 id="inspect-title">{readOnly ? "Detail giliran" : "Edit giliran"}</h2>
            {!readOnly && <div className="actions"><button onClick={addTurn} disabled={!episode}>Tambah</button>
              <button onClick={undo} disabled={!history.current.length}>Urungkan</button></div>}</div>
          {turn ? <div className="inspector">
            <div className="fields">
              <label>Pembicara <select disabled={readOnly} value={turn.speaker_id} onChange={event => updateTurn(turn, { speaker_id: event.target.value })}>
                {speakers.map(speaker => <option key={speaker}>{speaker}</option>)}
              </select></label>
              <TimeField key={`${turn.turn_id}-start`} label="Mulai (detik)" sample={turn.start_sample} rate={rate}
                readOnly={readOnly}
                update={sample => sample >= 0 && sample < turn.end_sample && (updateTurn(turn, {start_sample: sample}), true)} />
              <TimeField key={`${turn.turn_id}-end`} label="Akhir (detik)" sample={turn.end_sample} rate={rate}
                readOnly={readOnly}
                update={sample => sample > turn.start_sample && sample <= sampleCount && (updateTurn(turn, {end_sample: sample}), true)} />
            </div>
            <label>Teks giliran <textarea readOnly={readOnly} key={turn.turn_id} value={turn.text} rows={3}
              onFocus={remember} onChange={event => updateTurn(turn, { text: event.target.value }, false)} /></label>
            <p className="muted">{
              episode?.turns.find(item => item.turn_id === turn.turn_id)?.text !== turn.text
                ? "Teks diubah dalam draf"
                : `Asal teks: ${turn.text_source}`
            }</p>
            {!readOnly && <div className="actions edits">
              <button onClick={split} disabled={overlapStart <= turn.start_sample || overlapStart >= turn.end_sample}>Bagi di kursor</button>
              <button onClick={merge} disabled={!nextTurn}>Gabung berikutnya</button>
              <button className="danger" onClick={remove}>Hapus</button>
            </div>}
            <div className="word-title"><h3>Kata</h3>{!readOnly && <button onClick={() => {
              const word: Word = { word_id: crypto.randomUUID(), turn_id: turn.turn_id,
                ordinal: draft.words.reduce((max, item) => Math.max(max, item.ordinal), -1) + 1,
                text: "", start_sample: null, end_sample: null, needs_review: true };
              edit({ ...draft, words: [...draft.words, word] });
            }}>Tambah kata</button>}</div>
            {words.map(word => <WordEditor key={word.word_id} word={word} rate={rate} turn={turn}
              readOnly={readOnly}
              edit={editWord} remember={remember} play={playRange}
              remove={() => edit({ ...draft, words: draft.words.filter(item => item.word_id !== word.word_id) })} />)}
            {!readOnly && unassigned.length > 0 && <div className="unassigned"><h3>Belum ditetapkan</h3>
              {unassigned.map(word => <button key={word.word_id} onClick={() => editWord(word, { turn_id: turn.turn_id })}>
                Kaitkan “{word.text}”
              </button>)}</div>}
          </div> : <p className="empty">Pilih giliran dari timeline atau transkrip.</p>}
          {readOnly && unassigned.length > 0 && <details className="inspector">
            <summary>{unassigned.length} kata tanpa giliran yang cocok</summary>
            <ul>{unassigned.map(word => <li key={word.word_id}>
              {word.text}{word.speaker_slot ? ` · ${word.speaker_slot}` : ""}
              {word.start_sample !== null && word.end_sample !== null
                && word.start_sample >= 0 && word.start_sample < word.end_sample
                && word.end_sample <= sampleCount && <>{" · "}
                {timeLabel(word.start_sample / rate)}–{timeLabel(word.end_sample / rate)}
                {" "}<button disabled={!player.ready} onClick={() => playRange(word.start_sample!, word.end_sample!)}>Putar</button>
              </>}
            </li>)}</ul>
          </details>}
          {message && <p role="status" className="empty">{message}</p>}
        </section>
      </div>
    </main>
  </>;
}

function TimeField({ label, sample, rate, update, readOnly }: {
  label: string; sample: number; rate: number; update: (sample: number) => boolean; readOnly?: boolean;
}) {
  const [error, setError] = useState(false);
  return <label>{label}<input readOnly={readOnly} key={sample} type="number" min="0" step="any" aria-invalid={error}
    defaultValue={sample / rate} onBlur={event => {
      if (readOnly) return;
      const value = event.target.valueAsNumber;
      const nextSample = Math.round(value * rate);
      const valid = Number.isFinite(value) && (nextSample === sample || update(nextSample));
      setError(!valid);
      if (!valid) event.currentTarget.value = String(sample / rate);
    }} onKeyDown={event => { if (event.key === "Enter") event.currentTarget.blur(); }} /></label>;
}

function WordEditor({ word, turn, rate, edit, remember, play, remove, readOnly }: {
  word: Word; turn: Turn; rate: number;
  edit: (word: Word, change: Partial<Word>, record?: boolean) => void;
  remember: () => void;
  play: (start: number, end: number) => void;
  remove: () => void;
  readOnly?: boolean;
}) {
  const hasValidTime = word.start_sample !== null && word.end_sample !== null
    && (readOnly || (word.start_sample >= turn.start_sample && word.end_sample <= turn.end_sample))
    && word.start_sample < word.end_sample;
  return <div className="word">
    <div className="word-header">
      <input aria-label="Teks kata" readOnly={readOnly} value={word.text} onFocus={remember}
        onChange={event => edit(word, { text: event.target.value, needs_review: true }, false)} />
      <button aria-label={`Putar kata ${word.text}`} onClick={() => play(
        hasValidTime ? word.start_sample! : turn.start_sample,
        hasValidTime ? word.end_sample! : turn.end_sample,
      )}>Putar</button>
    </div>
    <div className="fields word-fields">
      {(!readOnly || word.start_sample !== null) && <TimeField label="Mulai kata" sample={word.start_sample ?? turn.start_sample} rate={rate} readOnly={readOnly}
        update={sample => sample >= turn.start_sample && sample < (word.end_sample ?? turn.end_sample) &&
          (edit(word, { start_sample: sample, end_sample: word.end_sample ?? turn.end_sample, needs_review: false }), true)} />}
      {(!readOnly || word.end_sample !== null) && <TimeField label="Akhir kata" sample={word.end_sample ?? turn.end_sample} rate={rate} readOnly={readOnly}
        update={sample => sample > (word.start_sample ?? turn.start_sample) && sample <= turn.end_sample &&
          (edit(word, { end_sample: sample, start_sample: word.start_sample ?? turn.start_sample, needs_review: false }), true)} />}
      {word.needs_review && <span className="review">Perlu ditinjau</span>}
    </div>
    {!readOnly && <div className="actions">
      {word.needs_review && <button
        disabled={!word.text.trim() || (!hasValidTime && (word.start_sample !== null || word.end_sample !== null))}
        onClick={() => edit(word, { needs_review: false })}>Tandai kata ditinjau</button>}
      <button className="danger" onClick={remove}>Hapus kata</button>
    </div>}
  </div>;
}

createRoot(document.getElementById("root")!).render(<App />);
