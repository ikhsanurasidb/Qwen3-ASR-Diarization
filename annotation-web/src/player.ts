import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { Viewport } from "./model";

interface Peaks { duration: number; peaks: number[] }

export function usePlayer() {
  const host = useRef<HTMLDivElement>(null);
  const wave = useRef<WaveSurfer | null>(null);
  const media = useRef<HTMLAudioElement | null>(null);
  const loop = useRef<Viewport | null>(null);
  const [viewport, setViewport] = useState<Viewport>({ start: 0, end: 1 });
  const [duration, setDuration] = useState(0);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    const container = host.current;
    if (!container) return;
    const controller = new AbortController();
    const audio = new Audio();
    audio.preload = "metadata";
    media.current = audio;
    let instance: WaveSurfer | undefined;
    let observer: ResizeObserver | undefined;

    async function initialize(element: HTMLDivElement) {
      const response = await fetch("./api/peaks", { signal: controller.signal });
      if (!response.ok) throw new Error("Waveform gagal dimuat.");
      const { duration: length, peaks }: Peaks = await response.json();
      if (controller.signal.aborted) return;
      setDuration(length);
      setViewport({ start: 0, end: length });

      const player = WaveSurfer.create({
        container: element, media: audio, height: 90,
        waveColor: "#7d92aa", progressColor: "#467ae8", cursorColor: "#1955d2",
        autoCenter: false, dragToSeek: false,
      });
      instance = player;
      wave.current = player;

      function synchronizeViewport() {
        const width = player.getWidth();
        const pixelsPerSecond = player.getWrapper().clientWidth / length;
        if (width <= 0 || pixelsPerSecond <= 0) return;
        const start = player.getScroll() / pixelsPerSecond;
        setViewport({ start, end: Math.min(length, start + width / pixelsPerSecond) });
      }

      player.on("scroll", synchronizeViewport);
      player.on("redrawcomplete", synchronizeViewport);
      player.on("play", () => setPlaying(true));
      player.on("pause", () => setPlaying(false));
      player.on("finish", () => {
        setPlaying(false);
        if (loop.current) {
          player.setTime(loop.current.start);
          void player.play().catch(() => setError("Audio gagal diputar."));
        }
      });
      player.on("timeupdate", current => {
        const range = loop.current;
        if (range && !audio.paused && current >= range.end) {
          player.setTime(range.start);
          setTime(range.start);
        } else {
          setTime(current);
        }
      });
      player.on("error", () => {
        if (!controller.signal.aborted) setError("Audio gagal dimuat atau diputar.");
      });
      observer = new ResizeObserver(synchronizeViewport);
      observer.observe(element);
      await player.load("./api/audio", [peaks], length);
      if (!controller.signal.aborted) {
        synchronizeViewport();
        setReady(true);
      }
    }

    void initialize(container).catch(() => {
      if (!controller.signal.aborted) setError("Audio atau waveform gagal dimuat.");
    });
    return () => {
      controller.abort();
      observer?.disconnect();
      instance?.destroy();
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    };
  }, []);

  function seek(seconds: number, reveal = false) {
    const player = wave.current;
    if (!player || !ready) return;
    const target = Math.max(0, Math.min(duration, seconds));
    player.setTime(target);
    setTime(target);
    if (reveal && (target < viewport.start || target >= viewport.end)) {
      player.setScrollTime(Math.max(0, target - (viewport.end - viewport.start) / 4));
    }
  }

  function play() {
    void wave.current?.play().catch(() => setError("Audio gagal diputar."));
  }

  return {
    host, viewport, duration, time, playing, ready, error, zoom, seek, play,
    pause: () => wave.current?.pause(),
    setLoop: (range: Viewport | null) => { loop.current = range; },
    setRate: (rate: number) => { if (media.current) media.current.playbackRate = rate; },
    changeZoom: (value: number) => {
      const player = wave.current;
      const width = host.current?.clientWidth;
      if (!player || !width || !duration || !ready) return;
      const center = (viewport.start + viewport.end) / 2;
      const pixelsPerSecond = Math.max(width / duration, value);
      player.zoom(pixelsPerSecond);
      player.setScrollTime(Math.max(0, center - width / pixelsPerSecond / 2));
      setZoom(value);
    },
    moveViewport: (direction: number) => wave.current?.setScrollTime(
      Math.max(0, viewport.start + direction * (viewport.end - viewport.start) * 0.75),
    ),
  };
}
