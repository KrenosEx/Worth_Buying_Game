// Grafik WebGPU dengan vgpu: latar aurora + gauge verdict.
// Kalau browser tidak mendukung WebGPU, semua fungsi jadi no-op dan CSS fallback yang tampil.
import { clock, effect, frameLoop, init, surface } from "vgpu";
import auroraShader from "./shaders/aurora.wgsl";
import gaugeShader from "./shaders/gauge.wgsl";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let gpu = null;
let loop = null;
let bg = null;       // { surface, effect }
let gauge = null;    // { surface, effect, canvas }
const state = {
  accent: [0.30, 0.33, 0.95], accentTarget: [0.30, 0.33, 0.95], accentAmt: 0, accentAmtTarget: 0,
  energy: 0,
  value: 0, valueTarget: 0, margin: 0,
  fill: [0.27, 0.84, 0.53],
};

export const hexToRgb = (hex) => {
  const n = parseInt(hex.replace("#", ""), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

export async function startGraphics(bgCanvas) {
  if (!("gpu" in navigator)) return false;
  try {
    gpu = await init();
    gpu.onError?.((e) => console.error("[SteamJudge] gpu error", e));
  } catch (err) {
    console.info("[SteamJudge] WebGPU tidak tersedia, pakai tampilan CSS.", err);
    return false;
  }
  const bgSurface = surface(gpu, bgCanvas, { dpr: 0.5, clearColor: [0.04, 0.045, 0.08, 1] });
  const aurora = effect(gpu, auroraShader, {
    set: { params: { accent: [...state.accent, 0], time: 7, aspect: 1, energy: 0 } },
  });
  bgSurface.onResize(({ width, height }) => aurora.set({ params: { aspect: width / Math.max(1, height) } }));
  bg = { surface: bgSurface, effect: aurora };
  startLoop();
  document.addEventListener("visibilitychange", () => (document.hidden ? stopLoop() : startLoop()));
  return true;
}

function startLoop() {
  if (!gpu || loop) return;
  const time = clock(gpu);
  const t0 = 7;
  loop = frameLoop(gpu, (frame) => {
    drawFrame(frame, time, t0);
  }, { fps: reduceMotion ? 10 : 30 });
}

function drawFrame(frame, time, t0) {
  {
    const dt = Math.min(time.deltaTime || 0.016, 0.1);
    const k = 1 - Math.exp(-dt * 2.2);
    for (let i = 0; i < 3; i++) state.accent[i] += (state.accentTarget[i] - state.accent[i]) * k;
    state.accentAmt += (state.accentAmtTarget - state.accentAmt) * k;
    state.energy += (0 - state.energy) * (1 - Math.exp(-dt * 0.6));
    // waktu dibungkus supaya noise tidak kehilangan detail di sesi panjang
    const t = reduceMotion ? t0 : (t0 + time.time) % 900;
    bg.effect.set({ params: { accent: [...state.accent, state.accentAmt], time: t, energy: state.energy } });
    frame.pass(bg.surface, bg.effect);

    if (gauge) {
      const kv = 1 - Math.exp(-dt * (reduceMotion ? 60 : 3.2));
      state.value += (state.valueTarget - state.value) * kv;
      gauge.effect.set({ g: { fill: [...state.fill, 1], value: state.value, margin: state.margin, time: time.time % 600 } });
      frame.pass(gauge.surface, gauge.effect);
    }
  }
}

function stopLoop() {
  if (loop) { loop.stop(); loop = null; }
}

/** Siapkan gauge di canvas (dipanggil sekali saat hasil pertama tampil). */
export function ensureGauge(canvas) {
  if (!gpu || gauge) return;
  const s = surface(gpu, canvas, { dpr: [1, 2], alphaMode: "premultiplied", clearColor: [0, 0, 0, 0] });
  const e = effect(gpu, gaugeShader, {
    set: { g: { fill: [...state.fill, 1], value: 0, margin: 0, aspect: 2, px: 0.005, time: 0 } },
  });
  s.onResize(({ width, height }) => e.set({ g: { aspect: width / Math.max(1, height), px: 1 / Math.max(1, height) } }));
  gauge = { surface: s, effect: e, canvas };
}

/** Atur warna verdict dan nilai gauge; animasi berjalan di frame loop. */
export function showVerdict({ rate, marginPp, color }) {
  const rgb = hexToRgb(color);
  state.accentTarget = rgb;
  state.accentAmtTarget = 0.85;
  state.energy = 1;
  state.fill = rgb;
  state.value = 0;
  state.valueTarget = Math.max(0, Math.min(1, rate));
  state.margin = Math.max(0.004, Math.min(0.25, marginPp / 100));
}

export const hasGpu = () => gpu !== null;
