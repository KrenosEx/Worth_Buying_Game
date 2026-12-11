// Latar belakang: aurora pelan dari fBM simplex; warnanya mengikuti verdict.
import { fbmSimplex3d } from "@vgpu/wgsl-std/noise/simplex";

struct Params {
  accent: vec4f,   // warna verdict (rgb), a = kekuatan
  time: f32,       // detik, sudah dibungkus di JS supaya tidak tumbuh tanpa batas
  aspect: f32,     // lebar / tinggi canvas
  energy: f32,     // 0..1, naik sebentar saat hasil baru muncul
}
@group(0) @binding(0) var<uniform> params: Params;

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let p = vec2f((uv.x - 0.5) * params.aspect, uv.y);
  let t = params.time * 0.035;

  let warp = fbmSimplex3d(vec3f(p * 1.3, t), 4, 2.03, 0.5);
  // noise direntang vertikal supaya membentuk tirai, bukan asap
  let n = fbmSimplex3d(vec3f(p * vec2f(3.2, 0.55) + vec2f(warp * 0.9, t * 0.6), t * 1.6 + 3.0), 4, 2.17, 0.5);

  // pita aurora di sepertiga atas layar, bergelombang mengikuti warp
  let center = 0.18 + warp * 0.16;
  let band = exp(-pow((uv.y - center) * 3.6, 2.0));
  let glow = pow(smoothstep(-0.15, 0.8, n), 1.6) * band;
  let haze = exp(-pow((uv.y - 0.05) * 2.2, 2.0)) * 0.35;

  let base = mix(vec3f(0.035, 0.040, 0.078), vec3f(0.020, 0.024, 0.047), uv.y);
  let indigo = vec3f(0.30, 0.33, 0.95);
  let tint = mix(indigo, params.accent.rgb, params.accent.a);
  var col = base + tint * glow * (0.30 + 0.30 * params.energy) + indigo * haze * 0.10;

  // vignette lembut supaya teks di tengah tetap terbaca
  let v = smoothstep(1.35, 0.25, length((uv - vec2f(0.5, 0.3)) * vec2f(params.aspect * 0.7, 1.1)));
  col = col * (0.55 + 0.45 * v);
  return vec4f(col, 1.0);
}
