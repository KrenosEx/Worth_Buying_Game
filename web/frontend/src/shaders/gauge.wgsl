// Gauge setengah lingkaran: % review yang diprediksi merekomendasikan,
// zona warna mengikuti ambang verdict (40% / 70% / 80%), pita ± dari MC Dropout.
const PI: f32 = 3.14159265;

struct Gauge {
  fill: vec4f,     // warna verdict
  value: f32,      // 0..1 (dianimasikan dari JS)
  margin: f32,     // setengah lebar pita ketidakpastian, 0..1
  aspect: f32,     // lebar / tinggi canvas
  px: f32,         // ukuran 1 piksel dalam satuan tinggi canvas (untuk antialias)
  time: f32,
}
@group(0) @binding(0) var<uniform> g: Gauge;

fn zone(f: f32) -> vec3f {
  if (f < 0.40) { return vec3f(0.94, 0.36, 0.34); }
  if (f < 0.70) { return vec3f(0.97, 0.69, 0.24); }
  if (f < 0.80) { return vec3f(0.64, 0.83, 0.32); }
  return vec3f(0.27, 0.84, 0.53);
}

@fragment fn fs_main(@location(0) uv: vec2f) -> @location(0) vec4f {
  let c = vec2f(0.5, 0.93);
  let d = (uv - c) * vec2f(g.aspect, 1.0);
  let r = length(d);
  let ang = atan2(-d.y, d.x);                 // 0 = kanan, PI = kiri
  let f = clamp(1.0 - ang / PI, 0.0, 1.0);    // 0 = kiri (0%), 1 = kanan (100%)
  let R = 0.76;
  let W = 0.13;
  let aa = g.px * 1.2;

  let ring = smoothstep(R + W * 0.5 + aa, R + W * 0.5 - aa, r)
           * smoothstep(R - W * 0.5 - aa, R - W * 0.5 + aa, r)
           * smoothstep(-aa, aa, -d.y + 0.004);
  let arcPx = aa / (R * PI);                  // 1 piksel dalam satuan fraksi busur

  let filled = smoothstep(g.value + arcPx, g.value - arcPx, f);
  let track = zone(f) * 0.22 + vec3f(0.06, 0.07, 0.11);
  // isian pakai warna verdict, makin terang ke arah ujung jarum
  let lit = g.fill.rgb * (0.62 + 0.38 * clamp(f / max(g.value, 0.01), 0.0, 1.0));
  var col = mix(track, lit, filled);

  // pita ketidakpastian (±): kilau pelan di sekitar ujung isian
  let lo = g.value - g.margin;
  let hi = g.value + g.margin;
  let band = smoothstep(lo - arcPx, lo + arcPx, f) * smoothstep(hi + arcPx, hi - arcPx, f);
  col = col + vec3f(1.0) * band * (0.16 + 0.08 * sin(g.time * 2.4));

  // garis ambang verdict
  let tick = max(max(smoothstep(arcPx * 2.0, 0.0, abs(f - 0.40)),
                     smoothstep(arcPx * 2.0, 0.0, abs(f - 0.70))),
                 smoothstep(arcPx * 2.0, 0.0, abs(f - 0.80)));
  col = mix(col, vec3f(0.03, 0.035, 0.06), tick * 0.85);

  var alpha = ring;

  // kepala jarum di ujung isian
  let av = (1.0 - g.value) * PI;
  let head = vec2f(cos(av), -sin(av)) * R;
  let dh = length(d - head);
  let dotMask = smoothstep(W * 0.62 + aa, W * 0.62 - aa, dh);
  let halo = exp(-pow(dh / (W * 1.4), 2.0)) * 0.55;
  col = mix(col, vec3f(1.0), dotMask);
  col = col + g.fill.rgb * halo * (1.0 - dotMask);
  alpha = max(alpha, max(dotMask, halo * 0.9));

  return vec4f(col * alpha, alpha);           // premultiplied alpha
}
