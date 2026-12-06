import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';

const W = 1024;
const H = 1024;

// Deterministic PRNG (Mulberry32)
function makeRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Fast 2D value noise & FBM
function hash2(ix: number, iy: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function noise2(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = smoothstep(x - ix);
  const fy = smoothstep(y - iy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

function fbm(x: number, y: number, octaves = 4): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    val += amp * noise2(x * freq, y * freq);
    freq *= 2.03;
    amp *= 0.5;
  }
  return val;
}

// Canvas buffer: RGB float32 [0..1]
const buf = new Float32Array(W * H * 3);

function setPixelBlend(x: number, y: number, r: number, g: number, b: number, alpha: number) {
  if (x < 0 || x >= W || y < 0 || y >= H || alpha <= 0) return;
  const idx = (y * W + x) * 3;
  const inv = 1 - alpha;
  buf[idx] = buf[idx] * inv + r * alpha;
  buf[idx + 1] = buf[idx + 1] * inv + g * alpha;
  buf[idx + 2] = buf[idx + 2] * inv + b * alpha;
}

function fillSoftCircle(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  r: number,
  g: number,
  b: number,
  alpha: number,
  feather = 0.35,
  wetEdge = 0.0
) {
  const x0 = Math.max(0, Math.floor(cx - rx - 2));
  const x1 = Math.min(W - 1, Math.ceil(cx + rx + 2));
  const y0 = Math.max(0, Math.floor(cy - ry - 2));
  const y1 = Math.min(H - 1, Math.ceil(cy + ry + 2));
  for (let y = y0; y <= y1; y++) {
    const dy = (y - cy) / ry;
    for (let x = x0; x <= x1; x++) {
      const dx = (x - cx) / rx;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d >= 1) continue;
      let a = alpha;
      if (d > 1 - feather) {
        a *= smoothstep((1 - d) / feather);
      }
      if (wetEdge > 0 && d > 0.72 && d < 0.98) {
        const edgeBoost = Math.sin(((d - 0.72) / 0.26) * Math.PI) * wetEdge;
        a = clamp(a * (1 + edgeBoost), 0, 1);
      }
      setPixelBlend(x, y, r, g, b, a);
    }
  }
}

// Draw a tapered quadratic bezier stroke with soft antialiasing
function drawTaperedCurve(
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
  w0: number,
  w1: number,
  r: number,
  g: number,
  b: number,
  alpha: number,
  steps?: number
) {
  const approxLen = Math.hypot(cx - x0, cy - y0) + Math.hypot(x1 - cx, y1 - cy);
  const nSteps = Math.max(steps ?? 0, Math.ceil(approxLen * 1.4), 16);
  for (let i = 0; i <= nSteps; i++) {
    const t = i / nSteps;
    const it = 1 - t;
    const x = it * it * x0 + 2 * it * t * cx + t * t * x1;
    const y = it * it * y0 + 2 * it * t * cy + t * t * y1;
    const w = lerp(w0, w1, t);
    const a = alpha * (0.35 + 0.65 * Math.sin(t * Math.PI));
    const rad = Math.max(0.6, w);
    const minX = Math.max(0, Math.floor(x - rad - 1));
    const maxX = Math.min(W - 1, Math.ceil(x + rad + 1));
    const minY = Math.max(0, Math.floor(y - rad - 1));
    const maxY = Math.min(H - 1, Math.ceil(y + rad + 1));
    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        const dist = Math.hypot(px - x, py - y);
        if (dist < rad + 0.8) {
          const cov = clamp(1 - (dist - (rad - 0.4)) / 1.2, 0, 1);
          setPixelBlend(px, py, r, g, b, a * cov);
        }
      }
    }
  }
}

function drawLine(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  w: number,
  r: number,
  g: number,
  b: number,
  alpha: number
) {
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(8, Math.ceil(dist * 1.4));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const x = lerp(x0, x1, t);
    const y = lerp(y0, y1, t);
    const minX = Math.max(0, Math.floor(x - w - 1));
    const maxX = Math.min(W - 1, Math.ceil(x + w + 1));
    const minY = Math.max(0, Math.floor(y - w - 1));
    const maxY = Math.min(H - 1, Math.ceil(y + w + 1));
    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        const d = Math.hypot(px - x, py - y);
        if (d < w + 0.7) {
          const cov = clamp(1 - (d - (w - 0.4)) / 1.1, 0, 1);
          setPixelBlend(px, py, r, g, b, alpha * cov);
        }
      }
    }
  }
}

// 1. Cold-press watercolor paper & warm sunlit background wash
function renderBackground(rng: () => number) {
  for (let y = 0; y < H; y++) {
    const ny = y / H;
    for (let x = 0; x < W; x++) {
      const nx = x / W;
      // Paper grain
      const grain = fbm(x * 0.045, y * 0.045, 3) * 0.045 + (rng() - 0.5) * 0.014;
      // Warm cream base with golden-hour top-left glow and soft sage-meadow bottom
      const sunDist = Math.hypot(nx - 0.25, ny - 0.2);
      const sunGlow = Math.max(0, 1 - sunDist * 1.15);
      let r = 0.97 - ny * 0.05 + sunGlow * 0.03 - grain;
      let g = 0.94 - ny * 0.04 + sunGlow * 0.025 - grain;
      let b = 0.87 - ny * 0.06 + sunGlow * 0.01 - grain * 0.9;
      const idx = (y * W + x) * 3;
      buf[idx] = clamp(r, 0, 1);
      buf[idx + 1] = clamp(g, 0, 1);
      buf[idx + 2] = clamp(b, 0, 1);
    }
  }

  // Soft watercolor bokeh & sunlit washes
  const washes = [
    { x: 240, y: 200, rx: 340, ry: 280, r: 1.0, g: 0.93, b: 0.74, a: 0.28 },
    { x: 820, y: 240, rx: 280, ry: 260, r: 0.96, g: 0.86, b: 0.74, a: 0.2 },
    { x: 180, y: 780, rx: 320, ry: 250, r: 0.78, g: 0.85, b: 0.73, a: 0.22 },
    { x: 860, y: 820, rx: 300, ry: 240, r: 0.82, g: 0.86, b: 0.74, a: 0.22 },
    { x: 512, y: 860, rx: 450, ry: 170, r: 0.72, g: 0.63, b: 0.52, a: 0.22 },
  ];
  for (const w of washes) {
    fillSoftCircle(w.x, w.y, w.rx, w.ry, w.r, w.g, w.b, w.a, 0.75, 0.08);
  }
}

// 2. Woven wicker basket
function renderBasket(rng: () => number) {
  // Basket shadow on table
  fillSoftCircle(512, 885, 310, 62, 0.42, 0.34, 0.26, 0.35, 0.65);

  // Basket back rim (behind cat)
  for (let i = 0; i < 40; i++) {
    const ang = Math.PI + (i / 40) * Math.PI;
    const cx = 512 + Math.cos(ang) * 286;
    const cy = 622 + Math.sin(ang) * 52;
    fillSoftCircle(cx, cy, 20, 16, 0.70, 0.52, 0.34, 0.85, 0.35);
  }
  // Cozy dark interior of basket + soft cream-peach knitted blanket
  fillSoftCircle(512, 622, 265, 50, 0.38, 0.26, 0.16, 0.72, 0.35);
  fillSoftCircle(512, 616, 252, 44, 0.96, 0.90, 0.82, 0.88, 0.3);
  fillSoftCircle(410, 614, 72, 28, 0.98, 0.92, 0.84, 0.85, 0.35);
  fillSoftCircle(614, 614, 72, 28, 0.98, 0.92, 0.84, 0.85, 0.35);

  // Basket body base wash
  fillSoftCircle(512, 745, 290, 145, 0.76, 0.58, 0.38, 0.92, 0.14, 0.12);
  fillSoftCircle(512, 760, 275, 130, 0.68, 0.49, 0.30, 0.55, 0.35);

  // Wicker weave pattern
  for (let row = 0; row < 6; row++) {
    const ry = 670 + row * 34;
    const halfW = 280 - row * 12;
    const cols = 13;
    for (let col = 0; col < cols; col++) {
      const t = (col + (row % 2) * 0.5) / cols;
      const cx = 512 - halfW + t * halfW * 2;
      const curveY = ry + Math.sin(t * Math.PI) * 26;
      const shade = 0.88 + (rng() - 0.5) * 0.14;
      fillSoftCircle(cx, curveY, 22, 12, 0.82 * shade, 0.64 * shade, 0.42 * shade, 0.65, 0.3);
      drawTaperedCurve(
        cx - 20,
        curveY + 5,
        cx,
        curveY + 11,
        cx + 20,
        curveY + 5,
        1.2,
        1.2,
        0.38,
        0.25,
        0.15,
        0.42,
        12
      );
    }
  }

  // Basket rim (thick braided oval)
  for (let i = 0; i < 48; i++) {
    const ang = (i / 48) * Math.PI; // front half-ellipse
    const cx = 512 + Math.cos(ang) * 292;
    const cy = 622 + Math.sin(ang) * 64;
    const shade = 0.9 + (rng() - 0.5) * 0.12;
    fillSoftCircle(cx, cy, 22, 18, 0.84 * shade, 0.66 * shade, 0.44 * shade, 0.85, 0.35);
  }
  // Rim ink contour
  for (let i = 0; i < 40; i++) {
    const a0 = (i / 40) * Math.PI;
    const a1 = ((i + 1) / 40) * Math.PI;
    drawLine(
      512 + Math.cos(a0) * 295,
      625 + Math.sin(a0) * 66,
      512 + Math.cos(a1) * 295,
      625 + Math.sin(a1) * 66,
      1.3,
      0.34,
      0.22,
      0.13,
      0.45
    );
  }
}

// 3. Cat body, head, ears, fur strands, bandana, and face
function renderCat(rng: () => number) {
  // Subtle head tilt ~ -4 deg for charm
  const headCx = 512;
  const headCy = 415;

  // Shoulders & chest inside basket
  fillSoftCircle(512, 575, 165, 115, 0.96, 0.88, 0.78, 0.94, 0.25, 0.08);
  fillSoftCircle(450, 565, 90, 95, 0.89, 0.56, 0.28, 0.55, 0.45);
  fillSoftCircle(575, 565, 90, 95, 0.89, 0.56, 0.28, 0.55, 0.45);

  // Polka-dot coral-terracotta bandana around neck
  fillSoftCircle(512, 558, 125, 48, 0.86, 0.36, 0.30, 0.92, 0.2, 0.1);
  // Bandana triangle tip
  for (let y = 560; y <= 635; y++) {
    const t = (y - 560) / 75;
    const hw = lerp(95, 8, t);
    for (let x = Math.floor(512 - hw); x <= Math.ceil(512 + hw); x++) {
      const shade = 0.95 - t * 0.12;
      setPixelBlend(x, y, 0.86 * shade, 0.35 * shade, 0.29 * shade, 0.9);
    }
  }
  // Polka dots on bandana
  const dots = [
    [455, 555], [488, 570], [528, 565], [562, 552],
    [475, 595], [512, 602], [545, 590], [512, 622],
  ];
  for (const [dx, dy] of dots) {
    fillSoftCircle(dx, dy, 6.5, 6.5, 0.98, 0.95, 0.90, 0.9, 0.25);
  }

  // Ears (left & right) - softer, slightly rounded kitten ears
  const drawEar = (
    bx: number,
    by: number,
    tx: number,
    ty: number,
    ix: number,
    iy: number,
    side: number
  ) => {
    for (let i = 0; i <= 45; i++) {
      const t = i / 45;
      const cx = lerp(bx, tx, t);
      const cy = lerp(by, ty, t);
      const rad = lerp(56, 15, t);
      fillSoftCircle(cx, cy, rad, rad * 0.92, 0.89, 0.56, 0.27, 0.88, 0.28);
    }
    for (let i = 0; i <= 32; i++) {
      const t = i / 32;
      const cx = lerp(bx + side * 10, ix, t);
      const cy = lerp(by + 10, iy, t);
      const rad = lerp(33, 8, t);
      fillSoftCircle(cx, cy, rad, rad * 0.88, 0.96, 0.73, 0.71, 0.80, 0.35);
    }
    drawTaperedCurve(bx - side * 42, by + 16, tx - side * 18, ty + 14, tx, ty, 1.8, 1.0, 0.32, 0.2, 0.12, 0.5);
    drawTaperedCurve(tx, ty, bx + side * 24, by - 10, bx + side * 44, by + 15, 1.0, 1.6, 0.32, 0.2, 0.12, 0.48);
  };

  drawEar(380, 295, 336, 192, 355, 218, -1);
  drawEar(644, 295, 688, 192, 669, 218, 1);

  // Head base wash (warm ginger-apricot)
  fillSoftCircle(headCx, headCy, 178, 152, 0.92, 0.62, 0.32, 0.96, 0.18, 0.1);
  // Cream muzzle & cheeks
  fillSoftCircle(headCx, headCy + 58, 118, 84, 0.98, 0.93, 0.85, 0.92, 0.38);
  fillSoftCircle(headCx - 42, headCy + 64, 48, 38, 0.99, 0.95, 0.89, 0.85, 0.4);
  fillSoftCircle(headCx + 42, headCy + 64, 48, 38, 0.99, 0.95, 0.89, 0.85, 0.4);

  // Warm ginger forehead tabby 'M' stripes
  const stripes = [
    [512, 282, 512, 338],
    [475, 290, 488, 342],
    [549, 290, 536, 342],
    [438, 305, 462, 346],
    [586, 305, 562, 346],
  ];
  for (const [x0, y0, x1, y1] of stripes) {
    drawTaperedCurve(x0, y0, (x0 + x1) / 2, (y0 + y1) / 2, x1, y1, 7, 3, 0.66, 0.34, 0.14, 0.45, 18);
  }

  // Thousands of tapered flow-field fur strands breaking every silhouette
  const furCount = 3400;
  for (let i = 0; i < furCount; i++) {
    const ang = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng());
    const fx = headCx + Math.cos(ang) * 184 * rad;
    const fy = headCy + Math.sin(ang) * 158 * rad;

    // Determine local fur color (cream near muzzle/chin, ginger elsewhere)
    const distMuzzle = Math.hypot((fx - headCx) / 115, (fy - (headCy + 60)) / 80);
    const isCream = distMuzzle < 0.95 || fy > headCy + 95;
    const shade = 0.86 + rng() * 0.24;
    const r = isCream ? 0.98 * shade : 0.88 * shade;
    const g = isCream ? 0.92 * shade : 0.56 * shade;
    const b = isCream ? 0.82 * shade : 0.26 * shade;

    // Natural fur flow: upward on forehead, soft curved tufts on cheeks
    const baseAng = Math.atan2(fy - headCy, fx - headCx);
    const downwardBias = fy > headCy - 15 ? 0.55 * Math.sign(fx - headCx || 1) : 0;
    const flowAng = baseAng + downwardBias + (rng() - 0.5) * 0.22;
    const len = 9 + rng() * 11;
    const x1 = fx + Math.cos(flowAng) * len;
    const y1 = fy + Math.sin(flowAng) * len;
    const cx = (fx + x1) * 0.5 + (rng() - 0.5) * 3;
    const cy = (fy + y1) * 0.5 + (rng() - 0.5) * 3;
    drawTaperedCurve(fx, fy, cx, cy, x1, y1, 1.3, 0.25, r, g, b, 0.32, 10);
  }

  // Fluffy chest fur strands
  for (let i = 0; i < 600; i++) {
    const fx = 420 + rng() * 184;
    const fy = 520 + rng() * 60;
    const shade = 0.9 + rng() * 0.14;
    drawTaperedCurve(
      fx,
      fy,
      fx + (rng() - 0.5) * 8,
      fy + 12,
      fx + (rng() - 0.5) * 12,
      fy + 22,
      1.6,
      0.3,
      0.98 * shade,
      0.93 * shade,
      0.85 * shade,
      0.42,
      10
    );
  }

  // Two cute resting paws on basket rim
  const drawPaw = (px: number, py: number) => {
    fillSoftCircle(px, py + 8, 34, 20, 0.32, 0.20, 0.12, 0.25, 0.5);
    fillSoftCircle(px, py, 33, 23, 0.98, 0.93, 0.85, 0.96, 0.22);
    fillSoftCircle(px, py - 6, 28, 18, 0.92, 0.65, 0.36, 0.32, 0.4);
    drawTaperedCurve(px - 12, py - 2, px - 13, py + 12, px - 12, py + 21, 1.2, 0.7, 0.38, 0.24, 0.15, 0.48);
    drawTaperedCurve(px, py, px, py + 14, px, py + 23, 1.2, 0.7, 0.38, 0.24, 0.15, 0.48);
    drawTaperedCurve(px + 12, py - 2, px + 13, py + 12, px + 12, py + 21, 1.2, 0.7, 0.38, 0.24, 0.15, 0.48);
  };
  drawPaw(418, 636);
  drawPaw(606, 636);

  // Glossy expressive eyes
  const drawEye = (ex: number, ey: number, radius: number) => {
    // Soft eye socket shadow
    fillSoftCircle(ex, ey, radius + 9, radius + 7, 0.52, 0.28, 0.14, 0.25, 0.6);
    // Iris (deep limbal ring + warm emerald-amber gradient)
    fillSoftCircle(ex, ey, radius, radius, 0.12, 0.28, 0.16, 0.98, 0.12);
    fillSoftCircle(ex, ey, radius * 0.90, radius * 0.90, 0.24, 0.52, 0.28, 0.96, 0.15);
    fillSoftCircle(ex, ey + 4, radius * 0.80, radius * 0.78, 0.48, 0.70, 0.32, 0.68, 0.4);
    fillSoftCircle(ex, ey + 2, radius * 0.65, radius * 0.65, 0.82, 0.68, 0.26, 0.48, 0.5);
    // Radial iris fibers
    for (let i = 0; i < 42; i++) {
      const a = (i / 42) * Math.PI * 2;
      drawLine(
        ex + Math.cos(a) * radius * 0.38,
        ey + Math.sin(a) * radius * 0.38,
        ex + Math.cos(a) * radius * 0.92,
        ey + Math.sin(a) * radius * 0.92,
        0.9,
        0.15,
        0.35,
        0.16,
        0.35
      );
    }
    // Large dilated cute pupil
    fillSoftCircle(ex, ey + 1, radius * 0.54, radius * 0.62, 0.06, 0.05, 0.06, 0.98, 0.08);
    // Upper-lid cast shadow
    fillSoftCircle(ex, ey - radius * 0.55, radius * 0.95, radius * 0.45, 0.08, 0.06, 0.06, 0.42, 0.4);
    // Dual curved catchlights (life & gloss!)
    fillSoftCircle(ex - radius * 0.34, ey - radius * 0.32, radius * 0.26, radius * 0.22, 1.0, 1.0, 1.0, 0.96, 0.15);
    fillSoftCircle(ex + radius * 0.30, ey + radius * 0.28, radius * 0.11, radius * 0.11, 1.0, 0.98, 0.94, 0.88, 0.2);
    // Crisp upperlash line
    drawTaperedCurve(
      ex - radius - 3,
      ey + 2,
      ex,
      ey - radius - 6,
      ex + radius + 3,
      ey + 2,
      2.2,
      2.2,
      0.16,
      0.10,
      0.08,
      0.85,
      24
    );
  };

  drawEye(438, 412, 40);
  drawEye(586, 412, 40);

  // Soft rosy-peach watercolor cheek blush
  fillSoftCircle(412, 448, 28, 18, 0.96, 0.62, 0.56, 0.22, 0.65);
  fillSoftCircle(612, 448, 28, 18, 0.96, 0.62, 0.56, 0.22, 0.65);

  // Cute pink triangle nose
  fillSoftCircle(512, 466, 15, 11, 0.94, 0.54, 0.56, 0.95, 0.25);
  fillSoftCircle(512, 463, 9, 5, 0.99, 0.76, 0.76, 0.6, 0.4);

  // Sweet ':3' mouth
  drawTaperedCurve(512, 476, 512, 484, 512, 488, 1.4, 1.2, 0.32, 0.18, 0.14, 0.75, 10);
  drawTaperedCurve(512, 488, 498, 499, 486, 490, 1.4, 0.9, 0.32, 0.18, 0.14, 0.75, 14);
  drawTaperedCurve(512, 488, 526, 499, 538, 490, 1.4, 0.9, 0.32, 0.18, 0.14, 0.75, 14);

  // Delicate whiskers
  const whiskers = [
    [455, 475, 360, 460, 290, 468],
    [452, 486, 355, 488, 282, 502],
    [458, 496, 368, 510, 305, 532],
    [569, 475, 664, 460, 734, 468],
    [572, 486, 669, 488, 742, 502],
    [566, 496, 656, 510, 719, 532],
  ];
  for (const [x0, y0, cx, cy, x1, y1] of whiskers) {
    drawTaperedCurve(x0, y0, cx, cy, x1, y1, 1.2, 0.3, 0.98, 0.96, 0.92, 0.75, 22);
  }
}

// 4. Cozy props: yarn ball & wildflowers
function renderProps() {
  // Soft mint/teal yarn ball at bottom-right
  fillSoftCircle(745, 865, 58, 22, 0.38, 0.32, 0.25, 0.3, 0.6);
  fillSoftCircle(745, 825, 54, 52, 0.45, 0.74, 0.72, 0.94, 0.15, 0.12);
  for (let i = -3; i <= 3; i++) {
    drawTaperedCurve(
      705 + i * 6,
      795 + Math.abs(i) * 4,
      745,
      825 + i * 9,
      785 - i * 6,
      850 - Math.abs(i) * 4,
      1.6,
      1.6,
      0.30,
      0.56,
      0.55,
      0.55,
      18
    );
  }
  // Trailing yarn thread
  drawTaperedCurve(700, 855, 630, 895, 560, 882, 2.0, 1.8, 0.42, 0.70, 0.68, 0.85, 24);

  // Wildflowers / daisies at bottom-left
  const drawDaisy = (dx: number, dy: number, scale: number) => {
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2;
      const px = dx + Math.cos(a) * 18 * scale;
      const py = dy + Math.sin(a) * 18 * scale;
      fillSoftCircle(px, py, 10 * scale, 7 * scale, 0.99, 0.98, 0.95, 0.92, 0.25);
    }
    fillSoftCircle(dx, dy, 8 * scale, 8 * scale, 0.96, 0.78, 0.22, 0.96, 0.2);
  };
  drawLine(255, 895, 275, 815, 2.2, 0.40, 0.58, 0.34, 0.85);
  drawLine(290, 905, 318, 842, 2.0, 0.40, 0.58, 0.34, 0.85);
  drawLine(240, 890, 228, 845, 1.8, 0.40, 0.58, 0.34, 0.82);
  drawDaisy(275, 810, 1.05);
  drawDaisy(320, 838, 0.85);
  drawDaisy(226, 842, 0.72);
}

// Encode RGB Float32Array to 24-bit PNG with Paeth scanline filtering
function encodePng(rgb: Float32Array, width: number, height: number): Buffer {
  const bpp = 3;
  const stride = width * bpp;
  const pixels = Buffer.allocUnsafe(stride * height);
  for (let i = 0; i < width * height * 3; i++) {
    pixels[i] = Math.round(clamp(rgb[i], 0, 1) * 255);
  }

  const rowBytes = stride + 1;
  const raw = Buffer.allocUnsafe(rowBytes * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * rowBytes;
    const pixOff = y * stride;
    raw[rowOff] = 4; // Paeth filter
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? pixels[pixOff + x - bpp] : 0;
      const b = y > 0 ? pixels[pixOff - stride + x] : 0;
      const c = y > 0 && x >= bpp ? pixels[pixOff - stride + x - bpp] : 0;
      const p = a + b - c;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - c);
      const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      raw[rowOff + 1 + x] = (pixels[pixOff + x] - pr) & 0xff;
    }
  }

  const compressed = zlib.deflateSync(raw, { level: 9 });

  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c >>> 0;
  }
  function crc32(b: Buffer): number {
    let c = 0xffffffff;
    for (let i = 0; i < b.length; i++) {
      c = crcTable[(c ^ b[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  }

  function chunk(type: string, data: Buffer): Buffer {
    const len = Buffer.allocUnsafe(4);
    len.writeUInt32BE(data.length, 0);
    const t = Buffer.from(type, 'ascii');
    const crcBuf = Buffer.allocUnsafe(4);
    crcBuf.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
    return Buffer.concat([len, t, data, crcBuf]);
  }

  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // color type: RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', compressed),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function main() {
  const rng = makeRng(20261206);
  renderBackground(rng);
  renderBasket(rng);
  renderCat(rng);
  renderProps();

  const outPath = process.env.ENTRY_OUT || '/output/entry.png';
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const png = encodePng(buf, W, H);
  fs.writeFileSync(outPath, png);
  console.log(`Wrote ${outPath} (${png.length} bytes)`);
}

main();
