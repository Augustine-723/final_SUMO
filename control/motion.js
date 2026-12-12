// Local motion proposals. No object classification or upload.
class Motion {
  constructor(w, h) {
    this.w = w;
    this.h = h;
    this.tracks = [];
  }
  step(data, t) {
    const w = this.w,
      h = this.h,
      n = w * h;
    const gray = new Float32Array(n),
      mask = new Uint8Array(n);
    for (let i = 0; i < n; i++)
      gray[i] = (data[i * 4] + 2 * data[i * 4 + 1] + data[i * 4 + 2]) / 4;
    if (!this.bg) {
      this.bg = gray;
      return [];
    }
    for (let i = 0; i < n; i++) {
      const delta = gray[i] - this.bg[i];
      mask[i] = Math.abs(delta) > 35 ? 1 : 0;
      this.bg[i] += delta * (mask[i] ? 0.012 : 0.08);
    }
    const points = [];
    for (let i = 0; i < n; i++) {
      if (!mask[i]) continue;
      const stack = [i];
      mask[i] = 0;
      let x = 0,
        y = 0,
        size = 0;
      while (stack.length) {
        const j = stack.pop();
        x += j % w;
        y += Math.floor(j / w);
        size++;
        for (const k of [j - w, j + w, j - 1, j + 1]) {
          if (mask[k] && Math.abs((k % w) - (j % w)) <= 1) {
            mask[k] = 0;
            stack.push(k);
          }
        }
      }
      if (size >= 9 && size < n * 0.06)
        points.push([x / size - w / 2, y / size - h / 2]);
    }
    this.tracks = this.tracks.filter((o) => t - o.t <= 0.5 && t >= o.t);
    const used = new Set(),
      proposals = [];
    for (const [x, y] of points) {
      let best = null,
        d = h * 0.15;
      for (const o of this.tracks) {
        const dist = Math.hypot(x - o.x, y - o.y);
        if (!used.has(o) && dist < d) {
          d = dist;
          best = o;
        }
      }
      const arm =
        Math.abs(x) > Math.abs(y) ? (x > 0 ? "E" : "W") : y > 0 ? "S" : "N";
      const r = Math.hypot(x, y) / h;
      if (!best) {
        best = { start: t, arm: r > 0.29 ? arm : null };
        this.tracks.push(best);
      }
      used.add(best);
      Object.assign(best, { x, y, t });
      if (r < 0.21) best.inside = true;
      if (best.arm && best.inside && r > 0.29 && arm !== best.arm) {
        proposals.push([Math.floor(best.start), best.arm, arm]);
        best.arm = null;
      }
    }
    return proposals;
  }
}
if (typeof module !== "undefined") module.exports = Motion;
