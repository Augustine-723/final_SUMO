const assert = require("node:assert/strict");
const Motion = require("../control/motion.js");
const tracker = new Motion(100, 100);
const blank = new Uint8Array(40000);
assert.deepEqual(tracker.step(blank, 0), []);
const rows = [];
for (let x = 10; x <= 90; x += 5) {
  const frame = blank.slice();
  for (let y = 48; y <= 52; y++)
    frame.fill(255, (y * 100 + x - 2) * 4, (y * 100 + x + 3) * 4);
  rows.push(...tracker.step(frame, x / 50));
}
assert.deepEqual(rows, [[0, "W", "E"]]);
