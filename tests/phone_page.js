// Runs the script of phone/index.html with a pretend phone whose sensor clock is days ahead.
const fs = require("fs"), page = fs.readFileSync(process.argv[2], "utf8");
const script = page.match(/<script>([\s\S]*)<\/script>/)[1];
const SKEW = Number(process.argv[3]);
let now = 5000, frame = null;
const sent = { motion: [], frames: [] }, sensors = [], ticks = [], said = [];
const element = () => ({ set textContent(t) { this.t = t; if (this.id === "state") said.push(t); }, get textContent() { return this.t; },
  className: "", play: async () => {}, videoWidth: 720, videoHeight: 1280, requestVideoFrameCallback(f) { frame = f; },
  getContext: () => ({ drawImage() {} }), toBlob(f) { f("jpeg"); } });
const all = {};
const document = { getElementById: id => all[id] ||= Object.assign(element(), { id }) };
class Sensor { start() { sensors.push(this); } }
class Gyroscope extends Sensor { x = 0; y = 0; z = 0; }
class Accelerometer extends Sensor { x = 0; y = 9.8; z = 0; }
const window = { Gyroscope, Accelerometer }, performance = { now: () => now };
const navigator = { mediaDevices: { getUserMedia: async () => ({}) } };
const setInterval = f => ticks.push(f);
const fetch = async (path, o) => {
  if (path === "/motion") sent.motion.push(...JSON.parse(o.body));
  if (path === "/frame") sent.frames.push(Number(o.headers["X-Seconds"]));
  return { ok: true, json: async () => ({ frames: sent.frames.length, motion: sent.motion.length }) };
};
const fakeTimeout = f => setImmediate(f);
new Function("document", "window", "performance", "navigator", "setInterval", "fetch", "setTimeout", "Gyroscope", "Accelerometer", script)(
  document, window, performance, navigator, setInterval, fetch, fakeTimeout, Gyroscope, Accelerometer);
const settle = () => new Promise(r => setImmediate(() => setImmediate(r)));
async function run(seconds, set = {}) {
  for (let k = 0; k < seconds * 50; k++) {
    now += 20;
    for (const s of sensors) { Object.assign(s, s instanceof Accelerometer ? set.accel : set.gyro);
      s.timestamp = now - (k % 7 ? 9 : 3) + SKEW; s.onreading(); }       // delivered 3 to 9 ms late
    if (k % 4 === 0) { frame(now, { captureTime: now }); await settle(); }
    if (k % 12 === 0) { ticks.forEach(f => f()); await settle(); }
  }
}
(async () => {
  await all.go.onclick(); await run(2); await all.go.onclick();
  await run(4); const fine = said.at(-1);
  await run(3, { accel: { y: 0, z: 9.8 } }); const flat = said.at(-1);
  await run(3, { accel: { y: 9.8, z: 0 }, gyro: { x: 2 } }); const fast = said.at(-1);
  const both = [sent.motion.map(r => r[0]), sent.frames].map(t => [t[0], t.at(-1)]);
  console.log(JSON.stringify({ fine, flat, fast, motion: both[0], frames: both[1], motions: sent.motion.length }));
})();
