// Check assets/model.js against the torch values tools/build_data.py stored
// in each scene's `check` block:  node tools/check_js.mjs
import { readFileSync, readdirSync } from "node:fs";
import { makeDynamics, makeV } from "../assets/model.js";

const dir = new URL("../data/", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("manifest.json", dir)));
let worst = 0;
let failed = 0;
for (const file of readdirSync(dir)) {
  if (file === "manifest.json" || !file.endsWith(".json")) continue;
  const scene = JSON.parse(readFileSync(new URL(file, dir)));
  const f = makeDynamics(scene.system, manifest.systems[scene.system]);
  const V = makeV(scene.net);
  let err = 0;
  scene.check.x.forEach((x, i) => {
    const fx = f(x), fy = scene.check.f[i];
    const scale = 1 + Math.abs(fy[0]) + Math.abs(fy[1]);
    err = Math.max(err, Math.abs(fx[0] - fy[0]) / scale, Math.abs(fx[1] - fy[1]) / scale);
    err = Math.max(err, Math.abs(V(x) - scene.check.v[i]) / (1 + Math.abs(scene.check.v[i])));
  });
  worst = Math.max(worst, err);
  const ok = err < 1e-9;
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${file.padEnd(24)} max rel err ${err.toExponential(2)}`);
}
console.log(failed ? `${failed} scene(s) FAILED` : `all scenes match (worst ${worst.toExponential(2)})`);
process.exit(failed ? 1 : 0);
