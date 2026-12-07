import * as esbuild from "esbuild";
import { cpSync, mkdirSync, readdirSync, rmSync } from "node:fs";

const watch = process.argv.includes("--watch");
const out = "dist";
rmSync(out, { recursive: true, force: true });
mkdirSync(`${out}/ort`, { recursive: true });
mkdirSync(`${out}/models`, { recursive: true });

cpSync("static", out, { recursive: true });
cpSync("../models/captcha_model.onnx", `${out}/models/captcha_model.onnx`);
const ortDist = "node_modules/onnxruntime-web/dist";
for (const f of readdirSync(ortDist)) {
  if (/^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(f)) cpSync(`${ortDist}/${f}`, `${out}/ort/${f}`);
}

const common = { bundle: true, target: "chrome120", outdir: out, logLevel: "info" };
const builds = [
  { ...common, entryPoints: ["src/content.ts"], format: "iife" },
  { ...common, entryPoints: ["src/background.ts"], format: "esm" },
  { ...common, entryPoints: ["src/offscreen.ts"], format: "esm" },
  { ...common, entryPoints: ["src/options.ts"], format: "esm" },
];
if (watch) {
  for (const b of builds) await (await esbuild.context(b)).watch();
} else {
  await Promise.all(builds.map((b) => esbuild.build(b)));
}
