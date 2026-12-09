import * as esbuild from "esbuild";
import path from "node:path";
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";

// node build.mjs [--safari] [--watch]
//   default:  Chrome build into dist/ (offscreen document runs the model)
//   --safari: Safari build into dist-safari/ (background page runs the model)
const watch = process.argv.includes("--watch");
const safari = process.argv.includes("--safari");
const out = safari ? "dist-safari" : "dist";
rmSync(out, { recursive: true, force: true });
mkdirSync(`${out}/ort`, { recursive: true });
mkdirSync(`${out}/models`, { recursive: true });

// Safari: no offscreen document, and settings live in the app, not options.html.
cpSync("static", out, {
  recursive: true,
  filter: (src) => !safari || !/(offscreen\.html|options\.html|manifest\.json)$/.test(src),
});
if (safari) cpSync("static-safari", out, { recursive: true });

// Version: $VERSION (CI sets it from the git tag, v0.1.2 -> 0.1.2), else package.json.
// Written into the built manifest.json; the options page shows it (getManifest()).
const version = (process.env.VERSION || JSON.parse(readFileSync("package.json", "utf8")).version).replace(/^v/, "");
if (!/^\d+(\.\d+){0,3}$/.test(version)) throw new Error(`version ${version}: extensions need 1-4 dot-separated numbers`);
const manifest = JSON.parse(readFileSync(`${out}/manifest.json`, "utf8"));
manifest.version = version;
writeFileSync(`${out}/manifest.json`, JSON.stringify(manifest, null, 2) + "\n");
// Safari ships the int8 copy (about 1/4 of the fp32 size) to stay within iOS
// extension memory limits; Chrome keeps the fp32 original. Both are served under the same
// name so src/infer.ts doesn't care. Make the int8 copy with:
//   uv run scripts/quantize_model.py
const model = safari ? "../models/captcha_model.int8.onnx" : "../models/captcha_model.onnx";
if (!existsSync(model)) throw new Error(`${model} not found; run: uv run scripts/quantize_model.py`);
cpSync(model, `${out}/models/captcha_model.onnx`);
const ortDist = "node_modules/onnxruntime-web/dist";
for (const f of readdirSync(ortDist)) {
  if (/^ort-wasm-simd-threaded\.(wasm|mjs)$/.test(f)) cpSync(`${ortDist}/${f}`, `${out}/ort/${f}`);
}

const common = {
  bundle: true,
  target: safari ? "safari16.4" : "chrome120",
  outdir: out,
  logLevel: "info",
};
// Safari: content.ts imports ./config-safari.ts in place of ./config.ts (settings come
// from the app) and ./input-synthetic.ts in place of ./input.ts (no chrome.debugger).
const safariModules = { "./config": "src/config-safari.ts", "./input": "src/input-synthetic.ts" };
const safariConfig = {
  name: "safari-modules",
  setup(build) {
    build.onResolve({ filter: /^\.\/(config|input)$/ }, (args) => {
      const replacement = path.resolve(safariModules[args.path]);
      return args.importer === replacement ? undefined : { path: replacement };
    });
  },
};

const builds = [
  { ...common, entryPoints: ["src/content.ts"], format: "iife", plugins: safari ? [safariConfig] : [] },
  ...(safari
    ? [
        {
          ...common,
          entryPoints: { background: "src/background-safari.ts" },
          // Classic script: Safari may ignore background "type": "module".
          format: "iife",
          define: { "import.meta.url": "self.location.href" },
        },
      ]
    : [
        { ...common, entryPoints: ["src/background.ts"], format: "esm" },
        { ...common, entryPoints: ["src/offscreen.ts"], format: "esm" },
        { ...common, entryPoints: ["src/options.ts"], format: "esm" },
      ]),
];
if (watch) {
  for (const b of builds) await (await esbuild.context(b)).watch();
} else {
  await Promise.all(builds.map((b) => esbuild.build(b)));
}
