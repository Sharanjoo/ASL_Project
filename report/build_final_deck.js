// Builds report/final_deck.pptx from report/results/baselines/robustness_mean_std_all_top1.csv (see report/results/README.md to regenerate it).
// 9-minute talk (plus a 3-minute live demo): 12 main slides (including team contributions) and a demo slide, following the course rubric and the professor's midterm comments, then backup slides.
//   node report/build_final_deck.js     (NODE_PATH must contain pptxgenjs and jszip, e.g. npm install --prefix runs/tools pptxgenjs jszip, then NODE_PATH=runs/tools/node_modules;
//    DECK_OUT=<file> writes somewhere other than report/final_deck.pptx; PPTX_SKILL_DIR points at the Claude pptx skill folder)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
// apply_theme.js ships with the Claude pptx skill. Set PPTX_SKILL_DIR to its folder, or let this find it under %APPDATA%/Claude.
function findSkillDir() {
  if (process.env.PPTX_SKILL_DIR) return process.env.PPTX_SKILL_DIR;
  const base = path.join(process.env.APPDATA || path.join(require("os").homedir(), "AppData", "Roaming"), "Claude", "local-agent-mode-sessions", "skills-plugin");
  const walk = (dir, depth) => {
    if (depth > 5 || !fs.existsSync(dir)) return null;
    if (fs.existsSync(path.join(dir, "scripts", "apply_theme.js")) && path.basename(dir) === "pptx") return dir;
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      if (e.isDirectory()) { const hit = walk(path.join(dir, e.name), depth + 1); if (hit) return hit; }
    }
    return null;
  };
  return walk(base, 0);
}
const SKILL = findSkillDir();
const applyTheme = SKILL ? require(path.join(SKILL, "scripts", "apply_theme.js")).applyTheme : null;

const ROOT = path.resolve(__dirname, "..");
const OUT = process.env.DECK_OUT || path.join(__dirname, "final_deck.pptx");

// ---------- data ----------
const csv = fs.readFileSync(path.join(ROOT, "report/results/baselines/robustness_mean_std_all_top1.csv"), "utf8").trim().split(/\r?\n/).slice(1);
const D = {};
for (const line of csv) {
  const [cond, cfg, mean, std, n] = line.split(",");
  D[`${cond}|${cfg}`] = { mean: parseFloat(mean), std: parseFloat(std), n: parseInt(n, 10) };
}
const CFG = ["Frame-only", "+Interpolation", "+Temporal", "+Temporal & robust training", "Raw-frame CNN"];
const g = (cond, cfg) => D[`${cond}|${cfg}`];
const fmt = (x) => `${x.mean.toFixed(1)} ± ${x.std.toFixed(1)}`;
const drop = (cfg) => g("avg_9_degraded", cfg).mean - g("clean", cfg).mean;
const rawN = g("clean", "Raw-frame CNN").n;
const PROPOSED = "+Temporal & robust training";

// ---------- theme ----------
const THEME = {
  name: "Signal Teal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14262B", lt1: "FFFFFF", dk2: "1F6F78", lt2: "EDF3F3",
    accent1: "1F6F78", accent2: "F2A541", accent3: "D1603D", accent4: "6C8EA0", accent5: "8FB996", accent6: "9A8C98",
    hlink: "1F6F78", folHlink: "6C8EA0",
  },
};
const H = THEME.colors; // hex values for the few options that cannot take scheme colors

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Keypoint extraction for sign language recognition: final presentation";
pres.author = "Group 2, DATA 255";
pres.subject = "Project final presentation";
const C = pres.SchemeColor;
const S = pres.shapes;

const FOOT = { x: 0.5, y: 5.27, w: 5, h: 0.25, fontSize: 10, color: C.accent4, isTextBox: true, margin: 0 };
function frame(name, dark) {
  pres.defineSlideMaster({
    title: name,
    background: { color: dark ? C.text1 : C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.8, fontSize: 32, bold: true, color: dark ? C.background1 : C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "DATA 255 · Group 2 · Final presentation", options: FOOT } },
    ],
    slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontSize: 10, color: C.accent4, align: "right" },
  });
}
frame("LIGHT", false);
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.25, w: 5.9, h: 1.9, fontSize: 34, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.6, y: 3.3, w: 5.9, h: 0.5, fontSize: 20, color: C.accent2, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});

pres.addSection({ title: "Final presentation" });
const SEC = { sectionTitle: "Final presentation" };
const shadow = () => ({ type: "outer", color: H.dk1, blur: 6, offset: 2, angle: 90, opacity: 0.12 });
const card = (s, x, y, w, h, fill, name) =>
  s.addShape(S.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, shadow: shadow(), objectName: name });
const badge = (s, x, y, label, fill, txt, name) => {
  s.addShape(S.OVAL, { x, y, w: 0.44, h: 0.44, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
  s.addText(String(label), { x, y, w: 0.44, h: 0.44, align: "center", valign: "middle", fontSize: 16, bold: true, color: txt, margin: 0, isTextBox: true, objectName: name + " number" });
};
const seg = (s, x1, y1, x2, y2, color, name) =>
  s.addShape(S.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: (x2 - x1) * (y2 - y1) < 0, line: { color, width: 1.75 }, objectName: name });
const th = (t, o = {}) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 14, ...o } });
const td = (t, o = {}) => ({ text: t, options: { color: C.text1, fontSize: 14, ...o } });
const note = (s, text, y = 4.75, name = "Note") =>
  s.addText(text, { x: 0.5, y, w: 9, h: 0.4, fontSize: 12, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: name });
const stat = (s, x, y, w, h, value, label, fill, name, valueColor) => {
  card(s, x, y, w, h, fill, name);
  s.addText(value, { x: x + 0.2, y: y + 0.08, w: w - 0.4, h: 0.7, fontSize: 36, bold: true, color: valueColor || C.text2, margin: 0, valign: "middle", isTextBox: true, objectName: name + " value" });
  s.addText(label, { x: x + 0.2, y: y + 0.82, w: w - 0.4, h: h - 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: name + " label" });
};

// ======================= SLIDES (reused from the midsem deck) =======================

function titleSlide() {
  const s = pres.addSlide({ masterName: "TITLE", ...SEC });
  s.addText("Keypoint extraction for sign language recognition", { placeholder: "title" });
  s.addText("Final presentation", { placeholder: "subtitle" });
  s.addText("Group 2 · DATA 255 · SJSU Fall 2026", { x: 0.6, y: 3.95, w: 5.9, h: 0.3, fontSize: 14, color: C.background2, margin: 0, isTextBox: true, objectName: "Course" });
  s.addText("Siva Surya Chandran · Sharan Lourduraj · Timothy Song · Rohil Utture · Sri Prajeet Villyal", { x: 0.6, y: 4.3, w: 5.9, h: 0.55, fontSize: 12, color: C.accent4, margin: 0, isTextBox: true, objectName: "Team" });
  const W = [8.05, 4.55];
  const chains = [
    [[7.45, 4.05], [7.05, 3.7], [6.85, 3.35], [6.8, 3.0]],
    [[7.7, 3.4], [7.55, 2.9], [7.45, 2.5], [7.4, 2.1]],
    [[8.1, 3.3], [8.1, 2.7], [8.1, 2.2], [8.1, 1.8]],
    [[8.5, 3.4], [8.55, 2.85], [8.65, 2.4], [8.7, 2.05]],
    [[8.85, 3.7], [9.0, 3.2], [9.15, 2.85], [9.25, 2.55]],
  ];
  chains.forEach((ch, i) => {
    seg(s, W[0], W[1], ch[0][0], ch[0][1], H.accent4, `bone wrist ${i}`);
    for (let k = 0; k < ch.length - 1; k++) seg(s, ch[k][0], ch[k][1], ch[k + 1][0], ch[k + 1][1], H.accent4, `bone ${i}.${k}`);
  });
  chains.forEach((ch, i) => ch.forEach(([x, y], k) =>
    s.addShape(S.OVAL, { x: x - 0.07, y: y - 0.07, w: 0.14, h: 0.14, fill: { color: k === ch.length - 1 ? C.accent2 : C.accent1 }, line: { color: C.text1, width: 0.75 }, objectName: `joint ${i}.${k}` })));
  s.addShape(S.OVAL, { x: W[0] - 0.09, y: W[1] - 0.09, w: 0.18, h: 0.18, fill: { color: C.accent2 }, line: { color: C.text1, width: 0.75 }, objectName: "wrist joint" });
  s.addNotes("(~10 s) Final presentation for Group 2. Flow: the problem, datasets and metrics (PCK and NME defined), how our architecture differs from the baselines, the architecture and stress test, keypoint accuracy and sign recognition results, a 3-minute live demo, then takeaways. About 9 minutes of slides.");
}

function domainSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Domain and problem", { placeholder: "title" });
  card(s, 0.5, 1.3, 3.7, 3.7, C.text2, "Task card");
  s.addText("Word-level sign language recognition", { x: 0.75, y: 1.5, w: 3.2, h: 1.3, fontSize: 24, bold: true, color: C.background1, margin: 0, valign: "top", isTextBox: true, objectName: "Task title" });
  s.addText("Computer vision for accessibility: classify a short ASL clip as one of 100 words.", { x: 0.75, y: 2.85, w: 3.2, h: 1.0, fontSize: 14, color: C.background2, margin: 0, valign: "top", isTextBox: true, objectName: "Task text" });
  s.addText("Our target: stay accurate when the video is imperfect.", { x: 0.75, y: 4.0, w: 3.2, h: 0.85, fontSize: 16, bold: true, color: C.accent2, margin: 0, valign: "top", isTextBox: true, objectName: "Target" });
  const rows = [
    ["Video is high-dimensional.", "Meaning sits in the hands, the mouth and the body together."],
    ["Similar signs differ in small details.", "A single frame is often not enough to tell them apart."],
    ["Real video is imperfect.", "Hands get occluded, motion blurs and frames drop."],
  ];
  rows.forEach(([lead, rest], i) => {
    const y = 1.3 + i * 1.25;
    card(s, 4.45, y, 5.05, 1.1, C.background2, `Challenge ${i + 1}`);
    badge(s, 4.62, y + 0.33, i + 1, C.accent1, C.background1, `Challenge ${i + 1} badge`);
    s.addText([{ text: lead, options: { bold: true, fontSize: 16, color: C.text1, breakLine: true } }, { text: rest, options: { fontSize: 14, color: C.text1 } }],
      { x: 5.25, y: y + 0.08, w: 4.15, h: 0.94, valign: "middle", margin: 0, isTextBox: true, objectName: `Challenge ${i + 1} text` });
  });
  s.addNotes("(~40 s) The domain is video understanding for accessibility: recognising isolated ASL words. Three challenges: high-dimensional video, signs that differ in small hand and mouth details across frames, and real-world video quality (occlusion, blur, dropped frames). Our goal is a pipeline that stays accurate when video is imperfect.");
}

function existingSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: existing work and gaps", { placeholder: "title" });
  card(s, 0.5, 1.3, 4.4, 3.7, C.background2, "Existing card");
  s.addText("What exists", { x: 0.75, y: 1.4, w: 3.9, h: 0.4, fontSize: 20, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Existing heading" });
  const b = (lead, rest, last) => [{ text: lead, options: { bold: true, breakLine: false } }, { text: rest, options: { breakLine: !last } }];
  s.addText([
    ...b("Appearance-based: ", "I3D and VGG-GRU learn from raw frames."),
    ...b("Pose-based: ", "Pose-GRU and Pose-TGCN take 55 OpenPose body and hand points."),
    ...b("Prebuilt extractors: ", "OpenPose and MediaPipe, used as fixed tools.", true),
  ], { x: 0.75, y: 1.95, w: 3.9, h: 2.95, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 16, margin: 0, isTextBox: true, objectName: "Existing list" });
  card(s, 5.1, 1.3, 4.4, 3.7, C.accent2, "Gaps card");
  s.addText("Gaps we target", { x: 5.35, y: 1.4, w: 3.9, h: 0.4, fontSize: 20, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Gaps heading" });
  const gaps = ["The keypoint extractor is a fixed, prebuilt tool, not a learned part of the pipeline.", "Pose baselines use no mouth shape.", "Results are reported on clean video."];
  gaps.forEach((t, i) => {
    const y = 1.95 + i * 1.0;
    badge(s, 5.35, y + 0.08, i + 1, C.text1, C.background1, `Gap ${i + 1} badge`);
    s.addText(t, { x: 5.95, y, w: 3.4, h: 0.85, fontSize: 14, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Gap ${i + 1} text` });
  });
  s.addNotes("Source: Li et al., WLASL (WACV 2020). Appearance-based baselines are I3D and VGG-GRU; pose-based baselines are Pose-GRU and Pose-TGCN, which use 55 OpenPose keypoints (13 upper-body joints plus 21 per hand). OpenPose and MediaPipe are widely used prebuilt extractors. The gaps are our framing of what these baselines leave open: a fixed extractor, no mouth shape in the pose input, and results on clean video.");
}

function datasetsSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Datasets and metrics", { placeholder: "title" });
  const head = (t, y, name) => s.addText(t, { x: 0.5, y, w: 4.3, h: 0.35, fontSize: 18, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: name });
  head("Datasets", 1.3, "Datasets heading");
  s.addText([
    { text: "WLASL100: ", options: { bold: true } }, { text: "100 words, 2,038 videos, 97 signers. Official train, val and test splits.", options: { breakLine: true } },
    { text: "COCO-WholeBody: ", options: { bold: true } }, { text: "whole-body keypoints that train Stage 1.", options: {} },
  ], { x: 0.5, y: 1.7, w: 4.3, h: 1.55, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: "Datasets list" });
  head("Metrics", 3.35, "Metrics heading");
  s.addText([
    { text: "Words: ", options: { bold: true } }, { text: "top-1, top-5, macro-F1.", options: { breakLine: true } },
    { text: "Keypoints: ", options: { bold: true } }, { text: "PCK and NME.", options: {} },
  ], { x: 0.5, y: 3.75, w: 4.3, h: 1.0, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: "Metrics list" });
  s.addText("Top-1 accuracy on WLASL100 (%)", { x: 5.1, y: 1.3, w: 4.4, h: 0.35, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Chart title" });
  s.addChart(pres.charts.BAR, [{
    name: "Top-1",
    labels: ["VGG-GRU", "Pose-GRU", "Pose-TGCN", "I3D", "Ours: Frame-only", "Ours: Proposed"],
    values: [25.97, 46.51, 55.43, 65.89, +g("clean", "Frame-only").mean.toFixed(1), +g("clean", PROPOSED).mean.toFixed(1)],
  }], {
    x: 5.0, y: 1.65, w: 4.5, h: 3.1, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [H.accent4, H.accent4, H.accent4, H.accent4, H.accent2, H.accent2],
    showLegend: false, showTitle: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, catAxisLabelColor: H.dk1, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 80,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, barGapWidthPct: 45,
  });
  note(s, "Published: Li et al., WACV 2020 (grey). Ours: mean of 5 seeds on clean test clips.", 4.8, "Chart note");
  s.addNotes("(~50 s) Published WLASL100 top-1 / top-5 (Li et al., WACV 2020, Table 3): VGG-GRU 25.97 / 55.04, Pose-GRU 46.51 / 76.74, Pose-TGCN 55.43 / 78.68, I3D 65.89 / 84.11. Our keypoint-only Frame-only model is in the range of the published pose-based baselines. The comparison is indicative: our training setup and keypoint extractor differ. Keypoint metrics: PCK is the fraction of points within a distance threshold; NME is the mean localisation error. WLASL is C-UDA licensed, so clips stay private.");
}

function pipelineSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Our architecture", { placeholder: "title" });
  const y = 1.2, h = 2.95, gap = 0.2, ioW = 0.95, stW = 2.1;
  const arrow = (x, name) => s.addShape(S.RIGHT_ARROW, { x: x + 0.02, y: y + h / 2 - 0.15, w: gap - 0.04, h: 0.3, fill: { color: C.accent2 }, line: { color: C.accent2, width: 0 }, objectName: name });
  const io = (x, head, sub, name) => {
    card(s, x, y, ioW, h, C.background2, name);
    s.addText([{ text: head, options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } }, { text: sub, options: { fontSize: 12, color: C.text1 } }],
      { x: x + 0.08, y, w: ioW - 0.16, h, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " text" });
  };
  const stage = (x, head, layers, out, name) => {
    card(s, x, y, stW, h, C.accent1, name);
    s.addText(head, { x: x + 0.1, y: y + 0.06, w: stW - 0.2, h: 0.45, fontSize: 14, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: name + " heading" });
    layers.forEach(([txt, hot], i) => {
      const by = y + 0.56 + i * 0.5;
      s.addShape(S.ROUNDED_RECTANGLE, { x: x + 0.1, y: by, w: stW - 0.2, h: 0.42, fill: { color: hot ? C.accent2 : C.background1 }, line: { color: hot ? C.accent2 : C.background1, width: 0 }, rectRadius: 0.05, objectName: `${name} layer ${i + 1}` });
      s.addText(txt, { x: x + 0.15, y: by, w: stW - 0.3, h: 0.42, fontSize: 11, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `${name} layer ${i + 1} text` });
      if (i < layers.length - 1)
        s.addShape(S.DOWN_ARROW, { x: x + stW / 2 - 0.05, y: by + 0.42, w: 0.1, h: 0.08, fill: { color: C.background2 }, line: { color: C.background2, width: 0 }, objectName: `${name} step ${i + 1}` });
    });
    s.addText(out, { x: x + 0.1, y: y + h - 0.36, w: stW - 0.2, h: 0.3, fontSize: 10, italic: true, color: C.background2, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " output" });
  };
  let x = 0.5;
  io(x, "Video", "16 sampled frames", "Input box"); arrow(x + ioW, "Arrow 1"); x += ioW + gap;
  stage(x, "Stage 1 · keypoints", [["ResNet-50 (ImageNet init)"], ["3 deconv layers"], ["73 heatmaps: body 11, mouth 20, hands 42"], ["Peak → (x, y, score)"]], "out: 16 × 73 × (x, y, score)", "Stage 1"); arrow(x + stW, "Arrow 2"); x += stW + gap;
  stage(x, "Stage 2 · refiner", [["5-frame window (t−2 … t+2)"], ["Transformer: 2 layers, 4 heads, d 256"], ["Correction Δ(x, y) + score"], ["Trained on really degraded frames", true]], "out: 16 × 73 × (x, y, score)", "Stage 2"); arrow(x + stW, "Arrow 3"); x += stW + gap;
  stage(x, "Stage 3 · classifier", [["Linear embedding"], ["bi-GRU: 2 layers, hidden 128"], ["Mean + max pooling"], ["Linear → 100 classes"]], "out: word scores", "Stage 3"); arrow(x + stW, "Arrow 4"); x += stW + gap;
  io(x, "Word", "1 of 100 signs", "Output box");
  // callouts
  card(s, 0.5, 4.3, 3.15, 0.85, C.background2, "Stress card");
  s.addText([{ text: "Stress test: ", options: { bold: true } }, { text: "occlusion, blur and missing frames are applied to the video, before Stage 1.", options: {} }],
    { x: 0.65, y: 4.3, w: 2.85, h: 0.85, fontSize: 12, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "Stress text" });
  card(s, 3.85, 4.3, 5.65, 0.85, C.accent2, "Difference card");
  s.addText([{ text: "vs baselines: ", options: { bold: true } }, { text: "Pose-GRU / Pose-TGCN use a fixed OpenPose (55 points, no mouth); VGG-GRU / I3D learn from raw pixels. We learn the extractor (73 points with mouth) and repair keypoints over time.", options: {} }],
    { x: 4.0, y: 4.3, w: 5.35, h: 0.85, fontSize: 12, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "Difference text" });
  s.addNotes("(~60 s) Stage 1: ResNet-50 (ImageNet-initialised) plus three deconvolution layers produces 73 heatmaps (11 upper-body, 20 mouth, 21 per hand); each point is the heatmap peak with its value as the confidence score. Trained on COCO-WholeBody, 140 epochs at 256x192. COCO val: PCK@0.1 95.2% overall, PCK@0.05 90.4%, NME 0.030. On 90 of 100 hand-labeled WLASL frames (error as a fraction of shoulder width) PCK@0.2 is 97.6% and PCK@0.1 is 71.7%. Stage 2 looks at a 5-frame window around each frame and predicts a correction to every point plus a new confidence; the Proposed refiner is trained on keypoints from really degraded frames. Stage 3: linear embedding, two-layer bi-GRU over 16 frames, mean and max pooling, linear layer to 100 classes. The raw-frame baseline swaps Stages 1-2 for an ImageNet ResNet-18 on pixels with the same GRU head. Classifiers are trained on clean data only.");
}

function stressSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Progress: stress test and models", { placeholder: "title" });
  s.addTable([
    [th("Degradation", { fontSize: 13 }), th("What it does", { fontSize: 13 }), th("Mild · Moderate · Severe", { fontSize: 13 })],
    [td("Occlusion", { bold: true, fontSize: 13 }), td("Grey square over one hand", { fontSize: 13 }), td("Square side 20% · 25% · 30% of frame", { fontSize: 13 })],
    [td("Motion blur", { bold: true, fontSize: 13 }), td("Random-angle linear blur", { fontSize: 13 }), td("Kernel 7 · 13 · 21 px", { fontSize: 13 })],
    [td("Missing frames", { bold: true, fontSize: 13 }), td("Frame replaced by black", { fontSize: 13 }), td("Only the hit frames affected", { fontSize: 13 })],
  ], { x: 0.5, y: 1.25, w: 9, colW: [2.1, 3.1, 3.8], rowH: [0.38, 0.42, 0.42, 0.42], border: { type: "solid", pt: 0.75, color: "D3DCDD" }, valign: "middle", margin: [0, 0.12, 0, 0.12], objectName: "Degradation table" });
  s.addText("Models compared", { x: 0.5, y: 3.15, w: 4, h: 0.3, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Models heading" });
  const items = [
    ["Frame-only", "Stage 3 on Stage 1 keypoints"],
    ["+ Interpolation", "Fills weak points, no training"],
    ["+ Temporal", "Refiner trained on synthetic noise"],
    ["Proposed", "Refiner trained on real degraded frames"],
    ["Raw-frame CNN", "ResNet-18 on pixels"],
  ];
  const w = 1.7, gap = 0.125;
  items.forEach(([name, desc], i) => {
    const x = 0.5 + i * (w + gap);
    const hot = i === 3;
    card(s, x, 3.5, w, 1.2, hot ? C.accent2 : C.background2, `Config ${i + 1}`);
    s.addText([{ text: name, options: { bold: true, fontSize: 14, breakLine: true } }, { text: desc, options: { fontSize: 12 } }],
      { x: x + 0.1, y: 3.55, w: w - 0.2, h: 1.1, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `Config ${i + 1} text` });
  });
  note(s, "Identical damage for every model (seeded per clip) · 10 conditions: clean + 9 · 25% / 50% / 75% of frames hit · 5 seeds.", 4.85, "Setup note");
  s.addNotes("(~40 s) Degradations are applied to the frames before Stage 1, with the same seeded damage for every model. Occluders are placed on the clean Stage 1 wrist positions. All models are trained on clean data only; the Proposed refiner is the only one trained on keypoints from really degraded frames. Interpolation follows Roh et al. 2024. 5 seeds vary Stages 2-3 and the raw-frame model; Stage 1 is one checkpoint.");
}

// ======================= NEW SLIDES FOR THE FINAL =======================
const REF = JSON.parse(fs.readFileSync(path.join(ROOT, "report/results/refined/refined_pck_nme.json"), "utf8"));
const REF_S1 = "Stage 1 (no refiner)";
const REF_DEG = Object.keys(REF[REF_S1]).filter((c) => c !== "clean");
const refAvg = (cfg, metric) => REF_DEG.reduce((a, c) => a + REF[cfg][c].all[metric], 0) / REF_DEG.length;

// ===== 5. PCK and NME (professor comment 2) =====
function metricsSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("How we measure keypoint accuracy", { placeholder: "title" });
  card(s, 0.5, 1.3, 5.4, 3.45, C.background2, "Formula card");
  const f = (lead, formula, rest, y, h, name) =>
    s.addText([
      { text: lead, options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
      { text: formula, options: { bold: true, fontSize: 20, color: C.text1, breakLine: true } },
      { text: rest, options: { fontSize: 12, color: C.text1 } },
    ], { x: 0.75, y, w: 4.95, h, margin: 0, valign: "top", isTextBox: true, objectName: name });
  f("Normalized error of one labeled point", "e = ‖p̂ − p‖₂ / s", "p̂ predicted, p true position. s = longer side of the person box (COCO) or shoulder width (WLASL). Missed point = miss.", 1.4, 1.1, "Error formula");
  f("PCK@α  (higher is better)", "PCK@α = (1/N) Σ 𝟙[eᵢ < α]", "Share of points within α of the truth.", 2.55, 0.95, "PCK formula");
  f("NME  (lower is better)", "NME = (1/N) Σ eᵢ", "Mean error; a few large misses raise it.", 3.6, 0.95, "NME formula");
  card(s, 6.1, 1.3, 3.4, 3.45, C.accent2, "Example card");
  s.addText("Worked example", { x: 6.3, y: 1.4, w: 3.0, h: 0.4, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Example heading" });
  s.addText([
    { text: "Shoulder width s = 80 px", options: { bold: true, breakLine: true } },
    { text: "Wrist 6 px off: e = 0.075, a hit at PCK@0.1 and @0.2.", options: { breakLine: true } },
    { text: "Wrist 20 px off: e = 0.25, a miss at both.", options: { breakLine: true } },
    { text: "Thresholds: 0.05 / 0.1 on COCO; 0.1 / 0.2 / 0.5 on our hand-labeled WLASL frames (hand labels are noisier).", options: {} },
  ], { x: 6.3, y: 1.9, w: 3.0, h: 2.75, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: "Example text" });
  note(s, "PCK is a hit rate at a tolerance; NME is the average error. We report both for the same points.", 4.85, "Metric note");
  s.addNotes("(~50 s) Professor's comment: explain PCK and NME. For every labeled keypoint we take the distance between the prediction and the truth and divide by a size normalizer, so errors are comparable across image sizes: the longer side of the person box on COCO, the shoulder width on our 100 hand-labeled WLASL frames. PCK at alpha is the share of points whose normalized error is below alpha. NME is the mean normalized error. Points the model does not detect count as misses. Worked example: shoulder width 80 px, a wrist 6 px off has error 0.075, a hit at 0.1; 20 px off has error 0.25, a miss. Code: models/keypoints/train_keypoints.py (COCO) and models/keypoints/domain_gap/score_domain_gap.py (WLASL).");
}

// ===== 6. Architecture vs baselines (professor comment 1) =====
function archSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Our architecture vs the baselines", { placeholder: "title" });
  const hh = (t, o = {}) => th(t, { fontSize: 12, ...o });
  const d = (t, o = {}) => td(t, { fontSize: 12, ...o });
  const hot = { fill: { color: "FDF0DA" }, bold: true };
  s.addTable([
    [hh("Model"), hh("Input"), hh("Features / keypoints"), hh("Temporal model"), hh("Top-1", { align: "center" })],
    [d("VGG-GRU", { bold: true }), d("RGB frames"), d("VGG16 (ImageNet) features"), d("2-layer GRU"), d("26.0", { align: "center" })],
    [d("I3D", { bold: true }), d("RGB clip"), d("Inflated 3D ConvNet (Inception)"), d("3D convolutions"), d("65.9", { align: "center" })],
    [d("Pose-GRU", { bold: true }), d("55 OpenPose points"), d("Fixed OpenPose"), d("2-layer GRU"), d("46.5", { align: "center" })],
    [d("Pose-TGCN", { bold: true }), d("55 OpenPose points"), d("Fixed OpenPose"), d("Graph convolutions"), d("55.4", { align: "center" })],
    [d("Ours", { ...hot }), d("RGB frames", hot), d("Learned ResNet-50 heatmap extractor, 73 points incl. mouth", hot), d("Transformer refiner, then bi-GRU", hot), d(`${g("clean", "Frame-only").mean.toFixed(1)} clean`, { ...hot, align: "center" })],
  ], { x: 0.5, y: 1.3, w: 9, colW: [1.3, 1.7, 3.0, 1.9, 1.1], rowH: [0.4, 0.4, 0.4, 0.4, 0.4, 0.75], border: { type: "solid", pt: 0.75, color: "D3DCDD" }, valign: "middle", margin: [0, 0.1, 0, 0.1], objectName: "Architecture table" });
  const pts = [
    ["Learned extractor: ", "trained by us on COCO-WholeBody, so keypoint accuracy can be measured and improved."],
    ["Refiner for bad frames: ", "Stage 2 is trained on keypoints from really degraded frames."],
    ["Stress test: ", "every model is scored under occlusion, blur and missing frames."],
  ];
  s.addText(pts.flatMap(([a, b], i) => [{ text: a, options: { bold: true } }, { text: b, options: { breakLine: i < pts.length - 1 } }]),
    { x: 0.5, y: 4.15, w: 9, h: 0.75, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 2, margin: 0, isTextBox: true, objectName: "Differences list" });
  note(s, "Published numbers: Li et al., WACV 2020. Ours: mean of 5 seeds; setups differ, so the comparison is indicative.", 4.95, "Table note");
  s.addNotes("(~55 s) Professor's comment: what differs from the baselines? VGG-GRU and I3D work on raw frames; Pose-GRU and Pose-TGCN take 55 OpenPose keypoints from a fixed, prebuilt extractor. Ours is a pipeline: a ResNet-50 heatmap extractor that we train (73 points including the mouth), a Transformer refiner over a 5-frame window trained on keypoints from degraded frames, and a bi-GRU classifier. Because we train the extractor, we can measure its keypoint accuracy with PCK and NME, and we can test it under damage. Published top-1 from the WLASL paper; our number is a keypoint-only model with a different training setup, so it is indicative. Baseline details checked against Li et al., WACV 2020 (arXiv 1910.11006): VGG16 (ImageNet) + 2-layer GRU; I3D inflated Inception, ImageNet then Kinetics; Pose-GRU and Pose-TGCN use 55 OpenPose keypoints (13 upper body + 21 per hand), Pose-TGCN being residual graph convolutions over the keypoints with average pooling over time.");
}

// ===== 9. Keypoint accuracy vs other extractors (professor comment 3) =====
function keypointAccSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Keypoint accuracy vs other extractors", { placeholder: "title" });
  const hh = (t, o = {}) => th(t, { fontSize: 12, align: "center", ...o });
  const d = (t, o = {}) => td(t, { fontSize: 13, align: "center", ...o });
  const rows = [
    ["RTMW (OpenPose stand-in)", "92.2", "96.5", "0.025", "77.3", "99.0", "0.063"],
    ["Stage 1 (ours)", "90.4", "95.2", "0.030", "71.7", "97.6", "0.074"],
    ["MediaPipe", "41.8", "46.2", "0.404", "66.1", "95.4", "0.127"],
  ];
  s.addTable([
    [hh("", { align: "left" }), hh("COCO val PCK@0.05 (%)"), hh("PCK@0.1 (%)"), hh("NME"), hh("WLASL PCK@0.1 (%)"), hh("PCK@0.2 (%)"), hh("NME")],
    ...rows.map((r, i) => r.map((c, k) => d(c, { align: k ? "center" : "left", bold: k === 0 || i === 1, fill: { color: i === 1 ? "FDF0DA" : C.background1 } }))),
  ], { x: 0.5, y: 1.3, w: 9, colW: [2.4, 1.2, 1.0, 0.9, 1.4, 1.1, 1.0], rowH: [0.62, 0.5, 0.5, 0.5], border: { type: "solid", pt: 0.75, color: "D3DCDD" }, valign: "middle", margin: [0, 0.1, 0, 0.1], objectName: "Keypoint accuracy table" });
  const pts = [
    ["RTMW is the most accurate, ", "Stage 1 is close behind (95.2 vs 96.5 PCK@0.1 on COCO). RTMW was trained on far more data."],
    ["MediaPipe is far behind on COCO, partly ", "because it misses the small hands there (a miss counts). On signer-centred WLASL frames the gap is much smaller."],
    ["The same order holds for signs: ", "RTMW > Stage 1 > MediaPipe in top-1."],
  ];
  s.addText(pts.flatMap(([a, b], i) => [{ text: a, options: { bold: true } }, { text: b, options: { breakLine: i < pts.length - 1 } }]),
    { x: 0.5, y: 3.45, w: 9, h: 1.3, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 4, margin: 0, isTextBox: true, objectName: "Accuracy take-aways" });
  note(s, "COCO val: 3,545 people, error / box side. WLASL: 90 hand-labeled frames, error / shoulder width. VGG-GRU and I3D output no keypoints; OpenPose PCK/NME is not published.", 4.85, "Protocol note");
  s.addNotes("(~55 s) Professor's comment: measure PCK and NME for our model and compare. We compare against RTMW, the practical stand-in for OpenPose, and MediaPipe, on two tests. COCO-WholeBody val, 3,545 people, Stage 1's own protocol: PCK at 0.05 and 0.1 and NME. And our 100 hand-labeled WLASL frames, 90 scored, error as a fraction of shoulder width. RTMW leads on both; Stage 1 is a close second; MediaPipe is far behind on COCO, mainly because it often misses small hands and a miss counts as an error. Not comparable: VGG-GRU and I3D do not output keypoints, and the WLASL paper does not publish PCK or NME for its OpenPose keypoints, so those baselines are compared on top-1 only. RTMW stands in for OpenPose; we did not run OpenPose itself. Source: report/baseline_comparison.md.");
}

// ===== 10. Refined keypoints (professor comment 3) =====
function refinedSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Does refinement improve keypoints?", { placeholder: "title" });
  const hh = (t, o = {}) => th(t, { fontSize: 12, align: "center", ...o });
  const d = (t, o = {}) => td(t, { fontSize: 13, align: "center", ...o });
  const REFD = "+Temporal & robust training";
  const rowsDef = [["Clean", "clean"], ["Occlusion, severe", "occlusion_severe"], ["Blur, severe", "blur_severe"], ["Missing, mild", "missing_mild"], ["Missing, moderate", "missing_moderate"], ["Missing, severe", "missing_severe"]];
  const row = (label, a, b, pa, pb, hot) => [
    d(label, { align: "left", bold: true, fill: { color: hot ? C.background2 : C.background1 } }),
    d(a, { fill: { color: hot ? C.background2 : C.background1 } }), d(b, { bold: true, fill: { color: "FDF0DA" } }),
    d(pa, { fill: { color: hot ? C.background2 : C.background1 } }), d(pb, { bold: true, fill: { color: "FDF0DA" } }),
  ];
  const body = rowsDef.map(([label, c]) => row(label, REF[REF_S1][c].all.nme.toFixed(3), REF[REFD][c].all.nme.toFixed(3), (REF[REF_S1][c].all["pck@0.2"] * 100).toFixed(1), (REF[REFD][c].all["pck@0.2"] * 100).toFixed(1)));
  body.push(row("Average, 9 degraded", refAvg(REF_S1, "nme").toFixed(3), refAvg(REFD, "nme").toFixed(3), (refAvg(REF_S1, "pck@0.2") * 100).toFixed(1), (refAvg(REFD, "pck@0.2") * 100).toFixed(1), true));
  s.addTable([[hh("", { align: "left" }), hh("NME: Stage 1"), hh("NME: + refiner", { color: C.text1, fill: { color: C.accent2 } }), hh("PCK@0.2 (%): Stage 1"), hh("PCK@0.2 (%): + refiner", { color: C.text1, fill: { color: C.accent2 } })], ...body], {
    x: 0.5, y: 1.25, w: 6.3, colW: [1.9, 1.0, 1.1, 1.15, 1.15], rowH: 0.43, border: { type: "solid", pt: 0.75, color: "D3DCDD" }, valign: "middle", margin: [0, 0.08, 0, 0.08], objectName: "Refined accuracy table",
  });
  card(s, 7.0, 1.25, 2.5, 3.5, C.text2, "Reading card");
  s.addText([
    { text: "Missing frames: repaired. ", options: { bold: true, breakLine: true } },
    { text: "Mild: PCK@0.2 back to 94.8%, near clean 97.6%.", options: { breakLine: true } },
    { text: "Blur, occlusion, clean: no change. ", options: { bold: true, breakLine: true } },
    { text: "Top-1 gains there are not explained by point positions.", options: {} },
  ], { x: 7.15, y: 1.35, w: 2.2, h: 3.3, fontSize: 13, color: C.background1, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true, objectName: "Reading text" });
  note(s, "90 labeled WLASL frames; error / shoulder width. Refiners: one checkpoint set trained on a 680-clip subset (main-run checkpoints not kept), so may understate. Synthetic-noise refiner: no change.", 4.78, "Refined note");
  s.addNotes("(~50 s) Does the Stage 2 refiner actually move keypoints closer to the truth? Same protocol as before: 90 hand-labeled WLASL frames, error as a fraction of shoulder width, ground truth always the label on the clean frame; we damage the clip, run Stage 1, optionally refine, and read the labeled frame. Result: average NME over the 9 degraded conditions falls from 0.215 to 0.101 and PCK at 0.2 rises from 78.7 to 91.9 percent. All of that gain is on missing frames, where PCK at 0.2 returns to 94.8 percent at mild severity. Under blur and occlusion, and on clean frames, the refiner changes nothing, so its top-1 gains there are not explained by better point positions on this frame; possible reasons are the re-estimated confidence scores or other frames, untested. The synthetic-noise refiner (+Temporal) does nothing in any condition. Caveats: one refiner checkpoint set trained on a 680-clip subset because the main-run checkpoints were not kept (so these numbers may understate the main-run refiner; not verified), no error bars, 90 frames; missing-frame damage hits 25 to 75 percent of frames so the labeled frame is only sometimes blacked out. Source: report/results/refined/refined_pck_nme.md.");
}

// ===== 11. Sign recognition results =====
function finalResultsSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Sign recognition under damage", { placeholder: "title" });
  const conds = [["Clean", "clean"], ["Occlusion severe", "occlusion_severe"], ["Blur severe", "blur_severe"], ["Missing severe", "missing_severe"], ["Average, 9 degraded", "avg_9_degraded"]];
  const series = [["Stage 1 Frame-only", "Frame-only"], ["Stage 1 Proposed", PROPOSED], ["RTMW", "RTMW"], ["MediaPipe", "MediaPipe"], ["Raw-frame CNN", "Raw-frame CNN"]];
  s.addChart(pres.charts.BAR, series.map(([name, cfg]) => ({ name, labels: conds.map((c) => c[0]), values: conds.map((c) => +g(c[1], cfg).mean.toFixed(1)) })), {
    x: 0.4, y: 1.2, w: 9.2, h: 3.0, barDir: "col", barGrouping: "clustered", chartColors: [H.accent4, H.accent2, H.dk2, H.accent3, H.accent6],
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: H.dk1, legendFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 9, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, catAxisLabelColor: H.dk1, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelFontSize: 10, valAxisLabelColor: H.dk1, valAxisLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 20,
    valGridLine: { color: "D3DCDD", size: 0.5 }, catGridLine: { style: "none" }, barGapWidthPct: 40,
  });
  const pts = [
    ["RTMW is the strongest extractor: ", `${g("clean", "RTMW").mean.toFixed(1)} clean, ${g("avg_9_degraded", "RTMW").mean.toFixed(1)} degraded average.`],
    ["Our refiner helps Stage 1: ", `+${(g("avg_9_degraded", PROPOSED).mean - g("avg_9_degraded", "Frame-only").mean).toFixed(1)} on the degraded average (95% interval +3.9 to +7.4); best on missing frames.`],
    ["Proposed vs RTMW: ", "not separable on the degraded average (42.2 vs 43.9), ahead at severe missing frames, behind on clean."],
  ];
  s.addText(pts.flatMap(([a, b], i) => [{ text: a, options: { bold: true } }, { text: b, options: { breakLine: i < pts.length - 1 } }]),
    { x: 0.5, y: 4.2, w: 9, h: 0.95, fontSize: 12, color: C.text1, valign: "top", paraSpaceAfter: 2, margin: 0, isTextBox: true, objectName: "Result take-aways" });
  s.addNotes("(~55 s) Top-1 on the 258 test clips, mean of 5 seeds, same Stage 3 recipe and same seeded damage for every extractor. RTMW is the strongest extractor: 53.8 clean and 43.9 on the degraded average, against 49.5 and 36.6 for our Stage 1 Frame-only. Our Proposed pipeline, Stage 1 plus the refiner trained on degraded frames, reaches 42.2 on the degraded average, a gain of 5.6 points over Frame-only with a 95 percent bootstrap interval of 3.9 to 7.4. Against RTMW it is not distinguishable on the average (interval minus 1.0 to plus 4.4 for RTMW minus Proposed), it is ahead under severe missing frames (29.5 vs 23.7) and behind on clean clips (48.8 vs 53.8). Note this compares a pipeline with a refiner to an extractor without one; the like-for-like extractor comparison is Frame-only vs MediaPipe vs RTMW. MediaPipe is the weakest and collapses under severe blur. The raw-frame CNN is below the keypoint models. Full table in the backup slides.");
}

// ===== Live demo (3 minutes, outside the 9-minute slide budget) =====
function demoSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Live demo", { placeholder: "title" });
  const steps = [
    ["Annotated video", "Upload a WLASL test video; Stage 1 draws the 73 keypoints and we play it back."],
    ["Live keypoints", "Stage 1 on the webcam in real time."],
    ["Clean word", "Stages 1 → 2 → 3 on a clean clip: predicted word, top-5."],
    ["Damaged word", "The same clip with occlusion, blur or missing frames, models side by side."],
  ];
  steps.forEach(([head, text], i) => {
    const x = 0.5 + i * 2.3;
    card(s, x, 1.45, 2.1, 2.3, i === 3 ? C.accent2 : C.background2, `Demo step ${i + 1}`);
    badge(s, x + 0.2, 1.65, i + 1, C.accent1, C.background1, `Demo step ${i + 1} badge`);
    s.addText([{ text: head, options: { bold: true, fontSize: 18, breakLine: true } }, { text, options: { fontSize: 14 } }],
      { x: x + 0.18, y: 2.25, w: 1.74, h: 1.4, color: C.text1, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true, objectName: `Demo step ${i + 1} text` });
  });
  note(s, "Streamlit app in the repository (keypoint_explorer.py): Image & Video, Live Camera and Word Recognition tabs.", 4.0, "Demo note");
  s.addNotes("(3 min, live, Timothy) Streamlit app (keypoint_explorer.py). 1) Image & Video tab: upload a WLASL test video, run Stage 1 and play back the annotated version. 2) Live Camera tab: live keypoint extraction on the webcam. 3) Word Recognition tab: classify a clean clip (Stages 1-3, top-5). 4) Same clip with damage (e.g. severe missing frames), models side by side. About 45 s each. Then hand back to Siva for the takeaways.");
}

// ===== Team contributions (end of talk; each member says their own line) =====
const CONTRIB = [
  ["Sharan", "Stage 1 keypoint model and Stage 3 classifier; degradation and evaluation code; WLASL hand labels; NPU port."],
  ["Rohil", "Baseline comparisons (MediaPipe, RTMW, raw-frame CNN), five-seed robustness runs and bootstrap intervals, refined-keypoint PCK/NME, slides and report."],
  ["Prajeet", "Data preparation: WLASL100 subset selection and video collection, 16-frame sampling, COCO-WholeBody annotation exploration."],
  ["Siva", "Stage 2 temporal refiner: the Transformer over a 5-frame window, trained on synthetic noise (+Temporal) and on really degraded frames (Proposed)."],
  ["Timothy", "Streamlit demo app: keypoint explorer, Stage 1 integration, word recognition tab with damage options, live webcam prediction."],
];
function contributionsSlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Team contributions", { placeholder: "title" });
  CONTRIB.forEach(([name, text], i) => {
    const y = 1.25 + i * 0.74;
    const todo = text.startsWith("[");
    card(s, 0.5, y, 9, 0.64, todo ? C.accent2 : C.background2, `Contribution ${name}`);
    s.addText(name, { x: 0.7, y, w: 1.4, h: 0.64, fontSize: 16, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true, objectName: `Contribution ${name} name` });
    s.addText(text, { x: 2.1, y, w: 7.25, h: 0.64, fontSize: 13, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: `Contribution ${name} text` });
  });
  s.addNotes("(Shown, not spoken.) After Siva says \"Here's our contributions\", leave this slide up and go to questions. Each member should know their own line in case they are asked.");
}

// ===== Takeaways and limits =====
function finalTakeawaySlide() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Takeaways and limits", { placeholder: "title" });
  card(s, 0.5, 1.3, 5.5, 3.7, C.background2, "Takeaways card");
  s.addText("What we found", { x: 0.75, y: 1.4, w: 5, h: 0.4, fontSize: 20, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Takeaways heading" });
  const pts = [
    ["A learned extractor is competitive: ", "Stage 1 reaches 95.2% PCK@0.1 on COCO; RTMW (more data) reaches 96.5%."],
    ["Keypoint accuracy tracks sign accuracy: ", "same order, RTMW > Stage 1 > MediaPipe."],
    ["The refiner repairs missing frames: ", `NME ${refAvg(REF_S1, "nme").toFixed(3)} → ${refAvg("+Temporal & robust training", "nme").toFixed(3)} on the degraded average (refiners trained on a 680-clip subset). Training on real degradations is what matters.`],
    ["Open question: ", "its top-1 gains under blur and occlusion are not explained by point positions."],
  ];
  s.addText(pts.flatMap(([a, b], i) => [{ text: a, options: { bold: true } }, { text: b, options: { breakLine: i < pts.length - 1 } }]),
    { x: 0.75, y: 1.9, w: 5.0, h: 3.0, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: "Takeaways list" });
  card(s, 6.2, 1.3, 3.3, 3.7, C.text2, "Limits card");
  s.addText("Limits", { x: 6.45, y: 1.4, w: 2.8, h: 0.4, fontSize: 20, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "Limits heading" });
  s.addText([
    { text: "One trained Stage 1; seeds vary Stages 2-3.", options: { breakLine: true } },
    { text: "258 test clips; signers overlap across splits.", options: { breakLine: true } },
    { text: "A tuned classifier lifts every extractor (Frame-only 49.5 → 59.6 clean); the refiner pipeline was not tuned.", options: { breakLine: true } },
    { text: "RTMW stands in for OpenPose.", options: {} },
  ], { x: 6.45, y: 1.9, w: 2.85, h: 3.0, fontSize: 13, color: C.background1, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: "Limits list" });
  s.addNotes("(~50 s) Summary. One: a learned keypoint extractor is competitive, 95.2 percent PCK at 0.1 on COCO val against 96.5 for RTMW, which was trained on more data. Two: keypoint accuracy and sign accuracy rank the extractors the same way. Three: the refiner trained on really degraded frames repairs missing-frame damage, average NME 0.215 to 0.101 (refiners trained on a 680-clip subset), while a refiner trained on synthetic noise does nothing. Four: its top-1 gains under blur and occlusion are not explained by better keypoint positions on the labeled frame; that is an open question. Limits: a single trained Stage 1, a small test set, signers overlapping across the official splits. We also tuned the classifier on validation data (hidden size, dropout, learning rate): every extractor improves a lot, for example Frame-only 49.5 to 59.6 on clean clips and RTMW 53.8 to 62.2, and the order stays the same; the refiner pipeline was not tuned, so the claim is that the refiner helps Stage 1 under the same untuned recipe, not that it beats a tuned RTMW. RTMW stands in for OpenPose. Then hand over to the team contributions slide.");
}

// ======================= BACKUP: results with all extractors =======================
function backupAllTable() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: top-1 with all extractors", { placeholder: "title" });
  const cfgs = ["Frame-only", "+Interpolation", "+Temporal", PROPOSED, "Raw-frame CNN", "MediaPipe", "RTMW"];
  const heads = ["Frame-only", "+ Interp.", "+ Temporal", "Proposed", "Raw-frame", "MediaPipe", "RTMW"];
  const thh = (t, hot) => ({ text: t, options: { bold: true, fontSize: 11, align: "center", valign: "middle", color: hot ? C.text1 : C.background1, fill: { color: hot ? C.accent2 : C.text2 } } });
  const rows = [["Clean", "clean"], ["Occlusion, severe", "occlusion_severe"], ["Blur, severe", "blur_severe"], ["Missing, moderate", "missing_moderate"], ["Missing, severe", "missing_severe"], ["Average, 9 degraded", "avg_9_degraded"]];
  const body = rows.map(([label, cond]) => {
    const best = Math.max(...cfgs.map((c) => g(cond, c).mean));
    return [{ text: label, options: { bold: true, fontSize: 11, color: C.text1 } }, ...cfgs.map((c, i) => ({ text: fmt(g(cond, c)), options: { fontSize: 11, align: "center", color: C.text1, bold: g(cond, c).mean === best, fill: { color: i === 3 ? "FDF0DA" : C.background1 } } }))];
  });
  s.addTable([[thh(""), ...heads.map((h, i) => thh(h, i === 3))], ...body], { x: 0.5, y: 1.3, w: 9, colW: [1.85, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.03], rowH: 0.46, valign: "middle", border: { type: "solid", pt: 0.75, color: "D3DCDD" }, margin: [0, 0.05, 0, 0.05], objectName: "All extractors table" });
  note(s, "Top-1 (%), mean ± std over 5 seeds, 258 test clips; best per row in bold. Untuned Stage 3 for every extractor. Full tables: report/results/baselines/.", 4.7, "Table note");
  s.addNotes("The MediaPipe and RTMW columns use their keypoints mapped onto our 73-point layout, with the same Stage 3 recipe and the same seeded damage. Paired bootstrap intervals are in report/results/baselines/bootstrap_ci.md.");
}

function backupTuned() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: tuning the classifier", { placeholder: "title" });
  const hh = (t) => th(t, { fontSize: 12, align: "center" });
  const d = (t, o = {}) => td(t, { fontSize: 13, align: "center", ...o });
  s.addTable([
    [hh(""), hh("Clean, untuned"), hh("Clean, tuned"), hh("Degraded avg, untuned"), hh("Degraded avg, tuned")],
    [d("Stage 1 Frame-only", { align: "left", bold: true }), d("49.5 ± 1.3"), d("59.6 ± 1.7"), d("36.6 ± 1.3"), d("44.1 ± 1.9")],
    [d("RTMW", { align: "left", bold: true }), d("53.8 ± 2.1"), d("62.2 ± 1.3"), d("43.9 ± 1.8"), d("49.2 ± 0.6")],
    [d("MediaPipe", { align: "left", bold: true }), d("37.0 ± 3.1"), d("51.6 ± 1.3"), d("23.6 ± 0.7"), d("32.0 ± 1.7")],
  ], { x: 0.5, y: 1.3, w: 9, colW: [2.2, 1.7, 1.7, 1.9, 1.5], rowH: [0.55, 0.5, 0.5, 0.5], border: { type: "solid", pt: 0.75, color: "D3DCDD" }, valign: "middle", margin: [0, 0.1, 0, 0.1], objectName: "Tuning table" });
  s.addText([
    { text: "Chosen on validation only: ", options: { bold: true } }, { text: "hidden {128, 256}, dropout {0.3, 0.5}, learning rate {1e-3, 3e-4}; 3e-4 won for all three.", options: { breakLine: true } },
    { text: "The order does not change: ", options: { bold: true } }, { text: "RTMW > Stage 1 > MediaPipe, clean and degraded.", options: { breakLine: true } },
    { text: "Not tuned: ", options: { bold: true } }, { text: "the refiner pipeline, so Proposed is not compared with a tuned RTMW. Tuned models gain little on severe missing frames (Frame-only 14.7, RTMW 18.1 vs Proposed 29.5 untuned).", options: {} },
  ], { x: 0.5, y: 3.55, w: 9, h: 1.5, fontSize: 13, color: C.text1, valign: "top", paraSpaceAfter: 6, margin: 0, isTextBox: true, objectName: "Tuning notes" });
  s.addNotes("Top-1 (%), mean ± std over 5 seeds. Source: report/baseline_comparison.md section 4 and report/results/baselines/tuning/. The best setting sits at the edge of the grid, so a wider search could improve all three; the 338-clip validation split cannot separate settings a point or two apart.");
}

// ======================= BACKUP SLIDES =======================

function backupLimits() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: limitations", { placeholder: "title" });
  const items = [
    ["One Stage 1 model", "Seeds vary Stages 2-3 and the raw-frame CNN only."],
    ["Small test set", "258 clips, so one clip is about 0.4 points."],
    ["Signers overlap", "98% of test clips come from signers also seen in train."],
    ["Synthetic damage", "Grey squares, linear blur and black frames."],
    ["Pretrained backbone", "ResNet-50 starts from ImageNet, like the baseline."],
    ["One dataset", "WLASL100 only; no signer-independent split."],
  ];
  items.forEach(([head, rest], i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.5 + col * 3.05, y = 1.3 + row * 1.9;
    card(s, x, y, 2.9, 1.75, C.background2, `Limit ${i + 1}`);
    badge(s, x + 0.15, y + 0.14, i + 1, C.accent1, C.background1, `Limit ${i + 1} badge`);
    s.addText(head, { x: x + 0.7, y: y + 0.14, w: 2.1, h: 0.44, fontSize: 16, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Limit ${i + 1} head` });
    s.addText(rest, { x: x + 0.15, y: y + 0.72, w: 2.6, h: 0.95, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `Limit ${i + 1} text` });
  });
  s.addNotes("We used the official WLASL splits so results compare with the literature. A signer-disjoint split is harder and would be a follow-up. The deconv keypoint head is trained from scratch; the backbone is ImageNet-initialised.");
}

function backupConfusion() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: where errors land", { placeholder: "title" });
  s.addImage({ path: path.join(ROOT, "report/results/confusion_matrix_proposed.png"), x: 0.5, y: 1.25, w: 4.4, h: 3.85, altText: "Confusion matrix of the Proposed model on the clean test split: a clear diagonal with scattered single-clip errors" });
  [["50.0%", "top-1, Proposed seed 0, 258 clean test clips"], ["17 / 19", "words always right / never right (2+ test clips)"], ["Spread out", "no single class dominates the errors"]].forEach(([big, small], i) => {
    const y = 1.3 + i * 1.0;
    card(s, 5.2, y, 4.3, 0.88, C.background2, `Err ${i + 1}`);
    s.addText(big, { x: 5.35, y: y + 0.04, w: 1.75, h: 0.8, fontSize: 24, bold: true, color: C.text2, margin: 0, valign: "middle", isTextBox: true, objectName: `Err ${i + 1} value` });
    s.addText(small, { x: 7.1, y: y + 0.04, w: 2.3, h: 0.8, fontSize: 13, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `Err ${i + 1} label` });
  });
  s.addText("Common slips: candy → hearing (3×), thanksgiving → tell, dance → study, computer → work (2× each). Only 2 to 4 test clips per word.",
    { x: 5.2, y: 4.35, w: 4.3, h: 0.75, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "Slips" });
  s.addNotes("Why only about 50%? 100 classes, roughly 14 training clips per class, keypoints only with no appearance, and a from-scratch head. This project measures robustness, not state-of-the-art accuracy.");
}

function backupStage1() {
  const s = pres.addSlide({ masterName: "LIGHT", ...SEC });
  s.addText("Backup: Stage 1 by body group", { placeholder: "title" });
  s.addText("PCK@0.1 on COCO val (%)", { x: 0.5, y: 1.3, w: 5, h: 0.3, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Chart title" });
  s.addChart(pres.charts.BAR, [{ name: "PCK@0.1", labels: ["Upper body", "Mouth", "Left hand", "Right hand"], values: [95.1, 99.2, 93.6, 93.3] }], {
    x: 0.5, y: 1.6, w: 9, h: 3.2, barDir: "col", chartColors: [H.accent1], showLegend: false, showTitle: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, catAxisLabelColor: H.dk1, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 105,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, barGapWidthPct: 80,
  });
  note(s, "ResNet-50 (ImageNet init) + 3 deconv layers, 73 heatmaps, 140 epochs, 256×192 input. PCK@0.05 90.4%, NME 0.030.", 4.85, "Stage 1 note");
  s.addNotes("On our hand-labeled WLASL frames (90 of 100 scored, error as a fraction of shoulder width) PCK@0.2 is 97.6% and PCK@0.1 is 71.7%.");
}


titleSlide(); domainSlide(); datasetsSlide(); metricsSlide(); archSlide(); pipelineSlide(); stressSlide(); keypointAccSlide(); refinedSlide(); finalResultsSlide(); demoSlide(); finalTakeawaySlide(); contributionsSlide();
backupAllTable(); backupTuned(); backupLimits(); backupConfusion(); backupStage1(); existingSlide();

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (applyTheme) await applyTheme(OUT, THEME);
  else console.warn("apply_theme.js not found (set PPTX_SKILL_DIR): wrote the deck without the theme file applied");
  console.log("wrote", OUT, "| raw-frame seeds:", rawN);
})();
