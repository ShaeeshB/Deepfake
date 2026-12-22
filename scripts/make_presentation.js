// Builds docs/Final_Presentation.pptx (the submission deck, AI-generated video only). Numbers come from README §6 and runs/
// (FF++ as a real source: runs/system2_eval_ffpp*.json). Needs: npm install pptxgenjs react-icons react react-dom sharp
//   NODE_PATH=<dir with node_modules> APPLY_THEME=<pptx skill>/scripts/apply_theme.js node scripts/make_presentation.js
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require(process.env.APPLY_THEME);

const OUT = process.argv[2] || "docs/Final_Presentation.pptx";
const THEME = {
  name: "Forensic Signal", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "161A22", lt1: "FFFFFF", dk2: "1F2A44", lt2: "EEF1F5", accent1: "E4572E", accent2: "17A398", accent3: "F2A541",
            accent4: "5B6C8F", accent5: "8A94A6", accent6: "2E86AB", hlink: "2E86AB", folHlink: "5B6C8F" },
};
const H = THEME.colors;                     // hex, for hex-only chart options
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                // 13.333 x 7.5 in
pres.title = "Agentic Detection of Fully AI-Generated Video";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, M = 0.6, CW = W - 2 * M;

async function icon(Comp, color = "FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: CW, h: 1.8, fontSize: 44, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 3.95, w: CW, h: 0.8, fontSize: 20, color: C.background2, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: M, y: 6.3, w: CW, h: 0.5, fontSize: 14, color: C.accent5 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  margin: [0.6, 0.6, 0.8, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontSize: 32, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Agentic Detection of Fully AI-Generated Video", options: { x: M, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.55, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontSize: 32, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.55, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------- helpers ----------
let n = 0;
const name = (s) => `${s}_${++n}`;
function card(s, x, y, w, h, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { type: "none" }, rectRadius: 0.12, objectName: name("card") });
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top" }, o, { objectName: name("text") })); }
async function iconDot(s, Comp, x, y, d = 0.6, fill = C.accent2) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name("dot") });
  const p = d * 0.25;
  s.addImage({ data: await icon(Comp), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: "", objectName: name("icon") });
}
function stat(s, x, y, w, big, label, color, labelColor = C.text1, sub = null, subColor = C.accent4, size = 48) {
  text(s, big, { x, y, w, h: 0.95, fontSize: size, bold: true, color, fontFace: THEME.headFontFace, valign: "bottom" });
  text(s, label, { x, y: y + 1.0, w, h: 0.75, fontSize: 15, bold: true, color: labelColor });
  if (sub) text(s, sub, { x, y: y + 1.65, w, h: 0.9, fontSize: 12, color: subColor });
}
const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: Object.assign({ bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 }, o) }));
const chartBase = () => ({
  catAxisLabelColor: H.accent4, valAxisLabelColor: H.accent4, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: "DDE2EA", size: 0.75 }, catGridLine: { style: "none" },
  showValue: true, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFormatCode: "0.0",
  showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H.dk2, legendFontFace: "+mn-lt", legendFontSize: 12,
  catAxisLineShow: false, valAxisLineShow: false,
});
const sections = {};
function slide(master, section) {
  if (!sections[section]) { pres.addSection({ title: section }); sections[section] = 1; }
  return pres.addSlide({ masterName: master, sectionTitle: section });
}

(async () => {
  // 1 title
  let s = slide("TITLE_DARK", "Introduction");
  s.addText([{ text: "Agentic Detection of", options: { breakLine: true } }, { text: "Fully AI-Generated Video" }], { placeholder: "title" });
  s.addText("Forensic tools, calibrated fusion and local LLMs on one 6 GB GPU", { placeholder: "subtitle" });
  s.addText("Final presentation  ·  8 December 2026  ·  Authors: TBD", { placeholder: "meta" });
  s.addNotes("Our project: a system that decides whether a video was entirely produced by a generative model such as Sora, Veo or Kling. It runs fully locally on one 6 GB GPU. I will cover the problem, the system and the results.");

  // 2 problem
  s = slide("CONTENT", "Introduction");
  s.addText("Was this whole video generated by a model?", { placeholder: "title" });
  card(s, M, 1.45, 5.6, 5.2);
  text(s, "Task definition", { x: M + 0.35, y: 1.7, w: 5, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
  text(s, [
    { text: "Fake: ", options: { bold: true, color: C.accent1 } }, { text: "every frame produced by a video generator (Sora 2, Veo 3, Kling, Wan 2, …)", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Real: ", options: { bold: true, color: C.accent2 } }, { text: "camera-captured footage", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Unit: ", options: { bold: true } }, { text: "one verdict per video, with a cited evidence report", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Target: ", options: { bold: true } }, { text: "92 % balanced accuracy on generators never seen in training" },
  ], { x: M + 0.35, y: 2.3, w: 4.9, h: 4.1, fontSize: 16 });
  const why = [
    [fa.FaWandMagicSparkles, "New generators every month", "The detector must catch models it never trained on."],
    [fa.FaFileVideo, "Shortcuts are everywhere", "File metadata alone separates real from fake perfectly (AUC 1.000)."],
    [fa.FaCamera, "Real footage is diverse", "Stock, phone, dashcam and kitchen video all look different."],
  ];
  for (let i = 0; i < why.length; i++) {
    const y = 1.55 + i * 1.7;
    await iconDot(s, why[i][0], 6.75, y, 0.75, [C.accent1, C.accent3, C.accent2][i]);
    text(s, why[i][1], { x: 7.75, y, w: 5.0, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    text(s, why[i][2], { x: 7.75, y: y + 0.5, w: 5.0, h: 0.8, fontSize: 15, color: C.accent4 });
  }
  s.addNotes("The positive class is fully generated video, not edited video. Three things make it hard: generators change faster than datasets, so we must generalise to unseen generators; real and fake collections differ in trivial ways like frame rate and codec, which a model will happily learn instead of the real signal; and real footage itself is very diverse. Our target was 92 percent balanced accuracy on unseen generators.");

  // 3 results at a glance
  s = slide("CONTENT_DARK", "Introduction");
  s.addText("Results at a glance", { placeholder: "title" });
  const st = [
    ["96.5 %", "16 unseen generators", "Leave-one-generator-out balanced accuracy, 3 seeds (AUC 0.996)", C.accent2],
    ["87–100 %", "External fakes caught", "GenVidBench: Kling, Sora, Mora, ModelScope, never trained on", C.accent2],
    ["≥ 0.985", "AUC under 11 everyday edits", "Re-encoding (H.264, VP9, AV1, HEVC), resize, crop, blur, noise, colour", C.accent3],
    ["6.6 %", "Real-clip false alarms", "Down from 34.6 % on 8 new real sources after adding real-video diversity", C.accent3],
  ];
  st.forEach(([b, l, sub, col], i) => stat(s, M + i * 3.1, 2.4, 2.85, b, l, col, C.background1, sub, C.background2, 40));
  text(s, "The 92 % target on unseen generators is met: 96.5 % balanced accuracy.", { x: M, y: 5.5, w: CW, h: 0.8, fontSize: 18, italic: true, color: C.background2 });
  s.addNotes("Four numbers summarise the system. Held out one generator at a time, it reaches 96.5 percent balanced accuracy, above our 92 percent target. Fakes from a separate benchmark built by other authors are caught at 87 to 100 percent. The detector keeps an AUC of at least 0.985 under eleven everyday edits such as re-encoding and resizing. And adding diverse real footage cut false alarms on new real sources from 34.6 to 6.6 percent.");

  // 4 architecture
  s = slide("CONTENT", "System");
  s.addText("Tools decide; the LLM plans and explains", { placeholder: "title" });
  const flow = [
    ["Video", "any file"],
    ["Normalise", "16 frames · 8 fps · 256 px · JPEG"],
    ["Agent", "LangGraph; scripted or LLM policy"],
    ["7 forensic tools", "frozen CLIP probes, temporal heads, flow, FFT"],
    ["Fusion", "calibrated logistic regression"],
    ["Verdict + report", "Qwen3-4B, cited claims only"],
  ];
  const bw = 1.78, gap = (CW - 6 * bw) / 5;
  flow.forEach(([t, d], i) => {
    const x = M + i * (bw + gap), dark = i === 4;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: bw, h: 1.7, fill: { color: dark ? C.accent2 : C.text2 }, line: { type: "none" }, rectRadius: 0.12, objectName: name("flow") });
    text(s, t, { x: x + 0.12, y: 1.75, w: bw - 0.24, h: 0.6, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, d, { x: x + 0.12, y: 2.4, w: bw - 0.24, h: 0.8, fontSize: 12, color: C.background2, align: "center" });
    if (i < 5) s.addShape(pres.shapes.LINE, { x: x + bw + 0.04, y: 2.45, w: gap - 0.08, h: 0, line: { color: C.accent5, width: 2, endArrowType: "triangle" }, objectName: name("arrow") });
  });
  const prin = [
    [fa.FaScaleBalanced, "Probability = fusion output", "Never the LLM. Fusion is fitted on scores of generators held out from the tools."],
    [fa.FaQuoteLeft, "Every claim cites a tool", "A guardrail removes claims whose numbers or wording do not match the cited evidence."],
    [fa.FaMicrochip, "Fully local, fast", "One 6 GB GPU. About 1.7 s to analyse a clip; 6–9 s with the written report."],
  ];
  for (let i = 0; i < prin.length; i++) {
    const x = M + i * 4.1;
    card(s, x, 3.85, 3.85, 2.75);
    await iconDot(s, prin[i][0], x + 0.3, 4.1, 0.6, [C.accent2, C.accent4, C.accent3][i]);
    text(s, prin[i][1], { x: x + 1.05, y: 4.15, w: 2.6, h: 0.55, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, prin[i][2], { x: x + 0.3, y: 4.9, w: 3.3, h: 1.5, fontSize: 14, color: C.text1 });
  }
  s.addNotes("Every clip is normalised the same way, which removes codec, frame-rate and resolution cues. The agent decides which evidence to gather; seven forensic tools, mostly light heads on frozen CLIP ViT-L/14 features, each return a score with evidence. A logistic-regression fusion gives the probability, and that probability is the verdict. The local LLM only plans and writes the report, and every claim must cite a tool output. Analysis takes about 1.7 seconds per clip; a report about 6 to 9 seconds.");

  // 5 shortcut control
  s = slide("CONTENT", "System");
  s.addText("Shortcut control: every clip is normalised", { placeholder: "title" });
  card(s, M, 1.45, 5.9, 3.9, C.background2);
  stat(s, M + 0.4, 1.6, 5.1, "1.000", "AUC from file metadata alone", C.accent1, C.text2, "Frame rate, size, bitrate and codec separate the classes perfectly, so a detector on raw files could learn the container instead of the content. We remove that cue.");
  card(s, M + 6.2, 1.45, 5.9, 3.9, C.background2);
  text(s, "Normalisation, at training and at run time", { x: M + 6.6, y: 1.7, w: 5.1, h: 0.5, fontSize: 16, bold: true, color: C.text2 });
  text(s, bullets(["16 frames at a fixed 8 fps", "Centre square crop", "Area-resize to 256 px", "Common JPEG round trip", "Audio excluded: its presence identifies the collection, not the generator"]), { x: M + 6.6, y: 2.3, w: 5.1, h: 2.9, fontSize: 15 });
  text(s, "The deployed system sees exactly what it was trained on, so its accuracy reflects generation artefacts, not file formats.", { x: M, y: 5.75, w: CW, h: 0.8, fontSize: 18, italic: true, color: C.text2 });
  s.addNotes("This was the first lesson. A classifier on file metadata alone gets a perfect AUC, which tells you nothing about generation. So every clip, real or fake, in training and at run time, goes through the same normalisation. Audio was excluded for the same reason: every real clip in one collection has audio and no fake does, while in another collection the opposite holds.");

  // 6 data and protocol
  s = slide("CONTENT", "System");
  s.addText("Data: 20,961 clips, 17 generators, 9 real sources", { placeholder: "title" });
  const rows = [
    ["Source", "Clips", "Role"],
    ["GenVideo (10 generators + real)", "12,015", "train / val / test"],
    ["Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo", "2,733", "unseen-generator fakes"],
    ["8 new real sources: Pexels, Mixkit, HMDB51, SSv2, EPIC, Charades, dashcam, DAVIS", "4,393", "half train, half never trained"],
    ["GenVidBench (Sora, Kling, Mora, ModelScope)", "1,820", "external fakes"],
  ];
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: c, options: i === 0 ? { bold: true, color: C.background1, fill: { color: C.text2 } } : { color: C.text1, fill: { color: i % 2 ? C.background2 : C.background1 } } }))),
    { x: M, y: 1.45, w: 7.6, colW: [4.4, 1.1, 2.1], fontSize: 13, valign: "middle", rowH: 0.75, border: { type: "none" }, margin: [4, 8, 4, 8], objectName: name("table") });
  text(s, "Evaluation protocols", { x: 8.7, y: 1.45, w: 4.0, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
  const prot = [
    ["Leave-one-generator-out", "16 folds, 3 seeds"],
    ["External fakes", "GenVidBench, never trained on"],
    ["New real sources", "real footage from 8 new collections"],
    ["Everyday processing", "11 edits, 5 never seen in training"],
  ];
  for (let i = 0; i < prot.length; i++) {
    const y = 2.1 + i * 1.12;
    await iconDot(s, fa.FaCheck, 8.7, y + 0.05, 0.45, C.accent2);
    text(s, prot[i][0], { x: 9.35, y, w: 3.4, h: 0.4, fontSize: 15, bold: true });
    text(s, prot[i][1], { x: 9.35, y: y + 0.42, w: 3.4, h: 0.45, fontSize: 13, color: C.accent4 });
  }
  s.addNotes("GenVideo gives ten older generators plus real clips; five modern generators are used only as unseen fakes. Because GenVideo's real clips come from one collection, we added eight very different real sources, each split in half: one half for training, the other half never trained on. GenVidBench, built by other authors, gives external fakes. The threshold is 0.5 everywhere and nothing is tuned on held-out data.");

  // 7 LOGO
  s = slide("CONTENT", "Results");
  s.addText("14 of 16 unseen generators: 97–99 %", { placeholder: "title" });
  const gens = [["Veo 3", 99.3], ["VideoCrafter", 99.2], ["SVD", 99.1], ["st2v", 99.1], ["ModelScope", 99.1], ["DynamicCrafter", 99.1], ["SEINE", 99.0], ["ZeroScope", 98.9], ["Wan 2", 98.8], ["Pika", 98.2], ["OpenSora", 98.2], ["Kling", 97.8], ["Sora 2", 97.7], ["HunyuanVideo", 96.9]];
  s.addChart(pres.charts.BAR, [{ name: "Balanced accuracy", labels: gens.map((g) => g[0]), values: gens.map((g) => g[1]) }],
    Object.assign(chartBase(), { x: M, y: 1.35, w: 8.2, h: 5.5, barDir: "bar", catAxisOrientation: "maxMin", valAxisMinVal: 90, valAxisMaxVal: 100, valAxisMajorUnit: 2,
      chartColors: [H.accent2], showLegend: false, barGapWidthPct: 40, catAxisLabelFontSize: 11, dataLabelPosition: "outEnd",
      title: "Held out one at a time, balanced accuracy (%), mean of 3 seeds", objectName: name("chart") }));
  card(s, 9.2, 1.45, 3.55, 5.2);
  stat(s, 9.5, 1.6, 3.0, "96.5 %", "mean over all 16 unseen generators", C.accent2, C.text2);
  text(s, "AUC 0.996. Seeds agree within about 0.1 point. Includes the newest commercial models: Sora 2, Veo 3, Kling, Wan 2.", { x: 9.5, y: 3.4, w: 3.0, h: 3.0, fontSize: 14, color: C.text1 });
  s.addNotes("Each generator is removed from training in turn and tested on it, so every number here is on a generator the model never saw. Fourteen of sixteen reach 97 to 99 percent, including Sora 2, Veo 3, Kling and Wan 2; the mean over all sixteen is 96.5 percent, AUC 0.996, and the spread across seeds is about 0.1 point.");

  // 8 external fakes
  s = slide("CONTENT", "Results");
  s.addText("Fakes from another benchmark transfer", { placeholder: "title" });
  const rec = [["ModelScope*", 99.8], ["Mora", 98.4], ["Sora (2024)", 90.2], ["Kling", 86.5]];
  s.addChart(pres.charts.BAR, [{ name: "Fake recall", labels: rec.map((r) => r[0]), values: rec.map((r) => r[1]) }],
    Object.assign(chartBase(), { x: M, y: 1.35, w: 8.2, h: 5.2, barDir: "col", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      chartColors: [H.accent6], showLegend: false, barGapWidthPct: 60, dataLabelPosition: "outEnd", dataLabelFontSize: 14,
      title: "GenVidBench fakes caught (%)", objectName: name("chart") }));
  text(s, "* these clips were never trained on; ModelScope's other half was", { x: M, y: 6.55, w: 8.2, h: 0.3, fontSize: 11, color: C.accent4 });
  card(s, 9.2, 1.45, 3.55, 5.2);
  await iconDot(s, fa.FaGlobe, 9.5, 1.7, 0.6, C.accent6);
  text(s, "Built by other authors", { x: 9.5, y: 2.5, w: 3.0, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  text(s, "1,820 clips from a separate benchmark, collected and encoded independently of our data. None were used in training or tuning.", { x: 9.5, y: 2.95, w: 3.0, h: 1.8, fontSize: 14 });
  text(s, "The detector learned generation, not our dataset.", { x: 9.5, y: 4.9, w: 3.0, h: 1.4, fontSize: 15, bold: true, color: C.accent6 });
  s.addNotes("GenVidBench is a benchmark built by other authors. Its fakes were collected and encoded independently of ours, and we never trained on them. Our detector catches 87 to 100 percent of them, so it has learned what generated video looks like, not the quirks of our own dataset.");

  // 9 real-video false alarms
  s = slide("CONTENT", "Results");
  s.addText("Diverse real footage cuts false alarms", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Before", labels: ["8 new real sources", "FF++ news footage"], values: [34.6, 24.9] },
    { name: "After adding that kind of footage", labels: ["8 new real sources", "FF++ news footage"], values: [6.6, 0.4] },
  ], Object.assign(chartBase(), { x: M, y: 1.35, w: 7.4, h: 5.3, barDir: "col", barGrouping: "clustered", valAxisMinVal: 0, valAxisMaxVal: 40, valAxisMajorUnit: 10,
    chartColors: [H.accent5, H.accent2], showLegend: true, legendPos: "b", barGapWidthPct: 60, dataLabelPosition: "outEnd", dataLabelFontSize: 14,
    title: "Real clips wrongly flagged as generated (%)", objectName: name("chart") }));
  card(s, 8.4, 1.45, 4.35, 5.2);
  await iconDot(s, fa.FaCamera, 8.7, 1.7, 0.6, C.accent2);
  text(s, "What we did", { x: 8.7, y: 2.5, w: 3.8, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  text(s, "Added eight very different real collections (stock, phone, dashcam, kitchen, actions, …), half of each for training. In a three-seed experiment, FaceForensics++ news and interview footage was added the same way.", { x: 8.7, y: 2.95, w: 3.8, h: 2.2, fontSize: 14 });
  text(s, "False alarms are fixed by data, quickly and predictably.", { x: 8.7, y: 5.3, w: 3.8, h: 1.1, fontSize: 15, bold: true, color: C.accent2 });
  s.addNotes("A detector trained on one real collection learns what that collection looks like. Adding eight very different real sources cut false alarms on held-out real clips from 34.6 to 6.6 percent. We confirmed the same effect in a three-seed experiment with FaceForensics++ news footage: 24.9 percent before, 0.4 percent after. So when the system meets a new kind of real footage, the fix is known and cheap.");

  // 10 calibration
  s = slide("CONTENT", "Results");
  s.addText("Twenty known-real clips tame a new domain", { placeholder: "title" });
  const cs = ["Mixkit", "Pexels", "SSv2"];
  s.addChart(pres.charts.BAR, [
    { name: "Default threshold (0.5)", labels: cs, values: [56.5, 53.1, 16.0] },
    { name: "Calibrated with 20 real clips", labels: cs, values: [4.4, 4.7, 4.2] },
  ], Object.assign(chartBase(), { x: M, y: 1.35, w: 7.4, h: 5.0, barDir: "col", barGrouping: "clustered", valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 10,
    chartColors: [H.accent5, H.accent2], showLegend: true, legendPos: "b", barGapWidthPct: 60, dataLabelPosition: "outEnd", dataLabelFontSize: 13,
    title: "False alarms on a real source never seen in training (%)", objectName: name("chart") }));
  text(s, "Split-conformal threshold at α = 0.05; mean of 200 random draws per source", { x: M, y: 6.4, w: 7.4, h: 0.3, fontSize: 11, color: C.accent4 });
  card(s, 8.4, 1.45, 4.35, 5.2);
  await iconDot(s, fa.FaSliders, 8.7, 1.7, 0.6, C.accent2);
  text(s, "Per-domain calibration", { x: 8.7, y: 2.5, w: 3.8, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  text(s, "Give the system about twenty known-real clips from the deployment domain. A conformal threshold then holds false alarms near the chosen 5 %.", { x: 8.7, y: 2.95, w: 3.8, h: 1.9, fontSize: 14 });
  text(s, "About 5 % on every source we tried, with no retraining.", { x: 8.7, y: 5.0, w: 3.8, h: 1.3, fontSize: 15, bold: true, color: C.accent2 });
  s.addNotes("If you know your deployment domain, you can give the system about twenty known-real clips from it. A split-conformal threshold then brings false alarms to about 5 percent on new clips of that domain, for every source we tried, with no retraining. Here are three sources the model never trained on.");

  // 11 robustness
  s = slide("CONTENT", "Results");
  s.addText("Robust to everyday video processing", { placeholder: "title" });
  const rb = [["clean", 0.989], ["H.264 CRF 28", 0.988], ["H.264 CRF 35", 0.986], ["double compression", 0.988], ["VP9 CRF 45 *", 0.985], ["AV1 CRF 50 *", 0.993], ["HEVC CRF 32 *", 0.990],
    ["resize 0.5×", 0.991], ["crop 80 %", 0.985], ["Gaussian noise", 0.995], ["blur σ 1.5 *", 0.989], ["colour / gamma *", 0.989]];
  s.addChart(pres.charts.BAR, [{ name: "AUC", labels: rb.map((r) => r[0]), values: rb.map((r) => r[1]) }],
    Object.assign(chartBase(), { x: M, y: 1.35, w: 8.2, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", valAxisMinVal: 0.95, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.01,
      chartColors: [H.accent2], showLegend: false, barGapWidthPct: 40, catAxisLabelFontSize: 11, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00",
      title: "AUC after each edit (deployed model)", objectName: name("chart") }));
  text(s, "* not covered by any training augmentation. 160 held-out fakes, 160 reals", { x: M, y: 6.6, w: 8.2, h: 0.3, fontSize: 11, color: C.accent4 });
  card(s, 9.2, 1.45, 3.55, 5.2);
  stat(s, 9.5, 1.6, 3.0, "≥ 0.985", "AUC under every edit", C.accent2, C.text2);
  text(s, "Four codecs, double compression, resizing, cropping, blur, noise and colour shifts, including five edits the model never saw in training.", { x: 9.5, y: 3.4, w: 3.0, h: 3.0, fontSize: 14 });
  s.addNotes("Videos online are re-encoded, resized and filtered. We applied eleven such edits to held-out fakes and reals and ran the full pipeline. AUC stays at 0.985 or above under every one, including five that no training augmentation covered, such as VP9, AV1 and HEVC encoding.");

  // 12 reports
  s = slide("CONTENT", "Results");
  s.addText("Efficient agent, faithful explanations", { placeholder: "title" });
  const ag = [
    [fa.FaRobot, "Scripted agent", "40 % of tool calls", "Within 0.3 point of running every tool. Fusion beats the best single tool by 5.4 points.", C.accent4],
    [fa.FaFileLines, "Structured reports", "0 of 92 unfaithful", "The LLM selects findings, code writes the sentences, every claim cites a tool output.", C.accent2],
    [fa.FaMagnifyingGlass, "Retrieval", "precision@3 0.99", "BM25 retrieval adds forensic context to the report; it never changes the probability.", C.accent6],
  ];
  for (let i = 0; i < ag.length; i++) {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.85, 4.1);
    await iconDot(s, ag[i][0], x + 0.35, 1.75, 0.7, ag[i][4]);
    text(s, ag[i][1], { x: x + 0.35, y: 2.65, w: 3.2, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
    text(s, ag[i][2], { x: x + 0.35, y: 3.15, w: 3.2, h: 0.7, fontSize: 26, bold: true, color: ag[i][4], fontFace: THEME.headFontFace });
    text(s, ag[i][3], { x: x + 0.35, y: 4.0, w: 3.2, h: 1.4, fontSize: 14 });
  }
  text(s, "Every verdict comes with a readable report in which each claim can be traced to a forensic tool.", { x: M, y: 5.85, w: CW, h: 0.7, fontSize: 18, italic: true, color: C.text2 });
  s.addNotes("The agent gathers evidence efficiently: the scripted policy matches running every tool to within 0.3 point while making 40 percent of the calls, and fusing the tools beats the best single tool by 5.4 points. For explanations, the LLM selects findings and code renders the sentences, so on a fresh held-out sample none of 92 kept claims was unfaithful. Retrieval adds forensic context to the report with precision at three of 0.99, and never touches the probability.");

  // 13 conclusion
  s = slide("CONTENT_DARK", "Conclusion");
  s.addText("Conclusions and next steps", { placeholder: "title" });
  text(s, "What we showed", { x: M, y: 1.5, w: 5.8, h: 0.5, fontSize: 20, bold: true, color: C.accent3 });
  text(s, bullets([
    "Frozen CLIP features plus calibrated fusion generalise to unseen generators: 96.5 %, above the 92 % target.",
    "Fakes from an independent benchmark transfer: 87 to 100 % caught.",
    "Robust to everyday processing: AUC ≥ 0.985 under 11 edits.",
    "Every verdict is explained by a faithful, tool-cited report, fully local on one 6 GB GPU.",
  ], { color: C.background1 }), { x: M, y: 2.1, w: 5.8, h: 4.3, fontSize: 16, color: C.background1 });
  text(s, "Next steps", { x: 7.0, y: 1.5, w: 5.7, h: 0.5, fontSize: 20, bold: true, color: C.accent2 });
  text(s, bullets([
    "Add new generators as they are released.",
    "Broaden real footage further (stock, drone, colour-graded).",
    "Ship per-domain calibration as a setup step.",
    "Extend to longer videos and live streams.",
  ], { color: C.background1 }), { x: 7.0, y: 2.1, w: 5.7, h: 4.3, fontSize: 16, color: C.background1 });
  text(s, "Thank you. Questions?", { x: M, y: 6.0, w: CW, h: 0.7, fontSize: 26, bold: true, color: C.accent3, fontFace: THEME.headFontFace });
  s.addNotes("To conclude: frozen CLIP features with calibrated fusion generalise to generators the model has never seen, at 96.5 percent, above our target. Fakes from an independent benchmark transfer, the detector survives everyday processing, and every verdict comes with a faithful, cited report, all running locally. Thank you; I am happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
