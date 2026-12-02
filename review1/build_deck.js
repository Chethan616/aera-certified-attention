// Review I deck for the AERA project.  Run:  node build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(
  "C:/Users/cheth/.claude/skills/synced/26e2d335-65b7-44a5-b884-cd5916d3a67a_00ebe3e0-d07d-411a-b625-d984173c7ee1/pptx/scripts/apply_theme.js"));

const OUT = path.join(__dirname, "AERA_Review1.pptx");
const PROJECT_CODE = "27W18804UH02";
const TEAM = [
  { name: "M. Chethan Krishna", reg: "23BAI0093", email: "manikonda.chethan2023@vitstudent.ac.in" },
  { name: "R. Phanindra Sanjay", reg: "23BCE2262", email: "rokalla.phanindra2023@vitstudent.ac.in" },
  { name: "S. Gopi Adithya Vardhan Reddy", reg: "23BAI0122", email: "syagamreddy.gopi2023@vitstudent.ac.in" },
];
const RES = "D:/CAP/research/sanity/results";
const readJ = (f) => JSON.parse(fs.readFileSync(path.join(RES, f), "utf8").split(": NaN").join(": null"));
const T1 = readJ("T1_block_remainder.json");
const T2 = readJ("T2_certificate.json");
const T3 = readJ("T3_equal_budget.json");

const THEME = {
  name: "AERA Clinical Teal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A2F", lt1: "FFFFFF", dk2: "0E3B3C", lt2: "EDF4F2",
    accent1: "0F766E", accent2: "E4572E", accent3: "F2A541", accent4: "5B8C85",
    accent5: "B9D7D2", accent6: "2E4057", hlink: "0F766E", folHlink: "5B8C85",
  },
};
const HEX = THEME.colors;

// ---------------------------------------------------------------- numbers from the sanity study
const bins = T1.eta_bins, bi = bins.indexOf("[1,2)");
const t3img4 = T3.find(r => r.kind === "image" && r.R === 4);
const t2M = (kind, tau) => T2.find(r => r.kind === kind && Math.abs(r.tau_rel - tau) < 1e-12 && r.order === "sandwich");
const NUM = {
  trials: T1.trials.toLocaleString("en-US"),
  configs: T2.length,
  viol: Object.values(T1.violations).reduce((a, b) => a + b, 0) + T2.reduce((a, r) => a + r.violations, 0),
  sandZ: T1.tightness_median_by_eta.ZS[bi].toFixed(1),
  taylorZ: Math.round(T1.tightness_median_by_eta.Z0[bi]),
  gainTopk: Math.round(t3img4.topk / t3img4.aeraH),
  gainZero: (t3img4.zero_order / t3img4.aeraH).toFixed(1),
  mixed: Math.round(100 * t2M("image", 0.1).block_refined_mixed),
  pure: Math.round(100 * t2M("image", 0.1).block_refined_pure),
  qkClust: Math.round(100 * t2M("clustered", 0.01).qk_frac_mean),
  qkImgHi: Math.round(100 * t2M("image", 0.1).qk_frac_mean),
};

// ---------------------------------------------------------------- icons
async function iconPng(Icon, hex = "FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).resize(size, size).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
  pres.title = "AERA — Review I";
  pres.subject = "Capstone project " + PROJECT_CODE + ": Adaptive Error-certified Refinement Attention, domain and title finalisation";
  pres.author = TEAM.map(t => t.name).join(", ");
    pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  const ICON = {};
  const need = {
    warn: fa.FaExclamationTriangle, book: fa.FaBookOpen, search: fa.FaSearch, flow: fa.FaProjectDiagram,
    root: fa.FaSquareRootAlt, shield: fa.FaShieldAlt, image: fa.FaImage, heart: fa.FaHeartbeat,
    chart: fa.FaChartLine, leaf: fa.FaLeaf, industry: fa.FaIndustry, bolt: fa.FaBolt, code: fa.FaCode,
    file: fa.FaFileAlt, trophy: fa.FaTrophy, bulb: fa.FaLightbulb, cal: fa.FaCalendarAlt, flag: fa.FaFlagCheckered,
    chip: fa.FaMicrochip, check: fa.FaCheckCircle, layers: fa.FaLayerGroup, brain: fa.FaBrain, ruler: fa.FaRulerCombined,
    users: fa.FaUserMd, cubes: fa.FaCubes, map: fa.FaMapMarkedAlt, dumbbell: fa.FaDumbbell, globe: fa.FaGlobeAsia,
  };
  for (const [k, I] of Object.entries(need)) ICON[k] = await iconPng(I);

  // ------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "AERA Title",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.7, w: 11.7, h: 1.5, fontSize: 40, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.35, w: 11.7, h: 0.8, fontSize: 20, color: C.accent5, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "AERA Content",
    background: { color: C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 34, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "Capstone " + PROJECT_CODE + "  ·  AERA  ·  Review I  ·  December 2026", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
  });
  pres.defineSlideMaster({
    title: "AERA Closing",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.4, w: 11.7, h: 1.3, fontSize: 44, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 1.2, fontSize: 18, color: C.accent5, align: "center", valign: "top", margin: 0 }, text: "" } },
    ],
  });

  // ------------------------------------------------------------ helpers
  const shadow = () => ({ type: "outer", color: "1B2A2F", opacity: 0.12, blur: 6, offset: 2, angle: 90 });
  function card(slide, x, y, w, h, name, fill = C.background2) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" }, shadow: shadow(), objectName: name });
  }
  function badge(slide, x, y, d, icon, fill, name) {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " circle" });
    const s = d * 0.52;
    slide.addImage({ data: ICON[icon], x: x + (d - s) / 2, y: y + (d - s) / 2, w: s, h: s, altText: name + " icon", objectName: name + " icon" });
  }
  function text(slide, t, o) { slide.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 15 }, o)); }
  function bullets(items, size = 15) {
    return items.map((it, i) => ({ text: it, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6, fontSize: size } }));
  }
  function content(section, title) {
    const s = pres.addSlide({ masterName: "AERA Content", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  }

  // ============================================================ 1. Title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "AERA Title", sectionTitle: "Introduction" });
  s.addText("AERA: Adaptive Error-certified Refinement Attention", { placeholder: "title" });
  s.addText("Certified, compute-efficient attention, demonstrated on diabetic foot ulcer segmentation (DFUC 2022)", { placeholder: "body" });
  text(s, [
    { text: "Capstone Project Code: " + PROJECT_CODE, options: { bold: true, color: C.accent3 } },
    { text: "     ·     Review I  ·  9–11 December 2026", options: { bold: true } },
  ], { x: 0.8, y: 3.4, w: 11.7, h: 0.45, fontSize: 17, color: C.background1, objectName: "Review details" });
  TEAM.forEach((t, i) => {
    const x = 0.8 + i * 3.97;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.25, w: 3.75, h: 1.4, rectRadius: 0.08, fill: { color: C.background1, transparency: 88 }, line: { color: C.accent5, width: 0.75 }, objectName: "Team member " + (i + 1) });
    text(s, [
      { text: t.name, options: { bold: true, fontSize: 17, breakLine: true } },
      { text: t.reg, options: { fontSize: 15, color: C.accent3, breakLine: true } },
      { text: t.email, options: { fontSize: 12, color: C.accent5 } },
    ], { x: x + 0.22, y: 4.45, w: 3.35, h: 1.4, color: C.background1, paraSpaceAfter: 6 });
  });
  text(s, "Guide: Guide name", { x: 0.8, y: 6.0, w: 11.7, h: 0.4, fontSize: 15, color: C.accent5, objectName: "Guide" });
  s.addNotes("Introduce the project: a new attention mechanism that is cheaper than exact softmax attention but comes with a mathematical guarantee of being within a tolerance of it. The demonstration task is diabetic foot ulcer segmentation on DFUC 2022. Team: M. Chethan Krishna (23BAI0093), R. Phanindra Sanjay (23BCE2262), S. Gopi Adithya Vardhan Reddy (23BAI0122). Capstone project code 27W18804UH02. Add the guide name before the review.");

  // ============================================================ 2. Domain & title (Review I milestone)
  s = content("Introduction", "Project domain and title");
  card(s, 0.6, 1.5, 5.7, 5.1, "Domain card");
  badge(s, 0.95, 1.8, 0.75, "layers", C.accent1, "Domain");
  text(s, "Domain", { x: 1.9, y: 1.9, w: 4.2, h: 0.5, fontSize: 22, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  text(s, [
    { text: "Core: ", options: { bold: true } }, { text: "Deep learning — efficient and trustworthy AI (attention mechanisms)", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Application: ", options: { bold: true } }, { text: "Medical image analysis — diabetic foot ulcer (DFU) segmentation", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Nature: ", options: { bold: true } }, { text: "Research + implementation (new mathematics, new algorithm, clinical demonstration)", options: {} },
  ], { x: 0.95, y: 2.8, w: 5.0, h: 3.6, fontSize: 17 });

  card(s, 6.7, 1.5, 6.0, 2.4, "Title card", C.text2);
  text(s, "Proposed title", { x: 7.05, y: 1.75, w: 5.3, h: 0.4, fontSize: 14, bold: true, color: C.accent5 });
  text(s, "AERA: Adaptive Error-certified Refinement Attention for Efficient and Reliable Diabetic Foot Ulcer Segmentation",
    { x: 7.05, y: 2.2, w: 5.3, h: 1.5, fontSize: 19, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  text(s, "Objectives", { x: 6.7, y: 4.15, w: 6.0, h: 0.4, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  text(s, bullets([
    "Design a general-purpose attention that stays provably within τ of exact softmax attention",
    "Spend computation only where the certified error is large",
    "Show equal accuracy and lower attention cost on DFUC 2022, with a certified pixel map",
  ], 15), { x: 6.7, y: 4.6, w: 6.0, h: 2.0 });
  s.addNotes("This slide answers the Review I milestone: finalisation of the project domain and title. Core domain is efficient and trustworthy deep learning; the application domain is medical image segmentation.");

  // ============================================================ 3. Problem
  s = content("Introduction", "Why this problem matters");
  const probs = [
    ["bolt", C.accent2, "Attention is expensive", "Exact softmax attention compares every query with every key: cost grows with the square of the number of tokens (pixels or words)."],
    ["warn", C.accent3, "Cheap versions fail silently", "Sparse methods drop keys they guess are unimportant. When the guess is wrong, accuracy drops and nothing warns you."],
    ["heart", C.accent1, "DFU needs reliable AI", "Diabetic foot ulcers are a leading cause of lower-limb amputation. Clinical tools must be accurate, cheap to run and trustworthy."],
  ];
  probs.forEach(([ic, col, h, b], i) => {
    const x = 0.6 + i * 4.15;
    card(s, x, 1.55, 3.85, 4.1, "Problem card " + (i + 1));
    badge(s, x + 0.35, 1.85, 0.8, ic, col, "Problem " + (i + 1));
    text(s, h, { x: x + 0.35, y: 2.85, w: 3.2, h: 0.8, fontSize: 19, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, b, { x: x + 0.35, y: 3.65, w: 3.2, h: 1.9, fontSize: 15 });
  });
  text(s, [
    { text: "Goal: ", options: { bold: true, color: C.accent2 } },
    { text: "exact-attention accuracy at much lower cost, with a guarantee checked for every query.", options: { italic: true } },
  ], { x: 0.6, y: 6.0, w: 12.1, h: 0.5, fontSize: 18 });
  s.addNotes("Three motivations: quadratic cost; silent failure of sparse approximations; and the clinical need for reliable and affordable DFU analysis.");

  // ============================================================ 4. Literature
  pres.addSection({ title: "Literature and gaps" });
  s = content("Literature and gaps", "Literature review: 58 papers, 7 families");
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
  const rows = [
    [hdr("Family"), hdr("Examples"), hdr("Skipped keys are…"), hdr("Guarantee")],
    ["Exact, IO-aware", "FlashAttention 1–3", "none skipped", "exact, but full cost"],
    ["Sparse / routed", "Quest, MoBA, NSA, BiFormer", "dropped", "none"],
    ["Top-p", "Twilight, Double-P", "dropped (mass ≤ 1−p)", "needs all scores"],
    ["Compensated sparse", "PISA, SVG-EAR, MuSe", "approximated", "offline / average only"],
    ["Probabilistic certified", "vAttention, Perturbed Retrieval", "sampled", "holds with prob. 1−δ"],
    ["Deterministic certified", "Top-k TV theory", "dropped", "needs all n scores"],
    [{ text: "AERA (ours)", options: { bold: true, color: C.accent2 } }, { text: "—", options: {} },
     { text: "2nd-order summary", options: { bold: true } }, { text: "deterministic, summaries only", options: { bold: true, color: C.accent2 } }],
  ];
  s.addTable(rows, {
    x: 0.6, y: 1.5, w: 8.4, colW: [2.1, 2.5, 1.9, 1.9], fontSize: 13, color: C.text1,
    border: { type: "solid", pt: 0.5, color: "B9D7D2" }, fill: { color: C.background1 }, rowH: 0.55, valign: "middle", margin: 0.06,
  });
  card(s, 9.4, 1.5, 3.3, 4.95, "Key observation card", C.background2);
  badge(s, 9.7, 1.8, 0.75, "book", C.accent1, "Observation");
  text(s, "What we observed", { x: 9.7, y: 2.75, w: 2.8, h: 0.5, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  text(s, "Good estimators for skipped blocks already exist (PISA, SVG-EAR, MuSe). What is missing is a cheap, sound, per-query certificate. Existing bounds are loose by orders of magnitude.",
    { x: 9.7, y: 3.3, w: 2.8, h: 3.0, fontSize: 14 });
  s.addNotes("Summarise the 58-paper review. The key insight: approximating skipped blocks is solved reasonably well; certifying the approximation cheaply and deterministically is not. A 2026 hardness result also shows no method can be fast and accurate on every input, so the method must be adaptive.");

  // ============================================================ 5. Gaps
  s = content("Literature and gaps", "Research gaps we target");
  const gaps = [
    ["shield", "G1  Sound and cheap certificate", "Deterministic guarantees today need every attention score; cheap ones are only probabilistic."],
    ["ruler", "G2  Tight error bounds", `Bounds in compensation papers carry an e^η factor: ${NUM.taylorZ}× looser than the true error on hard blocks.`],
    ["check", "G3  Guarantees at the decision level", "No work carries attention error through to the final prediction, e.g. “this pixel’s label is provably unchanged”."],
    ["dumbbell", "G4  Training for certifiability", "All methods retrofit pretrained models; none trains features so that certificates become tight and cheap."],
  ];
  gaps.forEach(([ic, h, b], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 2.6;
    card(s, x, y, 5.95, 2.35, "Gap card " + (i + 1));
    badge(s, x + 0.3, y + 0.3, 0.75, ic, i % 2 ? C.accent2 : C.accent1, "Gap " + (i + 1));
    text(s, h, { x: x + 1.3, y: y + 0.35, w: 4.4, h: 0.6, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, b, { x: x + 1.3, y: y + 1.0, w: 4.4, h: 1.2, fontSize: 15 });
  });
  s.addNotes("Four gaps, each backed by evidence from the review. These become the four contributions of AERA.");

  // ============================================================ 6. Method
  pres.addSection({ title: "Proposed approach" });
  s = content("Proposed approach", "Proposed approach: how AERA works");
  const steps = [
    ["cubes", "Summarise", "Group keys into blocks; store centre, spread (low-rank covariance) and value statistics once."],
    ["root", "Bound", "From summaries alone, compute a guaranteed interval for each block’s contribution."],
    ["search", "Refine", "Compute exactly only the blocks with the largest certified error: one sort, provably optimal."],
    ["shield", "Certify", "Output is within τ of exact attention. If not reachable in budget, fall back to exact."],
  ];
  steps.forEach(([ic, h, b], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.5, 2.85, 3.0, "Step card " + (i + 1));
    badge(s, x + 0.25, 1.75, 0.7, ic, i === 3 ? C.accent2 : C.accent1, "Step " + (i + 1));
    text(s, `${i + 1}. ${h}`, { x: x + 1.1, y: 1.85, w: 1.6, h: 0.5, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, b, { x: x + 0.25, y: 2.7, w: 2.4, h: 1.7, fontSize: 14 });
  });
  text(s, "Demonstration pipeline", { x: 0.6, y: 4.8, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  const pipe = ["DFUC 2022 foot image", "MobileNetV3 encoder", "AERA attention", "U-Net decoder", "Ulcer mask + certified-pixel map"];
  pipe.forEach((t, i) => {
    const x = 0.6 + i * 2.48;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.35, w: 2.2, h: 1.0, rectRadius: 0.08, fill: { color: i === 2 ? C.accent2 : C.text2 }, line: { type: "none" }, objectName: "Pipeline " + (i + 1) });
    text(s, t, { x: x + 0.1, y: 5.35, w: 2.0, h: 1.0, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
    if (i < 4) text(s, "→", { x: x + 2.2, y: 5.5, w: 0.28, h: 0.7, fontSize: 20, bold: true, color: C.accent4, align: "center", valign: "middle" });
  });
  s.addNotes("Four steps per query: summarise, bound, refine, certify. The bound is computed from block summaries alone, so certification never touches individual keys. In the DFUC pipeline AERA sits between the MobileNetV3 encoder and the decoder.");

  // ============================================================ 7. Theory
  s = content("Proposed approach", "Core mathematical idea");
  card(s, 0.6, 1.5, 6.6, 4.9, "Lemma card", C.text2);
  text(s, "Exponential sandwich lemma", { x: 0.95, y: 1.8, w: 6.0, h: 0.5, fontSize: 20, bold: true, color: C.accent5, fontFace: THEME.headFontFace });
  text(s, [
    { text: "φ(t) = (eᵗ − 1 − t) / t²  is increasing, so for |x| ≤ η:", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "φ(−η)·x²  ≤  eˣ − 1 − x  ≤  φ(η)·x²", options: { bold: true, fontSize: 22, breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Summed over a block, this gives a guaranteed interval for the block’s attention mass using only its spread (variance) and a range bound, both stored in the block summary.", options: {} },
  ], { x: 0.95, y: 2.45, w: 6.0, h: 3.0, fontSize: 16, color: C.background1, fontFace: "Cambria" });
  text(s, "Final guarantee:  ‖ô − o‖ ≤ τ  for every query", { x: 0.95, y: 5.6, w: 6.0, h: 0.5, fontSize: 17, bold: true, color: C.accent3 });
  const props = [
    ["check", "Sound", "Never under-estimates the error; exact fallback when needed."],
    ["ruler", "Sharp", "Cannot be tightened given the same summaries; the interval midpoint is minimax-optimal."],
    ["bolt", "Cheap", "Needs no individual key: O(r·d) work per block."],
    ["flag", "Optimal refinement", "Refining the largest-bound blocks first is provably optimal."],
  ];
  props.forEach(([ic, h, b], i) => {
    const y = 1.55 + i * 1.22;
    badge(s, 7.6, y, 0.65, ic, C.accent1, "Property " + (i + 1));
    text(s, h, { x: 8.45, y: y - 0.02, w: 4.3, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, b, { x: 8.45, y: y + 0.4, w: 4.3, h: 0.7, fontSize: 14 });
  });
  s.addNotes("The key new mathematics. Prior work bounds the Taylor remainder with an e^eta factor. Our sandwich lemma gives a two-sided interval that is sharp, so the certificate is tight exactly where blocks are hard. Full proofs are in the research dossier.");

  // ============================================================ 8. Evidence
  s = content("Proposed approach", "Early evidence (synthetic proof of concept)");
  const stats = [
    [String(NUM.viol), `bound violations across ${NUM.trials} blocks and ${NUM.configs} attention settings`, C.accent1],
    [`${NUM.sandZ}×`, `certificate vs. true error on hard blocks (prior bound: ${NUM.taylorZ}×)`, C.accent1],
    [`${NUM.gainTopk}×`, `more accurate than top-k dropping at the same budget`, C.accent2],
    [`${NUM.mixed}% vs ${NUM.pure}%`, "of boundary vs. uniform blocks refined: a boundary map", C.accent2],
  ];
  stats.forEach(([v, l, col], i) => {
    const x = 0.6 + (i % 2) * 3.4, y = 1.5 + Math.floor(i / 2) * 2.45;
    card(s, x, y, 3.2, 2.25, "Stat card " + (i + 1));
    text(s, v, { x: x + 0.25, y: y + 0.2, w: 2.8, h: 0.9, fontSize: v.length > 6 ? 30 : 44, bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, l, { x: x + 0.25, y: y + 1.15, w: 2.75, h: 1.0, fontSize: 13 });
  });
  s.addChart(pres.charts.BAR, [{ name: "Median output error", labels: [`Top-k drop (${t3img4.topk.toFixed(3)})`, `Zero-order (${t3img4.zero_order.toFixed(3)})`, `AERA-T, ours (${t3img4.aeraH.toFixed(3)})`], values: [t3img4.topk, t3img4.zero_order, t3img4.aeraH] }], {
    x: 7.6, y: 1.5, w: 5.1, h: 4.7, barDir: "col",
    showTitle: true, title: "Error at equal budget (4 of 64 blocks exact)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mj-lt",
    chartColors: [HEX.accent4, HEX.accent3, HEX.accent2], valAxisLogScaleBase: 10, valAxisMinVal: 0.01,
    showValue: false,
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: HEX.accent4, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelFormatCode: "0.00",
    valGridLine: { color: "DCE8E5", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, objectName: "Equal budget chart",
  });
  text(s, "Synthetic data only (image-like feature fields, log scale). DFUC experiments start in the implementation phase.",
    { x: 7.6, y: 6.3, w: 5.1, h: 0.5, fontSize: 11, italic: true, color: C.accent4 });
  s.addNotes("All numbers come from our synthetic sanity study; no trained model yet. Be explicit: on untrained image-like features AERA still reads " + NUM.qkImgHi + "% of query-key products at the loosest tolerance, which is why certificate-aware training is a core part of the plan.");

  // ============================================================ 9. Use case
  pres.addSection({ title: "Use case and plan" });
  s = content("Use case and plan", "Use case: DFUC 2022 ulcer segmentation");
  const ds = [["2,000", "labelled training images"], ["2,000", "test images (hidden masks)"], ["640×480", "image resolution"], ["0.7287", "best Dice so far (HarDNet-DFUS)"]];
  ds.forEach(([v, l], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.85, 1.85, "Dataset stat " + (i + 1));
    text(s, v, { x: x + 0.25, y: 1.65, w: 2.4, h: 0.85, fontSize: 34, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, l, { x: x + 0.25, y: 2.55, w: 2.4, h: 0.7, fontSize: 14 });
  });
  badge(s, 0.6, 3.75, 0.75, "image", C.accent2, "Input");
  text(s, [{ text: "Input → output", options: { bold: true, breakLine: true, fontSize: 18, color: C.text2 } },
    { text: "A photograph of a patient’s foot → a pixel-level mask of the ulcer, separating ulcer tissue from skin and background. Lesions cover 0.04%–35% of the image.", options: {} }],
    { x: 1.55, y: 3.75, w: 5.0, h: 2.4, fontSize: 15 });
  badge(s, 6.9, 3.75, 0.75, "users", C.accent1, "Clinical");
  text(s, [{ text: "Why AERA fits", options: { bold: true, breakLine: true, fontSize: 18, color: C.text2 } },
    { text: "Skin and background are smooth and certify cheaply; ulcer boundaries get full attention. The certified-pixel map tells a clinician where the cheap model is provably identical to the exact one.", options: {} }],
    { x: 7.85, y: 3.75, w: 4.85, h: 2.6, fontSize: 15 });
  s.addNotes("Dataset access is confirmed. Test-set masks are held by the organisers, so we use five-fold cross-validation on the training images and the official leaderboard once at the end.");

  // ============================================================ 10. Experimental plan
  s = content("Use case and plan", "Experimental plan");
  card(s, 0.6, 1.5, 4.0, 4.4, "Models card");
  text(s, "Models (same splits)", { x: 0.9, y: 1.7, w: 3.5, h: 0.5, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  text(s, bullets(["U-Net (MobileNetV3) baseline", "+ CBAM", "+ ECA", "+ exact softmax attention", "+ top-k / PISA-style / BiFormer", "+ AERA (ours)"], 16), { x: 0.9, y: 2.3, w: 3.5, h: 3.5 });
  card(s, 4.85, 1.5, 3.9, 4.4, "Metrics card");
  text(s, "Metrics", { x: 5.15, y: 1.7, w: 3.4, h: 0.5, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  text(s, bullets(["Dice, IoU, Boundary F1", "Precision, recall", "FLOPs, parameters, query–key evaluations", "Latency, peak memory", "Certificate vs. true error"], 16), { x: 5.15, y: 2.3, w: 3.4, h: 3.5 });
  const exps = [["1", "Accuracy", "Does AERA match exact-attention Dice and IoU?"], ["2", "Efficiency", "Fewer query–key evaluations and lower latency?"], ["3", "Reliability", "Does the bound track the true error, with zero violations?"]];
  exps.forEach(([n, h, b], i) => {
    const y = 1.5 + i * 1.7;
    s.addShape(pres.shapes.OVAL, { x: 9.0, y, w: 0.65, h: 0.65, fill: { color: C.accent2 }, line: { type: "none" }, objectName: "Experiment number " + n });
    text(s, n, { x: 9.0, y, w: 0.65, h: 0.65, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, h, { x: 9.85, y: y - 0.02, w: 2.85, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    text(s, b, { x: 9.85, y: y + 0.45, w: 2.85, h: 1.0, fontSize: 14 });
  });
  s.addNotes("Five folds × three seeds, identical augmentation, paired Wilcoxon tests against exact softmax attention. Extra experiments: Pareto curves, certified-pixel agreement, and drop-in tests on a pretrained ViT and a small language model to support the general-purpose claim.");

  // ============================================================ 11. SDGs
  pres.addSection({ title: "Impact" });
  s = content("Impact", "Sustainable Development Goals addressed");
  const sdgs = [
    ["3", "Good Health and Well-being", "4C9F38", "heart", "Target 3.4: reduce harm from diabetes, a non-communicable disease, through early and reliable ulcer assessment that can prevent amputations. Target 3.8: affordable diagnostic support."],
    ["9", "Industry, Innovation and Infrastructure", "FD6925", "industry", "Target 9.5: enhance scientific research and innovation with a new, general-purpose attention mechanism and open-source code."],
    ["7", "Affordable and Clean Energy", "FCC30B", "leaf", "Target 7.3: improve energy efficiency, since fewer computations per prediction mean less energy for every model that uses attention."],
  ];
  sdgs.forEach(([n, name, col, ic, b], i) => {
    const x = 0.6 + i * 4.15;
    card(s, x, 1.5, 3.85, 4.6, "SDG card " + n);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.3, y: 1.8, w: 3.25, h: 1.45, rectRadius: 0.08, fill: { color: col }, line: { type: "none" }, objectName: "SDG " + n + " tile" });
    text(s, n, { x: x + 0.45, y: 1.85, w: 0.9, h: 1.35, fontSize: 48, bold: true, color: "FFFFFF", valign: "middle" });
    text(s, name, { x: x + 1.35, y: 1.85, w: 2.1, h: 1.35, fontSize: 15, bold: true, color: "FFFFFF", valign: "middle" });
    text(s, b, { x: x + 0.3, y: 3.5, w: 3.25, h: 2.5, fontSize: 16 });
  });
  s.addNotes("Primary SDG is 3 (health): diabetic foot ulcers drive amputations, and reliable low-cost segmentation supports early care. SDG 9 for research and innovation. SDG 7 for energy efficiency of AI inference. Tile colours are the official SDG colours.");

  // ============================================================ 12. TRL
  s = content("Impact", "Technology Readiness Level (TRL)");
  const trl = [
    [1, "Basic principles"], [2, "Concept formulated"], [3, "Proof of concept"], [4, "Lab validation"], [5, "Relevant environment"],
    [6, "Prototype demo"], [7, "Operational demo"], [8, "System qualified"], [9, "Proven in use"],
  ];
  const trlCol = (n) => n <= 3 ? C.accent1 : n === 4 ? C.accent2 : n === 5 ? C.accent3 : C.background2;
  trl.forEach(([n, lab], i) => {
    const x = 0.6 + i * 1.36;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 1.22, h: 1.0, rectRadius: 0.08, fill: { color: trlCol(n) }, line: { type: "none" }, objectName: "TRL " + n });
    text(s, String(n), { x, y: 1.6, w: 1.22, h: 1.0, fontSize: 30, bold: true, color: n <= 5 ? C.background1 : C.accent4, align: "center", valign: "middle" });
    text(s, lab, { x, y: 2.7, w: 1.22, h: 0.65, fontSize: 12, align: "center", color: n <= 5 ? C.text1 : C.accent4 });
  });
  const tl = [
    [C.accent1, "Now (Review I): TRL 3", `Theory proved; bounds checked numerically on ${NUM.trials} synthetic blocks with zero violations.`],
    [C.accent2, "Target (Review III): TRL 4", "AERA module trained and benchmarked on DFUC 2022 in the lab against all baselines."],
    [C.accent3, "Stretch: TRL 5", "Validation in a relevant setting: official DFUC test leaderboard, an external wound dataset, or an edge device."],
  ];
  tl.forEach(([col, h, b], i) => {
    const x = 0.6 + i * 4.15;
    card(s, x, 3.75, 3.85, 2.7, "TRL card " + (i + 1));
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 4.05, w: 0.4, h: 0.4, fill: { color: col }, line: { type: "none" }, objectName: "TRL marker " + (i + 1) });
    text(s, h, { x: x + 0.85, y: 4.0, w: 2.85, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
    text(s, b, { x: x + 0.3, y: 4.65, w: 3.3, h: 1.7, fontSize: 15 });
  });
  s.addNotes("We are honest about TRL: currently TRL 3 (analytical and experimental proof of concept on synthetic data). The project targets TRL 4, validation in a laboratory setting on DFUC 2022. TRL 5 is a stretch goal. TRL 6 to 9 require clinical deployment and are out of scope for this project.");

  // ============================================================ 13. Outcomes
  s = content("Impact", "Expected outcomes");
  const outs = [
    ["code", "AERA library", "Open-source PyTorch attention module with per-query certificates, usable in vision and language models."],
    ["image", "Certified DFU model", "Ulcer segmentation model plus a certified-pixel map showing where it provably matches exact attention."],
    ["chart", "Benchmark", "Head-to-head results of 8 attention variants on DFUC 2022: accuracy, cost and reliability."],
    ["file", "Research paper", "Application paper (MICCAI / MIDL); mechanism paper (NeurIPS / ICLR) if drop-in results hold."],
    ["bulb", "Patent check", "Assess a patent on the certification method before any public disclosure."],
    ["trophy", "Expo, report, poster", "Live demo at the Project Expo, final report and poster."],
  ];
  outs.forEach(([ic, h, b], i) => {
    const x = 0.6 + (i % 3) * 4.15, y = 1.5 + Math.floor(i / 3) * 2.55;
    card(s, x, y, 3.85, 2.3, "Outcome card " + (i + 1));
    badge(s, x + 0.3, y + 0.3, 0.7, ic, i < 3 ? C.accent1 : C.accent2, "Outcome " + (i + 1));
    text(s, h, { x: x + 1.2, y: y + 0.38, w: 2.5, h: 0.55, fontSize: 18, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, b, { x: x + 0.3, y: y + 1.1, w: 3.3, h: 1.15, fontSize: 14 });
  });
  s.addNotes("Outcomes map to the Review III expectation of publication, journal submission, patent application or book chapter. Note: a patent must be filed before the paper or code is made public.");

  // ============================================================ 14. Timeline
  pres.addSection({ title: "Plan" });
  s = content("Plan", "Timeline aligned with the review schedule");
  const tline = [
    ["9–11 Dec 2026", "Review I", "Domain and title finalised; 58-paper review; theory and synthetic proof of concept"],
    ["By 23 Jan 2027", "Review II PPT approval", "Guide approves the Review II deck"],
    ["28–29 Jan 2027*", "Review II", "Literature review and methodology complete; 50–60% implemented: AERA module, U-Net, baselines, first DFUC results"],
    ["17 Mar 2027", "Project Expo", "Live demo: segmentation with certified-pixel and refinement maps"],
    ["By 16 Apr 2027", "Report and poster", "Final report signed by guide; poster submitted"],
    ["22–23 Apr 2027*", "Review III", "Full results, final report in VTOP, paper submission"],
  ];
  s.addShape(pres.shapes.LINE, { x: 0.9, y: 2.25, w: 11.5, h: 0, line: { color: C.accent4, width: 2 }, objectName: "Timeline axis" });
  tline.forEach(([d, h, b], i) => {
    const x = 0.6 + i * 2.05;
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 2.05, w: 0.4, h: 0.4, fill: { color: i === 0 ? C.accent2 : C.accent1 }, line: { color: C.background1, width: 2 }, objectName: "Milestone " + (i + 1) });
    text(s, d, { x, y: 1.45, w: 1.95, h: 0.45, fontSize: 13, bold: true, color: i === 0 ? C.accent2 : C.accent1 });
    card(s, x, 2.75, 1.9, 3.3, "Milestone card " + (i + 1));
    text(s, h, { x: x + 0.15, y: 2.9, w: 1.65, h: 0.75, fontSize: 15, bold: true, color: C.text2 });
    text(s, b, { x: x + 0.15, y: 3.65, w: 1.65, h: 2.3, fontSize: 13 });
  });
  text(s, "* BCSE498J / CBS1904 / MACSE699 dates. CSI1006: Review II on 3 Feb 2027, Review III on 7 Apr 2027.",
    { x: 0.6, y: 6.3, w: 12.1, h: 0.35, fontSize: 11, italic: true, color: C.accent4 });
  s.addNotes("Milestones follow the official review schedule. By Review II we must show 50 to 60 percent of the implementation: the AERA module, the segmentation network with baselines, and first DFUC results.");

  // ============================================================ 15. Risks
  s = content("Plan", "Risks and mitigation");
  const risk = [
    [hdr("Risk"), hdr("Impact"), hdr("Mitigation")],
    ["Learned features have large block spread", "Most blocks refined; little saving", "Certificate-aware training; multilevel (quadtree) refinement"],
    ["Fewer FLOPs but no wall-clock gain", "Weak efficiency claim", "Report module-level cost; build a fused GPU kernel"],
    ["No CUDA GPU on the development laptop", "Slow training", "Colab / Kaggle GPUs; CPU for unit tests and theory checks"],
    ["Fast-moving field (2026 papers)", "Novelty overlap", "Re-check prior art before submission; claims focus on certification"],
    ["Uniform guarantees are impossible", "Over-claiming", "Phrase results per instance; exact fallback keeps outputs correct"],
  ];
  s.addTable(risk, { x: 0.6, y: 1.5, w: 12.1, colW: [3.9, 3.0, 5.2], fontSize: 14, color: C.text1, rowH: 0.75, valign: "middle", margin: 0.08,
    border: { type: "solid", pt: 0.5, color: "B9D7D2" }, fill: { color: C.background1 } });
  s.addNotes("Being upfront about risks builds credibility with the panel. The biggest technical risk is block spread on learned features; our main mitigation, certificate-aware training, is also a research contribution.");

  // ============================================================ 16. References
  s = content("Plan", "Key references");
  const refs = [
    "Li et al., “PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers,” NeurIPS 2026.",
    "Zhou et al., “SVG-EAR: Parameter-Free Linear Compensation for Sparse Video Generation via Error-aware Routing,” ECCV 2026.",
    "Desai et al., “vAttention: Verified Sparse Attention,” ICLR 2026.",
    "Tzachristas et al., “A Mathematical Theory of Top-k Sparse Attention via Total Variation Distance,” arXiv 2512.07647, 2025.",
    "Haverbeck et al., “Efficiently Approximating Attention Is Hard,” arXiv 2609.37261, 2026.",
    "Tang et al., “Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference,” ICML 2024.",
    "Kendrick et al., “Diabetic Foot Ulcer Grand Challenge 2022 Summary,” DFUC 2022, arXiv 2304.12001.",
    "Liao et al., “HarDNet-DFUS,” DFUC 2022, arXiv 2209.07313.",
    "Yap et al., “Diabetic foot ulcers segmentation challenge report: Benchmark and analysis,” Medical Image Analysis 94, 2024.",
    "Howard et al., “Searching for MobileNetV3,” ICCV 2019;  Ronneberger et al., “U-Net,” MICCAI 2015.",
  ];
  text(s, refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 8 } })),
    { x: 0.6, y: 1.5, w: 12.1, h: 5.2, fontSize: 14 });
  s.addNotes("Full bibliography of 58 papers is in the research dossier (aera_research.pdf).");

  // ============================================================ 17. Close
  s = pres.addSlide({ masterName: "AERA Closing", sectionTitle: "Plan" });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("Questions and suggestions on the domain and title are welcome", { placeholder: "body" });
  s.addNotes("Invite feedback specifically on the title and scope, since Review I finalises both.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, NUM);
})().catch(e => { console.error(e); process.exit(1); });
