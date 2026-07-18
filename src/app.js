import { AutoModel, AutoProcessor, RawImage, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

const MODEL_ID = "Xenova/yolov8n-pose";
const SCORE_THRESHOLD = 0.3;
const POINT_THRESHOLD = 0.35;

const skeletonPairs = [
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

const exercises = [
  {
    id: "squat",
    name: "Bodyweight squat",
    cue: "Knees track over toes, hips stay level, chest stays tall.",
    check: ({ leftKnee, rightKnee, leftHip, rightHip, shoulderTilt }) => {
      const kneeValgus = Math.max(
        inwardKneeDrift(leftHip, leftKnee),
        inwardKneeDrift(rightHip, rightKnee),
      );
      return scoreRules([
        [kneeValgus, 18, 34, "Keep each knee stacked over the foot."],
        [shoulderTilt, 10, 18, "Keep your chest and shoulders level."],
      ]);
    },
  },
  {
    id: "single-leg-balance",
    name: "Single-leg balance",
    cue: "Stand tall with a quiet knee and level hips.",
    check: ({ hipTilt, kneeWobble, torsoLean }) =>
      scoreRules([
        [hipTilt, 9, 16, "Level out your hips."],
        [kneeWobble, 16, 30, "Steady the standing knee."],
        [torsoLean, 12, 22, "Bring your torso back over the support leg."],
      ]),
  },
  {
    id: "step-down",
    name: "Step-down",
    cue: "Control the knee as you lower, with no collapse inward.",
    check: ({ leftKnee, rightKnee, leftHip, rightHip, hipTilt }) => {
      const kneeValgus = Math.max(
        inwardKneeDrift(leftHip, leftKnee),
        inwardKneeDrift(rightHip, rightKnee),
      );
      return scoreRules([
        [kneeValgus, 14, 28, "Press the knee outward over the toes."],
        [hipTilt, 10, 18, "Keep the pelvis from dropping."],
      ]);
    },
  },
  {
    id: "terminal-knee-extension",
    name: "Terminal knee extension",
    cue: "Lock out smoothly without snapping or leaning back.",
    check: ({ leftKneeAngle, rightKneeAngle, torsoLean }) => {
      const extensionGap = Math.min(
        Math.abs(180 - leftKneeAngle),
        Math.abs(180 - rightKneeAngle),
      );
      return scoreRules([
        [extensionGap, 18, 34, "Finish the knee extension a little cleaner."],
        [torsoLean, 11, 21, "Avoid leaning your torso to cheat the movement."],
      ]);
    },
  },
  {
    id: "glute-bridge",
    name: "Glute bridge",
    cue: "Lift hips evenly while ribs and knees stay controlled.",
    check: ({ hipTilt, shoulderTilt, leftKneeAngle, rightKneeAngle }) => {
      const kneeMismatch = Math.abs(leftKneeAngle - rightKneeAngle);
      return scoreRules([
        [hipTilt, 8, 15, "Drive both hips up evenly."],
        [shoulderTilt, 9, 18, "Keep both shoulders planted evenly."],
        [kneeMismatch, 20, 38, "Match the bend in both knees."],
      ]);
    },
  },
];

const state = {
  model: null,
  processor: null,
  stream: null,
  running: false,
  loading: false,
  selectedExercise: exercises[0],
  lastPose: null,
};

const video = document.querySelector("#video");
const overlay = document.querySelector("#overlay");
const emptyState = document.querySelector("#emptyState");
const cameraButton = document.querySelector("#cameraButton");
const modelStatus = document.querySelector("#modelStatus");
const formStatus = document.querySelector("#formStatus");
const feedback = document.querySelector("#feedback");
const exerciseList = document.querySelector("#exerciseList");
const ctx = overlay.getContext("2d");
const frameCanvas = document.createElement("canvas");
const frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });

env.allowLocalModels = false;

renderExercises();
cameraButton.addEventListener("click", toggleCamera);
window.addEventListener("resize", sizeCanvas);

function renderExercises() {
  exerciseList.innerHTML = "";
  for (const exercise of exercises) {
    const button = document.createElement("button");
    button.className = "exercise-card";
    button.type = "button";
    button.setAttribute("aria-pressed", exercise.id === state.selectedExercise.id);
    button.innerHTML = `<strong>${exercise.name}</strong><span>${exercise.cue}</span>`;
    button.addEventListener("click", () => {
      state.selectedExercise = exercise;
      renderExercises();
      updateFeedback("Waiting", "Exercise changed. Hold position for the next reading.");
    });
    exerciseList.append(button);
  }
}

async function toggleCamera() {
  if (state.running) {
    stopCamera();
    return;
  }

  cameraButton.disabled = true;
  try {
    await loadModel();
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: 960, height: 540 },
      audio: false,
    });
    video.srcObject = state.stream;
    await video.play();
    state.running = true;
    emptyState.hidden = true;
    cameraButton.textContent = "Stop camera";
    requestAnimationFrame(trackFrame);
  } catch (error) {
    console.error(error);
    updateFeedback("Camera blocked", "Allow camera access and refresh to try again.");
  } finally {
    cameraButton.disabled = false;
  }
}

async function loadModel() {
  if (state.model || state.loading) return;

  state.loading = true;
  modelStatus.textContent = "Loading YOLOv8 pose...";
  try {
    state.model = await AutoModel.from_pretrained(MODEL_ID, { dtype: "q8" });
    state.processor = await AutoProcessor.from_pretrained(MODEL_ID);
    modelStatus.textContent = MODEL_ID;
  } catch (error) {
    state.model = null;
    state.processor = null;
    modelStatus.textContent = "Demo fallback";
    console.warn("Model load failed. Falling back to demo pose.", error);
  } finally {
    state.loading = false;
  }
}

function stopCamera() {
  state.running = false;
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  video.srcObject = null;
  emptyState.hidden = false;
  cameraButton.textContent = "Start camera";
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  updateFeedback("Waiting", "No pose detected yet.");
}

async function trackFrame() {
  if (!state.running) return;
  sizeCanvas();

  const pose = await estimatePose();
  const analysis = analyzePose(pose);
  drawPose(pose, analysis.color);
  updateFeedback(analysis.label, analysis.message);

  setTimeout(() => requestAnimationFrame(trackFrame), 160);
}

async function estimatePose() {
  if (!state.model || !state.processor || !video.videoWidth) {
    return demoPose();
  }

  frameCanvas.width = video.videoWidth;
  frameCanvas.height = video.videoHeight;
  frameCtx.save();
  frameCtx.scale(-1, 1);
  frameCtx.drawImage(video, -frameCanvas.width, 0, frameCanvas.width, frameCanvas.height);
  frameCtx.restore();

  try {
    const image = await RawImage.fromCanvas(frameCanvas);
    const { pixel_values } = await state.processor(image);
    const outputs = await state.model({ images: pixel_values });
    return parseYoloPose(outputs.output0, frameCanvas.width, frameCanvas.height) ?? demoPose();
  } catch (error) {
    console.warn("Pose estimate failed.", error);
    return demoPose();
  }
}

function parseYoloPose(output, width, height) {
  const data = output.data;
  const dims = output.dims;
  const dimA = dims[1] ?? 56;
  const dimB = dims[2] ?? Math.floor(data.length / dimA);
  const channelFirst = dimA < dimB;
  const channels = channelFirst ? dimA : dimB;
  const anchors = channelFirst ? dimB : dimA;
  const valueAt = (channel, anchor) =>
    channelFirst ? data[channel * anchors + anchor] : data[anchor * channels + channel];
  let best = null;

  for (let i = 0; i < anchors; i += 1) {
    const score = valueAt(4, i) ?? 0;
    if (score < SCORE_THRESHOLD || (best && score <= best.score)) continue;

    const keypoints = [];
    for (let point = 0; point < 17; point += 1) {
      const base = 5 + point * 3;
      keypoints.push({
        x: scaleModelCoord(valueAt(base, i), width),
        y: scaleModelCoord(valueAt(base + 1, i), height),
        score: valueAt(base + 2, i) ?? 0,
      });
    }
    best = { score, keypoints };
  }

  return best?.keypoints;
}

function demoPose() {
  const w = overlay.width || 900;
  const h = overlay.height || 520;
  const sway = Math.sin(Date.now() / 500) * 10;
  return [
    point(w * 0.5, h * 0.18),
    point(w * 0.48, h * 0.16),
    point(w * 0.52, h * 0.16),
    point(w * 0.46, h * 0.18),
    point(w * 0.54, h * 0.18),
    point(w * 0.42, h * 0.34),
    point(w * 0.58, h * 0.34),
    point(w * 0.34, h * 0.48),
    point(w * 0.66, h * 0.48),
    point(w * 0.32, h * 0.62),
    point(w * 0.68, h * 0.62),
    point(w * 0.44, h * 0.58),
    point(w * 0.56, h * 0.58),
    point(w * 0.41 + sway, h * 0.78),
    point(w * 0.59 - sway, h * 0.78),
    point(w * 0.38, h * 0.94),
    point(w * 0.62, h * 0.94),
  ];
}

function analyzePose(pose) {
  if (!pose) {
    return { label: "No pose", message: "Step fully into frame.", color: "var(--bad)" };
  }

  const metrics = getMetrics(pose);
  const result = state.selectedExercise.check(metrics);
  return {
    label: result.level,
    message: result.message,
    color: result.level === "Good" ? "#2ee66b" : result.level === "Slightly off" ? "#ffd447" : "#ff4b4b",
  };
}

function getMetrics(pose) {
  const leftShoulder = pose[5];
  const rightShoulder = pose[6];
  const leftHip = pose[11];
  const rightHip = pose[12];
  const leftKnee = pose[13];
  const rightKnee = pose[14];
  const leftAnkle = pose[15];
  const rightAnkle = pose[16];
  const midShoulder = midpoint(leftShoulder, rightShoulder);
  const midHip = midpoint(leftHip, rightHip);

  return {
    leftHip,
    rightHip,
    leftKnee,
    rightKnee,
    hipTilt: Math.abs(angleBetween(leftHip, rightHip)),
    shoulderTilt: Math.abs(angleBetween(leftShoulder, rightShoulder)),
    torsoLean: Math.abs(angleBetween(midHip, midShoulder) - 90),
    kneeWobble: Math.max(
      horizontalOffset(leftHip, leftKnee, leftAnkle),
      horizontalOffset(rightHip, rightKnee, rightAnkle),
    ),
    leftKneeAngle: jointAngle(leftHip, leftKnee, leftAnkle),
    rightKneeAngle: jointAngle(rightHip, rightKnee, rightAnkle),
  };
}

function scoreRules(rules) {
  const misses = rules.filter(([value, warn]) => value > warn);
  const severe = rules.find(([value, , bad]) => value > bad);
  const warning = misses[0];

  if (severe) return { level: "Way off", message: severe[3] };
  if (warning) return { level: "Slightly off", message: warning[3] };
  return { level: "Good", message: "Nice alignment. Keep the movement slow and controlled." };
}

function drawPose(pose, color) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!pose) return;

  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = 12;

  for (const [a, b] of skeletonPairs) {
    if (!visible(pose[a]) || !visible(pose[b])) continue;
    ctx.beginPath();
    ctx.moveTo(pose[a].x, pose[a].y);
    ctx.lineTo(pose[b].x, pose[b].y);
    ctx.stroke();
  }

  for (const p of pose) {
    if (!visible(p)) continue;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.shadowBlur = 0;
}

function updateFeedback(label, message) {
  formStatus.textContent = label;
  feedback.textContent = message;
}

function sizeCanvas() {
  const rect = overlay.getBoundingClientRect();
  const width = Math.round(rect.width);
  const height = Math.round(rect.height);
  if (overlay.width === width && overlay.height === height) return;
  overlay.width = width;
  overlay.height = height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

function point(x, y) {
  return { x, y, score: 1 };
}

function visible(pointValue) {
  return pointValue && pointValue.score >= POINT_THRESHOLD;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function scaleModelCoord(value, size) {
  if (!Number.isFinite(value)) return 0;
  if (value >= 0 && value <= 1) return value * size;
  return clamp(value / 640, 0, 1) * size;
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, score: Math.min(a.score, b.score) };
}

function angleBetween(a, b) {
  return (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
}

function jointAngle(a, b, c) {
  const ab = { x: a.x - b.x, y: a.y - b.y };
  const cb = { x: c.x - b.x, y: c.y - b.y };
  const dot = ab.x * cb.x + ab.y * cb.y;
  const mag = Math.hypot(ab.x, ab.y) * Math.hypot(cb.x, cb.y);
  return (Math.acos(clamp(dot / mag, -1, 1)) * 180) / Math.PI;
}

function horizontalOffset(hip, knee, ankle) {
  const legWidth = Math.max(1, Math.abs(hip.x - ankle.x));
  return (Math.abs(knee.x - (hip.x + ankle.x) / 2) / legWidth) * 40;
}

function inwardKneeDrift(hip, knee) {
  return Math.abs(knee.x - hip.x) * 0.08;
}
