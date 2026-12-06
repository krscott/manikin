import * as THREE from "three";
import { OrbitControls } from "/static/vendor/three/OrbitControls.js";

const COLORS = { L: "#3b82f6", R: "#f97316", C: "#e5e7eb" };
const MAX_CLIP_SECONDS = 60;
const POLL_MS = 1000;

const $ = (id) => document.getElementById(id);
const sections = ["capture", "trim", "processing", "preview", "saved", "failed"];

// The item being trimmed, processed, or previewed:
// { kind: "pose" | "animation", id, preview, file?, clipUrl? }
let current = null;
let viewer = null;
let player = null; // Keeps an animation's overlay, 3D view, and slider in step.
let trim = null; // { file, url, start, end, duration }

function show(name) {
  for (const s of sections) $(s).hidden = s !== name;
  if (name !== "preview") {
    player?.dispose();
    player = null;
    viewer?.dispose(); // Release the WebGL context once the preview is gone.
    viewer = null;
  }
  if (name !== "trim" && trim) {
    $("trim-video").removeAttribute("src");
    URL.revokeObjectURL(trim.url);
    trim = null;
  }
}

function apiPath(item) {
  return item.kind === "pose" ? `/api/poses/${item.id}` : `/api/animations/${item.id}`;
}

function sideColor(name) {
  if (name.includes(".L")) return COLORS.L;
  if (name.includes(".R")) return COLORS.R;
  return COLORS.C;
}

function fail(message) {
  $("error-text").textContent = message;
  show("failed");
}

async function refreshModelNote() {
  try {
    const status = await (await fetch("/api/status")).json();
    $("model-note").textContent = status.model_loaded
      ? ""
      : "The model loads with the first photo or video, which takes a few extra seconds.";
    return status.model_loaded;
  } catch {
    return true;
  }
}

function showProcessing(text, progress = null, cancellable = false) {
  $("processing-text").textContent = text;
  $("progress").hidden = progress === null;
  if (progress !== null) $("progress").value = progress;
  $("cancel-processing").hidden = !cancellable;
  show("processing");
}

// Photos

async function submitPhoto(file) {
  if (!file) return;
  const loaded = await refreshModelNote();
  showProcessing(loaded ? "Estimating pose…" : "Loading the model and estimating pose…");

  const form = new FormData();
  form.append("photo", file);
  let response;
  try {
    response = await fetch("/api/poses", { method: "POST", body: form });
  } catch (e) {
    fail(`Could not reach manikin: ${e.message}`);
    return;
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    fail(body.error || `Request failed (${response.status})`);
    return;
  }
  current = { kind: "pose", id: body.id, preview: body.preview, file };
  showPreview();
}

// Videos: trim on the phone, upload the whole file with the span, then poll.

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = (seconds - m * 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

function startTrim(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  show("trim");
  trim = { file, url, start: 0, end: MAX_CLIP_SECONDS, duration: null };
  $("trim-error").textContent = "";
  const video = $("trim-video");
  video.src = url;
  updateTrim();
}

function updateTrim() {
  const { start, end, duration } = trim;
  const known = duration !== null;
  $("trim-span").textContent = known
    ? `${formatTime(start)} – ${formatTime(end)} · ${(end - start).toFixed(1)} s of ${formatTime(duration)}`
    : `The first ${MAX_CLIP_SECONDS} seconds`;
  $("set-start").disabled = !known;
  $("set-end").disabled = !known;
}

function setTrimStart() {
  const t = $("trim-video").currentTime;
  trim.start = Math.min(t, trim.duration - 0.1);
  if (trim.end <= trim.start || trim.end - trim.start > MAX_CLIP_SECONDS) {
    trim.end = Math.min(trim.duration, trim.start + MAX_CLIP_SECONDS);
  }
  updateTrim();
}

function setTrimEnd() {
  const t = $("trim-video").currentTime;
  trim.end = Math.max(t, 0.1);
  if (trim.end <= trim.start || trim.end - trim.start > MAX_CLIP_SECONDS) {
    trim.start = Math.max(0, trim.end - MAX_CLIP_SECONDS);
  }
  updateTrim();
}

function uploadVideo(file, start, end, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/animations?start=${start.toFixed(3)}&end=${end.toFixed(3)}`);
    xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => resolve({ ok: xhr.status < 300, status: xhr.status, body: xhr.response ?? {} });
    xhr.onerror = () => reject(new Error("the upload failed"));
    xhr.send(file);
  });
}

async function submitVideo() {
  const { file, start, end } = trim;
  await refreshModelNote();
  showProcessing("Uploading video…", 0);
  let result;
  try {
    result = await uploadVideo(file, start, end, (p) => ($("progress").value = p));
  } catch (e) {
    fail(`Could not reach manikin: ${e.message}`);
    return;
  }
  if (!result.ok) {
    fail(result.body.error || `Upload failed (${result.status})`);
    return;
  }
  current = { kind: "animation", id: result.body.id };
  followAnimation(current);
}

async function followAnimation(item) {
  while (current === item) {
    let response;
    try {
      response = await fetch(apiPath(item));
    } catch (e) {
      showProcessing(`Reconnecting to manikin… (${e.message})`, null, true);
      await sleep(POLL_MS);
      continue;
    }
    const body = await response.json().catch(() => ({}));
    if (current !== item) return;
    if (!response.ok) {
      current = null;
      fail(body.error || `Request failed (${response.status})`);
      return;
    }
    if (body.state === "failed") {
      current = null;
      // Clear it so the next visit doesn't show this error again.
      fetch(apiPath(item), { method: "DELETE" }).catch(() => {});
      fail(body.error);
      return;
    }
    if (body.state === "ready") {
      await loadAnimationPreview(item);
      return;
    }
    if (body.state === "estimating" && body.total) {
      const text = body.done
        ? `Estimating frame ${body.done} of ${body.total}…`
        : "Loading the model…";
      showProcessing(text, body.done / body.total, true);
    } else {
      showProcessing(body.state === "uploading" ? "Receiving video…" : "Trimming video…", null, true);
    }
    await sleep(POLL_MS);
  }
}

async function loadAnimationPreview(item) {
  showProcessing("Loading preview…");
  try {
    const response = await fetch(`${apiPath(item)}/preview`);
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
    if (current !== item) return;
    item.preview = body;
    item.clipUrl = `${apiPath(item)}/clip.mp4`;
    showPreview();
  } catch (e) {
    if (current === item) fail(`Could not load the preview: ${e.message}`);
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Preview

async function showPreview() {
  const shown = current;
  const { preview } = shown;
  const animated = shown.kind === "animation";
  show("preview");
  $("pose-name").value = "";
  $("accept-error").textContent = "";
  $("tab-photo").textContent = animated ? "Video" : "Photo";
  $("scrubber").hidden = !animated;
  $("clip").hidden = !animated;
  selectTab("photo");

  const warnings = $("warnings");
  warnings.replaceChildren(
    ...preview.warnings.map((w) => Object.assign(document.createElement("li"), { textContent: w })),
  );

  const canvas = $("overlay");
  const maxWidth = 1280;
  const [width, height] = preview.image_size;
  const scale = Math.min(1, maxWidth / width);
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);

  if (animated) {
    const frames = preview.frames;
    const first = frames.find((f) => f !== null);
    viewer = createViewer($("view-3d"), preview.edges, first.joints);
    player = createPlayer(shown);
    return;
  }

  const bitmap = await createImageBitmap(shown.file, { imageOrientation: "from-image" });
  if (current !== shown) return; // Retaken while the photo was decoding.
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  drawSkeleton(ctx, preview.edges, preview.image_points, canvas.width / width);
  viewer = createViewer($("view-3d"), preview.edges, preview.joints);
}

// Joint pixels refer to the upright image the server decoded.
function drawSkeleton(ctx, edges, imagePoints, k) {
  const pt = (name) => imagePoints[name].map((v) => v * k);
  const width = Math.max(2, ctx.canvas.width / 200);
  ctx.lineCap = "round";
  ctx.lineWidth = width;
  for (const [a, b] of edges) {
    ctx.strokeStyle = sideColor(a + b);
    ctx.beginPath();
    ctx.moveTo(...pt(a));
    ctx.lineTo(...pt(b));
    ctx.stroke();
  }
  for (const name of Object.keys(imagePoints)) {
    const [x, y] = pt(name);
    ctx.fillStyle = sideColor(name);
    ctx.beginPath();
    ctx.arc(x, y, width * 1.3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function createPlayer(item) {
  const { preview, clipUrl } = item;
  const { frames, fps, edges } = preview;
  const video = $("clip");
  const slider = $("frame");
  const canvas = $("overlay");
  const ctx = canvas.getContext("2d");
  const k = canvas.width / preview.image_size[0];
  let shownFrame = -1;
  let callback = null;

  slider.max = String(frames.length - 1);
  slider.value = "0";
  video.src = clipUrl;

  function showFrame(index) {
    index = Math.max(0, Math.min(frames.length - 1, index));
    if (index === shownFrame) return;
    shownFrame = index;
    slider.value = String(index);
    const frame = frames[index];
    $("frame-label").textContent =
      `${formatTime(index / fps)} · ${index + 1}/${frames.length}` + (frame ? "" : " · no person");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (frame) drawSkeleton(ctx, edges, frame.image_points, k);
    viewer?.update(frame?.joints ?? null);
  }

  // The clip's frames are at index / fps; seek to the middle of a frame.
  const frameAt = (time) => Math.floor(time * fps + 1e-3);
  const seek = (index) => (video.currentTime = (index + 0.5) / fps);

  function follow() {
    showFrame(frameAt(video.currentTime));
    if (!video.paused) watch();
  }
  function watch() {
    callback = video.requestVideoFrameCallback
      ? video.requestVideoFrameCallback((_, meta) => {
          showFrame(frameAt(meta.mediaTime));
          if (!video.paused) watch();
        })
      : requestAnimationFrame(follow);
  }

  const onInput = () => {
    video.pause();
    const index = Number(slider.value);
    showFrame(index);
    seek(index);
  };
  const onPlay = () => {
    if (video.paused) {
      if (video.ended || shownFrame >= frames.length - 1) video.currentTime = 0;
      video.play();
    } else {
      video.pause();
    }
  };
  const onPlayState = () => {
    $("play").textContent = video.paused ? "Play" : "Pause";
    if (!video.paused) watch();
  };
  const onLoaded = () => seek(0);

  slider.addEventListener("input", onInput);
  $("play").addEventListener("click", onPlay);
  video.addEventListener("play", onPlayState);
  video.addEventListener("pause", onPlayState);
  video.addEventListener("loadeddata", onLoaded, { once: true });
  showFrame(0);
  onPlayState();

  return {
    dispose() {
      video.pause();
      if (callback !== null) {
        video.cancelVideoFrameCallback?.(callback);
        cancelAnimationFrame(callback);
      }
      slider.removeEventListener("input", onInput);
      $("play").removeEventListener("click", onPlay);
      video.removeEventListener("play", onPlayState);
      video.removeEventListener("pause", onPlayState);
      video.removeEventListener("loadeddata", onLoaded);
      video.removeAttribute("src");
      video.load();
    },
  };
}

// Pose joints use Blender axes (Z up, subject facing -Y); three.js uses Y up.
function toThree([x, y, z]) {
  return new THREE.Vector3(x, z, -y);
}

function createViewer(container, edges, initialJoints) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  container.replaceChildren(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#0b0f19");
  scene.add(new THREE.HemisphereLight("#ffffff", "#334155", 2.5));

  const minY = Math.min(...Object.values(initialJoints).map((p) => toThree(p).y));
  const grid = new THREE.GridHelper(3, 12, "#475569", "#1e293b");
  grid.position.y = minY;
  scene.add(grid);

  const materials = {};
  const material = (color) =>
    (materials[color] ??= new THREE.MeshStandardMaterial({ color, roughness: 0.6 }));
  const body = new THREE.Group();
  scene.add(body);
  // Unit-length bones, stretched and aimed on each update.
  const bone = new THREE.CylinderGeometry(0.018, 0.018, 1, 10);
  const bones = edges.map(([a, b]) => {
    const mesh = new THREE.Mesh(bone, material(sideColor(a + b)));
    body.add(mesh);
    return { a, b, mesh };
  });
  const sphere = new THREE.SphereGeometry(0.03, 12, 8);
  const spheres = Object.keys(initialJoints).map((name) => {
    const mesh = new THREE.Mesh(sphere, material(sideColor(name)));
    body.add(mesh);
    return { name, mesh };
  });

  const up = new THREE.Vector3(0, 1, 0);
  function place(jointsByName) {
    body.visible = jointsByName !== null;
    if (!jointsByName) return;
    const joints = Object.fromEntries(
      Object.entries(jointsByName).map(([name, p]) => [name, toThree(p)]),
    );
    for (const { a, b, mesh } of bones) {
      const start = joints[a];
      const end = joints[b];
      mesh.scale.set(1, start.distanceTo(end), 1);
      mesh.position.copy(start).add(end).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(up, end.clone().sub(start).normalize());
    }
    for (const { name, mesh } of spheres) mesh.position.copy(joints[name]);
  }
  place(initialJoints);

  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 50);
  camera.position.set(0, 0.2, 3.2);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.1, 0);
  controls.update();

  // Draw on demand: when the view is resized (including when its tab is shown,
  // since hidden views measure 0x0), when the user orbits, and on updates.
  const render = () => renderer.render(scene, camera);
  const observer = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = container;
    if (w === 0 || h === 0) return;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    render();
  });
  observer.observe(container);
  controls.addEventListener("change", render);

  return {
    update(jointsByName) {
      place(jointsByName);
      if (!container.hidden) render();
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      bone.dispose();
      sphere.dispose();
      grid.geometry.dispose();
      for (const m of Object.values(materials)) m.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      container.replaceChildren();
    },
  };
}

function selectTab(name) {
  $("tab-photo").setAttribute("aria-selected", String(name === "photo"));
  $("tab-3d").setAttribute("aria-selected", String(name === "3d"));
  $("view-photo").hidden = name !== "photo";
  $("view-3d").hidden = name !== "3d";
}

async function discard() {
  if (current) {
    fetch(apiPath(current), { method: "DELETE" }).catch(() => {});
  }
  current = null;
  restart();
}

async function accept() {
  // Retake is disabled too, so a slow save can't land on a newer preview.
  const buttons = [$("accept"), $("retake")];
  for (const b of buttons) b.disabled = true;
  $("accept-error").textContent = "";
  try {
    const response = await fetch(`${apiPath(current)}/accept`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("pose-name").value.trim() }),
    });
    const body = await response.json().catch(() => ({}));
    if (response.status === 404) {
      current = null;
      fail(body.error || "This preview is no longer waiting; take it again");
      return;
    }
    if (!response.ok) {
      // The server keeps it, so stay here and let the user retry.
      $("accept-error").textContent = body.error || `Saving failed (${response.status})`;
      return;
    }
    current = null;
    $("saved-name").textContent = body.saved;
    show("saved");
  } catch (e) {
    $("accept-error").textContent = `Could not reach manikin: ${e.message}`;
  } finally {
    for (const b of buttons) b.disabled = false;
  }
}

function restart() {
  for (const id of ["camera-input", "file-input", "record-input", "video-input"]) $(id).value = "";
  show("capture");
  refreshModelNote();
}

// A video keeps processing on the server while the page is closed; pick it up.
async function resume() {
  try {
    const status = await (await fetch("/api/animations/current")).json();
    if (!status.id || current) return;
    current = { kind: "animation", id: status.id };
    followAnimation(current);
  } catch {
    // Stay on the capture page; the server is unreachable or busy.
  }
}

$("camera-input").addEventListener("change", (e) => submitPhoto(e.target.files[0]));
$("file-input").addEventListener("change", (e) => submitPhoto(e.target.files[0]));
$("record-input").addEventListener("change", (e) => startTrim(e.target.files[0]));
$("video-input").addEventListener("change", (e) => startTrim(e.target.files[0]));
$("trim-video").addEventListener("loadedmetadata", (e) => {
  const duration = e.target.duration;
  if (!trim || !Number.isFinite(duration)) return;
  trim.duration = duration;
  trim.end = Math.min(duration, MAX_CLIP_SECONDS);
  updateTrim();
});
$("trim-video").addEventListener("error", () => {
  if (!trim) return;
  // Some browsers can't play every phone format; the server can still read it.
  $("trim-error").textContent =
    `This browser can't play the video, so the first ${MAX_CLIP_SECONDS} seconds will be used.`;
});
$("set-start").addEventListener("click", setTrimStart);
$("set-end").addEventListener("click", setTrimEnd);
$("trim-cancel").addEventListener("click", restart);
$("trim-upload").addEventListener("click", submitVideo);
$("cancel-processing").addEventListener("click", discard);
$("tab-photo").addEventListener("click", () => selectTab("photo"));
$("tab-3d").addEventListener("click", () => selectTab("3d"));
$("retake").addEventListener("click", discard);
$("accept").addEventListener("click", accept);
$("again").addEventListener("click", restart);
$("try-again").addEventListener("click", restart);

restart();
resume();
