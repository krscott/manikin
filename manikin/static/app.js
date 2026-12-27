import * as THREE from "three";
import { OrbitControls } from "/static/vendor/three/OrbitControls.js";
import { openCamera, request, sleep } from "/static/cameras.js";

const COLORS = { L: "#3b82f6", R: "#f97316", C: "#e5e7eb" };
const MAX_CLIP_SECONDS = 60;
const MAX_VIDEO_BYTES = 2 * 1024 ** 3;
const POLL_MS = 1000;

const $ = (id) => document.getElementById(id);
const sections = ["capture", "cameras", "trim", "processing", "preview", "saved", "failed"];

// The item being trimmed, processed, or previewed:
// { kind: "pose" | "animation", id, preview, file?, clipUrl? }
let current = null;
let viewer = null;
let player = null; // Keeps an animation's overlay, 3D view, and slider in step.
// { file, url, start, end, duration, recording? }; a two-camera recording's
// { id, sent, sending }: see `openCamera`.
let trim = null;
let camera = null; // This device as one of two cameras.
let upload = null; // The XMLHttpRequest sending a video, so it can be cancelled.

function show(name) {
  for (const s of sections) $(s).hidden = s !== name;
  if (name !== "preview") {
    player?.dispose();
    player = null;
    viewer?.dispose(); // Release the WebGL context once the preview is gone.
    viewer = null;
  }
  if (name !== "cameras") {
    camera?.close();
    camera = null;
  }
  if (name !== "trim" && trim) {
    clearVideo($("trim-video"));
    URL.revokeObjectURL(trim.url);
    trim = null;
  }
}

// Stop playback and release the media, which removing `src` alone doesn't do.
function clearVideo(video) {
  video.pause();
  video.removeAttribute("src");
  video.load();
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
  current = null;
  $("error-text").textContent = message;
  show("failed");
}

async function refreshModelNote() {
  try {
    const status = await (await fetch("/api/status")).json();
    showCameraAccess(status.https_url);
    $("model-note").textContent = status.model_loaded
      ? ""
      : "The model loads with the first photo or video, which takes a few extra seconds.";
    return status.model_loaded;
  } catch {
    return true;
  }
}

// `video` adds Back and Cancel video, for a video upload or job.
function showProcessing(text, progress = null, video = false) {
  $("processing-text").textContent = text;
  $("progress").hidden = progress === null;
  if (progress !== null) $("progress").value = progress;
  $("processing-actions").hidden = !video;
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

// A browser's own recording doesn't say how long it is, so `recording` does.
function startTrim(file, recording = null) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  show("trim");
  const duration = recording?.duration ?? null;
  const end = Math.min(MAX_CLIP_SECONDS, duration ?? MAX_CLIP_SECONDS);
  trim = { file, url, start: 0, end, duration, recording };
  $("trim-upload").textContent = "Animate";
  $("trim-cameras").textContent = "";
  $("trim-error").textContent = "";
  $("trim-upload").disabled = recording !== null;
  const video = $("trim-video");
  video.src = url;
  updateTrim();
  if (recording) followRecording(trim);
}

// Two cameras: this device records, then trims both videos at once.

function showCameraAccess(httpsUrl) {
  // Browsers only offer cameras to pages they consider secure.
  $("camera-roles").hidden = !window.isSecureContext;
  $("camera-https").hidden = window.isSecureContext;
  if (window.isSecureContext) return;
  if (httpsUrl) {
    const link = Object.assign(document.createElement("a"), { href: httpsUrl, textContent: httpsUrl });
    $("camera-https").replaceChildren("Browsers need HTTPS for this. Open ", link, " on both devices.");
  } else {
    $("camera-https").textContent =
      "Browsers need HTTPS for this. See “Two cameras” in manikin's README to set it up.";
  }
}

function useCamera(role) {
  show("cameras");
  camera = openCamera(role, {
    onRecorded: ({ file, ...recording }) => startTrim(file, recording),
  });
}

// Say which videos have arrived, and allow going on with only the main one.
async function followRecording(shown) {
  const { id, sent } = shown.recording;
  const button = $("trim-upload");
  const note = $("trim-cameras");
  note.textContent = "Sending this camera's video…";
  const error = await sent;
  if (trim !== shown) return;
  if (error) {
    $("trim-error").textContent = error;
    note.textContent = "";
    return;
  }
  while (trim === shown) {
    const response = await fetch(`/api/animations/${id}`).catch(() => null);
    if (trim !== shown) return;
    if (response?.status === 404) {
      fail((await response.json()).error);
      return;
    }
    if (response?.ok) {
      const { received } = await response.json();
      if (trim !== shown) return;
      const both = received?.includes("side");
      note.textContent = both ? "Both videos arrived." : "Waiting for the second camera's video…";
      button.textContent = both ? "Animate" : "Don't wait";
      button.disabled = false;
      if (both) return;
    }
    await sleep(POLL_MS);
  }
}

async function animateRecording(shown) {
  const { start, end, recording } = shown;
  $("trim-upload").disabled = true;
  const span = `start=${start.toFixed(3)}&end=${end.toFixed(3)}`;
  try {
    await request(`/api/recordings/${recording.id}/animate?${span}`, { method: "POST" });
    if (trim !== shown) return; // Cancelled meanwhile.
    current = { kind: "animation", id: recording.id };
    followAnimation(current);
  } catch (e) {
    if (trim !== shown) return;
    $("trim-error").textContent = e.message;
    $("trim-upload").disabled = false;
  }
}

function cancelTrim() {
  const recording = trim?.recording;
  recording?.sending.abort();
  restart({ videoStatus: !recording });
  if (recording) dismiss({ kind: "animation", id: recording.id }).then(refreshVideoStatus);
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
  trim.start = Math.max(0, Math.min(t, trim.duration - 0.1));
  if (trim.end <= trim.start || trim.end - trim.start > MAX_CLIP_SECONDS) {
    trim.end = Math.min(trim.duration, trim.start + MAX_CLIP_SECONDS);
  }
  updateTrim();
}

function setTrimEnd() {
  const t = $("trim-video").currentTime;
  trim.end = Math.min(trim.duration, Math.max(t, 0.1));
  if (trim.end <= trim.start || trim.end - trim.start > MAX_CLIP_SECONDS) {
    trim.start = Math.max(0, trim.end - MAX_CLIP_SECONDS);
  }
  updateTrim();
}

function uploadVideo(file, start, end, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = (upload = new XMLHttpRequest());
    xhr.open("POST", `/api/animations?start=${start.toFixed(3)}&end=${end.toFixed(3)}`);
    xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => resolve({ ok: xhr.status < 300, status: xhr.status, body: xhr.response ?? {} });
    xhr.onerror = () => reject(new Error("the upload failed"));
    xhr.onabort = () => resolve(null);
    xhr.onloadend = () => (upload = null);
    xhr.send(file);
  });
}

async function submitVideo() {
  const shown = trim;
  if (shown.recording) {
    animateRecording(shown);
    return;
  }
  if (shown.file.size > MAX_VIDEO_BYTES) {
    $("trim-error").textContent = "The video is larger than 2 GB; choose a shorter one.";
    return;
  }
  // The server takes one video at a time; check before sending a large file.
  $("trim-upload").disabled = true;
  const pending = await fetchVideoStatus();
  if (trim !== shown) return; // Cancelled meanwhile.
  $("trim-upload").disabled = false;
  if (pending && pending.state !== "failed") {
    $("trim-error").textContent =
      "Another video is still being processed or previewed. Cancel, then View it on the start page.";
    return;
  }
  const { file, start, end } = shown;
  showProcessing("Uploading video…", 0, true);
  $("processing-back").hidden = true; // The upload stops if the page is left.
  let result;
  try {
    result = await uploadVideo(file, start, end, (p) => ($("progress").value = p));
  } catch (e) {
    fail(`Could not reach manikin: ${e.message}`);
    return;
  } finally {
    $("processing-back").hidden = false;
  }
  if (result === null) return; // Cancelled.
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
      if (current !== item) return;
      showProcessing(`Reconnecting to manikin… (${e.message})`, null, true);
      await sleep(POLL_MS);
      continue;
    }
    const body = await response.json().catch(() => ({}));
    if (current !== item) return;
    if (!response.ok) {
      fail(body.error || `Request failed (${response.status})`);
      return;
    }
    if (body.state === "failed") {
      dismiss(item);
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
      const text = { uploading: "Receiving video…", trimming: "Trimming video…" }[body.state];
      showProcessing(text ?? "Saving…", null, true);
    }
    await sleep(POLL_MS);
  }
}

async function loadAnimationPreview(item) {
  showProcessing("Loading preview…");
  try {
    const response = await fetch(`${apiPath(item)}/preview`);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
    if (current !== item) return;
    item.preview = body;
    item.clipUrl = `${apiPath(item)}/clip.mp4`;
    showPreview();
  } catch (e) {
    if (current === item) fail(`Could not load the preview: ${e.message}`);
  }
}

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
  $("smoothing").hidden = !animated;
  if (animated) showSmoothings(preview);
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
    // Animation joints have the ground at z = 0; look at the middle of the path.
    const pelvises = frames.filter((f) => f !== null).map((f) => toThree(f.joints.pelvis));
    const center = pelvises.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(pelvises.length);
    viewer = createViewer($("view-3d"), preview.edges, first.joints, { groundY: 0, center });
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

// A dot on the ball of each planted foot.
function drawPlanted(ctx, frame, k) {
  ctx.fillStyle = "#ffffff";
  for (const name of frame.planted) {
    const [x, y] = frame.image_points[name].map((v) => v * k);
    ctx.beginPath();
    ctx.arc(x, y, Math.max(5, ctx.canvas.width / 90), 0, Math.PI * 2);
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
    if (frame) {
      drawSkeleton(ctx, edges, frame.image_points, k);
      drawPlanted(ctx, frame, k);
    }
    updateViewer();
  }

  function updateViewer() {
    const frame = frames[shownFrame];
    if (frame) viewer?.update(frame.joints, preview.smoothings[chosenSmoothing()].shifts[shownFrame]);
    else viewer?.update(null);
  }

  // The clip's frames are at index / fps; seek to the middle of a frame.
  const frameAt = (time) => Math.floor(time * fps + 1e-3);
  const seek = (index) => (video.currentTime = (index + 0.5) / fps);

  // Follow the clock with animation frames rather than video frame callbacks,
  // which stop while the video is hidden behind the 3D tab.
  function watch() {
    callback = requestAnimationFrame(() => {
      showFrame(frameAt(video.currentTime));
      if (!video.paused) watch();
    });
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
  const onLoaded = () => seek(Math.max(shownFrame, 0));

  slider.addEventListener("input", onInput);
  $("play").addEventListener("click", onPlay);
  $("smoothing").addEventListener("change", updateViewer);
  video.addEventListener("play", onPlayState);
  video.addEventListener("pause", onPlayState);
  video.addEventListener("loadeddata", onLoaded, { once: true });
  showFrame(0);
  onPlayState();

  return {
    dispose() {
      if (callback !== null) cancelAnimationFrame(callback);
      slider.removeEventListener("input", onInput);
      $("play").removeEventListener("click", onPlay);
      $("smoothing").removeEventListener("change", updateViewer);
      video.removeEventListener("play", onPlayState);
      video.removeEventListener("pause", onPlayState);
      video.removeEventListener("loadeddata", onLoaded);
      clearVideo(video);
    },
  };
}

function showSmoothings({ smoothings, default_smoothing }) {
  $("smoothings").replaceChildren(
    ...Object.entries(smoothings).map(([value, { label }]) => {
      const input = Object.assign(document.createElement("input"), {
        type: "radio",
        name: "smoothing",
        value,
        checked: value === default_smoothing,
      });
      const text = Object.assign(document.createElement("span"), { textContent: label });
      const choice = document.createElement("label");
      choice.append(input, text);
      return choice;
    }),
  );
}

function chosenSmoothing() {
  return $("smoothing").querySelector(":checked").value;
}

// Pose joints use Blender axes (Z up, subject facing -Y); three.js uses Y up.
function toThree([x, y, z]) {
  return new THREE.Vector3(x, z, -y);
}

// Without `view`, the grid is under the lowest joint and the camera looks at the
// pelvis, which still poses keep at the origin.
function createViewer(container, edges, initialJoints, view = null) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  container.replaceChildren(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#0b0f19");
  scene.add(new THREE.HemisphereLight("#ffffff", "#334155", 2.5));

  const groundY = view?.groundY ?? Math.min(...Object.values(initialJoints).map((p) => toThree(p).y));
  const center = view?.center ?? new THREE.Vector3(0, 0.1, 0);
  const grid = new THREE.GridHelper(4, 16, "#475569", "#1e293b");
  grid.position.set(center.x, groundY, center.z);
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
  camera.position.set(center.x, center.y + 0.1, center.z + 3.2);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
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
    // `shift` moves the whole body, in the joints' axes.
    update(jointsByName, shift = [0, 0, 0]) {
      place(jointsByName);
      body.position.copy(toThree(shift));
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

function dismiss(item) {
  return fetch(apiPath(item), { method: "DELETE" }).catch(() => {});
}

async function discard() {
  const item = current;
  const uploading = upload !== null;
  upload?.abort();
  restart({ videoStatus: false });
  if (item) await dismiss(item);
  // The server notices an aborted upload a moment later; don't offer it.
  if (!uploading) refreshVideoStatus();
}

async function accept() {
  // Retake is disabled too, so a slow save can't land on a newer preview.
  const buttons = [$("accept"), $("retake")];
  for (const b of buttons) b.disabled = true;
  $("accept-error").textContent = "";
  const choices = { name: $("pose-name").value.trim() };
  if (current.kind === "animation") choices.smoothing = chosenSmoothing();
  try {
    const response = await fetch(`${apiPath(current)}/accept`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(choices),
    });
    const body = await response.json().catch(() => ({}));
    if (response.status === 404) {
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

function restart({ videoStatus = true } = {}) {
  current = null;
  for (const id of ["camera-input", "file-input", "record-input", "video-input"]) $(id).value = "";
  show("capture");
  refreshModelNote();
  if (videoStatus) refreshVideoStatus();
  else $("video-status").hidden = true;
}

// The server's video job, or null if there is none or the server is
// unreachable (the next action reports that).
async function fetchVideoStatus() {
  try {
    const status = await (await fetch("/api/animations/current")).json();
    return status.id ? status : null;
  } catch {
    return null;
  }
}

// A video keeps processing on the server while the page is closed or showing
// something else; offer to go back to it.
let videoStatus = null;
async function refreshVideoStatus() {
  $("video-status").hidden = true;
  const status = await fetchVideoStatus();
  if (!status || current || $("capture").hidden) return;
  videoStatus = status;
  const failed = status.state === "failed";
  const recording = status.state === "recording";
  $("video-status-text").textContent = failed
    ? `Your last video failed: ${status.error}`
    : recording
      ? "A two-camera recording is open on its main camera."
      : status.state === "ready"
        ? "Your video is ready to preview."
        : "A video is being processed.";
  $("video-status-view").textContent = failed ? "Dismiss" : recording ? "Discard" : "View";
  $("video-status").hidden = false;
}

function viewVideoStatus() {
  const item = { kind: "animation", id: videoStatus.id };
  $("video-status").hidden = true;
  if (["failed", "recording"].includes(videoStatus.state)) {
    dismiss(item);
    return;
  }
  current = item;
  followAnimation(item);
}

$("camera-input").addEventListener("change", (e) => submitPhoto(e.target.files[0]));
$("file-input").addEventListener("change", (e) => submitPhoto(e.target.files[0]));
$("record-input").addEventListener("change", (e) => startTrim(e.target.files[0]));
$("video-input").addEventListener("change", (e) => startTrim(e.target.files[0]));
$("trim-video").addEventListener("loadedmetadata", (e) => {
  const duration = e.target.duration;
  if (!trim || trim.recording || !Number.isFinite(duration) || duration <= 0) return;
  trim.duration = duration;
  trim.end = Math.min(duration, MAX_CLIP_SECONDS);
  updateTrim();
});
$("trim-video").addEventListener("error", () => {
  if (!trim) return;
  // Some browsers can't play every phone format; the server can still read it.
  if (trim.recording) return;
  $("trim-error").textContent =
    `This browser can't play the video, so the first ${MAX_CLIP_SECONDS} seconds will be used.`;
});
$("set-start").addEventListener("click", setTrimStart);
$("set-end").addEventListener("click", setTrimEnd);
$("trim-cancel").addEventListener("click", cancelTrim);
$("use-main").addEventListener("click", () => useCamera("main"));
$("use-side").addEventListener("click", () => useCamera("side"));
$("camera-leave").addEventListener("click", () => restart());
$("trim-upload").addEventListener("click", submitVideo);
$("cancel-processing").addEventListener("click", discard);
// Leave a video processing on the server and go back to take photos.
$("processing-back").addEventListener("click", () => restart());
$("video-status-view").addEventListener("click", viewVideoStatus);
$("tab-photo").addEventListener("click", () => selectTab("photo"));
$("tab-3d").addEventListener("click", () => selectTab("3d"));
$("retake").addEventListener("click", discard);
$("accept").addEventListener("click", accept);
$("again").addEventListener("click", () => restart());
$("try-again").addEventListener("click", () => restart());

restart();
