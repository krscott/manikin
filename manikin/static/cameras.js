// This device as one of two cameras. The main camera starts and stops both; each
// device records to memory and sends its video when done.

const POLL_MS = 250;
const VIEW_MS = 500;
const VIEW_WIDTH = 480;
const CLOCK_SAMPLES = 15;
const UPLOAD_ATTEMPTS = 5;
const BITS_PER_SECOND = 8_000_000;

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Milliseconds to add to this device's clock to get the server's. The reply that
// took the least time bounds the error best.
async function measureClock() {
  let best = { delay: Infinity, offset: 0 };
  for (let i = 0; i < CLOCK_SAMPLES; i++) {
    const sent = performance.now();
    const { now } = await (await fetch("/api/clock")).json();
    const delay = performance.now() - sent;
    if (delay < best.delay) best = { delay, offset: now + delay / 2 - Date.now() };
  }
  return best.offset;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = response.status === 204 ? null : await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Object.assign(new Error(body.error || `Request failed (${response.status})`), {
      status: response.status,
    });
  }
  return body;
}

/**
 * Show this device's camera and follow the server until closed. On the main
 * camera, `onRecorded` gets { file, id, duration, sent } after each recording:
 * `sent` resolves to null once the video has arrived, or to an error message.
 */
export function openCamera(role, { onRecorded }) {
  const main = role === "main";
  const device = Math.random().toString(36).slice(2);
  const url = `/api/cameras/${role}`;
  const otherUrl = `/api/cameras/${main ? "side" : "main"}/view`;
  let closed = false;
  let stream = null;
  let clockOffset = null;
  let state = "starting"; // Reported to the server: ready, recording, sending.
  let recorder = null;
  let handled = null; // The last recording this device took part in.
  let wakeLock = null;

  const serverNow = () => Date.now() + clockOffset;
  const setStatus = (text) => ($("camera-status").textContent = text);
  const setError = (text) => ($("camera-error").textContent = text);

  async function openStream(deviceId = null) {
    stream?.getTracks().forEach((track) => track.stop());
    const lens = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: "environment" } };
    const opened = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 }, ...lens },
    });
    if (closed) {
      opened.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = opened;
    $("own-view").srcObject = stream;
    const used = stream.getVideoTracks()[0].getSettings().deviceId;
    // Names are only available once the user has allowed the camera.
    const lenses = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    $("lens").replaceChildren(
      ...lenses.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === used)),
    );
  }

  async function keepAwake() {
    if (document.hidden || closed) return;
    // Refused in some power-saving modes; recording still works.
    wakeLock = await navigator.wakeLock?.request("screen").catch(() => null);
    if (closed) wakeLock?.release();
  }

  async function record({ id, start }) {
    handled = id;
    state = "recording";
    const chunks = [];
    const recording = new MediaRecorder(stream, { videoBitsPerSecond: BITS_PER_SECOND });
    recording.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const started = new Promise((resolve) => (recording.onstart = () => resolve(serverNow())));
    const stopped = new Promise((resolve, reject) => {
      recording.onstop = resolve;
      recording.onerror = (e) => reject(e.error ?? new Error("the browser stopped recording"));
    });
    await sleep(start - serverNow());
    if (closed) return;
    recorder = recording;
    recorder.start(1000); // Hand over data every second rather than all at the end.
    await stopped;
    recorder = null;
    if (closed) return;
    const startedAt = await started;
    const file = new Blob(chunks, { type: chunks[0]?.type || "video/webm" });
    const sent = send(id, file, startedAt);
    state = "sending";
    if (main) {
      onRecorded({ file, id, duration: (serverNow() - startedAt) / 1000, sent });
      return;
    }
    setError((await sent) ?? "");
    state = "ready";
  }

  // Keeps going after the page moves on to trimming.
  async function send(id, file, startedAt) {
    const target = `/api/recordings/${id}/videos/${role}?started=${startedAt}`;
    for (let attempt = 1; ; attempt++) {
      try {
        await request(target, { method: "PUT", body: file });
        return null;
      } catch (e) {
        // The main camera may go on without this video, or cancel.
        if (e.status === 404 && !main) return null;
        if (e.status || attempt === UPLOAD_ATTEMPTS) return `Could not send the video: ${e.message}`;
        await sleep(1000 * attempt);
      }
    }
  }

  function followRecording(recording) {
    if (recording && recording.id !== handled && stream && state === "ready") {
      // Joining late would record nothing useful.
      if (serverNow() < recording.start + 1000) {
        record(recording).catch((e) => {
          recorder = null;
          state = "ready";
          setError(`Recording failed: ${e.message}`);
        });
      }
    }
    const over = !recording || recording.id !== handled || serverNow() >= recording.stop;
    if (recorder?.state === "recording" && over) recorder.stop();
  }

  function describe(other, recording) {
    const live = state === "recording" && recording;
    if (live && serverNow() < recording.start) {
      return `Recording in ${Math.ceil((recording.start - serverNow()) / 1000)}…`;
    }
    if (live) return `Recording: ${Math.floor((serverNow() - recording.start) / 1000)} s`;
    if (state === "starting") return "Starting the camera…";
    if (state === "sending") return "Sending the video. Keep this page open…";
    if (!other) {
      return main
        ? "On your other device, open this page and tap Second camera."
        : "Waiting for the main camera.";
    }
    if (!main) return "Ready. The main camera controls this one.";
    if (other !== "ready") return "Waiting for the second camera…";
    return "Ready. Check that the whole body is in both views.";
  }

  async function follow() {
    while (!closed) {
      try {
        const { other, recording } = await request(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ device, state }),
        });
        if (closed) return;
        followRecording(recording);
        setStatus(describe(other, recording));
        const live = state === "recording";
        $("camera-record").textContent = live ? "Stop" : "Record";
        $("camera-record").disabled = live
          ? !recording || serverNow() < recording.start
          : !(state === "ready" && other === "ready");
        $("lens").disabled = state !== "ready";
      } catch (e) {
        if (closed) return;
        setStatus(e.status ? e.message : "Reconnecting to manikin…");
        $("camera-record").disabled = true;
      }
      await sleep(POLL_MS);
    }
  }

  // Small pictures for checking the framing from the other device.
  async function shareViews() {
    const canvas = document.createElement("canvas");
    const video = $("own-view");
    let shown = null;
    while (!closed) {
      if (state === "ready" && video.videoWidth) {
        try {
          canvas.width = VIEW_WIDTH;
          canvas.height = Math.round((VIEW_WIDTH * video.videoHeight) / video.videoWidth);
          canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
          const jpeg = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.6));
          await fetch(`${url}/view`, { method: "PUT", body: jpeg });
          const response = await fetch(otherUrl);
          if (response.status === 200) {
            const next = URL.createObjectURL(await response.blob());
            $("other-view").src = next;
            await $("other-view").decode().catch(() => {});
            if (shown) URL.revokeObjectURL(shown);
            shown = next;
          }
        } catch {
          // `follow` reports a lost connection.
        }
      }
      await sleep(VIEW_MS);
    }
    if (shown) URL.revokeObjectURL(shown);
  }

  async function toggle() {
    $("camera-record").disabled = true; // Until the next report.
    setError("");
    try {
      await request(state === "recording" ? `/api/recordings/${handled}/stop` : "/api/recordings", {
        method: "POST",
      });
    } catch (e) {
      setError(e.message);
    }
  }

  async function changeLens() {
    try {
      await openStream($("lens").value);
    } catch (e) {
      setError(`Could not open that camera: ${e.message}`);
    }
  }

  async function begin() {
    setStatus("Starting the camera…");
    try {
      await openStream();
    } catch (e) {
      setStatus("");
      setError(`Could not open the camera: ${e.message}. Allow camera access and try again.`);
      return;
    }
    try {
      clockOffset = await measureClock();
    } catch (e) {
      setError(`Could not reach manikin: ${e.message}`);
      return;
    }
    if (closed) return;
    state = "ready";
    follow();
    shareViews();
  }

  const leave = () => fetch(`${url}?device=${device}`, { method: "DELETE", keepalive: true }).catch(() => {});
  setError("");
  $("lens").replaceChildren();
  $("other-view").removeAttribute("src");
  $("other-figure").querySelector("figcaption").textContent = main ? "Second camera" : "Main camera";
  $("camera-record").hidden = !main;
  $("camera-record").textContent = "Record";
  $("camera-record").disabled = true;
  $("camera-record").addEventListener("click", toggle);
  $("lens").addEventListener("change", changeLens);
  document.addEventListener("visibilitychange", keepAwake);
  window.addEventListener("pagehide", leave);
  keepAwake();
  begin();

  return {
    close() {
      closed = true;
      if (main && state === "recording") {
        // Left before stopping, so there is nothing to trim.
        fetch(`/api/animations/${handled}`, { method: "DELETE" }).catch(() => {});
      }
      if (recorder?.state === "recording") recorder.stop();
      stream?.getTracks().forEach((track) => track.stop());
      $("own-view").srcObject = null;
      wakeLock?.release();
      $("camera-record").removeEventListener("click", toggle);
      $("lens").removeEventListener("change", changeLens);
      document.removeEventListener("visibilitychange", keepAwake);
      window.removeEventListener("pagehide", leave);
      leave();
    },
  };
}
