// This device as one of two cameras. The main camera starts and stops both; each
// device records to memory and sends its video when done.

const POLL_MS = 250;
const VIEW_MS = 500;
const CLOCK_MS = 1500; // Measuring again must fit in the countdown.
const VIEW_WIDTH = 480;
const CLOCK_SAMPLES = 15;
const RETRY_MS = 2000;
const BITS_PER_SECOND = 8_000_000;

const $ = (id) => document.getElementById(id);
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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

export async function request(url, options) {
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
 * camera, `onRecorded` gets { file, id, duration, sent, sending } after each
 * recording: `sent` resolves to null once the video has arrived, or to an error
 * message. `sending` is an AbortController to stop sending it.
 */
export function openCamera(role, { onRecorded }) {
  const main = role === "main";
  const device = Math.random().toString(36).slice(2);
  const url = `/api/cameras/${role}`;
  const otherUrl = `/api/cameras/${main ? "side" : "main"}/view`;
  let closed = false;
  let stream = null;
  let clockOffset = null;
  let state = "starting"; // Then ready, recording, sending, and ready again.
  // The recording this device takes part in, from its countdown until it stops:
  // { recorder, over }.
  let active = null;
  let handled = null; // The id of the last one.
  let started = null; // The id of one the main camera must discard if it leaves.
  let sending = null; // An AbortController for this device's upload.
  let wakeLock = null;

  const serverNow = () => Date.now() + clockOffset;
  const setStatus = (text) => ($("camera-status").textContent = text);
  const setError = (text) => ($("camera-error").textContent = text);
  // A camera that was unplugged, or could not be switched to, has an ended track.
  const live = () => stream?.getVideoTracks()[0].readyState === "live";
  const reported = () => (state === "ready" && !live() ? "no camera" : state);

  async function openStream(deviceId = null) {
    // Phones can't open one camera while another is in use.
    stream?.getTracks().forEach((track) => track.stop());
    const lens = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: "environment" } };
    const opened = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 }, ...lens },
    });
    if (closed) {
      opened.getTracks().forEach((track) => track.stop());
      return;
    }
    stream?.getTracks().forEach((track) => track.stop());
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

  async function record({ id, start, stop }) {
    const mine = (active = { recorder: null, over: false });
    handled = id;
    if (main) started = id;
    state = "recording";
    // The clocks may have changed since the page opened.
    const usual = () => clockOffset;
    clockOffset = await Promise.race([measureClock().catch(usual), sleep(CLOCK_MS).then(usual)]);
    const chunks = [];
    const recorder = new MediaRecorder(stream, { videoBitsPerSecond: BITS_PER_SECOND });
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const began = new Promise((resolve) => (recorder.onstart = () => resolve(serverNow())));
    const stopped = new Promise((resolve, reject) => {
      recorder.onstop = resolve;
      recorder.onerror = (e) => reject(e.error ?? new Error("the browser stopped recording"));
    });
    await sleep(start - serverNow());
    if (closed || mine.over) {
      discardStarted(); // Over before it began, so there is no video.
      finish();
      return;
    }
    mine.recorder = recorder;
    recorder.start(1000); // Hand over data every second rather than all at the end.
    // Stops by itself if the server can't be reached.
    const limit = setTimeout(stopRecorder, stop - serverNow());
    await stopped.finally(() => clearTimeout(limit));
    active = null;
    if (closed) return;
    // The other camera must stop too if this one stopped by itself.
    if (main) request(`/api/recordings/${id}/stop`, { method: "POST" }).catch(() => {});
    const startedAt = await began;
    const file = new Blob(chunks, { type: chunks[0]?.type || "video/webm" });
    sending = new AbortController();
    const sent = send(id, file, startedAt, sending.signal);
    state = "sending";
    if (main) {
      started = null; // Trimming takes over from here.
      onRecorded({ file, id, duration: (serverNow() - startedAt) / 1000, sent, sending });
      return;
    }
    setError((await sent) ?? "");
    finish();
  }

  function finish() {
    active = null;
    state = "ready";
  }

  function stopRecorder() {
    if (active?.recorder?.state === "recording") active.recorder.stop();
  }

  // Keeps going after the page moves on to trimming, until the server answers.
  async function send(id, file, startedAt, signal) {
    const target = `/api/recordings/${id}/videos/${role}?started=${startedAt}`;
    while (!signal.aborted) {
      try {
        await request(target, { method: "PUT", body: file, signal });
        return null;
      } catch (e) {
        // The main camera may go on without this video, or cancel.
        if (e.status === 404 && !main) return null;
        const unreachable = !e.status || [502, 503, 504].includes(e.status);
        if (!unreachable) return `Could not send the video: ${e.message}`;
        await sleep(RETRY_MS);
      }
    }
    return null;
  }

  function followRecording(recording) {
    // Joining late would record nothing useful.
    const joinable = recording && recording.id !== handled && serverNow() < recording.start + 1000;
    if (joinable && reported() === "ready") {
      record(recording).catch((e) => {
        stopRecorder();
        if (main) discardStarted();
        finish();
        setError(`Recording failed: ${e.message}`);
      });
    }
    if (active && (!recording || recording.id !== handled || serverNow() >= recording.stop)) {
      active.over = true;
      stopRecorder();
    }
  }

  function discardStarted() {
    if (!started) return;
    fetch(`/api/animations/${started}`, { method: "DELETE", keepalive: true }).catch(() => {});
    started = null;
  }

  function describe(other, recording) {
    const underway = state === "recording" && recording;
    if (underway && serverNow() < recording.start) {
      return `Recording in ${Math.ceil((recording.start - serverNow()) / 1000)}…`;
    }
    if (underway) return `Recording: ${Math.floor((serverNow() - recording.start) / 1000)} s`;
    if (state === "starting") return "Starting the camera…";
    if (reported() === "no camera") return "This camera stopped. Choose a camera below.";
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
          body: JSON.stringify({ device, state: reported() }),
        });
        if (closed) return;
        followRecording(recording);
        setStatus(describe(other, recording));
        const recordingNow = state === "recording";
        $("camera-record").textContent = recordingNow ? "Stop" : "Record";
        $("camera-record").disabled = recordingNow
          ? !recording || serverNow() < recording.start
          : !(reported() === "ready" && other === "ready");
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
      if (reported() === "ready" && video.videoWidth) {
        try {
          canvas.width = VIEW_WIDTH;
          canvas.height = Math.round((VIEW_WIDTH * video.videoHeight) / video.videoWidth);
          canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
          const jpeg = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.6));
          await fetch(`${url}/view?device=${device}`, { method: "PUT", body: jpeg });
          const response = await fetch(otherUrl);
          if (response.status === 204) $("other-view").removeAttribute("src");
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
      if (state === "recording") {
        await request(`/api/recordings/${handled}/stop`, { method: "POST" });
      } else {
        const { id } = await request("/api/recordings", { method: "POST" });
        // `record` may have taken it over, or even finished, before this reply.
        if (id !== handled) started = id;
        if (closed) discardStarted();
      }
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

  function leave() {
    discardStarted(); // Left before stopping, so there is nothing to trim.
    fetch(`${url}?device=${device}`, { method: "DELETE", keepalive: true }).catch(() => {});
  }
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
      stopRecorder();
      if (!main) sending?.abort(); // The main camera sends while trimming.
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
