// Regression: switching the webcam model (Letters -> Words -> Letters) must not
// discard the letters frames the in-page tracker sends afterwards.
//
// The page has two run counters: trackRunId for the tracker loop and liveRunId
// for the live session. They only match until the first model switch; every
// letters response is then dropped as stale, so the page looks dead until a
// refresh resets both counters.

import { expect, test } from "bun:test";
import { fileURLToPath } from "node:url";

const PAGE = fileURLToPath(new URL("../user_homepage/translation.html", import.meta.url));

function deferred() {
  let resolve;
  const promise = new Promise((r) => { resolve = r; });
  return { promise, resolve };
}

function createHarness() {
  const elements = new Map();
  const ctx = new Proxy({}, { get: () => () => {} });
  const listeners = new Map();
  const logo = { stopped: false, getTracks: () => [{ stop: () => { logo.stopped = true; } }] };

  function element(id) {
    if (elements.has(id)) return elements.get(id);
    const classes = new Set();
    const el = {
      id,
      hidden: false,
      disabled: false,
      checked: false,
      value: "",
      textContent: "",
      innerHTML: "",
      dataset: {},
      style: {},
      files: [],
      width: 0,
      height: 0,
      videoWidth: 640,
      videoHeight: 480,
      clientWidth: 640,
      clientHeight: 480,
      readyState: 4,
      srcObject: null,
      classList: {
        add: (...names) => names.forEach((name) => classes.add(name)),
        remove: (...names) => names.forEach((name) => classes.delete(name)),
        contains: (name) => classes.has(name),
        toggle: (name, force) => {
          const on = force === undefined ? !classes.has(name) : Boolean(force);
          if (on) classes.add(name); else classes.delete(name);
          return on;
        }
      },
      addEventListener(type, fn) {
        if (!listeners.has(el)) listeners.set(el, new Map());
        const byType = listeners.get(el);
        if (!byType.has(type)) byType.set(type, []);
        byType.get(type).push(fn);
      },
      setAttribute() {},
      removeAttribute() {},
      getAttribute: () => null,
      focus() {},
      appendChild() {},
      replaceChildren() {},
      insertBefore() {},
      remove() {},
      querySelector: (sel) => (sel === ".mode-switcher-slot"
        ? element(id + "-slot") : null),
      querySelectorAll: () => [],
      getContext: () => ctx,
      toBlob: (cb) => cb(new Blob(["jpeg"], { type: "image/jpeg" })),
      toDataURL: () => "data:image/jpeg;base64,AAAA",
      click() {
        const byType = listeners.get(el) || new Map();
        (byType.get("click") || []).forEach((fn) => fn({}));
      }
    };
    elements.set(id, el);
    return el;
  }

  const values = {
    "profile-live": "all", "backend-live": "torch", "conf-live": "0.7",
    "margin-live": "0.1", "vote-live": "7", "hold-live": "0.5",
    "pair-custom-live": "", "recover-live": "2", "recover-every-live": "5",
    "recover-conf-live": "0.3", "jz-live": "", "calibrate-reps-live": "3",
    "word-conf-live": "0.6", "word-margin-live": "0.15", "word-stride-live": "1",
    "number-conf-live": "0.7", "number-margin-live": "0.1",
    "number-vote-live": "7", "number-hold-live": "0.5",
    "camera-size-live": "640x480", "camera-live": ""
  };
  for (const [id, value] of Object.entries(values)) element(id).value = value;
  for (const id of ["landmarks-live", "pairs-live", "motion-live", "recover-flip-live"]) {
    element(id).checked = true;
  }

  const modelButtons = ["letters", "words", "numbers"].map((model) => {
    const button = element("model-" + model);
    button.dataset.model = model;
    button.disabled = model !== "letters";
    return button;
  });

  const cam = element("cam");
  const calls = [];
  let lettersFrames = 0;

  const reply = (body, ok = true, status = 200) => ({
    ok,
    status,
    url: "",
    text: async () => JSON.stringify(body),
    json: async () => body,
    blob: async () => new Blob([JSON.stringify(body)])
  });

  globalThis.window = globalThis;
  globalThis.document = {
    hidden: false,
    getElementById: (id) => element(id),
    createElement: (tag) => element("created-" + tag),
    querySelector: (sel) => element("selector" + sel),
    querySelectorAll: (sel) => (sel.includes("model-mode-btn") ? modelButtons : []),
    addEventListener() {},
    body: element("body")
  };
  globalThis.location = { protocol: "http:", port: "5000", origin: "http://localhost:5000" };
  globalThis.navigator = {
    mediaDevices: {
      getUserMedia: async () => {
        cam.videoWidth = 640;
        cam.videoHeight = 480;
        return logo;
      }
    }
  };
  globalThis.localStorage = {
    getItem: () => null,
    setItem() {}
  };
  globalThis.Image = class {
    set src(value) {
      this._src = value;
      if (this.onerror) setTimeout(() => this.onerror(), 0);
    }
  };
  globalThis.__fakeVision = {
    FilesetResolver: { forVisionTasks: async () => ({}) },
    HandLandmarker: {
      createFromOptions: async () => ({
        detectForVideo: () => ({
          landmarks: [Array.from({ length: 21 }, (_, i) => [0.5, 0.5 - i * 0.01, 0])]
        })
      })
    }
  };

  globalThis.fetch = async (url) => {
    const path = String(url).split("?")[0].replace(/^https?:\/\/[^/]+/, "");
    calls.push(path);
    if (path === "/api/health") {
      return reply({
        profiles: ["all"],
        default_profile: "all",
        default_settings: {},
        word_model: { available: true },
        number_model: { available: true }
      });
    }
    if (path.endsWith("/live/start")) {
      return reply({ session_id: path.replace(/\W+/g, "-") });
    }
    if (path.endsWith("/live/stop")) return reply({ text: "", notes: [] });
    if (path === "/api/live/frame") {
      lettersFrames += 1;
      return reply({
        letter: "H",
        confidence: 0.99,
        hand_found: true,
        text: "HELLO",
        text_version: lettersFrames,
        top_predictions: [{ text: "H", confidence: 0.99 }],
        fps: 30,
        frame_ms: 1,
        frames: lettersFrames,
        hands: lettersFrames
      });
    }
    if (path === "/api/words/live/frame") {
      return reply({ state: "REST", display: "", top3: [], text: "", hint: "" });
    }
    if (path === "/api/search-history") return reply({ items: [] });
    return reply({});
  };

  return { element, modelButtons, cam, camMain: element("cam-main-circle"), calls, frames: () => lettersFrames };
}

async function waitFor(condition, timeout = 2000) {
  const started = performance.now();
  while (performance.now() - started < timeout) {
    if (condition()) return;
    await Bun.sleep(10);
  }
  throw new Error("Timed out waiting for the live page");
}

test("letters keep updating after switching to words and back", async () => {
  const harness = createHarness();
  const html = await Bun.file(PAGE).text();
  let script = html.split("<script>")[1].split("</script>")[0];
  // The real page loads MediaPipe from a CDN; the fake tracker stands in.
  script = script.replace(
    'await import(VISION_URL + "/vision_bundle.mjs")',
    "globalThis.__fakeVision"
  );
  new Function(script)();

  await waitFor(() => !harness.modelButtons[1].disabled);

  harness.camMain.click(); // start camera + live letters
  await waitFor(() => harness.calls.includes("/api/live/start"));
  await waitFor(() => harness.frames() >= 2);

  harness.modelButtons[1].click(); // Words
  await waitFor(() => harness.calls.includes("/api/words/live/start"));

  harness.modelButtons[0].click(); // back to Letters
  await waitFor(() => harness.calls.filter((p) => p === "/api/live/start").length >= 2);
  const before = harness.frames();
  await waitFor(() => harness.frames() > before);
  await Bun.sleep(80);

  expect(harness.element("live-text").textContent).toBe("HELLO");

  harness.camMain.click(); // stop the timers before the test ends
  await Bun.sleep(80);
});
