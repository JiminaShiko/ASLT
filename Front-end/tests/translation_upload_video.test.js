// Regression: uploading a video to Upload Media read the clip's first frame.
// TranslationsTesting/test.mp4 starts on an empty lead-in frame (no hand), so
// /api/predict-photo answered hand_found=false and the page said
// "No sign detected." even though the sign is held later in the clip.

import { expect, test } from "bun:test";
import { fileURLToPath } from "node:url";

const PAGE = fileURLToPath(new URL("../user_homepage/translation.html", import.meta.url));

function createHarness(signAt = () => "A") {
  const elements = new Map();
  const listeners = new Map();
  const calls = [];
  const payloads = [];
  let drawnAt = null;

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
      videoWidth: 1280,
      videoHeight: 720,
      clientWidth: 640,
      clientHeight: 480,
      readyState: 4,
      duration: 2.4,
      srcObject: null,
      selectedOptions: [{ disabled: false }],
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
      removeEventListener(type, fn) {
        const byType = listeners.get(el);
        if (!byType || !byType.has(type)) return;
        byType.set(type, byType.get(type).filter((item) => item !== fn));
      },
      setAttribute() {},
      removeAttribute() {},
      getAttribute: () => null,
      focus() {},
      appendChild() {},
      replaceChildren() {},
      insertBefore() {},
      remove() {},
      contains: () => false,
      closest: () => null,
      querySelector: (sel) => (sel === ".mode-switcher-slot"
        ? element(id + "-slot") : null),
      querySelectorAll: () => [],
      getContext: () => ctx,
      toBlob: (cb) => cb(new Blob(["jpeg"], { type: "image/jpeg" })),
      toDataURL: () => "data:image/jpeg;base64,AAAA",
      click() {
        fire(el, "click", {});
      }
    };
    elements.set(id, el);
    return el;
  }

  const ctx = new Proxy({}, { get: () => () => {} });

  globalThis.HTMLVideoElement = class HTMLVideoElement {};
  globalThis.HTMLImageElement = class HTMLImageElement {};

  const values = {
    "profile-live": "all", "backend-live": "torch", "conf-live": "0.7",
    "margin-live": "0.1", "vote-live": "7", "hold-live": "0.5",
    "pair-custom-live": "", "recover-live": "2", "recover-every-live": "5",
    "recover-conf-live": "0.3", "jz-live": "", "calibrate-reps-live": "3",
    "word-conf-live": "0.6", "word-margin-live": "0.15", "word-stride-live": "1",
    "number-conf-live": "0.7", "number-margin-live": "0.1",
    "number-vote-live": "7", "number-hold-live": "0.5",
    "camera-size-live": "640x480", "camera-live": "", "upload-model": "letters"
  };
  for (const [id, value] of Object.entries(values)) element(id).value = value;
  for (const id of ["landmarks-live", "pairs-live", "motion-live", "recover-flip-live"]) {
    element(id).checked = true;
  }

  function fire(el, type, event) {
    const byType = listeners.get(el) || new Map();
    (byType.get(type) || []).forEach((fn) => fn(event || {}));
  }

  const cam = element("cam");
  const reply = (body, ok = true) => ({
    ok,
    status: ok ? 200 : 500,
    url: "",
    text: async () => JSON.stringify(body),
    json: async () => body,
    blob: async () => new Blob([JSON.stringify(body)])
  });

  globalThis.window = globalThis;
  globalThis.document = {
    hidden: false,
    getElementById: (id) => element(id),
    createElement: (tag) => {
      const el = element("created-" + tag);
      if (tag === "video") {
        // 2.4 s clip paused on its first (hand-free) frame.
        Object.setPrototypeOf(el, globalThis.HTMLVideoElement.prototype);
        let time = 0;
        Object.defineProperty(el, "currentTime", {
          get: () => time,
          set: (value) => {
            time = value;
            fire(el, "seeked", {});
          }
        });
      }
      if (tag === "canvas") {
        el.getContext = () => ({
          drawImage: (source) => { drawnAt = source.currentTime; }
        });
        el.toDataURL = () => "frame:" + drawnAt;
      }
      return el;
    },
    querySelector: (sel) => element("selector" + sel),
    querySelectorAll: () => [],
    addEventListener() {},
    body: element("body")
  };
  globalThis.location = { protocol: "http:", port: "5000", origin: "http://localhost:5000" };
  globalThis.navigator = {
    mediaDevices: {
      enumerateDevices: async () => [],
      getUserMedia: async () => {
        cam.videoWidth = 640;
        cam.videoHeight = 480;
        return { getTracks: () => [] };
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

  globalThis.fetch = async (url, options) => {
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
    if (path === "/api/predict-photo") {
      const payload = JSON.parse(options.body);
      payloads.push(payload);
      const time = Number(String(payload.image).replace("frame:", ""));
      const text = signAt(time);
      if (!text) {
        return reply({ text: "nothing", confidence: 1, hand_found: false, top_predictions: [] });
      }
      return reply({
        text, confidence: 0.9, hand_found: true,
        top_predictions: [{ text, confidence: 0.9 }]
      });
    }
    if (path === "/api/search-history") return reply({ items: [] });
    return reply({});
  };

  return { element, fire, cam, calls, payloads };
}

async function waitFor(condition, timeout = 2000) {
  const started = performance.now();
  while (performance.now() - started < timeout) {
    if (condition()) return;
    await Bun.sleep(10);
  }
  throw new Error("Timed out waiting for the upload result");
}

async function uploadClip(harness) {
  const html = await Bun.file(PAGE).text();
  const script = html.split("<script>")[1].split("</script>")[0];
  new Function(script)();

  const fileVideo = harness.element("file-video");
  fileVideo.files = [new File(["clip"], "test.mp4", { type: "video/mp4" })];
  harness.fire(fileVideo, "change");

  await waitFor(() => harness.calls.includes("/api/predict-photo"));
  await waitFor(() => harness.element("upload-result").innerHTML !== "");
  return harness.element("upload-result").innerHTML;
}

test("an uploaded video is read from a later frame, not its empty first frame", async () => {
  // The clip opens on 0.5 s with no hand; the sign is held after that.
  const result = await uploadClip(createHarness((time) => (time < 0.5 ? "" : "A")));
  expect(result).not.toContain("No sign detected");
  expect(result).toContain("A");
});

test("a clip with several held signs returns the whole sequence once each", async () => {
  const harness = createHarness((time) => {
    if (time < 0.5) return "";
    return time < 1.2 ? "A" : "B";
  });
  const result = await uploadClip(harness);
  expect(result).toContain("AB");
  expect(result).not.toContain("AABB");
});

test("the same sign signed again after a pause is kept", async () => {
  const result = await uploadClip(createHarness((time) => {
    if (time < 0.5) return "";
    return time >= 1.2 && time < 1.6 ? "" : "A";
  }));
  expect(result).toContain("AA");
});

test("sampled frames do not write one translation row each", async () => {
  const harness = createHarness();
  await uploadClip(harness);
  expect(harness.payloads.length).toBeGreaterThan(1);
  expect(harness.payloads.every((payload) => payload.record === false)).toBe(true);
});
