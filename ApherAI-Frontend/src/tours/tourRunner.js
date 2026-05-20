import { driver } from "driver.js";
import "driver.js/dist/driver.css";

let activeDriver = null;

export function destroyActiveTour() {
  if (activeDriver) {
    try { activeDriver.destroy(); } catch (_) {}
    activeDriver = null;
  }
}

export function waitForElement(selector, timeout = 6000) {
  return new Promise((resolve, reject) => {
    const el = document.querySelector(selector);
    if (el) { resolve(el); return; }
    const obs = new MutationObserver(() => {
      const found = document.querySelector(selector);
      if (found) { obs.disconnect(); resolve(found); }
    });
    obs.observe(document.body, { childList: true, subtree: true });
    setTimeout(() => { obs.disconnect(); reject(new Error(`Tour element not found: ${selector}`)); }, timeout);
  });
}

export function filterExistingSteps(steps) {
  return steps.filter((s) => {
    if (!s.element) return true;
    return document.querySelector(s.element) !== null;
  });
}

export function startTour(steps, options = {}) {
  destroyActiveTour();
  const live = filterExistingSteps(steps);
  if (!live.length) return null;

  activeDriver = driver({
    animate: true,
    showProgress: true,
    progressText: "{{current}} / {{total}}",
    showButtons: ["next", "prev", "close"],
    nextBtnText: "Next →",
    prevBtnText: "← Back",
    doneBtnText: "Done ✓",
    overlayColor: "rgba(15, 23, 42, 0.6)",
    smoothScroll: true,
    allowClose: true,
    ...options,
    steps: live,
  });

  activeDriver.drive();
  return activeDriver;
}

export async function startTourWhenReady(steps, options = {}, requiredSelector = null, timeout = 8000) {
  try {
    if (requiredSelector) {
      await waitForElement(requiredSelector, timeout);
    }
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return startTour(steps, options);
  } catch (err) {
    console.warn("[ApherAI Tour] Could not start tour:", err.message);
    return null;
  }
}
