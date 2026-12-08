/* Display-only UI polish controller — zero changes to app logic, state, or data flow. */
(function () {
  function initDropdown(wrapId, btnId) {
    const wrap = document.getElementById(wrapId);
    const btn = document.getElementById(btnId);
    if (!wrap || !btn) return;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasOpen = wrap.classList.contains("open");
      document.querySelectorAll(".header-dropdown.open").forEach((el) => el.classList.remove("open"));
      if (!wasOpen) wrap.classList.add("open");
    });
  }

  function initSubtabs() {
    const bar = document.getElementById("reconSubtabs");
    if (!bar) return;

    const groups = {
      detection: [
        "detectionSamplesSection",
        "detectionStressBar",
        "detectionStageSection",
        "detectionTelemetrySection",
      ],
      power: ["livePowerStrip"],
      gps: ["gpsLoraPanel"],
    };

    function syncRoverWidgetVisibility(activeSubtab) {
      const panel = document.getElementById("roverControlPanel");
      const toggleBtn = document.getElementById("btnToggleRoverWidget");
      const reconActive = document.getElementById("view-recon")?.classList.contains("active");
      const wantOpen = localStorage.getItem("neurocamo_rover_widget_vis") !== "0";
      const show = Boolean(reconActive && activeSubtab === "detection" && wantOpen);
      if (panel) panel.classList.toggle("subtab-hidden", !show);
      if (toggleBtn) toggleBtn.classList.toggle("active", wantOpen);
    }

    function activateSubtab(name) {
      bar.dataset.activeSubtab = name;
      bar.querySelectorAll(".recon-subtab[data-subtab]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-subtab") === name);
      });
      Object.entries(groups).forEach(([key, ids]) => {
        const show = key === name;
        ids.forEach((id) => {
          const el = document.getElementById(id);
          if (el) el.classList.toggle("subtab-hidden", !show);
        });
      });
      syncRoverWidgetVisibility(name);
      if (name === "power") {
        requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
      }
    }

    bar.querySelectorAll(".recon-subtab[data-subtab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        // Ensure top-level view-recon is active when clicking a workspace subtab
        const reconView = document.getElementById("view-recon");
        if (reconView && !reconView.classList.contains("active")) {
          document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-recon"));
          document.querySelectorAll(".nav-tab").forEach((t) =>
            t.classList.toggle("active", t.getAttribute("data-view") === "view-recon")
          );
        }
        activateSubtab(btn.getAttribute("data-subtab"));
      });
    });

    const toggleBtn = document.getElementById("btnToggleRoverWidget");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        const cur = localStorage.getItem("neurocamo_rover_widget_vis") !== "0";
        localStorage.setItem("neurocamo_rover_widget_vis", cur ? "0" : "1");
        syncRoverWidgetVisibility(bar.dataset.activeSubtab || "detection");
      });
    }

    // Hide subtabs bar & floating widget when switching to SNN Core or Power & Efficiency views
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.getAttribute("data-view");
        bar.classList.toggle("subtab-hidden", target !== "view-recon");
        syncRoverWidgetVisibility(bar.dataset.activeSubtab || "detection");
      });
    });

    activateSubtab("detection");
  }

  function initDraggableRoverWidget() {
    const panel = document.getElementById("roverControlPanel");
    const handle = document.getElementById("roverWidgetHandle");
    const minBtn = document.getElementById("btnRoverWidgetMin");
    const closeBtn = document.getElementById("btnRoverWidgetClose");
    const bar = document.getElementById("reconSubtabs");
    if (!panel || !handle) return;

    function clampPos(left, top) {
      const maxL = Math.max(8, window.innerWidth - panel.offsetWidth - 8);
      const maxT = Math.max(8, window.innerHeight - panel.offsetHeight - 8);
      return {
        left: Math.min(Math.max(8, left), maxL),
        top: Math.min(Math.max(8, top), maxT),
      };
    }

    function applyPos(left, top) {
      const clamped = clampPos(left, top);
      panel.style.left = `${clamped.left}px`;
      panel.style.top = `${clamped.top}px`;
      panel.style.right = "auto";
      panel.style.bottom = "auto";
      return clamped;
    }

    try {
      const saved = JSON.parse(localStorage.getItem("neurocamo_rover_widget_pos") || "null");
      if (saved && Number.isFinite(saved.left) && Number.isFinite(saved.top)) {
        requestAnimationFrame(() => applyPos(saved.left, saved.top));
      }
      if (localStorage.getItem("neurocamo_rover_widget_min") === "1") {
        panel.classList.add("minimized");
        if (minBtn) minBtn.textContent = "+";
      }
    } catch (_) {}

    let dragState = null;
    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      if (e.target.closest("button, input, a")) return;
      const rect = panel.getBoundingClientRect();
      dragState = {
        id: e.pointerId,
        offsetX: e.clientX - rect.left,
        offsetY: e.clientY - rect.top,
      };
      panel.classList.add("dragging");
      handle.setPointerCapture(e.pointerId);
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragState || e.pointerId !== dragState.id) return;
      applyPos(e.clientX - dragState.offsetX, e.clientY - dragState.offsetY);
    });

    function endDrag(e) {
      if (!dragState || e.pointerId !== dragState.id) return;
      panel.classList.remove("dragging");
      const rect = panel.getBoundingClientRect();
      try {
        localStorage.setItem("neurocamo_rover_widget_pos", JSON.stringify({ left: rect.left, top: rect.top }));
      } catch (_) {}
      dragState = null;
    }

    handle.addEventListener("pointerup", endDrag);
    handle.addEventListener("pointercancel", endDrag);

    window.addEventListener("resize", () => {
      if (panel.style.left && panel.style.top) {
        applyPos(parseFloat(panel.style.left), parseFloat(panel.style.top));
      }
    });

    if (minBtn) {
      minBtn.addEventListener("click", () => {
        const min = panel.classList.toggle("minimized");
        minBtn.textContent = min ? "+" : "−";
        localStorage.setItem("neurocamo_rover_widget_min", min ? "1" : "0");
      });
    }

    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        localStorage.setItem("neurocamo_rover_widget_vis", "0");
        panel.classList.add("subtab-hidden");
        const toggleBtn = document.getElementById("btnToggleRoverWidget");
        if (toggleBtn) toggleBtn.classList.remove("active");
        if (bar) bar.dataset.activeSubtab = bar.dataset.activeSubtab || "detection";
      });
    }
  }

  function initVerdictDisplayObserver() {
    const confEl = document.getElementById("reconConf");
    const verdictEl = document.getElementById("reconVerdict");
    if (!confEl || !verdictEl) return;

    let updating = false;
    function syncVerdict() {
      if (updating) return;
      const num = parseFloat((confEl.textContent || "0").replace("%", ""));
      let label = "No target";
      let isTarget = false;
      if (Number.isFinite(num)) {
        if (num > 85) {
          label = "Target detected";
          isTarget = true;
        } else if (num >= 70) {
          label = "Probable target";
          isTarget = true;
        } else if (num >= 40) {
          label = "Possible target";
          isTarget = true;
        }
      }
      if (verdictEl.textContent !== label) {
        updating = true;
        verdictEl.textContent = label;
        verdictEl.classList.toggle("verdict-accent", isTarget);
        updating = false;
      }
    }

    const obs = new MutationObserver(syncVerdict);
    obs.observe(confEl, { childList: true, characterData: true, subtree: true });
    obs.observe(verdictEl, { childList: true, characterData: true, subtree: true });
    syncVerdict();
  }

  function initSampleNameObserver() {
    const carousel = document.getElementById("sampleCarousel");
    if (!carousel) return;
    const TITLE_MAP = {
      "Tactical Ghillie Sniper": "Ghillie suit",
      "Woodland Recon Operative": "Woodland scene",
      "Concealed Ground Observer": "Camouflaged observer",
    };

    function remapTitles() {
      carousel.querySelectorAll(".sample-name").forEach((el) => {
        const mapped = TITLE_MAP[el.textContent.trim()];
        if (mapped && el.textContent !== mapped) el.textContent = mapped;
      });
    }

    new MutationObserver(remapTitles).observe(carousel, { childList: true, subtree: true });
    remapTitles();
  }

  function initGpsCompactObserver() {
    const frame = document.getElementById("gpsMapFrame");
    const wrap = document.getElementById("gpsMapWrap");
    if (!frame || !wrap) return;

    function sync() {
      const hasFix = frame.style.display !== "none";
      wrap.classList.toggle("gps-no-fix", !hasFix);
    }

    new MutationObserver(sync).observe(frame, { attributes: true, attributeFilter: ["style"] });
    sync();
  }

  function boot() {
    initDropdown("sourceDropdown", "btnSourceMenu");
    initDropdown("overflowDropdown", "btnOverflowMenu");
    document.addEventListener("click", () => {
      document.querySelectorAll(".header-dropdown.open").forEach((el) => el.classList.remove("open"));
    });
    initSubtabs();
    initDraggableRoverWidget();
    initVerdictDisplayObserver();
    initSampleNameObserver();
    initGpsCompactObserver();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
