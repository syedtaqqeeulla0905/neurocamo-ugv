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
      rover: ["roverControlPanel"],
    };

    function activateSubtab(name) {
      bar.querySelectorAll(".recon-subtab").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-subtab") === name);
      });
      Object.entries(groups).forEach(([key, ids]) => {
        const show = key === name;
        ids.forEach((id) => {
          const el = document.getElementById(id);
          if (el) el.classList.toggle("subtab-hidden", !show);
        });
      });
      if (name === "power") {
        requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
      }
    }

    bar.querySelectorAll(".recon-subtab").forEach((btn) => {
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

    // Hide subtabs bar when switching to full SNN Core or Power & Efficiency views
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.getAttribute("data-view");
        bar.classList.toggle("subtab-hidden", target !== "view-recon");
      });
    });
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
