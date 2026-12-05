(function () {
  function copyBibtex() {
    var pre = document.getElementById("bibtex");
    if (!pre) return;
    var text = pre.innerText.trim();
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        var btn = document.getElementById("copy-bibtex");
        if (!btn) return;
        var old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = old; }, 1600);
      });
    }
  }

  var btn = document.getElementById("copy-bibtex");
  if (btn) btn.addEventListener("click", copyBibtex);

  /**
   * Piecewise-linear clip-time → source-time maps from the burned-in badge
   * (Nx Source T s) on each demo MP4. Speeds are typically 32x, then 4x, then
   * 1x around the event, then ramp back up (Case 4 / case5.mp4 is constant 4x).
   * sourceDuration matches the published event-bar fractions.
   */
  var CASE_MAPS = {
    case1: {
      sourceDuration: 295.25,
      map: [
        [0.0, 0.0],
        [0.1, 3.2],
        [1.0, 32.0],
        [3.0, 94.9],
        [3.75, 97.9],
        [27.8, 122.4],
        [28.5, 128.0],
        [33.5, 287.1],
        [33.7, 293.5]
      ]
    },
    case2: {
      sourceDuration: 249.97,
      map: [
        [0.0, 0.0],
        [5.75, 184.7],
        [6.5, 187.7],
        [13.8, 195.2],
        [14.5, 198.0],
        [14.6, 201.2],
        [16.133, 250.26]
      ]
    },
    case3: {
      sourceDuration: 132.47,
      map: [
        [0.0, 0.0],
        [0.7, 20.4],
        [1.35, 23.0],
        [9.35, 31.0],
        [10.1, 35.1],
        [10.2, 38.3],
        [12.9, 124.1],
        [13.65, 127.0],
        [19.3, 132.65]
      ]
    },
    case5: {
      sourceDuration: 31.1,
      map: [
        [0.0, 0.0],
        [7.767, 31.068]
      ]
    }
  };

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function sourceFromClip(map, clipSec) {
    if (!map || !map.length) return 0;
    if (clipSec <= map[0][0]) return map[0][1];
    for (var i = 1; i < map.length; i++) {
      if (clipSec <= map[i][0]) {
        var t0 = map[i - 1][0];
        var t1 = map[i][0];
        var s0 = map[i - 1][1];
        var s1 = map[i][1];
        if (t1 <= t0) return s1;
        return lerp(s0, s1, (clipSec - t0) / (t1 - t0));
      }
    }
    // Extrapolate with the last segment's slope when the clip runs slightly past
    // the final keypoint (e.g. duration rounding).
    var n = map.length;
    if (n >= 2) {
      var a = map[n - 2];
      var b = map[n - 1];
      var dt = b[0] - a[0];
      if (dt > 0) {
        return b[1] + ((b[1] - a[1]) / dt) * (clipSec - b[0]);
      }
    }
    return map[n - 1][1];
  }

  function clipFromSource(map, sourceSec) {
    if (!map || !map.length) return 0;
    if (sourceSec <= map[0][1]) return map[0][0];
    for (var i = 1; i < map.length; i++) {
      if (sourceSec <= map[i][1]) {
        var t0 = map[i - 1][0];
        var t1 = map[i][0];
        var s0 = map[i - 1][1];
        var s1 = map[i][1];
        if (s1 <= s0) return t1;
        return lerp(t0, t1, (sourceSec - s0) / (s1 - s0));
      }
    }
    return map[map.length - 1][0];
  }

  function ensurePlayheads(timeline) {
    var tracks = timeline.querySelectorAll(".tl-track");
    var heads = [];
    tracks.forEach(function (track) {
      var needle = track.querySelector(".tl-playhead");
      if (!needle) {
        needle = document.createElement("span");
        needle.className = "tl-playhead";
        needle.setAttribute("aria-hidden", "true");
        track.appendChild(needle);
      }
      heads.push(needle);
    });
    return heads;
  }

  function setPlayheadPct(heads, pct) {
    var left = Math.max(0, Math.min(100, pct));
    heads.forEach(function (needle) {
      needle.style.left = left + "%";
    });
  }

  function bindCase(card) {
    var video = card.querySelector("video");
    var timeline = card.querySelector(".event-timeline");
    if (!video || !timeline) return;

    var key = timeline.getAttribute("data-case");
    var cfg = key && CASE_MAPS[key];
    if (!cfg) return;

    var heads = ensurePlayheads(timeline);
    var duration = cfg.sourceDuration;

    function sync() {
      var src = sourceFromClip(cfg.map, video.currentTime || 0);
      setPlayheadPct(heads, (src / duration) * 100);
    }

    ["timeupdate", "seeked", "play", "pause", "loadedmetadata"].forEach(function (ev) {
      video.addEventListener(ev, sync);
    });
    sync();

    timeline.querySelectorAll(".tl-track").forEach(function (track) {
      track.addEventListener("click", function (ev) {
        var rect = track.getBoundingClientRect();
        if (!rect.width) return;
        var frac = (ev.clientX - rect.left) / rect.width;
        frac = Math.max(0, Math.min(1, frac));
        var sourceSec = frac * duration;
        var clipSec = clipFromSource(cfg.map, sourceSec);
        var maxT = isFinite(video.duration) && video.duration > 0 ? video.duration : cfg.map[cfg.map.length - 1][0];
        clipSec = Math.max(0, Math.min(maxT, clipSec));
        try {
          video.currentTime = clipSec;
        } catch (err) { /* ignore seek errors before ready */ }
        sync();
      });
    });
  }

  document.querySelectorAll(".case-card").forEach(bindCase);
})();
