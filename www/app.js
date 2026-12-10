/* gazemark client. Thin: slices frames (video or PNG files), posts
 * them to the local engine, renders results. All measurement lives
 * server-side; this file only displays. No libraries, no build step. */
(function () {
  "use strict";

  var MAX_W = 640;            // frames sent to the engine at max 640 wide
  var MAX_FRAMES = 400;       // in-memory cap; longer videos: raise rate carefully
  var CLASS_COLORS = {
    left: "#4fc3f7", right: "#4dd0a6", center: "#cfd8dc",
    up: "#ffb74d", down: "#f06292"
  };

  var state = { frames: [], idx: -1, stop: false };
  var canvas = document.createElement("canvas");
  var ctx = canvas.getContext("2d");
  var view = document.getElementById("view");
  var vctx = view.getContext("2d");

  function $(id) { return document.getElementById(id); }
  function setStatus(msg) { $("status").textContent = msg || ""; }

  function setProgress(frac) {
    $("progress").firstElementChild.style.width =
      Math.round(100 * Math.min(1, Math.max(0, frac))) + "%";
  }

  // --- frame capture ---------------------------------------------
  function captureScaled(draw) {
    var vw = draw.videoWidth || draw.width;
    var vh = draw.videoHeight || draw.height;
    if (!vw || !vh) return null;
    var scale = Math.min(1, MAX_W / vw);
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);
    ctx.drawImage(draw, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  function postCanvas() {
    return new Promise(function (resolve) {
      canvas.toBlob(function (blob) {
        if (!blob || blob.size > 8 * 1024 * 1024) { resolve(null); return; }
        fetch("/api/frame", { method: "POST", body: blob })
          .then(function (r) { return r.json(); })
          .then(resolve)
          .catch(function () { resolve(null); });
      }, "image/png");
    });
  }

  function seekTo(video, t) {
    return new Promise(function (resolve) {
      video.addEventListener("seeked", function on() {
        video.removeEventListener("seeked", on); resolve();
      });
      video.currentTime = t;
    });
  }

  // --- pipelines --------------------------------------------------
  function processVideo(file) {
    var url = URL.createObjectURL(file);
    var video = document.createElement("video");
    video.preload = "auto";
    video.muted = true;
    video.src = url;
    state.frames = []; state.idx = -1; state.stop = false;
    $("stopBtn").disabled = false;

    video.addEventListener("loadeddata", function () {
      var fps = Math.max(1, Math.min(10, parseInt($("fps").value, 10) || 2));
      var step = 1 / fps;
      var t = 0;
      var i = 0;

      function next() {
        if (state.stop || t > video.duration || state.frames.length >= MAX_FRAMES) {
          return finish(url);
        }
        var thisT = t; t += step; i += 1;
        setProgress(t / video.duration);
        setStatus("frame " + i + " @ " + thisT.toFixed(2) + "s");
        seekTo(video, thisT).then(function () {
          if (!captureScaled(video)) { return next(); }
          var shot = view.width && canvasToDataUrl();
          return postCanvas().then(function (result) {
            if (result) {
              state.frames.push({ t: thisT, img: shot, result: result });
            }
            next();
          });
        });
      }
      next();
    });
    video.addEventListener("error", function () {
      setStatus("could not load video");
      URL.revokeObjectURL(url);
    });
  }

  function canvasToDataUrl() { return canvas.toDataURL("image/png"); }

  function processStills(files) {
    state.frames = []; state.idx = -1; state.stop = false;
    $("stopBtn").disabled = false;
    var list = Array.prototype.slice.call(files);
    var i = 0;

    function next() {
      if (state.stop || i >= list.length || state.frames.length >= MAX_FRAMES) {
        return finish(null);
      }
      var file = list[i]; i += 1;
      setProgress(i / list.length);
      setStatus("frame " + i + "/" + list.length);
      var img = new Image();
      img.onload = function () {
        if (!captureScaled(img)) { return next(); }
        var shot = canvasToDataUrl();
        postCanvas().then(function (result) {
          if (result) {
            state.frames.push({ t: (i - 1) / 2, img: shot, result: result });
          }
          next();
        });
      };
      img.onerror = function () { next(); };
      img.src = URL.createObjectURL(file);
    }
    next();
  }

  function finish(url) {
    if (url) URL.revokeObjectURL(url);
    $("stopBtn").disabled = true;
    setStatus(state.frames.length + " frames processed");
    setProgress(0);
    renderList();
    renderAgg();
    showFrame(state.frames.length - 1);
  }

  // --- rendering ---------------------------------------------------
  function showFrame(i) {
    if (i < 0 || i >= state.frames.length) return;
    state.idx = i;
    var f = state.frames[i];
    var img = new Image();
    img.onload = function () {
      view.width = img.width; view.height = img.height;
      vctx.drawImage(img, 0, 0);
      (f.result.faces || []).forEach(drawFace);
      $("frameLabel").textContent =
        "t=" + f.t.toFixed(2) + "s (" + (i + 1) + "/" + state.frames.length + ")";
      renderList();
    };
    img.src = f.img;
  }

  function drawFace(face) {
    var b = face.bbox;
    var color = CLASS_COLORS[face.class] || "#cfd8dc";
    vctx.strokeStyle = color;
    vctx.lineWidth = 2;
    vctx.strokeRect(b[0], b[1], b[2], b[3]);
    ["left", "right"].forEach(function (side) {
      var eye = face.eyes[side];
      if (!eye) return;
      var px = eye.pupil[0], py = eye.pupil[1];
      vctx.fillStyle = color;
      vctx.beginPath(); vctx.arc(px, py, 3, 0, Math.PI * 2); vctx.fill();
      vctx.strokeStyle = color; vctx.lineWidth = 2;
      vctx.beginPath(); vctx.moveTo(px, py);
      vctx.lineTo(px + eye.gaze[0] * 34, py + eye.gaze[1] * 34);
      vctx.stroke();
    });
    vctx.fillStyle = color;
    vctx.font = "12px ui-monospace,monospace";
    vctx.fillText(face.class, b[0], Math.max(12, b[1] - 4));
  }

  function renderList() {
    var box = $("framesList");
    box.innerHTML = "";
    state.frames.forEach(function (f, i) {
      var row = document.createElement("div");
      row.className = "frameRow" + (i === state.idx ? " sel" : "");
      var t = document.createElement("span");
      t.className = "t"; t.textContent = f.t.toFixed(2) + "s";
      row.appendChild(t);
      (f.result.faces || []).forEach(function (face) {
        var badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = face.class;
        badge.style.color = CLASS_COLORS[face.class] || "#cfd8dc";
        row.appendChild(badge);
      });
      if (!(f.result.faces || []).length) {
        var none = document.createElement("span");
        none.className = "t"; none.textContent = "no faces";
        row.appendChild(none);
      }
      row.addEventListener("click", function () { showFrame(i); });
      box.appendChild(row);
    });
    box.scrollTop = box.scrollHeight;
  }

  function renderAgg() {
    var counts = {};
    var faces = 0;
    state.frames.forEach(function (f) {
      (f.result.faces || []).forEach(function (face) {
        counts[face.class] = (counts[face.class] || 0) + 1;
        faces += 1;
      });
    });
    var bars = $("bars");
    bars.innerHTML = "";
    if (!faces) {
      bars.innerHTML = '<div class="hint">no faces detected</div>';
      return;
    }
    Object.keys(counts).sort().forEach(function (k) {
      var row = document.createElement("div"); row.className = "b";
      var name = document.createElement("span"); name.className = "name";
      name.textContent = k;
      var track = document.createElement("span"); track.className = "track";
      var fill = document.createElement("span"); fill.className = "fill";
      fill.style.width = Math.round(100 * counts[k] / faces) + "%";
      fill.style.background = CLASS_COLORS[k] || "#cfd8dc";
      track.appendChild(fill);
      var n = document.createElement("span"); n.className = "n";
      n.textContent = counts[k];
      row.appendChild(name); row.appendChild(track); row.appendChild(n);
      bars.appendChild(row);
    });
  }

  // --- wiring -------------------------------------------------------
  $("videoFile").addEventListener("change", function (e) {
    if (e.target.files && e.target.files[0]) processVideo(e.target.files[0]);
  });
  $("frameFiles").addEventListener("change", function (e) {
    if (e.target.files && e.target.files.length) processStills(e.target.files);
  });
  $("stopBtn").addEventListener("click", function () {
    state.stop = true; $("stopBtn").disabled = true;
  });
  $("prevFrame").addEventListener("click", function () {
    showFrame(state.idx - 1);
  });
  $("nextFrame").addEventListener("click", function () {
    showFrame(state.idx + 1);
  });
})();
