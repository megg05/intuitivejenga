"use strict";

const byId = (id) => document.getElementById(id);
const checkAngle = 24;
const practiceDuration = 3300;
const radians = (degrees) => degrees * Math.PI / 180;
const colors = { surface: "#bd654d", target: "#244989", outline: "#202b3d" };

function show(section, progress) {
  for (const id of ["ramp", "practice", "tower", "check", "done"]) byId(id).hidden = id !== section;
  byId("status").textContent = progress;
  byId(`${section}-title`).focus();
}

function rect(context, x, y, width, height, highlighted = false) {
  context.fillStyle = colors.surface;
  context.fillRect(x, y, width, height);
  context.strokeStyle = highlighted ? colors.target : colors.outline;
  context.lineWidth = highlighted ? 4 : 1.4;
  context.strokeRect(x, y, width, height);
}

function drawRamp(canvas, degrees, travel) {
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  const angle = radians(degrees);
  context.save();
  context.translate(232, 35);
  context.rotate(angle);
  rect(context, 0, 0, 300, 9);
  rect(context, 23 + travel, -23, 44, 23);
  context.restore();
}

function drawTower(canvas, scene) {
  const context = canvas.getContext("2d");
  const [left, right] = scene.table;
  const bound = ([x, z, w, h, angle]) => [x, z,
    (Math.abs(Math.cos(angle)) * w + Math.abs(Math.sin(angle)) * h) / 2,
    (Math.abs(Math.sin(angle)) * w + Math.abs(Math.cos(angle)) * h) / 2];
  const boxes = scene.blocks.map(bound);
  const minX = Math.min(left, ...boxes.map(([x, , dx]) => x - dx));
  const maxX = Math.max(right, ...boxes.map(([x, , dx]) => x + dx));
  const height = Math.max(...boxes.map(([, z, , dz]) => z + dz));
  const scale = Math.min((canvas.width - 88) / (maxX - minX), (canvas.height - 78) / height, 158);
  const center = (minX + maxX) / 2;
  const floor = canvas.height - 49;
  const px = (x) => canvas.width / 2 + (x - center) * scale;
  context.clearRect(0, 0, canvas.width, canvas.height);
  rect(context, px(left), floor, (right - left) * scale, 15);
  scene.blocks.forEach(([x, z, w, h, angle], i) => {
    context.save();
    context.translate(px(x), floor - z * scale);
    context.rotate(-angle);
    rect(context, -w * scale / 2, -h * scale / 2, w * scale, h * scale, i + 1 === scene.target);
    context.restore();
  });
}

function shuffle(items) {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

function start(study) {
  const rampAngles = study.ramp_angles;
  const motion = study.ramp_motion;
  const token = crypto.getRandomValues(new Uint8Array(17));
  const group = token[0] & 1 ? "low" : "high";
  const participant = Array.from(token.slice(1), (n) => n.toString(16).padStart(2, "0")).join("");
  const response = { participant, group, protocol: "tower-example-v1", releases: [], ratings: {}, trial_order: [], ramp_prediction: null };
  const order = shuffle(study.scenes.slice());
  let rampIndex = 0;
  let trialIndex = 0;
  let practicePlays = 0;

  function showRamp() {
    drawRamp(byId("ramp-view"), rampAngles[rampIndex], 0);
    byId("release").disabled = false;
    byId("next-ramp").hidden = true;
    show("ramp", `Ramp ${rampIndex + 1} of ${rampAngles.length}`);
  }

  function showTower() {
    byId("rating").value = "50";
    byId("value").value = "50";
    drawTower(byId("tower-view"), order[trialIndex]);
    show("tower", `Tower ${trialIndex + 1} of ${order.length}`);
  }

  byId("release").addEventListener("click", () => {
    byId("release").disabled = true;
    const degrees = rampAngles[rampIndex];
    const angle = radians(degrees);
    const acceleration = Math.max(0, motion.gravity * (Math.sin(angle) - study.ramp_friction[group] * Math.cos(angle)));
    const startTime = performance.now();
    const animate = (time) => {
      const elapsed = Math.max(0, (time - startTime) / 1000);
      const travel = motion.travel_scale * acceleration * Math.min(elapsed, motion.duration) ** 2;
      drawRamp(byId("ramp-view"), degrees, Math.min(motion.max_travel, travel));
      if (elapsed < motion.duration) {
        requestAnimationFrame(animate);
      } else {
        response.releases.push(degrees);
        byId("next-ramp").textContent = rampIndex + 1 === rampAngles.length ? "Continue to practice" : "Next ramp";
        byId("next-ramp").hidden = false;
        byId("next-ramp").focus();
      }
    };
    requestAnimationFrame(animate);
  });

  byId("next-ramp").addEventListener("click", () => {
    rampIndex += 1;
    if (rampIndex < rampAngles.length) showRamp(); else show("practice", "Practice example");
  });

  byId("play-practice").addEventListener("click", () => {
    const view = byId("practice-view");
    const play = byId("play-practice");
    const next = byId("next-practice");
    play.disabled = true;
    next.disabled = true;
    view.onload = () => {
      view.hidden = false;
      setTimeout(() => {
        play.textContent = "Replay example";
        play.disabled = false;
        next.disabled = false;
      }, practiceDuration);
    };
    view.onerror = () => {
      byId("status").textContent = "The practice animation could not load. Try again.";
      play.disabled = false;
    };
    byId("status").textContent = "Practice example";
    view.src = `tower-example-${group}.gif?play=${++practicePlays}`;
  });

  byId("next-practice").addEventListener("click", showTower);

  byId("rating").addEventListener("input", (event) => { byId("value").value = event.target.value; });
  byId("rating-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (trialIndex === order.length) return;
    const scene = order[trialIndex];
    response.ratings[scene.id] = byId("rating").valueAsNumber;
    response.trial_order.push(scene.id);
    trialIndex += 1;
    if (trialIndex < order.length) {
      showTower();
    } else {
      drawRamp(byId("check-view"), checkAngle, 0);
      show("check", "");
    }
  });

  for (const [id, prediction] of [["slides", true], ["stays", false]]) {
    byId(id).addEventListener("click", () => {
      response.ramp_prediction = prediction;
      show("done", "");
    });
  }

  byId("download").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(response, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `tower-ratings-${participant}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  showRamp();
}

fetch("scenes.json")
  .then((response) => {
    if (!response.ok) throw new Error(`Study data returned ${response.status}`);
    return response.json();
  })
  .then(start)
  .catch((error) => {
    byId("status").textContent = "The study could not load. Open it through the local web server.";
    console.error(error);
  });
