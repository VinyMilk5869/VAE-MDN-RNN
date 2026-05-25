const realImg = document.getElementById("frame-real");
const reconImg = document.getElementById("frame-recon");
const dreamImg = document.getElementById("frame-dream");

const mPaused = document.getElementById("m-paused");
const mEpisode = document.getElementById("m-episode");
const mStep = document.getElementById("m-step");
const mReward = document.getElementById("m-reward");
const mLastReward = document.getElementById("m-last-reward");
const mError = document.getElementById("m-error");
const mHidden = document.getElementById("m-hidden");
const mAction = document.getElementById("m-action");

const tSlider = document.getElementById("temperature");
const fSlider = document.getElementById("fps");
const tValue = document.getElementById("temperature-value");
const fValue = document.getElementById("fps-value");
let editingTemperature = false;
let editingFps = false;

async function post(path, payload = null) {
  await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload ? JSON.stringify(payload) : null,
  });
}

document.getElementById("btn-play").addEventListener("click", () => post("/api/play"));
document.getElementById("btn-pause").addEventListener("click", () => post("/api/pause"));
document.getElementById("btn-reset").addEventListener("click", () => post("/api/reset"));

tSlider.addEventListener("input", () => {
  editingTemperature = true;
  tValue.textContent = Number(tSlider.value).toFixed(2);
});
fSlider.addEventListener("input", () => {
  editingFps = true;
  fValue.textContent = String(Math.round(Number(fSlider.value)));
});

tSlider.addEventListener("change", async () => {
  await post("/api/config", { temperature: Number(tSlider.value) });
  editingTemperature = false;
});

fSlider.addEventListener("change", async () => {
  await post("/api/config", { fps: Number(fSlider.value) });
  editingFps = false;
});

tSlider.addEventListener("pointerup", () => {
  editingTemperature = false;
});
fSlider.addEventListener("pointerup", () => {
  editingFps = false;
});

function render(data) {
  if (data.recon_frame) {
    reconImg.src = data.recon_frame;
  }
  if (data.dream_frame) {
    dreamImg.src = data.dream_frame;
  }

  mPaused.textContent = data.paused ? "paused" : "running";
  mEpisode.textContent = String(data.episode_count);
  mStep.textContent = String(data.step_count);
  mReward.textContent = Number(data.episode_reward).toFixed(2);
  mLastReward.textContent = Number(data.last_reward).toFixed(3);
  mError.textContent = Number(data.world_error).toFixed(2);
  mHidden.textContent = Number(data.hidden_norm).toFixed(3);
  mAction.textContent = `[${data.action.map((x) => Number(x).toFixed(3)).join(", ")}]`;

  if (!editingTemperature) {
    tSlider.value = data.temperature;
    tValue.textContent = Number(data.temperature).toFixed(2);
  }
  if (!editingFps) {
    fSlider.value = data.fps;
    fValue.textContent = String(Math.round(Number(data.fps)));
  }
}

async function tick() {
  try {
    const response = await fetch("/api/state");
    if (response.ok) {
      const data = await response.json();
      render(data);
    }
  } catch (error) {
    console.error(error);
  }
}

setInterval(tick, 120);
tick();
