from __future__ import annotations

import base64
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Gymnasium crea el entorno de simulación CarRacing.

import gymnasium as gym
import numpy as np
# PIL permite convertir arrays de imagen en PNG.
from PIL import Image
import torch
import torch.nn.functional as F

# Modelos propios del proyecto:
# - VisionVAE: comprime y reconstruye imágenes.
# - MDNRNN: predice el siguiente estado latente usando memoria recurrente.
# - LinearController: decide la acción del coche.
# - sample_mixture: toma una muestra desde la mezcla gaussiana generada por la MDN-RNN.
from .networks import LinearController, MDNRNN, VisionVAE, sample_mixture

@dataclass
class ModelConfig:
    latent_dim: int = 32
    action_dim: int = 3
    hidden_dim: int = 256
    num_gaussians: int = 5

# Configuración principal de dimensiones del World Model.
#     latent_dim:
#         Tamaño del vector latente producido por el VAE.
#         En vez de trabajar directamente con la imagen completa, el modelo trabaja con este vector comprimido.
#     action_dim:
#         Dimensión de la acción del entorno CarRacing.
#         Normalmente representa: giro, aceleración y freno.
#     hidden_dim:
#         Tamaño del estado oculto de la RNN.
#         Este estado funciona como memoria temporal de lo que ha pasado en la simulación.
#     num_gaussians:
#         Número de gaussianas usadas por la MDN-RNN para modelar posibles futuros.
#         Un valor mayor permite representar más incertidumbre o variabilidad.

class CarWorldModelRuntime:
    # Clase que ejecuta en tiempo real una simulación de coche basada en World Models.
    # Esta clase combina tres componentes principales:
    # 1. VisionVAE:
    #    Convierte imágenes del entorno en vectores latentes y también reconstruye imágenes desde esos vectores.
    # 2. MDNRNN
    #    Usa el estado latente actual y la acción tomada para predecir cómo podría verse el siguiente estado.
    # 3. LinearController:
    #    Decide qué acción tomar a partir del estado latente actual y la memoria de la RNN.
    # Además, la clase mantiene un snapshot con imágenes y métricas para que otra parte de la app
    # pueda consultar el estado actual de la simulación.
    def __init__(self, base_dir: Path, fps: float = 8.0, temperature: float = 0.85) -> None:
        self.base_dir = base_dir
        self.cfg = ModelConfig()
          # Selecciona GPU si está disponible; si no, usa CPU.

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fps = fps
        self.temperature = temperature
        
        # Estados de ejecución del hilo principal de simulación.
        self.running = False
        self.paused = True
        
        # Lock para evitar problemas de concurrencia 
        self.lock = threading.Lock()

        # Se cargan los tres modelos en modo evaluación.
        # eval() desactiva comportamientos de entrenamiento y el dropout
        
        self.vision = VisionVAE(latent_dim=self.cfg.latent_dim).to(self.device).eval()
        self.memory = MDNRNN(
            latent_dim=self.cfg.latent_dim,
            action_dim=self.cfg.action_dim,
            hidden_dim=self.cfg.hidden_dim,
            num_gaussians=self.cfg.num_gaussians,
        ).to(self.device).eval()
        self.controller = LinearController(
            state_dim=self.cfg.latent_dim + self.cfg.hidden_dim, action_dim=self.cfg.action_dim
        ).to(self.device).eval()

        # Aqui en estas carpeta guardo los pesos.
        ckpt_dir = self.base_dir / "assets" / "checkpoints"
        # map_location lo uso para cargar checkpoints aunque se hayan entrenado en otro dispositivo.

        self.vision.load_state_dict(torch.load(ckpt_dir / "vae.pth", map_location=self.device))
        self.memory.load_state_dict(torch.load(ckpt_dir / "memory.pth", map_location=self.device))
        self.controller.load_state_dict(torch.load(ckpt_dir / "controller.pth", map_location=self.device))

        # Crea el entorno CarRacing de Gymnasium.
        # render_mode="rgb_array" hace que el entorno devuelva imágenes como arrays RGB.
        # continuous=True indica que las acciones son continuas, en tiempo "real".
        self.env = gym.make(
            "CarRacing-v2",
            render_mode="rgb_array",
            continuous=True,
            domain_randomize=False,
            lap_complete_percent=1.0,
        )

        self.obs: np.ndarray | None = None
        self.z_real: torch.Tensor | None = None
        self.hidden = self.memory.rnn.init_hidden(1, self.device)
        
        # Métricas del episodio actual.
        self.episode_reward = 0.0
        self.last_reward = 0.0
        self.step_count = 0
        self.episode_count = 0

        # Estado visible de la simulación.
        # Está pensado para que una API o frontend pueda leerlo y mostrar imágenes/métricas.
        self.snapshot: dict[str, Any] = {
            "real_frame": None,
            "recon_frame": None,
            "dream_frame": None,
            "episode_reward": 0.0,
            "step_count": 0,
            "episode_count": 0,
            "temperature": self.temperature,
            "fps": self.fps,
            "last_reward": 0.0,
            "world_error": 0.0,
            "action": [0.0, 0.0, 0.0],
            "hidden_norm": 0.0,
            "last_error": "",
        }

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        
        # Reinicia el entorno y prepara la primera observación.
        self._reset_episode()
        self._update_snapshot(np.zeros(3, dtype=np.float32), np.zeros((96, 96, 3), dtype=np.uint8), 0.0)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        #  Convierto una observación del entorno en tensor listo para el VAE.

        # El entorno entrega una imagen como array NumPy con forma aproximada:
        #     alto x ancho x canales

        # El modelo espera:
        #     batch x canales x alto x ancho
        x = torch.from_numpy(obs).to(self.device, dtype=torch.float32) / 255.0
        # Cambia de formato HWC a CHW y añade dimensión de batch (me sacaba error y chati me aconsejo hacer esto xDDDD).

        x = x.permute(2, 0, 1).unsqueeze(0)
        x = x[:, :, :-12, :]
        
        # Redimensiona la imagen a 96x96, tamaño esperado por el VAE.
        x = F.interpolate(x, size=(96, 96), mode="bicubic", align_corners=False)
        return x

    def _encode(self, obs: np.ndarray) -> torch.Tensor: ## ENCODER
    #     Codifica una imagen real del entorno en su vector latente z.

    #     Se usa la media mu del encoder del VAE como representación estable de la imagen.
        with torch.no_grad():
            mu, _ = self.vision.encode(self._obs_to_tensor(obs))
        return mu

    def _decode(self, z: torch.Tensor) -> np.ndarray: ## DECODER
        with torch.no_grad():
            recon = self.vision.decode(z).clamp(0.0, 1.0)
        img = (recon[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        return img

    def _to_data_url(self, image_uint8: np.ndarray) -> str: ## Convierte un array de imagen en formato uint8 a una URL de datos PNG.

        ##Esto permite enviar la imagen directamente al frontend sin guardar un archivo PNG.
        buff = io.BytesIO()
        Image.fromarray(image_uint8).save(buff, format="PNG")
        b64 = base64.b64encode(buff.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def _reset_episode(self) -> None: ## Reinicia el entorno para comenzar un nuevo episodio.
        
        ##También reinicia la memoria recurrente y las métricas acumuladas.
        obs, _ = self.env.reset()
        self.obs = obs
        self.z_real = self._encode(obs)
        self.hidden = self.memory.rnn.init_hidden(1, self.device)
        self.episode_reward = 0.0
        self.step_count = 0
        self.episode_count += 1

    def _update_snapshot(self, action: np.ndarray, dream_img: np.ndarray, world_error: float) -> None:
        ## Actualiza el snapshot con las últimas imágenes y métricas.
        #  Actualiza el estado compartido que puede leer el frontend.

        # Guarda:
        # - imagen real del entorno,
        # - reconstrucción del VAE,
        # - imagen predicha por el modelo de mundo,
        # - métricas del episodio,
        # - acción tomada,
        # - error aproximado entre mundo real y mundo predicho.
        assert self.obs is not None
        assert self.z_real is not None
        recon_real = self._decode(self.z_real)
        # Protejo la escritura del snapshot porque puede haber otro hilo leyéndolo.

        with self.lock:
            self.snapshot = {
                "real_frame": self._to_data_url(self.obs),
                "recon_frame": self._to_data_url(recon_real),
                "dream_frame": self._to_data_url(dream_img),
                "episode_reward": float(self.episode_reward),
                "step_count": int(self.step_count),
                "episode_count": int(self.episode_count),
                "temperature": float(self.temperature),
                "fps": float(self.fps),
                "last_reward": float(self.last_reward),
                "world_error": float(world_error),
                "action": [float(action[0]), float(action[1]), float(action[2])],
                "hidden_norm": float(self.hidden[0].norm().item()),
                "paused": bool(self.paused),
                "last_error": "",
            }

    def _tick(self) -> None:
        # Ejecuta un paso completo de simulación.

        # En cada tick pasa lo siguiente:
        # 1. El controlador decide una acción.
        # 2. La MDN-RNN predice el siguiente estado latente.
        # 3. El VAE decodifica ese estado predicho como imagen soñada.
        # 4. El entorno real ejecuta la acción.
        # 5. Se codifica la nueva observación real.
        # 6. Se actualizan métricas e imágenes.
        assert self.obs is not None
        assert self.z_real is not None

        # Extrae el estado oculto actual de la RNN.
        h_state = self.hidden[0][0, 0, :]

        # El controlador recibe la concatenación de:
        # - estado visual latente actual,
        # - memoria temporal de la RNN.
        controller_input = torch.cat([self.z_real[0], h_state], dim=0).unsqueeze(0)

        # Calcula la acción del coche.
        with torch.no_grad():
            action_t = self.controller(controller_input)

        # Convierte la acción a NumPy para pasarla al entorno Gym.
        action_np = action_t[0].cpu().numpy().astype(np.float32)

        # La MDN-RNN espera secuencias, por eso se añade una dimensión temporal.
        z_seq = self.z_real.unsqueeze(1)
        a_seq = action_t.unsqueeze(1)

        with torch.no_grad():
            # Predice distribución del siguiente estado latente y nuevo estado oculto.
            pi, mu, sigma, h_next = self.memory(
                z_seq,
                a_seq,
                temperature=self.temperature,
                h=self.hidden,
            )

            # Toma una muestra de la mezcla gaussiana para obtener un posible futuro.
            z_dream = sample_mixture(pi, mu, sigma).unsqueeze(0)

            # Convierte ese futuro latente en imagen.
            dream_img = self._decode(z_dream)

        # Ejecuta la acción en el entorno real.
        next_obs, reward, terminated, truncated, _ = self.env.step(action_np)

        # El episodio termina si el entorno marca terminated o truncated.
        done = terminated or truncated

        # Actualiza estado real con la nueva observación.
        self.obs = next_obs
        self.z_real = self._encode(next_obs)

        # Guarda el nuevo estado oculto de la RNN.
        self.hidden = h_next

        # Actualiza recompensas y contador de pasos.
        self.last_reward = float(reward)
        self.episode_reward += float(reward)
        self.step_count += 1

        # Reconstruye la imagen real actual para compararla con la imagen soñada.
        real_recon = self._decode(self.z_real)

        # Error simple entre la reconstrucción real y la predicción soñada.
        # No es una métrica perfecta, pero ayuda a visualizar cuánto se aleja el modelo de mundo.
        world_error = float(
            np.mean(np.abs(real_recon.astype(np.float32) - dream_img.astype(np.float32)))
        )

        # Actualiza lo que verá el frontend/API.
        self._update_snapshot(action_np, dream_img, world_error)

        # Si el episodio terminó, se arranca uno nuevo.
        if done:
            self._reset_episode()

    def run_forever(self) -> None:
        ## Bucle principal de ejecución.

        # Se ejecuta en un hilo separado y llama a _tick() repetidamente
        # mientras no se haya solicitado detener la simulación.
        while not self._stop_event.is_set():
            start = time.time()
            if not self.paused:
                try:
                    self._tick()
                except Exception as exc:
                    self.paused = True
                    with self.lock:
                        self.snapshot["paused"] = True
                        self.snapshot["last_error"] = str(exc)
            # Control de FPS: calcula cuánto tiempo debería durar cada tick.
            target_dt = 1.0 / max(self.fps, 1.0)
            elapsed = time.time() - start
            time.sleep(max(0.0, target_dt - elapsed))

    def start(self) -> None:
        ##        Inicia el hilo de simulación si aún no está corriendo.

        if self.running:
            return
        self.running = True
        self._stop_event.clear()
        
        # daemon=True permite que el hilo no bloquee el cierre del proceso principal.

        self._thread = threading.Thread(target=self.run_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        ##        Detiene la simulación y cierra el entorno Gym.

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.running = False
        self.env.close()

    def play(self) -> None:
        self.paused = False
        with self.lock:
            self.snapshot["paused"] = False
            self.snapshot["last_error"] = ""

    def pause(self) -> None:
        self.paused = True
        with self.lock:
            self.snapshot["paused"] = True

    def reset(self) -> None:
        self._reset_episode()
        self._update_snapshot(np.zeros(3, dtype=np.float32), np.zeros((96, 96, 3), dtype=np.uint8), 0.0)

    def set_temperature(self, value: float) -> None:
        self.temperature = float(np.clip(value, 0.2, 2.0))
        with self.lock:
            self.snapshot["temperature"] = self.temperature

    def set_fps(self, value: float) -> None:
        self.fps = float(np.clip(value, 2.0, 30.0))
        with self.lock:
            self.snapshot["fps"] = self.fps

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.snapshot)
