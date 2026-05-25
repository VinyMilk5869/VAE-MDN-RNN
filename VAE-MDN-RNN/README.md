# VAE-MDN-RNN Car World Model (Realtime Demo)

Implementacion propia inspirada en `BrunooCS/World-Model-2018`, usando los mismos assets base:

- checkpoints preentrenados: `vae.pth`, `memory.pth`, `controller.pth`
- imagenes de apoyo en `static/imgs`

No es una copia literal del repo de referencia: la arquitectura se rehizo en un runtime web nuevo para visualizar en vivo:

- mundo real (CarRacing-v2)
- reconstruccion VAE
- mundo imaginado por MDN-RNN
- accion del controller y metricas del estado interno

## Estructura

- `app.py`: servidor Flask + API
- `world_model/networks.py`: VAE, MDN-RNN, Controller
- `world_model/runtime.py`: bucle de simulacion en tiempo real
- `templates/index.html`: interfaz visual
- `static/`: estilos, JS, imagenes
- `assets/checkpoints/`: pesos preentrenados

## 1) Instalar

```powershell
cd "C:\Users\Santy\Downloads\World Models\VAE-MDN-RNN"
.\setup.ps1
```

## 2) Ejecutar

```powershell
.\run.ps1
```

Abre:

- `http://127.0.0.1:8000`

## Controles en la web

- `Start`: corre la simulacion
- `Pause`: pausa
- `Reset`: reinicia episodio
- `Temperature`: diversidad de la imaginacion del MDN
- `FPS`: velocidad de avance

## Notas tecnicas

- Entorno: `CarRacing-v2` (Gymnasium)
- Espacio latente VAE: 32
- Hidden MDN-RNN: 256
- Mezclas Gaussianas: 5
- Politica: controller lineal sobre `[z, h]`
