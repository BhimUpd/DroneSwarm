<img width="489" height="626" alt="image" src="https://github.com/user-attachments/assets/100b9d24-50af-4eb8-8711-f565b53cc324" /># Drone Swarm Light Show

Turn any 2D image into a 3D drone-swarm formation. Upload a picture in the browser and watch 100 simulated drones lift off from the ground and fly into that shape without colliding.

This repository is the code for the research paper *"Autonomous Conversion for the Generation of 3D Drone Swarm Displays Using Multi-Agent Reinforcement Learning and Deep Learning"* (Bhim Prasad Upadhaya et al., IOE Pulchowk Campus). The paper was written first; this code is the implementation, built and tested afterwards.

## How it works

```
Image ──► mask ──► Encoder (ResNet-50) or mask sampling ──► N target points (N×3)
                                                                │
 Ground grid of N drones ──► Hungarian assignment (drone i → target σ(i))
                                                                │
              Controller: QMIX (hybrid) or scripted  +  ORCA collision avoidance
                                                                │
                                        trajectories ──► three.js viewer
```

| Stage | Files |
|---|---|
| Image → formation | `data/make_dataset.py`, `models/encoder.py`, `losses.py`, `train_encoder.py`, `pipeline.py` |
| Drone ↔ target matching | `assign.py` |
| Simulator and collision avoidance | `sim/swarm_env.py`, `sim/orca.py` |
| Learned controller | `train_qmix.py` |
| Baselines and evaluation | `baselines/astar_grid.py`, `evaluate.py` |
| Website | `server.py`, `pipeline.py`, `web/index.html`, `web/export_trajectories.py` |

Full file-by-file notes, measured results and open problems are in [DOCUMENTATION.md](DOCUMENTATION.md).

## Repository layout

```
.
├── README.md
├── DOCUMENTATION.md          contributor guide, results, honest findings
├── requirements.txt
├── server.py                 web backend (FastAPI), also serves web/
├── pipeline.py               image → targets → simulated flight
├── assign.py                 Hungarian assignment
├── losses.py                 Chamfer loss
├── train_encoder.py          train the image → points encoder
├── train_qmix.py             train the QMIX / IQL controller
├── evaluate.py               reproduce the paper's tables in our simulator
├── data/make_dataset.py      synthetic shape dataset
├── models/encoder.py         ResNet-50 formation encoder
├── sim/swarm_env.py          3D point-mass swarm simulator
├── sim/orca.py               3D ORCA collision avoidance (numba)
├── baselines/astar_grid.py   A*-Grid baseline
├── web/                      index.html, data.json, export_trajectories.py
└── runs/qmix_orca_long/final.pt   small trained QMIX controller (used by the website)
```

## Quick start (run the website)

Steps 1 to 4 are enough to see drones fly. You do not need to train anything first.

### Step 1. Clone the repository

```bash
git clone https://github.com/BhimUpd/DroneSwarm.git
cd DroneSwarm
```

### Step 2. Create a virtual environment and install packages

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer is recommended.

### Step 3. Start the server

Run this from the project root (the folder that contains `server.py`):

```bash
uvicorn server:app --port 8000
```

This starts both the backend API and the website.

### Step 4. Open the website

Go to <http://localhost:8000> and:

1. Press **Choose image** and pick a bold, simple picture (a heart, a star, a letter).
2. Leave **Targets from: Image mask** selected. Turn **Fill shape** on if your picture is only an outline.
3. Pick a controller: **ORCA only** or **QMIX + ORCA**.
4. Press **Fly it**.
5. Use **Sphere / Drone** to change how the drones look, **Targets** to show where each drone is meant to end up, and drag, scroll or pinch to move the camera.

Check that the backend loaded your models at <http://localhost:8000/api/status>.

## Full workflow (train everything yourself)

### Step 5. Generate the training dataset

```bash
python data/make_dataset.py --n_samples 5000 --n_points 100 --size 224 --preview
```

This writes `data/processed/` and a `preview.png`. Open the preview and check that the shapes look right.

### Step 6. Train the formation encoder

```bash
python train_encoder.py --epochs 30 --batch_size 32
```

- A GPU makes this much faster. On a CPU, try `--max_train 1500 --epochs 10 --batch_size 16` first.
- The best model is saved to `runs/encoder/best.pt`.
- Restart the server afterwards. If the encoder loads, `/api/status` shows `"encoder": true`, and you can choose **Targets from: Encoder** on the page.

### Step 7. Train the QMIX controller (optional)

```bash
python train_qmix.py --algo qmix --orca --episodes 1600 --seed 1 --out runs/qmix_orca_long
```

A 200-episode run is a quick check that it works. Compare with `--algo iql` for the ablation without the mixing network. A trained controller is already included at `runs/qmix_orca_long/final.pt`.

### Step 8. Evaluate against the baselines

```bash
python evaluate.py --qmix runs/qmix_orca_long/final.pt --episodes 10
```

This writes `runs/eval/tables.md` and `results.json`, comparing A*-Grid, ORCA-only, random assignment and QMIX at 50, 100 and 200 drones, next to the numbers printed in the paper.

### Step 9. Regenerate the demo flights (optional)

```bash
python web/export_trajectories.py --out web/data.json
```

This simulates five preset shapes and saves the flights that the page plays on first load.

## Results and honest limitations

Read these before quoting numbers from the paper.

- **ORCA collision avoidance works.** In our simulator, 100 drones form shapes with 0 collisions and about 100% of drones reaching position.
- **QMIX does not beat ORCA-only.** A QMIX policy that picks one of 27 headings cannot settle on a point. On its own it left about 1% of drones in position. The website's QMIX mode is therefore a **hybrid**: QMIX flies and avoids, and the scripted controller takes over within 15 m of the target. It matches ORCA-only but does not improve on it.
- **The paper's claims are not fully reproduced.** Its Table II rows duplicate Table I rows, and its claims of better formation fidelity for the learned method were not reproduced. See section 5b of `DOCUMENTATION.md`.
- **The encoder is limited by its training data.** It learns shapes close to the dataset (filled shapes, simple letters) and gives poor formations for photos or thin outlines. The default **Image mask** mode is exact for any bold shape; the encoder is the paper's method, offered as an option.
- **Simulator, not AirSim.** All flights run in our own numpy point-mass simulator (5 m/s top speed, 1.5 m minimum separation). There is no real-drone or AirSim code.
- **The web page is fixed at 100 drones.**

## Demo

**1. Upload an image.** The backend turns it into a clean mask.

![Upload an image](docs/images/apple.png)

**2. The drones take off.** Each drone is assigned a target (Hungarian algorithm) and flies there with ORCA collision avoidance.

![Drones in flight](docs/images/start_to_fly.png)

**3. The formation is complete.** The pink dots (if Targets=On is set, here Target point is not shown) show where each drone was meant to end up.

![Final formation](docs/images/result.png)

**4. The drone movement.** 

[▶ Watch: Movement of Drones from Initial to Target Positions](docs/videos/drone_swarm.mp4)
https://github-production-user-asset-6210df.s3.amazonaws.com/180526354/731333753-77d039d6-da47-402f-bec5-830d2cfff620.mp4?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAVCODYLSA53PQK4ZA%2F20261206%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20261206T105540Z&X-Amz-Expires=300&X-Amz-Signature=a7b0394d333d52aac0f61dbe0de621485b532c0f9574ca7e85aa6f32a286f59a&X-Amz-SignedHeaders=host&response-content-type=video%2Fmp4

## Contributing

Open an issue or pull request. Good places to start:

1. A QMIX controller that holds position (a continuous action space or a "hold" action), trained at more than 16 drones.
2. Outline and photo-like shapes in the training data for the encoder.
3. An AirSim or other physics bridge.

See `DOCUMENTATION.md` for what each file is meant to do and how to tell when it is done.

## Citation

> Upadhaya, B. P., et al. *Autonomous Conversion for the Generation of 3D Drone Swarm Displays Using Multi-Agent Reinforcement Learning and Deep Learning.* IOE Pulchowk Campus, Tribhuvan University.

## Author

Bhim Prasad Upadhaya, BCT, IOE Pulchowk Campus, Tribhuvan University.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.
