# Optional SUMO Integration

SUMO (`sumo`, `sumo-gui`, `traci`, `sumolib`) is **not installed** in this environment, so the project ships with a functional microscopic physics-based fallback simulation (`modules/simulation_engine.py`) powered by NumPy + OpenCV.

If you later install SUMO:
1. Download SUMO from https://eclipse.dev/sumo/ and set `SUMO_HOME`.
2. Install TraCI bindings: `pip install traci sumolib`.
3. Use `modules.simulation_engine.export_sumo_files(Path("sumo_optional"), rates_vpm)` to generate `intersection.nod.xml`, `intersection.edg.xml`, and `intersection.rou.xml`.
4. Build the network:
   ```powershell
   netconvert --node-files=intersection.nod.xml --edge-files=intersection.edg.xml --output-file=intersection.net.xml
   ```
5. Connect `modules.signal_controller.TrafficSignalController` to `traci.trafficlight.setRedYellowGreenState(...)` inside your TraCI loop.
