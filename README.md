# Fleet Optimization with Quantum + Classical (Hackathon Prototype)

This is a **full working prototype** implementing your innovation roadmap:

- **Hybrid Quantum–Classical Optimization**: QAOA on a QUBO assigns customers to vehicles; OR-Tools refines routes.
- **Multi-Objective Cost**: Distance, Time, Fuel, CO₂ (sliders in UI).
- **Capacity & Time-Window Constraints**: encoded in QUBO and respected in OR-Tools VRP.
- **Explainable Dashboard**: Streamlit UI + Folium map; exports `metrics.json` and `assignment.json`.
- **Dynamic Re-Routing**: simulate live events (new order, traffic spike) and re-optimize.
- **Sustainability**: CO₂ calculator with vehicle types (ICE/EV/hybrid).
- **Fallback Modes**: if quantum fails/unavailable → classical-only; if OR-Tools unavailable → heuristic route.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Project Structure

```
app/
  data/simulate.py          # synthetic city grid, orders, time windows, vehicle specs
  optimization/qaoa_assign.py   # QUBO + QAOA (or simulated fallback) for customer→vehicle assignment
  optimization/or_tools_vrp.py  # capacity + time-window VRP routing
  optimization/heuristics.py    # simple nearest-neighbor fallback
  utils/sustainability.py       # fuel & CO₂ calculators
  utils/explainability.py       # natural-language reasons + metrics.json export
streamlit_app.py                # UI + orchestrator
requirements.txt
README.md
```

## Notes

- **Quantum**: Uses Qiskit (simulator) by default; can switch to a real backend if you have credentials.
- **Scale**: Designed for hackathon demos (5–25 customers, 2–6 vehicles). Increase carefully.
- **Maps**: Folium renders routes; coordinates are simulated within a bounding box.

## Demo Flow

1. Generate synthetic scenario (customers, depots, vehicles) or load CSVs.
2. Set objective weights (time/cost/CO₂), capacities, and service windows.
3. Run **Quantum Assign** → **Classical Route**.
4. Inspect map, KPIs, and JSON exports.
5. Trigger dynamic events -> re-optimize and compare deltas.

Good luck & have fun!
