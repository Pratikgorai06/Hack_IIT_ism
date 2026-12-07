# SlopeSense data pack

**SIMULATED DEMONSTRATION DATA — NOT REAL SATELLITE OR ENVIRONMENTAL OBSERVATIONS**

## Contents
- `datasets/sindri_demonstration_displacement.csv`: 3,600 grid points, 10 cumulative displacement dates, terrain and coherence fields.
- `datasets/sindri_demonstration_environment.csv`: date-aligned rainfall, temperature, soil moisture and humidity.
- `datasets/multimodal_ml_training_records.csv.gz`: scenario-based ML records with lagged displacement, environmental and terrain features, and next-interval target.
- `satellite_style_maps/`: 10 cumulative maps, 9 interval-change maps and one 3D surface.
- `documentation/metadata.json`: timestamps, dimensions, provenance and split details.

The images are rendered from generated numerical displacement arrays. They are not raw Sentinel-1 acquisitions, SNAP outputs or measured InSAR displacement. One actual satellite reference image does not establish a temporal displacement series.

The ML records support pipeline development only. A model trained on them learns the assumptions of the data generator and is not validated for real landslide forecasting in Sindri.

ML target: `target_next_interval_cm`, the next 12-day displacement increment in centimetres. Use scenario-based train/validation/test splits; do not randomly split individual pixels.
