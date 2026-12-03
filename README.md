# RoadSight
RoadSight tests whether selectively brightening dark road images helps YOLO detect riders, bicycles, and motorcycles across daytime, dusk, and nighttime scenes in BDD100K.

## Run the viewer

Open `RoadSight_Viewer.ipynb` in Google Colab. The setup cell expects the trained checkpoint at `My Drive/RoadSight_Phase3/runs/night_expanded_aug_v04/weights/best.pt`. The demo uses `My Drive/RoadSight_Phase3/fresh_night_test/images/c58bb853-256a6c3e.jpg`. Both assets are included in the separately packaged viewer ZIP. Extract its RoadSight_Phase3 folder into My Drive, or use the existing project folder. Run the setup and viewer cells. Turn off USE_DEMO_PHOTO to try a local image and enable USE_CROPS for four extra views.

## Experiments

- `RoadSight_Phase2.ipynb` contains the initial prototype.
- `RoadSight_Phase3.ipynb` records dataset preparation, training, lighting experiments and viewer evaluation. It is an experiment notebook with interactive cells and Drive dependencies.
- `phase2_seen_ids.txt` records previously inspected scenes for exclusion.

On 20 held-out nighttime scenes with 12 labeled bicycles and motorcycles, full-frame inference found 3 vehicles with 11 false boxes. Four additional crops at a 0.15 confidence cutoff found 4 vehicles with 17 false boxes. Median processing times on the T4 were 32.32 ms and 139.81 ms respectively. Both modes detected 1 of the 8 labeled motorcycles.
