# RoadSight

## Final 1,000-image experiment

The final full-frame evaluation used YOLOv8n at 640 pixels with a bicycle confidence cutoff of 0.30 and a motorcycle cutoff of 0.20. A correct detection required a same-class match with IoU of at least 0.50.

| Subset | Class | Found / labeled | False boxes |
| --- | --- | ---: | ---: |
| Daytime validation (39 photos) | Bicycle | 3 / 23 | 5 |
| Daytime validation (39 photos) | Motorcycle | 1 / 3 | 0 |
| Nighttime held-out (20 photos) | Bicycle | 2 / 4 | 0 |
| Nighttime held-out (20 photos) | Motorcycle | 3 / 8 | 0 |

The nighttime test contained ten scenes with labeled vehicles and ten without. Five of eight labeled motorcycles were missed. The sections below describe the earlier viewer and its crop experiments.

- [Evaluation CSVs, training settings, curves and detection examples](experiments/roadsight_night_10002/)
- [Project datasets and checkpoints on Google Drive](https://drive.google.com/drive/folders/1fsJbFJnAjHi-_60LGIPe_VguuYFXVRe2). The evaluated weights are at `runs/roadsight_night_10002/weights/best.pt` inside this folder.


RoadSight highlights bicycles and motorcycles in nighttime road photos. A distant bicycle may occupy only a few pixels beside a brightly lit truck. The viewer lets you inspect the full scene and optionally search four closer views for vehicles the first pass missed. It displays the original photo alongside the predictions and saves the annotated image.

## Run the photo viewer

1. Obtain the RoadSight viewer ZIP from the project owner. It includes the tested notebook, trained YOLOv8n checkpoint and sample photo. The GitHub repository contains the notebook source. The ZIP supplies the model and demo assets.
2. Extract the ZIP and place its `RoadSight_Phase3` folder directly under **My Drive**. If you already have the project folder, verify the two paths below.
3. Open [RoadSight_Viewer.ipynb](RoadSight_Viewer.ipynb) in Google Colab. Run the setup cell and allow it to mount Drive. The cell installs Ultralytics 8.3.253 and loads the checkpoint. It uses a GPU when available and can also run on CPU.
4. Run the viewer cell with `USE_DEMO_PHOTO` enabled and `USE_CROPS` disabled. Then enable `USE_CROPS` and rerun the viewer cell. On the supplied demo, look just left of the white truck for the bicycle box added by the crop search.
5. To try your own JPG or PNG, disable `USE_DEMO_PHOTO`, choose the crop setting and rerun the viewer cell. Select a photo when prompted.

All paths below are relative to `My Drive/RoadSight_Phase3/`.

| File or directory | Purpose |
| --- | --- |
| `runs/night_expanded_aug_v04/weights/best.pt` | Trained checkpoint required for both modes |
| `fresh_night_test/images/c58bb853-256a6c3e.jpg` | Original photo used by the demo option |
| `viewer_outputs/` | Annotated PNGs created by the viewer, with the mode in each filename |

If setup reports a missing checkpoint, check that extraction produced only one level of `RoadSight_Phase3` under My Drive. If the viewer is waiting at **Choose Files**, select a local photo or enable the demo option and rerun the cell.

## How detections reach the screen

The viewer corrects the photo orientation and runs the detector at an input size of 640 pixels. The model was trained on rider, bicycle and motorcycle annotations. The viewer displays bicycle and motorcycle boxes, colored cyan and orange respectively. The number next to each box is the model's confidence score.

**Full frame** processes the photo once and displays vehicle predictions with confidence of at least 0.10. **Optional crop search** also processes four overlapping corner crops, each covering 60% of the image width and height. The viewer maps the crop coordinates back onto the original photo and considers crop predictions scoring at least 0.15. It keeps the original alerts and skips an added box when its intersection over union (IoU) with an already accepted box of the same class is at least 0.50. IoU measures the area shared by two boxes divided by the area covered by either box.

## Training and lighting experiments

The project uses BDD100K road scenes. The first comparison used 210 training images and 74 validation images. Two models started from pretrained YOLOv8n weights and trained for 30 epochs. One disabled HSV lighting augmentation and the other enabled brightness augmentation (`hsv_v=0.4`). A separate experiment applied selective brightening at inference time. On an 8-bit grayscale image, the rule triggered when the median intensity was below 45 and more than half the pixels had intensity below 40. Triggered images received gamma correction with exponent 0.65.

The rule brightened 24 of 27 nighttime validation images and zero of 39 daytime images. For the brightness-augmented model, original and selectively brightened inputs both gave 7.11% overall recall. Their mAP50 scores were 6.61% and 6.60%. The paired median added processing time was 4.85 ms. The viewer therefore uses the original photo.

The expanded training set added 124 nighttime scenes containing 118 bicycle, 59 motorcycle and 83 rider annotations, bringing training to 334 images. The validation set stayed fixed. On its 39 daytime images, the expanded model found 3 of 23 bicycles and 1 of 3 motorcycles at the viewer cutoff. The previous model found zero of each. False daytime vehicle boxes increased from 2 to 6.

## Nighttime evaluation and default mode

The 27 nighttime validation images were used to compare thresholds and input sizes. At the selected thresholds, the expanded model found 4 of 10 labeled vehicles with full-frame inference and 7 of 10 with crops. The crop setting was then evaluated on 20 fresh nighttime scenes excluded from training and the earlier validation set. Ten contained labeled target vehicles and ten contained neither class. Together they contained 4 labeled bicycles and 8 motorcycles.

A hit required the correct class and IoU of at least 0.50 with a previously unmatched labeled vehicle. False boxes are unmatched predictions. A scene can contain multiple false boxes.

| Mode on fresh scenes | Bicycles found | Motorcycles found | Recall | False boxes | Median processing time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full frame | 2/4 | 1/8 | 25.0% | 11 | 32.32 ms |
| Full frame + crops at 0.15 | 3/4 | 1/8 | 33.3% | 17 | 139.81 ms |
| Full frame + crops at 0.25 | 2/4 | 1/8 | 25.0% | 14 | Unmeasured |

Full frame is the default. On the fresh set, the 0.15 crop search found one additional bicycle and produced six additional false boxes. Two of the ten scenes without a labeled target received an alert in full-frame mode, compared with four in crop mode. Timing used already-loaded photos and a Tesla T4, with warm-up and three measurements per photo. It covers processing through the final boxes and excludes uploading and displaying the photo.

## Limitations

Both viewer modes missed seven of eight labeled motorcycles on the fresh set. The small target counts and deliberate balance of positive and negative scenes limit how well the reported precision and recall generalize to other roads. A missing box means the model produced no qualifying detection at that location. The prototype supports inspection of still images, and its evaluation does not establish reliability for driving decisions.

## Repository guide

| File | Use |
| --- | --- |
| [RoadSight_Viewer.ipynb](RoadSight_Viewer.ipynb) | Run the packaged photo viewer |
| [RoadSight_Phase2.ipynb](RoadSight_Phase2.ipynb) | Inspect the initial prototype and pilot experiments |
| [RoadSight_Phase3.ipynb](RoadSight_Phase3.ipynb) | Follow dataset preparation, training, lighting comparisons, error analysis, crop experiments and timing. These experimental cells use Drive files and intermediate notebook state. |
| [phase2_seen_ids.txt](phase2_seen_ids.txt) | Identify the 22 scenes inspected during Phase 2 for exclusion from later evaluation |
