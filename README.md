# RoadSight

**Detecting bicycles and motorcycles across lighting conditions in BDD100K road scenes**  
Jahnavi Reddy Poddutoori · CS 5330, Pattern Recognition and Computer Vision · Northeastern University

RoadSight asks whether a detector can recover small two-wheelers in dark road photos, and what it costs to recover one more vehicle. The project compares brightness augmentation during training, selective brightening before inference, full-frame detection, and an optional search over overlapping crops. It includes labeled images, training lists, YOLO checkpoints, per-photo evaluations, and a Colab viewer.

On 20 held-out nighttime photos, increasing YOLOv8n training from 1,000 to 10,000 images raised bicycle detections from 2/4 to 3/4. Both models found 3/8 motorcycles and produced zero false vehicle boxes. In daylight the larger model also found one additional bicycle, but produced five false motorcycle boxes. The interactive viewer uses the earlier 334-image checkpoint and its own thresholds.

[Open the viewer in Colab](https://colab.research.google.com/github/Jahnavirdy2003/RoadSight/blob/main/RoadSight_Viewer.ipynb) · [Browse trained models](runs/) · [Inspect the held-out evaluation](runs/roadsight_night_10002/held_out_night_full_frame_class_cutoffs.csv)

## Try the viewer

1. Open the linked Colab notebook. Its setup cell mounts Google Drive and expects the project at `/content/drive/MyDrive/RoadSight_Phase3`. If you already have that folder, run the setup cell as written. For a fresh setup, place the following two repository files under that folder, preserving their relative paths.

   | Required file | Purpose |
   | --- | --- |
   | [runs/night_expanded_aug_v04/weights/best.pt](runs/night_expanded_aug_v04/weights/best.pt) | Viewer checkpoint for both inference modes |
   | [fresh_night_test/images/c58bb853-256a6c3e.jpg](fresh_night_test/images/c58bb853-256a6c3e.jpg) | Nighttime demo photo |

2. Run the setup cell. It installs `ultralytics==8.3.253`, loads the weights, and selects a GPU when available or the CPU otherwise.
3. In the viewer cell, set `USE_DEMO_PHOTO = True` and `USE_CROPS = False`. Run it once, then change only `USE_CROPS` to `True` and rerun the same cell.
4. For your own road photo, set `USE_DEMO_PHOTO = False`, run the cell, and choose a JPG or PNG. The notebook displays the original and annotated photo side by side and writes the result to `viewer_outputs/<photo>_full_frame.png` or `<photo>_full_plus_crops.png`.

If setup reports missing weights, check the exact path in step 1, including the `weights` directory. A duplicated `RoadSight_Phase3/RoadSight_Phase3` after extraction places the checkpoint one level too deep.

## Worked examples

### A bicycle beside a white truck

In scene `c58bb853-256a6c3e`, look just left of the white truck. Full-frame inference missed the labeled bicycle and produced one unmatched box. The crop search recovered the bicycle at a crop cutoff of 0.15 and retained the unmatched box. Raising the crop cutoff to 0.25 lost the bicycle again.

| Full frame | Full frame and crops |
| --- | --- |
| ![Full-frame viewer output for the nighttime truck scene](viewer_outputs/c58bb853-256a6c3e_full_frame.png) | ![Crop-assisted output with the recovered bicycle beside the truck](viewer_outputs/c58bb853-256a6c3e_full_plus_crops.png) |

[Original photo](fresh_night_test/images/c58bb853-256a6c3e.jpg) · [Per-photo counts for all three settings](fresh_night_test/fresh_night_per_image.csv)

### A crop adds an alert on a negative scene

Scene `bd67113a-5b83fcdb` contained no labeled target vehicle. Full-frame inference returned zero vehicle boxes. Adding crops produced one false box at both tested crop cutoffs. This case explains why the evaluation counts alerts on negative scenes alongside recall on labeled vehicles. [Inspect the photo](fresh_night_test/images/bd67113a-5b83fcdb.jpg) · [Compare the three rows](fresh_night_test/fresh_night_per_image.csv)

### Why a motorcycle box can fail the evaluation

The 1,000-image run recorded the closest predictions for individual motorcycles. The examples below show how class, confidence, and box placement affect a match.

| Photo | Recorded prediction | Interpretation |
| --- | --- | --- |
| `b44a7e5f-37c27ba5.jpg` | Motorcycle, confidence 0.788, IoU 0.951 | Correct class, confident prediction, and close overlap |
| `bc709acb-5b7fbd2f.jpg` | Bicycle, confidence 0.023, IoU 0.712 | The closest box overlapped the motorcycle but assigned the wrong class |
| `b4620633-1c10abdb.jpg` | Motorcycle, confidence 0.094, IoU 0.443 | Even lowering the confidence cutoff would leave the box below the 0.50 overlap requirement |

[Motorcycle miss audit](runs/roadsight_night_10002/night_motorcycle_miss_audit.csv)

## How the viewer works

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

## Full-frame evaluation with the 1,000-image checkpoint

The evaluation used [these weights](runs/roadsight_night_10002/weights/best.pt), a 640-pixel inference size, and class-specific confidence cutoffs. Predictions were matched to previously unmatched labels of the same class at IoU ≥ 0.50. Recall is the fraction of labeled objects found. The denominator counts individual vehicles, so a 20-photo set can contain 12 labeled targets.

| Evaluation set | Class | Cutoff | Found / labeled | Recall | Missed | False boxes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Daytime validation, 39 photos | Bicycle | 0.30 | 3 / 23 | 13.0% | 20 | 5 |
| Daytime validation, 39 photos | Motorcycle | 0.20 | 1 / 3 | 33.3% | 2 | 0 |
| Held-out night, 20 photos | Bicycle | 0.30 | 2 / 4 | 50.0% | 2 | 0 |
| Held-out night, 20 photos | Motorcycle | 0.20 | 3 / 8 | 37.5% | 5 | 0 |

[Daytime results](runs/roadsight_night_10002/daytime_1000_full_frame.csv) · [Held-out night results](runs/roadsight_night_10002/held_out_night_full_frame_class_cutoffs.csv) · [Confidence sweep](runs/roadsight_night_10002/night_1000_confidence_sweep.csv)

## What changed as training grew

| Experiment | Saved result |
| --- | --- |
| 334 to 384 training images | On the nighttime development comparison, the 334-image model found 2/5 bicycles and 2/5 motorcycles. The 384-image model found 0/5 bicycles and 2/5 motorcycles. [Comparison](runs/motorcycle_expanded_384_cpu3/night_334_vs_384.csv) |
| RoadSight and pretrained detectors | On five development motorcycles, RoadSight found two with seven false motorcycle alerts. Pretrained YOLOv8n found zero with five false alerts. Pretrained YOLOv8s found one with one false alert. [Development results](motorcycle_comparison/development_summary.csv) |
| 1,000 to 2,000 training images | At fixed cutoffs on the night validation set, bicycle hits went from 3/5 to 2/5 and false bicycle boxes from 2 to 7. Both models found 2/5 motorcycles, with false motorcycle boxes increasing from 4 to 6. [Fixed-cutoff comparison](runs/roadsight_night_2000/night_val_1000_vs_2000_fixed_cutoffs.csv) |
| 10,000-image training run | YOLOv8n completed 60 epochs in Colab using 640-pixel inputs and a configured batch size of 16. The [repository training log](runs/roadsight_yolov8n_10000_e60/results.csv) is an earlier snapshot through epoch 10. The completed-run results below come from the Colab evaluation of the best checkpoint saved in Drive. |

The development comparisons informed model and threshold choices. The held-out table above reports a separate assessment on fresh nighttime scenes. With only four labeled bicycles there, recovering one additional bicycle moves bicycle recall by 25 percentage points. The project demonstrates still-image inspection and does not establish reliability for driving decisions.

## Completed 10,000-image experiment

After epoch 60, Ultralytics evaluated the best checkpoint on 74 validation images containing 59 labeled objects. Across rider, bicycle, and motorcycle classes, precision was 68.8%, recall was 34.4%, mAP50 was 41.6%, and mAP50–95 was 22.8%. The following comparison counts bicycles and motorcycles at fixed confidence cutoffs, so its recall values answer a different question from the aggregate validation metrics.

### Does more training data recover more vehicles?

Both models used full-frame inference at 640 pixels. Confidence cutoffs were 0.30 for bicycles and 0.20 for motorcycles. Each prediction could match one previously unmatched label of the same class at IoU ≥ 0.50.

| Split | Class | Labeled | Found, 1k → 10k | Recall, 1k → 10k | False boxes, 1k → 10k |
| --- | --- | ---: | ---: | ---: | ---: |
| Daytime validation, 39 photos | Bicycle | 23 | 3 → 4 | 13.0% → 17.4% | 5 → 2 |
| Daytime validation, 39 photos | Motorcycle | 3 | 1 → 1 | 33.3% → 33.3% | 0 → 5 |
| Held-out night, 20 photos | Bicycle | 4 | 2 → 3 | 50.0% → 75.0% | 0 → 0 |
| Held-out night, 20 photos | Motorcycle | 8 | 3 → 3 | 37.5% → 37.5% | 0 → 0 |

The larger model recovered one additional bicycle in each split. Four labeled bicycles account for the entire nighttime bicycle result, so one hit changes recall by 25 percentage points.

### Does a daytime motorcycle cutoff transfer to night?

The 10k model produced five false daytime motorcycle boxes across four photos at 0.20. In `b6219281-0695c9fd.jpg`, a second prediction on an already matched motorcycle counted as a false box even though its IoU was 0.559. In `b93bd867-726d338b.jpg`, the model assigned confidence 0.595 to a painted cup on a storefront. The one correct daytime detection scored 0.6101.

A sweep on the 39 daytime validation photos selected the lowest tested cutoff that retained the baseline hit and minimized false boxes. The selected cutoff, 0.60, was then applied unchanged to the 20 held-out night photos.

| Motorcycle cutoff | Daytime found / labeled | Daytime false boxes | Night found / labeled | Night false boxes |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 1/3 | 5 | 3/8 | 0 |
| 0.60 | 1/3 | 0 | 0/8 | 0 |

At night, the higher cutoff lost one motorcycle in [this scene](fresh_night_test/images/b3acb0a1-f459ea19.jpg) and two in [this scene](fresh_night_test/images/c55f5f07-1d069cfd.jpg). Nighttime motorcycle recall fell from 37.5% to 0%. We retained 0.20 for the nighttime model comparison. The daytime result at 0.60 rests on a single correct prediction in the same split used to select the cutoff.

## Reproduce or inspect an experiment

- **Pilot and lighting tests.** Start with [Phase 2](RoadSight_Phase2.ipynb) and [Phase 3](RoadSight_Phase3.ipynb). Use the [pilot manifest](data/roadsight_pilot/image_manifest.csv) to identify the splits and lighting groups. Compare the [baseline](runs/baseline_no_lighting_aug/original_vs_selective.csv) and [brightness-augmented results](runs/lighting_aug_v04/original_vs_selective.csv). Phase 3 cells share intermediate state, so run their preparation steps before dependent evaluations.
- **Larger training sets.** The [10k notebook](RoadSight_YOLOv8n_10k_Training.ipynb) contains dataset preparation, fresh training, resume, and evaluation cells. For the archived dataset, inspect [the YAML](training_10000/roadsight_10000.yaml), [training list](training_10000/train_10000.txt), and [validation list](training_10000/val_74.txt). These lists reference images across the project using absolute Colab Drive paths. Keep that directory layout or update both the YAML and the paths in the lists. Choose the fresh-training or resume cell to match your intent.
- **Metrics and annotations.** RoadSight uses class IDs `0 = rider`, `1 = bicycle`, and `2 = motorcycle`. YOLO label rows contain the class ID followed by normalized box center coordinates, width, and height. The viewer displays the two vehicle classes. The training log reports aggregate detection metrics across classes, while the evaluation CSVs report per-class counts at a specified cutoff.

## Repository guide

| Location | Contents |
| --- | --- |
| [data](data/) · [Phase 2 scene IDs](phase2_seen_ids.txt) | Pilot data, manifests, dataset definitions, and the 22 scene IDs inspected during Phase 2 |
| [night_evaluation](night_evaluation/) · [fresh_night_test](fresh_night_test/) | Nighttime development sweeps, fresh test photos, per-image results, and timing |
| [night_training_expansion](night_training_expansion/) · [motorcycle_training_expansion](motorcycle_training_expansion/) · [motorcycle_comparison](motorcycle_comparison/) | Candidate selection, expanded training sets, and detector comparisons |
| [night_training_1000](night_training_1000/) · [night_training_2000](night_training_2000/) · [training_10000](training_10000/) | Successive training lists, dataset configurations, and verified image-label pair records |
| [runs](runs/) · [experiments](experiments/) | Model checkpoints, run settings, learning curves, evaluation tables, and saved detection examples |
| [viewer_outputs](viewer_outputs/) | Annotated example PNGs, including the two modes shown above |
