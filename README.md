# FermentationMonitor

A computer vision system that monitors fermentation from video, with no sensors in the vessel and no changes to your equipment.

## How it works in the real world

Fermentation produces CO2. In a blow-off setup, a hose runs from the fermentation tank into a bucket of water, and the gas escapes as bubbles at the hose exit. The bubbling rate shows how fermentation is going: vigorous at first, then slower, then irregular, then nothing. A camera pointed at the bucket can watch that for you.

## What we built

FermentationMonitor turns video of the hose exit into a live bubbling status.

**1. Motion analysis**
- Crop a small region of interest (ROI) around the hose exit, convert it to grayscale and blur it.
- Compare consecutive frames and compute a motion score: the fraction of ROI pixels that changed.
- Classify activity over a 5-second sliding window (updated every second):

| Status | Rule |
|---|---|
| High | activity >= 20% |
| Low | activity < 20% and longest inactive gap < 2.5 s |
| Intermittent | activity < 20% and longest inactive gap >= 2.5 s |
| Inactive | no significant motion in the window |

We never detect or count individual bubbles, so overlapping bubbles and vigorous CO2 release are not a problem.

**2. Dynamic ROI tracking**

A fixed ROI breaks as soon as the bucket is bumped: it ends up on the bucket wall or floor, sees no motion, and wrongly reports that fermentation stopped. Dynamic ROI tracking keeps the ROI on the hose exit:
- **Coarse-to-fine template matching:** a large patch of bucket surface is matched at half resolution, then refined at full resolution with sub-pixel accuracy.
- **Tip correction:** a small patch around the hose exit fixes the small error caused by the bucket turning slightly.
- **Tracking states:** each frame is **Locked** (motion analyzed normally), **Bucket Moving** (shift > 3 px per frame, motion score held) or **Lost** (match score < 0.6, ROI holds its last position). Holding the score means the bucket moving is never counted as bubbling.

The annotated output video shows the ROI box in green, orange or red for these states, plus the current status and activity percentage.

## Results

- **Lifecycle video (75 s, simulated):** 55 of 59 sliding windows classified correctly (93.2%). All four errors are Intermittent windows that fall between bubbling spikes.
- **Moved-bucket video (689 frames):** the bucket slides about 156 px in 0.6 s, and the tracker is never lost. The tracked ROI reports 10.9% active frames after the move, versus 0% for a fixed ROI.
- **Speed:** about 23 fps on 1080x1920 video.

## Run it

```bash
pip3 install opencv-python numpy matplotlib
python3 FermentationMonitor.py
```

Put your videos in the `videos/` folder and set the video file, ROI and activity threshold at the top of `FermentationMonitor.py`. The annotated video is saved as `fermentation_monitor_output.mp4`. Press **Q** to stop playback early.

## Limitations

- The tracker models translation only, so a large rotation or tilt of the bucket would lower the match score.
- The ROI and activity threshold are set per video.
- Tested on one simulated lifecycle clip and one moved-bucket clip, not a full real fermentation.

## Team

Blake McNamara and Harsh Gala. CS 4391 Foundations of Computer Vision, The University of Texas at Dallas.
