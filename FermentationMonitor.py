import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Video to analyze (two folders above this script)
script_dir = os.path.dirname(os.path.abspath(__file__))
SELECTED_VIDEO = "moved_bucket"      # "lifecycle" or "moved_bucket"

VIDEO_SETTINGS = {
    "lifecycle": {                # bucket never moves
        "file": "Simulated_Fermentation_Lifecycle_75sec.mov",
        "roi": (335, 600, 132, 200),
        "activity_threshold": 0.005,
    },
    "moved_bucket": {
        "file": "Moved_Bucket.mov",
        "roi": (454, 726, 100, 100),
        "activity_threshold": 0.0018,
    },
}

settings = VIDEO_SETTINGS[SELECTED_VIDEO]
VIDEO_PATH = os.path.join(script_dir, "videos", settings["file"])

# ROI tracking settings
TRACK_SCALE = 0.5      # coarse tracking runs on a half-size image
FINE_RADIUS = 4        # full-resolution refinement searches +/- this many px
ANCHOR_PADDING = 250   # pixels around the ROI used as the tracked patch
SEARCH_RADIUS = 80     # max px the bucket can travel between frames
MIN_MATCH_SCORE = 0.6  # below this the bucket counts as lost
MOVING_STEP_PX = 3.0   # px shift per frame that counts as "bucket moving"

LOCAL_PADDING = 60     # pixels around the ROI used as the small tip patch
LOCAL_RADIUS = 15      # how far (px) the tip patch may differ from the prediction
LOCAL_SMOOTHING = 0.3  # 0-1, higher = correction reacts faster but jitters more
MIN_LOCAL_SCORE = 0.5  # ignore the tip patch when it matches worse than this

def prepare_tracking_image(gray_frame):
    small = cv2.resize(gray_frame, None, fx=TRACK_SCALE, fy=TRACK_SCALE,
                       interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)

def find_template(image, template, expected_xy=None, radius=None):
    """Returns ((x, y), score): sub-pixel top-left of the best match."""
    template_h, template_w = template.shape
    image_h, image_w = image.shape

    if expected_xy is None:
        x0, y0, x1, y1 = 0, 0, image_w, image_h
    else:
        ex = int(round(expected_xy[0]))
        ey = int(round(expected_xy[1]))
        x0 = max(0, ex - radius)
        y0 = max(0, ey - radius)
        x1 = min(image_w, ex + template_w + radius)
        y1 = min(image_h, ey + template_h + radius)

    search = image[y0:y1, x0:x1]

    if search.shape[0] < template_h or search.shape[1] < template_w:
        return None, -1.0

    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(result)

    # Sub-pixel refinement
    sub_x = 0.0
    sub_y = 0.0

    if 0 < px < result.shape[1] - 1:
        left, mid, right = result[py, px - 1], result[py, px], result[py, px + 1]
        denominator = left - 2 * mid + right
        if denominator != 0:
            sub_x = 0.5 * (left - right) / denominator

    if 0 < py < result.shape[0] - 1:
        up, mid, down = result[py - 1, px], result[py, px], result[py + 1, px]
        denominator = up - 2 * mid + down
        if denominator != 0:
            sub_y = 0.5 * (up - down) / denominator

    return (x0 + px + sub_x, y0 + py + sub_y), float(score)

def extract_roi(gray_frame, roi_x, roi_y, roi_w, roi_h):
    """Crop the ROI at a (possibly fractional) position and blur it."""
    center = (roi_x + (roi_w - 1) / 2.0, roi_y + (roi_h - 1) / 2.0)
    cropped = cv2.getRectSubPix(gray_frame, (roi_w, roi_h), center)
    return cv2.GaussianBlur(cropped, (5, 5), 0)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(f"Unable to open video: {os.path.abspath(VIDEO_PATH)}")

ret, frame = cap.read()

if ret:
    # Resize the frame for display
    scale = 0.4

    preview = cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale
    )

    # Select ROI on the smaller preview
    #roi_preview = cv2.selectROI(
     #   "Select Bubbling Area",
      #  preview,
       # fromCenter=False
    #)

    # Convert coordinates to original resolution
   # x, y, w, h = roi_preview

   # x = round(x / scale)
    #y = round(y / scale)
    #w = round(w /scale)
    #h = round(h / scale)

    roi = settings["roi"]

    print(f"Selected ROI: {roi}")
x, y, w, h = roi

ACTIVITY_THRESHOLD = settings["activity_threshold"]

first_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Crop + Gaussian filter the ROI on the first frame
blurred_roi = extract_roi(first_gray, x, y, w, h)

# Store the processed first frame
previous_roi = blurred_roi

# Set up the bucket tracker on the first frame
frame_height, frame_width = first_gray.shape

anchor_x0 = max(0, x - ANCHOR_PADDING)
anchor_y0 = max(0, y - ANCHOR_PADDING)
anchor_x1 = min(frame_width, x + w + ANCHOR_PADDING)
anchor_y1 = min(frame_height, y + h + ANCHOR_PADDING)

tracking_first = prepare_tracking_image(first_gray)

template_x0 = int(round(anchor_x0 * TRACK_SCALE))
template_y0 = int(round(anchor_y0 * TRACK_SCALE))
template_x1 = int(round(anchor_x1 * TRACK_SCALE))
template_y1 = int(round(anchor_y1 * TRACK_SCALE))

anchor_template = tracking_first[template_y0:template_y1,
                                 template_x0:template_x1].copy()

# Full-resolution version of the same patch (for fine refinement)
anchor_x0 = int(round(template_x0 / TRACK_SCALE))
anchor_y0 = int(round(template_y0 / TRACK_SCALE))
anchor_x1 = int(round(template_x1 / TRACK_SCALE))
anchor_y1 = int(round(template_y1 / TRACK_SCALE))

anchor_template_full = cv2.GaussianBlur(first_gray, (5, 5), 0)[
    anchor_y0:anchor_y1, anchor_x0:anchor_x1].copy()

anchor_start_x = float(anchor_x0)
anchor_start_y = float(anchor_y0)
tracker_x = anchor_start_x
tracker_y = anchor_start_y

# Small patch right around the ROI (the tube tip) for the local correction
local_x0 = max(0, x - LOCAL_PADDING)
local_y0 = max(0, y - LOCAL_PADDING)
local_x1 = min(frame_width, x + w + LOCAL_PADDING)
local_y1 = min(frame_height, y + h + LOCAL_PADDING)

local_template = cv2.GaussianBlur(first_gray, (5, 5), 0)[
    local_y0:local_y1, local_x0:local_x1].copy()

correction_x = 0.0
correction_y = 0.0

search_radius_scaled = int(round(SEARCH_RADIUS * TRACK_SCALE))

# Per-frame tracking results (index 0 = first frame)
roi_positions = [(float(x), float(y))]
tracking_scores = [1.0]
bucket_moving = [False]
tracking_lost = [False]

previous_offset_x = 0.0
previous_offset_y = 0.0

motion_scores = []
raw_motion_scores = []

frame_number = 1

while True:
    ret, next_frame = cap.read()
    
    if not ret:
        break    
    
    frame_number += 1

    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    # Track the bucket
    tracking_image = prepare_tracking_image(next_gray)

    blurred_full = cv2.GaussianBlur(next_gray, (5, 5), 0)

    # Coarse search near the previous position
    found_xy, match_score = find_template(
        tracking_image, anchor_template,
        (tracker_x * TRACK_SCALE, tracker_y * TRACK_SCALE),
        search_radius_scaled
    )

    # Not found nearby -> search the whole frame
    if found_xy is None or match_score < MIN_MATCH_SCORE:
        found_xy, match_score = find_template(tracking_image, anchor_template)

    lost = found_xy is None or match_score < MIN_MATCH_SCORE

    if not lost:
        coarse_x = found_xy[0] / TRACK_SCALE
        coarse_y = found_xy[1] / TRACK_SCALE

        # Fine search at full resolution
        fine_xy, fine_score = find_template(
            blurred_full,
            anchor_template_full,
            (coarse_x, coarse_y),
            FINE_RADIUS
        )

        if fine_xy is not None:
            tracker_x, tracker_y = fine_xy
            match_score = fine_score
        else:
            tracker_x, tracker_y = coarse_x, coarse_y

    # How far the big patch says the bucket is from its first-frame position
    offset_x = tracker_x - anchor_start_x
    offset_y = tracker_y - anchor_start_y

    # Local correction: find the small tip patch near where we expect it
    if not lost:
        local_xy, local_score = find_template(
            blurred_full,
            local_template,
            (local_x0 + offset_x + correction_x,
             local_y0 + offset_y + correction_y),
            LOCAL_RADIUS
        )

        if local_xy is not None and local_score >= MIN_LOCAL_SCORE:
            measured_x = local_xy[0] - local_x0 - offset_x
            measured_y = local_xy[1] - local_y0 - offset_y

            # Move the correction part of the way toward the measurement
            correction_x += LOCAL_SMOOTHING * (measured_x - correction_x)
            correction_y += LOCAL_SMOOTHING * (measured_y - correction_y)

    # Total movement of the ROI from the first frame
    total_x = offset_x + correction_x
    total_y = offset_y + correction_y

    step = np.hypot(offset_x - previous_offset_x, offset_y - previous_offset_y)
    moving = lost or step > MOVING_STEP_PX

    previous_offset_x = offset_x
    previous_offset_y = offset_y

    # Move the ROI with the bucket
    roi_x = x + total_x
    roi_y = y + total_y

    roi_positions.append((roi_x, roi_y))
    tracking_scores.append(match_score)
    bucket_moving.append(moving)
    tracking_lost.append(lost)

    # Crop the ROI at its tracked position and blur it
    current_roi = extract_roi(next_gray, roi_x, roi_y, w, h)
    
    # Calculate the difference between consecutive frames
    difference = cv2.absdiff(previous_roi, current_roi)

    # Identify pixels with significant changes
    threshold_value = 25

    _, motion_mask = cv2.threshold(
        difference,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )

    # Count pixels that exceeded the threshold
    changed_pixels = cv2.countNonZero(motion_mask)

    # Calculate the fraction of the ROI that changed
    total_pixels = w * h
    motion_score = changed_pixels / total_pixels

    raw_motion_scores.append(motion_score)

    # While the bucket is moving, hold the last good score
    if moving:
        motion_score = motion_scores[-1] if motion_scores else 0.0

    motion_scores.append(motion_score)

    # Update the previous frame for the next iteration
    previous_roi = current_roi

moving_indices = np.where(bucket_moving)[0]
if len(moving_indices) > 0:
    print(f"Bucket moved/lost on frames {moving_indices[0]} to "
          f"{moving_indices[-1]} ({len(moving_indices)} frames)")

# Tracking report
positions = np.array(roi_positions)
scores = np.array(tracking_scores)
moving_flags = np.array(bucket_moving)
lost_flags = np.array(tracking_lost)

steps = np.hypot(*np.diff(positions, axis=0).T)
locked_steps = steps[~moving_flags[1:]]
drift = np.hypot(*(positions - positions[0]).T)

print("----- Tracking report -----")
print(f"Frames tracked:        {len(positions)}")
print(f"Locked on:             {100 * np.mean(~moving_flags & ~lost_flags):.1f}% of frames")
print(f"Bucket moving:         {np.count_nonzero(moving_flags)} frames")
print(f"Tracking lost:         {np.count_nonzero(lost_flags)} frames")
print(f"Match score:           mean {scores.mean():.3f} | min {scores.min():.3f}")
print(f"Jitter while locked:   median {np.median(locked_steps):.2f} px | 99th pct {np.percentile(locked_steps, 99):.2f} px")
print(f"ROI travel from start: max {drift.max():.1f} px | final {drift[-1]:.1f} px")

# Set the threshold for significant motion activity
activity_threshold = ACTIVITY_THRESHOLD

# Create a Boolean array identifying active frames
active_frames = np.array(motion_scores) > activity_threshold

# Count how many frame comparisons exceeded the threshold
active_count = np.count_nonzero(active_frames)

# Track whether the previous comparison was active
was_active = False

# Count the number of times activity begins
event_count = 0

for is_active in active_frames:

    if is_active and not was_active:
        event_count += 1

    was_active = is_active
    
# Find the positions of active frame comparisons
active_indices = np.where(active_frames)[0]

# Find the gaps between consecutive active comparisons
gaps = np.diff(active_indices)

# Maximum inactive gap to merge (seconds)
merge_gap_seconds = 0.3

fps = cap.get(cv2.CAP_PROP_FPS)

# Convert the time threshold into frames
merge_gap_frames = round(merge_gap_seconds * fps)

# Count gaps that are long enough to separate events
separating_gaps = np.sum(
    (gaps - 1) > merge_gap_frames
)

# Each separating gap divides two events
grouped_event_count = separating_gaps + 1 if len(active_indices) > 0 else 0

# Find gaps that separate distinct bubbling events
separation_positions = np.where(
    (gaps - 1) > merge_gap_frames
)[0]

if len(active_indices) > 0:
    event_start_indices = np.concatenate((
        [active_indices[0]],
        active_indices[separation_positions + 1]
    ))
else:
    event_start_indices = np.array([], dtype=int)

#Generate timestamps for each motion score
times = np.arange(1, len(motion_scores) + 1) / fps

# Convert event start indices into timestamps
event_start_times = (event_start_indices + 1) / fps

# Sliding-window configuration
window_seconds = 5
update_seconds = 1
motion_threshold = ACTIVITY_THRESHOLD

window_frames = round(window_seconds * fps)
update_frames = round(update_seconds * fps)

# Convert motion scores into binary activity values
activity_flags = (
    np.array(motion_scores) > motion_threshold
).astype(int)

# Store results for each measurement window
window_times = []
window_percentages = []

for end in range(window_frames, len(activity_flags) + 1, update_frames):

    start = end - window_frames

    window = activity_flags[start:end]

    activity_percentage = np.mean(window) * 100

    window_times.append(times[end - 1])
    window_percentages.append(activity_percentage)

# Calculate the longest inactive period in each window
longest_inactive_gaps = []

for end in range(window_frames, len(activity_flags) + 1, update_frames):

    start = end - window_frames
    window = activity_flags[start:end]

    longest_gap = 0
    current_gap = 0

    for is_active in window:
        if is_active == 0:
            current_gap += 1
            longest_gap = max(longest_gap, current_gap)
        else:
            current_gap = 0

    longest_inactive_gaps.append(longest_gap / fps)

# Display measurements at 5-second intervals
for t, percentage, gap in zip(
    window_times,
    window_percentages,
    longest_inactive_gaps
):
    if round(t) % 5 == 0:
        print(
            f"{t:.0f}s | Activity: {percentage:.2f}% | "
            f"Longest inactive gap: {gap:.2f}s"
        )

# Assign fermentation status based on activity percentage
fermentation_statuses = []

for percentage, gap in zip(
    window_percentages,
    longest_inactive_gaps
):

    if percentage >= 20:
        status = "HIGH ACTIVITY"

    elif percentage == 0:
        status = "INACTIVE"

    elif gap >= 2.5:
        status = "INTERMITTENT"

    else:
        status = "LOW ACTIVITY"

    fermentation_statuses.append(status)

# Print fermentation status changes
previous_status = None

for time, percentage, status in zip(
    window_times,
    window_percentages,
    fermentation_statuses
):

    if status != previous_status:
        print(
            f"Time: {time:.1f}s | "
            f"Status: {status} | "
            f"Activity: {percentage:.2f}%"
        )

    previous_status = status

# Identify periods of significant motion
motion_array = np.array(motion_scores)

motion_threshold = ACTIVITY_THRESHOLD

active = motion_array > motion_threshold

# Find transitions from inactive to active
activity_starts = np.where(
    active & ~np.concatenate(([False], active[:-1]))
)[0]

# Convert detected activity starts into timestamps
activity_start_times = times[activity_starts]

# Calculate time between activity starts
activity_intervals = np.diff(activity_start_times)

print("Activity intervals:", activity_intervals)

# Find indices of frames with significant motion
active_indices = np.where(active)[0]

# Calculate inactive gaps between active frames
gaps = np.diff(active_indices) - 1

# Define maximum gap to merge into one disturbance
merge_gap_frames = round(0.3 * fps)

# Identify gaps separating distinct disturbances
separation_positions = np.where(
    gaps > merge_gap_frames
)[0]

# Find the beginning of each grouped disturbance
if len(active_indices) > 0:
    disturbance_start_indices = np.concatenate((
        [active_indices[0]],
        active_indices[separation_positions + 1]
    ))
else:
    disturbance_start_indices = np.array([], dtype=int)

# Convert to timestamps
disturbance_times = times[disturbance_start_indices]

# Calculate intervals between grouped disturbances
disturbance_intervals = np.diff(disturbance_times)

print("Grouped disturbance intervals:")
print(np.round(disturbance_intervals, 2))

# Reopen the video for annotated playback
playback = cv2.VideoCapture(VIDEO_PATH)

if not playback.isOpened():
    print("Error: Unable to reopen video.")
else:
    print("Video successfully reopened for playback.")

# Get original video dimensions
frame_width = int(playback.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(playback.get(cv2.CAP_PROP_FRAME_HEIGHT))

#print(f"Video dimensions: {frame_width} x {frame_height}")

# Configure annotated video output
output_path = "fermentation_monitor_output.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (frame_width, frame_height)
)

if not video_writer.isOpened():
    raise RuntimeError("Unable to create output video.")

print(f"Saving annotated video to: {output_path}")

# Display video with ROI outline
playback_index = 0

while True:

    ret, frame = playback.read()

    if not ret:
        break

    track_index = min(playback_index, len(roi_positions) - 1)
    playback_index += 1

    roi_x, roi_y = roi_positions[track_index]

    if tracking_lost[track_index]:
        roi_color = (0, 0, 255)
        tracking_text = "LOST"
    elif bucket_moving[track_index]:
        roi_color = (0, 165, 255)
        tracking_text = "BUCKET MOVING"
    else:
        roi_color = (0, 255, 0)
        tracking_text = "LOCKED"

    cv2.rectangle(
        frame,
        (round(roi_x), round(roi_y)),
        (round(roi_x) + w, round(roi_y) + h),
        roi_color,
        2
    )

    # Determine current video timestamp
    current_time = playback.get(cv2.CAP_PROP_POS_MSEC) / 1000

    # Default status during the first 5 seconds
    current_status = "ANALYZING"
    current_percentage = 0.0

    # Find the most recent completed measurement window
    for time, percentage, status in zip(
        window_times,
        window_percentages,
        fermentation_statuses
    ):
        if time <= current_time:
            current_status = status
            current_percentage = percentage
        else:
            break

        # Draw a dark background for the status panel
    cv2.rectangle(
        frame,
        (20, 35),
        (650, 290),
        (35, 35, 35),
        -1
    )

    # Select color based on fermentation status
    status_colors = {
        "HIGH ACTIVITY": (0, 255, 0),
        "LOW ACTIVITY": (0, 255, 255),
        "INTERMITTENT": (0, 165, 255),
        "INACTIVE": (0, 0, 255),
        "ANALYZING": (180, 180, 180)
    }

    status_color = status_colors[current_status]

    # Draw fermentation status on video
    cv2.putText(
        frame,
        f"Status: {current_status}",
        (40, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (status_color),
        2
    )

    cv2.putText(
        frame,
        f"Activity: {current_percentage:.2f}%",
        (40, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Time: {current_time:.1f}s",
        (40, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"ROI: {tracking_text}",
        (40, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        roi_color,
        2
    )

    # Save the full-resolution annotated frame
    video_writer.write(frame)

    # Resize for display
    display_frame = cv2.resize(
        frame,
        None,
        fx=0.4,
        fy=0.4
    )

    cv2.imshow("Fermentation Monitor", display_frame)

    # Press Q to stop playback
    if cv2.waitKey(round(1000 / fps)) & 0xFF == ord('q'):
        break

playback.release()
video_writer.release()
cv2.destroyAllWindows()

print("Annotated video saved successfully.")
'''
# Print each detected event and its timestamp
for i, event_time in enumerate(event_start_times, start=1):
    print(f"Event {i}: {event_time:.2f} seconds")

# Calculate the time between consecutive bubbling events
bubble_intervals = np.diff(event_start_times)

# Calculate the average interval
average_interval = np.mean(bubble_intervals)

print("Bubble intervals (seconds):", bubble_intervals)
print("Average interval (seconds):", average_interval)

print("Event start times:", event_start_times)

print("Event start indices:", event_start_indices)

print("Merge gap threshold (frames):", merge_gap_frames)
print("Grouped bubbling events:", grouped_event_count)

# Print gaps containing at least one inactive comparison
print("Inactive gaps (frames):", gaps[gaps > 1] - 1)

print("Detected activity periods:", event_count)

print("Active frame comparisons:", active_count)
print("Total frame comparisons:", len(motion_scores))

# Generate timestamps for each motion score
times = np.arange(1, len(motion_scores) + 1) / fps

# Analyze motion scores during inactive phase
inactive_scores = np.array(motion_scores)[times >= 50]

# Evaluate activity within each simulated phase
motion_array = np.array(motion_scores)

phases = [
    ("High", 0, 15),
    ("Low", 15, 25),
    ("Intermittent", 25, 45),
    ("Inactive", 45, 75)
]

motion_threshold = ACTIVITY_THRESHOLD

for name, start, end in phases:
    phase_scores = motion_array[(times >= start) & (times < end)]

    active_frames = np.count_nonzero(
        phase_scores > motion_threshold
    )

    activity_percentage = (
        active_frames / len(phase_scores)
    ) * 100

    print(f"{name}: {activity_percentage:.2f}% active")

print("Average inactive motion:", np.mean(inactive_scores))
print("Maximum inactive motion:", np.max(inactive_scores))
print("Inactive frames above 0.005:",
      np.count_nonzero(inactive_scores > 0.005))
print("Total inactive frames:", len(inactive_scores))

# Convert frame comparisons into timestamps
times = np.arange(1, len(motion_scores) + 1) / fps

# Create the graph
plt.figure(figsize=(10, 5))

plt.plot(times, motion_scores)

plt.axhline(
    y=activity_threshold,
    color="green",
    linestyle="--",
    label="Activity Threshold"
)

# Mark the detected start of each bubbling event
plt.scatter(
    event_start_times,
    np.interp(event_start_times, times, motion_scores),
    color="red",
    marker="o",
    label="Detected bubbling events"
)

plt.legend()

plt.xlabel("Time (seconds)")
plt.ylabel("Motion Score")
plt.title("Fermentation Bubbling Activity Over Time")

plt.grid(True)

plt.show()
'''

cap.release()
cv2.destroyAllWindows()