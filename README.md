# Real-Time Computer Vision Pipeline

A local computer vision system offering two distinct approaches to real-time video analysis via Ollama VLMs. Both modes run entirely on your machine and support webcam or screen capture input.

## Core Capabilities

This project provides two operational modes optimized for different use cases:

**Object Detection Mode** - Combines YOLO/SAM detection with per-object VLM labeling. Identifies and tracks individual objects across frames with persistent IDs. Includes optional face/person censoring for privacy applications.

**Motion Analysis Mode** - Uses multi-algorithm motion detection to trigger intelligent scene analysis. Analyzes the full frame context only when significant motion is detected, maximizing efficiency and responsiveness.

Both modes integrate with any Ollama-compatible VLM supporting image inputs.

## Technical Implementation

### Object Detection Mode (`object_detector.py`)

Optimal for precise object identification, multi-object tracking, and scenarios requiring individual object analysis.

**Pipeline:**

**Detection Phase**: YOLO/SAM runs inference every N frames (configurable via `--frame-delay`), filtering results by confidence threshold.

**Object Persistence**: Each detected object receives a unique ID stored in `prev_box_ids`. Bounding box coordinates are maintained in `prev_boxes` for cross-frame tracking.

**Tracking Algorithm**: Uses center point calculation combined with IoU (Intersection over Union) matching to maintain stable object IDs across frames. Updates `prev_boxes` with new positions while preserving UIDs.

**Labeling Pipeline**: Detected objects are queued asynchronously. Each frame crop is base64-encoded and sent to the Ollama server via POST request. The VLM generates descriptive text labels for each object.

**Privacy Mode**: When `--censor` is enabled, objects classified as "person" are pixelated. These objects bypass both labeling and bounding box rendering.

### Motion Analysis Mode (`analyzer.py`)

Optimal for scene understanding, activity recognition, and applications requiring low latency with high frame rates.

**Architecture:**

**Triple-Layer Motion Detection System**:

1. **Background Subtraction** (MOG2 or KNN algorithms)
   - MOG2: Mixture of Gaussians model with adaptive lighting compensation
   - KNN: K-Nearest Neighbors approach for complex background handling
   - Primary function: Detecting new objects entering the frame

2. **Frame Difference Analysis**
   - Pixel-level comparison between consecutive frames
   - Operates at 2x sensitivity (half the motion area threshold)
   - Primary function: Capturing immediate movements and gesture recognition

3. **Structural Similarity Index (SSIM)**
   - Template matching across longer time intervals
   - Evaluates overall scene composition changes
   - Primary function: Detecting camera movement and major scene transitions
   - Default threshold: 0.9 (90% similarity required to suppress analysis)

**Processing Flow**: Motion detection algorithms run continuously in the main thread. When motion exceeds configured thresholds, the full frame is queued for asynchronous VLM analysis. This architecture maintains real-time frame rates while processing expensive VLM inference in the background.

## Roadmap

SAM integration for improved object segmentation and mask generation.

## System Requirements

- Python 3.10 or higher
- Ollama installation with at least one vision-capable model
- YOLO model weights (default: `yolo11n.pt`)
- Camera and screen capture permissions (OS-dependent)

## Setup

Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Start Ollama server:
```bash
ollama serve
```

Launch desired mode:

```bash
# Object Detection
python object_detector.py [options]

# Motion Analysis
python analyzer.py [options]
```

## Configuration Parameters

### Object Detection Mode

- `--vlm` (str): VLM model identifier. Default: `llava:7b`
- `--detection-model` (str): Path to YOLO weights file. Default: `yolo11n.pt`
- `--server` (str): Ollama API endpoint. Default: `http://localhost:11434`
- `--confidence` (float): Detection confidence threshold for filtering. Default: `0.3`
- `--frame-delay` (int): Frame interval between YOLO inference passes. Default: `5`
- `--censor` (bool): Enable person/face pixelation. Default: `False`
- `--source` (int): Video input source. `0` = webcam, `1` = screen capture. Default: `0`

### Motion Analysis Mode

- `--vlm` (str): VLM model identifier. Default: `qwen2.5vl:7b`
- `--subtractor` (str): Background subtraction algorithm. Options: `MOG2`, `KNN`. Default: `KNN`
- `--server` (str): Ollama API endpoint. Default: `http://localhost:11434`
- `--motion` (float): Motion sensitivity threshold. Higher values require more motion to trigger. Default: `0.3`
- `--frame-delay` (int): Frame interval between potential analysis triggers. Default: `1`
- `--source` (int): Video input source. `0` = webcam, `1` = screen capture. Default: `0`

## Usage Examples

### Object Detection Mode

Default configuration with webcam input:
```bash
python object_detector.py
```

Enable privacy censoring with screen capture:
```bash
python object_detector.py --censor True --source 1
```

Custom VLM and model weights:
```bash
python object_detector.py --vlm llava:13b --detection-model face/last.pt
```

### Motion Analysis Mode

Default configuration with webcam:
```bash
python analyzer.py
```

MOG2 subtractor with increased motion sensitivity:
```bash
python analyzer.py --subtractor MOG2 --motion 0.5
```

Screen capture with alternative VLM:
```bash
python analyzer.py --source 1 --vlm llava:7b
```

## Performance Characteristics

| Mode | Frame Rate | Primary Use Case | Resource Utilization |
|------|------------|------------------|----------------------|
| Object Detection | 0.3-0.5 FPS | Precise object identification and tracking | High (YOLO + VLM inference) |
| Motion Analysis | 15-30 FPS | Scene understanding and activity recognition | Low (Motion detection + selective VLM) |

## Motion Detection Technical Details

### Background Subtraction Algorithms

**MOG2 (Mixture of Gaussians)**
- Maintains Gaussian mixture model for each pixel
- Adapts to gradual lighting changes
- Suitable for outdoor and variable lighting scenarios

**KNN (K-Nearest Neighbors)**
- Uses K-nearest neighbor classification for background modeling
- Better performance with complex, dynamic backgrounds
- Higher computational cost than MOG2

**Function**: Identifies new objects appearing in the static background model.

### Frame Difference Analysis

Computes pixel-wise differences between consecutive frames. Uses 50% of the motion area threshold for heightened sensitivity to quick movements. Effective for gesture detection and rapid motion tracking.

### Structural Similarity Index

Performs template matching between frames separated by configurable time intervals. SSIM threshold of 0.9 means frames with less than 90% similarity trigger VLM analysis. Captures camera motion, major scene changes, and gradual transitions that frame differencing misses.

### Internal Parameters

- `motion_area_threshold`: Minimum contour area (in pixels) to trigger analysis. Default: 5000
- `ssim_threshold`: Structural similarity cutoff for scene change detection. Default: 0.9
- `buffer_size`: Frame buffer depth for temporal comparison. Default: 10

## Implementation Notes

- VLM must support image inputs via Ollama's `/api/generate` endpoint with `images` field
- Object detection mode auto-downloads YOLO weights on first run if not present
- Motion analysis mode provides superior frame rates for real-time applications
- Asynchronous architecture decouples video processing from VLM inference latency
- Both modes support identical video source configurations
