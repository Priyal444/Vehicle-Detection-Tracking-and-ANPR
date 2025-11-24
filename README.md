This project contains the complete codebase for a vehicle detection, tracking, and ANPR system. The code is provided in a single .zip file, which includes all necessary scripts, configuration files, and a sample output directory. The results are presented in an annotated video, a detailed per-frame CSV file, and a JSON summary.

Dataset:
The system was developed and tested using a traffic video from Kaggle:

Source: https://www.kaggle.com/datasets/nimishshandilya/car-number-plate-video

File: Traffic Control CCTV.mp4

Overview:
This project provides an end-to-end computer vision pipeline for vehicle detection, classification, tracking, and Automatic Number Plate Recognition (ANPR). The system is designed to be modular, extensible, and configurable for different environments.

Core Components & Model Choices:
The pipeline is built on a series of specialized models and algorithms:

Vehicle Detection & Classification: The system uses a YOLOv8n model, a lightweight version of the YOLO (You Only Look Once) family. This model is responsible for detecting and classifying vehicles in each frame, mapping generic COCO classes (car, bus, truck) to custom types (4-wheeler, heavy, etc.).

Object Tracking: The DeepSORT algorithm is used to maintain consistent track IDs for each vehicle. The small red dots at the center of each bounding box represent the vehicle's centroid, which the tracker uses to predict the vehicle's movement and prevent ID switching, even during occlusions.

ANPR: The ANPR module uses a separate YOLOv8 model specifically fine-tuned for license plate detection. Once a plate is found, EasyOCR is used to read the characters. This raw text is then refined using temporal voting and regex rules to ensure a stable and accurate final reading.

Technical Details
How it Works:
The pipeline operates in a sequential manner:
A video frame is fed into the YOLOv8n detector.
The detections are passed to the DeepSORT tracker, which assigns and maintains unique track IDs for each vehicle.

Based on the red and blue lines defined in the video, the system identifies a Region of Interest (ROI). Only vehicles within this zone are sent to the ANPR module. This reduces computational overhead and focuses processing on the most relevant area.

The ANPR module attempts to read the license plate and returns a text string and confidence score.
All the information (track ID, type, speed, plate number, etc.) is logged to a CSV file and rendered on an annotated video.

File Breakdown:
The project's files are structured according to their function:

Task A: Vehicle Detection & Tracking

detector.py: Detects and classifies vehicles using YOLOv8.

tracker.py: Maintains track IDs for each vehicle using DeepSORT.

utils.py: Contains helper functions for drawing on video and saving outputs.

main.py: Orchestrates the entire vehicle detection and tracking pipeline.

Task B: ANPR Integration

anpr.py: Contains the logic for number plate detection, OCR, and temporal voting.

Configuration & Output:

config.yaml: Central file to configure all parameters for both tasks.

requirements.txt: Lists all Python dependencies.

outputs/: Directory for the generated CSV, JSON, and annotated video files.

Limitations
The following are key limitations:

Video Quality:  For the tasks to be fully successful, a proper video setup is required that captures clear details and number plates.

Vehicle Classification: The system's classification accuracy is limited by the training data of the YOLO model. For instance, a four-wheeler with a large or boxy body, like a jeep, may be incorrectly classified as a heavy vehicle.

Occlusion: The system may not detect smaller vehicles that are completely hidden behind larger objects.

Glare and Motion Blur: Due to glare on the number plate or high-speed overtaking, the characters may not be clearly visible, leading to inaccurate data capture.

Speed Estimation: While the system provides a speed estimate, it is a rough approximation. To get the true, accurate speed of vehicles, a proper camera calibration is required to convert pixels to real-world units.


Install dependencies:

pip install -r requirements.txt
Place your video file (Traffic Control CCTV.mp4 from Kaggle) in the data/ directory.

Download the models:
yolov8n.pt (for vehicle detection): https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt

license_plate_detector.pt  (for license plate detection): https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt

Edit config.yaml to adjust thresholds and parameters for your environment.

Run the pipeline:


python main.py --config config.yaml
