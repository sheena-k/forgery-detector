A forensic tool designed to detect tampering in ID documents and images using Error Level Analysis (ELA) and DINOv2 semantic feature matching.

Overview
This project provides a multi-layered approach to image forensics:

ELA Engine: Detects inconsistencies in JPEG compression levels to highlight digitally altered regions.

DINOv2 Analysis: Uses Vision Transformers (ViT) to extract semantic features and identify structural anomalies that traditional metadata analysis might miss.

Forensic Reporting: Generates a comprehensive PDF/JSON report detailing the probability of forgery.

Tech Stack
Language: Python 3.10+

Core Libraries: OpenCV, Pillow, PyTorch

Model: DINOv2 (Facebook Research)