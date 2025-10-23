# 🐐 Goat ORF Detection API

A FastAPI-based machine learning API for detecting ORF (Contagious Ecthyma) in goats using a trained MobileNetV2 model. This API provides clear, actionable predictions with a 50% confidence threshold.

## 📋 Features

* **AI-Powered Detection**: Classifies goats as ORF (sick) or Healthy
* **Clear Predictions**: Simple "SICK" or "NOT SICK" messages
* **Confidence Scoring**: Percentage-based confidence with 2 decimal places
* **RESTful API**: Easy integration with any frontend
* **File Validation**: Supports common image formats with size limits
* **CORS Enabled**: Ready for web integration

## 
Quick Start

### Prerequisites

* Python 3.8+
* TensorFlow 2.x
* FastAPI

### Installation

1. **Clone or download the project files**
2. **Install dependencies**:
   ```bash
   pip install fastapi uvicorn tensorflow pillow python-multipart