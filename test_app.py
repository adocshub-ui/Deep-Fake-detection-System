#!/usr/bin/env python3
"""
Test script for the Deepfake Detection System
This script tests the basic functionality of the Flask application
"""

import requests
import os
import tempfile
import numpy as np
from PIL import Image
import soundfile as sf
import cv2

def create_test_image():
    """Create a test image for testing"""
    # Create a simple test image
    img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img)
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
    img.save(temp_file.name)
    return temp_file.name

def create_test_audio():
    """Create a test audio file for testing"""
    # Generate a simple sine wave
    duration = 2  # seconds
    sample_rate = 22050
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = np.sin(2 * np.pi * frequency * t)
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(temp_file.name, audio_data, sample_rate)
    return temp_file.name

def create_test_video():
    """Create a test video file for testing"""
    # Create a simple test video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter()
    
    temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    
    # Create a simple video with 10 frames
    height, width = 224, 224
    out.open(temp_file.name, fourcc, 1.0, (width, height))
    
    for i in range(10):
        # Create a frame with a moving pattern
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        out.write(frame)
    
    out.release()
    return temp_file.name

def test_image_detection():
    """Test image detection endpoint"""
    print("Testing image detection...")
    
    # Create test image
    image_path = create_test_image()
    
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post('http://localhost:5000/detect_image', files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Image detection successful: {result['prediction']} (confidence: {result['confidence']:.2f})")
        else:
            print(f"❌ Image detection failed: {response.status_code}")
            print(response.text)
    
    except Exception as e:
        print(f"❌ Image detection error: {e}")
    
    finally:
        # Clean up
        os.unlink(image_path)

def test_audio_detection():
    """Test audio detection endpoint"""
    print("Testing audio detection...")
    
    # Create test audio
    audio_path = create_test_audio()
    
    try:
        with open(audio_path, 'rb') as f:
            files = {'file': f}
            response = requests.post('http://localhost:5000/detect_audio', files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Audio detection successful: {result['prediction']} (confidence: {result['confidence']:.2f})")
        else:
            print(f"❌ Audio detection failed: {response.status_code}")
            print(response.text)
    
    except Exception as e:
        print(f"❌ Audio detection error: {e}")
    
    finally:
        # Clean up
        os.unlink(audio_path)

def test_video_detection():
    """Test video detection endpoint"""
    print("Testing video detection...")
    
    # Create test video
    video_path = create_test_video()
    
    try:
        with open(video_path, 'rb') as f:
            files = {'file': f}
            response = requests.post('http://localhost:5000/detect_video', files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Video detection successful: {result['prediction']} (confidence: {result['confidence']:.2f})")
        else:
            print(f"❌ Video detection failed: {response.status_code}")
            print(response.text)
    
    except Exception as e:
        print(f"❌ Video detection error: {e}")
    
    finally:
        # Clean up
        os.unlink(video_path)

def test_statistics():
    """Test statistics endpoint"""
    print("Testing statistics endpoint...")
    
    try:
        response = requests.get('http://localhost:5000/statistics')
        
        if response.status_code == 200:
            stats = response.json()
            print(f"✅ Statistics retrieved successfully:")
            print(f"   Total detections: {stats['total_detections']}")
            print(f"   Accuracy by type: {stats['accuracy_by_type']}")
            print(f"   Confidence distribution: {stats['confidence_distribution']}")
        else:
            print(f"❌ Statistics failed: {response.status_code}")
            print(response.text)
    
    except Exception as e:
        print(f"❌ Statistics error: {e}")

def test_homepage():
    """Test if the homepage loads"""
    print("Testing homepage...")
    
    try:
        response = requests.get('http://localhost:5000/')
        
        if response.status_code == 200:
            print("✅ Homepage loads successfully")
        else:
            print(f"❌ Homepage failed: {response.status_code}")
    
    except Exception as e:
        print(f"❌ Homepage error: {e}")

def main():
    """Run all tests"""
    print("🧪 Starting Deepfake Detection System Tests")
    print("=" * 50)
    
    # Test homepage first
    test_homepage()
    print()
    
    # Test detection endpoints
    test_image_detection()
    print()
    
    test_audio_detection()
    print()
    
    test_video_detection()
    print()
    
    # Test statistics
    test_statistics()
    print()
    
    print("=" * 50)
    print("🎉 All tests completed!")
    print("\nTo run the application:")
    print("1. Make sure the Flask app is running: python app.py")
    print("2. Open your browser to: http://localhost:5000")
    print("3. Upload files and test the detection features")

if __name__ == "__main__":
    main()
