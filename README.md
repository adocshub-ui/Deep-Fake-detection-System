# Deepfake Detection System

A comprehensive web-based deepfake detection system that uses machine learning to analyze images, audio, and video content for authenticity. The system provides real-time detection with detailed statistics and visualizations.

## Features

### 🔍 Multi-Modal Detection
- **Image Detection**: Analyze static images for deepfake characteristics
- **Audio Detection**: Detect synthetic or manipulated audio using MFCC features
- **Video Detection**: Frame-by-frame analysis of video content

### 📊 Advanced Analytics
- Real-time statistics dashboard
- Accuracy metrics by media type
- Confidence distribution charts
- Detection history tracking

### 🎨 Modern UI/UX
- Responsive design that works on all devices
- Drag-and-drop file upload
- Interactive charts and visualizations
- Real-time loading indicators

## Technology Stack

### Backend
- **Flask**: Web framework for API endpoints
- **TensorFlow**: Deep learning models for detection
- **OpenCV**: Image and video processing
- **Librosa**: Audio feature extraction
- **scikit-learn**: Machine learning algorithms
- **Pandas**: Data analysis and statistics

### Frontend
- **HTML5/CSS3**: Modern responsive design
- **Bootstrap 5**: UI framework
- **Chart.js**: Interactive data visualization
- **JavaScript**: Client-side functionality

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Setup Instructions

1. **Clone or download the project**
   ```bash
   cd deepfake_detection
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Access the web interface**
   Open your browser and navigate to: `http://localhost:5000`

## Usage

### Image Detection
1. Click on the "Image Detection" tab
2. Upload an image file (JPG, PNG, GIF supported)
3. Click "Detect Deepfake" to analyze
4. View the prediction result and confidence score

### Audio Detection
1. Click on the "Audio Detection" tab
2. Upload an audio file (WAV, MP3, M4A supported)
3. Click "Detect Deepfake" to analyze
4. View the prediction result and confidence score

### Video Detection
1. Click on the "Video Detection" tab
2. Upload a video file (MP4, AVI, MOV supported)
3. Click "Detect Deepfake" to analyze
4. View the prediction result and confidence score

### Statistics Dashboard
1. Click on the "Statistics" tab
2. View comprehensive analytics including:
   - Total number of detections
   - Accuracy rates by media type
   - Confidence distribution
   - Recent detection history

## API Endpoints

### Detection Endpoints
- `POST /detect_image` - Analyze image files
- `POST /detect_audio` - Analyze audio files
- `POST /detect_video` - Analyze video files

### Statistics Endpoint
- `GET /statistics` - Get detection statistics and analytics

## Model Architecture

### Image Detection Model
- Convolutional Neural Network (CNN)
- Input: 224x224x3 RGB images
- Architecture: Conv2D → MaxPooling → Conv2D → MaxPooling → Conv2D → MaxPooling → Dense → Dropout → Dense
- Output: Binary classification (Real/Deepfake)

### Audio Detection Model
- Feature Extraction: MFCC (Mel-frequency cepstral coefficients)
- Classifier: Random Forest
- Features: 13 MFCC coefficients
- Output: Binary classification (Real/Deepfake)

### Video Detection Model
- Time-distributed CNN with LSTM
- Input: 10 frames of 224x224x3 RGB images
- Architecture: TimeDistributed(Conv2D) → TimeDistributed(MaxPooling) → TimeDistributed(Conv2D) → TimeDistributed(MaxPooling) → TimeDistributed(Flatten) → LSTM → Dense
- Output: Binary classification (Real/Deepfake)

## File Structure

```
deepfake_detection/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── templates/
│   └── index.html        # Main web interface
├── static/               # Static assets (auto-created)
└── uploads/              # Temporary file storage (auto-created)
```

## Configuration

### Model Parameters
- Image size: 224x224 pixels
- Audio sample rate: 22050 Hz
- Video frames: 10 frames per analysis
- MFCC coefficients: 13

### Performance Settings
- Maximum file size: Limited by available memory
- Processing timeout: 30 seconds per file
- Supported formats: JPG, PNG, GIF, WAV, MP3, M4A, MP4, AVI, MOV

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility

2. **File Upload Issues**
   - Verify file format is supported
   - Check file size limits
   - Ensure uploads directory has write permissions

3. **Model Loading Errors**
   - Models are created dynamically, no pre-trained weights required
   - For production use, consider training with real datasets

4. **Memory Issues**
   - Large video files may require more RAM
   - Consider processing smaller chunks for very large files

### Performance Optimization

1. **For Production Deployment**
   - Use a production WSGI server (e.g., Gunicorn)
   - Implement proper model caching
   - Add request rate limiting
   - Use a reverse proxy (e.g., Nginx)

2. **Model Improvements**
   - Train with larger, diverse datasets
   - Implement ensemble methods
   - Add data augmentation techniques
   - Fine-tune hyperparameters

## Future Enhancements

- [ ] Real-time video stream analysis
- [ ] Batch processing capabilities
- [ ] Advanced visualization tools
- [ ] Model performance monitoring
- [ ] API authentication and rate limiting
- [ ] Docker containerization
- [ ] Cloud deployment scripts

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Disclaimer

This is a demonstration system for educational purposes. For production use in critical applications, ensure proper model training with comprehensive datasets and thorough validation.

## Support

For questions, issues, or contributions, please open an issue in the project repository.
