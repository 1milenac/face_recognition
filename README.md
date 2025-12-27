# Face Detection Filter

Real-time face detection web application with expression-based filters using MediaPipe Face Landmarker.

![Demo](https://img.shields.io/badge/React-18.2-blue) ![TypeScript](https://img.shields.io/badge/TypeScript-5.4-blue) ![Vite](https://img.shields.io/badge/Vite-5.4-purple)

## Features

- 🎥 Real-time camera capture using `getUserMedia`
- 👤 Face detection with MediaPipe Face Landmarker
- 🎨 Facial landmark mesh overlay
- 😊 Smile detection with emoji filter
- 😴 Blink detection with aura effects
- ⚡ Performance optimized (30 FPS throttling)
- 🎛️ Adjustable sensitivity slider
- 📊 Live FPS counter
- 🔄 Start/Stop controls
- 👥 Multi-face support

## Prerequisites

- Node.js 18+ (recommended)
- Modern browser with WebGL support (Chrome, Firefox, Edge)
- Camera access permission

## Installation

```bash
# Clone or create the project directory
cd face-detection-app

# Install dependencies
npm install

# Start development server
npm run dev
```

The app will be available at `http://localhost:3000`

## Usage

1. Click **START** to begin camera capture and face detection
2. Allow camera access when prompted
3. Position your face in the camera view
4. Try smiling or blinking to see the filters react!

### Controls

| Control | Description |
|---------|-------------|
| **Start/Stop** | Toggle camera and detection |
| **Show Overlay** | Toggle facial landmark visualization |
| **Filter Type** | Choose Emoji, Aura, or Both |
| **Sensitivity** | Adjust expression detection threshold |

## Project Structure

```
face-detection-app/
├── index.html          # HTML entry point
├── package.json        # Dependencies and scripts
├── tsconfig.json       # TypeScript configuration
├── tsconfig.node.json  # TypeScript node config
├── vite.config.ts      # Vite configuration
└── src/
    ├── main.tsx        # React entry point
    ├── App.tsx         # Main application component
    ├── App.css         # Styles
    └── vite-env.d.ts   # Vite type declarations
```

## Technology Stack

- **React 18** - UI framework
- **TypeScript** - Type safety
- **Vite** - Build tool and dev server
- **MediaPipe Tasks Vision** - Face landmark detection
- **Canvas API** - Overlay rendering

## Performance Optimizations

- Frame rate throttling (max 30 FPS)
- `requestAnimationFrame` for smooth rendering
- GPU-accelerated face detection
- Stream cleanup on component unmount
- Efficient canvas rendering

## Browser Support

| Browser | Support |
|---------|---------|
| Chrome | ✅ Full support |
| Firefox | ✅ Full support |
| Edge | ✅ Full support |
| Safari | ⚠️ Partial (WebGL issues) |

## Troubleshooting

**Camera not working?**
- Ensure camera permissions are granted
- Check if another app is using the camera
- Try refreshing the page

**Low FPS?**
- Close other browser tabs
- Ensure GPU acceleration is enabled
- Try reducing browser window size

**Model loading fails?**
- Check internet connection (model is loaded from CDN)
- Try disabling ad blockers
- Clear browser cache

## License

MIT License
