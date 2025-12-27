import { useEffect, useRef, useState, useCallback } from 'react';
import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils,
  FaceLandmarkerResult,
} from '@mediapipe/tasks-vision';

// Landmark indices for smile and eye detection
const LEFT_EYE_UPPER = [159, 145];
const LEFT_EYE_LOWER = [145, 159];
const RIGHT_EYE_UPPER = [386, 374];
const RIGHT_EYE_LOWER = [374, 386];
const MOUTH_UPPER = 13;
const MOUTH_LOWER = 14;
const MOUTH_LEFT = 61;
const MOUTH_RIGHT = 291;
const NOSE_TIP = 1;
const FOREHEAD = 10;

type FilterType = 'emoji' | 'aura' | 'both';

function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationFrameRef = useRef<number>(0);
  const lastFrameTimeRef = useRef<number>(0);

  const [isRunning, setIsRunning] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [sensitivity, setSensitivity] = useState(0.5);
  const [fps, setFps] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isSmiling, setIsSmiling] = useState(false);
  const [isBlinking, setIsBlinking] = useState(false);
  const [filterType, setFilterType] = useState<FilterType>('both');
  const [faceCount, setFaceCount] = useState(0);

  const fpsHistoryRef = useRef<number[]>([]);
  const MAX_FPS = 30;
  const FRAME_TIME = 1000 / MAX_FPS;

  // Initialize MediaPipe Face Landmarker
  const initializeFaceLandmarker = useCallback(async () => {
    try {
      setIsLoading(true);
      setError(null);

      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
      );

      const landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numFaces: 4,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: true,
      });

      faceLandmarkerRef.current = landmarker;
      setIsLoading(false);
    } catch (err) {
      console.error('Failed to initialize FaceLandmarker:', err);
      setError('Failed to load face detection model. Please refresh and try again.');
      setIsLoading(false);
    }
  }, []);

  // Start camera
  const startCamera = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'user',
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    } catch (err) {
      console.error('Failed to start camera:', err);
      setError('Failed to access camera. Please ensure camera permissions are granted.');
      throw err;
    }
  }, []);

  // Stop camera
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  // Calculate eye aspect ratio for blink detection
  const calculateEyeOpenness = (
    landmarks: { x: number; y: number; z: number }[],
    upperIdx: number[],
    lowerIdx: number[]
  ): number => {
    const upper = landmarks[upperIdx[0]];
    const lower = landmarks[lowerIdx[0]];
    return Math.abs(upper.y - lower.y);
  };

  // Calculate smile ratio
  const calculateSmileRatio = (
    landmarks: { x: number; y: number; z: number }[]
  ): number => {
    const mouthLeft = landmarks[MOUTH_LEFT];
    const mouthRight = landmarks[MOUTH_RIGHT];
    const mouthUpper = landmarks[MOUTH_UPPER];
    const mouthLower = landmarks[MOUTH_LOWER];

    const mouthWidth = Math.sqrt(
      Math.pow(mouthRight.x - mouthLeft.x, 2) +
        Math.pow(mouthRight.y - mouthLeft.y, 2)
    );
    const mouthHeight = Math.abs(mouthLower.y - mouthUpper.y);

    return mouthWidth / (mouthHeight + 0.001);
  };

  // Detection and rendering loop
  const detectAndRender = useCallback(
    (timestamp: number) => {
      if (!isRunning) return;

      const elapsed = timestamp - lastFrameTimeRef.current;

      if (elapsed < FRAME_TIME) {
        animationFrameRef.current = requestAnimationFrame(detectAndRender);
        return;
      }

      // Calculate FPS
      fpsHistoryRef.current.push(1000 / elapsed);
      if (fpsHistoryRef.current.length > 30) {
        fpsHistoryRef.current.shift();
      }
      const avgFps =
        fpsHistoryRef.current.reduce((a, b) => a + b, 0) /
        fpsHistoryRef.current.length;
      setFps(Math.round(avgFps));

      lastFrameTimeRef.current = timestamp;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const faceLandmarker = faceLandmarkerRef.current;

      if (!video || !canvas || !faceLandmarker || video.readyState < 2) {
        animationFrameRef.current = requestAnimationFrame(detectAndRender);
        return;
      }

      // Resize canvas to match video
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        animationFrameRef.current = requestAnimationFrame(detectAndRender);
        return;
      }

      // Clear canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Run face detection
      let results: FaceLandmarkerResult | null = null;
      try {
        results = faceLandmarker.detectForVideo(video, timestamp);
      } catch (err) {
        console.error('Detection error:', err);
      }

      if (results && results.faceLandmarks && results.faceLandmarks.length > 0) {
        setFaceCount(results.faceLandmarks.length);

        results.faceLandmarks.forEach((landmarks, faceIndex) => {
          // Calculate normalized landmarks (0-1) to canvas coordinates
          const normalizedLandmarks = landmarks.map((lm) => ({
            x: lm.x,
            y: lm.y,
            z: lm.z,
          }));

          // Detect smile
          const smileRatio = calculateSmileRatio(normalizedLandmarks);
          const smileThreshold = 2.5 + (1 - sensitivity) * 2;
          const currentlySmiling = smileRatio > smileThreshold;

          // Detect blink
          const leftEyeOpen = calculateEyeOpenness(
            normalizedLandmarks,
            LEFT_EYE_UPPER,
            LEFT_EYE_LOWER
          );
          const rightEyeOpen = calculateEyeOpenness(
            normalizedLandmarks,
            RIGHT_EYE_UPPER,
            RIGHT_EYE_LOWER
          );
          const avgEyeOpen = (leftEyeOpen + rightEyeOpen) / 2;
          const blinkThreshold = 0.015 * sensitivity;
          const currentlyBlinking = avgEyeOpen < blinkThreshold;

          if (faceIndex === 0) {
            setIsSmiling(currentlySmiling);
            setIsBlinking(currentlyBlinking);
          }

          if (showOverlay) {
            const drawingUtils = new DrawingUtils(ctx);

            // Draw face mesh with custom styling
            ctx.save();
            
            // Draw connectors (face mesh lines)
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_TESSELATION,
              { color: 'rgba(0, 255, 255, 0.15)', lineWidth: 0.5 }
            );

            // Draw face oval
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
              { color: '#00ffff', lineWidth: 2 }
            );

            // Draw eyes
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
              { color: currentlyBlinking ? '#ff00ff' : '#00ff00', lineWidth: 2 }
            );
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
              { color: currentlyBlinking ? '#ff00ff' : '#00ff00', lineWidth: 2 }
            );

            // Draw lips
            drawingUtils.drawConnectors(
              landmarks,
              FaceLandmarker.FACE_LANDMARKS_LIPS,
              { color: currentlySmiling ? '#ff6b6b' : '#ff00ff', lineWidth: 2 }
            );

            ctx.restore();

            // Draw key points
            const keyPoints = [NOSE_TIP, FOREHEAD, MOUTH_LEFT, MOUTH_RIGHT];
            keyPoints.forEach((idx) => {
              const point = landmarks[idx];
              ctx.beginPath();
              ctx.arc(
                point.x * canvas.width,
                point.y * canvas.height,
                4,
                0,
                2 * Math.PI
              );
              ctx.fillStyle = '#00ffff';
              ctx.fill();
              ctx.strokeStyle = '#ffffff';
              ctx.lineWidth = 1;
              ctx.stroke();
            });

            // Draw bounding box
            const xs = landmarks.map((l) => l.x * canvas.width);
            const ys = landmarks.map((l) => l.y * canvas.height);
            const minX = Math.min(...xs);
            const maxX = Math.max(...xs);
            const minY = Math.min(...ys);
            const maxY = Math.max(...ys);
            const padding = 20;

            ctx.strokeStyle = currentlySmiling ? '#00ff00' : '#00ffff';
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 5]);
            ctx.strokeRect(
              minX - padding,
              minY - padding,
              maxX - minX + padding * 2,
              maxY - minY + padding * 2
            );
            ctx.setLineDash([]);

            // Draw filter effects
            const foreheadPoint = landmarks[FOREHEAD];
            const filterX = foreheadPoint.x * canvas.width;
            const filterY = foreheadPoint.y * canvas.height - 60;

            if (filterType === 'aura' || filterType === 'both') {
              // Draw aura effect
              const auraGradient = ctx.createRadialGradient(
                filterX,
                filterY - 20,
                0,
                filterX,
                filterY - 20,
                80
              );

              if (currentlySmiling) {
                auraGradient.addColorStop(0, 'rgba(255, 215, 0, 0.6)');
                auraGradient.addColorStop(0.5, 'rgba(255, 165, 0, 0.3)');
                auraGradient.addColorStop(1, 'rgba(255, 100, 0, 0)');
              } else if (currentlyBlinking) {
                auraGradient.addColorStop(0, 'rgba(138, 43, 226, 0.6)');
                auraGradient.addColorStop(0.5, 'rgba(75, 0, 130, 0.3)');
                auraGradient.addColorStop(1, 'rgba(148, 0, 211, 0)');
              } else {
                auraGradient.addColorStop(0, 'rgba(0, 255, 255, 0.4)');
                auraGradient.addColorStop(0.5, 'rgba(0, 150, 255, 0.2)');
                auraGradient.addColorStop(1, 'rgba(0, 100, 255, 0)');
              }

              ctx.beginPath();
              ctx.arc(filterX, filterY - 20, 80, 0, 2 * Math.PI);
              ctx.fillStyle = auraGradient;
              ctx.fill();
            }

            if (filterType === 'emoji' || filterType === 'both') {
              // Draw emoji based on expression
              ctx.font = '48px Arial';
              ctx.textAlign = 'center';
              ctx.textBaseline = 'middle';

              let emoji = '😐';
              if (currentlySmiling && currentlyBlinking) {
                emoji = '😆';
              } else if (currentlySmiling) {
                emoji = '😊';
              } else if (currentlyBlinking) {
                emoji = '😴';
              }

              // Add shadow for visibility
              ctx.shadowColor = 'rgba(0, 0, 0, 0.5)';
              ctx.shadowBlur = 10;
              ctx.shadowOffsetX = 2;
              ctx.shadowOffsetY = 2;
              ctx.fillText(emoji, filterX, filterY);
              ctx.shadowColor = 'transparent';
            }

            // Draw face index label for multiple faces
            if (results.faceLandmarks.length > 1) {
              ctx.font = 'bold 16px Orbitron, monospace';
              ctx.fillStyle = '#00ffff';
              ctx.textAlign = 'left';
              ctx.fillText(`Face ${faceIndex + 1}`, minX - padding, minY - padding - 10);
            }
          }
        });
      } else {
        setFaceCount(0);
        setIsSmiling(false);
        setIsBlinking(false);
      }

      animationFrameRef.current = requestAnimationFrame(detectAndRender);
    },
    [isRunning, showOverlay, sensitivity, filterType]
  );

  // Start/Stop detection
  const handleToggle = useCallback(async () => {
    if (isRunning) {
      setIsRunning(false);
      cancelAnimationFrame(animationFrameRef.current);
      stopCamera();
    } else {
      try {
        if (!faceLandmarkerRef.current) {
          await initializeFaceLandmarker();
        }
        await startCamera();
        setIsRunning(true);
        lastFrameTimeRef.current = performance.now();
        animationFrameRef.current = requestAnimationFrame(detectAndRender);
      } catch (err) {
        console.error('Failed to start:', err);
      }
    }
  }, [isRunning, initializeFaceLandmarker, startCamera, stopCamera, detectAndRender]);

  // Effect to restart detection loop when dependencies change
  useEffect(() => {
    if (isRunning) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = requestAnimationFrame(detectAndRender);
    }
  }, [isRunning, detectAndRender]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      cancelAnimationFrame(animationFrameRef.current);
      stopCamera();
      if (faceLandmarkerRef.current) {
        faceLandmarkerRef.current.close();
      }
    };
  }, [stopCamera]);

  return (
    <div className="app">
      <div className="header">
        <h1 className="title">
          <span className="title-icon">◈</span>
          FACE DETECTION
          <span className="title-accent">FILTER</span>
        </h1>
        <p className="subtitle">Real-time facial landmark detection with expression filters</p>
      </div>

      <div className="main-content">
        <div className="video-container">
          <video
            ref={videoRef}
            className="video"
            playsInline
            muted
          />
          <canvas ref={canvasRef} className="canvas" />
          
          {!isRunning && !isLoading && (
            <div className="video-placeholder">
              <div className="placeholder-icon">📷</div>
              <p>Click START to begin face detection</p>
            </div>
          )}
          
          {isLoading && (
            <div className="loading-overlay">
              <div className="loader"></div>
              <p>Loading AI model...</p>
            </div>
          )}

          {error && (
            <div className="error-overlay">
              <p>⚠️ {error}</p>
            </div>
          )}

          {isRunning && (
            <div className="status-badges">
              <div className={`badge ${faceCount > 0 ? 'active' : ''}`}>
                <span className="badge-icon">👤</span>
                <span>{faceCount} face{faceCount !== 1 ? 's' : ''}</span>
              </div>
              <div className={`badge fps-badge`}>
                <span className="badge-icon">⚡</span>
                <span>{fps} FPS</span>
              </div>
              {isSmiling && (
                <div className="badge smile-badge">
                  <span>😊 Smiling!</span>
                </div>
              )}
              {isBlinking && (
                <div className="badge blink-badge">
                  <span>😴 Blinking</span>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="controls-panel">
          <div className="control-section">
            <h3>Camera Control</h3>
            <button
              className={`btn btn-primary ${isRunning ? 'btn-stop' : 'btn-start'}`}
              onClick={handleToggle}
              disabled={isLoading}
            >
              <span className="btn-icon">{isRunning ? '⏹' : '▶'}</span>
              {isLoading ? 'Loading...' : isRunning ? 'STOP' : 'START'}
            </button>
          </div>

          <div className="control-section">
            <h3>Display Options</h3>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showOverlay}
                onChange={(e) => setShowOverlay(e.target.checked)}
                className="toggle-input"
              />
              <span className="toggle-switch"></span>
              <span>Show Overlay</span>
            </label>
          </div>

          <div className="control-section">
            <h3>Filter Type</h3>
            <div className="filter-buttons">
              {(['emoji', 'aura', 'both'] as FilterType[]).map((type) => (
                <button
                  key={type}
                  className={`btn btn-filter ${filterType === type ? 'active' : ''}`}
                  onClick={() => setFilterType(type)}
                >
                  {type === 'emoji' ? '😊' : type === 'aura' ? '✨' : '🌟'} {type.charAt(0).toUpperCase() + type.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <div className="control-section">
            <h3>Detection Sensitivity</h3>
            <div className="slider-container">
              <input
                type="range"
                min="0.1"
                max="1"
                step="0.1"
                value={sensitivity}
                onChange={(e) => setSensitivity(parseFloat(e.target.value))}
                className="slider"
              />
              <span className="slider-value">{Math.round(sensitivity * 100)}%</span>
            </div>
            <p className="slider-hint">Higher = more sensitive detection</p>
          </div>

          <div className="control-section info-section">
            <h3>Expression Detection</h3>
            <div className="expression-info">
              <div className={`expression-item ${isSmiling ? 'active' : ''}`}>
                <span className="expression-emoji">😊</span>
                <span>Smile</span>
                <span className={`status-dot ${isSmiling ? 'on' : 'off'}`}></span>
              </div>
              <div className={`expression-item ${isBlinking ? 'active' : ''}`}>
                <span className="expression-emoji">😴</span>
                <span>Blink</span>
                <span className={`status-dot ${isBlinking ? 'on' : 'off'}`}></span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <footer className="footer">
        <p>Powered by MediaPipe Face Landmarker • React + TypeScript</p>
      </footer>
    </div>
  );
}

export default App;
