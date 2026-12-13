package com.example.myapplication

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.*
import android.media.ImageReader
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Size
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.*
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.PermissionChecker
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.ObjectDetector
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.*
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class VideoRecorderActivity : AppCompatActivity() {

    companion object {
        var isTtsMuted = false
    }

    private lateinit var name: String
    private lateinit var userId: String
    private lateinit var part: String
    private var videoType: String = "temp" // "test" or "temp" (default for non-personalized)
    private lateinit var previewView: PreviewView
    private lateinit var surfaceView: SurfaceView
    private lateinit var faceOverlay: FaceDetectionOverlay
    private lateinit var handDistanceOverlay: HandDistanceGuidanceOverlay
    private var surfaceHolder: SurfaceHolder? = null
    private var isSurfaceReady = false
    private lateinit var recordButton: ImageButton
    private lateinit var cancelBtn: Button
    private lateinit var switchCameraBtn: ImageButton
    private lateinit var muteBtn: ImageButton
    private lateinit var breadcrumbText: TextView
    private lateinit var timerText: TextView
    private var videoCapture: VideoCapture<Recorder>? = null
    private var recording: Recording? = null
    private var currentVideoFile: File? = null

    // Detection systems
    private var faceDetector: FaceDetector? = null
    private var objectDetector: ObjectDetector? = null
    private var imageAnalysis: ImageAnalysis? = null
    private lateinit var cameraExecutor: ExecutorService

    // Camera2 API variables for IR camera
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var mediaRecorder: MediaRecorder? = null
    private var imageReader: ImageReader? = null
    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null
    private var isUsingCamera2 = false
    private var isRecording = false
    private var isDistanceOptimal = false
    private var lastDetectedFaceCount = -1
    private var recordingTimer: Handler? = null
    private var timerHandler: Handler? = null
    private var recordingStartTime: Long = 0
    private var timerUpdateRunnable: Runnable? = null
    private var lensFacing = CameraSelector.LENS_FACING_BACK
    private var sensorOrientation: Int = 0
    private val RECORDING_DURATION_MS = 5000L // 5 seconds

    // Guided recording (template + voice guidance)
    private var isGuidedRecording = false
    private var hasAutoStartedRecording = false
    private var optimalPositionFrameCount = 0
    private val REQUIRED_STABLE_FRAMES = 36
    private var lastDistanceState = ""
    private var lastFacePositionStatus: FaceDetectionOverlay.FacePositionStatus? = null
    private var cameraStartTime = 0L
    private val GUIDANCE_STARTUP_GRACE_PERIOD = 4000L

    // Text-to-Speech for voice guidance
    private var textToSpeech: TextToSpeech? = null
    private var isTtsInitialized = false
    private var lastSpokenGuidance = ""
    private var lastGuidanceTime = 0L
    private var pendingAnnouncement: String? = null

    // Template display overlay
    private lateinit var templateOverlay: FrameLayout
    private lateinit var templateImage: ImageView
    private lateinit var templateTitle: TextView
    private lateinit var templateInstruction: TextView
    private lateinit var templateCountdown: TextView
    private var isAutoFlow = false
    private val recordingSequence = listOf("left_dorsal", "right_dorsal", "left_wrist", "right_wrist")

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { perms ->
        val allGranted = perms.values.all { it }
        if (allGranted) {
            onPermissionsGranted()
        } else {
            Toast.makeText(this, "Permissions denied", Toast.LENGTH_SHORT).show()
        }
    }

    // Camera2 callbacks
    private val stateCallback = object : CameraDevice.StateCallback() {
        override fun onOpened(camera: CameraDevice) {
            cameraDevice = camera
            // Only create preview session if surface is ready
            if (isSurfaceReady) {
                createCamera2PreviewSession()
            }
        }

        override fun onDisconnected(camera: CameraDevice) {
            camera.close()
            cameraDevice = null
        }

        @androidx.camera.core.ExperimentalGetImage
        override fun onError(camera: CameraDevice, error: Int) {
            Log.e("CameraX", "Camera2 device error: $error")
            camera.close()
            cameraDevice = null
            // Fallback to regular camera
            Toast.makeText(this@VideoRecorderActivity, "IR camera failed, using front camera", Toast.LENGTH_SHORT).show()
            isUsingCamera2 = false
            runOnUiThread {
                // Switch back to CameraX preview
                previewView.visibility = android.view.View.VISIBLE
                surfaceView.visibility = android.view.View.GONE
                faceOverlay.visibility = android.view.View.GONE
                handDistanceOverlay.visibility = android.view.View.GONE
            }
            startCameraX()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_video_recorder)

        name = intent.getStringExtra("name")!!
        userId = intent.getStringExtra("userId")!!
        part = intent.getStringExtra("part")!!
        videoType = intent.getStringExtra("videoType") ?: "temp" // Get video type, default to "temp"
        isGuidedRecording = intent.getBooleanExtra("guidedMode", false)
        isAutoFlow = intent.getBooleanExtra("isAutoFlow", false)
        Log.d("GuidedRecording", "guidedMode=$isGuidedRecording, videoType=$videoType, part=$part")

        breadcrumbText = findViewById(R.id.breadcrumbText)
        breadcrumbText.text = "$name ($userId) → $part"
        timerText = findViewById(R.id.timerText)
        previewView = findViewById(R.id.previewView)
        surfaceView = findViewById(R.id.surfaceView)
        faceOverlay = findViewById(R.id.faceOverlay)
        handDistanceOverlay = findViewById(R.id.handGuidanceOverlay)
        recordButton = findViewById(R.id.recordBtn)
        cancelBtn = findViewById(R.id.cancelBtn)
        switchCameraBtn = findViewById(R.id.switchCameraBtn)
        muteBtn = findViewById(R.id.muteBtn)

        templateOverlay = findViewById(R.id.templateOverlay)
        templateImage = findViewById(R.id.templateImage)
        templateTitle = findViewById(R.id.templateTitle)
        templateInstruction = findViewById(R.id.templateInstruction)
        templateCountdown = findViewById(R.id.templateCountdown)

        // Initialize camera executor
        cameraExecutor = Executors.newSingleThreadExecutor()

        if (isGuidedRecording) {
            initializeTextToSpeech()
        }

        lensFacing = if (part.equals("face", ignoreCase = true)) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }

        switchCameraBtn.visibility = if (part.equals("face", ignoreCase = true)) {
            android.view.View.VISIBLE
        } else {
            android.view.View.GONE
        }

        // Initialize appropriate detector based on body part
        when {
            part.equals("face", ignoreCase = true) -> {
                initializeFaceDetector()
                setupFaceDetectionListener()
            }
            part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true) -> {
                initializeObjectDetector()
                setupHandDistanceListener()
            }
            part.contains("fingertip", ignoreCase = true) -> {
                // Fingertip doesn't need guidance overlay, allow recording immediately
                isDistanceOptimal = true
                updateRecordingButtonState()
            }
        }

        // Setup SurfaceView for Camera2 preview
        surfaceHolder = surfaceView.holder
        surfaceHolder?.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                isSurfaceReady = true
                // If we're using Camera2 and camera is ready, start preview
                if (isUsingCamera2 && cameraDevice != null) {
                    createCamera2PreviewSession()
                }
            }
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                // Surface is definitely ready now, restart preview if needed
                if (isUsingCamera2 && cameraDevice != null) {
                    createCamera2PreviewSession()
                }
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                isSurfaceReady = false
            }
        })

        checkPermissions()

        recordButton.setOnClickListener {
            // Check if recording is allowed based on positioning
            when {
                part.equals("face", ignoreCase = true) && !isDistanceOptimal && !isRecording -> {
                    Toast.makeText(this, "Please position your face correctly in the guide box before recording", Toast.LENGTH_SHORT).show()
                    return@setOnClickListener
                }
                (part.equals("dorsal", ignoreCase = true) || part.equals("wrist", ignoreCase = true)) && !isDistanceOptimal && !isRecording -> {
                    Toast.makeText(this, "Please position your hand at the optimal distance before recording", Toast.LENGTH_SHORT).show()
                    return@setOnClickListener
                }
            }
            
            if (isUsingCamera2) {
                if (isRecording) {
                    stopRecording()
                } else {
                    startRecording()
                }
            } else {
                if (recording == null) {
                    startRecording()
                } else {
                    stopRecording()
                }
            }
        }

        cancelBtn.setOnClickListener {
            finish() // Exit the camera screen and go back
        }

        switchCameraBtn.setOnClickListener {
            if (part.equals("face", ignoreCase = true) && !isRecording) {
                lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                    CameraSelector.LENS_FACING_FRONT
                } else {
                    CameraSelector.LENS_FACING_BACK
                }
                stopCameraX()
                startCameraX()
                Toast.makeText(this, "Switched to ${if (lensFacing == CameraSelector.LENS_FACING_FRONT) "front" else "back"} camera", Toast.LENGTH_SHORT).show()
            }
        }

        updateMuteButtonIcon()
        muteBtn.setOnClickListener {
            isTtsMuted = !isTtsMuted
            updateMuteButtonIcon()
            val feedbackMessage = if (isTtsMuted) "Voice muted" else "Voice unmuted"
            Toast.makeText(this, feedbackMessage, Toast.LENGTH_SHORT).show()
            if (!isTtsMuted) {
                speakGuidance("ভয়েস চালু", priority = true)
            }
        }
        
        // Initialize recording button state
        updateRecordingButtonState()
    }

    private fun initializeFaceDetector() {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
            .setMinFaceSize(0.1f)  // Reduced minimum face size for better detection
            .enableTracking()
            .build()

        faceDetector = FaceDetection.getClient(options)
        Log.d("FaceDetection", "Face detector initialized with improved settings")
    }

    private fun setupFaceDetectionListener() {
        faceOverlay.setFacePositionStatusListener(object : FaceDetectionOverlay.FacePositionStatusListener {
            override fun onFacePositionStatusChanged(status: FaceDetectionOverlay.FacePositionStatus, isReadyToRecord: Boolean) {
                runOnUiThread {
                    isDistanceOptimal = isReadyToRecord
                    updateRecordingButtonState()

                    if (!isGuidedRecording || isRecording || hasAutoStartedRecording) {
                        return@runOnUiThread
                    }

                    val currentTime = System.currentTimeMillis()
                    val timeSinceCameraStart = currentTime - cameraStartTime
                    if (timeSinceCameraStart < GUIDANCE_STARTUP_GRACE_PERIOD) {
                        lastFacePositionStatus = status
                        return@runOnUiThread
                    }

                    if (status != lastFacePositionStatus) {
                        lastFacePositionStatus = status
                        when (status) {
                            FaceDetectionOverlay.FacePositionStatus.NO_FACE_DETECTED -> speakGuidanceImmediate("আপনার মুখ দেখান")
                            FaceDetectionOverlay.FacePositionStatus.MULTIPLE_FACES -> speakGuidanceImmediate("একটি মুখ দেখান")
                            FaceDetectionOverlay.FacePositionStatus.TOO_FAR -> speakGuidanceImmediate("মুখ কাছে আনুন")
                            FaceDetectionOverlay.FacePositionStatus.TOO_CLOSE -> speakGuidanceImmediate("মুখ দূরে সরান")
                            FaceDetectionOverlay.FacePositionStatus.PERFECT -> {
                                // Stability handles auto-start
                            }
                        }
                    }

                    if (status == FaceDetectionOverlay.FacePositionStatus.PERFECT) {
                        optimalPositionFrameCount++
                        if (optimalPositionFrameCount >= REQUIRED_STABLE_FRAMES && isReadyToRecord) {
                            hasAutoStartedRecording = true
                            textToSpeech?.stop()
                            speakGuidance("মুখ সনাক্ত হয়েছে, রেকর্ডিং শুরু হচ্ছে", priority = true)
                            Handler(mainLooper).postDelayed({
                                startRecording()
                            }, 4000)
                        }
                    } else {
                        optimalPositionFrameCount = 0
                    }
                }
            }
        })
    }

    private fun initializeObjectDetector() {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .enableMultipleObjects()
            .enableClassification()
            // Make detection very lenient - accept any detected object regardless of size
            // This is especially helpful for wrist detection where partial hand may be visible
            .build()

        objectDetector = ObjectDetection.getClient(options)
        Log.d("ObjectDetection", "Object detector initialized for $part - using lenient detection")
    }

    private fun setupHandDistanceListener() {
        handDistanceOverlay.setDistanceStatusListener(object : HandDistanceGuidanceOverlay.DistanceStatusListener {
            override fun onDistanceStatusChanged(isOptimal: Boolean, estimatedDistance: Float) {
                runOnUiThread {
                    isDistanceOptimal = isOptimal
                    updateRecordingButtonState()

                    if (!isGuidedRecording || isRecording || hasAutoStartedRecording) {
                        return@runOnUiThread
                    }

                    val currentTime = System.currentTimeMillis()
                    val timeSinceCameraStart = currentTime - cameraStartTime
                    if (timeSinceCameraStart < GUIDANCE_STARTUP_GRACE_PERIOD) {
                        return@runOnUiThread
                    }

                    if (!isRecording && !hasAutoStartedRecording) {
                        val currentTime = System.currentTimeMillis()
                        val timeSinceCameraStart = currentTime - cameraStartTime
                        if (timeSinceCameraStart < GUIDANCE_STARTUP_GRACE_PERIOD) {
                            return@runOnUiThread
                        }

                        if (isOptimal) {
                            optimalPositionFrameCount++
                            if (optimalPositionFrameCount >= REQUIRED_STABLE_FRAMES) {
                                if (isDistanceOptimal) {
                                    hasAutoStartedRecording = true
                                    lastDistanceState = "optimal"
                                    val partNameBengali = if (part.contains("wrist", ignoreCase = true)) {
                                        "কব্জি সনাক্ত হয়েছে, রেকর্ডিং শুরু হচ্ছে"
                                    } else {
                                        "হাত সনাক্ত হয়েছে, রেকর্ডিং শুরু হচ্ছে"
                                    }
                                    textToSpeech?.stop()
                                    speakGuidance(partNameBengali, priority = true)
                                    Handler(mainLooper).postDelayed({
                                        startRecording()
                                    }, 4000)
                                } else {
                                    optimalPositionFrameCount = 0
                                }
                            }
                        } else {
                            optimalPositionFrameCount = 0
                            val (_, minDist, maxDist) = if (part.contains("wrist", ignoreCase = true)) {
                                Triple("", 4.0f, 4.5f)
                            } else {
                                Triple("", 8.5f, 10f)
                            }

                            val currentState = when {
                                estimatedDistance <= 0 -> "not_detected"
                                estimatedDistance < minDist -> "too_close"
                                estimatedDistance > maxDist -> "too_far"
                                else -> "unknown"
                            }

                            if (currentState == "not_detected") {
                                val notDetectedMessage = if (part.contains("wrist", ignoreCase = true)) "কব্জি দেখান" else "হাত দেখান"
                                speakGuidanceImmediate(notDetectedMessage)
                                lastDistanceState = currentState
                            } else if (currentState != "unknown") {
                                if (currentState == "too_close") {
                                    speakGuidanceImmediate("হাত দূরে সরান")
                                } else if (currentState == "too_far") {
                                    speakGuidanceImmediate("হাত কাছে আনুন")
                                }
                                lastDistanceState = currentState
                            }
                        }
                    }
                }
            }
        })
    }

    private fun initializeTextToSpeech() {
        textToSpeech = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val bengaliLocale = Locale("bn", "BD")
                var result = textToSpeech?.setLanguage(bengaliLocale)

                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    Log.w("TTS", "Bengali not available, trying English")
                    result = textToSpeech?.setLanguage(Locale.US)
                    if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                        Log.e("TTS", "No language supported")
                        isTtsInitialized = false
                        return@TextToSpeech
                    }
                }

                isTtsInitialized = true
                textToSpeech?.setSpeechRate(0.9f)
                textToSpeech?.setPitch(1.0f)

                if (pendingAnnouncement != null) {
                    Handler(mainLooper).postDelayed({
                        speakGuidance(pendingAnnouncement!!, priority = true)
                        pendingAnnouncement = null
                    }, 300)
                } else {
                    if (!isAutoFlow) {
                        Handler(mainLooper).postDelayed({
                            val bodyPartName = when {
                                part.contains("left", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "বাম হাতের ডরসাল রেকর্ডিং"
                                part.contains("right", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "ডান হাতের ডরসাল রেকর্ডিং"
                                part.contains("left", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "বাম কব্জি রেকর্ডিং"
                                part.contains("right", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "ডান কব্জি রেকর্ডিং"
                                part.contains("face", ignoreCase = true) -> "মুখের রেকর্ডিং"
                                else -> "রেকর্ডিং $part"
                            }
                            speakGuidance(bodyPartName, priority = true)
                        }, 500)
                    }
                }
            } else {
                isTtsInitialized = false
            }
        }
    }

    private fun speakGuidance(message: String, priority: Boolean = false) {
        if (!isGuidedRecording || isTtsMuted) return

        if (!isTtsInitialized || textToSpeech == null) {
            if (priority) {
                pendingAnnouncement = message
            }
            return
        }

        val currentTime = System.currentTimeMillis()
        val isRecordingStartMessage = message.contains("রেকর্ডিং শুরু হচ্ছে") || message.contains("starting recording", ignoreCase = true)

        if (!priority && !isRecordingStartMessage) {
            if (message == lastSpokenGuidance && currentTime - lastGuidanceTime < 5000) {
                return
            }
            if (currentTime - lastGuidanceTime < 3000) {
                return
            }
        } else if (priority && !isRecordingStartMessage) {
            if (currentTime - lastGuidanceTime < 1000) {
                return
            }
        }

        lastSpokenGuidance = message
        lastGuidanceTime = currentTime

        if (priority || isRecordingStartMessage) {
            textToSpeech?.stop()
            textToSpeech?.speak(message, TextToSpeech.QUEUE_FLUSH, null, "guidance_$currentTime")
        } else {
            if (!textToSpeech!!.isSpeaking) {
                textToSpeech?.speak(message, TextToSpeech.QUEUE_ADD, null, "guidance_$currentTime")
            }
        }
    }

    private fun speakGuidanceImmediate(message: String) {
        if (!isGuidedRecording || !isTtsInitialized || textToSpeech == null || isTtsMuted) return

        val currentTime = System.currentTimeMillis()
        if (message == lastSpokenGuidance && currentTime - lastGuidanceTime < 4500) {
            return
        }
        if (message != lastSpokenGuidance && currentTime - lastGuidanceTime < 500) {
            return
        }

        lastSpokenGuidance = message
        lastGuidanceTime = currentTime
        textToSpeech?.stop()
        textToSpeech?.speak(message, TextToSpeech.QUEUE_FLUSH, null, "guidance_immediate_$currentTime")
    }

    private fun showTemplateIntroduction() {
        val templateResId = when {
            part.contains("left", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> R.drawable.left_dorsal_template
            part.contains("right", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> R.drawable.right_dorsal_template
            part.contains("left", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> R.drawable.left_wrist_template
            part.contains("right", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> R.drawable.right_wrist_template
            part.contains("face", ignoreCase = true) -> R.drawable.face_template
            else -> null
        }

        if (templateResId == null) {
            return
        }

        val partName = when {
            part.contains("left", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "Left Dorsal"
            part.contains("right", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "Right Dorsal"
            part.contains("left", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "Left Wrist"
            part.contains("right", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "Right Wrist"
            part.contains("face", ignoreCase = true) -> "Face"
            else -> part
        }

        val partNameBengali = when {
            part.contains("left", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "বাম হাতের ডরসাল"
            part.contains("right", ignoreCase = true) && part.contains("dorsal", ignoreCase = true) -> "ডান হাতের ডরসাল"
            part.contains("left", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "বাম কব্জি"
            part.contains("right", ignoreCase = true) && part.contains("wrist", ignoreCase = true) -> "ডান কব্জি"
            part.contains("face", ignoreCase = true) -> "মুখ"
            else -> part
        }

        templateTitle.text = "Next Section: $partName"
        templateInstruction.text = if (part.contains("face", ignoreCase = true)) {
            "Position your face like the image above"
        } else {
            "Position your hand like the image above"
        }
        templateImage.setImageResource(templateResId)
        templateOverlay.visibility = android.view.View.VISIBLE
        templateOverlay.bringToFront()

        speakGuidance("পরবর্তী অংশ: $partNameBengali", priority = true)

        var countdown = 5
        val handler = Handler(mainLooper)
        val countdownRunnable = object : Runnable {
            override fun run() {
                if (countdown > 0) {
                    templateCountdown.text = countdown.toString()
                    countdown--
                    handler.postDelayed(this, 1000)
                } else {
                    templateOverlay.visibility = android.view.View.GONE
                }
            }
        }
        handler.postDelayed(countdownRunnable, 0)
    }

    @androidx.camera.core.ExperimentalGetImage
    private fun processImageForFaceDetection(imageProxy: ImageProxy) {
        val mediaImage = imageProxy.image
        if (mediaImage != null && !isFinishing && !isDestroyed) {
            try {
                val image = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)

                faceDetector?.process(image)
                    ?.addOnSuccessListener { faces ->
                        if (!isFinishing && !isDestroyed) {
                            runOnUiThread {
                                faceOverlay.updateFaces(faces, mediaImage.width, mediaImage.height)
                                // Only log when face count changes significantly
                                if (faces.size != lastDetectedFaceCount) {
                                    Log.d("FaceDetection", "Detected ${faces.size} faces")
                                    lastDetectedFaceCount = faces.size
                                }
                            }
                        }
                    }
                    ?.addOnFailureListener { e ->
                        if (!isFinishing && !isDestroyed) {
                            Log.e("FaceDetection", "Face detection failed", e)
                        }
                    }
                    ?.addOnCompleteListener {
                        imageProxy.close()
                    }
            } catch (e: Exception) {
                Log.e("FaceDetection", "Error processing image for face detection", e)
                imageProxy.close()
            }
        } else {
            imageProxy.close()
        }
    }

    @androidx.camera.core.ExperimentalGetImage
    private fun processImageForObjectDetection(imageProxy: ImageProxy) {
        val mediaImage = imageProxy.image
        if (mediaImage != null) {
            val image = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)

            objectDetector?.process(image)
                ?.addOnSuccessListener { detectedObjects ->
                    runOnUiThread {
                        val overlayBodyPart = normalizeBodyPartForOverlay(part)
                        handDistanceOverlay.updateDetectedObjects(
                            detectedObjects,
                            mediaImage.width,
                            mediaImage.height,
                            overlayBodyPart
                        )
                        Log.d("ObjectDetection", "Detected ${detectedObjects.size} objects for $part analysis")
                    }
                }
                ?.addOnFailureListener { e ->
                    Log.e("ObjectDetection", "Object detection failed for $part", e)
                }
                ?.addOnCompleteListener {
                    imageProxy.close()
                }
        } else {
            imageProxy.close()
        }
    }

    private fun processCamera2ImageForObjectDetection(image: android.media.Image) {
        // Validate image and activity state
        if (image.timestamp == 0L || isFinishing || isDestroyed) {
            image.close() // Close image if validation fails
            return
        }
        
        try {
            val imageWidth = image.width
            val imageHeight = image.height
            val inputImage = InputImage.fromMediaImage(image, 0) // Camera2 handles rotation differently

            objectDetector?.process(inputImage)
                ?.addOnSuccessListener { detectedObjects ->
                    if (!isFinishing && !isDestroyed) {
                        runOnUiThread {
                            val overlayBodyPart = normalizeBodyPartForOverlay(part)
                            handDistanceOverlay.updateDetectedObjects(
                                detectedObjects,
                                imageWidth,
                                imageHeight,
                                overlayBodyPart
                            )
                            Log.d("ObjectDetection", "Camera2: Detected ${detectedObjects.size} objects for $part analysis")
                        }
                    }
                }
                ?.addOnFailureListener { e ->
                    if (!isFinishing && !isDestroyed) {
                        Log.e("ObjectDetection", "Camera2: Object detection failed for $part", e)
                    }
                }
                ?.addOnCompleteListener {
                    // Close the image after ML Kit processing is complete (success or failure)
                    try {
                        image.close()
                    } catch (e: Exception) {
                        Log.w("ObjectDetection", "Error closing image: ${e.message}")
                    }
                }
        } catch (e: Exception) {
            if (!isFinishing && !isDestroyed) {
                Log.e("ObjectDetection", "Camera2: Error processing image for object detection", e)
            }
            // Close image if there's an exception during setup
            try {
                image.close()
            } catch (closeException: Exception) {
                Log.w("ObjectDetection", "Error closing image after exception: ${closeException.message}")
            }
        }
    }

    override fun onResume() {
        super.onResume()
        startBackgroundThread()
        if (cameraExecutor.isShutdown) {
            cameraExecutor = Executors.newSingleThreadExecutor()
        }
    }

    override fun onPause() {
        super.onPause()
        stopBackgroundThread()
        closeCamera2Resources()
    }

    override fun onDestroy() {
        super.onDestroy()

        faceOverlay.setFacePositionStatusListener(object : FaceDetectionOverlay.FacePositionStatusListener {
            override fun onFacePositionStatusChanged(status: FaceDetectionOverlay.FacePositionStatus, isReadyToRecord: Boolean) {
                // No-op
            }
        })
        handDistanceOverlay.setDistanceStatusListener(object : HandDistanceGuidanceOverlay.DistanceStatusListener {
            override fun onDistanceStatusChanged(isOptimal: Boolean, estimatedDistance: Float) {
                // No-op
            }
        })
        
        // Clean up recording timer
        recordingTimer?.removeCallbacksAndMessages(null)
        recordingTimer = null

        stopTimerDisplay()
        timerHandler?.removeCallbacksAndMessages(null)
        timerHandler = null
        
        // Clean up ML Kit detectors first to stop processing
        try {
            faceDetector?.close()
            faceDetector = null
            objectDetector?.close()
            objectDetector = null
        } catch (e: Exception) {
            Log.w("MLKit", "Error closing detectors: ${e.message}")
        }

        textToSpeech?.stop()
        textToSpeech?.shutdown()
        textToSpeech = null
        isTtsInitialized = false
        
        // Close camera resources
        closeCamera2Resources()
        
        // Shutdown executor
        try {
            cameraExecutor.shutdown()
            if (!cameraExecutor.awaitTermination(1, TimeUnit.SECONDS)) {
                cameraExecutor.shutdownNow()
            }
        } catch (e: Exception) {
            Log.w("CameraX", "Error shutting down executor: ${e.message}")
            cameraExecutor.shutdownNow()
        }
    }

    private fun startBackgroundThread() {
        backgroundThread = HandlerThread("CameraBackground").apply { start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
    }

    private fun stopBackgroundThread() {
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join()
            backgroundThread = null
            backgroundHandler = null
        } catch (e: InterruptedException) {
            Log.e("CameraX", "Background thread interrupted", e)
        }
    }

    private fun closeCamera2Resources() {
        try {
            // Close in proper order to prevent resource conflicts
            captureSession?.let { session ->
                try {
                    session.close()
                } catch (e: Exception) {
                    Log.w("CameraX", "Error closing capture session: ${e.message}")
                }
            }
            captureSession = null
            
            imageReader?.let { reader ->
                try {
                    reader.close()
                } catch (e: Exception) {
                    Log.w("CameraX", "Error closing image reader: ${e.message}")
                }
            }
            imageReader = null
            
            cameraDevice?.let { device ->
                try {
                    device.close()
                } catch (e: Exception) {
                    Log.w("CameraX", "Error closing camera device: ${e.message}")
                }
            }
            cameraDevice = null
            
            mediaRecorder?.let { recorder ->
                try {
                    recorder.release()
                } catch (e: Exception) {
                    Log.w("CameraX", "Error releasing media recorder: ${e.message}")
                }
            }
            mediaRecorder = null
        } catch (e: Exception) {
            Log.e("CameraX", "Error closing Camera2 resources: ${e.message}")
        }
    }

    private fun checkPermissions() {
        val permissions = mutableListOf(
            Manifest.permission.CAMERA,
            Manifest.permission.RECORD_AUDIO
        )
        if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) {
            permissions.add(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        }

        val allGranted = permissions.all { permission ->
            ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED
        }
        if (allGranted) {
            onPermissionsGranted()
        } else {
            permissionLauncher.launch(permissions.toTypedArray())
        }
    }

    private fun onPermissionsGranted() {
        if (isAutoFlow) {
            showTemplateIntroduction()
            Handler(mainLooper).postDelayed({
                startCamera()
            }, 5000)
        } else {
            startCamera()
        }
    }

    private fun normalizeBodyPartForOverlay(partName: String): String {
        val lower = partName.lowercase(Locale.US)
        return when {
            lower.contains("left") && lower.contains("dorsal") -> "left_dorsal"
            lower.contains("right") && lower.contains("dorsal") -> "right_dorsal"
            lower.contains("left") && lower.contains("wrist") -> "left_wrist"
            lower.contains("right") && lower.contains("wrist") -> "right_wrist"
            lower.contains("dorsal") -> "dorsal"
            lower.contains("wrist") -> "wrist"
            else -> lower.replace(" ", "_")
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    @androidx.camera.core.ExperimentalGetImage
    private fun startCamera() {
        // Check if we need IR camera for dorsal or wrist parts
        val needsIRCamera = part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true)

        if (needsIRCamera) {
            // Show SurfaceView for Camera2 with distance guidance overlay
            previewView.visibility = android.view.View.GONE
            surfaceView.visibility = android.view.View.VISIBLE
            faceOverlay.visibility = android.view.View.GONE
            handDistanceOverlay.visibility = android.view.View.VISIBLE
            tryOpenIRCamera()
        } else {
            // Show PreviewView for CameraX (face and fingertip), hide SurfaceView for Camera2
            previewView.visibility = android.view.View.VISIBLE
            surfaceView.visibility = android.view.View.GONE
            handDistanceOverlay.visibility = android.view.View.GONE
            // Face overlay visibility will be set in startCameraX based on part type
            startCameraX()
        }
    }

    private fun tryOpenIRCamera() {
        val cameraManager = getSystemService(CAMERA_SERVICE) as CameraManager

        try {
            // Try to get characteristics for camera ID "5" (IR camera)
            val characteristics = cameraManager.getCameraCharacteristics("5")

            sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0

            // Set flag to use Camera2 API
            isUsingCamera2 = true

            // Open the IR camera
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                cameraManager.openCamera("5", stateCallback, backgroundHandler)
                Log.d("CameraX", "Opening IR camera for $part")
            } else {
                throw SecurityException("Camera permission not granted")
            }

        } catch (e: Exception) {
            Log.e("CameraX", "Failed to open IR camera: ${e.message}")
            Log.w("CameraX", "IR camera unavailable, using front camera")
            isUsingCamera2 = false
            // Switch back to CameraX preview
            previewView.visibility = android.view.View.VISIBLE
            surfaceView.visibility = android.view.View.GONE
            faceOverlay.visibility = android.view.View.GONE
            handDistanceOverlay.visibility = android.view.View.GONE
            startCameraX()
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    @androidx.camera.core.ExperimentalGetImage
    private fun startCameraX() {
        cameraStartTime = System.currentTimeMillis()
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = androidx.camera.core.Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val recorder = Recorder.Builder()
                .setQualitySelector(QualitySelector.from(Quality.HIGHEST))
                .build()

            videoCapture = VideoCapture.withOutput(recorder)

            // Setup ImageAnalysis based on body part
            when {
                part.equals("face", ignoreCase = true) -> {
                    imageAnalysis = ImageAnalysis.Builder()
                        .setTargetResolution(Size(1280, 720))
                        .setTargetRotation(previewView.display.rotation)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also {
                            it.setAnalyzer(cameraExecutor) { imageProxy ->
                                processImageForFaceDetection(imageProxy)
                            }
                        }
                }
                part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true) -> {
                    imageAnalysis = ImageAnalysis.Builder()
                        .setTargetResolution(Size(1280, 720))
                        .setTargetRotation(previewView.display.rotation)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                        .also {
                            it.setAnalyzer(cameraExecutor) { imageProxy ->
                                processImageForObjectDetection(imageProxy)
                            }
                        }
                }
            }

            // Camera selection - Use BACK camera for face detection
            val cameraSelector = when {
                part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true) -> {
                    // Try IR camera first, fallback to front
                    CameraSelector.DEFAULT_FRONT_CAMERA
                }
                part.equals("face", ignoreCase = true) -> {
                    Log.d("CameraSetup", "Using ${if (lensFacing == CameraSelector.LENS_FACING_BACK) "BACK" else "FRONT"} camera for face detection")
                    CameraSelector.Builder()
                        .requireLensFacing(lensFacing)
                        .build()
                }
                else -> CameraSelector.DEFAULT_BACK_CAMERA
            }

            try {
                cameraProvider.unbindAll()

                val useCases = mutableListOf<UseCase>()
                useCases.add(preview)
                useCases.add(videoCapture!!)

                // Add analysis and show appropriate overlay based on part type
                if (imageAnalysis != null) {
                    useCases.add(imageAnalysis!!)
                    
                    when {
                        part.equals("face", ignoreCase = true) -> {
                            faceOverlay.visibility = android.view.View.VISIBLE
                            handDistanceOverlay.visibility = android.view.View.GONE
                            Log.d("FaceDetection", "Face detection enabled")
                        }
                        part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true) -> {
                            faceOverlay.visibility = android.view.View.GONE
                            handDistanceOverlay.visibility = android.view.View.VISIBLE
                            Log.d("ObjectDetection", "Hand distance guidance enabled for $part")
                        }
                    }
                }

                cameraProvider.bindToLifecycle(
                    this,
                    cameraSelector,
                    *useCases.toTypedArray()
                )

                Log.d("CameraSetup", "Camera bound successfully for part: $part")
            } catch (e: Exception) {
                Log.e("CameraX", "Failed to bind camera use cases for part: $part", e)
                Toast.makeText(this, "Camera setup failed: ${e.message}", Toast.LENGTH_LONG).show()
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun startRecording() {
        if (isRecording) {
            return
        }

        if (isGuidedRecording) {
            hasAutoStartedRecording = true
        }

        // Hide only the guidance text overlay during recording
        // Keep detection overlays visible to see the frame
        templateOverlay.visibility = android.view.View.GONE

        recordButton.setImageResource(R.drawable.ic_recording_button)
        recordButton.isEnabled = false

        if (isUsingCamera2) {
            startCamera2Recording()
        } else {
            startCameraXRecording()
        }
    }

    private fun stopRecording() {
        if (!isRecording && recording == null) {
            return
        }

        recordingTimer?.removeCallbacksAndMessages(null)
        recordingTimer = null
        stopTimerDisplay()

        recordButton.setImageResource(R.drawable.ic_recording_button)
        recordButton.isEnabled = false

        if (isUsingCamera2) {
            stopCamera2Recording()
        } else {
            recording?.stop()
            recording = null
        }
    }

    private fun startCameraXRecording() {
        val videoCapture = this.videoCapture ?: return

        val videoFile = createVideoFile()
        currentVideoFile = videoFile
        val outputOptions = FileOutputOptions.Builder(videoFile).build()

        recording = videoCapture.output
            .prepareRecording(this, outputOptions)
            .apply {
                if (PermissionChecker.checkSelfPermission(
                        this@VideoRecorderActivity,
                        Manifest.permission.RECORD_AUDIO
                    ) == PermissionChecker.PERMISSION_GRANTED
                ) {
                    withAudioEnabled()
                }
            }
            .start(ContextCompat.getMainExecutor(this)) { recordEvent ->
                when (recordEvent) {
                    is VideoRecordEvent.Start -> {
                        isRecording = true
                        recordButton.setImageResource(R.drawable.ic_recording_button)
                        recordButton.isEnabled = false
                        updateRecordingButtonState()

                        startTimerDisplay()
                        
                        // Auto-stop after 5 seconds
                        recordingTimer = Handler(mainLooper)
                        recordingTimer?.postDelayed({
                            if (isRecording) {
                                stopRecording()
                            }
                        }, RECORDING_DURATION_MS)
                    }
                    is VideoRecordEvent.Finalize -> {
                        isRecording = false
                        recordingTimer?.removeCallbacksAndMessages(null)
                        recordingTimer = null
                        stopTimerDisplay()
                        
                        if (!recordEvent.hasError()) {
                            if (isGuidedRecording) {
                                speakGuidance("রেকর্ডিং সম্পন্ন হয়েছে", priority = true)
                            }
                            Toast.makeText(this, "5-second video saved", Toast.LENGTH_SHORT).show()
                            handleRecordingCompleted(currentVideoFile)
                        } else {
                            Log.e("CameraX", "Recording error: ${recordEvent.error}")
                            Toast.makeText(this, "Recording failed. Please try again.", Toast.LENGTH_SHORT).show()
                            hasAutoStartedRecording = false
                        }
                        recordButton.setImageResource(R.drawable.ic_record_button)
                        recordButton.isEnabled = true
                        updateRecordingButtonState()
                        recording = null
                    }
                }
            }
    }

    private fun createVideoFile(): File {
        val partKey = normalizeBodyPartForOverlay(part)
        val (handName, viewName) = getHandViewNames(partKey)
        val folderName = "${name}_${userId}"

        val dir = when (videoType) {
            "test" -> File(getExternalFilesDir(null), "vein_detection/session_$userId/videos/test/$handName/$viewName")
            else -> File(getExternalFilesDir(null), "temp/session_$userId/$part")
        }
        if (!dir.exists()) dir.mkdirs()

        // Use naming convention: video__001.mp4
        return File(dir, "video__001.mp4")
    }

    // Camera2 API methods for IR camera
    private fun createCamera2PreviewSession() {
        try {
            // Check if camera and surface are ready
            if (cameraDevice == null || !isSurfaceReady) {
                return
            }

            // Close existing preview session
            captureSession?.close()
            captureSession = null

            // Create ImageReader for object detection processing (if needed for dorsal/wrist)
            if (part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true)) {
                imageReader = ImageReader.newInstance(1280, 720, android.graphics.ImageFormat.YUV_420_888, 4)
                imageReader?.setOnImageAvailableListener({ reader ->
                    try {
                        val image = reader.acquireLatestImage()
                        if (image != null && !isFinishing && !isDestroyed) {
                            processCamera2ImageForObjectDetection(image)
                            // Image will be closed in processCamera2ImageForObjectDetection after ML Kit processing
                        } else {
                            image?.close() // Close if image is null or activity is finishing
                        }
                    } catch (e: Exception) {
                        Log.e("ObjectDetection", "Error acquiring image from ImageReader: ${e.message}")
                    }
                }, backgroundHandler)
            }

            surfaceHolder?.let { holder ->
                val surface = holder.surface

                if (!surface.isValid) {
                    Log.e("CameraX", "Surface is not valid for preview")
                    return
                }

                val surfaces = mutableListOf<Surface>()
                surfaces.add(surface)
                
                // Add ImageReader surface for object detection
                imageReader?.let { reader ->
                    surfaces.add(reader.surface)
                }

                val captureRequestBuilder = cameraDevice!!.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                captureRequestBuilder.addTarget(surface)
                
                // Add ImageReader target for object detection
                imageReader?.let { reader ->
                    captureRequestBuilder.addTarget(reader.surface)
                }

                cameraDevice!!.createCaptureSession(
                    surfaces,
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    // Synchronize to prevent race conditions
                                    synchronized(this@VideoRecorderActivity) {
                                        // Double-check camera is still open and activity is active
                                        if (cameraDevice == null || isFinishing || isDestroyed) {
                                            Log.w("CameraX", "Camera closed or activity finishing before session configured")
                                            try {
                                                session.close()
                                            } catch (e: Exception) {
                                                Log.w("CameraX", "Error closing orphaned session", e)
                                            }
                                            return
                                        }
                                        
                                        // Check if session is still valid
                                        try {
                                            captureSession = session
                                            captureRequestBuilder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                                            session.setRepeatingRequest(captureRequestBuilder.build(), null, backgroundHandler)
                                            cameraStartTime = System.currentTimeMillis()
                                            
                                            Log.d("CameraX", "IR camera preview session configured successfully")
                                        } catch (e: IllegalStateException) {
                                            Log.e("CameraX", "Session closed during configuration", e)
                                            captureSession = null
                                        } catch (e: Exception) {
                                            Log.e("CameraX", "Failed to start Camera2 preview session", e)
                                            captureSession = null
                                        }
                                    }
                                }
                                override fun onConfigureFailed(session: CameraCaptureSession) {
                                    Log.e("CameraX", "Camera2 preview session failed")
                                    runOnUiThread {
                                        Toast.makeText(this@VideoRecorderActivity, "Preview setup failed", Toast.LENGTH_SHORT).show()
                                    }
                                }
                            },
                            backgroundHandler
                        )
            } ?: run {
                Log.d("CameraX", "No surface holder available for IR camera preview")
            }

        } catch (e: Exception) {
            Log.e("CameraX", "Failed to setup IR camera preview", e)
        }
    }

    private fun startCamera2Recording() {
        try {
            // Close existing session first
            captureSession?.close()
            captureSession = null

            setupMediaRecorder()
            val recorderSurface = mediaRecorder!!.surface

            val surfaces = mutableListOf<Surface>()
            surfaces.add(recorderSurface)

            // Add preview surface if available
            surfaceHolder?.let { holder ->
                surfaces.add(holder.surface)
            }

            val captureRequestBuilder = cameraDevice!!.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            captureRequestBuilder.addTarget(recorderSurface)

            // Add preview target if available
            surfaceHolder?.let { holder ->
                captureRequestBuilder.addTarget(holder.surface)
            }

            cameraDevice!!.createCaptureSession(
                surfaces,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        captureSession = session
                        try {
                            captureRequestBuilder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                            session.setRepeatingRequest(captureRequestBuilder.build(), null, backgroundHandler)

                            runOnUiThread {
                                try {
                                    mediaRecorder!!.start()
                                    isRecording = true
                                    recordButton.setImageResource(R.drawable.ic_recording_button)
                                    recordButton.isEnabled = false
                                    updateRecordingButtonState()

                                    startTimerDisplay()
                                    
                                    // Auto-stop after 5 seconds
                                    recordingTimer = Handler(mainLooper)
                                    recordingTimer?.postDelayed({
                                        if (isRecording) {
                                            stopRecording()
                                        }
                                    }, RECORDING_DURATION_MS)
                                } catch (e: Exception) {
                                    Log.e("CameraX", "Failed to start MediaRecorder", e)
                                    isRecording = false
                                    recordButton.setImageResource(R.drawable.ic_record_button)
                                    recordButton.isEnabled = true
                                    updateRecordingButtonState()
                                    Toast.makeText(this@VideoRecorderActivity, "Failed to start recording", Toast.LENGTH_SHORT).show()
                                }
                            }
                        } catch (e: Exception) {
                            Log.e("CameraX", "Failed to start Camera2 recording session", e)
                            runOnUiThread {
                                Toast.makeText(this@VideoRecorderActivity, "Recording setup failed", Toast.LENGTH_SHORT).show()
                            }
                        }
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        Log.e("CameraX", "Camera2 recording session failed")
                        runOnUiThread {
                            isRecording = false
                            recordButton.setImageResource(R.drawable.ic_record_button)
                            recordButton.isEnabled = true
                            updateRecordingButtonState()
                            Toast.makeText(this@VideoRecorderActivity, "Recording setup failed", Toast.LENGTH_SHORT).show()
                        }
                    }
                },
                backgroundHandler
            )
        } catch (e: Exception) {
            Log.e("CameraX", "Failed to start Camera2 recording", e)
            runOnUiThread {
                Toast.makeText(this@VideoRecorderActivity, "Failed to start IR recording", Toast.LENGTH_SHORT).show()
                recordButton.setImageResource(R.drawable.ic_record_button)
            }
        }
    }

    private fun stopCamera2Recording() {
        try {
            // Stop the capture session first
            captureSession?.stopRepeating()

            // Stop and release MediaRecorder
            mediaRecorder?.apply {
                try {
                    stop()
                } catch (e: Exception) {
                    Log.e("CameraX", "Error stopping MediaRecorder", e)
                }
                release()
            }
            mediaRecorder = null

            // Close capture session
            captureSession?.close()
            captureSession = null

            runOnUiThread {
                isRecording = false
                recordingTimer?.removeCallbacksAndMessages(null)
                recordingTimer = null
                stopTimerDisplay()
                
                recordButton.setImageResource(R.drawable.ic_record_button)
                recordButton.isEnabled = true
                updateRecordingButtonState()
                if (isGuidedRecording) {
                    speakGuidance("রেকর্ডিং সম্পন্ন হয়েছে", priority = true)
                }
                Toast.makeText(this@VideoRecorderActivity, "5-second video saved", Toast.LENGTH_SHORT).show()

                handleRecordingCompleted(currentVideoFile)

                // Restart preview session
                createCamera2PreviewSession()
            }

        } catch (e: Exception) {
            Log.e("CameraX", "Failed to stop Camera2 recording", e)
            runOnUiThread {
                recordButton.setImageResource(R.drawable.ic_record_button)
                Toast.makeText(this@VideoRecorderActivity, "Recording stopped with errors", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun setupMediaRecorder() {
        val videoFile = createVideoFile()
        currentVideoFile = videoFile

        mediaRecorder = MediaRecorder().apply {
            setVideoSource(MediaRecorder.VideoSource.SURFACE)
            setAudioSource(MediaRecorder.AudioSource.MIC)
            setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            setOutputFile(videoFile.absolutePath)
            setVideoEncoder(MediaRecorder.VideoEncoder.H264)
            setAudioEncoder(MediaRecorder.AudioEncoder.AAC)

            setVideoSize(640, 480)
            setVideoFrameRate(15)
            setVideoEncodingBitRate(2000000)

            val rotation = windowManager.defaultDisplay.rotation
            val degrees = when (rotation) {
                Surface.ROTATION_0 -> 0
                Surface.ROTATION_90 -> 90
                Surface.ROTATION_180 -> 180
                Surface.ROTATION_270 -> 270
                else -> 0
            }
            val orientationHint = (sensorOrientation + degrees) % 360
            setOrientationHint(orientationHint)

            try {
                prepare()
            } catch (e: IOException) {
                Log.e("CameraX", "Failed to prepare MediaRecorder for IR camera", e)
                throw e
            }
        }
    }

    private fun updateRecordingButtonState() {
        if (isRecording) {
            // If already recording, keep button enabled to allow stopping
            recordButton.isEnabled = false
            recordButton.alpha = 0.5f
            recordButton.setImageResource(R.drawable.ic_recording_button)
        } else {
            // Enable recording only when positioning is optimal
            recordButton.isEnabled = isDistanceOptimal
            recordButton.alpha = if (isDistanceOptimal) 1.0f else 0.5f
            recordButton.setImageResource(R.drawable.ic_record_button)
        }
    }

    private fun updateMuteButtonIcon() {
        val iconResId = if (isTtsMuted) {
            android.R.drawable.ic_lock_silent_mode
        } else {
            android.R.drawable.ic_lock_silent_mode_off
        }
        muteBtn.setImageResource(iconResId)
    }

    private fun startTimerDisplay() {
        recordingStartTime = System.currentTimeMillis()
        timerText.visibility = android.view.View.VISIBLE

        if (timerHandler == null) {
            timerHandler = Handler(mainLooper)
        }

        timerUpdateRunnable = object : Runnable {
            override fun run() {
                if (isRecording) {
                    val elapsedMillis = System.currentTimeMillis() - recordingStartTime
                    val seconds = (elapsedMillis / 1000) % 60
                    val minutes = (elapsedMillis / 1000) / 60
                    timerText.text = String.format("%02d:%02d", minutes, seconds)
                    timerHandler?.postDelayed(this, 100)
                }
            }
        }
        timerUpdateRunnable?.let { timerHandler?.post(it) }
    }

    private fun stopTimerDisplay() {
        timerText.visibility = android.view.View.GONE
        timerUpdateRunnable?.let { timerHandler?.removeCallbacks(it) }
        timerUpdateRunnable = null
    }

    private fun getHandViewNames(partKey: String): Pair<String, String> {
        val parts = partKey.split("_")
        val hand = parts.getOrNull(0)?.replaceFirstChar { it.uppercase() } ?: "Unknown"
        val view = parts.getOrNull(1)?.replaceFirstChar { it.uppercase() } ?: "Unknown"
        return hand to view
    }

    private fun getNextUnrecordedPart(currentPart: String?): String? {
        val startIndex = if (currentPart == null) {
            0
        } else {
            val currentKey = normalizeBodyPartForOverlay(currentPart)
            val currentIndex = recordingSequence.indexOf(currentKey)
            if (currentIndex == -1) 0 else (currentIndex + 1) % recordingSequence.size
        }

        val fullCycleSequence = if (startIndex == 0) {
            recordingSequence.toList()
        } else {
            recordingSequence.subList(startIndex, recordingSequence.size) +
                recordingSequence.subList(0, startIndex)
        }

        for (key in fullCycleSequence) {
            if (!hasVideoForPart(key)) {
                return key
            }
        }

        return null
    }

    private fun hasVideoForPart(partKey: String): Boolean {
        val folderName = "${name}_${userId}"
        val (hand, view) = getHandViewNames(partKey)
        val dir = when (videoType) {
            "test" -> File(getExternalFilesDir(null), "vein_detection/session_$userId/videos/test/$hand/$view")
            else -> File(getExternalFilesDir(null), "temp/session_$userId/$hand/$view")
        }
        if (dir.exists()) {
            val videos = dir.listFiles { file -> file.extension == "mp4" }
            return !videos.isNullOrEmpty()
        }
        return false
    }

    private fun transitionToNextRecording() {
        val nextPartKey = getNextUnrecordedPart(part)

        if (nextPartKey != null) {
            stopCameraX()
            closeCamera2Resources()

            val (hand, view) = getHandViewNames(nextPartKey)
            part = "$hand $view"
            breadcrumbText.text = "$name ($userId) → $part"

            lensFacing = if (part.equals("face", ignoreCase = true)) {
                CameraSelector.LENS_FACING_FRONT
            } else {
                CameraSelector.LENS_FACING_BACK
            }

            switchCameraBtn.visibility = if (part.equals("face", ignoreCase = true)) {
                android.view.View.VISIBLE
            } else {
                android.view.View.GONE
            }

            hasAutoStartedRecording = false
            isRecording = false
            isDistanceOptimal = false
            optimalPositionFrameCount = 0
            lastDistanceState = ""
            lastFacePositionStatus = null
            cameraStartTime = 0L

            faceOverlay.setFacePositionStatusListener(object : FaceDetectionOverlay.FacePositionStatusListener {
                override fun onFacePositionStatusChanged(status: FaceDetectionOverlay.FacePositionStatus, isReadyToRecord: Boolean) {
                    // No-op
                }
            })
            handDistanceOverlay.setDistanceStatusListener(object : HandDistanceGuidanceOverlay.DistanceStatusListener {
                override fun onDistanceStatusChanged(isOptimal: Boolean, estimatedDistance: Float) {
                    // No-op
                }
            })

            showTemplateIntroduction()

            Handler(mainLooper).postDelayed({
                hasAutoStartedRecording = false

                when {
                    part.equals("face", ignoreCase = true) -> {
                        initializeFaceDetector()
                        setupFaceDetectionListener()
                    }
                    part.contains("dorsal", ignoreCase = true) || part.contains("wrist", ignoreCase = true) -> {
                        initializeObjectDetector()
                        setupHandDistanceListener()
                    }
                }

                startCamera()
            }, 5000)
        } else {
            setResult(RESULT_OK)
            finish()
        }
    }

    private fun handleRecordingCompleted(videoFile: File?) {
        if (isAutoFlow) {
            Handler(mainLooper).postDelayed({
                transitionToNextRecording()
            }, 2000)
        } else {
            showVideoPreview(videoFile, part)
        }
    }

    private fun showVideoPreview(videoFile: File?, bodyPart: String) {
        videoFile?.let {
            if (it.exists()) {
                val intent = Intent(this, VideoPreviewActivity::class.java)
                intent.putExtra("videoPath", it.absolutePath)
                intent.putExtra("title", "$bodyPart Video")
                startActivity(intent)
                finish()
            }
        }
    }

    private fun stopCameraX() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            cameraProvider.unbindAll()
        }, ContextCompat.getMainExecutor(this))
    }
}