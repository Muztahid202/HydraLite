package com.example.myapplication

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.media.MediaMetadataRetriever
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.*
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.android.Utils
import com.chaquo.python.Python
import com.chaquo.python.PyObject
import com.chaquo.python.android.AndroidPlatform

/**
 * VeinProcessingHelper - Implements the vein image processing pipeline
 *
 * Pipeline steps:
 * 1. Extract top-5 frames per test video (Laplacian sharpness + YOLO ROI area)
 * 2. Extract ROI from each frame using YOLO TFLite models (OpenCV segmentation)
 * 3. Generate vein masks via Stage-7 pipeline for each ROI
 * 4. Extract morphology features from segmented masks per modality
 * 5. Run v7 visit-level model inference on extracted features
 */
class VeinProcessingHelper(private val context: Context) {

    companion object {
        private const val TAG = "VeinProcessingHelper"
        
        // Frame extraction — mirrors DatasetCurator (Laplacian + YOLO ROI area)
        private const val FRAME_RATE = 5       // sample at 5 fps
        private const val TOP_N_FRAMES = 5     // bounded top-N heap per video
        private const val WEIGHT_SHARPNESS = 0.5f
        private const val WEIGHT_ROI = 0.5f
        
        // Target frame size for metric calculation (matching Python TARGET_FRAME_SIZE)
        // Python uses (480, 640) as (Width, Height) but Android uses (Width, Height) directly
        private const val TARGET_FRAME_WIDTH = 480
        private const val TARGET_FRAME_HEIGHT = 640
        
        // Directory structure
        private const val BASE_DIR = "vein_detection"
        private const val VIDEO_TYPE = "test"
        
        // Model parameters
        private const val YOLO_INPUT_SIZE = 640

        private const val BUNDLE_ASSET_PATH = "models/visit_deploy_bundle_v7.npz"
        private const val BUNDLE_FILE_NAME = "visit_deploy_bundle_v7.npz"

        private val MODALITY_HAND_VIEWS = listOf(
            Triple("Left", "Dorsal", "left_dorsal"),
            Triple("Right", "Dorsal", "right_dorsal"),
            Triple("Left", "Wrist", "left_wrist"),
            Triple("Right", "Wrist", "right_wrist"),
        )
    }

    // TFLite interpreters (for model inference only)
    private var dorsalYoloInterpreter: Interpreter? = null
    private var wristYoloInterpreter: Interpreter? = null

    // TFLite interpreters are not thread-safe — one lock per model type
    private val dorsalYoloLock = Any()
    private val wristYoloLock = Any()

    // Chaquopy must not be called concurrently from multiple coroutines
    private val pythonLock = Any()
    // Python instance for preprocessing
    private val python: Python by lazy {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(context))
        }
        Python.getInstance()
    }
    
    // Python module for vein mask generation
    private val pythonModule: PyObject by lazy {
        python.getModule("vein_preprocessing")
    }

    // Python module for visit-level dehydration prediction (v7)
    private val visitInferenceModule: PyObject by lazy {
        python.getModule("visit_inference_v7")
    }

    init {
        loadModels()
    }

    private fun ensurePythonReady() {
        synchronized(pythonLock) {
            pythonModule
            visitInferenceModule
            val backend = visitInferenceModule.callAttr("skeleton_backend").toString()
            Log.d(TAG, "OpenCV skeleton backend: $backend")
        }
    }

    private fun yoloLockFor(view: String): Any {
        return if (view.contains("dorsal", ignoreCase = true)) dorsalYoloLock else wristYoloLock
    }

    private fun copyBitmapSafely(source: Bitmap): Bitmap {
        return source.copy(source.config ?: Bitmap.Config.ARGB_8888, false)
            ?: throw VeinProcessingException("Failed to copy bitmap")
    }

    /** Read a Python dict key from Chaquopy (PyObject.get() uses getattr, not dict lookup). */
    private fun pyDictItem(pyObject: PyObject, key: String): PyObject {
        return pyObject.callAttr("__getitem__", key)
    }

    /** Build a native Python dict/list structure for Chaquopy (avoids Java Map/ArrayList in Python). */
    private fun buildPythonMaskPathsMap(maskPaths: Map<String, List<String>>): PyObject {
        val builtins = python.builtins
        val pyDict = builtins.callAttr("dict")
        maskPaths.forEach { (modality, paths) ->
            val pyList = builtins.callAttr("list")
            paths.forEach { path -> pyList.callAttr("append", path) }
            pyDict.callAttr("__setitem__", modality, pyList)
        }
        return pyDict
    }

    private fun loadModels() {
        try {
            // Load models with GPU -> CPU fallback
            dorsalYoloInterpreter = loadModelWithFallback("models/dorsal_yolo_float32.tflite", "Dorsal YOLO")
            wristYoloInterpreter = loadModelWithFallback("models/wrist_yolo_float32.tflite", "Wrist YOLO")

        } catch (e: Exception) {
            Log.e(TAG, "Error loading models", e)
            throw VeinProcessingException("Failed to load TFLite models: ${e.message}", e)
        }
    }

    /**
     * Load model with fallback strategies: GPU -> CPU
     * Using try-catch to gracefully handle GPU unavailability
     */
    private fun loadModelWithFallback(modelPath: String, modelName: String): Interpreter {
        val modelBuffer = FileUtil.loadMappedFile(context, modelPath)
        
        // Try GPU delegate first (best performance when available)
        var gpuDelegate: Any? = null
        try {
            // Use reflection to create GPU delegate to avoid class loading issues
            val gpuDelegateClass = Class.forName("org.tensorflow.lite.gpu.GpuDelegate")
            gpuDelegate = gpuDelegateClass.getDeclaredConstructor().newInstance()
            
            val gpuOptions = Interpreter.Options().apply {
                setNumThreads(4)
                addDelegate(gpuDelegate as org.tensorflow.lite.Delegate)
            }
            val interpreter = Interpreter(modelBuffer, gpuOptions)
            Log.d(TAG, "$modelName model loaded successfully with GPU acceleration")
            return interpreter
        } catch (e: ClassNotFoundException) {
            Log.w(TAG, "$modelName: GPU delegate class not found, using CPU")
            // Clean up GPU delegate if it was created
            try {
                gpuDelegate?.let {
                    val closeMethod = it.javaClass.getMethod("close")
                    closeMethod.invoke(it)
                }
            } catch (ex: Exception) {
                // Ignore cleanup errors
            }
        } catch (e: NoClassDefFoundError) {
            Log.w(TAG, "$modelName: GPU delegate not available, using CPU")
        } catch (e: Exception) {
            Log.w(TAG, "$modelName: GPU delegate failed (${e.javaClass.simpleName}: ${e.message}), falling back to CPU")
            // Clean up GPU delegate if it was created
            try {
                gpuDelegate?.let {
                    val closeMethod = it.javaClass.getMethod("close")
                    closeMethod.invoke(it)
                }
            } catch (ex: Exception) {
                // Ignore cleanup errors
            }
        }

        // Fallback to CPU-only execution (most compatible)
        try {
            val cpuOptions = Interpreter.Options().apply {
                setNumThreads(4)
                setUseNNAPI(false)  // Explicitly disable NNAPI to avoid crashes
            }
            val interpreter = Interpreter(modelBuffer, cpuOptions)
            Log.d(TAG, "$modelName model loaded successfully on CPU (4 threads)")
            return interpreter
        } catch (e: Exception) {
            Log.e(TAG, "$modelName: Failed to load model", e)
            throw e
        }
    }

    /**
     * Release model resources
     */
    fun close() {
        dorsalYoloInterpreter?.close()
        wristYoloInterpreter?.close()
    }

    /**
     * Complete processing pipeline for test-video hydration detection
     *
     * @param folderName Session folder name (e.g. session_{timestamp})
     * @return Prediction result with timing breakdown
     */
    fun runDetection(folderName: String): DetectionResult {
        try {
            val pipelineStart = System.currentTimeMillis()
            Log.i(TAG, "========== Hydration pipeline START ($folderName) ==========")

            val pythonWarmupStart = System.currentTimeMillis()
            ensurePythonReady()
            val pythonWarmupTime = System.currentTimeMillis() - pythonWarmupStart
            if (pythonWarmupTime > 0) {
                Log.i(TAG, "[Warm-up] Python + modules ready in ${formatDurationMs(pythonWarmupTime)}")
            }

            Log.i(TAG, "[Phase 1/5] Frame selection ($TOP_N_FRAMES per modality) — START")
            val frameStart = System.currentTimeMillis()
            extractBestFramesParallel(folderName)
            val frameExtractionTime = System.currentTimeMillis() - frameStart
            Log.i(TAG, "[Phase 1/5] Frame selection — DONE in ${formatDurationMs(frameExtractionTime)}")

            Log.i(TAG, "[Phase 2/5] ROI extraction (YOLO) — START")
            val roiStart = System.currentTimeMillis()
            extractROI(folderName)
            val roiExtractionTime = System.currentTimeMillis() - roiStart
            Log.i(TAG, "[Phase 2/5] ROI extraction — DONE in ${formatDurationMs(roiExtractionTime)}")

            Log.i(TAG, "[Phase 3/5] Vein segmentation (Stage 7) — START")
            val preprocessStart = System.currentTimeMillis()
            preprocessROIParallel(folderName)
            val preprocessROITime = System.currentTimeMillis() - preprocessStart
            Log.i(TAG, "[Phase 3/5] Vein segmentation — DONE in ${formatDurationMs(preprocessROITime)}")

            val totalPreprocessingTime = frameExtractionTime + roiExtractionTime + preprocessROITime

            val maskPaths = collectMaskPathsForPrediction(folderName)

            Log.i(TAG, "[Phase 4/5] Feature extraction (v7) — START")
            val featureStart = System.currentTimeMillis()
            val visitRecords = extractVisitFeatures(maskPaths)
            val featureExtractionTime = System.currentTimeMillis() - featureStart
            Log.i(TAG, "[Phase 4/5] Feature extraction — DONE in ${formatDurationMs(featureExtractionTime)}")

            Log.i(TAG, "[Phase 5/5] Model inference (v7 visit) — START")
            val modelStart = System.currentTimeMillis()
            val prediction = runModelInference(visitRecords)
            val modelTime = System.currentTimeMillis() - modelStart
            Log.i(TAG, "[Phase 5/5] Model inference — DONE in ${formatDurationMs(modelTime)}")

            val totalPipelineTime = System.currentTimeMillis() - pipelineStart

            prediction.preprocessingTimeMs = totalPreprocessingTime
            prediction.modelTimeMs = modelTime
            prediction.frameExtractionTimeMs = frameExtractionTime
            prediction.roiExtractionTimeMs = roiExtractionTime
            prediction.preprocessingROITimeMs = preprocessROITime
            prediction.featureExtractionTimeMs = featureExtractionTime
            prediction.pythonWarmupTimeMs = pythonWarmupTime
            prediction.totalPipelineTimeMs = totalPipelineTime

            logPipelineTimingSummary(
                folderName = folderName,
                pythonWarmupMs = pythonWarmupTime,
                frameMs = frameExtractionTime,
                roiMs = roiExtractionTime,
                segmentationMs = preprocessROITime,
                featureExtractionMs = featureExtractionTime,
                inferenceMs = modelTime,
                totalMs = totalPipelineTime,
            )
            return prediction
            
        } catch (e: Exception) {
            Log.e(TAG, "Error during detection", e)
            throw VeinProcessingException("Detection failed: ${e.message}", e)
        }
    }

    private fun formatDurationMs(ms: Long): String {
        return if (ms >= 1000) String.format("%.2fs (%dms)", ms / 1000.0, ms) else "${ms}ms"
    }

    private fun formatPhasePercent(partMs: Long, totalMs: Long): String {
        if (totalMs <= 0) return "0.0%"
        return String.format("%.1f%%", partMs * 100.0 / totalMs)
    }

    private fun logPipelineTimingSummary(
        folderName: String,
        pythonWarmupMs: Long,
        frameMs: Long,
        roiMs: Long,
        segmentationMs: Long,
        featureExtractionMs: Long,
        inferenceMs: Long,
        totalMs: Long,
    ) {
        val phasesTotal = frameMs + roiMs + segmentationMs + featureExtractionMs + inferenceMs
        Log.i(TAG, "========== Pipeline timing summary ($folderName) ==========")
        Log.i(TAG, "  Warm-up (Python init)     : ${formatDurationMs(pythonWarmupMs)}")
        Log.i(
            TAG,
            "  Phase 1 — Frame selection : ${formatDurationMs(frameMs)} " +
                formatPhasePercent(frameMs, phasesTotal)
        )
        Log.i(
            TAG,
            "  Phase 2 — ROI extraction  : ${formatDurationMs(roiMs)} " +
                formatPhasePercent(roiMs, phasesTotal)
        )
        Log.i(
            TAG,
            "  Phase 3 — Vein segmentation: ${formatDurationMs(segmentationMs)} " +
                formatPhasePercent(segmentationMs, phasesTotal)
        )
        Log.i(
            TAG,
            "  Phase 4 — Feature extraction: ${formatDurationMs(featureExtractionMs)} " +
                formatPhasePercent(featureExtractionMs, phasesTotal)
        )
        Log.i(
            TAG,
            "  Phase 5 — Model inference : ${formatDurationMs(inferenceMs)} " +
                formatPhasePercent(inferenceMs, phasesTotal)
        )
        Log.i(TAG, "  Phases 1–5 subtotal       : ${formatDurationMs(phasesTotal)}")
        Log.i(TAG, "  Total (incl. warm-up)     : ${formatDurationMs(totalMs)}")
        Log.i(TAG, "============================================================")
    }

    /**
     * Extract top-N frames from all test videos (4 modalities) in parallel.
     * Saves frame_001.jpg … frame_005.jpg per view (best score first).
     */
    private fun extractBestFramesParallel(folderName: String) {
        Log.d(TAG, "Extracting top-$TOP_N_FRAMES frames for all test videos in parallel")

        val hands = listOf("Left", "Right")
        val views = listOf("Dorsal", "Wrist")

        runBlocking {
            val jobs = mutableListOf<Deferred<Unit>>()

            for (hand in hands) {
                for (view in views) {
                    val job = async(Dispatchers.Default) {
                        try {
                            val videoPath = getVideoPath(folderName, hand, view)

                            if (!File(videoPath).exists()) {
                                Log.w(TAG, "Video not found: $videoPath")
                                return@async
                            }

                            val topFrames = extractTopFramesFromVideo(videoPath, view)
                            if (topFrames.isEmpty()) {
                                Log.w(TAG, "No frames extracted from $videoPath")
                                return@async
                            }

                            for ((idx, frameScore) in topFrames.withIndex()) {
                                val frameTag = formatFrameTag(idx + 1)
                                val framePath = getFramePath(folderName, hand, view, frameTag)
                                saveBitmap(frameScore.bitmap, framePath)
                                frameScore.bitmap.recycle()
                            }

                            Log.d(
                                TAG,
                                "Saved ${topFrames.size} frames for $hand $view " +
                                    "(${getFramePath(folderName, hand, view, formatFrameTag(1))} …)"
                            )
                        } catch (e: Exception) {
                            Log.e(TAG, "Error extracting frames for $hand $view", e)
                        }
                    }
                    jobs.add(job)
                }
            }

            jobs.awaitAll()
            Log.d(TAG, "All test video frame extractions completed")
        }
    }

    /**
     * Extract top-N frames from a video using Laplacian sharpness + YOLO ROI area.
     * Mirrors DatasetCurator.extractTopFramesFromVideo exactly.
     */
    private fun extractTopFramesFromVideo(videoPath: String, view: String): List<FrameScore> {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(videoPath)

        val duration = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
            ?.toLongOrNull() ?: 0L
        val durationSec = duration / 1000.0

        if (duration == 0L) {
            retriever.release()
            throw VeinProcessingException("Duration=0 for $videoPath")
        }

        val grayMat = Mat()
        val laplacianMat = Mat()
        val meanMat = MatOfDouble()
        val stdDevMat = MatOfDouble()

        var videoFps = try {
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                ?.toDoubleOrNull() ?: 0.0
        } catch (e: Exception) { 0.0 }

        if (videoFps <= 0.0) {
            try {
                val frameCountStr = retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT
                )
                if (frameCountStr != null) {
                    val frameCount = frameCountStr.toLongOrNull() ?: 0L
                    if (frameCount > 0 && durationSec > 0) {
                        videoFps = frameCount / durationSec
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Could not get frame count from metadata: ${e.message}")
            }
        }

        if (videoFps <= 0.0) videoFps = 30.0

        val step = (videoFps / FRAME_RATE).toInt().coerceAtLeast(1)
        val totalFrames = (durationSec * videoFps).toInt()

        Log.d(
            TAG,
            "Frame selection $view: FPS=$videoFps, duration=${String.format("%.2f", durationSec)}s, " +
                "totalFrames=$totalFrames, step=$step"
        )

        data class Candidate(
            val bitmap: Bitmap,
            val sharpness: Double,
            val roiArea: Int,
            val timeUs: Long,
            val frameIdx: Int,
            val rawBlend: Double
        )

        val topN = mutableListOf<Candidate>()
        var frameIdx = 0
        while (frameIdx < totalFrames) {
            val timeUs = ((frameIdx / videoFps) * 1_000_000).toLong()
            val bitmap = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)

            if (bitmap != null) {
                val resized = Bitmap.createScaledBitmap(
                    bitmap, TARGET_FRAME_WIDTH, TARGET_FRAME_HEIGHT, true
                )
                if (bitmap !== resized) bitmap.recycle()

                val sharpness = calculateSharpnessLaplacian(
                    resized, grayMat, laplacianMat, meanMat, stdDevMat
                )
                val roiArea = getROIAreaYolo(resized, view)
                val rawBlend = sharpness + roiArea.toDouble()

                when {
                    topN.size < TOP_N_FRAMES -> {
                        topN.add(Candidate(resized, sharpness, roiArea, timeUs, frameIdx, rawBlend))
                        topN.sortBy { it.rawBlend }
                    }
                    rawBlend > topN[0].rawBlend -> {
                        topN[0].bitmap.recycle()
                        topN[0] = Candidate(resized, sharpness, roiArea, timeUs, frameIdx, rawBlend)
                        topN.sortBy { it.rawBlend }
                    }
                    else -> resized.recycle()
                }
            }

            frameIdx += step
        }

        grayMat.release()
        laplacianMat.release()
        meanMat.release()
        stdDevMat.release()
        retriever.release()

        if (topN.isEmpty()) {
            throw VeinProcessingException("No frames extracted from: $videoPath")
        }

        val maxSharpness = topN.maxOf { it.sharpness }
        val minSharpness = topN.minOf { it.sharpness }
        val sharpnessRange = maxSharpness - minSharpness
        val maxRoi = topN.maxOf { it.roiArea.toDouble() }
        val minRoi = topN.minOf { it.roiArea.toDouble() }
        val roiRange = maxRoi - minRoi

        val result = topN.map { c ->
            val sharpnessNorm = if (sharpnessRange > 0) {
                ((c.sharpness - minSharpness) / sharpnessRange).toFloat()
            } else 0.5f

            val roiNorm = if (roiRange > 0) {
                ((c.roiArea - minRoi) / roiRange).toFloat()
            } else 0.5f

            val blendedScore = WEIGHT_SHARPNESS * sharpnessNorm + WEIGHT_ROI * roiNorm

            FrameScore(
                bitmap = c.bitmap,
                sharpness = c.sharpness,
                roiArea = c.roiArea,
                timeUs = c.timeUs,
                frameIdx = c.frameIdx,
                score = blendedScore
            )
        }.sortedByDescending { it.score }

        Log.d(
            TAG,
            "Top-${result.size} scores for $view: ${result.map {
                "f${it.frameIdx}(sharp=${String.format("%.4f", it.sharpness)},roi=${it.roiArea}px," +
                    "score=${String.format("%.4f", it.score)})"
            }}"
        )

        return result
    }

    /** Laplacian variance sharpness — mirrors DatasetCurator. */
    private fun calculateSharpnessLaplacian(
        bitmap: Bitmap,
        grayMat: Mat,
        laplacianMat: Mat,
        meanMat: MatOfDouble,
        stdDevMat: MatOfDouble
    ): Double {
        Utils.bitmapToMat(bitmap, grayMat)
        Imgproc.cvtColor(grayMat, grayMat, Imgproc.COLOR_BGR2GRAY)
        Imgproc.Laplacian(grayMat, laplacianMat, CvType.CV_64F)
        Core.meanStdDev(laplacianMat, meanMat, stdDevMat)
        val std = stdDevMat.get(0, 0)[0]
        return std * std
    }

    /**
     * Lightweight YOLO ROI area scorer for frame ranking.
     * Mirrors DatasetCurator.getROIAreaYolo().
     */
    private fun getROIAreaYolo(frame: Bitmap, view: String): Int {
        val interpreter = if (view.contains("dorsal", ignoreCase = true)) {
            dorsalYoloInterpreter
        } else {
            wristYoloInterpreter
        } ?: return 0

        return try {
            synchronized(yoloLockFor(view)) {
            val H = frame.height
            val W = frame.width

            val resizedBitmap = Bitmap.createScaledBitmap(frame, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, true)
            val inputBuffer = convertBitmapToByteBufferNormalized(resizedBitmap, YOLO_INPUT_SIZE)
            resizedBitmap.recycle()

            val outputShape0 = interpreter.getOutputTensor(0).shape()
            val outputShape1 = interpreter.getOutputTensor(1).shape()

            val output0 = Array(1) { Array(outputShape0[1]) { FloatArray(outputShape0[2]) } }
            val output1 = Array(1) { Array(outputShape1[1]) { Array(outputShape1[2]) { FloatArray(outputShape1[3]) } } }

            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to output0, 1 to output1))

            val pred = output0[0]
            val proto = output1[0]

            val confThresh = 0.25f
            var bestIdx = -1
            var bestConf = confThresh
            val numBoxes = pred[0].size

            for (i in 0 until numBoxes) {
                val conf = pred[4][i]
                if (conf > bestConf) {
                    bestConf = conf
                    bestIdx = i
                }
            }

            if (bestIdx < 0) return@synchronized 0

            val bestMaskCoeffs = FloatArray(32) { j -> pred[5 + j][bestIdx] }

            var area = 0
            for (y in 0 until 160) {
                for (x in 0 until 160) {
                    var v = 0f
                    for (c in 0 until 32) v += proto[y][x][c] * bestMaskCoeffs[c]
                    val sigmoid = 1f / (1f + exp(-v))
                    if (sigmoid > 0.4f) area++
                }
            }

            val scaleX = W.toDouble() / 160.0
            val scaleY = H.toDouble() / 160.0
            (area * scaleX * scaleY).toInt()
            }
        } catch (e: Exception) {
            Log.w(TAG, "getROIAreaYolo failed for $view: ${e.message}")
            0
        }
    }

    /**
     * Convert bitmap to ByteBuffer (normalized RGB, matches Python preprocessing)
     * Used for TFLite model inference
     */
    private fun convertBitmapToByteBufferNormalized(bitmap: Bitmap, inputSize: Int): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * 1 * inputSize * inputSize * 3)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputSize * inputSize)
        bitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        // Extract RGB and normalize to [0, 1]
        for (pixel in pixels) {
            buffer.putFloat(Color.red(pixel) / 255.0f)
            buffer.putFloat(Color.green(pixel) / 255.0f)
            buffer.putFloat(Color.blue(pixel) / 255.0f)
        }

        buffer.rewind()
        return buffer
    }
    
    /**
     * Convert bitmap to RGBA byte array for Python processing
     */
    private fun bitmapToRGBABytes(bitmap: Bitmap): ByteArray {
        val width = bitmap.width
        val height = bitmap.height
        val bytes = ByteArray(width * height * 4)
        
        val buffer = ByteBuffer.wrap(bytes)
        bitmap.copyPixelsToBuffer(buffer)
        
        return bytes
    }

    /**
     * Extract ROI from all top-N test frames using YOLO TFLite models.
     */
    private fun extractROI(folderName: String) {
        Log.d(TAG, "Extracting ROI for top-$TOP_N_FRAMES frames per modality")

        val hands = listOf("Left", "Right")
        val views = listOf("Dorsal", "Wrist")

        runBlocking {
            val jobs = mutableListOf<Deferred<Unit>>()

            for (hand in hands) {
                for (view in views) {
                    val job = async(Dispatchers.IO) {
                        try {
                            val outputDir = getOutputDir(folderName, hand, view).absolutePath
                            var savedCount = 0

                            for (frameNum in 1..TOP_N_FRAMES) {
                                val frameTag = formatFrameTag(frameNum)
                                val framePath = getFramePath(folderName, hand, view, frameTag)
                                if (!File(framePath).exists()) continue

                                val frame = BitmapFactory.decodeFile(framePath)
                                if (frame == null) {
                                    Log.e(TAG, "Failed to decode frame: $framePath")
                                    continue
                                }

                                val roiResult = extractROIFromFrame(frame, view, outputDir, frameTag)

                                val bboxPath = getBboxPath(folderName, hand, view, frameTag)
                                if (File(bboxPath).exists()) {
                                    val roiPath = getROIPath(folderName, hand, view, frameTag)
                                    saveBitmap(roiResult, roiPath)
                                    savedCount++
                                    Log.d(TAG, "ROI saved: $roiPath")
                                } else {
                                    Log.w(TAG, "Skipping ROI save for $hand $view frame $frameTag")
                                }

                                if (frame !== roiResult) roiResult.recycle()
                                frame.recycle()
                            }

                            if (savedCount == 0) {
                                Log.w(TAG, "No ROI extracted for $hand $view")
                            }
                        } catch (e: Exception) {
                            Log.e(TAG, "Error extracting ROI for $hand $view", e)
                        }
                        Unit
                    }
                    jobs.add(job)
                }
            }

            jobs.awaitAll()
            Log.d(TAG, "All test ROI extractions completed")
        }
    }

    /**
     * Extract ROI from a single frame using YOLO segmentation (OpenCV).
     * Mirrors DatasetCurator.extractROIFromFrame().
     */
    private fun extractROIFromFrame(
        frame: Bitmap,
        view: String,
        outputDir: String,
        frameTag: String
    ): Bitmap {
        val interpreter = if (view.contains("Dorsal", ignoreCase = true)) {
            dorsalYoloInterpreter
        } else {
            wristYoloInterpreter
        } ?: return copyBitmapSafely(frame)

        return try {
            synchronized(yoloLockFor(view)) {
            val H = frame.height
            val W = frame.width

            val resizedBitmap = Bitmap.createScaledBitmap(frame, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, true)
            val inputBuffer = convertBitmapToByteBufferNormalized(resizedBitmap, YOLO_INPUT_SIZE)
            resizedBitmap.recycle()

            val outputShape0 = interpreter.getOutputTensor(0).shape()
            val outputShape1 = interpreter.getOutputTensor(1).shape()

            val output0 = Array(1) { Array(outputShape0[1]) { FloatArray(outputShape0[2]) } }
            val output1 = Array(1) { Array(outputShape1[1]) { Array(outputShape1[2]) { FloatArray(outputShape1[3]) } } }

            val outputs = mapOf(0 to output0, 1 to output1)
            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

            val pred = output0[0]
            val proto = output1[0]

            val confThresh = 0.25f
            val validBoxes = mutableListOf<FloatArray>()
            val validMaskCoeffs = mutableListOf<FloatArray>()
            val validConfs = mutableListOf<Float>()

            val numBoxes = pred[0].size
            for (i in 0 until numBoxes) {
                val confidence = pred[4][i]
                if (confidence > confThresh) {
                    validBoxes.add(floatArrayOf(pred[0][i], pred[1][i], pred[2][i], pred[3][i]))
                    validMaskCoeffs.add(FloatArray(32) { j -> pred[5 + j][i] })
                    validConfs.add(confidence)
                }
            }

            if (validBoxes.isEmpty()) {
                Log.w(TAG, "No YOLO detection for $view frame $frameTag — using full frame fallback")
                File(outputDir, "bbox_$frameTag.txt").writeText("0 0 $W $H")
                return@synchronized copyBitmapSafely(frame)
            }

            val bestIdx = validConfs.indices.maxByOrNull { validConfs[it] }!!
            val bestBox = validBoxes[bestIdx]
            val bestMaskCoeffs = validMaskCoeffs[bestIdx]
            val bestConf = validConfs[bestIdx]

            val maskMat = Mat(160, 160, CvType.CV_32F)
            for (y in 0 until 160) {
                for (x in 0 until 160) {
                    var maskValue = 0f
                    for (c in 0 until 32) maskValue += proto[y][x][c] * bestMaskCoeffs[c]
                    maskMat.put(y, x, (1.0 / (1.0 + exp(-maskValue.toDouble()))))
                }
            }

            val resizedMask = Mat()
            Imgproc.resize(maskMat, resizedMask, Size(W.toDouble(), H.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)

            val binaryMask = Mat()
            Imgproc.threshold(resizedMask, binaryMask, 0.5, 1.0, Imgproc.THRESH_BINARY)
            binaryMask.convertTo(binaryMask, CvType.CV_8U)

            val cx = bestBox[0] * YOLO_INPUT_SIZE
            val cy = bestBox[1] * YOLO_INPUT_SIZE
            val bw = bestBox[2] * YOLO_INPUT_SIZE
            val bh = bestBox[3] * YOLO_INPUT_SIZE

            var x1 = ((cx - bw / 2) * W / YOLO_INPUT_SIZE).toInt()
            var y1 = ((cy - bh / 2) * H / YOLO_INPUT_SIZE).toInt()
            var x2 = ((cx + bw / 2) * W / YOLO_INPUT_SIZE).toInt()
            var y2 = ((cy + bh / 2) * H / YOLO_INPUT_SIZE).toInt()

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, x2)
            y2 = min(H, y2)

            val frameMat = Mat()
            Utils.bitmapToMat(frame, frameMat)

            val maskedFullImage = Mat.zeros(H, W, frameMat.type())
            val croppedImg = frameMat.submat(y1, y2, x1, x2)
            val croppedMask = binaryMask.submat(y1, y2, x1, x2)

            val maskedRoi = Mat()
            Core.bitwise_and(croppedImg, croppedImg, maskedRoi, croppedMask)
            maskedRoi.copyTo(maskedFullImage.submat(y1, y2, x1, x2))

            val result = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(maskedFullImage, result)

            try {
                File(outputDir, "bbox_$frameTag.txt").writeText("$x1 $y1 $x2 $y2")
                Log.d(
                    TAG,
                    "Bbox saved frame $frameTag: ($x1,$y1,$x2,$y2) conf=${String.format("%.3f", bestConf)}"
                )
            } catch (e: Exception) {
                Log.e(TAG, "Error saving bbox coordinates", e)
            }

            maskMat.release()
            resizedMask.release()
            binaryMask.release()
            frameMat.release()
            maskedFullImage.release()
            croppedImg.release()
            croppedMask.release()
            maskedRoi.release()

            Log.d(TAG, "ROI extracted for $view frame $frameTag with confidence: $bestConf")
            result
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error extracting ROI from frame $frameTag", e)
            copyBitmapSafely(frame)
        }
    }

    /**
     * Preprocess all top-N ROI images per modality in parallel.
     */
    private fun preprocessROIParallel(folderName: String) {
        Log.d(TAG, "Preprocessing top-$TOP_N_FRAMES ROI images per modality in parallel")

        val hands = listOf("Left", "Right")
        val views = listOf("Dorsal", "Wrist")

        runBlocking {
            val jobs = mutableListOf<Deferred<Unit>>()

            for (hand in hands) {
                for (view in views) {
                    val job = async(Dispatchers.Default) {
                        try {
                            var savedCount = 0

                            for (frameNum in 1..TOP_N_FRAMES) {
                                val frameTag = formatFrameTag(frameNum)
                                val roiPath = getROIPath(folderName, hand, view, frameTag)
                                val bboxPath = getBboxPath(folderName, hand, view, frameTag)
                                val preprocessedPath = getPreprocessedPath(folderName, hand, view, frameTag)

                                if (!File(roiPath).exists()) continue
                                if (!File(bboxPath).exists()) {
                                    Log.w(TAG, "Bbox not found: $bboxPath")
                                    continue
                                }

                                val preprocessed = preprocessROIImage(roiPath, bboxPath, view)
                                if (preprocessed != null) {
                                    saveBitmap(preprocessed, preprocessedPath)
                                    preprocessed.recycle()
                                    savedCount++
                                    Log.d(TAG, "Preprocessed mask saved: $preprocessedPath ($hand $view)")
                                }
                            }

                            if (savedCount == 0) {
                                Log.w(TAG, "No preprocessed masks for $hand $view")
                            }
                        } catch (e: Exception) {
                            Log.e(TAG, "Error preprocessing ROI for $hand $view", e)
                        }
                        Unit
                    }
                    jobs.add(job)
                }
            }

            jobs.awaitAll()
            Log.d(TAG, "All test ROI preprocessing tasks completed")
        }
    }

    /**
     * Generate Stage-7 vein mask for an ROI image using Approach 3 pipeline.
     */
    private fun preprocessROIImage(imagePath: String, bboxPath: String, view: String): Bitmap? {
        try {
            val bboxCoords = File(bboxPath).readText().trim().split(" ").map { it.toInt() }
            if (bboxCoords.size != 4) {
                Log.e(TAG, "Invalid bbox format in $bboxPath")
                return null
            }
            val x1 = bboxCoords[0]
            val y1 = bboxCoords[1]
            val x2 = bboxCoords[2]
            val y2 = bboxCoords[3]

            val bitmap = BitmapFactory.decodeFile(imagePath)
                ?: throw VeinProcessingException("Failed to load image: $imagePath")

            val H = bitmap.height
            val W = bitmap.width
            val rgbaBytes = bitmapToRGBABytes(bitmap)
            bitmap.recycle()
            val viewType = view.lowercase()

            val pyResult = synchronized(pythonLock) {
                pythonModule.callAttr(
                    "preprocess_roi_image",
                    rgbaBytes,
                    W,
                    H,
                    x1,
                    y1,
                    x2,
                    y2,
                    viewType
                )
            } ?: throw VeinProcessingException("Python preprocessing returned null for $view")

            val croppedWidth = pyDictItem(pyResult, "width").toInt()
            val croppedHeight = pyDictItem(pyResult, "height").toInt()
            val processedBytes = pyDictItem(pyResult, "data").toJava(ByteArray::class.java)

            if (processedBytes.size != croppedWidth * croppedHeight) {
                Log.e(
                    TAG,
                    "Mask size mismatch for $view: expected ${croppedWidth}x$croppedHeight, got ${processedBytes.size} bytes"
                )
                return null
            }

            val result = Bitmap.createBitmap(croppedWidth, croppedHeight, Bitmap.Config.ARGB_8888)
            val pixels = IntArray(croppedWidth * croppedHeight)
            for (i in processedBytes.indices) {
                val gray = processedBytes[i].toInt() and 0xFF
                pixels[i] = (0xFF shl 24) or (gray shl 16) or (gray shl 8) or gray
            }
            result.setPixels(pixels, 0, croppedWidth, 0, 0, croppedWidth, croppedHeight)

            return result

        } catch (e: Exception) {
            Log.e(TAG, "Error in preprocessROIImage for $view", e)
            return null
        }
    }

    /**
     * Collect segmented mask paths for all modalities (used by phases 4 and 5).
     */
    private fun collectMaskPathsForPrediction(folderName: String): LinkedHashMap<String, List<String>> {
        val maskPaths = linkedMapOf<String, List<String>>()
        val missingModalities = mutableListOf<String>()

        for ((hand, view, modality) in MODALITY_HAND_VIEWS) {
            val paths = (1..TOP_N_FRAMES).mapNotNull { frameNum ->
                val path = getPreprocessedPath(folderName, hand, view, formatFrameTag(frameNum))
                path.takeIf { File(it).exists() }
            }

            if (paths.isNotEmpty()) {
                maskPaths[modality] = paths
                Log.d(TAG, "Modality $modality: ${paths.size} mask(s) for prediction")
            } else {
                missingModalities.add(modality)
            }
        }

        if (missingModalities.isNotEmpty()) {
            val missingList = missingModalities.joinToString("\n") { "  - $it" }
            throw VeinProcessingException(
                "Missing segmented vein masks for ${missingModalities.size} modalities:\n$missingList\n\n" +
                    "Each modality needs at least one processed mask (up to $TOP_N_FRAMES)."
            )
        }

        return maskPaths
    }

    /**
     * Extract morphology features from segmented vein masks (Phase 4).
     */
    private fun extractVisitFeatures(maskPaths: LinkedHashMap<String, List<String>>): PyObject {
        val pyMaskPaths = buildPythonMaskPathsMap(maskPaths)
        val bundlePath = getBundlePath()
        return synchronized(pythonLock) {
            visitInferenceModule.callAttr(
                "extract_visit_records_from_mask_paths",
                pyMaskPaths,
                bundlePath
            )
        } ?: throw VeinProcessingException("Feature extraction returned null")
    }

    /**
     * Run visit-level hydration model inference on pre-computed features (Phase 5).
     */
    private fun runModelInference(visitRecords: PyObject): DetectionResult {
        Log.d(TAG, "Running visit-level hydration inference (v7)")

        val bundlePath = getBundlePath()
        val pyResult = synchronized(pythonLock) {
            visitInferenceModule.callAttr(
                "predict_from_saved_visit_records",
                bundlePath,
                visitRecords
            )
        } ?: throw VeinProcessingException("Visit inference returned null")

        return buildDetectionResult(pyResult)
    }

    private fun buildDetectionResult(pyResult: PyObject): DetectionResult {
        val probDehydrated = pyDictItem(pyResult, "prob_dehydrated").toDouble().toFloat()
        val labelName = pyDictItem(pyResult, "label_name").toString()
        val threshold = pyDictItem(pyResult, "threshold").toDouble().toFloat()
        val nModalities = pyDictItem(pyResult, "n_modalities").toInt()

        val isHydrated = labelName.equals("hydrated", ignoreCase = true)
        val confidence = if (isHydrated) 1f - probDehydrated else probDehydrated
        val hydrationLevelPercent = (1f - probDehydrated) * 100f

        val message = if (isHydrated) {
            "Hydrated — vein morphology indicates adequate hydration " +
                "(P(dehydrated)=${String.format("%.3f", probDehydrated)}, threshold=${String.format("%.3f", threshold)})."
        } else {
            "Dehydrated — vein morphology indicates dehydration " +
                "(P(dehydrated)=${String.format("%.3f", probDehydrated)}, threshold=${String.format("%.3f", threshold)})."
        }

        Log.d(
            TAG,
            "Prediction result: $labelName, prob_dehydrated=$probDehydrated, " +
                "confidence=$confidence, hydrationLevel=$hydrationLevelPercent%, modalities=$nModalities"
        )

        return DetectionResult(
            isHydrated = isHydrated,
            confidence = confidence,
            hydrationLevelPercent = hydrationLevelPercent,
            probDehydrated = probDehydrated,
            message = message
        )
    }

    /** Copy deploy bundle from assets to internal storage (joblib requires a filesystem path). */
    private fun getBundlePath(): String {
        val bundleDir = File(context.filesDir, "models")
        val bundleFile = File(bundleDir, BUNDLE_FILE_NAME)
        if (!bundleFile.exists()) {
            bundleDir.mkdirs()
            context.assets.open(BUNDLE_ASSET_PATH).use { input ->
                FileOutputStream(bundleFile).use { output ->
                    input.copyTo(output)
                }
            }
            Log.d(TAG, "Deployed bundle copied to ${bundleFile.absolutePath}")
        }
        return bundleFile.absolutePath
    }

    private fun getVideoPath(folderName: String, hand: String, view: String): String {
        val dir = File("${context.getExternalFilesDir(null)}/$BASE_DIR/$folderName/videos/$VIDEO_TYPE/$hand/$view")
        if (dir.exists()) {
            val videoFiles = dir.listFiles { file -> file.extension == "mp4" }
            if (!videoFiles.isNullOrEmpty()) {
                return videoFiles[0].absolutePath
            }
        }
        return "${context.getExternalFilesDir(null)}/$BASE_DIR/$folderName/videos/$VIDEO_TYPE/$hand/$view/video__001.mp4"
    }

    private fun formatFrameTag(frameNum: Int): String = String.format("%03d", frameNum)

    private fun getImageDir(folderName: String, hand: String, view: String): File {
        return File(
            "${context.getExternalFilesDir(null)}/$BASE_DIR/$folderName/images/$VIDEO_TYPE/$hand/$view"
        ).also { it.mkdirs() }
    }

    private fun getOutputDir(folderName: String, hand: String, view: String): File {
        return File(
            "${context.getExternalFilesDir(null)}/$BASE_DIR/$folderName/output/$VIDEO_TYPE/$hand/$view"
        ).also { it.mkdirs() }
    }

    private fun getFramePath(folderName: String, hand: String, view: String, frameTag: String): String {
        return "${getImageDir(folderName, hand, view).absolutePath}/frame_$frameTag.jpg"
    }

    private fun getROIPath(folderName: String, hand: String, view: String, frameTag: String): String {
        return "${getOutputDir(folderName, hand, view).absolutePath}/roi_$frameTag.jpg"
    }

    private fun getPreprocessedPath(folderName: String, hand: String, view: String, frameTag: String): String {
        return "${getOutputDir(folderName, hand, view).absolutePath}/proc_$frameTag.jpg"
    }

    private fun getBboxPath(folderName: String, hand: String, view: String, frameTag: String): String {
        return "${getOutputDir(folderName, hand, view).absolutePath}/bbox_$frameTag.txt"
    }

    private fun saveBitmap(bitmap: Bitmap, path: String) {
        val file = File(path)
        file.parentFile?.mkdirs()
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
        }
    }
    // Data classes

    data class FrameScore(
        val bitmap: Bitmap,
        val sharpness: Double,
        val roiArea: Int,
        val timeUs: Long,
        val frameIdx: Int = 0,
        var score: Float = 0f
    )

    data class DetectionResult(
        val isHydrated: Boolean,
        val confidence: Float,
        val message: String,
        val hydrationLevelPercent: Float = 0f,
        val probDehydrated: Float = 0f,
        var preprocessingTimeMs: Long = 0L,
        var modelTimeMs: Long = 0L,
        var frameExtractionTimeMs: Long = 0L,
        var roiExtractionTimeMs: Long = 0L,
        var preprocessingROITimeMs: Long = 0L,
        var featureExtractionTimeMs: Long = 0L,
        var pythonWarmupTimeMs: Long = 0L,
        var totalPipelineTimeMs: Long = 0L,
    )

    class VeinProcessingException(message: String, cause: Throwable? = null) : Exception(message, cause)
}
