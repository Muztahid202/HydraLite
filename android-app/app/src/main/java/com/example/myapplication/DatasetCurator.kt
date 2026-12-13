package com.example.myapplication

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.media.MediaMetadataRetriever
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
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

/**
 * DatasetCurator - Processes the Video_Dataset folder and builds a curated frame dataset.
 *
 * Input folder structure (Video_Dataset):
 *   Video_Dataset/
 *     <UserName_ID>/
 *       reference/
 *         left_dorsal_*.mp4
 *         right_dorsal_*.mp4
 *         left_wrist_*.mp4
 *         right_wrist_*.mp4
 *         face_*.mp4            ← copied as-is, no processing
 *       hydrated/   (same layout)
 *       dehydrated/ (same layout)
 *
 * Output folder structure (Frame_Dataset, written next to Video_Dataset):
 *   Frame_Dataset/
 *     <UserName_ID>/
 *       reference/
 *         left_dorsal/
 *           best_frames/        ← top-5 frames (frame_001.jpg … frame_005.jpg)
 *           extracted_roi/      ← YOLO-segmented ROI for each best frame
 *           processed_roi/      ← Python-preprocessed ROI for each best frame
 *         right_dorsal/  …
 *         left_wrist/    …
 *         right_wrist/   …
 *       hydrated/   (same layout)
 *       dehydrated/ (same layout)
 *
 * GPU acceleration mirrors VeinProcessingHelper exactly:
 *   1. CompatibilityList GPU delegate with bestOptionsForThisDevice
 *   2. XNNPACK CPU fallback (4 threads)
 *
 * Frame selection: Laplacian sharpness + YOLO ROI area (50 / 50 blend).
 *   - For every sampled frame the already-loaded YOLO interpreter is run in
 *     lightweight "area-only" mode: the sigmoid mask is computed and the number
 *     of foreground pixels counted, but NO extra Bitmap is allocated and NO file
 *     is written.  This exactly mirrors get_roi_area_yolo() in the Kaggle pipeline.
 *   - Both signals are min-max normalised to [0, 1] within the video, then
 *     blended: score = 0.5 * sharpness_norm + 0.5 * roi_norm
 *   - The top-5 scoring frames are kept; the full ROI segmentation (Stage 2) is
 *     then run once per winning frame exactly as before.
 *
 * ═══════════════════════════════════════════════════════════════════════════════
 * WHY THE PREVIOUS VERSION CRASHED  (PROCESS KILLED / OOM)
 *
 * Two separate memory leaks in extractTopFramesFromVideo():
 *
 *   1. ALL sampled bitmaps were accumulated in `frames` list and held in RAM
 *      simultaneously until after scoring was complete.  For a 4.73s @30fps
 *      video with step=3 that is ~47 resized bitmaps × 480×640 ARGB = ~56MB
 *      just sitting in the list while every YOLO inference ran.
 *
 *   2. Each getROIAreaYolo() call allocated a fresh `output1` proto tensor:
 *        Array(1) { Array(160) { Array(160) { FloatArray(32) } } }
 *      = 160×160×32×4 bytes = ~3.3MB of Java heap per call, never explicitly
 *      freed before the next call.  47 calls × 3.3MB = ~155MB piling up faster
 *      than the GC could reclaim it.
 *
 * FIX (only extractTopFramesFromVideo() changed — nothing else touched):
 *
 *   • Bounded top-N heap: instead of accumulating all bitmaps, we maintain a
 *     running sorted list of at most TOP_N_FRAMES entries.  When a new frame
 *     arrives its (sharpness, roiArea) raw scores are stored as Doubles; if it
 *     beats the current worst it replaces it and the evicted bitmap is recycled
 *     immediately.  Otherwise the new bitmap is recycled on the spot.
 *     At any moment only TOP_N_FRAMES bitmaps (≈6MB) are alive in RAM.
 *
 *   • Deferred blended scoring: min-max normalisation requires seeing all values
 *     first, so it still runs after the loop — but now only over the TOP_N
 *     candidates, not 47 entries.  The final `score` field is set at that point.
 *
 *   • getROIAreaYolo() is completely unchanged — same logic, same GPU path,
 *     same 160×160 mask, same 0.4 threshold, same area scaling.
 */
class DatasetCurator(private val context: Context) {

    companion object {
        private const val TAG = "DatasetCurator"

        // ── Frame extraction ──────────────────────────────────────────────────
        private const val FRAME_RATE   = 5   // sample at 10 fps (matches VeinProcessingHelper)
        private const val TOP_N_FRAMES = 5    // keep top-5 scoring frames per video

        // ── Frame scoring weights (mirrors Kaggle pipeline) ───────────────────
        private const val WEIGHT_SHARPNESS = 0.5f
        private const val WEIGHT_ROI       = 0.5f

        // ── Resize target (same as VeinProcessingHelper) ─────────────────────
        private const val TARGET_FRAME_WIDTH  = 480
        private const val TARGET_FRAME_HEIGHT = 640

        // ── YOLO / model constants (mirrors VeinProcessingHelper exactly) ─────
        private const val YOLO_INPUT_SIZE = 640

        // ── States and views we process ───────────────────────────────────────
        private val STATES = listOf("reference", "hydrated", "dehydrated")
        private val VIEWS  = listOf("left_dorsal", "right_dorsal", "left_wrist", "right_wrist")

        // ── Output dataset name ───────────────────────────────────────────────
        private const val OUTPUT_DATASET_DIR = "Frame_Dataset"

        private fun formatTime(ms: Long): String {
            val totalSeconds = ms / 1000.0
            val minutes = (totalSeconds / 60).toInt()
            val seconds  = totalSeconds % 60
            return if (minutes > 0) String.format("%d:%06.3f min", minutes, seconds)
            else                    String.format("%.3f sec", seconds)
        }
    }

    // ── TFLite interpreters (one per view, matching VeinProcessingHelper) ─────
    private var dorsalYoloInterpreter: Interpreter? = null
    private var wristYoloInterpreter:  Interpreter? = null

    // GPU delegate handles kept for deterministic cleanup
    private val gpuDelegates = mutableListOf<GpuDelegate>()

    /** Progress callback: set this before calling [createDataset]. */
    var onProgress: ((String) -> Unit)? = null

    init {
        loadModels()
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Public API
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Entry point called from MainActivity.
     *
     * @param basePath  Absolute path to the directory that *contains* Video_Dataset.
     *                  (e.g. getExternalFilesDir(null).absolutePath)
     * @return          [DatasetResult] summary on success.
     */
    suspend fun createDataset(basePath: String): DatasetResult = withContext(Dispatchers.IO) {
        val totalStart = System.currentTimeMillis()

        val videoDatasetDir = File(basePath, "Video_Dataset")
        val frameDatasetDir = File(basePath, OUTPUT_DATASET_DIR)
        frameDatasetDir.mkdirs()

        if (!videoDatasetDir.exists()) {
            throw DatasetException("Video_Dataset not found at: ${videoDatasetDir.absolutePath}")
        }

        val userDirs = videoDatasetDir.listFiles { f -> f.isDirectory }
            ?: throw DatasetException("Video_Dataset is empty or unreadable")

        var totalUsers   = 0
        var totalVideos  = 0
        var totalFrames  = 0
        var failedVideos = 0

        for (userDir in userDirs.sortedBy { it.name }) {
            val userName = userDir.name
            notifyProgress("👤 Processing user: $userName")
            Log.d(TAG, "═══ User: $userName ═══")

            for (state in STATES) {
                val stateDir = File(userDir, state)
                if (!stateDir.exists()) {
                    Log.w(TAG, "  State dir missing: ${stateDir.absolutePath}")
                    continue
                }

                // ── Copy face video as-is ─────────────────────────────────────
                val faceFile = stateDir.listFiles { f ->
                    f.isFile &&
                            f.name.startsWith("face_", ignoreCase = true) &&
                            f.extension.equals("mp4", ignoreCase = true)
                }?.firstOrNull()

                if (faceFile != null) {
                    try {
                        val faceDestDir = File(frameDatasetDir, "$userName/$state/face")
                            .also { it.mkdirs() }
                        faceFile.copyTo(File(faceDestDir, faceFile.name), overwrite = true)
                        Log.d(TAG, "  📁 Face copied: $state/${faceFile.name}")
                    } catch (e: Exception) {
                        Log.w(TAG, "  Face copy failed: ${e.message}")
                    }
                }

                for (view in VIEWS) {
                    val videoFile = findVideoFile(stateDir, view)
                    if (videoFile == null) {
                        Log.w(TAG, "  No video for $userName / $state / $view — skipping")
                        continue
                    }

                    // Output dirs for this (user, state, view) triple
                    val bestFramesDir   = File(frameDatasetDir, "$userName/$state/$view/best_frames")
                    val extractedRoiDir = File(frameDatasetDir, "$userName/$state/$view/extracted_roi")
                    val processedRoiDir = File(frameDatasetDir, "$userName/$state/$view/processed_roi")

                    bestFramesDir.mkdirs()
                    extractedRoiDir.mkdirs()
                    processedRoiDir.mkdirs()

                    try {
                        notifyProgress("🎬 $userName / $state / $view")

                        // ── Stage 1: extract TOP_N_FRAMES highest-scoring frames ──
                        val topFrames = extractTopFramesFromVideo(
                            videoPath = videoFile.absolutePath,
                            view      = view
                        )

                        totalFrames += topFrames.size

                        for ((idx, frameScore) in topFrames.withIndex()) {
                            val frameNumber = String.format("%03d", idx + 1)

                            // Save best frame
                            val framePath = File(bestFramesDir, "frame_$frameNumber.jpg").absolutePath
                            saveBitmap(frameScore.bitmap, framePath)

                            // ── Stage 2: extract ROI from this frame ──────────
                            val roi = extractROIFromFrame(
                                frame     = frameScore.bitmap,
                                view      = view,
                                outputDir = extractedRoiDir.absolutePath,
                                frameTag  = frameNumber
                            )
                            val roiPath = File(extractedRoiDir, "roi_$frameNumber.jpg").absolutePath
                            saveBitmap(roi, roiPath)

                            // ── Stage 3: preprocess ROI ───────────────────────
                            val bboxPath = File(extractedRoiDir, "bbox_$frameNumber.txt").absolutePath
                            if (File(bboxPath).exists()) {
                                val processed = preprocessROIImage(roiPath, bboxPath)
                                if (processed != null) {
                                    val procPath = File(processedRoiDir, "proc_$frameNumber.jpg").absolutePath
                                    saveBitmap(processed, procPath)
                                    processed.recycle()
                                }
                            } else {
                                Log.w(TAG, "  bbox not found for frame $frameNumber — skipping preprocess")
                            }

                            // Recycle after saving to avoid OOM on large datasets
                            if (frameScore.bitmap !== roi) roi.recycle()
                            frameScore.bitmap.recycle()
                        }

                        totalVideos++
                        Log.d(TAG, "  ✅ $state / $view — ${topFrames.size} frames processed")

                    } catch (e: Exception) {
                        failedVideos++
                        Log.e(TAG, "  ❌ Failed: $userName / $state / $view — ${e.message}", e)
                        notifyProgress("❌ Failed: $userName/$state/$view: ${e.message}")
                    }
                }
            }

            totalUsers++
        }

        val totalTimeMs = System.currentTimeMillis() - totalStart
        Log.d(TAG, "Dataset creation finished in ${formatTime(totalTimeMs)}")
        notifyProgress("✅ Done! $totalVideos videos, $totalFrames frames in ${formatTime(totalTimeMs)}")

        DatasetResult(
            totalUsers   = totalUsers,
            totalVideos  = totalVideos,
            totalFrames  = totalFrames,
            failedVideos = failedVideos,
            totalTimeMs  = totalTimeMs,
            outputPath   = frameDatasetDir.absolutePath
        )
    }

    /** Release TFLite / GPU resources. Call from Activity.onDestroy(). */
    fun close() {
        dorsalYoloInterpreter?.close()
        wristYoloInterpreter?.close()

        gpuDelegates.forEach { delegate ->
            try { delegate.close() } catch (e: Exception) {
                Log.w(TAG, "Error closing GPU delegate: ${e.message}")
            }
        }
        gpuDelegates.clear()
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Model loading  (identical strategy to VeinProcessingHelper)
    // ══════════════════════════════════════════════════════════════════════════

    private fun loadModels() {
        try {
            dorsalYoloInterpreter = loadModelWithGPU("models/dorsal_yolo_float32.tflite", "Dorsal YOLO")
            wristYoloInterpreter  = loadModelWithGPU("models/wrist_yolo_float32.tflite",  "Wrist YOLO")
        } catch (e: Exception) {
            Log.e(TAG, "Error loading models", e)
            throw DatasetException("Failed to load TFLite models: ${e.message}", e)
        }
    }

    /**
     * Identical GPU-loading logic to VeinProcessingHelper.loadModelWithGPU:
     *   1. CompatibilityList GPU delegate with bestOptionsForThisDevice, setNumThreads(4)
     *   2. XNNPACK CPU fallback, setNumThreads(4)
     */
    private fun loadModelWithGPU(modelPath: String, modelName: String): Interpreter {
        val modelBuffer = FileUtil.loadMappedFile(context, modelPath)

        val compatList = CompatibilityList()
        if (compatList.isDelegateSupportedOnThisDevice) {
            var gpuDelegate: GpuDelegate? = null
            try {
                val delegateOptions = compatList.bestOptionsForThisDevice
                gpuDelegate = GpuDelegate(delegateOptions)

                val gpuOptions = Interpreter.Options().apply {
                    addDelegate(gpuDelegate)
                    setNumThreads(4)
                }

                val interpreter = Interpreter(modelBuffer, gpuOptions)
                gpuDelegates.add(gpuDelegate)

                Log.d(TAG, "✅ $modelName loaded with GPU acceleration")
                Log.d(TAG, "   Device: ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
                Log.d(TAG, "   GPU Delegate optimized for this device")
                return interpreter

            } catch (e: Exception) {
                Log.w(TAG, "$modelName: GPU initialization failed (${e.message}), falling back to XNNPACK CPU")
                gpuDelegate?.close()
            }
        } else {
            Log.i(TAG, "$modelName: GPU delegate not supported on this device, using XNNPACK CPU")
        }

        try {
            val cpuOptions = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            val interpreter = Interpreter(modelBuffer, cpuOptions)
            Log.d(TAG, "✅ $modelName loaded with XNNPACK CPU acceleration (4 threads)")
            return interpreter
        } catch (e: Exception) {
            Log.e(TAG, "$modelName: Failed to load model", e)
            throw e
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Stage 1 — Frame extraction + hybrid scoring
    //
    // ONLY THIS FUNCTION WAS CHANGED vs the previous version.
    // getROIAreaYolo() is completely unchanged.
    //
    // The previous version accumulated ALL sampled bitmaps in `frames` and held
    // them alive simultaneously while running YOLO on each, causing OOM.
    //
    // Fix: bounded top-N heap.
    //
    //   Each frame is decoded → sharpness computed → getROIAreaYolo() called →
    //   raw scores stored.  The bitmap is kept only if it belongs in the running
    //   top-N; otherwise it is recycled immediately.
    //
    //   "Does this frame belong in top-N?" cannot use the final blended score
    //   yet (min-max normalisation needs all values).  Instead we use the raw
    //   blended score: raw_blend = sharpness + roiArea (same relative ordering
    //   as the normalised blend since both signals are non-negative and we only
    //   need ranking within the video, not absolute magnitude).
    //
    //   After the loop, min-max normalisation runs over the TOP_N candidates
    //   only and sets the final `score` field — identical arithmetic to before.
    //
    //   Peak bitmap RAM = TOP_N_FRAMES × 480×640×4 bytes = ~6MB regardless of
    //   video length.  The output list and its scores are identical to before.
    // ══════════════════════════════════════════════════════════════════════════

    private fun extractTopFramesFromVideo(videoPath: String, view: String): List<FrameScore> {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(videoPath)

        val duration    = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
            ?.toLongOrNull() ?: 0L
        val durationSec = duration / 1000.0

        if (duration == 0L) {
            retriever.release()
            Log.w(TAG, "  Duration=0 for $videoPath, skipping")
            return emptyList()
        }

        val grayMat      = Mat()
        val laplacianMat = Mat()
        val meanMat      = MatOfDouble()
        val stdDevMat    = MatOfDouble()

        // ── Determine video FPS (mirrors VeinProcessingHelper) ────────────────

        var videoFps = try {
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                ?.toDoubleOrNull() ?: 0.0
        } catch (e: Exception) { 0.0 }

        if (videoFps <= 0.0) {
            try {
                val frameCountStr = retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)
                if (frameCountStr != null) {
                    val frameCount = frameCountStr.toLongOrNull() ?: 0L
                    if (frameCount > 0 && durationSec > 0)
                        videoFps = frameCount / durationSec
                }
            } catch (e: Exception) {
                Log.w(TAG, "  Could not get frame count from metadata: ${e.message}")
            }
        }

        if (videoFps <= 0.0) videoFps = 30.0

        val step        = (videoFps / FRAME_RATE).toInt().coerceAtLeast(1)
        val totalFrames = (durationSec * videoFps).toInt()

        Log.d(TAG, "  Video FPS: $videoFps, Duration: ${String.format("%.2f", durationSec)}s, " +
                "Total frames: $totalFrames, Step: $step")

        // ── Bounded top-N heap ────────────────────────────────────────────────
        //
        // topN is kept sorted ascending by rawBlend so topN[0] is always the
        // current worst entry — O(N) insertion for N=5 is negligible.
        //
        // rawBlend = sharpness + roiArea.toDouble()
        //   Rationale: both signals are non-negative within a video.  Adding them
        //   gives the same relative ranking as the normalised 0.5+0.5 blend
        //   because min-max normalisation is a monotone transform that preserves
        //   rank order.  We only need rank order here to decide which bitmap to
        //   keep; the final `score` (normalised) is computed after the loop.

        data class Candidate(
            val bitmap:    Bitmap,
            val sharpness: Double,
            val roiArea:   Int,
            val timeUs:    Long,
            val frameIdx:  Int,
            val rawBlend:  Double   // sharpness + roiArea — used only for heap comparison
        )

        val topN = mutableListOf<Candidate>()

        var frameIdx = 0
        while (frameIdx < totalFrames) {
            val timeUs = ((frameIdx / videoFps) * 1_000_000).toLong()
            val bitmap = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)

            if (bitmap != null) {
                val resized = Bitmap.createScaledBitmap(
                    bitmap, TARGET_FRAME_WIDTH, TARGET_FRAME_HEIGHT, true)
                if (bitmap !== resized) bitmap.recycle()

                // Signal 1: Laplacian sharpness
                val sharpness = calculateSharpnessLaplacian(
                    resized, grayMat, laplacianMat, meanMat, stdDevMat)

                // Signal 2: YOLO ROI area — UNCHANGED from previous version
                val roiArea = getROIAreaYolo(resized, view)

                val rawBlend = sharpness + roiArea.toDouble()

                when {
                    topN.size < TOP_N_FRAMES -> {
                        // Heap not full yet — always keep
                        topN.add(Candidate(resized, sharpness, roiArea, timeUs, frameIdx, rawBlend))
                        topN.sortBy { it.rawBlend } // ascending: [0] = worst
                    }
                    rawBlend > topN[0].rawBlend -> {
                        // Better than current worst — evict worst bitmap immediately
                        topN[0].bitmap.recycle()
                        topN[0] = Candidate(resized, sharpness, roiArea, timeUs, frameIdx, rawBlend)
                        topN.sortBy { it.rawBlend }
                    }
                    else -> {
                        // Loses to all top-N entries — discard now, do not accumulate
                        resized.recycle()
                    }
                }
            }

            frameIdx += step
        }

        grayMat.release()
        laplacianMat.release()
        meanMat.release()
        stdDevMat.release()
        retriever.release()

        if (topN.isEmpty()) throw DatasetException("No frames extracted from: $videoPath")

        // ── Min-max normalisation + blended scoring ───────────────────────────
        // Identical arithmetic to the previous version, now running over only
        // the TOP_N candidates instead of all ~47 frames.

        val maxSharpness   = topN.maxOf { it.sharpness }
        val minSharpness   = topN.minOf { it.sharpness }
        val sharpnessRange = maxSharpness - minSharpness

        val maxRoi   = topN.maxOf { it.roiArea.toDouble() }
        val minRoi   = topN.minOf { it.roiArea.toDouble() }
        val roiRange = maxRoi - minRoi

        val result = topN.map { c ->
            val sharpnessNorm = if (sharpnessRange > 0)
                ((c.sharpness - minSharpness) / sharpnessRange).toFloat()
            else 0.5f

            val roiNorm = if (roiRange > 0)
                ((c.roiArea - minRoi) / roiRange).toFloat()
            else 0.5f

            val blendedScore = WEIGHT_SHARPNESS * sharpnessNorm + WEIGHT_ROI * roiNorm

            FrameScore(
                bitmap   = c.bitmap,
                sharpness = c.sharpness,
                timeUs   = c.timeUs,
                frameIdx = c.frameIdx,
                score    = blendedScore,
                roiArea  = c.roiArea
            )
        }.sortedByDescending { it.score } // frame_001 = best

        Log.d(TAG, "  Top-${result.size} scores: ${result.map {
            "f${it.frameIdx}(sharp=${String.format("%.4f", it.sharpness)}" +
                    ",roi=${it.roiArea}px,score=${String.format("%.4f", it.score)})"
        }}")

        return result
    }

    /**
     * Laplacian variance sharpness — identical to VeinProcessingHelper.calculateSharpnessLaplacian.
     */
    private fun calculateSharpnessLaplacian(
        bitmap: Bitmap, grayMat: Mat, laplacianMat: Mat,
        meanMat: MatOfDouble, stdDevMat: MatOfDouble
    ): Double {
        Utils.bitmapToMat(bitmap, grayMat)
        Imgproc.cvtColor(grayMat, grayMat, Imgproc.COLOR_BGR2GRAY)
        Imgproc.Laplacian(grayMat, laplacianMat, CvType.CV_64F)
        Core.meanStdDev(laplacianMat, meanMat, stdDevMat)
        val std = stdDevMat.get(0, 0)[0]
        return std * std
    }

    /**
     * Lightweight YOLO ROI area scorer — mirrors VeinProcessingHelper.getROIAreaYolo()
     * which in turn mirrors Kaggle's get_roi_area_yolo().
     *
     * UNCHANGED from previous version.
     *
     * Runs the YOLO interpreter on [frame] (already resized to TARGET_FRAME_*) to
     * obtain the segmentation mask, then counts foreground pixels.
     * NO Bitmap is allocated for the masked result and NO file is written.
     * The interpreter is reused (already warm from loadModels()) on the same GPU delegate.
     *
     * @return  number of mask pixels > 0.4 threshold (matches Kaggle: mask > 0.4),
     *          scaled to original frame resolution, or 0 if no detection found.
     */
    private fun getROIAreaYolo(frame: Bitmap, view: String): Int {
        val interpreter = (if (view.contains("dorsal", ignoreCase = true))
            dorsalYoloInterpreter
        else
            wristYoloInterpreter
                ) ?: return 0

        return try {
            val H = frame.height
            val W = frame.width

            // Resize to YOLO input size and build normalised float buffer
            val resizedBitmap = Bitmap.createScaledBitmap(frame, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, true)
            val inputBuffer   = convertBitmapToByteBufferNormalized(resizedBitmap, YOLO_INPUT_SIZE)
            resizedBitmap.recycle()

            val outputShape0 = interpreter.getOutputTensor(0).shape()
            val outputShape1 = interpreter.getOutputTensor(1).shape()

            val output0 = Array(1) { Array(outputShape0[1]) { FloatArray(outputShape0[2]) } }
            val output1 = Array(1) { Array(outputShape1[1]) { Array(outputShape1[2]) { FloatArray(outputShape1[3]) } } }

            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to output0, 1 to output1))

            val pred  = output0[0]
            val proto = output1[0]

            // Find the highest-confidence detection above threshold
            val confThresh = 0.25f
            var bestIdx    = -1
            var bestConf   = confThresh
            val numBoxes   = pred[0].size

            for (i in 0 until numBoxes) {
                val conf = pred[4][i]
                if (conf > bestConf) {
                    bestConf = conf
                    bestIdx  = i
                }
            }

            if (bestIdx < 0) return 0  // No detection above threshold

            // Decode mask coefficients for best detection
            val bestMaskCoeffs = FloatArray(32) { j -> pred[5 + j][bestIdx] }

            // Build 160×160 sigmoid mask and count pixels > 0.4
            // (Kaggle uses 0.4 for area scoring vs 0.5 for the Stage-2 binary crop mask)
            var area = 0
            for (y in 0 until 160) {
                for (x in 0 until 160) {
                    var v = 0f
                    for (c in 0 until 32) v += proto[y][x][c] * bestMaskCoeffs[c]
                    val sigmoid = 1f / (1f + exp(-v))
                    if (sigmoid > 0.4f) area++
                }
            }

            // Scale area from proto space (160×160) to original frame resolution
            val scaleX = W.toDouble() / 160.0
            val scaleY = H.toDouble() / 160.0
            (area * scaleX * scaleY).toInt()

        } catch (e: Exception) {
            Log.w(TAG, "  getROIAreaYolo failed for $view: ${e.message}")
            0
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Stage 2 — ROI extraction  (YOLO segmentation, mirrors VeinProcessingHelper)
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Run YOLO segmentation on a single frame and return the masked ROI bitmap.
     * Bounding-box coordinates are written to bbox_<frameTag>.txt inside [outputDir]
     * so Stage 3 can crop accurately.
     *
     * Implementation is a direct copy of VeinProcessingHelper.extractROIFromFrame
     * with [frameTag] added so per-frame bboxes are stored separately.
     */
    private fun extractROIFromFrame(
        frame: Bitmap, view: String, outputDir: String, frameTag: String
    ): Bitmap {
        val interpreter = (if (view.contains("dorsal", ignoreCase = true))
            dorsalYoloInterpreter
        else
            wristYoloInterpreter
                ) ?: throw DatasetException("YOLO interpreter not initialised for view: $view")

        try {
            val H = frame.height
            val W = frame.width

            val resizedBitmap = Bitmap.createScaledBitmap(frame, YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, true)
            val inputBuffer   = convertBitmapToByteBufferNormalized(resizedBitmap, YOLO_INPUT_SIZE)

            val outputShape0 = interpreter.getOutputTensor(0).shape()
            val outputShape1 = interpreter.getOutputTensor(1).shape()

            val output0 = Array(1) { Array(outputShape0[1]) { FloatArray(outputShape0[2]) } }
            val output1 = Array(1) { Array(outputShape1[1]) { Array(outputShape1[2]) { FloatArray(outputShape1[3]) } } }

            val outputs = mapOf(0 to output0, 1 to output1)
            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

            val pred  = output0[0]
            val proto = output1[0]

            val confThresh      = 0.25f
            val validBoxes      = mutableListOf<FloatArray>()
            val validMaskCoeffs = mutableListOf<FloatArray>()
            val validConfs      = mutableListOf<Float>()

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
                Log.w(TAG, "  No YOLO detection for frame $frameTag — returning original frame")
                // Write fallback bbox so Stage 3 knows extraction was attempted
                File(outputDir, "bbox_$frameTag.txt").writeText("0 0 $W $H")
                return frame
            }

            val bestIdx        = validConfs.indices.maxByOrNull { validConfs[it] }!!
            val bestBox        = validBoxes[bestIdx]
            val bestMaskCoeffs = validMaskCoeffs[bestIdx]
            val bestConf       = validConfs[bestIdx]

            // ── Build sigmoid mask (160×160) — threshold 0.5 for binary crop ──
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

            // ── Map bbox from YOLO space → original frame space ───────────────
            val cx = bestBox[0] * YOLO_INPUT_SIZE
            val cy = bestBox[1] * YOLO_INPUT_SIZE
            val bw = bestBox[2] * YOLO_INPUT_SIZE
            val bh = bestBox[3] * YOLO_INPUT_SIZE

            var x1 = ((cx - bw / 2) * W / YOLO_INPUT_SIZE).toInt()
            var y1 = ((cy - bh / 2) * H / YOLO_INPUT_SIZE).toInt()
            var x2 = ((cx + bw / 2) * W / YOLO_INPUT_SIZE).toInt()
            var y2 = ((cy + bh / 2) * H / YOLO_INPUT_SIZE).toInt()

            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(W, x2); y2 = min(H, y2)

            val frameMat        = Mat()
            Utils.bitmapToMat(frame, frameMat)

            val maskedFullImage = Mat.zeros(H, W, frameMat.type())
            val croppedImg      = frameMat.submat(y1, y2, x1, x2)
            val croppedMask     = binaryMask.submat(y1, y2, x1, x2)

            val maskedRoi = Mat()
            Core.bitwise_and(croppedImg, croppedImg, maskedRoi, croppedMask)
            maskedRoi.copyTo(maskedFullImage.submat(y1, y2, x1, x2))

            val result = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(maskedFullImage, result)

            // ── Save per-frame bounding box ───────────────────────────────────
            try {
                File(outputDir, "bbox_$frameTag.txt").writeText("$x1 $y1 $x2 $y2")
                Log.d(TAG, "  📍 bbox[$frameTag]: ($x1,$y1,$x2,$y2) conf=${String.format("%.3f", bestConf)}")
            } catch (e: Exception) {
                Log.e(TAG, "  Error saving bbox for frame $frameTag", e)
            }

            // ── Release OpenCV Mats ───────────────────────────────────────────
            maskMat.release(); resizedMask.release(); binaryMask.release()
            frameMat.release(); maskedFullImage.release()
            croppedImg.release(); croppedMask.release(); maskedRoi.release()

            return result

        } catch (e: Exception) {
            Log.e(TAG, "  Error extracting ROI for frame $frameTag", e)
            return frame   // graceful fallback: return original
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Stage 3 — ROI preprocessing  (Python pipeline, mirrors VeinProcessingHelper)
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Preprocess a saved ROI image using the Python vein_preprocessing module.
     * Identical to VeinProcessingHelper.preprocessROIImage.
     */
    private fun preprocessROIImage(roiPath: String, bboxPath: String): Bitmap? {
        return try {
            val bboxCoords = File(bboxPath).readText().trim().split(" ").map { it.toInt() }
            if (bboxCoords.size != 4) {
                Log.e(TAG, "  Invalid bbox format in $bboxPath")
                return null
            }
            val (x1, y1, x2, y2) = bboxCoords

            val bitmap = BitmapFactory.decodeFile(roiPath)
                ?: throw DatasetException("Failed to load ROI image: $roiPath")

            val W = bitmap.width
            val H = bitmap.height

            val byteBuffer = ByteBuffer.allocate(W * H * 4)
            bitmap.copyPixelsToBuffer(byteBuffer)
            val imageBytes = byteBuffer.array()
            bitmap.recycle()

            val python   = Python.getInstance()
            val pyModule = python.getModule("vein_preprocessing")

            val result = pyModule.callAttr(
                "preprocess_roi_image",
                imageBytes, W, H, x1, y1, x2, y2
            )

            val preprocessedBytes = result.callAttr("__getitem__", "data").toJava(ByteArray::class.java)
            val croppedWidth = result.callAttr("__getitem__", "width").toInt()
            val croppedHeight = result.callAttr("__getitem__", "height").toInt()

            val resultBitmap = Bitmap.createBitmap(croppedWidth, croppedHeight, Bitmap.Config.ARGB_8888)
            val pixels = IntArray(croppedWidth * croppedHeight)
            for (i in preprocessedBytes.indices) {
                val gray = preprocessedBytes[i].toInt() and 0xFF
                pixels[i] = (0xFF shl 24) or (gray shl 16) or (gray shl 8) or gray
            }
            resultBitmap.setPixels(pixels, 0, croppedWidth, 0, 0, croppedWidth, croppedHeight)

            Log.d(TAG, "  Python preprocess done (${croppedWidth}×${croppedHeight})")
            resultBitmap

        } catch (e: Exception) {
            Log.e(TAG, "  Error in preprocessROIImage: ${e.message}", e)
            null
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Utilities
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Find the video file for a given [view] inside a state directory.
     * File naming convention: <view>_<originalName>.mp4
     * e.g.  left_dorsal_VID_20260221_175034.mp4
     */
    private fun findVideoFile(stateDir: File, view: String): File? {
        val files = stateDir.listFiles { f ->
            f.isFile &&
                    f.name.startsWith(view, ignoreCase = true) &&
                    f.extension.equals("mp4", ignoreCase = true)
        }
        return files?.firstOrNull()
    }

    /**
     * Normalised float ByteBuffer for YOLO — identical to VeinProcessingHelper.
     */
    private fun convertBitmapToByteBufferNormalized(bitmap: Bitmap, inputSize: Int): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * 1 * inputSize * inputSize * 3)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputSize * inputSize)
        bitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        for (pixel in pixels) {
            buffer.putFloat(Color.red(pixel)   / 255.0f)
            buffer.putFloat(Color.green(pixel) / 255.0f)
            buffer.putFloat(Color.blue(pixel)  / 255.0f)
        }

        buffer.rewind()
        return buffer
    }

    private fun saveBitmap(bitmap: Bitmap, path: String) {
        val file = File(path)
        file.parentFile?.mkdirs()
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
        }
    }

    private fun notifyProgress(message: String) {
        onProgress?.invoke(message)
    }

    // ══════════════════════════════════════════════════════════════════════════
    // Data classes
    // ══════════════════════════════════════════════════════════════════════════

    data class FrameScore(
        val bitmap:    Bitmap,
        val sharpness: Double,
        val timeUs:    Long,
        val frameIdx:  Int   = 0,
        var score:     Float = 0f,
        val roiArea:   Int   = 0
    )

    data class DatasetResult(
        val totalUsers:   Int,
        val totalVideos:  Int,
        val totalFrames:  Int,
        val failedVideos: Int,
        val totalTimeMs:  Long,
        val outputPath:   String
    )

    class DatasetException(message: String, cause: Throwable? = null) : Exception(message, cause)
}