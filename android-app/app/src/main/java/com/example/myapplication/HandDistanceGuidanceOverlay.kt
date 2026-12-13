package com.example.myapplication

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.util.Log
import android.view.View
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.objects.DetectedObject
import kotlin.math.max
import kotlin.math.min

class HandDistanceGuidanceOverlay @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    interface DistanceStatusListener {
        fun onDistanceStatusChanged(isOptimal: Boolean, estimatedDistance: Float)
    }

    private var distanceStatusListener: DistanceStatusListener? = null

    fun setDistanceStatusListener(listener: DistanceStatusListener) {
        this.distanceStatusListener = listener
    }

    companion object {
        private const val TAG = "HandDistanceGuidance"

        // Distance ranges in cm for different body parts
        private const val DORSAL_MIN_DISTANCE = 8.5f
        private const val DORSAL_MAX_DISTANCE = 10f
        private const val WRIST_MIN_DISTANCE = 4.0f
        private const val WRIST_MAX_DISTANCE = 4.5f

        // Calibration constants for distance calculation (based on IR camera characteristics)
        private const val IR_CAMERA_FOCAL_LENGTH = 600f // pixels (adjusted for better accuracy)

        // Maximum hand width that can be detected (camera/ML Kit limitation)
        private const val MAX_DETECTABLE_WIDTH = 640f // pixels

        // Average hand widths in real world (cm)
        private const val DORSAL_REAL_WIDTH = 8.0f // cm (adjusted for better accuracy)
        private const val WRIST_REAL_WIDTH = 5.5f // cm (adjusted for better accuracy)

        // Tolerance for "optimal" distance
        private const val DISTANCE_TOLERANCE = 0.15f // 15% tolerance
    }

    private val handBoxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }

    private val guidanceTextPaint = Paint().apply {
        textSize = 56f
        isAntiAlias = true
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
    }

    private val backgroundPaint = Paint().apply {
        color = Color.BLACK
        alpha = 160
    }

    private val targetBoxPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
        pathEffect = DashPathEffect(floatArrayOf(20f, 20f), 0f)
    }

    private val referenceOutlinePaint = Paint().apply {
        color = Color.parseColor("#00FF00")
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
        pathEffect = DashPathEffect(floatArrayOf(25f, 15f), 0f)
        alpha = 200
    }

    // Border frame drawables
    private var leftDorsalFrameBitmap: Bitmap? = null
    private var rightDorsalFrameBitmap: Bitmap? = null
    private var leftWristFrameBitmap: Bitmap? = null
    private var rightWristFrameBitmap: Bitmap? = null
    private val framePaint = Paint().apply {
        isAntiAlias = true
        isFilterBitmap = true
    }

    private var detectedObjects: List<DetectedObject> = emptyList()
    private var imageWidth = 0
    private var imageHeight = 0
    private var scaleFactor = 1f
    private var postScaleWidthOffset = 0f
    private var postScaleHeightOffset = 0f
    private var bodyPart: String = ""
    private var currentGuidanceText = ""
    private var guidanceColor = Color.GREEN
    private var isCurrentDistanceOptimal = false
    private var currentEstimatedDistance = 0f

    init {
        loadFrameBitmaps()
    }

    private fun loadFrameBitmaps() {
        try {
            val leftDorsalDrawable = ContextCompat.getDrawable(context, R.drawable.left_dorsal)
            val rightDorsalDrawable = ContextCompat.getDrawable(context, R.drawable.right_dorsal)
            val leftWristDrawable = ContextCompat.getDrawable(context, R.drawable.left_wrist)
            val rightWristDrawable = ContextCompat.getDrawable(context, R.drawable.right_wrist)

            leftDorsalDrawable?.let {
                leftDorsalFrameBitmap = Bitmap.createBitmap(
                    it.intrinsicWidth,
                    it.intrinsicHeight,
                    Bitmap.Config.ARGB_8888
                )
                val canvas = Canvas(leftDorsalFrameBitmap!!)
                it.setBounds(0, 0, canvas.width, canvas.height)
                it.draw(canvas)
            }

            rightDorsalDrawable?.let {
                rightDorsalFrameBitmap = Bitmap.createBitmap(
                    it.intrinsicWidth,
                    it.intrinsicHeight,
                    Bitmap.Config.ARGB_8888
                )
                val canvas = Canvas(rightDorsalFrameBitmap!!)
                it.setBounds(0, 0, canvas.width, canvas.height)
                it.draw(canvas)
            }

            leftWristDrawable?.let {
                leftWristFrameBitmap = Bitmap.createBitmap(
                    it.intrinsicWidth,
                    it.intrinsicHeight,
                    Bitmap.Config.ARGB_8888
                )
                val canvas = Canvas(leftWristFrameBitmap!!)
                it.setBounds(0, 0, canvas.width, canvas.height)
                it.draw(canvas)
            }

            rightWristDrawable?.let {
                rightWristFrameBitmap = Bitmap.createBitmap(
                    it.intrinsicWidth,
                    it.intrinsicHeight,
                    Bitmap.Config.ARGB_8888
                )
                val canvas = Canvas(rightWristFrameBitmap!!)
                it.setBounds(0, 0, canvas.width, canvas.height)
                it.draw(canvas)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error loading border frame images: ${e.message}")
        }
    }

    fun updateDetectedObjects(
        objects: List<DetectedObject>,
        imageWidth: Int,
        imageHeight: Int,
        bodyPart: String
    ) {
        this.detectedObjects = objects
        this.imageWidth = imageWidth
        this.imageHeight = imageHeight
        this.bodyPart = bodyPart
        calculateTransformation()
        analyzeDistance()
        invalidate()
    }

    private fun calculateTransformation() {
        if (width == 0 || height == 0 || imageWidth == 0 || imageHeight == 0) {
            return
        }

        val scaleX = width.toFloat() / imageWidth.toFloat()
        val scaleY = height.toFloat() / imageHeight.toFloat()
        scaleFactor = minOf(scaleX, scaleY)

        postScaleWidthOffset = (width - imageWidth * scaleFactor) / 2f
        postScaleHeightOffset = (height - imageHeight * scaleFactor) / 2f
    }

    private fun analyzeDistance() {
        // Check if objects are detected - required for both wrist and dorsal
        if (detectedObjects.isEmpty()) {
            val instructionText = when (bodyPart.lowercase()) {
                "wrist" -> "Show wrist/forearm area"
                "dorsal" -> "Show closed fist"
                else -> "Show hand in view"
            }
            currentGuidanceText = "${bodyPart.uppercase()} NOT DETECTED\n$instructionText"
            guidanceColor = Color.YELLOW
            isCurrentDistanceOptimal = false
            currentEstimatedDistance = 0f
            distanceStatusListener?.onDistanceStatusChanged(false, 0f)
            return
        }

        val largestObject = detectedObjects.firstOrNull() ?: return

        val boundingBox = largestObject.boundingBox
        val boxWidth = boundingBox.width().toFloat()

        Log.d(TAG, "Detected object - Width: $boxWidth, Body part: $bodyPart")
        val handWidth = boxWidth
        val isAtMaxWidth = handWidth >= MAX_DETECTABLE_WIDTH

        val (realWorldWidth, minDistance, maxDistance) = when (bodyPart.lowercase()) {
            "dorsal" -> Triple(DORSAL_REAL_WIDTH, DORSAL_MIN_DISTANCE, DORSAL_MAX_DISTANCE)
            "wrist" -> Triple(WRIST_REAL_WIDTH, WRIST_MIN_DISTANCE, WRIST_MAX_DISTANCE)
            else -> Triple(DORSAL_REAL_WIDTH, DORSAL_MIN_DISTANCE, DORSAL_MAX_DISTANCE)
        }

        currentEstimatedDistance = (realWorldWidth * IR_CAMERA_FOCAL_LENGTH) / handWidth

        Log.d(TAG, "Hand width: ${handWidth}px, Real width: ${realWorldWidth}cm, Estimated distance: ${currentEstimatedDistance}cm, Body part: $bodyPart")
        Log.d(TAG, "Bounding box: ${largestObject.boundingBox}, Image size: ${imageWidth}x${imageHeight}, At max width: $isAtMaxWidth")

        isCurrentDistanceOptimal = currentEstimatedDistance >= minDistance && currentEstimatedDistance <= maxDistance

        when {
            isAtMaxWidth && currentEstimatedDistance < minDistance -> {
                currentGuidanceText = "${bodyPart.uppercase()} DETECTED\nMove hand further away"
                guidanceColor = Color.RED
                handBoxPaint.color = Color.RED
                isCurrentDistanceOptimal = false
            }
            currentEstimatedDistance < minDistance -> {
                currentGuidanceText = "${bodyPart.uppercase()} DETECTED\nMove hand further away"
                guidanceColor = Color.RED
                handBoxPaint.color = Color.RED
                isCurrentDistanceOptimal = false
            }
            currentEstimatedDistance > maxDistance -> {
                currentGuidanceText = "${bodyPart.uppercase()} DETECTED\nMove hand closer"
                guidanceColor = Color.YELLOW
                handBoxPaint.color = Color.YELLOW
                isCurrentDistanceOptimal = false
            }
            else -> {
                currentGuidanceText = "${bodyPart.uppercase()} DETECTED\nDistance OK - Ready to record!"
                guidanceColor = Color.GREEN
                handBoxPaint.color = Color.GREEN
                isCurrentDistanceOptimal = true
            }
        }

        distanceStatusListener?.onDistanceStatusChanged(isCurrentDistanceOptimal, currentEstimatedDistance)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val textLines = currentGuidanceText.split("\n")
        val textX = width / 2f
        val startY = 180f
        val lineHeight = 50f

        var maxWidth = 0f
        val textBounds = Rect()
        guidanceTextPaint.textSize = 42f

        for (line in textLines) {
            guidanceTextPaint.getTextBounds(line, 0, line.length, textBounds)
            maxWidth = maxOf(maxWidth, textBounds.width().toFloat())
        }

        val backgroundHeight = textLines.size * lineHeight + 40f
        canvas.drawRect(
            textX - maxWidth / 2f - 30f,
            startY - lineHeight - 20f,
            textX + maxWidth / 2f + 30f,
            startY + backgroundHeight - lineHeight - 20f,
            backgroundPaint
        )

        guidanceTextPaint.color = guidanceColor
        for (i in textLines.indices) {
            val lineY = startY + (i * lineHeight)
            canvas.drawText(textLines[i], textX, lineY, guidanceTextPaint)
        }

        drawBorderFrame(canvas)
    }

    private fun drawBorderFrame(canvas: Canvas) {
        val frameBitmap = when (bodyPart.lowercase()) {
            "left_dorsal" -> leftDorsalFrameBitmap
            "right_dorsal" -> rightDorsalFrameBitmap
            "left_wrist" -> leftWristFrameBitmap
            "right_wrist" -> rightWristFrameBitmap
            else -> leftDorsalFrameBitmap
        } ?: return

        val (realWorldWidth, minDistance, maxDistance) = when {
            bodyPart.lowercase().contains("wrist") -> Triple(WRIST_REAL_WIDTH, WRIST_MIN_DISTANCE, WRIST_MAX_DISTANCE)
            bodyPart.lowercase().contains("dorsal") -> Triple(DORSAL_REAL_WIDTH, DORSAL_MIN_DISTANCE, DORSAL_MAX_DISTANCE)
            else -> Triple(DORSAL_REAL_WIDTH, DORSAL_MIN_DISTANCE, DORSAL_MAX_DISTANCE)
        }

        val optimalDistance = (minDistance + maxDistance) / 2f
        val expectedWidth = (realWorldWidth * IR_CAMERA_FOCAL_LENGTH) / optimalDistance * scaleFactor

        val frameAspectRatio = frameBitmap.width.toFloat() / frameBitmap.height.toFloat()
        val frameWidth: Float
        val frameHeight: Float

        if (bodyPart.lowercase().contains("wrist")) {
            frameHeight = expectedWidth * 1.26f
            frameWidth = frameHeight * frameAspectRatio
        } else {
            frameWidth = expectedWidth * 1.65f
            frameHeight = frameWidth / frameAspectRatio
        }

        val centerX = width / 2f
        val centerY = if (bodyPart.lowercase().contains("wrist")) {
            height * 0.50f
        } else {
            height * 0.47f
        }

        val destRect = RectF(
            centerX - frameWidth / 2f,
            centerY - frameHeight / 2f,
            centerX + frameWidth / 2f,
            centerY + frameHeight / 2f
        )

        canvas.drawBitmap(frameBitmap, null, destRect, framePaint)
    }

    private fun drawMirroredFrame(canvas: Canvas, frameBitmap: Bitmap, centerX: Float, centerY: Float, frameWidth: Float, frameHeight: Float) {
        // Unused
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        calculateTransformation()
    }
}
