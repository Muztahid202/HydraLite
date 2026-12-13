package com.example.myapplication

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import com.google.mlkit.vision.face.Face
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class FaceDetectionOverlay @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val guideBoxPaint = Paint().apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
        pathEffect = DashPathEffect(floatArrayOf(20f, 10f), 0f)
    }

    private val facePaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }

    private val guidanceTextPaint = Paint().apply {
        color = Color.WHITE
        textSize = 64f
        isAntiAlias = true
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
        setShadowLayer(4f, 2f, 2f, Color.BLACK)
    }

    private val statusTextPaint = Paint().apply {
        color = Color.GREEN
        textSize = 48f
        isAntiAlias = true
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
        setShadowLayer(4f, 2f, 2f, Color.BLACK)
    }

    private var faces: List<Face> = emptyList()
    private var imageWidth = 0
    private var imageHeight = 0
    private var scaleFactor = 1f
    private var postScaleWidthOffset = 0f
    private var postScaleHeightOffset = 0f

    private var guideBoxRect = RectF()
    private val guideBoxSizeRatio = 0.75f

    enum class FacePositionStatus {
        NO_FACE_DETECTED,
        TOO_FAR,
        TOO_CLOSE,
        PERFECT,
        MULTIPLE_FACES
    }

    private var currentStatus = FacePositionStatus.NO_FACE_DETECTED
    private var isReadyToRecord = false

    private var displayStatus = FacePositionStatus.NO_FACE_DETECTED
    private var lastDisplayStatusUpdateTime = 0L
    private val DISPLAY_STATUS_UPDATE_INTERVAL_MS = 4500L

    private var candidateStatus = FacePositionStatus.NO_FACE_DETECTED
    private var statusStabilityCounter = 0
    private val REQUIRED_STABLE_FRAMES_ENTER_PERFECT = 3
    private val REQUIRED_STABLE_FRAMES_EXIT_PERFECT = 10

    interface FacePositionStatusListener {
        fun onFacePositionStatusChanged(status: FacePositionStatus, isReadyToRecord: Boolean)
    }

    private var statusListener: FacePositionStatusListener? = null

    fun setFacePositionStatusListener(listener: FacePositionStatusListener) {
        statusListener = listener
    }

    fun updateFaces(
        detectedFaces: List<Face>,
        imageWidth: Int,
        imageHeight: Int
    ) {
        this.faces = detectedFaces
        this.imageWidth = imageWidth
        this.imageHeight = imageHeight
        calculateTransformation()
        analyzeFacePosition()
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

    private fun calculateGuideBox() {
        if (width == 0 || height == 0) return

        val centerX = width / 2f
        val centerY = height / 2f
        val boxSize = min(width, height) * guideBoxSizeRatio

        guideBoxRect.set(
            centerX - boxSize / 2f,
            centerY - boxSize / 2f,
            centerX + boxSize / 2f,
            centerY + boxSize / 2f
        )
    }

    private fun analyzeFacePosition() {
        val previousStatus = currentStatus
        val previousReadyState = isReadyToRecord

        val rawStatus = when {
            faces.isEmpty() -> FacePositionStatus.NO_FACE_DETECTED
            faces.size > 1 -> FacePositionStatus.MULTIPLE_FACES
            else -> {
                val face = faces.first()
                val faceRect = transformFaceToViewCoordinates(face)
                evaluateFacePosition(faceRect)
            }
        }

        val requiredFrames = if (currentStatus == FacePositionStatus.PERFECT && rawStatus != FacePositionStatus.PERFECT) {
            REQUIRED_STABLE_FRAMES_EXIT_PERFECT
        } else {
            REQUIRED_STABLE_FRAMES_ENTER_PERFECT
        }

        if (rawStatus == candidateStatus) {
            statusStabilityCounter++
            if (statusStabilityCounter >= requiredFrames) {
                currentStatus = rawStatus
                isReadyToRecord = (currentStatus == FacePositionStatus.PERFECT)
            }
        } else {
            candidateStatus = rawStatus
            statusStabilityCounter = 1
        }

        if (currentStatus != previousStatus || isReadyToRecord != previousReadyState) {
            statusListener?.onFacePositionStatusChanged(currentStatus, isReadyToRecord)
        } else if (currentStatus == FacePositionStatus.PERFECT && isReadyToRecord) {
            statusListener?.onFacePositionStatusChanged(currentStatus, isReadyToRecord)
        }

        val currentTime = System.currentTimeMillis()
        if (currentStatus != displayStatus) {
            val timeSinceLastUpdate = currentTime - lastDisplayStatusUpdateTime
            if (timeSinceLastUpdate >= DISPLAY_STATUS_UPDATE_INTERVAL_MS || lastDisplayStatusUpdateTime == 0L) {
                displayStatus = currentStatus
                lastDisplayStatusUpdateTime = currentTime
                invalidate()
            }
        } else if (currentStatus == FacePositionStatus.PERFECT) {
            displayStatus = currentStatus
            lastDisplayStatusUpdateTime = currentTime
            invalidate()
        }
    }

    private fun transformFaceToViewCoordinates(face: Face): RectF {
        val boundingBox = face.boundingBox

        val left = boundingBox.left * scaleFactor + postScaleWidthOffset
        val top = boundingBox.top * scaleFactor + postScaleHeightOffset
        val right = boundingBox.right * scaleFactor + postScaleWidthOffset
        val bottom = boundingBox.bottom * scaleFactor + postScaleHeightOffset

        return RectF(left, top, right, bottom)
    }

    private fun evaluateFacePosition(faceRect: RectF): FacePositionStatus {
        if (guideBoxRect.isEmpty) return FacePositionStatus.NO_FACE_DETECTED

        val faceWidth = faceRect.width()
        val faceHeight = faceRect.height()
        val guideWidth = guideBoxRect.width()
        val guideHeight = guideBoxRect.height()

        val faceCenterX = faceRect.centerX()
        val faceCenterY = faceRect.centerY()
        val guideCenterX = guideBoxRect.centerX()
        val guideCenterY = guideBoxRect.centerY()

        val horizontalOffset = abs(faceCenterX - guideCenterX)
        val maxHorizontalOffset = guideWidth * 0.35f

        val verticalOffset = abs(faceCenterY - guideCenterY)
        val maxVerticalOffset = guideHeight * 0.35f

        val isReasonablyCentered = horizontalOffset <= maxHorizontalOffset && verticalOffset <= maxVerticalOffset

        val faceAreaRatio = (faceWidth * faceHeight) / (guideWidth * guideHeight)
        val avgFaceSize = (faceWidth + faceHeight) / 2f
        val avgGuideSize = (guideWidth + guideHeight) / 2f
        val sizeRatio = avgFaceSize / avgGuideSize

        return when {
            !isReasonablyCentered -> {
                if (sizeRatio < 0.3f) FacePositionStatus.TOO_FAR
                else FacePositionStatus.TOO_FAR
            }
            sizeRatio < 0.3f -> FacePositionStatus.TOO_FAR
            sizeRatio > 1.1f -> FacePositionStatus.TOO_CLOSE
            sizeRatio >= 0.45f && sizeRatio <= 0.9f -> {
                val overlapArea = calculateOverlapArea(faceRect, guideBoxRect)
                val faceArea = faceWidth * faceHeight
                val overlapRatio = if (faceArea > 0) overlapArea / faceArea else 0f

                if (overlapRatio >= 0.4f) FacePositionStatus.PERFECT
                else if (sizeRatio < 0.6f) FacePositionStatus.TOO_FAR
                else FacePositionStatus.TOO_CLOSE
            }
            else -> {
                if (sizeRatio < 0.7f) FacePositionStatus.TOO_FAR
                else FacePositionStatus.TOO_CLOSE
            }
        }
    }

    private fun calculateOverlapArea(rect1: RectF, rect2: RectF): Float {
        val left = max(rect1.left, rect2.left)
        val top = max(rect1.top, rect2.top)
        val right = min(rect1.right, rect2.right)
        val bottom = min(rect1.bottom, rect2.bottom)

        return if (left < right && top < bottom) {
            (right - left) * (bottom - top)
        } else {
            0f
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        drawGuideBox(canvas)
        drawGuidanceText(canvas)
    }

    private fun drawGuideBox(canvas: Canvas) {
        if (!guideBoxRect.isEmpty) {
            guideBoxPaint.color = when (currentStatus) {
                FacePositionStatus.PERFECT -> Color.GREEN
                FacePositionStatus.TOO_CLOSE, FacePositionStatus.TOO_FAR -> Color.YELLOW
                FacePositionStatus.MULTIPLE_FACES -> Color.RED
                FacePositionStatus.NO_FACE_DETECTED -> Color.WHITE
            }

            canvas.drawRect(guideBoxRect, guideBoxPaint)
            drawCornerIndicators(canvas)
        }
    }

    private fun drawCornerIndicators(canvas: Canvas) {
        val cornerLength = 50f
        val cornerPaint = Paint().apply {
            color = guideBoxPaint.color
            style = Paint.Style.STROKE
            strokeWidth = 8f
            isAntiAlias = true
        }

        canvas.drawLine(guideBoxRect.left, guideBoxRect.top, guideBoxRect.left + cornerLength, guideBoxRect.top, cornerPaint)
        canvas.drawLine(guideBoxRect.left, guideBoxRect.top, guideBoxRect.left, guideBoxRect.top + cornerLength, cornerPaint)

        canvas.drawLine(guideBoxRect.right, guideBoxRect.top, guideBoxRect.right - cornerLength, guideBoxRect.top, cornerPaint)
        canvas.drawLine(guideBoxRect.right, guideBoxRect.top, guideBoxRect.right, guideBoxRect.top + cornerLength, cornerPaint)

        canvas.drawLine(guideBoxRect.left, guideBoxRect.bottom, guideBoxRect.left + cornerLength, guideBoxRect.bottom, cornerPaint)
        canvas.drawLine(guideBoxRect.left, guideBoxRect.bottom, guideBoxRect.left, guideBoxRect.bottom - cornerLength, cornerPaint)

        canvas.drawLine(guideBoxRect.right, guideBoxRect.bottom, guideBoxRect.right - cornerLength, guideBoxRect.bottom, cornerPaint)
        canvas.drawLine(guideBoxRect.right, guideBoxRect.bottom, guideBoxRect.right, guideBoxRect.bottom - cornerLength, cornerPaint)
    }

    private fun drawGuidanceText(canvas: Canvas) {
        val centerX = width / 2f
        val textY = guideBoxRect.bottom + 120f

        val (guidanceText, textColor) = when (currentStatus) {
            FacePositionStatus.NO_FACE_DETECTED -> Pair("Position your face in the box", Color.WHITE)
            FacePositionStatus.TOO_FAR -> Pair("Come closer", Color.YELLOW)
            FacePositionStatus.TOO_CLOSE -> Pair("Move back", Color.YELLOW)
            FacePositionStatus.PERFECT -> Pair("Perfect! Ready to record", Color.GREEN)
            FacePositionStatus.MULTIPLE_FACES -> Pair("Only one person at a time", Color.RED)
        }

        guidanceTextPaint.color = textColor
        canvas.drawText(guidanceText, centerX, textY, guidanceTextPaint)

        if (currentStatus == FacePositionStatus.PERFECT) {
            statusTextPaint.color = Color.GREEN
            canvas.drawText("✓ READY", centerX, guideBoxRect.top - 50f, statusTextPaint)
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        calculateTransformation()
        calculateGuideBox()
    }
}
