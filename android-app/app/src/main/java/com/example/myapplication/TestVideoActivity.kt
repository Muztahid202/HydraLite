package com.example.myapplication

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.cardview.widget.CardView
import com.google.android.material.button.MaterialButton
import java.io.File
import java.io.FileOutputStream

class TestVideoActivity : AppCompatActivity() {
    private lateinit var sessionId: String
    private var currentUploadBodyPart: String = ""
    
    // Video upload launcher
    private val uploadLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == RESULT_OK) {
            val uri = result.data?.data
            uri?.let {
                handleVideoUpload(it, currentUploadBodyPart)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_test_video)

        // Get session data
        sessionId = intent.getStringExtra("sessionId") ?: "default_session"

        setupUI()
        setupButtons()
        updateTestStatus()
    }

    override fun onResume() {
        super.onResume()
        updateTestStatus()
    }

    private fun setupUI() {
        // Set title for the activity
        supportActionBar?.title = "Test Video Recording"
        supportActionBar?.subtitle = "Session: $sessionId"
    }

    private fun setupButtons() {
        // Setup record button click listeners
        findViewById<MaterialButton>(R.id.leftDorsalRecordButton).setOnClickListener {
            startVideoRecording("left_dorsal")
        }
        
        findViewById<MaterialButton>(R.id.leftWristRecordButton).setOnClickListener {
            startVideoRecording("left_wrist")
        }
        
        findViewById<MaterialButton>(R.id.rightDorsalRecordButton).setOnClickListener {
            startVideoRecording("right_dorsal")
        }
        
        findViewById<MaterialButton>(R.id.rightWristRecordButton).setOnClickListener {
            startVideoRecording("right_wrist")
        }
        
        // Setup upload button click listeners
        findViewById<MaterialButton>(R.id.leftDorsalUploadButton).setOnClickListener {
            currentUploadBodyPart = "left_dorsal"
            openVideoSelector()
        }
        
        findViewById<MaterialButton>(R.id.leftWristUploadButton).setOnClickListener {
            currentUploadBodyPart = "left_wrist"
            openVideoSelector()
        }
        
        findViewById<MaterialButton>(R.id.rightDorsalUploadButton).setOnClickListener {
            currentUploadBodyPart = "right_dorsal"
            openVideoSelector()
        }
        
        findViewById<MaterialButton>(R.id.rightWristUploadButton).setOnClickListener {
            currentUploadBodyPart = "right_wrist"
            openVideoSelector()
        }
        
        // Setup card clicks for video recording (alternative way to start recording)
        findViewById<CardView>(R.id.leftDorsalCard).setOnClickListener {
            startVideoRecording("left_dorsal")
        }
        
        findViewById<CardView>(R.id.leftWristCard).setOnClickListener {
            startVideoRecording("left_wrist")
        }
        
        findViewById<CardView>(R.id.rightDorsalCard).setOnClickListener {
            startVideoRecording("right_dorsal")
        }
        
        findViewById<CardView>(R.id.rightWristCard).setOnClickListener {
            startVideoRecording("right_wrist")
        }
        
        findViewById<MaterialButton>(R.id.analyzeButton).setOnClickListener {
            if (hasAllTestVideos()) {
                startHydrationPrediction()
            } else {
                Toast.makeText(
                    this,
                    "Please record or upload all 4 videos before predicting.",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
        
        // Setup delete button listeners
        setupVideoDeleteListeners()
    }
    
    private fun setupVideoPreviewListeners() {
        // Video preview click listeners disabled
    }
    
    private fun startVideoRecording(bodyPart: String) {
        // Go directly to camera recording for test videos
        val intent = Intent(this, VideoRecorderActivity::class.java)
        intent.putExtra("name", "User")
        intent.putExtra("userId", sessionId)
        intent.putExtra("part", convertBodyPartToDisplayName(bodyPart))
        intent.putExtra("videoType", "test")
        intent.putExtra("guidedMode", true)
        intent.putExtra("isAutoFlow", true)
        startActivity(intent)
    }
    
    private fun convertBodyPartToDisplayName(bodyPart: String): String {
        return when (bodyPart) {
            "left_dorsal" -> "Left Dorsal"
            "right_dorsal" -> "Right Dorsal"
            "left_wrist" -> "Left Wrist"
            "right_wrist" -> "Right Wrist"
            else -> bodyPart
        }
    }
    
    private fun updateTestStatus() {
        // Update individual status indicators
        updateBodyPartStatus("left_dorsal", R.id.leftDorsalStatus, R.id.leftDorsalCard, R.id.leftDorsalIcon)
        updateBodyPartStatus("right_dorsal", R.id.rightDorsalStatus, R.id.rightDorsalCard, R.id.rightDorsalIcon)
        updateBodyPartStatus("left_wrist", R.id.leftWristStatus, R.id.leftWristCard, R.id.leftWristIcon)
        updateBodyPartStatus("right_wrist", R.id.rightWristStatus, R.id.rightWristCard, R.id.rightWristIcon)
        
        val analyzeButton = findViewById<MaterialButton>(R.id.analyzeButton)

        val allVideosReady = hasAllTestVideos()
        if (allVideosReady) {
            analyzeButton.isEnabled = true
            analyzeButton.alpha = 1.0f
        } else {
            analyzeButton.isEnabled = false
            analyzeButton.alpha = 0.6f
        }
    }
    
    private fun updateBodyPartStatus(bodyPart: String, statusTextId: Int, cardId: Int, iconId: Int) {
        val statusText = findViewById<TextView>(statusTextId)
        val card = findViewById<CardView>(cardId)
        val icon = findViewById<ImageView>(iconId)
        
        if (hasVideoForBodyPart(bodyPart)) {
            statusText.text = "Recorded ✓"
            statusText.setTextColor(getColor(R.color.success_color))
            card.setCardBackgroundColor(getColor(R.color.hydrated_green_light))
            icon.setColorFilter(getColor(R.color.success_color))
            
            // Show video preview
            showVideoPreviewInCard(bodyPart)
        } else {
            statusText.text = "Not recorded"
            statusText.setTextColor(getColor(R.color.text_secondary))
            card.setCardBackgroundColor(getColor(R.color.background_card))
            icon.setColorFilter(getColor(R.color.text_secondary))
            
            // Hide video preview
            hideVideoPreviewInCard(bodyPart)
        }
    }
    
    private fun resetVideoPreview(videoView: VideoView) {
        try {
            videoView.stopPlayback()
        } catch (_: Exception) {
            // Ignore if nothing was playing.
        }
        videoView.setOnPreparedListener(null)
        videoView.setOnErrorListener(null)
        videoView.setMediaController(null)
        videoView.setVideoURI(null)
    }

    private fun showVideoPreviewInCard(bodyPart: String) {
        val (previewContainerId, videoViewId) = getPreviewViewIds(bodyPart)

        val previewContainer = findViewById<FrameLayout>(previewContainerId)
        val videoView = findViewById<VideoView>(videoViewId)
        val deleteIcon = getDeleteIconForBodyPart(bodyPart)

        resetVideoPreview(videoView)

        val videoFile = getVideoFileForBodyPart(bodyPart)
        if (videoFile != null && videoFile.exists()) {
            previewContainer.isClickable = true
            previewContainer.setOnClickListener { /* consume tap; preview only */ }

            videoView.setOnErrorListener { _, _, _ -> true }

            videoView.setOnPreparedListener { mediaPlayer ->
                mediaPlayer.setVolume(0f, 0f)
                videoView.seekTo(1)
            }

            videoView.setVideoURI(Uri.fromFile(videoFile))

            previewContainer.visibility = View.VISIBLE
            deleteIcon.visibility = View.VISIBLE
        }
    }

    private fun hideVideoPreviewInCard(bodyPart: String) {
        val (previewContainerId, videoViewId) = getPreviewViewIds(bodyPart)
        val previewContainer = findViewById<FrameLayout>(previewContainerId)
        val videoView = findViewById<VideoView>(videoViewId)

        resetVideoPreview(videoView)
        previewContainer.setOnClickListener(null)
        previewContainer.visibility = View.GONE
    }

    private fun getPreviewViewIds(bodyPart: String): Pair<Int, Int> {
        return when (bodyPart) {
            "left_dorsal" -> Pair(
                R.id.leftDorsalVideoPreviewContainer,
                R.id.leftDorsalVideoPreview
            )
            "left_wrist" -> Pair(
                R.id.leftWristVideoPreviewContainer,
                R.id.leftWristVideoPreview
            )
            "right_dorsal" -> Pair(
                R.id.rightDorsalVideoPreviewContainer,
                R.id.rightDorsalVideoPreview
            )
            "right_wrist" -> Pair(
                R.id.rightWristVideoPreviewContainer,
                R.id.rightWristVideoPreview
            )
            else -> Pair(0, 0)
        }
    }
    
    private fun getVideoFileForBodyPart(bodyPart: String): File? {
        val testDir = File(getExternalFilesDir(null), "vein_detection/session_$sessionId/videos/test")
        
        if (!testDir.exists()) return null

        val bodyPartDir = when (bodyPart) {
            "left_dorsal" -> File(testDir, "Left/Dorsal")
            "left_wrist" -> File(testDir, "Left/Wrist")
            "right_dorsal" -> File(testDir, "Right/Dorsal")
            "right_wrist" -> File(testDir, "Right/Wrist")
            else -> return null
        }
        
        return bodyPartDir.listFiles()?.firstOrNull { 
            it.isFile && it.name.endsWith(".mp4") 
        }
    }
    
    private fun hasVideoForBodyPart(bodyPart: String): Boolean {
        val testDir = File(getExternalFilesDir(null), "vein_detection/session_$sessionId/videos/test")
        
        if (!testDir.exists()) return false

        val bodyPartDir = when (bodyPart) {
            "left_dorsal" -> File(testDir, "Left/Dorsal")
            "left_wrist" -> File(testDir, "Left/Wrist")
            "right_dorsal" -> File(testDir, "Right/Dorsal")
            "right_wrist" -> File(testDir, "Right/Wrist")
            else -> return false
        }
        
        return bodyPartDir.exists() && bodyPartDir.listFiles()?.any { 
            it.isFile && it.name.endsWith(".mp4") 
        } == true
    }

    private fun hasAllTestVideos(): Boolean {
        return hasVideoForBodyPart("left_dorsal") &&
            hasVideoForBodyPart("right_dorsal") &&
            hasVideoForBodyPart("left_wrist") &&
            hasVideoForBodyPart("right_wrist")
    }
    
    private fun openVideoSelector() {
        // Show a chooser similar to popular apps: Gallery + Files sources.
        val galleryIntent = Intent(Intent.ACTION_PICK).apply {
            type = "video/*"
        }
        val filesIntent = Intent(Intent.ACTION_GET_CONTENT).apply {
            type = "video/*"
            addCategory(Intent.CATEGORY_OPENABLE)
        }

        val chooserIntent = Intent.createChooser(filesIntent, "Select video from")
        chooserIntent.putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(galleryIntent))
        uploadLauncher.launch(chooserIntent)
    }
    
    private fun handleVideoUpload(uri: Uri, bodyPart: String) {
        try {
            val inputStream = contentResolver.openInputStream(uri)
            val fileName = "test_video_${System.currentTimeMillis()}.mp4"
            
            val testDir = File(getExternalFilesDir(null), "vein_detection/session_$sessionId/videos/test")
            val bodyPartDir = when (bodyPart) {
                "left_dorsal" -> File(testDir, "Left/Dorsal")
                "left_wrist" -> File(testDir, "Left/Wrist")
                "right_dorsal" -> File(testDir, "Right/Dorsal")
                "right_wrist" -> File(testDir, "Right/Wrist")
                else -> return
            }
            
            if (!bodyPartDir.exists()) {
                bodyPartDir.mkdirs()
            }
            
            // Clear existing videos in this body part directory
            bodyPartDir.listFiles { file -> file.extension == "mp4" }?.forEach { it.delete() }
            
            val outputFile = File(bodyPartDir, fileName)
            val outputStream = FileOutputStream(outputFile)
            
            inputStream?.use { input ->
                outputStream.use { output ->
                    input.copyTo(output)
                }
            }
            
            Toast.makeText(this, "Test video uploaded successfully!", Toast.LENGTH_SHORT).show()
            updateTestStatus()
            
        } catch (e: Exception) {
            Toast.makeText(this, "Failed to upload video: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }
    
    private fun showVideoPreview(videoFile: File, bodyPart: String) {
        // Launch video preview activity
        val intent = Intent(this, VideoPreviewActivity::class.java)
        intent.putExtra("videoPath", videoFile.absolutePath)
        intent.putExtra("title", "${convertBodyPartToDisplayName(bodyPart)} Test Video")
        startActivity(intent)
    }
    
    private fun startHydrationPrediction() {
        // Launch prediction loading activity with session data
        val intent = Intent(this, PredictionLoadingActivity::class.java)
        intent.putExtra("sessionId", sessionId)
        startActivity(intent)
    }
    
    private fun setupVideoDeleteListeners() {
        findViewById<ImageView>(R.id.leftDorsalDeleteIcon).setOnClickListener {
            deleteVideo("left_dorsal")
        }
        
        findViewById<ImageView>(R.id.leftWristDeleteIcon).setOnClickListener {
            deleteVideo("left_wrist")
        }
        
        findViewById<ImageView>(R.id.rightDorsalDeleteIcon).setOnClickListener {
            deleteVideo("right_dorsal")
        }
        
        findViewById<ImageView>(R.id.rightWristDeleteIcon).setOnClickListener {
            deleteVideo("right_wrist")
        }
    }
    
    private fun deleteVideo(bodyPart: String) {
        val videoFile = getVideoFileForBodyPart(bodyPart)
        if (videoFile != null && videoFile.exists()) {
            // Show confirmation dialog
            android.app.AlertDialog.Builder(this)
                .setTitle("Delete Video")
                .setMessage("Are you sure you want to delete this video?")
                .setPositiveButton("Delete") { _, _ ->
                    if (videoFile.delete()) {
                        Toast.makeText(this, "Video deleted successfully", Toast.LENGTH_SHORT).show()
                        updateTestStatus()
                    } else {
                        Toast.makeText(this, "Failed to delete video", Toast.LENGTH_SHORT).show()
                    }
                }
                .setNegativeButton("Cancel", null)
                .show()
        }
    }
    
    private fun getDeleteIconForBodyPart(bodyPart: String): ImageView {
        return when (bodyPart) {
            "left_dorsal" -> findViewById(R.id.leftDorsalDeleteIcon)
            "left_wrist" -> findViewById(R.id.leftWristDeleteIcon)
            "right_dorsal" -> findViewById(R.id.rightDorsalDeleteIcon)
            "right_wrist" -> findViewById(R.id.rightWristDeleteIcon)
            else -> findViewById(R.id.leftDorsalDeleteIcon) // fallback
        }
    }
}
