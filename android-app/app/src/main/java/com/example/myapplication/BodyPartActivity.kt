package com.example.myapplication

import android.app.AlertDialog
import android.content.Intent
import android.os.Bundle
import android.view.MenuItem
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import java.io.File

class BodyPartActivity : AppCompatActivity() {
    private lateinit var name: String
    private lateinit var userId: String
    private lateinit var age: String
    private lateinit var heightFt: String
    private lateinit var heightIn: String
    private lateinit var weight: String
    private lateinit var gender: String
    private lateinit var breadcrumbText: TextView
    private lateinit var predictButton: Button
    private lateinit var statusTextView: TextView
    private lateinit var leftDorsalAdapter: VideoAdapter
    private lateinit var rightDorsalAdapter: VideoAdapter
    private lateinit var leftWristAdapter: VideoAdapter
    private lateinit var rightWristAdapter: VideoAdapter
    private lateinit var faceAdapter: VideoAdapter
    private lateinit var fingertipAdapter: VideoAdapter
    private lateinit var leftDorsalRecyclerView: RecyclerView
    private lateinit var rightDorsalRecyclerView: RecyclerView
    private lateinit var leftWristRecyclerView: RecyclerView
    private lateinit var rightWristRecyclerView: RecyclerView
    private lateinit var faceRecyclerView: RecyclerView
    private lateinit var fingertipRecyclerView: RecyclerView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_body_part)

        val toolbar: androidx.appcompat.widget.Toolbar? = findViewById(R.id.toolbar)
        setSupportActionBar(toolbar)
        // Enable the back arrow
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        supportActionBar?.setDisplayShowHomeEnabled(true)

        breadcrumbText = findViewById(R.id.breadcrumbText)

        name = intent.getStringExtra("name") ?: "Anonymous"
        userId = intent.getStringExtra("userId")!!
        age = intent.getStringExtra("age")!!
        heightFt = intent.getStringExtra("heightFt") ?: "N/A"
        heightIn = intent.getStringExtra("heightIn") ?: "N/A"
        weight = intent.getStringExtra("weight") ?: "N/A"
        gender = intent.getStringExtra("gender")!!

        breadcrumbText.text = "$name ($userId) → Video Recording"
        
        predictButton = findViewById(R.id.predictBtn)
        statusTextView = findViewById(R.id.statusTextView)

        findViewById<Button>(R.id.leftDorsalBtn).setOnClickListener { goToCamera("left_dorsal") }
        findViewById<Button>(R.id.rightDorsalBtn).setOnClickListener { goToCamera("right_dorsal") }
        findViewById<Button>(R.id.leftWristBtn).setOnClickListener { goToCamera("left_wrist") }
        findViewById<Button>(R.id.rightWristBtn).setOnClickListener { goToCamera("right_wrist") }
        findViewById<Button>(R.id.faceBtn).setOnClickListener { goToCamera("face") }
        findViewById<Button>(R.id.fingerBtn).setOnClickListener { goToCamera("fingertip") }
        predictButton.setOnClickListener { runPrediction() }

        // Initialize RecyclerViews and adapters
        leftDorsalRecyclerView = findViewById(R.id.leftDorsalRecyclerView)
        rightDorsalRecyclerView = findViewById(R.id.rightDorsalRecyclerView)
        leftWristRecyclerView = findViewById(R.id.leftWristRecyclerView)
        rightWristRecyclerView = findViewById(R.id.rightWristRecyclerView)
        faceRecyclerView = findViewById(R.id.faceRecyclerView)
        fingertipRecyclerView = findViewById(R.id.fingertipRecyclerView)

        setupRecyclerView(leftDorsalRecyclerView, "left_dorsal") { leftDorsalAdapter = it }
        setupRecyclerView(rightDorsalRecyclerView, "right_dorsal") { rightDorsalAdapter = it }
        setupRecyclerView(leftWristRecyclerView, "left_wrist") { leftWristAdapter = it }
        setupRecyclerView(rightWristRecyclerView, "right_wrist") { rightWristAdapter = it }
        setupRecyclerView(faceRecyclerView, "face") { faceAdapter = it }
        setupRecyclerView(fingertipRecyclerView, "fingertip") { fingertipAdapter = it }

        loadAllVideos()
    }

    override fun onResume() {
        super.onResume()
        loadAllVideos()
        updatePredictButtonState()
    }

    private fun setupRecyclerView(recyclerView: RecyclerView, bodyPart: String, adapterSetter: (VideoAdapter) -> Unit) {
        recyclerView.layoutManager = LinearLayoutManager(this)
        val adapter = VideoAdapter(this, mutableListOf(), { videoItem ->
            showDeleteConfirmation(videoItem, bodyPart)
        }, bodyPart)
        recyclerView.adapter = adapter
        adapterSetter(adapter)
    }

    private fun loadAllVideos() {
        loadVideos("left_dorsal", leftDorsalAdapter)
        loadVideos("right_dorsal", rightDorsalAdapter)
        loadVideos("left_wrist", leftWristAdapter)
        loadVideos("right_wrist", rightWristAdapter)
        loadVideos("face", faceAdapter)
        loadVideos("fingertip", fingertipAdapter)
    }

    private fun loadVideos(bodyPart: String, adapter: VideoAdapter) {
        // Load from temp directory
        val folderName = "${name}_${userId}"
        val dir = File(getExternalFilesDir(null), "temp/$folderName/$bodyPart")
        
        if (dir.exists()) {
            val videos = dir.listFiles { file -> file.extension == "mp4" }?.map { file ->
                VideoItem(
                    file = file,
                    name = file.name,
                    size = VideoAdapter.formatFileSize(file.length())
                )
            } ?: emptyList()
            
            adapter.updateVideos(videos)
        } else {
            adapter.updateVideos(emptyList())
        }
    }

    private fun showDeleteConfirmation(videoItem: VideoItem, bodyPart: String) {
        AlertDialog.Builder(this)
            .setTitle("Delete Video")
            .setMessage("Are you sure you want to delete ${videoItem.name}?")
            .setPositiveButton("Delete") { _, _ ->
                deleteVideo(videoItem, bodyPart)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun deleteVideo(videoItem: VideoItem, bodyPart: String) {
        if (videoItem.file.delete()) {
            when (bodyPart) {
                "left_dorsal" -> leftDorsalAdapter.removeVideo(videoItem)
                "right_dorsal" -> rightDorsalAdapter.removeVideo(videoItem)
                "left_wrist" -> leftWristAdapter.removeVideo(videoItem)
                "right_wrist" -> rightWristAdapter.removeVideo(videoItem)
                "face" -> faceAdapter.removeVideo(videoItem)
                "fingertip" -> fingertipAdapter.removeVideo(videoItem)
            }
            Toast.makeText(this, "Video deleted", Toast.LENGTH_SHORT).show()
        } else {
            Toast.makeText(this, "Failed to delete video", Toast.LENGTH_SHORT).show()
        }
    }

    private fun showVideoList(name: String, hydration: String, bodyPart: String, textView: TextView) {
        val dir = File(getExternalFilesDir(null), "$name/$hydration/$bodyPart")
        if (dir.exists()) {
            val videos = dir.listFiles { file -> file.extension == "mp4" }
            if (!videos.isNullOrEmpty()) {
                textView.text = videos.joinToString("\n") { it.name }
            } else {
                textView.text = "No videos yet"
            }
        } else {
            textView.text = "No videos yet"
        }
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        if (item.itemId == android.R.id.home) {
            finish() // go back to previous activity
            return true
        }
        return super.onOptionsItemSelected(item)
    }

    private fun goToCamera(part: String) {
        // Check if video already exists for this part
        val folderName = "${name}_${userId}"
        val dir = File(getExternalFilesDir(null), "temp/$folderName/$part")
        if (dir.exists()) {
            val existingVideos = dir.listFiles { file -> file.extension == "mp4" }
            if (!existingVideos.isNullOrEmpty()) {
                AlertDialog.Builder(this)
                    .setTitle("Video Already Exists")
                    .setMessage("Only one video per section is allowed. Delete the existing video first if you want to record a new one.")
                    .setPositiveButton("OK", null)
                    .show()
                return
            }
        }
        
        // All body parts now use VideoRecorderActivity for consistent recording experience
        val intent = Intent(this, VideoRecorderActivity::class.java)
        intent.putExtra("name", name)
        intent.putExtra("userId", userId)
        intent.putExtra("part", part)
        startActivity(intent)
    }
    
    private fun updatePredictButtonState() {
        val hasLeftDorsal = hasVideo("left_dorsal")
        val hasRightDorsal = hasVideo("right_dorsal")
        val hasLeftWrist = hasVideo("left_wrist")
        val hasRightWrist = hasVideo("right_wrist")
        val hasFace = hasVideo("face")
        val hasFingertip = hasVideo("fingertip")
        
        // Update button texts with checkmarks
        findViewById<Button>(R.id.leftDorsalBtn).text = if (hasLeftDorsal) "✓ Left Dorsal (Required)" else "Left Dorsal (Required)"
        findViewById<Button>(R.id.rightDorsalBtn).text = if (hasRightDorsal) "✓ Right Dorsal (Required)" else "Right Dorsal (Required)"
        findViewById<Button>(R.id.leftWristBtn).text = if (hasLeftWrist) "✓ Left Wrist (Required)" else "Left Wrist (Required)"
        findViewById<Button>(R.id.rightWristBtn).text = if (hasRightWrist) "✓ Right Wrist (Required)" else "Right Wrist (Required)"
        findViewById<Button>(R.id.faceBtn).text = if (hasFace) "✓ Face (Required)" else "Face (Required)"
        findViewById<Button>(R.id.fingerBtn).text = if (hasFingertip) "✓ Fingertip (Required)" else "Fingertip (Required)"
        
        val allComplete = hasLeftDorsal && hasRightDorsal && hasLeftWrist && hasRightWrist && hasFace && hasFingertip
        
        predictButton.isEnabled = allComplete
        predictButton.alpha = if (allComplete) 1.0f else 0.5f
        
        // Update status text
        if (allComplete) {
            statusTextView.text = "✓ All videos recorded. Ready to predict!"
            statusTextView.setTextColor(getColor(android.R.color.holo_green_dark))
        } else {
            statusTextView.text = "Please record all required videos"
            statusTextView.setTextColor(getColor(android.R.color.holo_red_dark))
        }
    }
    
    private fun hasVideo(bodyPart: String): Boolean {
        val folderName = "${name}_${userId}"
        val dir = File(getExternalFilesDir(null), "temp/$folderName/$bodyPart")
        if (dir.exists()) {
            val videos = dir.listFiles { file -> file.extension == "mp4" }
            return !videos.isNullOrEmpty()
        }
        return false
    }
    
    private fun runPrediction() {
        AlertDialog.Builder(this)
            .setTitle("Run Prediction")
            .setMessage("Analyze videos to predict dehydration level?")
            .setPositiveButton("Predict") { _, _ ->
                performPrediction()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }
    
    private fun performPrediction() {
        // Show loading message
        Toast.makeText(this, "Analyzing videos...", Toast.LENGTH_SHORT).show()
        
        // Record start time for inference
        val startTime = System.currentTimeMillis()
        
        // TODO: Integrate ML model here
        // For now, we'll use placeholder logic
        // The actual model will analyze the videos and return a prediction
        
        // Simulate some processing time
        Thread.sleep(1000)
        
        // Calculate inference time
        val endTime = System.currentTimeMillis()
        val inferenceTimeMs = endTime - startTime
        
        // Placeholder prediction logic (you will replace this with actual model)
        val prediction = "mild" // Options: "none", "mild", "severe"
        val confidence = 0.85f // Confidence score from model (0-1)
        
        // Navigate to loading screen for better user experience
        val sessionId = "${name}_${userId}_${System.currentTimeMillis()}"
        val intent = Intent(this, LoadingActivity::class.java)
        intent.putExtra("prediction", prediction)
        intent.putExtra("confidence", confidence)
        intent.putExtra("sessionId", sessionId)
        intent.putExtra("inferenceTime", inferenceTimeMs)
        startActivity(intent)
        finish()
        
        // Optionally clean up temp files after prediction
        // cleanupTempFiles()
    }
    
    private fun cleanupTempFiles() {
        try {
            val folderName = "${name}_${userId}"
            val tempDir = File(getExternalFilesDir(null), "temp/$folderName")
            if (tempDir.exists()) {
                tempDir.deleteRecursively()
            }
        } catch (e: Exception) {
            // Silently handle cleanup errors
        }
    }
}
