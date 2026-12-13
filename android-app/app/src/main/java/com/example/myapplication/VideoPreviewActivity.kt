package com.example.myapplication

import android.net.Uri
import android.os.Bundle
import android.widget.MediaController
import android.widget.TextView
import android.widget.Toast
import android.widget.VideoView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import java.io.File

class VideoPreviewActivity : AppCompatActivity() {
    private lateinit var videoView: VideoView
    private lateinit var playPauseButton: MaterialButton
    private var isPlaying = false
    private var isVideoReady = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_video_preview)

        videoView = findViewById(R.id.videoView)
        playPauseButton = findViewById(R.id.playPauseButton)
        val closeButton = findViewById<MaterialButton>(R.id.closeButton)
        val videoTitle = findViewById<TextView>(R.id.videoTitle)

        // Get video path and title from intent
        val videoPath = intent.getStringExtra("videoPath")
        val title = intent.getStringExtra("title") ?: "Video Preview"
        
        videoTitle.text = title

        // Setup video player
        if (videoPath != null) {
            val videoFile = File(videoPath)
            if (videoFile.exists()) {
                try {
                    val uri = Uri.fromFile(videoFile)
                    
                    // Setup error listener first
                    videoView.setOnErrorListener { _, what, extra ->
                        runOnUiThread {
                            Toast.makeText(this, "Error loading video (Error: $what, $extra)", Toast.LENGTH_LONG).show()
                        }
                        isVideoReady = false
                        false
                    }
                    
                    // Setup video prepared listener before setting URI
                    videoView.setOnPreparedListener { mediaPlayer ->
                        try {
                            isVideoReady = true
                            mediaPlayer.setVolume(0f, 0f) // Mute the video
                            mediaPlayer.isLooping = false
                            
                            // Ensure video view is ready and visible
                            videoView.post {
                                // Start playing automatically when ready
                                videoView.start()
                                playPauseButton.text = "Pause"
                                playPauseButton.setIconResource(R.drawable.ic_pause)
                                isPlaying = true
                            }
                        } catch (e: Exception) {
                            runOnUiThread {
                                Toast.makeText(this, "Playback error: ${e.message}", Toast.LENGTH_SHORT).show()
                            }
                        }
                    }
                    
                    // Set up media controller
                    val mediaController = MediaController(this)
                    mediaController.setAnchorView(videoView)
                    videoView.setMediaController(mediaController)
                    
                    // Set video URI - this must come after setting up listeners
                    videoView.setVideoURI(uri)
                    videoView.requestFocus()
                    
                } catch (e: Exception) {
                    Toast.makeText(this, "Error: ${e.message}", Toast.LENGTH_LONG).show()
                    finish()
                }
            } else {
                Toast.makeText(this, "Video file not found", Toast.LENGTH_SHORT).show()
                finish()
            }
        } else {
            Toast.makeText(this, "No video path provided", Toast.LENGTH_SHORT).show()
            finish()
        }

        // Play/Pause button functionality
        playPauseButton.setOnClickListener {
            if (!isVideoReady) {
                Toast.makeText(this, "Video is loading...", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            
            if (isPlaying) {
                videoView.pause()
                playPauseButton.text = "Play"
                playPauseButton.setIconResource(R.drawable.ic_play_arrow)
                isPlaying = false
            } else {
                videoView.start()
                playPauseButton.text = "Pause"
                playPauseButton.setIconResource(R.drawable.ic_pause)
                isPlaying = true
            }
        }

        // Close button functionality
        closeButton.setOnClickListener {
            finish()
        }

        // Handle video completion
        videoView.setOnCompletionListener {
            playPauseButton.text = "Play"
            playPauseButton.setIconResource(R.drawable.ic_play_arrow)
            isPlaying = false
        }
    }

    override fun onPause() {
        super.onPause()
        if (isPlaying) {
            videoView.pause()
            playPauseButton.text = "Play"
            playPauseButton.setIconResource(R.drawable.ic_play_arrow)
            isPlaying = false
        }
    }
}