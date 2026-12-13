package com.example.myapplication

import android.annotation.SuppressLint
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class CameraActivity : AppCompatActivity() {

    private lateinit var name: String
    private lateinit var userId: String
    private lateinit var level: String
    private lateinit var part: String
    private val VIDEO_CAPTURE = 101

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        name = intent.getStringExtra("name")!!
        userId = intent.getStringExtra("userId")!!
        level = intent.getStringExtra("level")!!
        part = intent.getStringExtra("part")!!

        val videoIntent = Intent(MediaStore.ACTION_VIDEO_CAPTURE)
        videoIntent.putExtra(MediaStore.EXTRA_DURATION_LIMIT, 10) // Optional: max seconds
        videoIntent.putExtra(MediaStore.EXTRA_VIDEO_QUALITY, 1) // 1 = high quality
        videoIntent.putExtra("android.intent.extras.CAMERA_FACING", 1) // Use front camera
        videoIntent.putExtra("android.intent.extra.USE_FRONT_CAMERA", true)
        videoIntent.putExtra("android.intent.extras.LENS_FACING_FRONT", 1)
        
        startActivityForResult(videoIntent, VIDEO_CAPTURE)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)

        if (requestCode == VIDEO_CAPTURE && resultCode == RESULT_OK && data != null) {
            val videoUri: Uri? = data.data
            if (videoUri != null) {
                saveVideoToCustomLocation(videoUri)
                Toast.makeText(this, "Video saved", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Video URI is null", Toast.LENGTH_SHORT).show()
            }
        } else {
            Toast.makeText(this, "Video capture failed or canceled", Toast.LENGTH_SHORT).show()
        }

        finish()
    }

    private fun saveVideoToCustomLocation(videoUri: Uri) {
        try {
            val inputStream = contentResolver.openInputStream(videoUri)
            val folderName = "${name}_${userId}"
            // Save to temp directory
            val destDir = File(getExternalFilesDir(null), "temp/$folderName/$level/$part")
            if (!destDir.exists()) destDir.mkdirs()

            val timeStamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val destFile = File(destDir, "VID_${timeStamp}.mp4")
            val outputStream = FileOutputStream(destFile)

            inputStream?.copyTo(outputStream)
            inputStream?.close()
            outputStream.close()
        } catch (e: Exception) {
            e.printStackTrace()
            Toast.makeText(this, "Failed to save video: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }
}