package com.example.myapplication

import android.content.Intent
import android.os.Bundle
import android.util.Log
import android.view.animation.AnimationUtils
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.ChipGroup
import com.google.android.material.textfield.TextInputLayout
import org.opencv.android.OpenCVLoader
import kotlinx.coroutines.*
import java.io.File

class MainActivity : AppCompatActivity() {
    private lateinit var ageDropdown: AutoCompleteTextView
    private lateinit var ageInputLayout: TextInputLayout
    private lateinit var heightDropdown: AutoCompleteTextView
    private lateinit var heightInputLayout: TextInputLayout
    private lateinit var weightDropdown: AutoCompleteTextView
    private lateinit var weightInputLayout: TextInputLayout
    private lateinit var genderChipGroup: ChipGroup
    private lateinit var startButton: MaterialButton
    private lateinit var createDatasetButton: MaterialButton

    private var datasetCurator: DatasetCurator? = null
    private val coroutineScope = CoroutineScope(Dispatchers.Main + SupervisorJob())

    companion object {
        private const val TAG = "MainActivity"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Initialize OpenCV
        if (OpenCVLoader.initLocal()) {
            Log.d(TAG, "OpenCV initialized successfully")
        } else {
            Log.e(TAG, "OpenCV initialization failed")
            Toast.makeText(this, "OpenCV initialization failed", Toast.LENGTH_SHORT).show()
        }

        initializeViews()
        setupDropdowns()
        setupClickListeners()
        animateViews()
    }

    private fun initializeViews() {
        ageDropdown = findViewById(R.id.ageDropdown)
        ageInputLayout = findViewById(R.id.ageInputLayout)
        heightDropdown = findViewById(R.id.heightDropdown)
        heightInputLayout = findViewById(R.id.heightInputLayout)
        weightDropdown = findViewById(R.id.weightDropdown)
        weightInputLayout = findViewById(R.id.weightInputLayout)
        genderChipGroup = findViewById(R.id.genderChipGroup)
        startButton = findViewById(R.id.startButton)
        createDatasetButton = findViewById(R.id.createDatasetButton)
    }

    private fun setupDropdowns() {
        // Age dropdown (1-100 years)
        val ageList = (1..100).map { "$it years" }
        val ageAdapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, ageList)
        ageDropdown.setAdapter(ageAdapter)

        // Height dropdown (4'0" to 7'11")
        val heightList = mutableListOf<String>()
        for (feet in 4..7) {
            val maxInches = if (feet == 7) 11 else 11
            for (inches in 0..maxInches) {
                heightList.add("$feet'$inches\"")
            }
        }
        val heightAdapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, heightList)
        heightDropdown.setAdapter(heightAdapter)

        // Weight dropdown (30-200 kg)
        val weightList = (30..200).map { "$it kg" }
        val weightAdapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, weightList)
        weightDropdown.setAdapter(weightAdapter)
    }

    private fun setupClickListeners() {
        startButton.setOnClickListener { view ->
            // Add button press animation
            val animation = AnimationUtils.loadAnimation(this, R.anim.button_press)
            view.startAnimation(animation)
            
            if (validateInputs()) {
                // Get all demographic data
                val age = extractAgeFromSelection()
                val height = extractHeightFromSelection()
                val weight = extractWeightFromSelection()
                val gender = getSelectedGender()

                // Generate a unique session ID
                val sessionId = "session_${System.currentTimeMillis()}"
                
                val intent = Intent(this, TestVideoActivity::class.java)
                intent.putExtra("sessionId", sessionId)
                intent.putExtra("age", age)
                intent.putExtra("height", height)
                intent.putExtra("weight", weight)
                intent.putExtra("gender", gender)
                startActivity(intent)
                
                // Add custom activity transition
                overridePendingTransition(R.anim.slide_up_fade_in, R.anim.fade_scale_in)
            }
        }

        createDatasetButton.setOnClickListener { view ->
            // Add button press animation
            val animation = AnimationUtils.loadAnimation(this, R.anim.button_press)
            view.startAnimation(animation)
            
            // Show confirmation dialog
            showDatasetCreationDialog()
        }
    }

    private fun animateViews() {
        // Animate main cards entrance
        val ageCard = findViewById<androidx.cardview.widget.CardView>(R.id.ageCard)
        val genderCard = findViewById<androidx.cardview.widget.CardView>(R.id.genderCard)
        val optionalCard = findViewById<androidx.cardview.widget.CardView>(R.id.optionalCard)
        val fadeScaleAnimation = AnimationUtils.loadAnimation(this, R.anim.fade_scale_in)
        
        // Add delay for staggered animation
        ageCard.postDelayed({
            ageCard.startAnimation(fadeScaleAnimation)
        }, 200)
        
        genderCard.postDelayed({
            genderCard.startAnimation(fadeScaleAnimation)
        }, 400)
        
        optionalCard.postDelayed({
            optionalCard.startAnimation(fadeScaleAnimation)
        }, 600)
        
        // Animate start button entrance
        val slideUpAnimation = AnimationUtils.loadAnimation(this, R.anim.slide_up_fade_in)
        startButton.postDelayed({
            startButton.startAnimation(slideUpAnimation)
        }, 400)
    }

    private fun validateInputs(): Boolean {
        var isValid = true

        // Age is required
        if (ageDropdown.text.toString().isEmpty()) {
            ageInputLayout.error = "Please select your age"
            isValid = false
        } else {
            ageInputLayout.error = null
        }

        // Gender is required
        if (genderChipGroup.checkedChipId == -1) {
            Toast.makeText(this, "Please select your gender", Toast.LENGTH_SHORT).show()
            isValid = false
        }

        return isValid
    }

    private fun extractAgeFromSelection(): String {
        val selection = ageDropdown.text.toString()
        return if (selection.isNotEmpty()) {
            selection.replace(" years", "")
        } else "N/A"
    }

    private fun extractHeightFromSelection(): String {
        val selection = heightDropdown.text.toString()
        return selection.ifEmpty { "N/A" }
    }

    private fun extractWeightFromSelection(): String {
        val selection = weightDropdown.text.toString()
        return if (selection.isNotEmpty()) {
            selection.replace(" kg", "")
        } else "N/A"
    }

    private fun getSelectedGender(): String {
        return when (genderChipGroup.checkedChipId) {
            R.id.maleChip -> "Male"
            R.id.femaleChip -> "Female"
            else -> ""
        }
    }

    /**
     * Show dataset creation confirmation dialog
     */
    private fun showDatasetCreationDialog() {
        AlertDialog.Builder(this)
            .setTitle("Create Frame Dataset")
            .setMessage("This will process all videos in the Video_Dataset folder and extract:\n\n" +
                    "• Top 5 frames per video\n" +
                    "• ROI extraction for each frame\n" +
                    "• Preprocessed ROIs\n\n" +
                    "This may take a long time depending on the number of videos. Continue?")
            .setPositiveButton("Start") { _, _ ->
                startDatasetCreation()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    /**
     * Start dataset creation process
     */
    private fun startDatasetCreation() {
        // Disable button during processing
        createDatasetButton.isEnabled = false
        createDatasetButton.text = "Creating Dataset..."

        // Use the correct path where Video_Dataset is located
        // For development/testing: Videos should be in app's external files directory
        // Copy Video_Dataset folder to: /sdcard/Android/data/com.example.myapplication/files/Video_Dataset
        val basePathFile = getExternalFilesDir(null) ?: run {
            Toast.makeText(this, "Cannot access external storage", Toast.LENGTH_LONG).show()
            createDatasetButton.isEnabled = true
            createDatasetButton.text = "Create Frame Dataset"
            return
        }
        
        val videoDatasetPath = basePathFile.absolutePath

        Log.d(TAG, "Dataset creation base path: $videoDatasetPath")
        Log.d(TAG, "Looking for Video_Dataset at: ${File(videoDatasetPath, "Video_Dataset").absolutePath}")

        // Check if Video_Dataset exists
        val videoDatasetDir = File(videoDatasetPath, "Video_Dataset")
        if (!videoDatasetDir.exists()) {
            AlertDialog.Builder(this)
                .setTitle("Video_Dataset Not Found")
                .setMessage("Please copy the Video_Dataset folder to:\n${videoDatasetPath}\n\nExpected location:\n${videoDatasetDir.absolutePath}")
                .setPositiveButton("OK", null)
                .show()
            createDatasetButton.isEnabled = true
            createDatasetButton.text = "Create Frame Dataset"
            return
        }

        // Initialize curator if needed
        if (datasetCurator == null) {
            datasetCurator = DatasetCurator(this)
        }

        // Set progress callback
        datasetCurator?.onProgress = { message ->
            runOnUiThread {
                Toast.makeText(this@MainActivity, message, Toast.LENGTH_SHORT).show()
                Log.d(TAG, "Dataset Progress: $message")
            }
        }

        // Run in coroutine
        coroutineScope.launch {
            try {
                val result = datasetCurator?.createDataset(videoDatasetPath)
                
                if (result != null) {
                    // Show success dialog
                    val message = """
                        Dataset Creation Complete!
                        
                        Users processed: ${result.totalUsers}
                        Videos processed: ${result.totalVideos}
                        Frames extracted: ${result.totalFrames}
                        Failed videos: ${result.failedVideos}
                        
                        Total time: ${formatTimeMs(result.totalTimeMs)}
                    """.trimIndent()

                    AlertDialog.Builder(this@MainActivity)
                        .setTitle("✅ Success")
                        .setMessage(message)
                        .setPositiveButton("OK", null)
                        .show()

                    Log.d(TAG, "Dataset creation completed: $result")
                } else {
                    throw Exception("Dataset creation returned null")
                }

            } catch (e: Exception) {
                Log.e(TAG, "Dataset creation failed", e)
                AlertDialog.Builder(this@MainActivity)
                    .setTitle("❌ Error")
                    .setMessage("Dataset creation failed:\n${e.message}")
                    .setPositiveButton("OK", null)
                    .show()
            } finally {
                // Re-enable button
                createDatasetButton.isEnabled = true
                createDatasetButton.text = "Create Frame Dataset"
            }
        }
    }

    /**
     * Format milliseconds to human-readable time
     */
    private fun formatTimeMs(ms: Long): String {
        val totalSeconds = ms / 1000.0
        val minutes = (totalSeconds / 60).toInt()
        val seconds = totalSeconds % 60
        return if (minutes > 0) {
            String.format("%d:%06.3f min", minutes, seconds)
        } else {
            String.format("%.3f sec", seconds)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Clean up curator
        datasetCurator?.close()
        coroutineScope.cancel()
    }
}
