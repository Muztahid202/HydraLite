package com.example.myapplication

import android.os.Bundle
import android.os.Environment
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.*

class DemographicDataActivity : AppCompatActivity() {

    private lateinit var ageEditText: EditText
    private lateinit var heightFtEditText: EditText
    private lateinit var heightInEditText: EditText
    private lateinit var weightEditText: EditText
    private lateinit var genderRadioGroup: RadioGroup
    private lateinit var submitButton: Button
    private lateinit var cancelButton: Button

    private var name: String = ""
    private var userId: String = ""
    private var level: String = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_demographic_data)

        // Get data from intent
        name = intent.getStringExtra("name") ?: ""
        userId = intent.getStringExtra("userId") ?: ""
        level = intent.getStringExtra("level") ?: ""

        initializeViews()
        setupEventListeners()
        updateBreadcrumb()
    }

    private fun initializeViews() {
        ageEditText = findViewById(R.id.ageEditText)
        heightFtEditText = findViewById(R.id.heightFtEditText)
        heightInEditText = findViewById(R.id.heightInEditText)
        weightEditText = findViewById(R.id.weightEditText)
        genderRadioGroup = findViewById(R.id.genderRadioGroup)
        submitButton = findViewById(R.id.submitButton)
        cancelButton = findViewById(R.id.cancelButton)
    }

    private fun setupEventListeners() {
        submitButton.setOnClickListener {
            if (validateInputs()) {
                saveDemographicData()
            }
        }

        cancelButton.setOnClickListener {
            finish()
        }
    }

    private fun updateBreadcrumb() {
        val breadcrumbText = findViewById<TextView>(R.id.breadcrumbText)
        breadcrumbText.text = "$name ($userId) → $level → Demographic Data"
    }

    private fun validateInputs(): Boolean {
        val age = ageEditText.text.toString().trim()
        val heightFt = heightFtEditText.text.toString().trim()
        val heightIn = heightInEditText.text.toString().trim()
        val weight = weightEditText.text.toString().trim()
        val selectedGenderId = genderRadioGroup.checkedRadioButtonId

        // Age and gender are required
        if (age.isEmpty()) {
            ageEditText.error = "Age is required"
            ageEditText.requestFocus()
            return false
        }

        if (age.toIntOrNull() == null || age.toInt() < 1 || age.toInt() > 150) {
            ageEditText.error = "Please enter a valid age (1-150)"
            ageEditText.requestFocus()
            return false
        }

        // Height validation - only if provided
        if (heightFt.isNotEmpty()) {
            if (heightFt.toIntOrNull() == null || heightFt.toInt() < 1 || heightFt.toInt() > 8) {
                heightFtEditText.error = "Please enter valid feet (1-8)"
                heightFtEditText.requestFocus()
                return false
            }
        }

        if (heightIn.isNotEmpty()) {
            if (heightIn.toIntOrNull() == null || heightIn.toInt() < 0 || heightIn.toInt() > 11) {
                heightInEditText.error = "Please enter valid inches (0-11)"
                heightInEditText.requestFocus()
                return false
            }
        }

        // Weight validation - only if provided
        if (weight.isNotEmpty()) {
            if (weight.toDoubleOrNull() == null || weight.toDouble() < 1 || weight.toDouble() > 500) {
                weightEditText.error = "Please enter a valid weight (1-500 kg)"
                weightEditText.requestFocus()
                return false
            }
        }

        if (selectedGenderId == -1) {
            Toast.makeText(this, "Please select gender - this field is required", Toast.LENGTH_SHORT).show()
            return false
        }

        return true
    }

    private fun saveDemographicData() {
        val age = ageEditText.text.toString().trim()
        val heightFt = heightFtEditText.text.toString().trim().ifEmpty { "N/A" }
        val heightIn = heightInEditText.text.toString().trim().ifEmpty { "N/A" }
        val weight = weightEditText.text.toString().trim().ifEmpty { "N/A" }
        
        val selectedGenderId = genderRadioGroup.checkedRadioButtonId
        val genderRadioButton = findViewById<RadioButton>(selectedGenderId)
        val gender = genderRadioButton.text.toString()

        try {
            // Create folder path in temp directory
            val folderName = "${name}_${userId}"
            // Use temp storage location
            val userDir = File(getExternalFilesDir(null), "temp/$folderName")
            
            if (!userDir.exists()) {
                userDir.mkdirs()
            }

            // Create CSV file for demographic data
            val csvFile = File(userDir, "demographic_data.csv")
            
            // Check if file exists to determine if we need headers
            val needsHeader = !csvFile.exists()
            
            val fileWriter = FileWriter(csvFile, true) // append mode
            
            if (needsHeader) {
                // Write CSV headers
                fileWriter.append("Timestamp,Name,User_ID,Dehydration_Level,Age,Height_Ft,Height_In,Weight_Kg,Gender\n")
            }
            
            // Write data row
            val timestamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault()).format(Date())
            fileWriter.append("$timestamp,$name,$userId,$level,$age,$heightFt,$heightIn,$weight,$gender\n")
            
            fileWriter.close()
            
            Toast.makeText(this, "Demographic data saved to temporary storage!", Toast.LENGTH_LONG).show()
            finish()
            
        } catch (e: Exception) {
            Toast.makeText(this, "Error saving data: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }
}