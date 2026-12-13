package com.example.myapplication

import android.content.Intent
import android.os.Bundle
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView

class PredictionResultActivity : AppCompatActivity() {
    private lateinit var predictionResultText: TextView
    private lateinit var predictionDescriptionText: TextView
    private lateinit var resultCard: MaterialCardView
    private lateinit var statusResultIcon: ImageView
    private lateinit var doneButton: MaterialButton
    private lateinit var tryAgainButton: MaterialButton

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_prediction_result)

        // Initialize views
        predictionResultText = findViewById(R.id.predictionResultText)
        predictionDescriptionText = findViewById(R.id.predictionDescriptionText)
        resultCard = findViewById(R.id.resultCard)
        statusResultIcon = findViewById(R.id.statusResultIcon)
        doneButton = findViewById(R.id.doneButton)
        tryAgainButton = findViewById(R.id.tryAgainButton)
        // #region agent log
        DebugLogger.log(
            hypothesisId = "H1_predictionResultBindings",
            location = "PredictionResultActivity.kt:onCreate_bindingsCheck",
            message = "resultViews_bound",
            data = mapOf(
                "predictionResultText_found" to (findViewById<TextView>(R.id.predictionResultText) != null),
                "predictionDescriptionText_found" to (findViewById<TextView>(R.id.predictionDescriptionText) != null),
                "resultCard_found" to (findViewById<MaterialCardView>(R.id.resultCard) != null),
                "statusResultIcon_found" to (findViewById<ImageView>(R.id.statusResultIcon) != null),
                "doneButton_found" to (findViewById<MaterialButton>(R.id.doneButton) != null),
                "tryAgainButton_found" to (findViewById<MaterialButton>(R.id.tryAgainButton) != null)
            )
        )
        // #endregion

        // Get prediction result from intent
        val prediction = intent.getStringExtra("prediction") ?: "none"
        val confidence = intent.getFloatExtra("confidence", 0f)
        val inferenceTime = intent.getLongExtra("inferenceTime", 0L)
        val preprocessingTime = intent.getLongExtra("preprocessingTime", 0L)
        val modelTime = intent.getLongExtra("modelTime", 0L)
        val frameExtractionTime = intent.getLongExtra("frameExtractionTime", 0L)
        val roiExtractionTime = intent.getLongExtra("roiExtractionTime", 0L)
        val preprocessingROITime = intent.getLongExtra("preprocessingROITime", 0L)

        // Display results
        displayPrediction(prediction, confidence, inferenceTime, preprocessingTime, modelTime, frameExtractionTime, roiExtractionTime, preprocessingROITime)

        doneButton.setOnClickListener {
            // Return to main screen
            val intent = Intent(this, StartActivity::class.java)
            intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
            startActivity(intent)
            finish()
        }

        tryAgainButton.setOnClickListener {
            // Go back to previous activity to retry
            finish()
        }
    }

    private fun displayPrediction(prediction: String, confidence: Float, inferenceTime: Long, preprocessingTime: Long = 0L, modelTime: Long = 0L, frameExtractionTime: Long = 0L, roiExtractionTime: Long = 0L, preprocessingROITime: Long = 0L) {
        when (prediction.lowercase()) {
            "none", "hydrated" -> {
                // #region agent log
                DebugLogger.log(
                    hypothesisId = "H3_predictionBranch",
                    location = "PredictionResultActivity.kt:displayPrediction",
                    message = "branch_hydrated_executed",
                    data = mapOf("rawPrediction" to prediction, "confidence" to confidence)
                )
                // #endregion
                predictionResultText.text = getString(R.string.hydrated)
                predictionDescriptionText.text = getString(R.string.result_hydrated_msg)
                statusResultIcon.setImageResource(R.drawable.ic_water_drop)
                // Use calm color cues instead of fully-colored cards.
                resultCard.strokeColor = getColor(R.color.border_subtle)
                predictionResultText.setTextColor(getColor(R.color.hydrated_green))
                statusResultIcon.setBackgroundResource(R.drawable.circle_background_hydrated)
                statusResultIcon.setColorFilter(getColor(R.color.white))
            }
            "mild", "severe", "dehydrated" -> {
                // #region agent log
                DebugLogger.log(
                    hypothesisId = "H3_predictionBranch",
                    location = "PredictionResultActivity.kt:displayPrediction",
                    message = "branch_dehydrated_executed",
                    data = mapOf("rawPrediction" to prediction, "confidence" to confidence)
                )
                // #endregion
                predictionResultText.text = getString(R.string.dehydrated)
                predictionDescriptionText.text = getString(R.string.result_dehydrated_msg)
                statusResultIcon.setImageResource(R.drawable.ic_water_drop)
                resultCard.strokeColor = getColor(R.color.border_subtle)
                predictionResultText.setTextColor(getColor(R.color.dehydrated_red))
                statusResultIcon.setBackgroundResource(R.drawable.circle_background_error)
                statusResultIcon.setColorFilter(getColor(R.color.white))
            }
        }

        // Display confidence if available
        val confidenceText = findViewById<TextView>(R.id.confidenceText)
        if (confidence > 0) {
            confidenceText.text = "Confidence: ${String.format("%.1f", confidence * 100)}%"
            confidenceText.visibility = android.view.View.VISIBLE
        }
        
        // Display inference time if available
        val inferenceTimeText = findViewById<TextView>(R.id.inferenceTimeText)
        if (inferenceTime > 0) {
            val timeInSeconds = inferenceTime / 1000.0
            inferenceTimeText.text = "Analysis completed in ${String.format("%.2f", timeInSeconds)}s"
            inferenceTimeText.visibility = android.view.View.VISIBLE
        }
    }
}
