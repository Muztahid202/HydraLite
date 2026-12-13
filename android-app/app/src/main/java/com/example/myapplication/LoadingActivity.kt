package com.example.myapplication

import android.animation.ObjectAnimator
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.animation.LinearInterpolator
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.progressindicator.LinearProgressIndicator

class LoadingActivity : AppCompatActivity() {

    private lateinit var waterDropAnimation: ImageView
    private lateinit var progressIndicator: LinearProgressIndicator
    private lateinit var statusText: TextView
    private lateinit var tipTitle: TextView
    private lateinit var tipDescription: TextView
    private lateinit var tipIcon: ImageView

    private var currentTipIndex = 0
    private val handler = Handler(Looper.getMainLooper())
    private var progress = 0

    private val hydrationTips = listOf(
        HydrationTip(
            title = "Stay Hydrated Throughout the Day",
            description = "Drink water regularly, not just when you feel thirsty. Your body needs consistent hydration to function optimally.",
            icon = R.drawable.ic_water_drop
        ),
        HydrationTip(
            title = "Signs of Proper Hydration",
            description = "Clear or light yellow urine, moist lips, and elastic skin are good indicators of proper hydration.",
            icon = R.drawable.ic_check_circle
        ),
        HydrationTip(
            title = "Start Your Day with Water",
            description = "Drink a glass of water first thing in the morning to kickstart your metabolism and rehydrate after sleep.",
            icon = R.drawable.ic_wb_sunny
        ),
        HydrationTip(
            title = "Foods Help with Hydration",
            description = "Fruits and vegetables like watermelon, cucumber, and oranges contribute to your daily fluid intake.",
            icon = R.drawable.ic_local_dining
        ),
        HydrationTip(
            title = "Exercise Increases Water Needs",
            description = "When you exercise, you lose fluids through sweat. Increase your water intake before, during, and after workouts.",
            icon = R.drawable.ic_fitness_center
        ),
        HydrationTip(
            title = "Monitor Your Hydration",
            description = "Regular hydration monitoring helps maintain optimal health and can prevent dehydration-related issues.",
            icon = R.drawable.ic_timeline
        )
    )

    data class HydrationTip(
        val title: String,
        val description: String,
        val icon: Int
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_loading)

        initializeViews()
        startAnimations()
        startTipRotation()
        simulateProgress()
    }

    private fun initializeViews() {
        waterDropAnimation = findViewById(R.id.waterDropAnimation)
        progressIndicator = findViewById(R.id.progressIndicator)
        statusText = findViewById(R.id.statusText)
        tipTitle = findViewById(R.id.tipTitle)
        tipDescription = findViewById(R.id.tipDescription)
        tipIcon = findViewById(R.id.tipIcon)
    }

    private fun startAnimations() {
        // Rotate water drop animation
        val rotationAnimator = ObjectAnimator.ofFloat(waterDropAnimation, "rotation", 0f, 360f)
        rotationAnimator.duration = 3000
        rotationAnimator.repeatCount = ObjectAnimator.INFINITE
        rotationAnimator.interpolator = LinearInterpolator()
        rotationAnimator.start()

        // Scale animation for water drop
        val scaleXAnimator = ObjectAnimator.ofFloat(waterDropAnimation, "scaleX", 0.8f, 1.2f, 0.8f)
        val scaleYAnimator = ObjectAnimator.ofFloat(waterDropAnimation, "scaleY", 0.8f, 1.2f, 0.8f)
        scaleXAnimator.duration = 2000
        scaleYAnimator.duration = 2000
        scaleXAnimator.repeatCount = ObjectAnimator.INFINITE
        scaleYAnimator.repeatCount = ObjectAnimator.INFINITE
        scaleXAnimator.start()
        scaleYAnimator.start()
    }

    private fun startTipRotation() {
        val tipRotationRunnable = object : Runnable {
            override fun run() {
                showNextTip()
                handler.postDelayed(this, 3500) // Change tip every 3.5 seconds
            }
        }
        handler.post(tipRotationRunnable)
    }

    private fun showNextTip() {
        val tip = hydrationTips[currentTipIndex]
        
        // Animate tip change
        tipTitle.alpha = 0f
        tipDescription.alpha = 0f
        tipIcon.alpha = 0f
        
        tipTitle.text = tip.title
        tipDescription.text = tip.description
        tipIcon.setImageResource(tip.icon)
        
        tipTitle.animate().alpha(1f).duration = 500
        tipDescription.animate().alpha(1f).duration = 500
        tipIcon.animate().alpha(1f).duration = 500
        
        currentTipIndex = (currentTipIndex + 1) % hydrationTips.size
    }

    private fun simulateProgress() {
        val progressRunnable = object : Runnable {
            override fun run() {
                if (progress < 100) {
                    progress += 2
                    progressIndicator.setProgressCompat(progress, true)
                    
                    // Update status text based on progress
                    statusText.text = when {
                        progress < 30 -> "Analyzing hand features..."
                        progress < 60 -> "Processing vein patterns..."
                        progress < 90 -> "Calculating hydration level..."
                        else -> "Almost done..."
                    }
                    
                    handler.postDelayed(this, 200) // Update every 200ms
                } else {
                    // Simulation complete - proceed to prediction result
                    finishLoading()
                }
            }
        }
        handler.postDelayed(progressRunnable, 500)
    }

    private fun finishLoading() {
        // Get the prediction result passed from previous activity
        val prediction = intent.getStringExtra("prediction") ?: "hydrated"
        val confidence = intent.getFloatExtra("confidence", 0.85f)
        
        // Start PredictionResultActivity
        val intent = Intent(this, PredictionResultActivity::class.java)
        intent.putExtra("prediction", prediction)
        intent.putExtra("confidence", confidence)
        
        // Add session information
        intent.putExtra("sessionId", intent.getStringExtra("sessionId"))
        
        startActivity(intent)
        finish()
        
        // Add smooth transition
        overridePendingTransition(android.R.anim.fade_in, android.R.anim.fade_out)
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacksAndMessages(null)
    }
}