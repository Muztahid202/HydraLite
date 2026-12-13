package com.example.myapplication

import android.animation.AnimatorSet
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.Intent
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import kotlin.math.roundToInt

class HydrationResultActivity : AppCompatActivity() {
    
    // Views
    private lateinit var statusIcon: ImageView
    private lateinit var statusTitle: TextView
    private lateinit var hydrationPercentage: TextView
    private lateinit var confidenceScoreText: TextView
    private lateinit var hydrationProgressBar: LinearProgressIndicator
    private lateinit var recommendationsContainer: LinearLayout
    
    private lateinit var sessionId: String
    private var hydrationLevel: Float = 0f
    private var confidence: Float = 0f
    private var isHydrated: Boolean = false
    private lateinit var status: String
    
    private val handler = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_hydration_result)
        
        // Get data from intent
        sessionId = intent.getStringExtra("sessionId") ?: "default_session"
        hydrationLevel = intent.getFloatExtra("hydrationLevel", 0f)
        confidence = intent.getFloatExtra("confidence", 0f)
        status = intent.getStringExtra("status") ?: "Unknown"
        isHydrated = intent.getBooleanExtra(
            "isHydrated",
            status.equals("Hydrated", ignoreCase = true)
        )
        
        initializeViews()
        setupButtonClickListeners()
        
        // Start animations with delay for smooth entrance
        handler.postDelayed({
            animateResults()
        }, 300)
    }
    
    private fun initializeViews() {
        statusIcon = findViewById(R.id.statusIcon)
        statusTitle = findViewById(R.id.statusTitle)
        hydrationPercentage = findViewById(R.id.hydrationPercentage)
        confidenceScoreText = findViewById(R.id.confidenceScoreText)
        hydrationProgressBar = findViewById(R.id.hydrationProgressBar)
        recommendationsContainer = findViewById(R.id.recommendationsContainer)
    }
    
    private fun setupButtonClickListeners() {
        findViewById<MaterialButton>(R.id.saveReportButton).setOnClickListener {
            saveReport()
        }
        
        findViewById<MaterialButton>(R.id.newTestButton).setOnClickListener {
            startNewTest()
        }
    }
    
    private fun animateResults() {
        // Hide elements initially for animation
        statusIcon.alpha = 0f
        statusTitle.alpha = 0f
        hydrationPercentage.alpha = 0f
        hydrationProgressBar.alpha = 0f
        confidenceScoreText.alpha = 0f
        
        statusIcon.scaleX = 0f
        statusIcon.scaleY = 0f
        
        // Set initial values
        statusTitle.text = status
        confidenceScoreText.text = String.format("%.2f", confidence)
        
        // Configure status icon and colors from model prediction (deploy_t threshold)
        setupStatusDisplay()
        
        // Animate status icon appearance
        val iconAnimator = AnimatorSet().apply {
            playTogether(
                ObjectAnimator.ofFloat(statusIcon, "alpha", 0f, 1f),
                ObjectAnimator.ofFloat(statusIcon, "scaleX", 0f, 1.2f, 1f),
                ObjectAnimator.ofFloat(statusIcon, "scaleY", 0f, 1.2f, 1f)
            )
            duration = 800
            interpolator = DecelerateInterpolator()
        }
        
        // Animate text appearance
        val textAnimator = AnimatorSet().apply {
            playTogether(
                ObjectAnimator.ofFloat(statusTitle, "alpha", 0f, 1f),
                ObjectAnimator.ofFloat(statusTitle, "translationY", 50f, 0f)
            )
            duration = 600
            startDelay = 400
            interpolator = DecelerateInterpolator()
        }
        
        // Animate progress bar
        val progressAnimator = AnimatorSet().apply {
            playTogether(
                ObjectAnimator.ofFloat(hydrationProgressBar, "alpha", 0f, 1f),
                ObjectAnimator.ofFloat(hydrationPercentage, "alpha", 0f, 1f),
                ObjectAnimator.ofFloat(confidenceScoreText, "alpha", 0f, 1f)
            )
            duration = 500
            startDelay = 800
            interpolator = DecelerateInterpolator()
        }
        
        // Start animations
        iconAnimator.start()
        textAnimator.start()
        progressAnimator.start()
        
        // Animate progress bar fill
        handler.postDelayed({
            animateProgressBar()
        }, 1300)
        
        // Show recommendations
        handler.postDelayed({
            showRecommendations()
        }, 2000)
    }
    
    private fun setupStatusDisplay() {
        val hydrationPercent = hydrationLevel.roundToInt()

        if (isHydrated) {
            statusIcon.setImageResource(R.drawable.ic_water_drop)
            statusTitle.text = "Hydrated"
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(ContextCompat.getColor(this, R.color.hydrated_green))
            statusIcon.background = drawable
            statusTitle.setTextColor(ContextCompat.getColor(this, R.color.hydrated_green))
            hydrationProgressBar.setIndicatorColor(ContextCompat.getColor(this, R.color.hydrated_green))
        } else {
            statusIcon.setImageResource(R.drawable.ic_warning)
            statusTitle.text = "Dehydrated"
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(ContextCompat.getColor(this, R.color.dehydrated_red))
            statusIcon.background = drawable
            statusTitle.setTextColor(ContextCompat.getColor(this, R.color.dehydrated_red))
            hydrationProgressBar.setIndicatorColor(ContextCompat.getColor(this, R.color.dehydrated_red))
        }

        hydrationPercentage.text = "$hydrationPercent%"
    }
    
    private fun animateProgressBar() {
        val targetProgress = hydrationLevel.roundToInt()
        
        val progressAnimator = ValueAnimator.ofInt(0, targetProgress)
        progressAnimator.duration = 1500
        progressAnimator.interpolator = DecelerateInterpolator()
        
        progressAnimator.addUpdateListener { animator ->
            val progress = animator.animatedValue as Int
            hydrationProgressBar.setProgressCompat(progress, true)
            hydrationPercentage.text = "$progress%"
        }
        
        progressAnimator.start()
    }
    
    private fun showRecommendations() {
        val recommendations = getRecommendations()

        recommendations.forEachIndexed { index, recommendation ->
            handler.postDelayed({
                addRecommendationView(recommendation)
            }, index * 200L)
        }
    }
    
    private fun getRecommendations(): List<String> {
        return if (isHydrated) {
            // Hydrated recommendations
            listOf(
                "Your hydration levels look good.",
                "Continue drinking water regularly throughout the day.",
                "Increase intake during exercise or hot weather.",
                "Include water-rich fruits and vegetables in your diet.",
                "Keep a steady routine rather than drinking large amounts at once."
            )
        } else {
            // Dehydrated recommendations
            listOf(
                "You may be dehydrated. Increase your water intake.",
                "Drink water over the next hour and continue regularly.",
                "Set reminders to drink small amounts frequently.",
                "Limit caffeine and alcohol temporarily.",
                "If symptoms persist, consult a healthcare provider."
            )
        }
    }
    
    private fun addRecommendationView(recommendation: String) {
        val recommendationView = LayoutInflater.from(this)
            .inflate(R.layout.item_recommendation, recommendationsContainer, false)
        
        val textView = recommendationView.findViewById<TextView>(R.id.recommendationText)
        textView.text = recommendation
        
        // Start with invisible and scaled down
        recommendationView.alpha = 0f
        recommendationView.scaleX = 0.8f
        recommendationView.scaleY = 0.8f
        recommendationView.translationY = 30f
        
        recommendationsContainer.addView(recommendationView)
        
        // Animate in
        val animator = AnimatorSet().apply {
            playTogether(
                ObjectAnimator.ofFloat(recommendationView, "alpha", 0f, 1f),
                ObjectAnimator.ofFloat(recommendationView, "scaleX", 0.8f, 1f),
                ObjectAnimator.ofFloat(recommendationView, "scaleY", 0.8f, 1f),
                ObjectAnimator.ofFloat(recommendationView, "translationY", 30f, 0f)
            )
            duration = 400
            interpolator = DecelerateInterpolator()
        }
        animator.start()
    }
    
    private fun saveReport() {
        // TODO: Implement save report functionality
        Toast.makeText(this, "Report saved successfully!", Toast.LENGTH_SHORT).show()
    }
    
    private fun startNewTest() {
        val sessionId = "session_${System.currentTimeMillis()}"
        val intent = Intent(this, TestVideoActivity::class.java)
        intent.putExtra("sessionId", sessionId)
        intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        startActivity(intent)
        finish()
    }
    
    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacksAndMessages(null)
    }
}