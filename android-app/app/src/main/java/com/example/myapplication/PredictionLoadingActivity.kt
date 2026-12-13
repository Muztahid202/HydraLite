package com.example.myapplication

import android.animation.AnimatorSet
import android.animation.ObjectAnimator
import android.content.Intent
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.*
import kotlin.random.Random

class PredictionLoadingActivity : AppCompatActivity() {
    
    private lateinit var tipText: TextView
    private lateinit var tipIcon: ImageView
    private lateinit var tipCategory: TextView
    private lateinit var progressDots: LinearLayout
    private lateinit var loadingIcon: ImageView
    private lateinit var previousTipButton: MaterialButton
    private lateinit var nextTipButton: MaterialButton
    
    private var currentTipIndex = 0
    private lateinit var tipCarouselTips: List<HydrationTip>
    private val handler = Handler(Looper.getMainLooper())
    private var tipCarouselRunnable: Runnable? = null
    private val tipAutoAdvanceMs = 5000L
    
    // Session data
    private lateinit var sessionId: String
    
    private val coroutineScope = CoroutineScope(Dispatchers.Main + SupervisorJob())
    
    // Dehydration tips data
    private val hydrationTips = listOf(
        HydrationTip(
            "Your body is 60% water. Even mild dehydration can affect your mood and energy levels!",
            "Health Fact",
            R.drawable.ic_water_drop,
            R.color.primary_blue
        ),
        HydrationTip(
            "Drink 8 glasses of water daily. Your kidneys process about 120-150 quarts of fluid every day!",
            "Daily Tip",
            R.drawable.ic_local_drink,
            R.color.secondary_teal
        ),
        HydrationTip(
            "Dark yellow urine? You might be dehydrated. Pale yellow indicates good hydration!",
            "Warning Sign",
            R.drawable.ic_warning,
            R.color.warning_orange
        ),
        HydrationTip(
            "Feeling thirsty means you're already 1-2% dehydrated. Don't wait for thirst!",
            "Early Warning",
            R.drawable.ic_alarm,
            R.color.error_red
        ),
        HydrationTip(
            "Water helps regulate body temperature, lubricates joints, and transports nutrients.",
            "Body Function",
            R.drawable.ic_favorite,
            R.color.hydrated_green
        ),
        HydrationTip(
            "Dehydration can cause headaches, fatigue, dizziness, and reduced cognitive function.",
            "Symptoms",
            R.drawable.ic_healing,
            R.color.dehydrated_red
        ),
        HydrationTip(
            "Fruits and vegetables contain water too! Watermelon is 92% water, cucumber is 95%!",
            "Food Fact",
            R.drawable.ic_eco,
            R.color.success_color
        ),
        HydrationTip(
            "Exercise increases water needs. Drink 17-20oz of water 2-3 hours before exercising!",
            "Exercise Tip",
            R.drawable.ic_fitness_center,
            R.color.secondary_orange
        ),
        HydrationTip(
            "Your brain is 75% water. Proper hydration improves focus and mental performance!",
            "Brain Health",
            R.drawable.ic_psychology,
            R.color.primary_purple
        ),
        HydrationTip(
            "Caffeine and alcohol can be dehydrating. Balance them with extra water intake!",
            "Balance Tip",
            R.drawable.ic_balance,
            R.color.warning_amber
        )
    )
    
    data class HydrationTip(
        val text: String,
        val category: String,
        val iconRes: Int,
        val colorRes: Int
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_prediction_loading)
        
        // Get session data
        sessionId = intent.getStringExtra("sessionId") ?: "default_session"

        tipCarouselTips = hydrationTips.shuffled(Random(System.currentTimeMillis()))

        initializeViews()
        setupProgressDots()
        setupTipNavigation()
        startLoadingAnimation()
        startTipCarousel()

        // Run pipeline immediately; tips carousel continues while processing runs in background
        finishPredictionAndShowResult()
    }
    
    private fun initializeViews() {
        tipText = findViewById(R.id.tipText)
        tipIcon = findViewById(R.id.tipIcon)
        tipCategory = findViewById(R.id.tipCategory)
        progressDots = findViewById(R.id.progressDots)
        loadingIcon = findViewById(R.id.loadingIcon)
        previousTipButton = findViewById(R.id.previousTipButton)
        nextTipButton = findViewById(R.id.nextTipButton)
    }

    private fun setupTipNavigation() {
        previousTipButton.setOnClickListener {
            showPreviousTip()
            scheduleNextAutoTip()
        }
        nextTipButton.setOnClickListener {
            showNextTip()
            scheduleNextAutoTip()
        }
    }
    
    private fun setupProgressDots() {
        progressDots.removeAllViews()
        
        for (i in tipCarouselTips.indices) {
            val dot = View(this)
            val size = resources.getDimensionPixelSize(R.dimen.dot_size)
            val margin = resources.getDimensionPixelSize(R.dimen.dot_margin)
            
            val layoutParams = LinearLayout.LayoutParams(size, size)
            layoutParams.setMargins(margin, 0, margin, 0)
            dot.layoutParams = layoutParams
            
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(
                if (i == 0) ContextCompat.getColor(this, R.color.primary_blue)
                else ContextCompat.getColor(this, R.color.text_secondary)
            )
            dot.background = drawable
            
            progressDots.addView(dot)
        }
    }
    
    private fun updateProgressDots(activeIndex: Int) {
        for (i in 0 until progressDots.childCount) {
            val dot = progressDots.getChildAt(i)
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(
                if (i == activeIndex) ContextCompat.getColor(this, R.color.primary_blue)
                else ContextCompat.getColor(this, R.color.text_secondary)
            )
            dot.background = drawable
        }
    }
    
    private fun startLoadingAnimation() {
        val rotationAnimator = ObjectAnimator.ofFloat(loadingIcon, "rotation", 0f, 360f)
        rotationAnimator.duration = 2000
        rotationAnimator.repeatCount = ObjectAnimator.INFINITE
        rotationAnimator.interpolator = AccelerateDecelerateInterpolator()
        rotationAnimator.start()
    }
    
    private fun startTipCarousel() {
        currentTipIndex = 0
        showTip(currentTipIndex, animate = false)
        scheduleNextAutoTip()
    }

    private fun scheduleNextAutoTip() {
        tipCarouselRunnable?.let { handler.removeCallbacks(it) }
        tipCarouselRunnable = Runnable {
            if (isFinishing) return@Runnable
            showNextTip()
            scheduleNextAutoTip()
        }
        handler.postDelayed(tipCarouselRunnable!!, tipAutoAdvanceMs)
    }

    private fun showNextTip() {
        currentTipIndex = (currentTipIndex + 1) % tipCarouselTips.size
        showTip(currentTipIndex)
    }

    private fun showPreviousTip() {
        currentTipIndex = if (currentTipIndex == 0) {
            tipCarouselTips.size - 1
        } else {
            currentTipIndex - 1
        }
        showTip(currentTipIndex)
    }
    
    private fun showTip(index: Int, animate: Boolean = true) {
        val tip = tipCarouselTips[index]
        findViewById<android.widget.ScrollView>(R.id.tipScrollView).scrollTo(0, 0)

        if (!animate) {
            applyTipContent(tip, index)
            return
        }
        
        // Fade out animation
        val fadeOut = AnimatorSet().apply {
            playTogether(
                ObjectAnimator.ofFloat(tipText, "alpha", 1f, 0f),
                ObjectAnimator.ofFloat(tipIcon, "alpha", 1f, 0f),
                ObjectAnimator.ofFloat(tipCategory, "alpha", 1f, 0f),
                ObjectAnimator.ofFloat(tipText, "translationY", 0f, -50f),
                ObjectAnimator.ofFloat(tipIcon, "scaleX", 1f, 0.8f),
                ObjectAnimator.ofFloat(tipIcon, "scaleY", 1f, 0.8f)
            )
            duration = 300
            interpolator = AccelerateDecelerateInterpolator()
        }
        
        fadeOut.addListener(object : android.animation.AnimatorListenerAdapter() {
            override fun onAnimationEnd(animation: android.animation.Animator) {
                applyTipContent(tip, index)

                // Fade in animation
                val fadeIn = AnimatorSet().apply {
                    playTogether(
                        ObjectAnimator.ofFloat(tipText, "alpha", 0f, 1f),
                        ObjectAnimator.ofFloat(tipIcon, "alpha", 0f, 1f),
                        ObjectAnimator.ofFloat(tipCategory, "alpha", 0f, 1f),
                        ObjectAnimator.ofFloat(tipText, "translationY", 50f, 0f),
                        ObjectAnimator.ofFloat(tipIcon, "scaleX", 1.2f, 1f),
                        ObjectAnimator.ofFloat(tipIcon, "scaleY", 1.2f, 1f)
                    )
                    duration = 500
                    interpolator = AccelerateDecelerateInterpolator()
                }
                fadeIn.start()
            }
        })
        
        fadeOut.start()
    }

    private fun applyTipContent(tip: HydrationTip, index: Int) {
        tipText.text = tip.text
        tipCategory.text = tip.category
        tipIcon.setImageResource(tip.iconRes)

        val backgroundDrawable = GradientDrawable()
        backgroundDrawable.shape = GradientDrawable.OVAL
        backgroundDrawable.setColor(ContextCompat.getColor(this, tip.colorRes))
        tipIcon.background = backgroundDrawable

        updateProgressDots(index)
    }
    
    private fun finishPredictionAndShowResult() {
        // Run actual model prediction
        coroutineScope.launch {
            try {
                // Use session_$sessionId format to match folder structure
                val folderName = "session_$sessionId"
                
                // Run model prediction on background thread
                val result = withContext(Dispatchers.IO) {
                    val helper = VeinProcessingHelper(this@PredictionLoadingActivity)
                    helper.runDetection(folderName)
                }
                
                val confidenceScore = result.confidence
                val hydrationLevel = result.hydrationLevelPercent
                
                val status = if (result.isHydrated) "Hydrated" else "Dehydrated"
                
                Log.i(
                    "PredictionLoading",
                    "Pipeline timing — total=${result.totalPipelineTimeMs}ms | " +
                        "warm-up=${result.pythonWarmupTimeMs}ms | " +
                        "phase1_frames=${result.frameExtractionTimeMs}ms | " +
                        "phase2_roi=${result.roiExtractionTimeMs}ms | " +
                        "phase3_segmentation=${result.preprocessingROITimeMs}ms | " +
                        "phase4_features=${result.featureExtractionTimeMs}ms | " +
                        "phase5_inference=${result.modelTimeMs}ms"
                )
                Log.d(
                    "PredictionLoading",
                    "Folder: $folderName, P(dehydrated)=${result.probDehydrated}, " +
                        "Hydration: $hydrationLevel%, Confidence: $confidenceScore, Status: $status"
                )
                
                // Launch result activity
                val intent = Intent(this@PredictionLoadingActivity, HydrationResultActivity::class.java)
                intent.putExtra("sessionId", sessionId)
                intent.putExtra("hydrationLevel", hydrationLevel)
                intent.putExtra("confidence", confidenceScore)
                intent.putExtra("status", status)
                intent.putExtra("isHydrated", result.isHydrated)
                
                startActivity(intent)
                finish()
                
            } catch (e: Exception) {
                Log.e("PredictionLoading", "Error running model prediction", e)
                // Show error and go back
                runOnUiThread {
                    android.widget.Toast.makeText(
                        this@PredictionLoadingActivity,
                        "Error running prediction: ${e.message}",
                        android.widget.Toast.LENGTH_LONG
                    ).show()
                    finish()
                }
            }
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        tipCarouselRunnable?.let { handler.removeCallbacks(it) }
        handler.removeCallbacksAndMessages(null)
        coroutineScope.cancel()
    }
}