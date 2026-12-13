package com.example.myapplication

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import androidx.appcompat.app.AppCompatActivity

class StartActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_start)

        val getStartedButton = findViewById<Button>(R.id.getStartedButton)
        // #region agent log
        DebugLogger.log(
            hypothesisId = "H2_startFlow",
            location = "StartActivity.kt:onCreate",
            message = "getStartedButton_bound",
            data = mapOf("found" to (getStartedButton != null))
        )
        // #endregion

        getStartedButton.setOnClickListener {
            // #region agent log
            DebugLogger.log(
                hypothesisId = "H2_startFlow",
                location = "StartActivity.kt:onClick_getStarted",
                message = "start_assessment_triggered"
            )
            // #endregion

            val sessionId = "session_${System.currentTimeMillis()}"
            val intent = Intent(this, TestVideoActivity::class.java)
            intent.putExtra("sessionId", sessionId)
            startActivity(intent)
        }
    }
}
