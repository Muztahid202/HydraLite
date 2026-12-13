package com.example.myapplication

import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/**
 * Minimal debug logger for verifying "UI-only" changes didn't break critical operations.
 * Sends a small JSON payload to the local debug ingest endpoint configured by the system.
 */
object DebugLogger {
    private const val ENDPOINT =
        "http://127.0.0.1:7655/ingest/4ddeac76-ac0d-4676-9853-78d2f6972137"
    private const val SESSION_ID = "4440f0"

    fun log(hypothesisId: String, location: String, message: String, data: Map<String, Any?> = emptyMap()) {
        try {
            val payload = JSONObject().apply {
                put("sessionId", SESSION_ID)
                put("id", "log_${System.currentTimeMillis()}")
                put("timestamp", System.currentTimeMillis())
                put("runId", "debug_ui_check")
                put("hypothesisId", hypothesisId)
                put("location", location)
                put("message", message)
                put("data", JSONObject().also { obj ->
                    data.forEach { (k, v) ->
                        // JSONObject doesn't accept null values; skip them instead.
                        if (v != null) obj.put(k, v)
                    }
                })
            }

            val conn = (URL(ENDPOINT).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("X-Debug-Session-Id", SESSION_ID)
                doOutput = true
                connectTimeout = 800
                readTimeout = 800
            }

            conn.outputStream.use { os ->
                os.write(payload.toString().toByteArray(Charsets.UTF_8))
            }

            // Fire-and-forget: ignore response body.
            conn.responseCode
        } catch (_: Exception) {
            // Intentionally swallow exceptions; debug instrumentation must not affect app behavior.
        }
    }
}

