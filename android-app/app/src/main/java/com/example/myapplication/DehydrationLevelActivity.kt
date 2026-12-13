package com.example.myapplication

import android.content.Intent
import android.os.Bundle
import android.view.MenuItem
import android.widget.Button
import android.widget.Toolbar
import androidx.appcompat.app.AppCompatActivity

class DehydrationLevelActivity : AppCompatActivity() {
    private lateinit var name: String
    private lateinit var userId: String

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_dehydration_level)

        val toolbar: androidx.appcompat.widget.Toolbar? = findViewById(R.id.toolbar)
        setSupportActionBar(toolbar)
        // Enable the back arrow
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        supportActionBar?.setDisplayShowHomeEnabled(true)


        name = intent.getStringExtra("name")!!
        userId = intent.getStringExtra("userId")!!

        findViewById<Button>(R.id.hydratedBtn).setOnClickListener { goToNext("hydrated") }
        findViewById<Button>(R.id.mildBtn).setOnClickListener { goToNext("mild_dehydration") }
        findViewById<Button>(R.id.severeBtn).setOnClickListener { goToNext("severe_dehydration") }
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        if (item.itemId == android.R.id.home) {
            finish() // go back to previous activity
            return true
        }
        return super.onOptionsItemSelected(item)
    }

    private fun goToNext(level: String) {
        val intent = Intent(this, BodyPartActivity::class.java)
        intent.putExtra("name", name)
        intent.putExtra("userId", userId)
        intent.putExtra("level", level)
        startActivity(intent)
    }
}
