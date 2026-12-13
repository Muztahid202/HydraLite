package com.example.myapplication

import android.content.Context
import android.net.Uri
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageButton
import android.widget.TextView
import android.widget.VideoView
import androidx.recyclerview.widget.RecyclerView
import java.io.File
import java.text.DecimalFormat
import kotlin.math.log10
import kotlin.math.pow

data class VideoItem(
    val file: File,
    val name: String,
    val size: String
)

class VideoAdapter(
    private val context: Context,
    private val videos: MutableList<VideoItem>,
    private val onDeleteClick: (VideoItem) -> Unit,
    private val bodyPart: String = ""
) : RecyclerView.Adapter<VideoAdapter.VideoViewHolder>() {

    class VideoViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val videoPreview: VideoView = view.findViewById(R.id.videoPreview)
        val videoName: TextView = view.findViewById(R.id.videoName)
        val videoSize: TextView = view.findViewById(R.id.videoSize)
        val deleteButton: ImageButton = view.findViewById(R.id.deleteButton)
    }

    override fun onViewRecycled(holder: VideoViewHolder) {
        super.onViewRecycled(holder)
        holder.videoPreview.stopPlayback()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VideoViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.video_item_layout, parent, false)
        return VideoViewHolder(view)
    }

    override fun onBindViewHolder(holder: VideoViewHolder, position: Int) {
        val videoItem = videos[position]
        
        holder.videoName.text = videoItem.name
        holder.videoSize.text = videoItem.size

        holder.videoPreview.visibility = View.VISIBLE
        holder.videoPreview.stopPlayback()
        holder.videoPreview.setBackgroundColor(0x00000000)
        
        // Set up video preview
        val uri = Uri.fromFile(videoItem.file)
        holder.videoPreview.setVideoURI(uri)
        
        // Optional: Set a thumbnail or start the video preview
        holder.videoPreview.setOnPreparedListener { mediaPlayer ->
            mediaPlayer.isLooping = true
            mediaPlayer.setVideoScalingMode(android.media.MediaPlayer.VIDEO_SCALING_MODE_SCALE_TO_FIT_WITH_CROPPING)
            mediaPlayer.setVolume(0f, 0f)
            holder.videoPreview.start()
        }

        holder.videoPreview.setOnErrorListener { _, what, extra ->
            android.util.Log.e("VideoAdapter", "Error playing video: what=$what, extra=$extra, file=${videoItem.file.absolutePath}")
            false
        }

        holder.videoPreview.setOnClickListener {
            if (holder.videoPreview.isPlaying) {
                holder.videoPreview.pause()
            } else {
                holder.videoPreview.start()
            }
        }
        
        // Handle delete button click
        holder.deleteButton.setOnClickListener {
            onDeleteClick(videoItem)
        }
    }

    override fun getItemCount(): Int = videos.size

    fun updateVideos(newVideos: List<VideoItem>) {
        videos.clear()
        videos.addAll(newVideos)
        notifyDataSetChanged()
    }

    fun removeVideo(videoItem: VideoItem) {
        val position = videos.indexOf(videoItem)
        if (position != -1) {
            videos.removeAt(position)
            notifyItemRemoved(position)
        }
    }

    companion object {
        fun formatFileSize(size: Long): String {
            if (size <= 0) return "0 B"
            val units = arrayOf("B", "KB", "MB", "GB", "TB")
            val digitGroups = (log10(size.toDouble()) / log10(1024.0)).toInt()
            return DecimalFormat("#,##0.#").format(size / 1024.0.pow(digitGroups.toDouble())) + " " + units[digitGroups]
        }
    }
}