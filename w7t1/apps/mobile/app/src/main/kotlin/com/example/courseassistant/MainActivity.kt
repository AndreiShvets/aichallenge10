package com.example.courseassistant

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.courseassistant.data.DeviceId
import com.example.courseassistant.ui.ChatScreen
import com.example.courseassistant.ui.ChatViewModel
import com.example.courseassistant.ui.CourseAssistantTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            CourseAssistantTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    // viewModel() переживает поворот экрана: диалог и идущий запрос не теряются.
                    ChatScreen(
                        viewModel = viewModel(key = "chat") { ChatViewModel(clientId = DeviceId.get(applicationContext)) },
                    )
                }
            }
        }
    }
}
