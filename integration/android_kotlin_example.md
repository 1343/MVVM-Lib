# Android (Kotlin) – Call the `/predict` API

This example uploads a photo to the FastAPI server and receives detections (boxes + labels).

## Gradle dependency

```gradle
implementation("com.squareup.okhttp3:okhttp:4.12.0")
```

## Kotlin code

```kotlin
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import java.io.File

data class PredictResponse(
    val detections: List<Detection>,
    val image: ImageInfo
) {
    data class ImageInfo(val width: Int, val height: Int)
    data class Detection(
        val box: Box,
        val confidence: Double,
        val class_id: Int,
        val class_name: String
    ) {
        data class Box(val x1: Double, val y1: Double, val x2: Double, val y2: Double)
    }
}

fun uploadForDetection(serverBaseUrl: String, imageFile: File): String {
    val client = OkHttpClient()

    val mediaType = "image/jpeg".toMediaType()
    val fileBody = imageFile.asRequestBody(mediaType)

    val formBody = MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart("file", imageFile.name, fileBody)
        .build()

    val req = Request.Builder()
        .url("$serverBaseUrl/predict")
        .post(formBody)
        .build()

    client.newCall(req).execute().use { resp ->
        if (!resp.isSuccessful) error("HTTP ${resp.code}: ${resp.body?.string()}")
        return resp.body?.string() ?: error("Empty response body")
    }
}
```

## Drawing boxes

The API returns pixel coordinates in the uploaded image’s coordinate space (`image.width/height`).
You can scale those to your `ImageView`/Canvas size and draw rectangles + labels.
