package com.una.neuroscan

import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    private val imgSize = 128
    // Mismo orden que en el entrenamiento: glioma, meningioma, notumor, pituitary
    private val clases = arrayOf("Glioma", "Meningioma", "Sin tumor", "Tumor pituitario")
    private val colorFuerte = intArrayOf(R.color.glioma, R.color.meningioma,
        R.color.sin_tumor, R.color.pituitario)
    private val colorClaro = intArrayOf(R.color.glioma_claro, R.color.meningioma_claro,
        R.color.sin_tumor_claro, R.color.pituitario_claro)
    private val colorTexto = intArrayOf(R.color.glioma_texto, R.color.meningioma_texto,
        R.color.sin_tumor_texto, R.color.pituitario_texto)

    private lateinit var interprete: Interpreter
    private lateinit var pantallaInicio: View
    private lateinit var pantallaResultado: View
    private lateinit var txtSubtitulo: TextView
    private lateinit var imgOriginal: ImageView
    private lateinit var imgProcesada: ImageView
    private lateinit var barraColor: View
    private lateinit var txtClase: TextView
    private lateinit var txtConfianza: TextView
    private lateinit var txtNivel: TextView
    private lateinit var contenedorBarras: LinearLayout
    private lateinit var volverAtras: OnBackPressedCallback

    private val elegirImagen =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) {
                try {
                    analizar(leerBitmap(uri))
                } catch (e: Exception) {
                    aviso("No se pudo abrir la imagen.")
                }
            }
        }

    private val tomarFoto =
        registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bmp ->
            if (bmp != null) analizar(bmp.copy(Bitmap.Config.ARGB_8888, true))
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)

        // Respeta la barra de estado y la barra de navegación del celular
        val raiz = findViewById<View>(R.id.main)
        val encabezado = findViewById<View>(R.id.encabezado)
        val padTop = encabezado.paddingTop
        ViewCompat.setOnApplyWindowInsetsListener(raiz) { v, insets ->
            val barras = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            encabezado.updatePadding(top = padTop + barras.top)
            v.updatePadding(bottom = barras.bottom)
            insets
        }

        pantallaInicio = findViewById(R.id.pantallaInicio)
        pantallaResultado = findViewById(R.id.pantallaResultado)
        txtSubtitulo = findViewById(R.id.txtSubtitulo)
        imgOriginal = findViewById(R.id.imgOriginal)
        imgProcesada = findViewById(R.id.imgProcesada)
        barraColor = findViewById(R.id.barraColor)
        txtClase = findViewById(R.id.txtClase)
        txtConfianza = findViewById(R.id.txtConfianza)
        txtNivel = findViewById(R.id.txtNivel)
        contenedorBarras = findViewById(R.id.contenedorBarras)

        if (!OpenCVLoader.initLocal()) aviso("No se pudo iniciar OpenCV")
        interprete = Interpreter(cargarModelo("cnn_tumores.tflite"))

        findViewById<MaterialButton>(R.id.btnGaleria).setOnClickListener {
            elegirImagen.launch("image/*")
        }
        findViewById<MaterialButton>(R.id.btnCamara).setOnClickListener {
            tomarFoto.launch(null)
        }
        findViewById<MaterialButton>(R.id.btnOtra).setOnClickListener { verInicio() }

        // El botón "atrás" del celular regresa a la pantalla de inicio
        volverAtras = object : OnBackPressedCallback(false) {
            override fun handleOnBackPressed() = verInicio()
        }
        onBackPressedDispatcher.addCallback(this, volverAtras)
    }

    private fun color(id: Int) = ContextCompat.getColor(this, id)
    private fun aviso(t: String) = Toast.makeText(this, t, Toast.LENGTH_LONG).show()

    private fun verInicio() {
        pantallaResultado.visibility = View.GONE
        pantallaInicio.visibility = View.VISIBLE
        txtSubtitulo.text = "Clasificación de tumores cerebrales"
        volverAtras.isEnabled = false
    }

    private fun verResultado() {
        pantallaInicio.visibility = View.GONE
        pantallaResultado.visibility = View.VISIBLE
        txtSubtitulo.text = "Resultado del análisis"
        volverAtras.isEnabled = true
    }

    private fun cargarModelo(nombre: String): MappedByteBuffer {
        val fd = assets.openFd(nombre)
        val canal = FileInputStream(fd.fileDescriptor).channel
        return canal.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }

    private fun leerBitmap(uri: Uri): Bitmap {
        val bmp = if (Build.VERSION.SDK_INT >= 28) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) { d, _, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(contentResolver, uri)
        }
        return bmp.copy(Bitmap.Config.ARGB_8888, true)
    }

    // Grises -> recorte del cerebro -> 128x128 (igual que preprocesar_array del notebook)
    private fun preprocesar(bmp: Bitmap): Mat {
        val rgba = Mat()
        Utils.bitmapToMat(bmp, rgba)
        val gris = Mat()
        Imgproc.cvtColor(rgba, gris, Imgproc.COLOR_RGBA2GRAY)

        val suave = Mat()
        Imgproc.GaussianBlur(gris, suave, Size(5.0, 5.0), 0.0)
        val mascara = Mat()
        Imgproc.threshold(suave, mascara, 45.0, 255.0, Imgproc.THRESH_BINARY)
        Imgproc.erode(mascara, mascara, Mat(), Point(-1.0, -1.0), 2)
        Imgproc.dilate(mascara, mascara, Mat(), Point(-1.0, -1.0), 2)

        val contornos = ArrayList<MatOfPoint>()
        Imgproc.findContours(mascara, contornos, Mat(),
            Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

        var recorte = gris
        if (contornos.isNotEmpty()) {
            val mayor = contornos.maxByOrNull { Imgproc.contourArea(it) }!!
            val r = Imgproc.boundingRect(mayor)
            if (r.width * r.height >= 0.10 * gris.total()) recorte = Mat(gris, r)
        }
        val salida = Mat()
        Imgproc.resize(recorte, salida, Size(imgSize.toDouble(), imgSize.toDouble()),
            0.0, 0.0, Imgproc.INTER_AREA)
        return salida
    }

    // Imagen 128x128 -> tensor [1,128,128,1] con valores entre 0 y 1
    private fun aTensor(img: Mat): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * imgSize * imgSize)
            .order(ByteOrder.nativeOrder())
        val pixeles = ByteArray(imgSize * imgSize)
        img.get(0, 0, pixeles)
        for (p in pixeles) buffer.putFloat((p.toInt() and 0xFF) / 255f)
        buffer.rewind()
        return buffer
    }

    private fun analizar(original: Bitmap) {
        try {
            imgOriginal.setImageBitmap(original)
            val proc = preprocesar(original)
            val bmpProc = Bitmap.createBitmap(imgSize, imgSize, Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(proc, bmpProc)
            imgProcesada.setImageBitmap(bmpProc)

            val salida = Array(1) { FloatArray(clases.size) }
            interprete.run(aTensor(proc), salida)
            mostrar(salida[0])
            verResultado()
        } catch (e: Exception) {
            aviso("No se pudo analizar la imagen.")
        }
    }

    private fun mostrar(p: FloatArray) {
        val k = p.indices.maxByOrNull { p[it] }!!
        txtClase.text = clases[k]
        txtClase.setTextColor(color(colorTexto[k]))
        barraColor.setBackgroundColor(color(colorFuerte[k]))
        txtConfianza.text = "%.1f%%".format(p[k] * 100)

        val (nivel, fondo, letra) = when {
            p[k] >= 0.85f -> Triple("Confianza alta", R.color.sin_tumor_claro, R.color.sin_tumor_texto)
            p[k] >= 0.60f -> Triple("Confianza media", R.color.aviso_fondo, R.color.aviso_texto)
            else -> Triple("Confianza baja: revisar", R.color.pituitario_claro, R.color.pituitario_texto)
        }
        txtNivel.text = nivel
        txtNivel.backgroundTintList = ColorStateList.valueOf(color(fondo))
        txtNivel.setTextColor(color(letra))

        // Barras de probabilidad, de mayor a menor, con el color de cada clase
        contenedorBarras.removeAllViews()
        val dp = resources.displayMetrics.density
        for (i in p.indices.sortedByDescending { p[it] }) {
            val fila = LinearLayout(this)
            fila.orientation = LinearLayout.HORIZONTAL
            fila.setPadding(0, (12 * dp).toInt(), 0, (5 * dp).toInt())

            val nombre = TextView(this)
            nombre.text = clases[i]
            nombre.textSize = 13f
            nombre.setTextColor(color(R.color.texto))
            nombre.layoutParams = LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)

            val valor = TextView(this)
            valor.text = "%.1f%%".format(p[i] * 100)
            valor.textSize = 13f
            valor.setTextColor(color(R.color.texto_suave))

            fila.addView(nombre)
            fila.addView(valor)

            val barra = LinearProgressIndicator(this)
            barra.max = 1000
            barra.trackThickness = (8 * dp).toInt()
            barra.trackCornerRadius = (4 * dp).toInt()
            barra.setIndicatorColor(color(colorFuerte[i]))
            barra.trackColor = color(colorClaro[i])

            contenedorBarras.addView(fila)
            contenedorBarras.addView(barra)
            barra.setProgressCompat((p[i] * 1000).toInt(), true)   // barra animada
        }
    }

    override fun onDestroy() {
        interprete.close()
        super.onDestroy()
    }
}
