"""
════════════════════════════════════════════════════════════════
  COMPRESIÓN DE IMÁGENES CON TRANSFORMADA DE FOURIER 2D
  Aplicación educativa e interactiva — Streamlit
════════════════════════════════════════════════════════════════
Autor  : Ingeniero Senior Python / DSP
Stack  : streamlit · numpy · matplotlib · pillow
Uso    : streamlit run app.py
"""

# ─────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────
import io
import time
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from PIL import Image


# ═════════════════════════════════════════════════════════════
#  CONFIGURACIÓN DE PÁGINA
# ═════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="FFT Image Compression",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  CSS PERSONALIZADO — Tema oscuro científico
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Importar fuentes ── */
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@300;400;600;700&display=swap');

  /* ── Variables de color ── */
  :root {
    --bg-primary:   #0a0e1a;
    --bg-card:      #111827;
    --bg-card2:     #1a2235;
    --accent-cyan:  #00d4ff;
    --accent-green: #00ff9d;
    --accent-amber: #ffb300;
    --accent-pink:  #ff4da6;
    --text-main:    #e8edf5;
    --text-muted:   #8892a4;
    --border:       #1e2d45;
  }

  /* ── Fondo global ── */
  .stApp { background-color: var(--bg-primary); color: var(--text-main); }
  section[data-testid="stSidebar"] { background-color: #0d1525; border-right: 1px solid var(--border); }

  /* ── Tipografía ── */
  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
  code, pre, .stCode { font-family: 'JetBrains Mono', monospace; }

  /* ── Hero banner ── */
  .hero {
    background: linear-gradient(135deg, #0d1f3c 0%, #0a1628 50%, #0d1f3c 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse 60% 80% at 80% 50%, rgba(0,212,255,0.07), transparent);
    pointer-events: none;
  }
  .hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.1rem; font-weight: 700;
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-green));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.2;
  }
  .hero-subtitle {
    color: var(--text-muted); font-size: 1rem;
    margin-top: 0.6rem; margin-bottom: 0;
  }
  .hero-badge {
    display: inline-block; padding: 0.2rem 0.75rem;
    background: rgba(0,212,255,0.1); border: 1px solid rgba(0,212,255,0.3);
    border-radius: 20px; font-size: 0.75rem; color: var(--accent-cyan);
    margin-top: 1rem; font-family: 'JetBrains Mono', monospace;
  }

  /* ── Tarjetas de sección ── */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
  }
  .card-accent { border-left: 3px solid var(--accent-cyan); }

  /* ── Títulos de sección ── */
  .section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.15em;
    color: var(--accent-cyan); text-transform: uppercase;
    margin: 0 0 0.3rem 0;
  }
  .section-heading {
    font-size: 1.3rem; font-weight: 600;
    color: var(--text-main); margin: 0 0 1rem 0;
  }

  /* ── Métricas personalizadas ── */
  .metric-grid { display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 1rem; }
  .metric-box {
    flex: 1; min-width: 120px;
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
  }
  .metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.1em;
    margin-bottom: 0.3rem;
  }
  .metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem; font-weight: 700;
    color: var(--accent-cyan);
  }
  .metric-unit { font-size: 0.7rem; color: var(--text-muted); margin-top: 0.1rem; }

  /* ── Cajas educativas ── */
  .info-box {
    background: rgba(0,212,255,0.05);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 8px; padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    font-size: 0.88rem; color: var(--text-muted); line-height: 1.6;
  }
  .info-box strong { color: var(--accent-cyan); }
  .warn-box {
    background: rgba(255,179,0,0.06);
    border: 1px solid rgba(255,179,0,0.25);
    border-radius: 8px; padding: 1rem 1.2rem;
    margin: 0.8rem 0; font-size: 0.88rem;
    color: var(--text-muted); line-height: 1.6;
  }
  .warn-box strong { color: var(--accent-amber); }
  .math-box {
    background: rgba(0,255,157,0.04);
    border: 1px solid rgba(0,255,157,0.2);
    border-radius: 8px; padding: 1rem 1.2rem;
    margin: 0.8rem 0; font-size: 0.88rem;
    color: var(--text-muted); line-height: 1.6;
    font-family: 'JetBrains Mono', monospace;
  }
  .math-box strong { color: var(--accent-green); }

  /* ── Separador ── */
  .divider {
    border: none; border-top: 1px solid var(--border);
    margin: 2rem 0;
  }

  /* ── Sidebar ── */
  .sidebar-label {
    font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.1em;
    color: var(--text-muted); margin-bottom: 0.3rem;
  }

  /* ── Streamlit overrides ── */
  .stSlider > div { color: var(--accent-cyan); }
  .stButton > button {
    background: linear-gradient(135deg, #004d66, #006680);
    color: var(--accent-cyan); border: 1px solid var(--accent-cyan);
    border-radius: 8px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem; font-weight: 700; letter-spacing: 0.05em;
    padding: 0.6rem 1.5rem; transition: all 0.2s;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #006680, #0099cc);
    transform: translateY(-1px); box-shadow: 0 4px 15px rgba(0,212,255,0.3);
  }
  div[data-testid="stExpander"] {
    border: 1px solid var(--border); border-radius: 10px;
    background: var(--bg-card);
  }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
#  FUNCIONES DE PROCESAMIENTO — NÚCLEO MATEMÁTICO
# ═════════════════════════════════════════════════════════════

def cargar_imagen_gris(archivo) -> np.ndarray:
    """
    Carga una imagen subida por el usuario y la convierte a escala de grises.

    Args:
        archivo: Objeto de archivo de Streamlit (UploadedFile).
    Returns:
        Array NumPy 2D con valores float64 en [0, 255].
    """
    img = Image.open(archivo).convert("L")   # "L" = luminance (gris)
    return np.array(img, dtype=np.float64)


def calcular_fft(imagen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula la Transformada Discreta de Fourier 2D y la centra.

    La FFT2 descompone la imagen en sus componentes de frecuencia espacial.
    - fftshift mueve la componente DC (frecuencia cero) al centro.

    Args:
        imagen: Array 2D de la imagen en escala de grises.
    Returns:
        Tupla (fft_shift, magnitud_log):
          - fft_shift: Espectro complejo centrado.
          - magnitud_log: log(1 + |F|) para visualización.
    """
    fft2        = np.fft.fft2(imagen)           # Transformada compleja
    fft_shift   = np.fft.fftshift(fft2)         # Centrar componente DC
    magnitud    = np.abs(fft_shift)             # Módulo del número complejo
    magnitud_log = np.log1p(magnitud)           # log(1+x) para visualizar
    return fft_shift, magnitud_log


def comprimir_fft(fft_shift: np.ndarray, porcentaje: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Comprime la imagen conservando solo el 'porcentaje' de coeficientes
    de mayor magnitud en el dominio de frecuencias.

    Estrategia:
      1. Calcular la magnitud de cada coeficiente.
      2. Ordenar y encontrar el umbral para el percentil requerido.
      3. Crear una máscara binaria que conserve los más grandes.
      4. Aplicar la máscara y reconstruir con IFFT.

    Args:
        fft_shift  : Espectro FFT centrado (complejo).
        porcentaje : Fracción de coeficientes a conservar (0 < p ≤ 100).
    Returns:
        Tupla (imagen_reconstruida, mascara, fft_comprimido):
          - imagen_reconstruida: Imagen en [0,255] float64.
          - mascara: Array binario 2D (1=conservado, 0=eliminado).
          - fft_comprimido: Espectro filtrado (para visualización).
    """
    # Magnitudes de todos los coeficientes
    magnitudes = np.abs(fft_shift)

    # Umbral: conservar el top-porcentaje% por magnitud
    umbral = np.percentile(magnitudes, 100.0 - porcentaje)

    # Máscara binaria
    mascara = (magnitudes >= umbral).astype(np.float64)

    # Aplicar máscara al espectro
    fft_comprimido = fft_shift * mascara

    # Reconstrucción: IFFT inversa y descentrado
    fft_ishift     = np.fft.ifftshift(fft_comprimido)
    img_reconstruida = np.fft.ifft2(fft_ishift)
    img_reconstruida = np.abs(img_reconstruida)                    # Parte real
    img_reconstruida = np.clip(img_reconstruida, 0, 255)           # Rango válido

    return img_reconstruida, mascara, fft_comprimido


def calcular_metricas(original: np.ndarray, reconstruida: np.ndarray, porcentaje: float) -> dict:
    """
    Calcula métricas cuantitativas de calidad de la compresión.

    MSE  = Error cuadrático medio entre píxeles.
    PSNR = 20·log10(255 / √MSE)  — mide calidad en dB.
           > 40 dB : excelente  |  30-40 dB : buena  |  < 30 dB : visible

    Args:
        original     : Imagen original float64.
        reconstruida : Imagen reconstruida float64.
        porcentaje   : % de frecuencias conservadas.
    Returns:
        Diccionario con MSE, PSNR, coefs_eliminados, pct_compresion.
    """
    mse = np.mean((original - reconstruida) ** 2)

    if mse < 1e-10:
        psnr = float("inf")
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))

    total_coefs    = original.size
    conservados    = int(total_coefs * porcentaje / 100.0)
    eliminados     = total_coefs - conservados
    pct_compresion = 100.0 - porcentaje   # simplificación ilustrativa

    return {
        "MSE"               : mse,
        "PSNR"              : psnr,
        "total_coefs"       : total_coefs,
        "conservados"       : conservados,
        "eliminados"        : eliminados,
        "pct_compresion"    : pct_compresion,
    }


# ═════════════════════════════════════════════════════════════
#  FUNCIONES DE VISUALIZACIÓN — MATPLOTLIB
# ═════════════════════════════════════════════════════════════

# Paleta global para consistencia visual
CMAP_IMAGEN  = "gray"
CMAP_FFT     = "inferno"
CMAP_MASCARA = "Blues"
CMAP_ERROR   = "hot"
BG_COLOR     = "#0a0e1a"
TEXT_COLOR   = "#8892a4"
ACCENT       = "#00d4ff"


def _estilo_ax(ax, titulo: str, subtitulo: str = ""):
    """Aplica estilo oscuro consistente a un eje matplotlib."""
    ax.set_facecolor(BG_COLOR)
    ax.set_title(titulo, color=ACCENT, fontsize=9, fontweight="bold",
                 fontfamily="monospace", pad=6)
    if subtitulo:
        ax.text(0.5, -0.04, subtitulo, transform=ax.transAxes,
                ha="center", va="top", fontsize=7, color=TEXT_COLOR,
                style="italic", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2d45")


def figura_espectro(imagen_gris: np.ndarray, fft_shift: np.ndarray,
                    magnitud_log: np.ndarray) -> plt.Figure:
    """
    Genera figura con 3 paneles: imagen original, magnitud FFT, escala log.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor(BG_COLOR)
    fig.subplots_adjust(wspace=0.05, left=0.02, right=0.98, top=0.88, bottom=0.12)

    # Panel 1 — Imagen original en gris
    axes[0].imshow(imagen_gris, cmap=CMAP_IMAGEN, aspect="auto")
    _estilo_ax(axes[0], "[ I ] IMAGEN ORIGINAL",
               "Dominio espacial: intensidad de píxel")

    # Panel 2 — Magnitud del espectro
    im2 = axes[1].imshow(np.abs(fft_shift), cmap=CMAP_FFT,
                          norm=LogNorm(vmin=1), aspect="auto")
    _estilo_ax(axes[1], "[ F ] ESPECTRO FFT2D (magnitud)",
               "Dominio de frecuencias — LogNorm para visibilidad")
    cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.02)
    cb2.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=7)

    # Panel 3 — Escala logarítmica
    im3 = axes[2].imshow(magnitud_log, cmap=CMAP_FFT, aspect="auto")
    _estilo_ax(axes[2], "[ log(1+|F|) ] ESCALA LOGARÍTMICA",
               "log(1 + magnitud) — resalta componentes débiles")
    cb3 = fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.02)
    cb3.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=7)

    # Anotación central del espectro
    H, W = fft_shift.shape
    axes[1].annotate("DC\n(0,0)", xy=(W//2, H//2),
                     xytext=(W//2 + W//6, H//2 - H//5),
                     color="#00ff9d", fontsize=7, fontfamily="monospace",
                     arrowprops=dict(arrowstyle="->", color="#00ff9d", lw=1.2))

    return fig


def figura_compresion(imagen_gris: np.ndarray, img_rec: np.ndarray,
                      mascara: np.ndarray, fft_comp: np.ndarray,
                      porcentaje: float) -> plt.Figure:
    """
    Figura de 5 paneles mostrando el pipeline completo de compresión.
    """
    fig = plt.figure(figsize=(18, 4.2))
    fig.patch.set_facecolor(BG_COLOR)
    gs  = gridspec.GridSpec(1, 5, figure=fig,
                            wspace=0.06, left=0.01, right=0.99,
                            top=0.86, bottom=0.14)
    axes = [fig.add_subplot(gs[i]) for i in range(5)]

    # ① Original
    axes[0].imshow(imagen_gris, cmap=CMAP_IMAGEN, aspect="auto")
    _estilo_ax(axes[0], "① ORIGINAL", "Imagen de referencia")

    # ② Espectro FFT
    axes[1].imshow(np.log1p(np.abs(fft_comp + 1e-9)),
                   cmap=CMAP_FFT, aspect="auto")
    _estilo_ax(axes[1], "② ESPECTRO FFT",
               f"Frecuencias del espectro filtrado")

    # ③ Máscara de frecuencias
    axes[2].imshow(mascara, cmap=CMAP_MASCARA, vmin=0, vmax=1, aspect="auto")
    n_conserv = int(mascara.sum())
    _estilo_ax(axes[2], f"③ MÁSCARA  ({porcentaje:.1f}%)",
               f"{n_conserv:,} coeficientes conservados (blanco = activo)")

    # ④ Imagen reconstruida
    axes[3].imshow(img_rec, cmap=CMAP_IMAGEN, aspect="auto",
                   vmin=0, vmax=255)
    _estilo_ax(axes[3], "④ RECONSTRUIDA", "IFFT2 aplicada al espectro filtrado")

    # ⑤ Error absoluto
    error = np.abs(imagen_gris - img_rec)
    im5 = axes[4].imshow(error, cmap=CMAP_ERROR, aspect="auto")
    _estilo_ax(axes[4], "⑤ ERROR ABSOLUTO |I - Î|",
               "Rojo/amarillo = mayor diferencia con original")
    cb = fig.colorbar(im5, ax=axes[4], fraction=0.046, pad=0.02)
    cb.ax.yaxis.set_tick_params(color=TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=7)

    # Flecha de flujo entre paneles
    for i in range(4):
        axes[i].annotate("", xy=(1.05, 0.5), xycoords="axes fraction",
                         xytext=(1.01, 0.5),
                         arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
    return fig


def figura_comparacion_lado(imagen_gris: np.ndarray,
                             img_rec: np.ndarray,
                             porcentaje: float,
                             psnr: float) -> plt.Figure:
    """
    Comparación lado a lado con diferencia amplificada para el modo animación.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor(BG_COLOR)
    fig.subplots_adjust(wspace=0.04, left=0.02, right=0.98, top=0.85, bottom=0.05)

    ax1.imshow(imagen_gris, cmap=CMAP_IMAGEN, vmin=0, vmax=255, aspect="auto")
    _estilo_ax(ax1, "ORIGINAL (100%)")

    ax2.imshow(img_rec, cmap=CMAP_IMAGEN, vmin=0, vmax=255, aspect="auto")
    _estilo_ax(ax2, f"RECONSTRUIDA ({porcentaje}%)",
               f"PSNR = {psnr:.1f} dB")

    error_amp = np.clip(np.abs(imagen_gris - img_rec) * 5, 0, 255)
    ax3.imshow(error_amp, cmap=CMAP_ERROR, vmin=0, vmax=255, aspect="auto")
    _estilo_ax(ax3, "ERROR ×5 (amplificado)")

    return fig


def figura_perfil_frecuencias(fft_shift: np.ndarray) -> plt.Figure:
    """
    Perfil radial de energía: muestra cómo la energía se concentra
    en las frecuencias bajas (centro del espectro).
    """
    magnitudes = np.abs(fft_shift)
    H, W       = magnitudes.shape
    cy, cx     = H // 2, W // 2

    # Radio máximo utilizable
    max_r  = min(cx, cy)
    radios = np.arange(1, max_r)
    energias = []
    for r in radios:
        # Anillo de radio r
        Y, X     = np.ogrid[:H, :W]
        anillo   = (np.sqrt((X - cx)**2 + (Y - cy)**2) < r)
        energias.append(magnitudes[anillo].sum())

    energias = np.array(energias)
    energias_norm = energias / energias[-1] * 100.0

    fig, ax = plt.subplots(figsize=(9, 3.5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    ax.fill_between(radios / max_r * 100, energias_norm,
                    alpha=0.25, color=ACCENT)
    ax.plot(radios / max_r * 100, energias_norm,
            color=ACCENT, lw=2)

    # Líneas de referencia
    for pct, color, etq in [(10, "#00ff9d", "10% radio\n~90% energía"),
                             (25, "#ffb300", "25% radio"),
                             (50, "#ff4da6", "50% radio")]:
        ax.axvline(pct, color=color, lw=1, ls="--", alpha=0.6)
        ax.text(pct + 0.5, 20, etq, color=color, fontsize=7,
                fontfamily="monospace", va="bottom")

    ax.set_xlabel("Radio normalizado del espectro (%)", color=TEXT_COLOR, fontsize=8)
    ax.set_ylabel("Energía acumulada (%)", color=TEXT_COLOR, fontsize=8)
    ax.set_title("PERFIL RADIAL DE ENERGÍA — Las bajas frecuencias dominan",
                 color=ACCENT, fontsize=9, fontweight="bold", fontfamily="monospace")
    ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e2d45")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.grid(color="#1e2d45", lw=0.5, ls=":")

    return fig


# ═════════════════════════════════════════════════════════════
#  COMPONENTES UI — HTML helpers
# ═════════════════════════════════════════════════════════════

def renderizar_metricas(metricas: dict, porcentaje: float):
    """Renderiza el panel de métricas en HTML personalizado."""
    psnr_val  = metricas["PSNR"]
    psnr_str  = f"{psnr_val:.2f}" if psnr_val != float("inf") else "∞"

    # Color PSNR según calidad
    if psnr_val > 40:
        psnr_color = "#00ff9d"
        calidad    = "EXCELENTE"
    elif psnr_val > 30:
        psnr_color = "#ffb300"
        calidad    = "BUENA"
    else:
        psnr_color = "#ff4da6"
        calidad    = "DEGRADADA"

    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-box">
        <div class="metric-label">PSNR</div>
        <div class="metric-value" style="color:{psnr_color}">{psnr_str}</div>
        <div class="metric-unit">dB — {calidad}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">MSE</div>
        <div class="metric-value">{metricas['MSE']:.2f}</div>
        <div class="metric-unit">error cuadrático medio</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Coef. conservados</div>
        <div class="metric-value">{metricas['conservados']:,}</div>
        <div class="metric-unit">de {metricas['total_coefs']:,} totales</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Coef. eliminados</div>
        <div class="metric-value" style="color:#ff4da6">{metricas['eliminados']:,}</div>
        <div class="metric-unit">descartados</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Frecuencias conservadas</div>
        <div class="metric-value" style="color:#ffb300">{porcentaje:.1f}%</div>
        <div class="metric-unit">del espectro total</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def seccion_educativa():
    """Renderiza la sección educativa explicativa."""
    st.markdown("""
    <div class="card card-accent">
      <p class="section-title">📚 Fundamentos matemáticos</p>
      <p class="section-heading">¿Qué hace la Transformada de Fourier a una imagen?</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-box">
          <strong>🌊 Transformada de Fourier 2D</strong><br>
          La FFT2D descompone una imagen f(x,y) en una suma de ondas coseno/seno
          de diferentes <em>frecuencias espaciales</em>. Matemáticamente:<br><br>
          <code>F(u,v) = Σ Σ f(x,y) · e^{-2πi(ux/M + vy/N)}</code><br><br>
          Cada punto (u,v) del espectro representa cuánta energía tiene la imagen
          en esa frecuencia horizontal y vertical.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="math-box">
          <strong>📍 Centro del espectro (frecuencias bajas)</strong><br>
          Después de aplicar <code>fftshift</code>, el centro del espectro contiene
          las <strong>frecuencias bajas</strong>: cambios lentos de luminosidad,
          la estructura global y los contornos principales de la imagen.<br><br>
          ▸ Un retrato: el fondo suave, la forma del rostro.<br>
          ▸ Un paisaje: el cielo, la silueta del horizonte.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="warn-box">
          <strong>⚡ Bordes del espectro (frecuencias altas)</strong><br>
          Las frecuencias altas se ubican en los bordes del espectro y representan
          cambios bruscos de intensidad: bordes nítidos, texturas finas, ruido.<br><br>
          Al <strong>eliminar frecuencias altas</strong> obtenemos una imagen más
          suave (blur gaussiano-like). Al eliminar frecuencias bajas, solo quedan
          los bordes — la imagen parece un boceto.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
          <strong>🗜️ ¿Por qué funciona la compresión?</strong><br>
          La energía de la imagen NO está distribuida uniformemente:
          más del <strong>90% de la energía</strong> está concentrada en el
          <strong>10% central</strong> del espectro. Por eso, eliminar frecuencias
          altas (poca energía) produce poca pérdida perceptual pero gran ahorro de datos.<br><br>
          ▸ JPEG usa DCT (primo de la FFT) con el mismo principio.<br>
          ▸ MP3 aplica la idea análoga en audio.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="math-box" style="margin-top:0.5rem">
      <strong>📐 Pipeline matemático completo:</strong><br>
      <code>
        f(x,y)  →[FFT2]→  F(u,v)  →[fftshift]→  F_c(u,v)  →[máscara M]→  F_c·M
        →[ifftshift]→  F_filtrado  →[IFFT2]→  f̂(x,y)  →[|·|]→  imagen_reconstruida
      </code>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════

def renderizar_sidebar():
    """Construye el panel lateral con controles."""
    with st.sidebar:
        st.markdown("""
        <div style="padding:1rem 0 0.5rem 0">
          <p style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;
                    color:#00d4ff;text-transform:uppercase;letter-spacing:0.15em;
                    margin:0">CONTROLES</p>
          <p style="font-size:1.1rem;font-weight:700;color:#e8edf5;margin:0.3rem 0 1rem 0">
            Parámetros FFT</p>
        </div>
        """, unsafe_allow_html=True)

        # Upload
        st.markdown('<p class="sidebar-label">📁 Imagen de entrada</p>',
                    unsafe_allow_html=True)
        archivo = st.file_uploader(
            label="",
            type=["jpg", "jpeg", "png"],
            help="Sube una imagen JPG o PNG. Se convertirá automáticamente a escala de grises.",
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#1e2d45;margin:1.2rem 0'>",
                    unsafe_allow_html=True)

        # Slider de compresión
        st.markdown('<p class="sidebar-label">🎚️ Porcentaje de frecuencias conservadas</p>',
                    unsafe_allow_html=True)
        porcentaje = st.slider(
            label="",
            min_value=1,
            max_value=100,
            value=20,
            step=1,
            help="1% = máxima compresión (mala calidad)  |  100% = sin compresión",
            label_visibility="collapsed",
        )
        st.markdown(f"""
        <div style="text-align:center;margin:0.5rem 0 1rem 0">
          <span style="font-family:'JetBrains Mono',monospace;font-size:2rem;
                       font-weight:700;color:#00d4ff">{porcentaje}%</span>
          <span style="font-size:0.75rem;color:#8892a4;display:block">
            conservado del espectro</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#1e2d45;margin:1.2rem 0'>",
                    unsafe_allow_html=True)

        # Referencia de calidad PSNR
        st.markdown("""
        <p class="sidebar-label">📊 Guía de calidad PSNR</p>
        <div style="font-size:0.78rem;color:#8892a4;line-height:1.8;
                    font-family:'JetBrains Mono',monospace">
          <span style="color:#00ff9d">▶ > 40 dB</span>  Excelente<br>
          <span style="color:#ffb300">▶ 30-40 dB</span> Buena<br>
          <span style="color:#ff4da6">▶ < 30 dB</span>  Degradada
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#1e2d45;margin:1.2rem 0'>",
                    unsafe_allow_html=True)

        # Botón de animación
        st.markdown('<p class="sidebar-label">🎬 Demostración</p>',
                    unsafe_allow_html=True)
        btn_demo = st.button(
            "▶  Demostrar compresión progresiva",
            use_container_width=True,
            help="Muestra automáticamente: 100% → 50% → 25% → 10% → 5% → 1%",
        )

        st.markdown("<hr style='border-color:#1e2d45;margin:1.2rem 0'>",
                    unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.7rem;color:#4a5568;line-height:1.6;text-align:center">
          numpy · matplotlib · pillow<br>
          <span style="color:#2d3748">FFT2D image compression demo</span>
        </div>
        """, unsafe_allow_html=True)

    return archivo, porcentaje, btn_demo


# ═════════════════════════════════════════════════════════════
#  PANTALLA DE BIENVENIDA (sin imagen)
# ═════════════════════════════════════════════════════════════

def pantalla_bienvenida():
    """Muestra instrucciones cuando no hay imagen cargada."""
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem">
      <div style="font-size:5rem;margin-bottom:1.5rem">🌊</div>
      <p style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                color:#00d4ff;text-transform:uppercase;letter-spacing:0.2em">
        LISTO PARA ANALIZAR</p>
      <h2 style="font-size:1.8rem;font-weight:600;color:#e8edf5;margin:0.5rem 0">
        Sube una imagen para comenzar</h2>
      <p style="color:#8892a4;max-width:500px;margin:1rem auto;line-height:1.7">
        Usa el panel lateral para cargar una imagen JPG o PNG.
        La aplicación la convertirá a escala de grises y calculará
        su Transformada de Fourier 2D automáticamente.
      </p>
      <div style="display:flex;justify-content:center;gap:2rem;margin-top:2.5rem;
                  flex-wrap:wrap">
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:10px;
                    padding:1.2rem 1.5rem;min-width:160px">
          <div style="font-size:1.8rem">📊</div>
          <div style="font-size:0.8rem;color:#00d4ff;margin-top:0.5rem;
                      font-weight:600">Espectro FFT</div>
          <div style="font-size:0.72rem;color:#8892a4;margin-top:0.3rem">
            Dominio de frecuencias</div>
        </div>
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:10px;
                    padding:1.2rem 1.5rem;min-width:160px">
          <div style="font-size:1.8rem">🎚️</div>
          <div style="font-size:0.8rem;color:#00ff9d;margin-top:0.5rem;
                      font-weight:600">Compresión</div>
          <div style="font-size:0.72rem;color:#8892a4;margin-top:0.3rem">
            1% – 100% del espectro</div>
        </div>
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:10px;
                    padding:1.2rem 1.5rem;min-width:160px">
          <div style="font-size:1.8rem">🎬</div>
          <div style="font-size:0.8rem;color:#ffb300;margin-top:0.5rem;
                      font-weight:600">Animación</div>
          <div style="font-size:0.72rem;color:#8892a4;margin-top:0.3rem">
            Progresión automática</div>
        </div>
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:10px;
                    padding:1.2rem 1.5rem;min-width:160px">
          <div style="font-size:1.8rem">📐</div>
          <div style="font-size:0.8rem;color:#ff4da6;margin-top:0.5rem;
                      font-weight:600">Métricas</div>
          <div style="font-size:0.72rem;color:#8892a4;margin-top:0.3rem">
            PSNR · MSE · coefs</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL — ORQUESTACIÓN
# ═════════════════════════════════════════════════════════════

def main():
    # ── Hero banner ──────────────────────────────────────────
    st.markdown("""
    <div class="hero">
      <p class="hero-title">🌊 Compresión FFT de Imágenes</p>
      <p class="hero-subtitle">
        Demostración visual e interactiva de la Transformada de Fourier 2D
        aplicada a la compresión de imágenes digitales
      </p>
      <span class="hero-badge">FFT2 · numpy · streamlit · educational</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────
    archivo, porcentaje, btn_demo = renderizar_sidebar()

    # ── Sin imagen: pantalla de bienvenida ────────────────────
    if archivo is None:
        pantalla_bienvenida()
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
        seccion_educativa()
        return

    # ── Procesamiento FFT ──────────────────────────────────────
    with st.spinner("Calculando FFT2D…"):
        imagen_gris      = cargar_imagen_gris(archivo)
        fft_shift, mag_log = calcular_fft(imagen_gris)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 1: ESPECTRO FOURIER
    # ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class="card card-accent">
      <p class="section-title">§ 01 — Transformada de Fourier 2D</p>
      <p class="section-heading">Espectro de frecuencias de la imagen</p>
    </div>
    """, unsafe_allow_html=True)

    fig_esp = figura_espectro(imagen_gris, fft_shift, mag_log)
    st.pyplot(fig_esp, use_container_width=True)
    plt.close(fig_esp)

    st.markdown("""
    <div class="info-box">
      <strong>ℹ️ Cómo leer el espectro:</strong>
      El <strong>punto brillante central</strong> es la componente DC (frecuencia cero)
      — representa el brillo promedio de toda la imagen.
      Las frecuencias aumentan conforme nos alejamos del centro.
      La escala logarítmica (panel derecho) resalta las componentes débiles
      que serían invisibles en escala lineal.
    </div>
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 2: PERFIL DE ENERGÍA
    # ─────────────────────────────────────────────────────────
    with st.expander("📈  Perfil radial de energía — ¿Dónde está la información?",
                     expanded=False):
        fig_perf = figura_perfil_frecuencias(fft_shift)
        st.pyplot(fig_perf, use_container_width=True)
        plt.close(fig_perf)
        st.markdown("""
        <div class="math-box">
          <strong>Interpretación:</strong> El gráfico muestra qué porcentaje de la energía
          total está contenido dentro de cada radio del espectro.
          En la mayoría de imágenes naturales, el <strong>90%+ de la energía</strong>
          está en el <strong>10-15% central del radio</strong>.
          Esto justifica matemáticamente por qué la compresión FFT funciona.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 3: COMPRESIÓN INTERACTIVA
    # ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="card card-accent">
      <p class="section-title">§ 02 — Compresión por umbralización en frecuencia</p>
      <p class="section-heading">Conservando el {porcentaje}% del espectro FFT</p>
    </div>
    """, unsafe_allow_html=True)

    # Calcular compresión
    img_rec, mascara, fft_comp = comprimir_fft(fft_shift, float(porcentaje))
    metricas = calcular_metricas(imagen_gris, img_rec, float(porcentaje))

    # Pipeline visual
    fig_comp = figura_compresion(imagen_gris, img_rec, mascara,
                                  fft_comp, float(porcentaje))
    st.pyplot(fig_comp, use_container_width=True)
    plt.close(fig_comp)

    st.markdown("""
    <div class="info-box">
      <strong>③ La máscara</strong> muestra en blanco los coeficientes conservados
      (mayor magnitud) y en negro los eliminados.
      <strong>④ La imagen reconstruida</strong> es la IFFT2 del espectro filtrado.
      <strong>⑤ El error absoluto</strong> muestra exactamente qué información perdimos.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 4: MÉTRICAS
    # ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class="card card-accent">
      <p class="section-title">§ 03 — Métricas de calidad</p>
      <p class="section-heading">Evaluación cuantitativa de la compresión</p>
    </div>
    """, unsafe_allow_html=True)

    renderizar_metricas(metricas, float(porcentaje))

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 5: ANIMACIÓN PROGRESIVA
    # ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class="card card-accent">
      <p class="section-title">§ 04 — Demostración progresiva</p>
      <p class="section-heading">Efecto visual de la compresión paso a paso</p>
    </div>
    """, unsafe_allow_html=True)

    if btn_demo:
        pasos = [100, 50, 25, 10, 5, 1]
        contenedor = st.empty()

        for pct in pasos:
            img_r, _, _ = comprimir_fft(fft_shift, float(pct))
            met          = calcular_metricas(imagen_gris, img_r, float(pct))
            fig_cmp      = figura_comparacion_lado(imagen_gris, img_r,
                                                    pct, met["PSNR"])

            with contenedor.container():
                st.markdown(f"""
                <div style="text-align:center;margin-bottom:0.8rem">
                  <span style="font-family:'JetBrains Mono',monospace;
                               font-size:1.8rem;font-weight:700;color:#00d4ff">
                    {pct}% conservado
                  </span>
                  <span style="font-size:0.9rem;color:#8892a4;display:block">
                    PSNR: {met['PSNR']:.1f} dB  ·  MSE: {met['MSE']:.2f}  ·
                    Eliminados: {met['eliminados']:,}
                  </span>
                </div>
                """, unsafe_allow_html=True)
                st.pyplot(fig_cmp, use_container_width=True)
                plt.close(fig_cmp)

            time.sleep(1.8)

        st.success("✅ Demostración completa. Usa el slider para explorar cualquier porcentaje.")
    else:
        st.markdown("""
        <div style="text-align:center;padding:2rem;background:#111827;
                    border:1px dashed #1e2d45;border-radius:12px">
          <p style="font-size:2rem;margin:0">🎬</p>
          <p style="color:#8892a4;margin:0.5rem 0 0 0;font-size:0.9rem">
            Pulsa <strong style="color:#00d4ff">▶ Demostrar compresión progresiva</strong>
            en el panel lateral para ver la animación automática:
            100% → 50% → 25% → 10% → 5% → 1%
          </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────
    #  SECCIÓN 6: FUNDAMENTOS EDUCATIVOS
    # ─────────────────────────────────────────────────────────
    seccion_educativa()


# ═════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
