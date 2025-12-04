"""
Streamlit Web App: Matrix Transformations in Image Processing
Features:
- Multi-page (Home, Image Processing Tools, Team)
- Upload image
- Translation, Scaling, Rotation, Shearing, Reflection (matrix-based)
- Blur & Sharpen (manual convolution kernels)
- Optional: Background removal (HSV thresholding)
- Two languages: English and Bahasa Indonesia

Run: pip install -r requirements.txt
       streamlit run streamlit_matrix_image_app.py

Requirements (put into requirements.txt):
streamlit
numpy
opencv-python
Pillow

"""

import streamlit as st
import numpy as np
from PIL import Image
import cv2
import io

# -----------------------
# Language dictionary
# -----------------------
LANG = {
    "en": {
        "app_title": "Matrix Transformations in Image Processing",
        "home_desc": "Demonstrate translation, scaling, rotation, shearing, reflection and convolution filters (blur & sharpen).",
        "upload": "Upload an image",
        "select_page": "Select page",
        "home": "Home",
        "tools": "Image Processing Tools",
        "team": "Team Members",
        "original": "Original",
        "transformed": "Transformed",
        "transformations": "Geometric Transformations",
        "filters": "Filters (Convolution)",
        "translation": "Translation",
        "scaling": "Scaling",
        "rotation": "Rotation",
        "shearing": "Shearing",
        "reflection": "Reflection",
        "angle": "Angle (degrees)",
        "tx": "Translate X (pixels)",
        "ty": "Translate Y (pixels)",
        "sx": "Scale X",
        "sy": "Scale Y",
        "shx": "Shear X",
        "shy": "Shear Y",
        "axis": "Reflection Axis",
        "apply": "Apply",
        "blur": "Blur (Smoothing)",
        "sharpen": "Sharpen",
        "bgremoval": "Background Removal (HSV Threshold)",
        "enable_bg": "Enable background removal",
        "h_min": "H min",
        "s_min": "S min",
        "v_min": "V min",
        "h_max": "H max",
        "s_max": "S max",
        "v_max": "V max",
        "download": "Download transformed image",
        "team_desc": "Group members and roles",
        "language": "Language",
        "note_matrix": "Note: matrices used are shown and applied to images using OpenCV/PIL conversions."
    },
    "id": {
        "app_title": "Transformasi Matriks pada Pengolahan Gambar",
        "home_desc": "Menunjukkan translasi, skala, rotasi, shear, refleksi dan filter konvolusi (blur & sharpen).",
        "upload": "Unggah gambar",
        "select_page": "Pilih halaman",
        "home": "Beranda",
        "tools": "Alat Pengolahan Gambar",
        "team": "Anggota Tim",
        "original": "Asli",
        "transformed": "Hasil",
        "transformations": "Transformasi Geometris",
        "filters": "Filter (Konvolusi)",
        "translation": "Translasi",
        "scaling": "Skala",
        "rotation": "Rotasi",
        "shearing": "Shearing",
        "reflection": "Refleksi",
        "angle": "Sudut (derajat)",
        "tx": "Geser X (piksel)",
        "ty": "Geser Y (piksel)",
        "sx": "Skala X",
        "sy": "Skala Y",
        "shx": "Shear X",
        "shy": "Shear Y",
        "axis": "Sumbu Refleksi",
        "apply": "Terapkan",
        "blur": "Blur (Perataan)",
        "sharpen": "Pertegas (Sharpen)",
        "bgremoval": "Penghapusan Latar (HSV Threshold)",
        "enable_bg": "Aktifkan penghapusan latar",
        "h_min": "H min",
        "s_min": "S min",
        "v_min": "V min",
        "h_max": "H max",
        "s_max": "S max",
        "v_max": "V max",
        "download": "Unduh gambar hasil",
        "team_desc": "Anggota tim dan peran",
        "language": "Bahasa",
        "note_matrix": "Catatan: matriks yang digunakan ditampilkan dan diterapkan ke gambar menggunakan OpenCV/PIL."
    }
}

# -----------------------
# Utility functions
# -----------------------

def pil_to_cv2(img_pil: Image.Image):
    img = np.array(img_pil.convert('RGB'))
    # RGB to BGR
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def cv2_to_pil(img_cv2: np.ndarray):
    # BGR to RGB
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


def manual_convolution(image: np.ndarray, kernel: np.ndarray):
    """Apply convolution to BGR image using manual implementation (per-channel)."""
    if image.ndim == 2:
        channels = 1
    else:
        channels = image.shape[2]
    k_h, k_w = kernel.shape
    pad_h = k_h // 2
    pad_w = k_w // 2
    # pad the image
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w), (0,0)), mode='reflect') if channels > 1 else np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    out = np.zeros_like(image)
    # flip kernel for convolution
    kernel_flipped = np.flipud(np.fliplr(kernel))
    h, w = image.shape[:2]
    for y in range(h):
        for x in range(w):
            if channels > 1:
                for c in range(channels):
                    region = padded[y:y+k_h, x:x+k_w, c]
                    out[y,x,c] = np.clip((region * kernel_flipped).sum(), 0, 255)
            else:
                region = padded[y:y+k_h, x:x+k_w]
                out[y,x] = np.clip((region * kernel_flipped).sum(), 0, 255)
    return out.astype(np.uint8)

# -----------------------
# Geometric transformations
# Use 2x3 affine matrices
# -----------------------

def get_translation_matrix(tx, ty):
    # matrix for warpAffine in OpenCV: 2x3
    M = np.array([[1, 0, tx], [0, 1, ty]], dtype=np.float32)
    return M


def get_scaling_matrix(sx, sy, cx=0, cy=0):
    # scaling about center (cx, cy)
    M = np.array([[sx, 0, cx - sx*cx], [0, sy, cy - sy*cy]], dtype=np.float32)
    return M


def get_rotation_matrix(angle_deg, cx, cy):
    # compute rotation matrix 2x3 about center
    angle = np.deg2rad(angle_deg)
    cos = np.cos(angle)
    sin = np.sin(angle)
    M = np.array([[cos, -sin, cx - cos*cx + sin*cy], [sin, cos, cy - sin*cx - cos*cy]], dtype=np.float32)
    return M


def get_shearing_matrix(shx, shy):
    # Note: OpenCV warpAffine uses 2x3. Shear matrix in 2D (x' = x + shx*y, y' = shy*x + y)
    M = np.array([[1, shx, 0], [shy, 1, 0]], dtype=np.float32)
    return M


def get_reflection_matrix(axis='x', cx=0, cy=0):
    # axis: 'x', 'y', or 'y=x' (diagonal), centered at (cx,cy)
    if axis == 'x':
        M = np.array([[1, 0, 0], [0, -1, 2*cy]], dtype=np.float32)
    elif axis == 'y':
        M = np.array([[-1, 0, 2*cx], [0, 1, 0]], dtype=np.float32)
    elif axis == 'y=x':
        # reflect across y=x: swap x and y -> using affine is trickier; do transpose by remapping
        M = None
    else:
        M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    return M


def apply_affine_cv2(img_cv2, M, dsize):
    return cv2.warpAffine(img_cv2, M, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# -----------------------
# Background removal (HSV thresholding simple)
# -----------------------

def remove_background_hsv(img_cv2, lower, upper):
    hsv = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    mask_inv = cv2.bitwise_not(mask)
    # Keep foreground only
    fg = cv2.bitwise_and(img_cv2, img_cv2, mask=mask_inv)
    # make background white
    bg = np.full_like(img_cv2, 255)
    bg_masked = cv2.bitwise_and(bg, bg, mask=mask)
    combined = cv2.add(fg, bg_masked)
    return combined

# -----------------------
# Streamlit UI
# -----------------------

def main():
    # language selection
    # --- Top Navbar with Language Switch ---
nav1, nav2, nav3, lang_tab = st.tabs(["Home", "Tools", "Team", "Language"])
with lang_tab:
    lang_choice = st.radio("Language / Bahasa", ["id", "en"], horizontal=True)
# refresh language dict after selection
t = LANG[lang_choice]
    t = LANG[lang_choice]

    st.set_page_config(page_title=t['app_title'], layout='wide')

    # --- Modern Menu Bar ---
st.markdown("""
<style>
.topnav {
  overflow: hidden;
  background-color: linear-gradient(90deg, #005bea, #00c6fb);
  padding: 10px 0;
  display: flex;
  justify-content: center;
  gap: 40px;
  font-size: 18px;
}
.topnav a {
  color: #ffffff;
  text-decoration: none;
  padding: 8px 16px;
  border-radius: 6px;
  transition: 0.3s;
}
.topnav a:hover {
  background-color: #444;
}
</style>
<div class="topnav">
  <a href="#home">Home</a>
  <a href="#tools">Tools</a>
  <a href="#team">Team</a>
  <a href="#language">Language</a>
</div>
""", unsafe_allow_html=True)

st.title(t['app_title'])
    # Page selection
    page = st\.sidebar\.radio(t['select_page'], [t['home'], t['tools'], t['team'], "Settings"])(t['select_page'], [t['home'], t['tools'], t['team']])

    if page == "Settings":
        st.header("Settings / Pengaturan")
        st.write("Gunakan sidebar untuk mengganti bahasa.")

    elif page == t['home']:
        st.header(t['home'])
        st.write(t['home_desc'])
        st.info(t['note_matrix'])

        st.subheader(t['transformations'])
        st.write("- " + t['translation'] + " | - " + t['scaling'] + " | - " + t['rotation'])
        st.write("- " + t['shearing'] + " | - " + t['reflection'])

        st.subheader(t['filters'])
        st.write("- " + t['blur'] + " | - " + t['sharpen'])

    elif page == t['tools']:
        st.header(t['tools'])
        uploaded = st.file_uploader(t['upload'], type=['png', 'jpg', 'jpeg'])
        col1, col2 = st.columns([1,1])
        if uploaded:
            image = Image.open(uploaded).convert('RGB')
            img_cv2 = pil_to_cv2(image)
            h, w = img_cv2.shape[:2]

            with st.sidebar:
                st.subheader(t['transformations'])
                transform = st.selectbox("", [t['translation'], t['scaling'], t['rotation'], t['shearing'], t['reflection']])
                st.subheader(t['filters'])
                filter_choice = st.selectbox("", ["None", t['blur'], t['sharpen']])
                st.write("---")
                st.subheader(t['bgremoval'])
                use_bg = st.checkbox(t['enable_bg'], value=False)
                if use_bg:
                    h_min = st.slider(t['h_min'], 0, 179, 0)
                    s_min = st.slider(t['s_min'], 0, 255, 0)
                    v_min = st.slider(t['v_min'], 0, 255, 0)
                    h_max = st.slider(t['h_max'], 0, 179, 179)
                    s_max = st.slider(t['s_max'], 0, 255, 255)
                    v_max = st.slider(t['v_max'], 0, 255, 255)
                st.write("---")
                st.subheader("Parameters")
                # transformation params
                if transform == t['translation']:
                    tx = st.number_input(t['tx'], value=0)
                    ty = st.number_input(t['ty'], value=0)
                elif transform == t['scaling']:
                    sx = st.number_input(t['sx'], value=1.0, format="%.2f")
                    sy = st.number_input(t['sy'], value=1.0, format="%.2f")
                elif transform == t['rotation']:
                    angle = st.slider(t['angle'], -360, 360, 0)
                elif transform == t['shearing']:
                    shx = st.slider(t['shx'], -2.0, 2.0, 0.0)
                    shy = st.slider(t['shy'], -2.0, 2.0, 0.0)
                elif transform == t['reflection']:
                    axis = st.selectbox(t['axis'], ['x', 'y', 'y=x'])

                apply_button = st.button(t['apply'])

            # show original
            col1.subheader(t['original'])
            col1.image(image, use_column_width=True)

            result_cv2 = img_cv2.copy()

            # background removal first if enabled
            if use_bg:
                lower = np.array([h_min, s_min, v_min])
                upper = np.array([h_max, s_max, v_max])
                result_cv2 = remove_background_hsv(result_cv2, lower, upper)

            # apply transformation
            if apply_button:
                if transform == t['translation']:
                    M = get_translation_matrix(int(tx), int(ty))
                    st.sidebar.markdown(f"**Matrix (2x3)**:\n```
{M}
```")
                    result_cv2 = apply_affine_cv2(result_cv2, M, (w, h))
                elif transform == t['scaling']:
                    M = get_scaling_matrix(float(sx), float(sy), cx=w/2, cy=h/2)
                    st.sidebar.markdown(f"**Matrix (2x3)**:\n```
{M}
```")
                    result_cv2 = apply_affine_cv2(result_cv2, M, (w, h))
                elif transform == t['rotation']:
                    M = get_rotation_matrix(float(angle), cx=w/2, cy=h/2)
                    st.sidebar.markdown(f"**Matrix (2x3)**:\n```
{M}
```")
                    result_cv2 = apply_affine_cv2(result_cv2, M, (w, h))
                elif transform == t['shearing']:
                    M = get_shearing_matrix(float(shx), float(shy))
                    st.sidebar.markdown(f"**Matrix (2x3)**:\n```
{M}
```")
                    result_cv2 = apply_affine_cv2(result_cv2, M, (w, h))
                elif transform == t['reflection']:
                    if axis == 'y=x':
                        # reflection across y=x: transpose image
                        st.sidebar.markdown("**Reflection across y=x: implemented as transpose (swap x and y).**)"
                        pil_img = cv2_to_pil(result_cv2)
                        pil_t = pil_img.transpose(Image.TRANSPOSE)
                        result_cv2 = pil_to_cv2(pil_t)
                    else:
                        M = get_reflection_matrix(axis, cx=w/2, cy=h/2)
                        st.sidebar.markdown(f"**Matrix (2x3)**:\n```
{M}
```")
                        result_cv2 = apply_affine_cv2(result_cv2, M, (w, h))

                # filters
                if filter_choice == t['blur']:
                    # simple blur kernel
                    k = np.ones((5,5), dtype=np.float32) / 25.0
                    st.sidebar.markdown(f"**Kernel (5x5 blur)**:\n```
{k}
```")
                    result_cv2 = manual_convolution(result_cv2, k)
                elif filter_choice == t['sharpen']:
                    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
                    st.sidebar.markdown(f"**Kernel (3x3 sharpen)**:\n```
{k}
```")
                    result_cv2 = manual_convolution(result_cv2, k)

            # show result
            col2.subheader(t['transformed'])
            col2.image(cv2_to_pil(result_cv2), use_column_width=True)

            # download button
            buf = cv2.imencode('.png', result_cv2)[1].tobytes()
            st.download_button(t['download'], data=buf, file_name='transformed.png', mime='image/png')

        else:
            st.info(t['upload'] + '...')

    elif page == t['team']:
        st.header(t['team'])
        st.write(t['team_desc'])
        # Example members (users should edit)
        members = [
            {"name": "Jeanny Sherenita", "role": "Developer", "photo": None},
            {"name": "Lasmaida Harianja", "role": "Research", "photo": None},
            {"name": "Mutia Anggraini", "role": "Designer", "photo": None}
        ]
        for m in members:
            cols = st.columns([1,4])
            # Photo uploader for each member
            with cols[0]:
                uploaded_photo = st.file_uploader(f"Upload photo for {m['name']}", type=['png','jpg','jpeg'], key=m['name'])
                if uploaded_photo:
                    img = Image.open(uploaded_photo)
                    cols[0].image(img, width=100)
                else:
                    cols[0].write("[no photo]")([1,4])
            if m['photo']:
                cols[0].image(m['photo'], width=100)
            else:
                cols[0].write("[no photo]")
            cols[1].markdown(f"**{m['name']}**  \nRole: {m['role']}")

    # footer
    st.write("\n---\n")
    st.caption("Created for educational purpose - Matrix Transformations & Convolution")

if __name__ == '__main__':
    main()
