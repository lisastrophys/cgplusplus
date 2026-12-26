# PyInstaller build recipe for CG++.
#   pip install -r requirements-build.txt
#   pyinstaller cgplusplus.spec              -> Linux/Windows: dist/cgplusplus (.exe), a single file
#                                               macOS: dist/CG++.app
#   CG_ONEDIR=1 pyinstaller cgplusplus.spec  -> Linux/Windows: dist/cgplusplus/ folder: starts faster,
#                                               fewer antivirus flags
import os
import platform
import sys

IS_MAC = sys.platform == 'darwin'
MAC_MIN = '12.0' if platform.machine() == 'x86_64' else '14.0'   # set by the PySide6 and SciPy builds used
ONEFILE = not os.environ.get('CG_ONEDIR') and not IS_MAC   # a macOS .app is always a folder inside

datas = [('opac', 'opac'), ('assets/cgplusplus.png', 'assets')]
if os.path.isfile('LICENSE'):
    datas.append(('LICENSE', '.'))

a = Analysis(
    ['cgplusplus.py'],
    datas=datas,
    # Matplotlib loads these only when a plot is saved as PDF, SVG or (E)PS, so PyInstaller cannot see them
    hiddenimports=['matplotlib.backends.backend_pdf', 'matplotlib.backends.backend_svg',
                   'matplotlib.backends.backend_ps'],
    excludes=[
        # only PySide6 is bundled (LGPL); keep the other Qt bindings out
        'PyQt5', 'PyQt6', 'PySide2',
        # not used by CG++
        'tkinter', '_tkinter', 'IPython', 'jupyter', 'notebook', 'pandas', 'pytest',
        'matplotlib.backends.backend_tkagg', 'matplotlib.backends._backend_tk',
        'matplotlib.backends.backend_webagg', 'matplotlib.backends.backend_nbagg',
        'matplotlib.backends.backend_gtk3', 'matplotlib.backends.backend_gtk4',
        'matplotlib.backends.backend_wx', 'matplotlib.backends.backend_macosx',
        # CG++ only uses scipy.special (erf), which needs scipy.linalg and scipy.sparse; the rest goes
        'scipy.optimize', 'scipy.stats', 'scipy.interpolate', 'scipy.integrate', 'scipy.signal',
        'scipy.ndimage', 'scipy.spatial', 'scipy.io', 'scipy.fft', 'scipy.fftpack', 'scipy.cluster',
        'scipy.odr', 'scipy.datasets', 'scipy.misc', 'scipy.constants', 'scipy.differentiate',
        'numpy.f2py', 'numpy.distutils',
        # image formats Matplotlib never writes (PNG, JPEG, TIFF and WebP stay)
        'PIL._avif', 'PIL.AvifImagePlugin', 'PIL._imagingtk', 'PIL.ImageTk', 'PIL._imagingcms', 'PIL.ImageCms',
        # Qt modules the interface does not use
        'PySide6.QtNetwork', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtOpenGL',
        'PySide6.QtPdf', 'PySide6.QtDBus', 'ssl',
    ],
)

# ---- Trim what PyInstaller's Qt support bundles "just in case" ---------------------------------
# CG++ is a plain Qt Widgets app: no QML/Quick, PDF, networking or OpenGL. Matching is done
# on the path inside the bundle, so the same rules work for Linux, Windows and macOS.
import re

_DROP = re.compile('|'.join([
    r'qt6?(quick|qml|pdf|virtualkeyboard|network|opengl|eglfs|wlshellintegration)',   # QtSvg stays: GNOME title bars on Wayland use it
    r'opengl32sw', r'd3dcompiler',                         # Windows: software OpenGL, unused
    r'/translations/', r'/qml/',                           # Qt's own translations; QML files
    r'/plugins/(egldeviceintegrations|generic|iconengines|imageformats|networkinformation|tls'
    r'|xcbglintegrations|wayland-graphics-integration-client|sqldrivers|multimedia|designer|qmltooling'
    r'|vectorimageformats)/',
    r'/plugins/platformthemes/libqgtk3',                   # pulls in all of GTK
    r'/plugins/platforminputcontexts/.*virtualkeyboard',
    r'/plugins/platforms/.*(eglfs|linuxfb|minimalegl|vkkhrdisplay|vnc)',
    r'/plugins/wayland-shell-integration/libwl-shell',    # obsolete Wayland protocol
    # libraries that only the plugins dropped above were using (Linux)
    r'/lib(gtk-3|gdk-3|gdk_pixbuf|atk|atk-bridge|atspi|cairo|cairo-gobject|pango|pangocairo|pangoft2'
    r'|harfbuzz|epoxy|fribidi|thai|datrie|graphite2|pixman|xcomposite|xcursor|xdamage|xfixes|xi'
    r'|xinerama|xrandr|wayland-cursor|wayland-egl|gio-2|gmodule-2|gobject-2|cloudproviders'
    r'|tinysparql|tracker-sparql|colord|lcms2|avahi|cups|gnutls|crypto|ssl)[.-]',
    r'/_ssl\.|/_hashlib\.',                             # Python's SSL modules (CG++ never goes online)
]), re.IGNORECASE)


def _keep(entry):
    return not _DROP.search('/' + entry[0].replace('\\', '/'))


_before = len(a.binaries) + len(a.datas)
a.binaries = [e for e in a.binaries if _keep(e)]
a.datas = [e for e in a.datas if _keep(e)]
print(f'cgplusplus.spec: left out {_before - len(a.binaries) - len(a.datas)} unused files')

pyz = PYZ(a.pure)
win_icon = 'assets/cgplusplus.ico' if sys.platform == 'win32' else None
# No stripping of debug symbols: older 'strip' tools (as on Ubuntu 22.04) corrupt SciPy's OpenBLAS
# library, and on macOS it would break code signing. It would only save a few MB.
STRIP = False

if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, name='cgplusplus', icon=win_icon,
              console=False, upx=False, strip=STRIP)
else:
    exe = EXE(pyz, a.scripts, exclude_binaries=True, name='cgplusplus', icon=win_icon,
              console=False, upx=False, strip=STRIP)
    coll = COLLECT(exe, a.binaries, a.datas, name='cgplusplus', upx=False, strip=STRIP)

if IS_MAC:
    app = BUNDLE(
        coll,
        name='CG++.app',
        icon='assets/cgplusplus.png',          # PyInstaller converts it to the macOS .icns format
        bundle_identifier='io.github.lisastrophys.cgplusplus',
        info_plist={
            'CFBundleDisplayName': 'CG++',
            'NSHighResolutionCapable': True,
            'LSMinimumSystemVersion': MAC_MIN,
            'NSHumanReadableCopyright': 'Copyright (C) 2025 L. Zwicky. GNU GPL v3 or later.',
        },
    )
