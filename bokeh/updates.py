"""Check the stable JBL release in the background once per desktop launch."""
from PySide6.QtCore import QObject, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __version__
from .release import MANIFEST_URL, MAX_BYTES, REPOSITORY, read_manifest, version_tuple


class UpdateCheck(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.network = QNetworkAccessManager(self)
        self.network.setRedirectPolicy(QNetworkRequest.NoLessSafeRedirectPolicy)
        self.reply = None
        self.started = False
        self.pending = None
        self.deadline = QTimer(self, singleShot=True, interval=15000)
        self.deadline.timeout.connect(self.stop)
        self.idle = QTimer(self, singleShot=True, interval=500)
        self.idle.timeout.connect(self.show_when_idle)

    def start(self):
        if self.started:
            return
        self.started = True
        request = QNetworkRequest(QUrl(MANIFEST_URL))
        request.setMaximumRedirectsAllowed(5)
        request.setRawHeader(b"User-Agent", b"Jiangtherapee-Bokeh-Lab")
        request.setRawHeader(b"Cache-Control", b"no-cache")
        request.setAttribute(QNetworkRequest.CookieLoadControlAttribute, QNetworkRequest.Manual.value)
        request.setAttribute(QNetworkRequest.CookieSaveControlAttribute, QNetworkRequest.Manual.value)
        self.reply = self.network.get(request)
        self.reply.setReadBufferSize(MAX_BYTES + 1)
        self.reply.readyRead.connect(self.check_size)
        self.reply.finished.connect(self.finished)
        self.deadline.start()

    def stop(self):
        self.deadline.stop()
        self.idle.stop()
        self.pending = None
        if self.reply is not None:
            self.reply.abort()

    def check_size(self):
        if self.reply is not None and self.reply.bytesAvailable() > MAX_BYTES:
            self.stop()

    def finished(self):
        self.deadline.stop()
        reply, self.reply = self.reply, None
        reply.deleteLater()
        if (reply.error() != QNetworkReply.NoError
                or reply.attribute(QNetworkRequest.HttpStatusCodeAttribute) != 200):
            return
        try:
            version = read_manifest(bytes(reply.read(MAX_BYTES + 1)))
        except (ValueError, RecursionError):
            return
        if version and version_tuple(version) > version_tuple(__version__):
            self.pending = version
            self.show_when_idle()

    def show_when_idle(self):
        if not self.pending:
            return
        window = self.window
        if (not window.isVisible() or window.isMinimized() or window.lock or window.jobs
                or window.timer.isActive() or QApplication.activeModalWidget() or QApplication.activePopupWidget()):
            self.idle.start()
            return
        version, self.pending = self.pending, None
        prompt = QMessageBox(window)
        prompt.setObjectName("update")
        prompt.setWindowTitle("Jiangtherapee Bokeh Lab")
        prompt.setText(f"发现新版本 v{version}（当前版本 v{__version__}）")
        prompt.setInformativeText("可在 GitHub 查看说明并下载新版。")
        later = prompt.addButton("稍后再说", QMessageBox.RejectRole)
        visit = prompt.addButton("查看新版", QMessageBox.AcceptRole)
        visit.setObjectName("primary")
        prompt.setDefaultButton(later)
        visit.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"{REPOSITORY}/releases/tag/v{version}")))
        prompt.finished.connect(prompt.deleteLater)
        prompt.open()
