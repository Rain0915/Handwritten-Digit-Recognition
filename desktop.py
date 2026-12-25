import csv
import json
import os
import sqlite3
import sys
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QSize
from PySide6.QtGui import (QPixmap, QFont, QImage, QPainter, QPen, QColor, QIcon,
                           QPdfWriter, QTextDocument, QShortcut, QKeySequence)
from PySide6.QtWidgets import (QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QPushButton, QStackedWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QDialog, QMessageBox, QFileDialog, QProgressBar, QSpinBox, QDoubleSpinBox,
    QComboBox, QSlider, QCheckBox, QScrollArea, QSplitter)

TYPES = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')


def read(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图片无法解码")
    return img


def pix(img):
    a = np.ascontiguousarray(img)
    fmt = QImage.Format_Grayscale8 if a.ndim == 2 else QImage.Format_BGR888
    return QPixmap.fromImage(QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy())


def label(text, role=""):
    w = QLabel(str(text))
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(role)
    return w


def button(text, fn, role=""):
    b = QPushButton(text)
    b.setObjectName(role)
    b.clicked.connect(lambda checked=False: fn())
    b.setCursor(Qt.PointingHandCursor)
    return b


def box(horizontal=False, name="", margin=0, gap=10):
    w = QFrame()
    w.setObjectName(name)
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(w)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(gap)
    return w, layout


def table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.verticalHeader().hide()
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setAlternatingRowColors(True)
    return t


def row(t, values):
    i = t.rowCount()
    t.insertRow(i)
    for j, val in enumerate(values):
        item = QTableWidgetItem(str(val))
        item.setToolTip(str(val))
        if val in ("NG", "复核", "失败"):
            item.setForeground(QColor("#c44225"))
        if val == "OK":
            item.setForeground(QColor("#008369"))
        t.setItem(i, j, item)


class Batch(QThread):
    tick = Signal(int, str)

    def __init__(self, files, analyse):
        super().__init__()
        self.files, self.analyse, self.items = files, analyse, []

    def run(self):
        for i, p in enumerate(self.files):
            if self.isInterruptionRequested():
                break
            try:
                values = self.analyse(read(p), p)
            except Exception as exc:
                values = ["失败", str(exc)[:150]]
            self.items.append([str(p), *values])
            if i % 10 == 0 or i == len(self.files)-1:
                self.tick.emit(i+1, p.name)


class Window(QMainWindow):
    def __init__(self, title, subtitle, accent, headers):
        super().__init__()
        self.brand = title
        self.setWindowTitle(title + "  ·  " + subtitle)
        self.setWindowIcon(QIcon(str(Path(__file__).with_name("app.ico"))))
        self.resize(1100, 748)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(screen.width()-20, 1100), min(screen.height()-42, 748))
        self.setAcceptDrops(True)
        self.setStyleSheet("""
        QWidget {font-family:'Microsoft YaHei UI';font-size:14px;color:#17293e;}
        QMainWindow, QDialog, #bg {background:#f1f4f8;}
        #bar {background:#12243a;border-radius:12px;}
        #brand {font: bold 23px 'Segoe UI'; color:white;}
        #sub {color:#b7cadb;font-size:14px;}
        #card {background:white;border:1px solid #dbe3eb;border-radius:13px;}
        #heading {font-size:18px;font-weight:700;}
        #muted {color:#607388;font-size:13px;}
        #metric {font:bold 38px 'Segoe UI';color:ACCENT;}
        #big {font:bold 82px 'Segoe UI';color:ACCENT;}
        #value {font-size:18px;font-weight:bold;color:ACCENT;}
        #preview {background:#12243a;border-radius:10px;color:white;}
        QPushButton {background:white;border:1px solid #d1dde7;border-radius:7px;padding:8px 13px;font-weight:600;}
        QPushButton:hover {background:#e6eef8;border-color:ACCENT;}
        QPushButton:pressed {background:#c7d9ea;}
        QPushButton:disabled {background:#e9edf2;color:#8998aa;}
        QPushButton#primary {background:ACCENT;color:white;border-color:ACCENT;}
        QPushButton#primary:hover {background:#223e58;}
        QPushButton#tab {background:#203951;color:#e0edf9;border:0;}
        QPushButton#tab:checked {background:white;color:#12243a;}
        QTableWidget {background:white;alternate-background-color:#f6f9fc;gridline-color:#edf1f6;border:0;selection-background-color:#d4e9ff;selection-color:#193755;}
        QHeaderView::section {background:#eaf0f5;border:0;padding:7px;color:#52677e;}
        QSpinBox,QDoubleSpinBox,QComboBox {background:white;padding:6px;border:1px solid #d2dce6;border-radius:6px;}
        QProgressBar {background:#ebf0f5;border:none;border-radius:4px;}
        QProgressBar::chunk {background:ACCENT;border-radius:4px;}
        QScrollArea {border:0;}
        """.replace("ACCENT", accent))
        path = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "RainApps" / title
        if "--check" in sys.argv:
            path = Path.cwd() / "check" / title
        path.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(path/"history.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS log (stamp TEXT, payload TEXT)")
        self.headers = ["时间", "来源", *headers]
        self.worker = None
        bg, self.root = box(False, "bg", 16, 12)
        self.setCentralWidget(bg)
        bar, head = box(True, "bar", 13)
        head.addWidget(label("  "+title, "brand"))
        head.addWidget(label("  /  "+subtitle, "sub"))
        head.addStretch()
        self.nav = []
        for i, name in enumerate(["工作台", "历史记录"]):
            b = button(name, lambda n=i: self.page(n), "tab")
            b.setCheckable(True)
            self.nav.append(b)
            head.addWidget(b)
        self.root.addWidget(bar)
        self.stack = QStackedWidget()
        self.root.addWidget(self.stack, 1)
        self.work, self.main = box()
        self.stack.addWidget(self.work)
        hist, layout = box(False, "card", 18)
        line, tools = box(True)
        tools.addWidget(label("本机记录", "heading"))
        tools.addWidget(label("仅保存在此电脑 · 显示最近 2,000 条", "muted"))
        tools.addStretch()
        tools.addWidget(button("清空记录", self.clear_history))
        tools.addWidget(button("导出全部 CSV", self.export, "primary"))
        layout.addWidget(line)
        self.history = table(self.headers)
        layout.addWidget(self.history)
        self.stack.addWidget(hist)
        bottom, foot = box(True)
        self.note = label("就绪  ·  支持拖入图片", "muted")
        self.note.setMinimumWidth(0)
        foot.addWidget(self.note, 1)
        self.cancel = button("停止批量处理", self.stop)
        self.cancel.hide()
        foot.addWidget(self.cancel)
        foot.addWidget(label("●  本地离线   /   1.0", "muted"))
        self.root.addWidget(bottom)
        self.page(0)

    def page(self, i):
        for n, b in enumerate(self.nav):
            b.setChecked(n == i)
        self.stack.setCurrentIndex(i)
        if i:
            self.history.setRowCount(0)
            for stamp, data in self.db.execute("SELECT * FROM log ORDER BY rowid DESC LIMIT 2000"):
                row(self.history, [stamp, *json.loads(data)])

    def records(self, items):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db:
            self.db.executemany("INSERT INTO log VALUES (?,?)", [(now,json.dumps(v,ensure_ascii=False)) for v in items])

    def clear_history(self):
        if QMessageBox.question(self, "清空记录", "确认删除此软件的全部本地历史记录？") == QMessageBox.Yes:
            with self.db:
                self.db.execute("DELETE FROM log")
            self.page(1)

    def export(self):
        f = QFileDialog.getSaveFileName(self, "保存记录", self.brand+".csv", "CSV (*.csv)")[0]
        if f:
            with open(f, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(self.headers)
                for stamp, data in self.db.execute("SELECT * FROM log ORDER BY rowid DESC"):
                    vals = json.loads(data)
                    writer.writerow([stamp]+[("'" if str(x).lstrip().startswith(("=","+","-","@")) else "")+str(x) for x in vals])
            self.note.setText("已导出全部记录")

    def select(self):
        f = QFileDialog.getOpenFileName(self, "打开图片", "", "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")[0]
        if f:
            self.load(Path(f))

    def dragEnterEvent(self,event):
        if self.worker is None and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self,event):
        p = Path(event.mimeData().urls()[0].toLocalFile())
        self.page(0)
        if p.is_file():
            self.load(p)
        elif p.is_dir():
            self.batch(p)

    def batch(self, folder=None):
        if self.worker is not None:
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "选择图片目录（包含子目录）")
        if not folder:
            return
        files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in TYPES and f.is_file())
        if not files:
            self.note.setText("没有找到支持的图片")
            return
        self.worker = Batch(files, self.analyzer())
        self.worker.tick.connect(self.progress)
        self.worker.finished.connect(self.done)
        self.work.setDisabled(True)
        self.cancel.show()
        self.worker.start()

    def progress(self, i, name):
        if self.worker:
            self.note.setText(f"批量处理  {i} / {len(self.worker.files)}   ·   {name[:36]}")

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()

    def done(self):
        job = self.worker
        self.worker = None
        self.work.setEnabled(True)
        self.cancel.hide()
        self.records(job.items)
        self.page(1)
        errors = sum(x[1]=="失败" for x in job.items)
        self.note.setText(f"已处理 {len(job.items)} / {len(job.files)} 张   ·   失败 {errors} 张   "+self.summary(job.items))
        job.deleteLater()

    def summary(self, items):
        return ""

    def closeEvent(self, event):
        if self.worker:
            self.stop()
            self.note.setText("正在停止，请稍后再次关闭")
            event.ignore()
            return
        self.db.close()
        event.accept()


def launch(cls):
    cv2.setNumThreads(2)
    app = QApplication(sys.argv)
    if app.platformName()=="offscreen":
        from PySide6.QtGui import QFontDatabase
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf"):
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/"+name)
    def error(kind, value, trace):
        if "--check" in sys.argv:
            Path("failure.txt").write_text("".join(traceback.format_exception(kind,value,trace)), encoding="utf8")
            os._exit(2)
        QMessageBox.warning(None, "操作未完成", str(value)[:400])
    sys.excepthook = error
    win = cls()
    win.show()
    if "--check" in sys.argv:
        def check():
            win.check()
            win.page(1)
            assert win.history.rowCount()
            win.page(0)
            app.processEvents()
            assert win.grab().save(win.brand+".png")
            Path(win.brand+".ok").write_text("PASS", encoding="ascii")
            win.close()
        QTimer.singleShot(200, check)
    sys.exit(app.exec())
