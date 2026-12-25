from desktop import *
from engine import DigitEngine


class Pad(QWidget):
    edited = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 240)
        self.width_px = 30
        self.prev = None
        self.clear()
        self.setCursor(Qt.CrossCursor)

    def clear(self):
        self.data = np.zeros((420, 420), np.uint8)
        self.empty = True
        self.backups = []
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        n = min(self.height(), self.width())
        left, top = (self.width()-n)//2, (self.height()-n)//2
        p.drawPixmap(left, top, n, n, pix(self.data))
        if self.empty:
            p.setPen(QColor("#899caf"))
            p.drawText(self.rect(), Qt.AlignCenter, "在此写一个数字")
        p.end()

    def point(self, event):
        n = min(self.width(), self.height())
        return tuple(int((x-(s-n)/2)*420/n) for x,s in zip((event.position().x(),event.position().y()),(self.width(),self.height())))

    def mousePressEvent(self,event):
        if event.button() == Qt.LeftButton:
            self.backups = self.backups[-14:] + [self.data.copy()]
            self.prev = self.point(event)
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self,event):
        if self.prev is not None:
            pt = self.point(event)
            cv2.line(self.data,self.prev,pt,255,self.width_px,cv2.LINE_AA)
            self.empty = False
            self.prev = pt
            self.update()

    def mouseReleaseEvent(self,event):
        self.prev = None
        self.edited.emit()


class Digit(Window):
    def __init__(self):
        super().__init__("DigitInk","手写数字识别","#305fd4",["预测","置信度","标签","匹配"])
        self.engine = DigitEngine()
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.recognize)
        area, layout = box(True)
        self.main.addWidget(area,1)
        left, l = box(False,"card",16)
        layout.addWidget(left, 6)
        tools, line = box(True)
        line.addWidget(label("手写板","heading"))
        line.addStretch()
        line.addWidget(button("打开图片",self.select))
        line.addWidget(button("批量识别",self.batch))
        l.addWidget(tools)
        self.pad = Pad()
        self.pad.edited.connect(self.changed)
        l.addWidget(self.pad,1)
        pen, pl = box(True)
        pl.addWidget(label("笔宽","muted"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(10,58)
        self.slider.setValue(30)
        self.slider.valueChanged.connect(lambda v:setattr(self.pad,"width_px",v))
        pl.addWidget(self.slider)
        self.auto = QCheckBox("停笔自动识别")
        self.auto.setChecked(True)
        self.auto.toggled.connect(lambda on: None if on else self.delay.stop())
        pl.addWidget(self.auto)
        l.addWidget(pen)
        opts, ol = box(True)
        for name, fn in [("撤销",self.undo),("清空",self.clear),("保存笔迹",self.save)]:
            ol.addWidget(button(name,fn))
        ol.addWidget(button("识别数字",self.recognize,"primary"),1)
        l.addWidget(opts)
        right, r = box(False,"card",17,6)
        layout.addWidget(right,4)
        r.addWidget(label("识别结果","heading"))
        info, il = box(True)
        self.result = label("–","big")
        il.addWidget(self.result)
        self.score = label("等待输入","value")
        il.addWidget(self.score)
        il.addStretch()
        self.thumb = label("28 × 28","preview")
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setFixedSize(76,76)
        il.addWidget(self.thumb)
        r.addWidget(info)
        r.addWidget(label("类别概率  /  Softmax","muted"))
        self.bars = []
        for i in range(10):
            w, line = box(True)
            line.addWidget(label(i))
            bar = QProgressBar()
            bar.setRange(0,1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            val = label("—","muted")
            val.setAlignment(Qt.AlignRight)
            val.setFixedWidth(65)
            line.addWidget(bar,1)
            line.addWidget(val)
            self.bars.append((bar,val))
            r.addWidget(w,1)
        r.addWidget(label("单个数字 0–9   ·   CNN   /   28 × 28","muted"))
        self.clear()
        QShortcut(QKeySequence("Ctrl+Z"),self,activated=self.undo)

    def reset(self):
        self.delay.stop()
        self.thumb.setText("28 × 28")
        self.result.setText("–")
        self.score.setText("等待输入")
        for b, v in self.bars:
            b.setValue(0)
            v.setText("—")

    def clear(self):
        self.pad.clear()
        self.reset()
        self.source = "手写板"
        self.note.setText("写一个数字，或直接拖入图片  ·  Ctrl+Z 撤销")

    def changed(self):
        self.reset()
        self.source = "手写板"
        if self.auto.isChecked() and not self.pad.empty:
            self.delay.start(480)

    def undo(self):
        if self.pad.backups:
            self.pad.data = self.pad.backups.pop()
            self.pad.empty = not self.pad.data.any()
            self.pad.update()
            self.changed()

    def save(self):
        f = QFileDialog.getSaveFileName(self,"保存笔迹","digit.png","PNG (*.png)")[0]
        if f:
            cv2.imencode(".png",self.pad.data)[1].tofile(f)
            self.note.setText("已保存笔迹")

    def load(self,path):
        raw = read(path)
        self.clear()
        self.source = str(path)
        gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
        if np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]])>127:
            gray = 255-gray
        h,w = gray.shape
        k = 420/max(h,w)
        a,b = max(1,round(w*k)),max(1,round(h*k))
        x,y = (420-a)//2,(420-b)//2
        self.pad.data[y:y+b,x:x+a] = cv2.resize(gray,(a,b))
        self.pad.empty = False
        self.pad.update()
        self.recognize()

    def recognize(self):
        self.delay.stop()
        try:
            data = self.pad.data if self.source=="手写板" else read(self.source)
            p, small = self.engine.predict(data)
        except ValueError as exc:
            self.note.setText(str(exc))
            return
        self.thumb.setPixmap(pix(small).scaled(70,70))
        digit = str(p.argmax())
        self.result.setText(digit)
        self.score.setText(f"{p.max():.1%}")
        for (bar,v),prob in zip(self.bars,p):
            bar.setValue(round(1000*float(prob)))
            v.setText(f"{prob:.1%}")
        self.records([[self.source,digit,self.score.text(),"",""]])
        self.note.setText(("置信度偏低，请核对  ·  " if p.max()<.75 else "识别完成  ·  ")+Path(self.source).name[:48])

    def analyzer(self):
        self.delay.stop()
        engine = DigitEngine()
        def analyze(img,p):
            prob,_ = engine.predict(img)
            pred = str(prob.argmax())
            truth = p.parent.name if p.parent.name in list("0123456789") else ""
            return [pred,f"{prob.max():.1%}",truth,("是" if pred==truth else "否") if truth else ""]
        return analyze

    def summary(self,items):
        marked = [v[-1] for v in items if len(v)==5 and v[-1]]
        return f"标签匹配率 {marked.count('是')/len(marked):.2%}" if marked else ""

    def check(self):
        self.pad.data[60:90,90:330] = 255
        cv2.line(self.pad.data,(312,78),(160,360),255,32)
        self.pad.empty = False
        self.pad.update()
        self.recognize()
        assert self.result.text()=="7",self.result.text()


if __name__=="__main__":
    launch(Digit)
