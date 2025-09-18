import sys, os, json
from pathlib import Path
from PySide6 import QtWidgets, QtCore
from .cli import main as cli_main

class Worker(QtCore.QThread):
    finished_ok = QtCore.Signal(str)
    finished_err = QtCore.Signal(str)
    args = []

    def run(self):
        try:
            argv_bak = sys.argv
            sys.argv = ["wcut"] + self.args
            cli_main()
            sys.argv = argv_bak
            self.finished_ok.emit("Done")
        except SystemExit as e:
            code = int(getattr(e,'code',0) or 0)
            if code == 0: self.finished_ok.emit("Done")
            else: self.finished_err.emit(f"Exited {code}")
        except Exception as e:
            self.finished_err.emit(str(e))

class GUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("wcut-ai — macOS")
        self.setMinimumWidth(760)

        # Inputs
        self.input_edit = QtWidgets.QLineEdit()
        btn_in = QtWidgets.QPushButton("Browse…")
        btn_in.clicked.connect(self.pick_input)
        self.out_edit = QtWidgets.QLineEdit("out")
        btn_out = QtWidgets.QPushButton("Browse…")
        btn_out.clicked.connect(self.pick_out)
        self.music_edit = QtWidgets.QLineEdit()
        btn_mus = QtWidgets.QPushButton("Music…")
        btn_mus.clicked.connect(self.pick_music)

        # ASR
        self.asr_combo = QtWidgets.QComboBox(); self.asr_combo.addItems(["tiny","base","small","medium","large-v3"])
        self.device_combo = QtWidgets.QComboBox(); self.device_combo.addItems(["auto","cpu","cuda"])

        # AI
        self.ai_check = QtWidgets.QCheckBox("AI script cleanup (OpenAI)")
        self.model_combo = QtWidgets.QComboBox(); self.model_combo.addItems(["gpt-5-mini","gpt-5","gpt-5-nano"])
        self.effort_combo = QtWidgets.QComboBox(); self.effort_combo.addItems(["minimal","low","medium","high"])
        self.api_key_edit = QtWidgets.QLineEdit()
        self.api_key_edit.setPlaceholderText("OPENAI_API_KEY (leave empty to use env)")
        self.api_key_edit.setEchoMode(QtWidgets.QLineEdit.Password)

        # Voice enhance
        self.denoise_combo = QtWidgets.QComboBox(); self.denoise_combo.addItems(["arnndn","afftdn","anlmdn","deepfilternet","off"])
        self.hp_spin = QtWidgets.QSpinBox(); self.hp_spin.setRange(0,200); self.hp_spin.setValue(80)
        self.deesser_check = QtWidgets.QCheckBox("De-esser"); self.deesser_check.setChecked(True)
        self.deess_int = QtWidgets.QSpinBox(); self.deess_int.setRange(0,3); self.deess_int.setValue(1)
        self.comp_check = QtWidgets.QCheckBox("Compressor"); self.comp_check.setChecked(True)
        self.comp_thresh = QtWidgets.QDoubleSpinBox(); self.comp_thresh.setRange(-60,0); self.comp_thresh.setValue(-18.0)
        self.comp_ratio  = QtWidgets.QDoubleSpinBox(); self.comp_ratio.setRange(1.0,20.0); self.comp_ratio.setValue(3.0)
        self.comp_attack = QtWidgets.QSpinBox(); self.comp_attack.setRange(1,200); self.comp_attack.setValue(5)
        self.comp_release= QtWidgets.QSpinBox(); self.comp_release.setRange(10,1000); self.comp_release.setValue(50)
        self.comp_makeup = QtWidgets.QDoubleSpinBox(); self.comp_makeup.setRange(-24,24); self.comp_makeup.setValue(6.0)

        # Toggles
        self.loudnorm = QtWidgets.QCheckBox("EBU R128 loudness")
        self.burn = QtWidgets.QCheckBox("Burn-in captions"); self.burn.setChecked(True)
        self.soft = QtWidgets.QCheckBox("Also write soft subs")

        # Run
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.clicked.connect(self.run)
        self.progress = QtWidgets.QProgressBar()
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True)

        form = QtWidgets.QFormLayout()
        hl_in = QtWidgets.QHBoxLayout(); hl_in.addWidget(self.input_edit); hl_in.addWidget(btn_in)
        form.addRow("Input:", self.wrap(hl_in))
        hl_out= QtWidgets.QHBoxLayout(); hl_out.addWidget(self.out_edit); hl_out.addWidget(btn_out)
        form.addRow("Output:", self.wrap(hl_out))
        hl_mus= QtWidgets.QHBoxLayout(); hl_mus.addWidget(self.music_edit); hl_mus.addWidget(btn_mus)
        form.addRow("Music:", self.wrap(hl_mus))

        grid1 = QtWidgets.QGridLayout()
        grid1.addWidget(QtWidgets.QLabel("Whisper:"),0,0); grid1.addWidget(self.asr_combo,0,1)
        grid1.addWidget(QtWidgets.QLabel("Device:"),0,2); grid1.addWidget(self.device_combo,0,3)
        form.addRow(self.bold("Transcription"), self.wrap(grid1))

        grid2 = QtWidgets.QGridLayout()
        grid2.addWidget(self.ai_check,0,0)
        grid2.addWidget(QtWidgets.QLabel("Model:"),1,0); grid2.addWidget(self.model_combo,1,1)
        grid2.addWidget(QtWidgets.QLabel("Effort:"),1,2); grid2.addWidget(self.effort_combo,1,3)
        grid2.addWidget(QtWidgets.QLabel("API key:"),2,0); grid2.addWidget(self.api_key_edit,2,1,1,3)
        form.addRow(self.bold("AI cleanup"), self.wrap(grid2))

        grid3 = QtWidgets.QGridLayout()
        grid3.addWidget(QtWidgets.QLabel("Denoise:"),0,0); grid3.addWidget(self.denoise_combo,0,1)
        grid3.addWidget(QtWidgets.QLabel("High-pass:"),0,2); grid3.addWidget(self.hp_spin,0,3)
        grid3.addWidget(self.deesser_check,1,0); grid3.addWidget(QtWidgets.QLabel("Intensity:"),1,1); grid3.addWidget(self.deess_int,1,2)
        grid3.addWidget(self.comp_check,2,0)
        grid3.addWidget(QtWidgets.QLabel("Thresh dB:"),2,1); grid3.addWidget(self.comp_thresh,2,2)
        grid3.addWidget(QtWidgets.QLabel("Ratio:"),2,3); grid3.addWidget(self.comp_ratio,2,4)
        grid3.addWidget(QtWidgets.QLabel("Attack:"),3,1); grid3.addWidget(self.comp_attack,3,2)
        grid3.addWidget(QtWidgets.QLabel("Release:"),3,3); grid3.addWidget(self.comp_release,3,4)
        grid3.addWidget(QtWidgets.QLabel("Make-up:"),3,5); grid3.addWidget(self.comp_makeup,3,6)
        form.addRow(self.bold("Voice"), self.wrap(grid3))

        hl_flags = QtWidgets.QHBoxLayout()
        hl_flags.addWidget(self.loudnorm); hl_flags.addWidget(self.burn); hl_flags.addWidget(self.soft)
        form.addRow(" ", self.wrap(hl_flags))

        form.addRow(self.run_btn, self.progress)
        form.addRow(self.log)
        self.setLayout(form)

    def bold(self, t):
        lab = QtWidgets.QLabel(t); f = lab.font(); f.setBold(True); lab.setFont(f); return lab
    def wrap(self, l):
        w = QtWidgets.QWidget(); w.setLayout(l); return w

    def pick_input(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select video", "", "Video (*.mp4 *.mov *.mkv);;All (*)")
        if path: self.input_edit.setText(path)
    def pick_music(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select music", "", "Audio (*.mp3 *.wav *.m4a);;All (*)")
        if path: self.music_edit.setText(path)
    def pick_out(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder")
        if path: self.out_edit.setText(path)

    def run(self):
        args = []
        if not self.input_edit.text():
            QtWidgets.QMessageBox.warning(self,"Missing input","Choose an input"); return
        args += ["--input", self.input_edit.text()]
        args += ["--out", self.out_edit.text()]
        args += ["--asr-model", self.asr_combo.currentText()]
        args += ["--device", self.device_combo.currentText()]
        if self.music_edit.text(): args += ["--music", self.music_edit.text()]
        # AI
        if self.ai_check.isChecked():
            args += ["--ai-clean","--ai-model", self.model_combo.currentText(),"--ai-effort", self.effort_combo.currentText()]
            if self.api_key_edit.text(): args += ["--openai-api-key", self.api_key_edit.text()]
        # Voice
        args += ["--denoise", self.denoise_combo.currentText(), "--hp", str(self.hp_spin.value())]
        if self.deesser_check.isChecked(): args += ["--deesser","--deess-intensity", str(self.deess_int.value())]
        if self.comp_check.isChecked(): args += [
            "--compressor","--comp-thresh", str(self.comp_thresh.value()), "--comp-ratio", str(self.comp_ratio.value()),
            "--comp-attack", str(self.comp_attack.value()), "--comp-release", str(self.comp_release.value()),
            "--comp-makeup", str(self.comp_makeup.value())]
        if self.loudnorm.isChecked(): args += ["--loudnorm"]
        if self.burn.isChecked(): args += ["--burn-subs"]
        if self.soft.isChecked(): args += ["--soft-subs"]

        self.run_btn.setEnabled(False); self.progress.setRange(0,0); self.log.clear()
        self.worker = Worker(); self.worker.args = args
        self.worker.finished_ok.connect(self.on_done)
        self.worker.finished_err.connect(self.on_err)
        self.worker.start()

    def on_done(self, s): self.progress.setRange(0,1); self.progress.setValue(1); self.run_btn.setEnabled(True); self.log.appendPlainText(s)
    def on_err(self, s):  self.progress.setRange(0,1); self.progress.setValue(1); self.run_btn.setEnabled(True); self.log.appendPlainText("Error: "+s)

def main():
    app = QtWidgets.QApplication(sys.argv)
    g = GUI(); g.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
