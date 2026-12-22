"""
Графічний інтерфейс для розпізнавання емоцій за мовленням.
Запускайте цей файл (gui.py). Потребує main.py в тій самій папці.
"""
import os
import queue
import sys
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import librosa
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import sounddevice as sd
except Exception:           # бібліотека не встановлена або немає аудіопристрою
    sd = None

import main as core         # наш файл main.py з моделлю та навчанням

try:                        # чіткий текст на екранах з масштабуванням Windows
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

DONE = object()             # сигнал про завершення навчання


class QueueWriter:
    """Перенаправляє print() у чергу, щоб показувати лог у вікні."""
    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(text)

    def flush(self):
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Розпізнавання емоцій за мовленням (CREMA-D)")
        self.geometry("920x760")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.audio = None
        self.audio_path = None
        self.training = False
        self.log_queue = queue.Queue()

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.tab_rec = ttk.Frame(nb)
        self.tab_train = ttk.Frame(nb)
        nb.add(self.tab_rec, text="Розпізнавання")
        nb.add(self.tab_train, text="Навчання моделі")

        self.build_rec_tab()
        self.build_train_tab()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll_log)

    # ====================== ВКЛАДКА «РОЗПІЗНАВАННЯ» ======================
    def build_rec_tab(self):
        top = ttk.Frame(self.tab_rec)
        top.pack(fill="x", padx=10, pady=10)

        ttk.Button(top, text="📂 Обрати аудіофайл…",
                   command=self.choose_file).pack(side="left", padx=3)
        self.btn_play = ttk.Button(top, text="▶ Прослухати",
                                   command=self.play, state="disabled")
        self.btn_play.pack(side="left", padx=3)
        self.btn_stop = ttk.Button(top, text="■ Стоп",
                                   command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=3)
        self.btn_recog = ttk.Button(top, text="🔍 Розпізнати емоцію",
                                    command=self.recognize, state="disabled")
        self.btn_recog.pack(side="left", padx=12)

        self.file_label = ttk.Label(self.tab_rec, text="Файл не обрано",
                                    foreground="gray")
        self.file_label.pack(anchor="w", padx=12)

        self.result_label = ttk.Label(self.tab_rec, text="",
                                      font=("Segoe UI", 18, "bold"))
        self.result_label.pack(pady=10)

        self.fig = Figure(figsize=(7.5, 5.2), dpi=100, constrained_layout=True)
        self.ax_wave = self.fig.add_subplot(211)
        self.ax_prob = self.fig.add_subplot(212)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_rec)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)
        self.draw_waveform()
        self.draw_probs(None)

    def draw_waveform(self):
        ax = self.ax_wave
        ax.clear()
        ax.set_title("Форма сигналу")
        ax.set_xlabel("Час, с")
        if self.audio is not None:
            t = np.arange(len(self.audio)) / core.SR
            ax.plot(t, self.audio, linewidth=0.6)
            ax.set_xlim(0, t[-1] if len(t) else 1)
        self.canvas.draw_idle()

    def draw_probs(self, probs):
        ax = self.ax_prob
        ax.clear()
        names = [core.EMOTION_NAMES[e] for e in core.EMOTIONS]
        ax.set_title("Ймовірності емоцій, %")
        ax.set_xlim(0, 100)
        if probs is None:
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names)
        else:
            best = int(np.argmax(probs))
            colors = ["#2e7d32" if i == best else "#90a4ae" for i in range(len(names))]
            vals = probs * 100
            ax.barh(names, vals, color=colors)
            for i, v in enumerate(vals):
                ax.text(min(v + 1, 88), i, f"{v:.1f}%", va="center")
            ax.invert_yaxis()
        self.canvas.draw_idle()

    def choose_file(self):
        initial = str(core.DATA_DIR) if Path(core.DATA_DIR).is_dir() else os.getcwd()
        path = filedialog.askopenfilename(
            title="Оберіть аудіофайл",
            initialdir=initial,
            filetypes=[("Аудіо", "*.wav *.mp3 *.flac *.ogg"), ("Усі файли", "*.*")],
        )
        if not path:
            return
        self.stop()
        try:
            y, _ = librosa.load(path, sr=core.SR)
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося відкрити файл:\n{e}")
            return
        if len(y) < core.SR * 0.3:
            messagebox.showwarning("Увага", "Запис занадто короткий або порожній.")
        self.audio, self.audio_path = y, path
        self.file_label.config(
            text=f"{Path(path).name}   ({len(y) / core.SR:.2f} с)", foreground="black")
        self.result_label.config(text="")
        for b in (self.btn_play, self.btn_stop, self.btn_recog):
            b.config(state="normal")
        self.draw_waveform()
        self.draw_probs(None)

    def play(self):
        if self.audio is None:
            return
        if sd is None:
            messagebox.showwarning(
                "Немає модуля відтворення",
                "Встановіть бібліотеку sounddevice:\npip install sounddevice")
            return
        try:
            sd.stop()
            sd.play(self.audio, core.SR)
        except Exception as e:
            messagebox.showerror("Помилка відтворення", str(e))

    def stop(self):
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def ensure_model(self):
        if self.model is not None:
            return True
        if not core.MODEL_PATH.exists():
            messagebox.showwarning(
                "Модель не знайдено",
                "Спочатку навчіть модель на вкладці «Навчання моделі».")
            return False
        try:
            model = core.EmotionCNN().to(self.device)
            model.load_state_dict(torch.load(core.MODEL_PATH, map_location=self.device))
            model.eval()
            self.model = model
            return True
        except Exception as e:
            messagebox.showerror("Помилка завантаження моделі", str(e))
            return False

    def recognize(self):
        if self.audio is None or not self.ensure_model():
            return
        try:
            logmel = core.audio_to_logmel(self.audio)
            x = torch.from_numpy(logmel).unsqueeze(0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        except Exception as e:
            messagebox.showerror("Помилка розпізнавання", str(e))
            return
        best = int(np.argmax(probs))
        name = core.EMOTION_NAMES[core.EMOTIONS[best]]
        self.result_label.config(
            text=f"Розпізнана емоція: {name} ({probs[best] * 100:.1f}%)")
        self.draw_probs(probs)

    # ======================= ВКЛАДКА «НАВЧАННЯ» =======================
    def build_train_tab(self):
        f = self.tab_train

        row1 = ttk.Frame(f)
        row1.pack(fill="x", padx=10, pady=(12, 4))
        ttk.Button(row1, text="📁 Обрати папку AudioWAV…",
                   command=self.choose_dataset).pack(side="left")
        self.data_var = tk.StringVar(value=str(core.DATA_DIR))
        ttk.Label(row1, textvariable=self.data_var, foreground="gray").pack(
            side="left", padx=10)

        row1b = ttk.Frame(f)
        row1b.pack(fill="x", padx=10, pady=4)
        ttk.Button(row1b, text="📁 Обрати папку RAVDESS (необов'язково)…",
                   command=self.choose_ravdess).pack(side="left")
        rav = str(core.RAVDESS_DIR) if Path(core.RAVDESS_DIR).is_dir() else "не вказано"
        self.rav_var = tk.StringVar(value=rav)
        ttk.Label(row1b, textvariable=self.rav_var, foreground="gray").pack(
            side="left", padx=10)

        row2 = ttk.Frame(f)
        row2.pack(fill="x", padx=10, pady=4)
        ttk.Label(row2, text="Кількість епох:").pack(side="left")
        self.epochs_var = tk.IntVar(value=core.EPOCHS)
        ttk.Spinbox(row2, from_=1, to=200, width=5,
                    textvariable=self.epochs_var).pack(side="left", padx=6)
        self.btn_train = ttk.Button(row2, text="🚀 Навчити модель",
                                    command=self.start_training)
        self.btn_train.pack(side="left", padx=12)
        self.progress = ttk.Progressbar(row2, mode="indeterminate", length=160)
        self.progress.pack(side="left", padx=6)

        info = ("Пристрій: " + ("GPU (CUDA)" if self.device.type == "cuda" else "процесор (CPU)"))
        ttk.Label(f, text=info, foreground="gray").pack(anchor="w", padx=12)

        log_frame = ttk.Frame(f)
        log_frame.pack(fill="both", expand=True, padx=10, pady=8)
        self.log = tk.Text(log_frame, height=20, wrap="word", font=("Consolas", 10))
        sb = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.config(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        row3 = ttk.Frame(f)
        row3.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(row3, text="Відкрити графіки навчання",
                   command=lambda: self.open_file("training_curves.png")).pack(side="left")
        ttk.Button(row3, text="Відкрити матрицю помилок",
                   command=lambda: self.open_file("confusion_matrix.png")).pack(
            side="left", padx=8)
        ttk.Button(row3, text="Матриця помилок (RAVDESS)",
                   command=lambda: self.open_file("confusion_matrix_ravdess.png")).pack(
            side="left")

    def choose_dataset(self):
        path = filedialog.askdirectory(title="Оберіть папку AudioWAV")
        if path:
            core.DATA_DIR = Path(path)
            self.data_var.set(path)

    def choose_ravdess(self):
        path = filedialog.askdirectory(
            title="Оберіть папку з розпакованим RAVDESS (де Actor_01 ... Actor_24)")
        if path:
            core.RAVDESS_DIR = Path(path)
            self.rav_var.set(path)

    def open_file(self, name):
        p = core.BASE_DIR / name
        if p.exists():
            try:
                os.startfile(p)
            except Exception as e:
                messagebox.showerror("Помилка", str(e))
        else:
            messagebox.showinfo("Файл відсутній", "Спочатку виконайте навчання.")

    def start_training(self):
        if self.training:
            return
        if not core.CACHE_PATH.exists() and not Path(core.DATA_DIR).is_dir():
            messagebox.showerror(
                "Немає даних",
                "Оберіть папку AudioWAV (кнопка зверху) або перевірте DATA_DIR у main.py.")
            return
        try:
            core.EPOCHS = int(self.epochs_var.get())
        except Exception:
            messagebox.showerror("Помилка", "Кількість епох має бути цілим числом.")
            return
        self.training = True
        self.btn_train.config(state="disabled")
        self.progress.start(15)
        self.log.delete("1.0", "end")
        threading.Thread(target=self.train_worker, daemon=True).start()

    def train_worker(self):
        old_stdout = sys.stdout
        sys.stdout = QueueWriter(self.log_queue)
        try:
            core.train_and_test()
        except (Exception, SystemExit):
            traceback.print_exc(file=sys.stdout)
        finally:
            sys.stdout = old_stdout
            self.log_queue.put(DONE)

    def poll_log(self):
        try:
            while True:
                item = self.log_queue.get_nowait()
                if item is DONE:
                    self.training = False
                    self.btn_train.config(state="normal")
                    self.progress.stop()
                    self.model = None          # перезавантажимо нову модель
                    messagebox.showinfo("Готово", "Навчання завершено. Перегляньте лог.")
                else:
                    self.log.insert("end", item)
                    self.log.see("end")
        except queue.Empty:
            pass
        self.after(100, self.poll_log)

    def on_close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
