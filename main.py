"""
Розпізнавання емоцій за аудіозаписом мовлення (CREMA-D) методом глибокого навчання.

Запуск:
    python main.py                      - підготовка ознак + навчання + тестування
    python main.py predict файл.wav     - передбачення емоції для одного файлу
"""
import random
import sys
from pathlib import Path

import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================ НАЛАШТУВАННЯ ============================
# !!! ВКАЖІТЬ СВІЙ ШЛЯХ до папки AudioWAV (літера r перед лапками обов'язкова)
DATA_DIR = Path(r"C:\datasets\crema-d-mirror\AudioWAV")

BASE_DIR = Path(__file__).resolve().parent      # папка зі скриптом
CACHE_PATH = BASE_DIR / "features_cache.npz"
RAVDESS_CACHE_PATH = BASE_DIR / "features_ravdess.npz"
MODEL_PATH = BASE_DIR / "best_model.pt"

# --- RAVDESS (необов'язково): папка, куди розпаковано Audio_Speech_Actors_01-24.zip
# (усередині мають бути папки Actor_01 ... Actor_24). Якщо папки немає - навчання
# йде лише на CREMA-D.
RAVDESS_DIR = Path(r"C:\datasets\RAVDESS")
RAVDESS_TRAIN_ACTORS = range(1, 13)    # актори 1-12  -> навчання (6 чол. + 6 жін.)
RAVDESS_VAL_ACTORS = range(13, 17)     # актори 13-16 -> валідація
                                       # актори 17-24 -> тест (модель їх не бачить)
RAVDESS_REPEAT = 3                     # у скільки разів "підсилити" RAVDESS у навчанні
# коди емоцій RAVDESS -> наші мітки (02 "спокійна" і 08 "подив" пропускаємо)
RAVDESS_EMOTIONS = {"01": "NEU", "03": "HAP", "04": "SAD",
                    "05": "ANG", "06": "FEA", "07": "DIS"}

SR = 16000          # частота дискретизації
DURATION = 3.0      # довжина кліпу в секундах (обрізаємо/доповнюємо)
N_MELS = 64         # кількість мел-смуг
N_FFT = 1024
HOP = 512

EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
EMOTION_NAMES = {
    "ANG": "Гнів", "DIS": "Відраза", "FEA": "Страх",
    "HAP": "Радість", "NEU": "Нейтральна", "SAD": "Сум",
}

EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
SEED = 42
# =====================================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------ ОЗНАКИ ------------------------------
def audio_to_logmel(y):
    """Сигнал -> лог-мел-спектрограма фіксованого розміру (N_MELS, T)."""
    y, _ = librosa.effects.trim(y, top_db=30)          # прибираємо тишу по краях
    target = int(SR * DURATION)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)   # стандартизація
    return logmel.astype(np.float32)


def parse_filename(path):
    """1001_DFA_ANG_XX.wav -> (id актора, емоція)."""
    parts = path.stem.split("_")
    return int(parts[0]), parts[2]


def build_cache():
    files = sorted(DATA_DIR.glob("*.wav"))
    if not files:
        sys.exit(f"Не знайдено .wav файлів у {DATA_DIR}. Перевірте DATA_DIR.")
    print(f"Знайдено {len(files)} файлів. Витягуємо ознаки...")

    X, labels, actors, skipped = [], [], [], 0
    for i, f in enumerate(files, 1):
        try:
            actor, emo = parse_filename(f)
            if emo not in EMOTIONS:
                continue
            y, _ = librosa.load(f, sr=SR)
            if len(librosa.effects.trim(y, top_db=30)[0]) < SR * 0.5:
                skipped += 1            # майже порожній/зіпсований файл
                continue
            X.append(audio_to_logmel(y))
            labels.append(EMOTIONS.index(emo))
            actors.append(actor)
        except Exception as e:
            skipped += 1
            print(f"Пропущено {f.name}: {e}")
        if i % 500 == 0:
            print(f"  оброблено {i}/{len(files)}")

    X = np.stack(X)
    np.savez_compressed(CACHE_PATH, X=X, y=np.array(labels), actors=np.array(actors))
    print(f"Готово: {len(X)} зразків, пропущено {skipped}. Збережено в {CACHE_PATH}")


def load_cache():
    if not CACHE_PATH.exists():
        build_cache()
    d = np.load(CACHE_PATH)
    return d["X"], d["y"], d["actors"]


def build_ravdess_cache():
    files = sorted(Path(RAVDESS_DIR).rglob("*.wav"))
    print(f"RAVDESS: знайдено {len(files)} файлів. Витягуємо ознаки...")
    X, labels, actors = [], [], []
    for f in files:
        parts = f.stem.split("-")       # 03-01-05-01-02-01-12
        if len(parts) != 7 or parts[1] != "01":      # лише мовлення (не пісні)
            continue
        emo = RAVDESS_EMOTIONS.get(parts[2])
        if emo is None:
            continue
        try:
            y, _ = librosa.load(f, sr=SR)
            if len(librosa.effects.trim(y, top_db=30)[0]) < SR * 0.5:
                continue
            X.append(audio_to_logmel(y))
            labels.append(EMOTIONS.index(emo))
            actors.append(int(parts[6]))
        except Exception as e:
            print(f"Пропущено {f.name}: {e}")
    if not X:
        return None
    np.savez_compressed(RAVDESS_CACHE_PATH, X=np.stack(X),
                        y=np.array(labels), actors=np.array(actors))
    print(f"RAVDESS: збережено {len(X)} зразків у {RAVDESS_CACHE_PATH}")
    return True


def load_all_data():
    """CREMA-D (+ RAVDESS, якщо є). Повертає X, y, actors, src (0=CREMA-D, 1=RAVDESS)."""
    X, y, actors = load_cache()
    src = np.zeros(len(y), dtype=int)
    has_ravdess = Path(RAVDESS_DIR).is_dir() and any(Path(RAVDESS_DIR).rglob("*.wav"))
    if has_ravdess:
        if not RAVDESS_CACHE_PATH.exists():
            build_ravdess_cache()
        if RAVDESS_CACHE_PATH.exists():
            r = np.load(RAVDESS_CACHE_PATH)
            X = np.concatenate([X, r["X"]])
            y = np.concatenate([y, r["y"]])
            actors = np.concatenate([actors, r["actors"]])
            src = np.concatenate([src, np.ones(len(r["y"]), dtype=int)])
    else:
        print("RAVDESS не знайдено - навчання лише на CREMA-D.")
    return X, y, actors, src


def split_by_actor(actors, seed=SEED):
    """Розділення за акторами: один актор потрапляє лише в одну вибірку."""
    uniq = np.unique(actors)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train, n_val = int(n * 0.70), int(n * 0.15)
    train_a = set(uniq[:n_train])
    val_a = set(uniq[n_train:n_train + n_val])
    idx = np.arange(len(actors))
    tr = idx[[a in train_a for a in actors]]
    va = idx[[a in val_a for a in actors]]
    te = idx[[(a not in train_a and a not in val_a) for a in actors]]
    return tr, va, te


def split_data(actors, src):
    """Повертає train, val, test_crema, test_ravdess (індекси)."""
    idx = np.arange(len(actors))
    c = idx[src == 0]
    r = idx[src == 1]
    c_tr, c_va, c_te = [c[i] for i in split_by_actor(actors[c])]
    tr_a, va_a = set(RAVDESS_TRAIN_ACTORS), set(RAVDESS_VAL_ACTORS)
    ra = actors[r]
    r_tr = r[np.array([a in tr_a for a in ra], dtype=bool)]
    r_va = r[np.array([a in va_a for a in ra], dtype=bool)]
    r_te = r[np.array([(a not in tr_a and a not in va_a) for a in ra], dtype=bool)]
    train = np.concatenate([c_tr] + [r_tr] * RAVDESS_REPEAT)
    val = np.concatenate([c_va, r_va])
    return train, val, c_te, r_te


# ------------------------------ ДАТАСЕТ ------------------------------
class EmotionDataset(Dataset):
    def __init__(self, X, y, train=False):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.train:  # SpecAugment: випадкові маски по частоті та часу
            f = random.randint(0, 10)
            f0 = random.randint(0, N_MELS - f)
            x[f0:f0 + f, :] = 0
            t = random.randint(0, 15)
            t0 = random.randint(0, x.shape[1] - t)
            x[:, t0:t0 + t] = 0
        return torch.from_numpy(x).unsqueeze(0), int(self.y[i])


# ------------------------------ МОДЕЛЬ ------------------------------
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EmotionCNN(nn.Module):
    def __init__(self, n_classes=len(EMOTIONS)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32), conv_block(32, 64),
            conv_block(64, 128), conv_block(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ------------------------------ НАВЧАННЯ ------------------------------
def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return total_loss / total, correct / total


def plot_history(hist):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Епоха"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train")
    ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Епоха"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "training_curves.png", dpi=150)
    plt.close()


def plot_confusion(cm, names, filename="confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45); ax.set_yticklabels(names)
    ax.set_xlabel("Передбачено"); ax.set_ylabel("Справжня емоція")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(BASE_DIR / filename, dpi=150)
    plt.close()


def train_and_test():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Пристрій:", device)

    X, y, actors, src = load_all_data()
    tr, va, te_c, te_r = split_data(actors, src)
    print(f"Train: {len(tr)} (з урахуванням повторів RAVDESS), Val: {len(va)}, "
          f"Test CREMA-D: {len(te_c)}, Test RAVDESS: {len(te_r)}")

    mk = lambda idx, train: DataLoader(
        EmotionDataset(X[idx], y[idx], train),
        batch_size=BATCH_SIZE, shuffle=train, num_workers=0,
    )
    train_dl, val_dl = mk(tr, True), mk(va, False)

    model = EmotionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, train_dl, device, criterion, optimizer)
        vl, vacc = run_epoch(model, val_dl, device, criterion)
        scheduler.step(vl)
        for k, v in zip(hist, (tl, vl, ta, vacc)):
            hist[k].append(v)
        mark = ""
        if vacc > best_val:
            best_val = vacc
            torch.save(model.state_dict(), MODEL_PATH)
            mark = "  <- найкраща"
        print(f"Епоха {epoch:02d}/{EPOCHS} | train loss {tl:.3f} acc {ta:.3f} "
              f"| val loss {vl:.3f} acc {vacc:.3f}{mark}")

    plot_history(hist)

    # Тестування найкращої моделі
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    names = [EMOTION_NAMES[e] for e in EMOTIONS]

    def evaluate(idx, title, png):
        if len(idx) == 0:
            return
        dl = DataLoader(EmotionDataset(X[idx], y[idx], False),
                        batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in dl:
                preds += model(xb.to(device)).argmax(1).cpu().tolist()
                trues += yb.tolist()
        labels = list(range(len(EMOTIONS)))
        print(f"\n=== {title} ({len(idx)} зразків) ===")
        print(classification_report(trues, preds, labels=labels, target_names=names,
                                    digits=3, zero_division=0))
        plot_confusion(confusion_matrix(trues, preds, labels=labels), names, png)

    evaluate(te_c, "Тест CREMA-D (нові актори)", "confusion_matrix.png")
    evaluate(te_r, "Тест RAVDESS (актори, яких модель не бачила)",
             "confusion_matrix_ravdess.png")
    print("Збережено: training_curves.png, confusion_matrix.png, "
          "confusion_matrix_ravdess.png, best_model.pt")


# ----------------------------- ПЕРЕДБАЧЕННЯ -----------------------------
def predict(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    y, _ = librosa.load(path, sr=SR)
    x = torch.from_numpy(audio_to_logmel(y)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    print(f"\nФайл: {path}")
    for i in np.argsort(-probs):
        print(f"  {EMOTION_NAMES[EMOTIONS[i]]:<12} {probs[i] * 100:5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        predict(sys.argv[2])
    else:
        train_and_test()
