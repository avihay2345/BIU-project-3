import os
import random
from pathlib import Path
from typing import Dict

import soundfile as sf
import numpy as np
import librosa

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

import pytorch_lightning as pl


CHUNK_SIZE = 6.0
SR = 44100
CHUNK_SAMPLES = int(CHUNK_SIZE * SR)
N_FFT = 1024


class RandomChunkDataset(Dataset):
    def __init__(
        self,
        tracks,
        chunk_duration=CHUNK_SIZE,
        sr=SR,
        n_fft=1024,
        hop_length=256
    ):
        self.chunk_duration = chunk_duration
        self.sr = sr
        self.chunk_len = int(chunk_duration * sr)
        self.n_fft = n_fft
        self.hop_length = hop_length

        self.tracks = tracks

        if len(self.tracks) == 0:
            raise RuntimeError("No valid tracks found.")

    def __len__(self):
        return len(self.tracks) * 100  # random sampling budget

    def __getitem__(self, idx):
        track = random.choice(self.tracks)
        max_start = track["duration"] - self.chunk_duration
        start_sec = random.uniform(0, max_start)

        def load(path):
            audio, _ = librosa.load(
                path,
                sr=self.sr,
                offset=start_sec,
                duration=self.chunk_duration
            )
            return audio

        vocals = load(next(track["paths"]["vocals"].iterdir()))
        instrumental = np.zeros(len(vocals))
        for instrument in track["paths"]:
            if instrument != "vocals":
                for sound in track["paths"][instrument].iterdir():
                    inst_sum = load(sound)
                    if len(inst_sum) < len(vocals):
                        inst_sum = np.pad(inst_sum, (0, len(vocals) - len(inst_sum)))
                    elif len(inst_sum) > len(vocals):
                        inst_sum = inst_sum[:len(vocals)]
                    instrumental += inst_sum

        def pad(x):
            if len(x) < self.chunk_len:
                return np.pad(x, (0, self.chunk_len - len(x)))
            return x

        vocals, instrumental = map(pad, [vocals, instrumental])

        mixture = vocals + instrumental
        target = [vocals, instrumental]

        return (
            torch.tensor(mixture, dtype=torch.float32),
            torch.tensor(target, dtype=torch.float32)
        )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = nn.Conv2d(1, 16, 3, padding=1)
        self.enc2 = nn.Conv2d(16, 32, 3, padding=1)
        self.enc3 = nn.Conv2d(32, 64, 3, padding=1)

        self.dec3 = nn.Conv2d(64, 32, 3, padding=1)
        self.dec2 = nn.Conv2d(32, 16, 3, padding=1)
        self.dec1 = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        x = F.relu(self.enc1(x))
        x = F.relu(self.enc2(x))
        x = F.relu(self.enc3(x))

        x = F.relu(self.dec3(x))
        x = F.relu(self.dec2(x))
        x = torch.softmax(self.dec1(x), 1)
        # x = torch.sigmoid(self.dec1(x))

        return x


class Separator(pl.LightningModule):
    def __init__(self, n_fft=1024, hop_length=256, lr=3e-4):
        super().__init__()
        self.writer = SummaryWriter()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.lr = lr
        self.register_buffer(
            "window",
            torch.hann_window(self.n_fft)
        )
        self.net = UNet()
        self.lr = lr

    def training_step(self, batch, batch_idx):
        Y_hat, Y_mag = self.spectrogram(batch)

        loss = F.l1_loss(Y_hat, Y_mag)
        self.log("train_loss", loss, on_step=True, on_epoch=True)
        print(f"[TRAIN] batch={batch_idx}, loss={loss.item():.4f}")
        self.writer.add_scalar("loss/train", loss.item())
        return loss

    def spectrogram(self, batch):
        mixture, target = batch
        # STFT on GPU
        X = torch.stft(
            mixture,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True
        )
        Y = []
        for s in range(target.shape[1]):  # iterate over sources (2)
            source_wave = target[:, s, :]  # [B, T]

            source_stft = torch.stft(
                source_wave,
                n_fft=1024,
                hop_length=256,
                window=self.window,
                return_complex=True
            )  # [B, F, T]

            Y.append(source_stft)

        # stack along source dimension
        Y = torch.stack(Y, dim=1)
        X_mag = torch.abs(X)
        Y_mag = torch.abs(Y)
        X_log = torch.log1p(X_mag)
        M_hat = self.net(X_log.unsqueeze(1))
        Y_hat = M_hat.squeeze(1) * X_mag.unsqueeze(1)
        return Y_hat, Y_mag

    def on_train_epoch_end(self):
        torch.cuda.empty_cache()

    def on_validation_epoch_end(self):
        metrics = self.trainer.callback_metrics
        print(
            f"Epoch {self.current_epoch} | "
            f"train_loss={metrics.get('train_loss')} | "
            f"val_loss={metrics.get('val_loss')}"
        )

    def validation_step(self, batch, batch_idx):
        Y_hat, Y_mag = self.spectrogram(batch)

        loss = F.l1_loss(Y_hat, Y_mag)
        self.log("val_loss", loss, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


def scan_tracks(dataset_root, min_duration=CHUNK_SIZE):
    tracks = []
    for track_dir in Path(dataset_root).iterdir():
        if not track_dir.is_dir():
            continue
        paths = {}
        for instrument in Path(track_dir).iterdir():
            if instrument.is_dir():
                paths[instrument.name] = instrument

        if "vocals" not in paths.keys():
            continue

        duration = librosa.get_duration(path=next(paths["vocals"].iterdir()))
        if duration >= min_duration:
            tracks.append({
                "track_id": track_dir.name,
                "paths": paths,
                "duration": duration
            })
    return tracks


def strip_song_full(model):
    audio, _ = librosa.load(r"D:\Downloads\משינה - נגעה בשמיים 1993.mp3",
                            sr=SR)
    remainder_to_chunk = int(len(audio) % CHUNK_SAMPLES)
    if remainder_to_chunk != 0:
        audio = np.pad(audio, (0, remainder_to_chunk))
    audio = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)  # (1, samples)
    audio = audio.cuda()
    chunks = audio.split(CHUNK_SAMPLES, dim=1)
    out_vocals_full = torch.empty(1)
    out_vocals_full = out_vocals_full.cuda()
    out_instrumental_full = torch.empty(1)
    out_instrumental_full = out_instrumental_full.cuda()
    for chunk in chunks:
        out_vocals, out_instrumental = apply_model(chunk, model)
        out_instrumental_full = torch.cat((out_instrumental_full, out_instrumental), dim=0)
        out_vocals_full = torch.cat((out_vocals_full, out_vocals), dim=0)
    out_instrumental_full = out_instrumental_full.detach().squeeze().cpu().numpy()
    out_vocals_full = out_vocals_full.detach().squeeze().cpu().numpy()
    sf.write("separated_vocals.wav", out_vocals_full, SR)
    sf.write("separated_instrumental.wav", out_instrumental_full, SR)


def apply_model(chunked_audio, model):
    with torch.no_grad():
        X = torch.stft(
            chunked_audio,
            n_fft=model.n_fft,
            hop_length=model.hop_length,
            return_complex=True
        )
    X_mag = X.abs()  # (B, F, T)
    X_phase = torch.angle(X)  # (B, F, T)
    X_log = torch.log1p(X_mag)  # (B, F, T)

    # Net should output (B, 2, F, T) for 2 targets
    M_hat = model.net(X_log.unsqueeze(1))  # input (B,1,F,T) -> (B,2,F,T)

    # Apply masks to linear magnitude
    Y_mag = M_hat * X_mag.unsqueeze(1)  # (B,2,F,T)

    # Recombine with mixture phase (baseline)
    phase = torch.exp(1j * X_phase).unsqueeze(1)  # (B,1,F,T)
    Y_complex = Y_mag * phase  # (B,2,F,T) complex

    # iSTFT supports extra leading dims -> returns (B,2,N)
    vocals_stft = Y_complex[:, 0, :, :]
    acc_stft = Y_complex[:, 1, :, :]
    out_vocals = torch.istft(
        vocals_stft,
        n_fft=model.n_fft,
        hop_length=model.hop_length,
        length=chunked_audio.shape[-1]
    )
    out_instrumental = torch.istft(
        vocals_stft,
        n_fft=model.n_fft,
        hop_length=model.hop_length,
        length=chunked_audio.shape[-1]
    )

    # If you started with (N,), return (N,)
    if out_vocals.shape[0] == 1:
        out_vocals = out_vocals.squeeze(0)
        out_instrumental = out_instrumental.squeeze(0)

    return out_vocals, out_instrumental


def train_model(BATCH_SIZE, DATASET_ROOT, EPOCHS):
    all_tracks = scan_tracks(DATASET_ROOT)
    train_tracks, val_tracks = train_test_split(
        all_tracks,
        test_size=0.1,
        random_state=42
    )
    train_dataset = RandomChunkDataset(
        tracks=train_tracks,
        chunk_duration=CHUNK_SIZE
    )
    val_dataset = RandomChunkDataset(
        tracks=val_tracks,
        chunk_duration=CHUNK_SIZE
    )
    # for i in range(len(train_dataset)):
    #     train_dataset[i] = train_dataset[0]
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    model = Separator(n_fft=1024, hop_length=256, lr=3e-4)
    checkpoint_cb = ModelCheckpoint(
        dirpath="checkpoints",
        filename="separator-{epoch:02d}-{val_loss:.4f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min"
    )
    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        log_every_n_steps=10,
        callbacks=[checkpoint_cb])
    trainer.fit(model, train_loader, val_loader)
    torch.save(model.net.state_dict(), "unet.pth")


def strip_song_example(model):
    audio, _ = librosa.load(r"D:\Downloads\משינה - נגעה בשמיים 1993.mp3",
                            sr=SR,
                            offset=24,
                            duration=CHUNK_SIZE)
    sf.write("in_music.wav", audio, SR)
    audio = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)  # (1, samples)
    audio = audio.cuda()
    audio_out = apply_model(chunked_audio=audio, model=model)
    print(audio - audio_out)
    audio_out = audio_out.squeeze().cpu().numpy()
    sf.write("separated_music.wav", audio_out, SR)


def main():
    DATASET_ROOT = "D:\Downloads\moisesdb\moisesdb_v0.1"
    BATCH_SIZE = 4
    EPOCHS = 5

    name = None
    for f in Path("checkpoints").iterdir():
        name = os.path.join("checkpoints", f.name)
        break
    if name is not None:
        model = Separator.load_from_checkpoint(name)
        model.cuda()
        model.eval()
        strip_song_full(model)
    else:    
        train_model(BATCH_SIZE, DATASET_ROOT, EPOCHS)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")
    print(torch.__version__)
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0))
    main()
