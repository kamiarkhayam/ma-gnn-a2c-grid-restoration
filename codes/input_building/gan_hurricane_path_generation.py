"""
gan_hurricane_path_generation

GAN for hurricane track generation. Trains generator to epochs 75, 90, 105;
multi-model inference with 1/3 probability per checkpoint. Used for
synthetic hurricane path sampling.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import math
import os
import random
import pickle  # if you want to save real_stats as well

###############################################################################
# GLOBALS
###############################################################################
torch.backends.cudnn.enabled = True
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Resample to 100 points
RESAMPLED_LEN = 100

BATCH_SIZE = 32
EPOCHS = 105
LR = 2e-4
LATENT_DIM = 32

GEN_LAYERS = 3
DISC_LAYERS = 2
GEN_HIDDEN_DIM = 128
DISC_HIDDEN_DIM = 70
DROPOUT = 0.3

G_UPDATES_PER_D = 8

FEATURE_MATCH_WEIGHT = 0.1  # weight 'alpha' for feature matching
CURV_WEIGHT = 0.01          # weight for second-diff curvature
MS_WEIGHT = 0.01            # weight for mode seeking
MARGIN = 0.2                # margin for repulsive mode seeking

# distribution matching weight
DISTRIB_WEIGHT = 0.005

# Checkpoints to save. We only need the generator at these epochs:
CHECKPOINT_EPOCHS = [75, 90, 105]

###############################################################################
# 1. DATA LOADING + RESAMPLING
###############################################################################
def load_data(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    X = data['X'][..., :2]    # (N, T_max, 2)
    lengths = data['lengths'] # (N,)
    return X, lengths

def interpolate_track(track_2d, length):
    L = track_2d.shape[0]
    if L <= 1:
        return np.repeat(track_2d, length, axis=0)
    old_t = np.linspace(0, 1, L)
    new_t = np.linspace(0, 1, length)
    lat_new = np.interp(new_t, old_t, track_2d[:,0])
    lon_new = np.interp(new_t, old_t, track_2d[:,1])
    return np.stack([lat_new, lon_new], axis=-1)

def rotate_track(track_2d, deg):
    rad = deg * math.pi / 180.0
    center = track_2d.mean(axis=0)
    centered = track_2d - center
    cosr, sinr = math.cos(rad), math.sin(rad)
    R = np.array([[cosr, -sinr],[sinr, cosr]])
    rotated = centered @ R.T
    return rotated + center

def augment_track_6ways(track_2d):
    tracks = []
    # shift east
    east = track_2d.copy()
    east[:,1] += 0.5
    tracks.append(east)
    # shift west
    west = track_2d.copy()
    west[:,1] -= 0.5
    tracks.append(west)
    # shift north
    north = track_2d.copy()
    north[:,0] += 0.5
    tracks.append(north)
    # shift south
    south = track_2d.copy()
    south[:,0] -= 0.5
    tracks.append(south)
    # rotate +5
    rot_plus = rotate_track(track_2d, deg=5.0)
    tracks.append(rot_plus)
    # rotate -5
    rot_minus = rotate_track(track_2d, deg=-5.0)
    tracks.append(rot_minus)
    return tracks

def build_dataset(npz_path):
    X_latlon, lengths = load_data(npz_path)
    N = X_latlon.shape[0]
    all_tracks = []
    for i in range(N):
        L = lengths[i]
        track2d = X_latlon[i, :L, :]
        resampled = interpolate_track(track2d, RESAMPLED_LEN)
        all_tracks.append(resampled)
        # 6 augs
        six = augment_track_6ways(resampled)
        all_tracks.extend(six)
    all_tracks = np.stack(all_tracks, axis=0).astype(np.float32)
    print(f"Built dataset with {all_tracks.shape[0]} tracks of shape {all_tracks.shape[1:]}.")
    return all_tracks

###############################################################################
# 2. Real Distribution Stats
###############################################################################
def compute_length(track_2d):
    first = track_2d[0]
    last  = track_2d[-1]
    return np.linalg.norm(last - first)

def compute_orientation(track_2d):
    first = track_2d[0]
    last  = track_2d[-1]
    vec = last - first
    angle = math.atan2(vec[1], vec[0])
    return angle

def compute_macro_curvature(track_2d):
    mid_idx = track_2d.shape[0] // 2
    first = track_2d[0]
    mid   = track_2d[mid_idx]
    last  = track_2d[-1]

    vec1 = mid - first
    vec2 = last - mid
    dot  = vec1[0]*vec2[0] + vec1[1]*vec2[1]
    norm1= np.linalg.norm(vec1)
    norm2= np.linalg.norm(vec2)
    if norm1<1e-6 or norm2<1e-6:
        return 0.0
    cos_val = dot / (norm1*norm2)
    cos_val = max(-1.0, min(1.0, cos_val))
    angle = math.acos(cos_val)
    return angle

def get_real_distribution_stats(all_tracks):
    lengths = []
    orientations = []
    macro_curvs = []
    for t in all_tracks:
        lengths.append(compute_length(t))
        orientations.append(compute_orientation(t))
        macro_curvs.append(compute_macro_curvature(t))
    return {
        'length_mean':      float(np.mean(lengths)),
        'orientation_mean': float(np.mean(orientations)),
        'macrocurv_mean':   float(np.mean(macro_curvs))
    }

###############################################################################
# 3. Dataset + Models
###############################################################################
class TrackDataset(Dataset):
    def __init__(self, coords_2d):
        self.coords = coords_2d
    def __len__(self):
        return self.coords.shape[0]
    def __getitem__(self, idx):
        return self.coords[idx]

class CoordGenerator(nn.Module):
    def __init__(self, latent_dim=32, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.fc_h = nn.Linear(latent_dim, hidden_dim)
        self.fc_c = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout
        )
        self.fc_out = nn.Linear(hidden_dim, 2)

    def forward(self, z, seq_len=100):
        B = z.size(0)
        h0 = torch.tanh(self.fc_h(z)).unsqueeze(0).repeat(self.lstm.num_layers,1,1)
        c0 = torch.tanh(self.fc_c(z)).unsqueeze(0).repeat(self.lstm.num_layers,1,1)

        dummy = torch.zeros(B, seq_len, 1, device=z.device)
        out, _ = self.lstm(dummy, (h0, c0))
        coords = self.fc_out(out)  # (B, seq_len,2)
        return coords

class CoordDiscriminatorFM(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=2, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout
        )
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        hn_top = hn[-1]  # (B, hidden_dim)
        logit = self.fc_out(hn_top)
        return logit, hn_top

###############################################################################
# 4A. Curvature Utility
###############################################################################
def curvature_loss(seq):
    """
    seq: (B, 100, 2)
    For each triple (p_{i-1}, p_i, p_{i+1}) => compute cross2D(v1, v2)/(||v1||*||v2||),
    then penalize the absolute value of that curvature plus the second difference magnitude.
    """
    bsz, T, _ = seq.shape
    if T < 3:
        return torch.zeros(1, device=seq.device)

    p_im1 = seq[:, :-2, :]  # (B, T-2, 2)
    p_i   = seq[:, 1:-1, :] # (B, T-2, 2)
    p_ip1 = seq[:, 2:, :]   # (B, T-2, 2)

    v1 = p_i   - p_im1  # shape (B, T-2, 2)
    v2 = p_ip1 - p_i

    cross = v1[:,:,0]*v2[:,:,1] - v1[:,:,1]*v2[:,:,0]  # (B, T-2)

    norm_v1 = torch.norm(v1, dim=2) + 1e-8
    norm_v2 = torch.norm(v2, dim=2) + 1e-8
    signed_k = cross / (norm_v1*norm_v2)  # (B, T-2)

    second_diff = p_ip1 - 2*p_i + p_im1
    second_diff_sq = (second_diff**2).sum(dim=-1)

    loss_val = signed_k.abs().mean() + second_diff_sq.mean()
    return loss_val

###############################################################################
# 4B. "Repulsive" Mode Seeking Loss
###############################################################################
def repulsive_mode_loss(fakes, latents, pairs=5, margin=0.5):
    """
    Minimizes an objective that encourages fakes to be 'spread out' if their latents
    are also spread out, preventing mode collapse (used in MSGAN or DRGAN style).
    """
    B = fakes.size(0)
    if B < 2:
        return torch.zeros(1, device=fakes.device)
    loss = 0.0
    for _ in range(pairs):
        i, j = np.random.choice(B, 2, replace=False)
        z_i, z_j = latents[i], latents[j]
        f_i, f_j = fakes[i], fakes[j]
        z_dist = torch.norm(z_i - z_j, p=2)
        f_dist = torch.norm(f_i - f_j, p=2)
        diff = margin + z_dist - f_dist
        loss += torch.relu(diff)
    return loss / pairs

###############################################################################
# 4C. Distribution Loss
###############################################################################
def compute_length_np(track2d):
    return np.linalg.norm(track2d[-1] - track2d[0])

def compute_orientation_np(track2d):
    vec = track2d[-1] - track2d[0]
    return math.atan2(vec[1], vec[0])

def compute_macro_curv_np(track2d):
    mid_idx = len(track2d)//2
    first = track2d[0]
    mid   = track2d[mid_idx]
    last  = track2d[-1]
    vec1 = mid - first
    vec2 = last - mid
    dot  = vec1[0]*vec2[0] + vec1[1]*vec2[1]
    norm1= np.linalg.norm(vec1)
    norm2= np.linalg.norm(vec2)
    if norm1<1e-6 or norm2<1e-6:
        return 0.0
    cos_val = dot/(norm1*norm2)
    cos_val = max(-1.0, min(1.0, cos_val))
    angle = math.acos(cos_val)
    return angle

def distribution_loss(fake_coords, real_stats):
    """
    For each sample in 'fake_coords' (B,100,2),
    measure length/orientation/macro_curv => average => compare to real means
    MSE of difference in means
    """
    B = fake_coords.size(0)
    lengths = []
    orients = []
    macros  = []
    for b in range(B):
        arr = fake_coords[b].detach().cpu().numpy()
        lengths.append(compute_length_np(arr))
        orients.append(compute_orientation_np(arr))
        macros.append(compute_macro_curv_np(arr))
    mean_len  = np.mean(lengths)
    mean_ori  = np.mean(orients)
    mean_macr = np.mean(macros)

    l_err = (mean_len  - real_stats['length_mean'])**2
    o_err = (mean_ori  - real_stats['orientation_mean'])**2
    m_err = (mean_macr - real_stats['macrocurv_mean'])**2
    return torch.tensor(l_err + o_err + m_err, device=fake_coords.device, dtype=torch.float32)

###############################################################################
# 5. Training with all four losses: BCE + feature match + curvature + mode seeking + distribution
###############################################################################
def train_coord_gan(gen, disc, coords_dataset, real_stats,
                    epochs=EPOCHS, lr=LR, latent_dim=LATENT_DIM,
                    fm_weight=FEATURE_MATCH_WEIGHT,
                    curv_weight=CURV_WEIGHT,
                    ms_weight=MS_WEIGHT,
                    dist_weight=DISTRIB_WEIGHT,
                    margin=MARGIN,
                    checkpoint_epochs=CHECKPOINT_EPOCHS,
                    checkpoint_dir='checkpoints'):
    """
    Train the generator and discriminator with the given settings, and
    save the generator state_dict at the specified checkpoint epochs.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)  # Create directory if needed

    loader = DataLoader(coords_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    gen.to(device)
    disc.to(device)

    g_opt = optim.Adam(gen.parameters(), lr=lr, betas=(0.5,0.999))
    d_opt = optim.Adam(disc.parameters(), lr=lr*0.15, betas=(0.5,0.999))
    bce   = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        for real_coords in loader:
            real_coords = real_coords.to(device)
            B = real_coords.size(0)

            # real=1, fake=0
            real_labels = torch.ones(B,1, device=device)
            fake_labels = torch.zeros(B,1, device=device)

            # tiny noise to real coords
            real_coords += 0.001*torch.randn_like(real_coords)

            # ==== DISCRIMINATOR ====
            d_opt.zero_grad()

            d_logit_real, d_feat_real = disc(real_coords)
            d_loss_real = bce(d_logit_real, real_labels)

            z  = torch.randn(B, latent_dim, device=device) * 1.4
            f  = gen(z)
            d_logit_fake, d_feat_fake = disc(f.detach())
            d_loss_fake = bce(d_logit_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_opt.step()

            # stash real feat
            d_feat_real = d_feat_real.detach()

            # ==== GENERATOR ====
            for _ in range(G_UPDATES_PER_D):
                g_opt.zero_grad()

                z2  = torch.randn(B, latent_dim, device=device)
                f2  = gen(z2)
                d_logit_f2, d_feat_f2 = disc(f2)

                # BCE => want real=1
                gan_loss = bce(d_logit_f2, torch.ones_like(d_logit_f2))

                # feature match
                fm_val = 0.0
                if fm_weight>0:
                    fm_val = nn.functional.mse_loss(
                        d_feat_f2.mean(dim=0),
                        d_feat_real.mean(dim=0)
                    )

                # second-diff curvature
                curv_val = 0.0
                if curv_weight>0:
                    curv_val = curvature_loss(f2)

                # mode seeking
                ms_val = 0.0
                if ms_weight>0:
                    ms_val = repulsive_mode_loss(f2, z2, pairs=5, margin=margin)

                # distribution matching
                dist_val = 0.0
                if dist_weight>0:
                    dist_val = distribution_loss(f2, real_stats)

                g_loss = gan_loss
                g_loss += fm_weight*fm_val
                g_loss += curv_weight*curv_val
                g_loss += ms_weight*ms_val
                g_loss += dist_weight*dist_val

                g_loss.backward()
                g_opt.step()

        # END of one epoch
        if (epoch+1) % 10 == 0:
            print(f"[Epoch {epoch+1}/{epochs}] "
                  f"D_loss={d_loss.item():.4f}, G_loss={g_loss.item():.4f} "
                  f"FM={fm_val:.4f}, CURV={curv_val:.4f}, MS={ms_val:.4f}, DIST={dist_val:.4f}")

        # Save the generator at checkpoint epochs
        if (epoch+1) in checkpoint_epochs:
            ckpt_path = os.path.join(checkpoint_dir, f"generator_epoch{epoch+1}.pth")
            torch.save(gen.state_dict(), ckpt_path)
            print(f"Saved generator checkpoint at epoch {epoch+1} -> {ckpt_path}")

    return gen, disc

###############################################################################
# 6. Plot utility
###############################################################################
def plot_tracks(real_coords, fake_coords, num=5):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    # Mark a reference city (e.g., Houston)
    houston_coords = (29.7601, -95.3701)

    # Real Tracks Sample
    axes[0].set_title(f"Real Tracks Sample")
    idx_real = np.random.choice(real_coords.shape[0], size=num, replace=False)
    for idx in idx_real:
        track = real_coords[idx]
        axes[0].plot(track[:, 1], track[:, 0], lw=2)
    axes[0].scatter(houston_coords[1], houston_coords[0], color='red', marker='*', s=150, label='Houston')

    # Fake Tracks Sample
    axes[1].set_title("Fake Tracks Sample")
    idx_fake = np.random.choice(fake_coords.shape[0], size=num, replace=False)
    for idx in idx_fake:
        track = fake_coords[idx]
        axes[1].plot(track[:, 1], track[:, 0], lw=2)
    axes[1].scatter(houston_coords[1], houston_coords[0], color='red', marker='*', s=150, label='Houston')

    for ax in axes:
        ax.grid(True)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.legend()  # Add legend to display Houston marker

    plt.tight_layout()
    plt.show()

###############################################################################
# 7. Multi-Generator Inference
###############################################################################
def multi_model_inference(z, generator_paths, latent_dim=LATENT_DIM, device=device):
    """
    Given a single noise vector z or a batch of noise vectors z, choose
    one of the saved generators at random (1/3 chance each), load it,
    and generate the corresponding tracks.

    generator_paths: list of 3 paths to .pth files (for epoch 75, 90, 105)
    """
    # Randomly pick one generator checkpoint
    chosen_path = random.choice(generator_paths)

    # Load the generator's state
    gen = CoordGenerator(latent_dim=latent_dim, hidden_dim=GEN_HIDDEN_DIM, 
                         num_layers=GEN_LAYERS, dropout=DROPOUT).to(device)
    gen.load_state_dict(torch.load(chosen_path, map_location=device))
    gen.eval()

    with torch.no_grad():
        return gen(z)

###############################################################################
# MAIN
###############################################################################
def main():
    import os
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    _codes_dir = os.path.dirname(_this_dir)
    _base = os.path.dirname(_codes_dir)
    # Example NPZ path:
    npz_path = os.path.join(_base, "inputs", "Data", "filtered_hurdat2_for_GAN.npz")

    # 1) Build dataset
    coords_all = build_dataset(npz_path)
    dataset    = TrackDataset(coords_all)

    # 2) Compute real distribution stats
    real_stats = get_real_distribution_stats(coords_all)
    print("Real distribution means:", real_stats)

    # Optionally, save real_stats for future usage in other scripts:
    with open("real_stats.pkl", "wb") as f:
        pickle.dump(real_stats, f)
    print("Saved real_stats to real_stats.pkl")

    # 3) Initialize G + D
    generator = CoordGenerator(
        latent_dim=LATENT_DIM,
        hidden_dim=GEN_HIDDEN_DIM,
        num_layers=GEN_LAYERS,
        dropout=DROPOUT
    )
    discriminator = CoordDiscriminatorFM(
        hidden_dim=DISC_HIDDEN_DIM,
        num_layers=DISC_LAYERS,
        dropout=DROPOUT
    )

    # 4) Train
    generator, discriminator = train_coord_gan(
        generator, 
        discriminator, 
        coords_dataset=dataset, 
        real_stats=real_stats, 
        epochs=EPOCHS, 
        lr=LR, 
        latent_dim=LATENT_DIM,
        fm_weight=FEATURE_MATCH_WEIGHT,
        curv_weight=CURV_WEIGHT,
        ms_weight=MS_WEIGHT,
        dist_weight=DISTRIB_WEIGHT,
        margin=MARGIN,
        checkpoint_epochs=CHECKPOINT_EPOCHS,
        checkpoint_dir='checkpoints'
    )

    # 5) Evaluate final generator (the one after 105 epochs) or do multi-model
    #    inference from the saved ones.

    # Let's do a quick sample with the final generator:
    generator.eval()
    N_SAMPLES = 100
    z = torch.randn(N_SAMPLES, LATENT_DIM, device=device) * 2
    with torch.no_grad():
        fake_coords_final = generator(z).cpu().numpy()

    # 6) Plot some samples
    plot_tracks(coords_all, fake_coords_final, num=50)

    # 7) Example: multi-model inference from the 3 saved checkpoints
    #    Suppose we want 20 samples, each picked from random generator among ep75, ep90, ep105
    saved_gen_paths = [
        os.path.join('checkpoints', 'generator_epoch75.pth'),
        os.path.join('checkpoints', 'generator_epoch90.pth'),
        os.path.join('checkpoints', 'generator_epoch105.pth'),
    ]

    z_multi = torch.randn(50, LATENT_DIM, device=device) * 2
    # We'll gather the fakes by picking a random generator for each sample
    fakes_multi_list = []
    for i in range(50):
        # pick single z
        single_z = z_multi[i].unsqueeze(0)  # shape (1, latent_dim)
        out = multi_model_inference(single_z, saved_gen_paths)
        fakes_multi_list.append(out.squeeze(0).cpu().numpy())

    fakes_multi_array = np.stack(fakes_multi_list, axis=0)  # shape (20, 100, 2)

    # We can plot them to see the variety from 3 different epochs
    plot_tracks(coords_all, fakes_multi_array, num=50)


if __name__ == "__main__":
    main()
