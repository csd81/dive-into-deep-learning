# Diffusion Models — Part 4 of 4

Part 4 of 4 of [Diffusion Models](23_chapter_diffusion-models.md).

## Latent Diffusion and Transformers <a id="sec_diffusion-latent" name="sec_diffusion-latent"></a>

Running a diffusion model directly in pixel space evaluates the denoising network across every pixel at every sampling step. While $28 \times 28$ grayscale images contain only $784$ values, a $512 \times 512$ RGB photograph contains $786{,}432$, and as [Noise Levels and Image Scales](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#subsec_diffusion-design-space-scales) showed, most of these high-frequency dimensions carry imperceptible fine texture. *Latent diffusion* (Rombach et al., 2022) separates perceptual compression from semantic generation: a variational autoencoder first compresses each image into a lower-dimensional spatial grid of *latents*, and the diffusion model trains and samples in this latent space at a fraction of the per-step FLOPs, running the decoder only once per generated sample.

A second architectural shift replaces the convolutional U-Net with a *diffusion transformer* (DiT) (Peebles & Xie, 2023) that processes the image or latent grid as a sequence of patch tokens modulated by adaptive layer normalization (`adaLN-Zero`). In this section we train a KL-regularized convolutional autoencoder on Fashion-MNIST, run velocity flow matching on its $7 \times 7 \times 4$ latents, diagnose the trade-off between decoder distortion and latent modelability (Dieleman, 2025), and compare U-Net and DiT backbones across compute scales.

<a id="latent-diffusion-latent-diffusion-and-transformers" name="latent-diffusion-latent-diffusion-and-transformers"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="latent-diffusion-latent-diffusion-and-transformers-1" name="latent-diffusion-latent-diffusion-and-transformers-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Perceptual Compression <a id="perceptual-compression" name="perceptual-compression"></a>

#### The Cost of Pixels <a id="the-cost-of-pixels" name="the-cost-of-pixels"></a>

Every sampling step evaluates the network on the whole image. A convolution
applies its kernel at every pixel, so the cost of a U-Net grows with the
number of pixels; attention compares every position with every other, so
its cost grows with their square. A $512 \times 512$ color image holds
$512 \cdot 512 \cdot 3 = 786{,}432$ numbers, and a sampler of fifty steps
touches each of them fifty times. Most of these numbers describe detail.
Write an image in a Fourier basis: the number of frequencies up to $k$
cycles per image grows like $k^2$, so most coordinates belong to fine
frequencies, and in [Noise Levels and Image Scales](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#subsec_diffusion-design-space-scales) the
power of Fashion-MNIST images fell by three orders of magnitude from one to
fourteen cycles per image. The many fine coordinates carry little of the
image's power.

Rate–distortion theory gives us the vocabulary for what to throw away: for
each level of distortion, the rate–distortion function is the fewest bits
per image that a code needs ([Rate–Distortion](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-rate-distortion)). Which
bits a viewer misses is a question about people, not about squared error,
and Rombach et al. (2022) answered it by observation: a
likelihood model of natural images spends most of its bits at the
low-distortion end of the curve, on details nobody perceives. They leave
this *perceptual compression* to an autoencoder, and the *semantic
compression*, the modeling of what the image shows, to the diffusion model.
The autoencoder of Stable Diffusion maps a $512 \times 512 \times 3$ image
to a $64 \times 64 \times 4$ latent, 48 times fewer numbers. Every diffusion
step works on the latent, and the decoder runs once per sample.

What makes a good latent? It must keep enough for the decoder to restore
the image and be easy for the diffusion model to learn, and the two pull
apart: a latent that stored every pixel would reconstruct perfectly and
be as hard to model as the pixels. Dieleman (2025) names the three
quantities of this trade. The *rate* is how many numbers the latent has, the
*distortion* is how much the decoder loses, and the *modelability* is how
well a generative model of the latents does. Our autoencoder maps 784
numbers to a $7 \times 7$ grid with four channels, a rate of 196 numbers
(Figure: Latent diffusion).

![Latent diffusion. The encoder maps an image to a smaller latent, the diffusion model trains and samples on latents, and the decoder maps a sampled latent back to an image. Top: our autoencoder, from $28 \times 28 \times 1$ (784 numbers) to $7 \times 7 \times 4$ (196). Bottom: Stable Diffusion's, from $512 \times 512 \times 3$ (786,432) to $64 \times 64 \times 4$ (16,384).](img/mdl-diffusion-latent-pipeline.svg)

<a id="fig_diffusion-latent-pipeline" name="fig_diffusion-latent-pipeline"></a>

#### The Autoencoder <a id="the-autoencoder" name="the-autoencoder"></a>

Modelability is the least obvious of the three, so let us say what a
diffusion model needs from a latent. It needs a known scale, against which
the noise of the Gaussian path is calibrated; no isolated outliers; and
nearby latents that decode to similar images, so that a slightly wrong
latent still gives a plausible image. An autoencoder trained only to
reconstruct guarantees none of this. Nothing stops it from storing its codes
at a scale of a thousand, or from decoding two neighboring codes to a shoe
and a shirt.

The variational autoencoder (Kingma & Welling, 2014) offers a remedy for
all three. The encoder outputs a mean $\boldsymbol\mu$ and a standard
deviation $\mathbf{s}$ for each of the 196 latent numbers, the latent is
drawn as $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$
with standard normal $\boldsymbol\xi$, and the decoder maps $\mathbf{z}$ to
a reconstruction $\hat{\mathbf{x}}$. The loss adds to the reconstruction
error a term that pulls each latent number toward a standard normal:

$$\mathcal{L}(\mathbf{x}) = \frac{1}{784}\\,\\|\mathbf{x} - \hat{\mathbf{x}}\\|^2 + \frac{\beta}{196} \sum\_{j=1}^{196} \tfrac{1}{2}\left(\mu\_j^2 + s\_j^2 - 1 - \log s\_j^2\right).$$

The sum is the Kullback–Leibler divergence
$D\_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\\,\\|\\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$, the term of the evidence
lower bound ([Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)), and $\beta$ is its weight
(not the schedule's $\beta\_k$). Read against the three needs, the loss does
two things. Pulling each $\mu\_j$ toward zero and each $s\_j$ toward one fixes
the scale and punishes outliers. Drawing $\mathbf{z}$ with noise of size
$\mathbf{s}$ during training shows the decoder codes that wander by about
$\mathbf{s}$, so it learns to decode them alike, which is the third need.

How much of this happens depends on $\beta$. With $\beta = 10^{-4}$, our
choice, the reconstruction stays in charge. At this weight the KL term fixes
the scale and keeps the encoder's noise from collapsing to zero, but it is
far too weak to make neighboring latents decode alike. Whether that matters
is not obvious, and we shall measure it below.

The autoencoders of large systems add more. They have usually trained with
a critic that scores image patches and with a perceptual loss, because
squared error averages plausible textures into a blur
([Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond)); a recent large autoencoder, ViTok-v2, dropped
the critic for a fixed perceptual loss when it scaled up
(Hansen-Estruch et al., 2026). Ours needs neither, since
it keeps a quarter of the numbers of a small grayscale image on a black
background, while Stable Diffusion's keeps a forty-eighth of a photograph.
Other autoencoders quantize the latent into discrete tokens
(Esser et al., 2021; Chang et al., 2022), which gives a
bounded code with no scale to calibrate and the kind of input that masked
diffusion ([Section 17.9](#sec_diffusion-discrete)) works on.

Our autoencoder stacks the residual blocks of the U-Net, without an
embedding, at widths 64 and 128; its encoder halves the resolution twice to
a $7 \times 7$ grid with a mean and a log variance per latent channel, and
its decoder mirrors it.

<a id="latent-diffusion-the-autoencoder" name="latent-diffusion-the-autoencoder"></a>

```python
class Autoencoder(nn.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2):
        super().__init__()
        blocks = lambda a, b: [d2l.UNetBlock(a, b)] + [
            d2l.UNetBlock(b, b) for _ in range(num_blocks - 1)]
        down = lambda c: nn.Conv2d(c, c, 3, stride=2, padding=1)
        head = lambda a, b: [nn.GroupNorm(8, a), nn.SiLU(),
                             nn.Conv2d(a, b, 3, padding=1)]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 2 * ch, 3, padding=1),
            *blocks(2 * ch, 2 * ch),
            nn.Upsample(scale_factor=2), *blocks(2 * ch, ch),    # 14 x 14
            nn.Upsample(scale_factor=2), *blocks(ch, ch),        # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```

We train it for 20,000 updates with `d2l.train_regression` of
[Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising), which runs Adam on a loss and returns
the trained model, a moving average of its weights and the losses. The
learning rate decays to zero along a cosine, so the final weights need no
averaging. A word on cost before we start: this section trains two
autoencoders and fourteen diffusion models for 20,000 updates each, and on
one RTX 4090 the whole notebook runs for about an hour and a half, far
longer on a CPU.

<a id="latent-diffusion-the-autoencoder-1" name="latent-diffusion-the-autoencoder-1"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
dev = X.device

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=dev)]

def ae_loss(ae, x, beta=1e-4):
    x_hat, kl = ae(x)
    return ((x_hat - x) ** 2).mean() + beta * kl

torch.manual_seed(1)
ae, _, _ = d2l.train_regression(d2l.Autoencoder().to(dev), ae_loss, batch_fn,
                                20_000, cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

The first row shows eight test images, the second the decoder's output for
their latent means.

<a id="latent-diffusion-the-autoencoder-2" name="latent-diffusion-the-autoencoder-2"></a>

```python
with torch.no_grad():
    x_hat = ae.decoder(ae.encode(X_test[:8])[0])
d2l.show_gray(torch.cat([X_test[:8], x_hat]), 2, 8);
```

The reconstructions are hard to tell from the originals. To measure them we
use the Fréchet distance (FD) of [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images), the
distance between Gaussians fitted to the features that a small classifier,
`d2l.FeatureCNN`, extracts from two sets of images. Two sets of real images
differ by chance too, so we print the FD between two disjoint sets of 5,000
test images as the *floor*. All FDs in this section use 5,000 images; at
1,000 the floor is about five times higher
([A Reference Value for the Fréchet Distance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-fd-reference)).

<a id="latent-diffusion-the-autoencoder-3" name="latent-diffusion-the-autoencoder-3"></a>

```python
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

Using `fd`, we now encode and decode the remaining 5,000 test images
`X_test[5000:]` in batches to measure both the per-pixel squared reconstruction
error and the reconstruction Fréchet distance `fd_rec`:

<a id="latent-diffusion-the-autoencoder-4" name="latent-diffusion-the-autoencoder-4"></a>

```python
x_hat = d2l.batched(lambda x: ae.decoder(ae.encode(x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

The reconstructions score an FD of 0.6 to 0.8 against the floor of 0.17, at
a squared error of about 0.004 per pixel. This is the autoencoder's
distortion, and it is also the score of a perfect latent model: if the
diffusion model drew latents exactly as the encoder produces them, the
decoder would turn them into reconstructions, up to the encoder's small
noise. Every latent model below is read against this number. It is a
reference rather than a lower bound, for a reason the perturbation test
below will show.

We encode the training set once and print the standard deviation of the
latents, the average of the encoder's $\mathbf{s}$, and the excess kurtosis
of all latent values, which is zero for a normal distribution and large
when a few values lie far out.

<a id="latent-diffusion-the-autoencoder-5" name="latent-diffusion-the-autoencoder-5"></a>

```python
encoded = d2l.batched(lambda x: torch.cat(ae.encode(x), 1), X)
mu, log_var = encoded.chunk(2, dim=1)       # mean and log variance
s = (0.5 * log_var).exp()
z = mu + s * torch.randn_like(mu)
scale = 1 / z.std().item()
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

The latents have a standard deviation slightly below one, so we multiply
them by a factor $c$ of about 1.05, which brings them to the unit variance
of the path's noise, and the excess kurtosis is near zero or negative:
there are no heavy tails. Two of the three needs are met. The encoder's
standard deviation is 0.02 to 0.03, so during training the decoder saw each
code blurred by about 3 percent of the latents' spread, and almost never by
more than a tenth. The third need, that slightly wrong latents decode to
plausible images, is the one this weak KL term does not supply.

### Diffusion in the Latent Space <a id="diffusion-in-the-latent-space" name="diffusion-in-the-latent-space"></a>

#### The Same Regression on Latents <a id="the-same-regression-on-latents" name="the-same-regression-on-latents"></a>

With the autoencoder fixed, nothing changes but the data, which is the
attraction of the scheme: everything the earlier sections built carries
over. Each batch draws the latents of 128 training images, $\mathbf{z}\_0 =
c\\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$, fresh from the
encoder's distribution as Rombach et al. (2022) do. We
train on the linear path of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths): we form
$\mathbf{z}\_t = (1 - t)\\,\mathbf{z}\_0 + t\\,\boldsymbol\epsilon$ and regress
the network's output onto the velocity $\boldsymbol\epsilon - \mathbf{z}\_0$.

The scale factor matters because the path mixes the data with noise of unit
variance. Latents with a standard deviation of five would shift the
log-SNR at every time by $\log 25$ (Exercise
[The scale of the latents](#ex_latent-scale-factor)), and Stable Diffusion multiplies its
latents by 0.18215 for this reason. The network is the U-Net of
[Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) with four input and output channels, and one
`loss_fn` serves images and latents.

<a id="latent-diffusion-the-same-regression-on-latents-1" name="latent-diffusion-the-same-regression-on-latents-1"></a>

```python
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn():
    i = torch.randint(0, len(mu), (128,), device=dev)
    return (mu[i] + s[i] * torch.randn_like(mu[i])) * scale

torch.manual_seed(3)
_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_batch_fn, 20_000)
```

As a reference we train the same U-Net on pixels. Both runs take 20,000
updates, twice the budget of [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers), because the
transformers below need longer runs and this pixel model is their reference
too.

<a id="latent-diffusion-the-same-regression-on-latents-2" name="latent-diffusion-the-same-regression-on-latents-2"></a>

```python
torch.manual_seed(4)
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64).to(dev), loss_fn,
                                        batch_fn, 20_000)
```

`sample` draws 5,000 samples from fixed noise with 50 Euler steps of
`d2l.ode_sample` ([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)), and `decode`
undoes the scale factor and decodes latents. The first row below holds
samples of the pixel model, the second decoded samples of the latent model.

<a id="latent-diffusion-the-same-regression-on-latents-3" name="latent-diffusion-the-same-regression-on-latents-3"></a>

```python
def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    gen = torch.Generator(dev).manual_seed(0)
    noise = torch.randn(n, *shape, device=dev, generator=gen)
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.batched(lambda x: d2l.ode_sample(pred, x, path.sigma_bars(50)),
                       noise)

def decode(z):
    return d2l.batched(lambda z_k: ae.decoder(z_k / scale), z)

latent_shape, image_shape = (4, 7, 7), (1, 28, 28)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(torch.cat([x_pixel[:8], x_latent[:8]]), 2, 8);
```

Both rows show recognizable garments. The latent model scores an FD of
about 2 (2.0 to 2.2), the pixel model about 1.5. Both are unconditional, as
are all models of this section, so neither can be compared with the
class-conditional 0.8 of [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images).

What did the latent model save? `train_step_gflops` counts the
floating-point operations of one training step, forward and backward on 128
inputs, in billions (GFLOP).

<a id="latent-diffusion-the-same-regression-on-latents-5" name="latent-diffusion-the-same-regression-on-latents-5"></a>

```python
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape."""
    # A local import, so that d2l needs nothing beyond its header's imports
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(batch_size, *shape, device=next(net.parameters()).device)
    with FlopCounterMode(display=False) as counter:
        loss_fn(net, x).backward()
    return counter.get_total_flops() / 1e9
```

Evaluating `train_step_gflops` on the four-channel latent U-Net
(`latent_shape`) and the single-channel pixel U-Net (`image_shape`) compares
their per-step arithmetic cost directly:

<a id="latent-diffusion-the-same-regression-on-latents-4" name="latent-diffusion-the-same-regression-on-latents-4"></a>

```python
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64).to(dev), loss_fn,
                                     image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

The latent U-Net needs about a dozen GFLOP per step, the pixel U-Net about
200. Every evaluation of the latent network, in training and at each
sampling step, costs less than a tenth of the arithmetic.

#### Decoder Tolerance and Model Error <a id="decoder-tolerance-and-model-error" name="decoder-tolerance-and-model-error"></a>

So the latent model is far cheaper and somewhat worse: its FD is about 1.4
times the pixel model's and about three times that of the reconstructions.
In Dieleman's terms, a rate of 196 numbers came with a distortion of 0.6 to
0.8, and the distance from there up to the samples measures modelability.
Where does that gap come from? Two causes suggest themselves. The latent
model may draw latents unlike the encoder's, which is its own error. Or it
may draw latents that are only slightly off, which a decoder trained on
codes moved by about 3 percent of the spread may turn into poor images. The
weak KL term makes the second cause plausible.

To tell the two apart, we build a decoder that tolerates wrong codes, check
that it does, and then train latent models on its latents. If intolerance
causes the gap, their samples should move toward the reconstructions. The
candidate is a second autoencoder, trained with ten times the KL weight.
The check decodes latents that are wrong on purpose: the latent means of
the other 5,000 test images plus Gaussian noise of $\sigma$ times the
latents' standard deviation. Let us predict the outcome first: the second
encoder should blur its codes more, so its decoder should tolerate larger
errors and reconstruct worse.

<a id="latent-diffusion-reading-the-result-1" name="latent-diffusion-reading-the-result-1"></a>

```python
torch.manual_seed(9)
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder().to(dev), lambda ae, x: ae_loss(ae, x, beta=1e-3),
    batch_fn, 20_000, cosine=True)
```

`perturbed_decodes` prints the encoder's standard deviation in units of the
latents' standard deviation, the reconstruction error and FD, and for each
$\sigma$ the mean squared change of the decoded image and its FD.

<a id="latent-diffusion-reading-the-result-2" name="latent-diffusion-reading-the-result-2"></a>

```python
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              x).chunk(2, dim=1)
    x_rec = d2l.batched(ae.decoder, mu)
    print(f'  encoder std {(0.5 * log_var).exp().mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    gen = torch.Generator(dev).manual_seed(0)
    eps = torch.randn(mu.shape, device=dev, generator=gen)
    for sigma in sigmas:
        x_noisy = d2l.batched(ae.decoder, mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

Both predictions hold. The tenfold weight makes the encoder blur each code
by about a fifth of the latents' spread, seven times as much as before, and
its reconstructions score about 0.3 worse. At half the spread the weak
decoder's FD jumps above 3, while the tolerant one stays near 1.3. Yet the
decoded images change by about as much in both, 0.053 to 0.055 per pixel
against 0.061 to 0.062. The stronger KL term has not taught the decoder to
ignore a wrong code. It has taught it to decode a wrong code into a
different but plausible garment, which is what a Fréchet distance rewards.

The printout holds a small surprise as well. For both autoencoders a little
noise lowers the FD below that of the reconstructions (at $\sigma = 0.1$ for
both, and further at $\sigma = 0.3$ for the tolerant one), although the
decoded images move away from the originals. A likely reason is that
decoding the mean of each code gives an image that is slightly too smooth,
an average over the codes the decoder saw in training, and that a little
noise restores some of the variety of real images; no cell here tests this.
Either way the printed numbers settle the point that matters: the
reconstruction FD is a reference, not a bound that no latent model can
pass.

Does the more tolerant decoder give better samples? `latent_unet_fd` runs
the recipe above on the latents of a given autoencoder, a latent U-Net
trained for 20,000 updates and sampled with 50 Euler steps, and returns the
FD of the decoded samples. We train two per autoencoder, from two seeds.

<a id="latent-diffusion-reading-the-result-3" name="latent-diffusion-reading-the-result-3"></a>

```python
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              X).chunk(2, dim=1)
    s = (0.5 * log_var).exp()
    c = 1 / (mu + s * torch.randn_like(mu)).std()   # the scale factor

    def latent_batch():
        i = torch.randint(0, len(mu), (128,), device=dev)
        return (mu[i] + s[i] * torch.randn_like(mu[i])) * c

    torch.manual_seed(seed)
    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
        latent_batch, 20_000)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: ae.decoder(z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

It does not. Every latent U-Net on the tenfold weight scores worse than
every one on the weak weight, by about half a point (0.4 to 0.8). That is at
least two and a half times the spread between the two seeds of either, and
the samples of the tenfold autoencoder also sit further above its own
reconstructions. If intolerance were the cause, the tolerant decoder would
have narrowed the gap; in no run did it. The perturbation test adds a second
clue. Noise of half the latents' spread costs the tolerant decoder an FD of
only about 1.3, yet the latent models on its latents score 2.6 to 2.8. So
whatever these models get wrong, it is not a small random error on the
right latents: their errors are larger than that, or of another kind. At
our scale the gap is the latent model's own error.

That does not let the autoencoder off the hook. The same U-Net, trained by
the same recipe, did clearly worse on the latents of one encoder than on
those of the other, so the encoder decides how hard the latent model's job
is. This is Dieleman's modelability, a property of the autoencoder that
only a trained diffusion model can measure. The KL weight is therefore a
real choice, and here the small one is the right one: the stronger KL term
made both the reconstructions and the samples worse. Exercise
[Width and weight of the autoencoder](#ex_latent-bottleneck) pushes the weight further in both directions.

What, then, makes a latent easy to model? Work since 2024 points less to
the KL weight than to what the latent represents. REPA
(Yu et al., 2025) adds a loss that aligns the hidden states of
the diffusion model with the features of a pretrained image encoder such as
DINOv2, and training reaches a given sample quality several times sooner.
Representation autoencoders (Zheng et al., 2026) go further and
drop the KL-regularized encoder altogether: a frozen pretrained encoder
supplies the latent, and only a decoder is trained to invert it. Such a
latent has far more channels than a compressive one, which the reasoning
above would count against it, and yet a diffusion model learns it more
easily. In these latents nearby points stand for similar objects rather
than similar pixels. A latent organized by meaning, it seems, matters more
than one that is merely small and smooth.

At $28 \times 28$ the trade is not attractive. The pixel model is cheap
anyway, the autoencoder needs a training run of its own, and the latent
samples score worse.

### The Transformer Backbone <a id="the-transformer-backbone" name="the-transformer-backbone"></a>

The U-Net builds in the assumptions of a convolutional network: nearby
pixels matter most, and the same features can appear anywhere. The vision
transformer of [Section 11.5](17_chapter_transformers-01-the-transformer-block.md#sec_vision-transformer) makes fewer of them, and on
image classification it trails convolutional networks when trained on
little data and overtakes them when pretrained on a great deal.
Peebles & Xie (2023) asked whether the same holds for diffusion.

#### Patches and Tokens <a id="patches-and-tokens" name="patches-and-tokens"></a>

The DiT reads its input as the vision transformer does. It cuts the image
into $p \times p$ patches, maps each to a vector of width $d$ by a linear
map (a convolution with kernel size and stride $p$), adds a learned position
embedding, and passes the tokens through pre-norm transformer blocks
([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)). With $p = 4$ a $28 \times 28$ image
becomes 49 tokens of 16 pixels each; on our latents with $p = 1$, each of
the 49 grid positions is a token of four numbers.

The output differs from a classifier's. A denoiser returns a prediction of
the shape of its input, so the DiT maps every token by a final linear layer
to the values of its patch and reassembles the patches. Each token predicts
the velocity of its own patch, informed through attention by all the
others. With one token per pixel the image would have 16 times as many
tokens, and attention would cost 256 times as much.

#### Adaptive Layer Norm <a id="adaptive-layer-norm" name="adaptive-layer-norm"></a>

The transformer also needs the time $t$, and possibly a label. The U-Net of
[Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) solved this by adding a learned projection
of the embedded time and label to the feature maps of every block, one shift
per channel. Adaptive layer norm keeps the shift and adds a scale and a
gate.

A layer norm standardizes each token and applies a learned scale and shift.
In *adaptive layer norm* the scale $\mathbf{a}$ and the shift $\mathbf{b}$
are computed from the condition $\mathbf{c}$, the sum of a time embedding
and a label embedding, and the condition also sets a *gate* $\mathbf{g}$ on
each sublayer's output. One block computes

$$
\begin{aligned}
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}\_1 \odot \mathrm{Attention}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}\_1) + \mathbf{b}\_1\big),\\
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}\_2 \odot \mathrm{MLP}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}\_2) + \mathbf{b}\_2\big),
\end{aligned}
$$

where $\mathrm{LN}$ has no scale or shift of its own and the six vectors
come from one linear layer applied to $\mathrm{SiLU}(\mathbf{c})$, shared by
all tokens of an image. Thus one small matrix product per image turns each
feature of each sublayer up or down, differently at every noise level.

The linear layer starts at zero, hence the name *adaLN-Zero*. All gates are
then zero, every block computes the identity, and the final layer, also
zero, outputs zero. Training starts from a network that predicts zero
velocity everywhere, and each block comes into play as its gates grow
(Figure: The diffusion transformer). Of everything in the block, the gates
that start at zero are the detail to remember. Peebles & Xie (2023)
compared this design with appending the condition as extra tokens, with
cross-attention to it, and with adaptive layer norm without the gates, and
adaLN-Zero gave the best samples of the four. Exercise
[Why start at zero](#ex_latent-zero-gate) shows what the zero start does to the first two
thousand updates.

A time or a label is one vector per image, which suits adaptive layer
norm. A caption is a sequence of vectors, one per token from a frozen text
encoder, and for it cross-attention is the natural route. In
*cross-attention* the $m$ image tokens supply the queries and the $n$
caption tokens the keys and values, so the output has one row per image
token, the image's shape (Rombach et al., 2022); the
multimodal DiT of Esser et al. (2024) instead puts image
and caption tokens into one sequence. Dropping the caption at random during
training makes the empty caption the null label of classifier-free guidance
([Classifier-Free Guidance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-images-guided)).

![The diffusion transformer. Left: $4 \times 4$ patches become 49 tokens with learned positions. Middle: a DiT block; the condition $\mathbf{c}$, the sum of the time and label embeddings, sets a shift, a scale and a gate for each sublayer, and the gates start at zero. Right: a final adaptive layer norm and a zero-initialized linear layer map each token to its patch.](img/mdl-diffusion-dit-block.svg)

<a id="fig_diffusion-dit-block" name="fig_diffusion-dit-block"></a>

`DiTBlock` builds the block on the `ViTBlock` of
[Section 11.5](17_chapter_transformers-01-the-transformer-block.md#sec_vision-transformer), with `ada` as the linear map.

<a id="latent-diffusion-adaptive-layer-norm-1" name="latent-diffusion-adaptive-layer-norm-1"></a>

```python
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, dropout=0.0,
                         use_bias=True)
        ln = lambda: nn.LayerNorm(num_hiddens, elementwise_affine=False,
                                  eps=1e-6)
        self.norm1, self.norm2 = ln(), ln()
        self.ada = nn.Sequential(nn.SiLU(),
                                 nn.Linear(num_hiddens, 6 * num_hiddens))
        nn.init.zeros_(self.ada[1].weight), nn.init.zeros_(self.ada[1].bias)

    def forward(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.ada(c)[:, None].chunk(6, dim=-1))
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

`DiT` adds the patch embedding, the learned positions, the time and label
embeddings, and the final adaptive layer norm and linear layer.

<a id="latent-diffusion-adaptive-layer-norm-2" name="latent-diffusion-adaptive-layer-norm-2"></a>

```python
class DiT(nn.Module):  #@save
    """Diffusion transformer conditioned on a time t in [0, 1] and, with
    num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None):
        super().__init__()
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.g ** 2, width))
        self.time_mlp = d2l.make_mlp([width] * 3, nn.SiLU())
        self.label_emb = (nn.Embedding(num_classes + 1, width)
                          if num_classes else None)
        self.blks = nn.ModuleList([DiTBlock(width, 4 * width, num_heads)
                                   for _ in range(depth)])
        self.ln = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, patch_size ** 2 * num_channels)
        for m in (self.ada[1], self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = self.ada(c)[:, None].chunk(2, dim=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = len(x), self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).permute(0, 5, 1, 3, 2, 4)
        return X.reshape(n, -1, g * p, g * p)
```

We build a DiT of width 256 and depth 6 with four heads, and pass eight
images and times through it.

<a id="latent-diffusion-adaptive-layer-norm-3" name="latent-diffusion-adaptive-layer-norm-3"></a>

```python
dit = d2l.DiT().to(dev)       # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], torch.rand(8, device=dev)
with torch.no_grad():
    tokens, out = dit.patch(x), dit(x, t)
print('images', tuple(x.shape), '-> tokens', tuple(tokens.shape),
      '-> output', tuple(out.shape))
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, '
      f'U-Net {d2l.num_params(d2l.UNet(ch=64)) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

The untrained output is exactly zero, as promised. The DiT has 7.39
million parameters, six times as many as the U-Net, yet the scaling run
below finds the two about equal in arithmetic per step. The difference lies
in how each uses its weights: a convolution applies a few weights at
every one of many positions, while the DiT applies many weights to only 49
tokens.

#### Scaling with Compute <a id="scaling-with-compute" name="scaling-with-compute"></a>

Is the transformer better than the U-Net? At one size the question has no
general answer, since a larger network of either kind beats a smaller one.
What matters is how each improves as it grows. Peebles & Xie (2023)
trained DiTs of four sizes with three patch sizes each. At a fixed number of
training steps, FID fell steadily as the network's arithmetic per forward
pass grew, whether it came from a larger network or from smaller patches.
Their largest model, trained for seven million steps, set a new best FID on
class-conditional ImageNet at $256 \times 256$.

We repeat the measurement at our scale, for both backbones. Two DiTs grow
in width and depth together, with 64 dimensions per head as in most of the
paper's models: DiT-S (width 128, depth 4, two heads) and DiT-M, the model
above. Two U-Nets double their channels, from `ch=32` to the `ch=64` of the
pixel model above. Each is trained on pixels with the same loss and recipe
for 20,000 updates, twice from different seeds, and we measure its size by
the FLOPs of one training step.

<a id="latent-diffusion-scaling-with-compute-1" name="latent-diffusion-scaling-with-compute-1"></a>

```python
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda: d2l.DiT(**sizes['DiT-S']),
        'DiT-M': lambda: d2l.DiT(**sizes['DiT-M']),
        'U-Net 32': lambda: d2l.UNet(ch=32),
        'U-Net 64': lambda: d2l.UNet(ch=64)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        torch.manual_seed(seed)
        net = make_net().to(dev)
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000)
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

We plot the mean FD of the two runs of each model against its FLOPs per
step, on logarithmic axes.

<a id="latent-diffusion-scaling-with-compute-2" name="latent-diffusion-scaling-with-compute-2"></a>

```python
curves = [[runs['DiT-S'], runs['DiT-M']], [runs['U-Net 32'], runs['U-Net 64']]]
d2l.plot([[run['gflops'] for run in curve] for curve in curves],
         [[sum(run['fd']) / 2 for run in curve] for curve in curves],
         'GFLOP per training step', 'FD (5,000 samples)',
         legend=['DiT-S, DiT-M', 'U-Net ch=32, 64'], xscale='log',
         yscale='log', fmts=('o-', 'D-'))
```

Each difference below is at least twice the spread between the two runs of
each model it involves, so three readings are firm. The first is the
surprise. DiT-S has as many parameters as the U-Net with `ch=64`, 1.26
against 1.20 million, and three times its FD; DiT-M, with six times the
parameters, still trails it. On $28 \times 28$ garments the assumptions
built into a convolution are worth more than a sixfold increase in
parameters.

Measured by compute, the U-Net is still ahead at both levels, if by less.
At the small end the U-Net with `ch=32`, at about 50 GFLOP per step, scores
about 2.5, and DiT-S, at a third less arithmetic, 4.5 to 4.9. Near 200 GFLOP
the U-Net scores about 1.5 and DiT-M 1.7 to 1.9. Yet the transformer gains
more as it grows: 5.8 times the compute divides the DiT's FD by 2.5 to 2.8,
while four times the compute divides the U-Net's by about 1.65. Its line on
the plot is the steeper one.

The rows below show the first eight samples of DiT-S, DiT-M and the two
U-Nets, drawn from the same noise.

<a id="latent-diffusion-scaling-with-compute-3" name="latent-diffusion-scaling-with-compute-3"></a>

```python
d2l.show_gray(torch.cat([run['imgs'] for run in runs.values()]), 4, 8);
```

The four models mostly draw the same garment in each column, since each
integrates an ODE that sends a noise image to one image; in a column or two
the garment itself changes. Little in these eight columns would tell us
that the top row scores three times the FD of the bottom one. The Fréchet
distance compares thousands of samples through a classifier's features; our
eyes compare eight.

Our four points cannot show the claim that made the transformer the backbone at
scale: that it keeps improving over orders of magnitude of compute, by a recipe
as simple as making it wider and deeper. That trend is Peebles and Xie's, not
ours. Our plot shows the steeper slope but no crossing. What makes the transformer attractive beyond the
trend is that its arithmetic runs as large matrix products, so the methods that
train language models at scale carry over.

### Choice of Representation and Backbone <a id="choice-of-representation-and-backbone" name="choice-of-representation-and-backbone"></a>

The two halves of the section meet in one last experiment. Does the
transformer help in the latent space? We train DiT-M on the latents with
patches of size 1, so that it sees 49 tokens, as it did on pixels, and
spends the same arithmetic per step, twelve to seventeen times that of the
latent U-Net.

<a id="latent-diffusion-scaling-with-compute-4" name="latent-diffusion-scaling-with-compute-4"></a>

```python
torch.manual_seed(8)
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4,
              **sizes['DiT-M']).to(dev)
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000)
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

The latent DiT-M scores an FD of about 2 (1.8 to 2.2), about the same as
the latent U-Nets (1.9 to 2.2), and like them it lands at about three times
the reconstruction FD. Nor does the latent help the transformer here, since at equal compute the
latent DiT-M is no better than the pixel one, and the best pixel model beats
every latent model of the section.

When, then, is a latent worth its autoencoder? Its saving grows with the
number of pixels, and its costs, the autoencoder's distortion and a harder
modeling problem, do not. At $512 \times 512$ a U-Net on Stable Diffusion's
latent works on 64 times fewer positions, and its arithmetic falls by about
that factor: our pixel U-Net needed 13 to 18 times the arithmetic of the
latent one for sixteen times as many positions. The saving applies at every
training update and at every one of fifty sampling steps, and at that size
it outweighs the autoencoder's costs.

For a transformer the arithmetic is different. With patches of size 2 on the
$64 \times 64 \times 4$ latent a DiT sees 1,024 tokens; with patches of size 16
on the pixels it sees the same 1,024 tokens at almost the same cost (Exercise
[Tokens at high resolution](#ex_latent-compression-arithmetic)). The autoencoder saves the
transformer no tokens. It replaces a linear embedding of $16 \cdot 16 \cdot 3 =
768$ raw pixel values by a learned nonlinear one. A linear embedding of that
many values copes badly with noise, which fills all 768 dimensions while the
image lies near a set of much lower dimension. Two recent designs build pixel
transformers around this problem. Li & He (2026) keep the large patches
and predict the clean image rather than the noise or the velocity (Exercise
[Large patches and the clean-image target](#ex_latent-large-patches)), and hourglass transformers
(Crowson et al., 2024) take the U-Net's multi-resolution shape
and attend only locally at the fine levels, so that their cost grows only
linearly with the pixels.

In summary: for low-resolution images where pixel-space diffusion fits the compute budget, diffuse pixels directly with a U-Net. For high-resolution images, diffuse latents from a lightly KL-regularized autoencoder, treating the autoencoder as a core part of the generative pipeline that governs both reconstruction distortion and latent modelability, and use a DiT backbone when scaling across large compute budgets.

### Summary <a id="summary-7" name="summary-7"></a>

Latent diffusion compresses images via a KL-regularized autoencoder into a lower-dimensional spatial grid, rescales the latents to unit standard deviation, and runs standard diffusion or flow-matching regression in latent space. The autoencoder balances rate (latent dimension), distortion (reconstruction FD), and modelability (how easily the diffusion model learns the latent distribution): raising the KL weight $\beta$ makes the decoder more tolerant to random latent perturbations, yet degrades both reconstruction quality and generated sample FD. For the denoising backbone itself, a diffusion transformer (DiT) tokenizes the image or latent grid into patches and injects conditioning via `adaLN-Zero`, adaptive layer normalization with zero-initialized residual gates. At small compute budgets on $28 \times 28$ images, the convolutional U-Net outperforms DiT at equal FLOPs, whereas DiT exhibits a steeper improvement slope as compute per step scales.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_latent-scale-factor" name="ex_latent-scale-factor"></a>**The scale of the latents.** The linear path mixes the data with noise
   of unit variance.
    1. Suppose each latent value has standard deviation $\varsigma$ instead
       of one. Show that its signal-to-noise ratio at time $t$ is
       $\varsigma^2 (1 - t)^2 / t^2$, so that the log-SNR is shifted by
       $\log \varsigma^2$ at every time.
    1. At which time does a latent with $\varsigma = 5$ have the
       signal-to-noise ratio that a latent with $\varsigma = 1$ has at
       $t = \tfrac12$? What fraction of uniformly drawn training times then
       falls where the signal still dominates the noise?
    1. [code] Train the latent U-Net on latents multiplied by $5c$ instead
       of $c$, and compare the decoded FD. Relate the result to how the
       schedule shifts with resolution
       ([Noise Levels and Image Scales](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#subsec_diffusion-design-space-scales)).
1. <a id="ex_latent-compression-arithmetic" name="ex_latent-compression-arithmetic"></a>**Tokens at high resolution.** The autoencoder of Stable Diffusion maps
   a $512 \times 512 \times 3$ image to $64 \times 64 \times 4$.
    1. How many tokens does a DiT see with patches of size 2 on the latent,
       and with patches of size 16 on the pixels? How many numbers does each
       token carry in the two cases?
    1. A DiT block of width $d$ has about $12 d^2$ weights, and a training
       step costs about six FLOPs per weight and token, plus the attention.
       Estimate the FLOPs of one training step on a batch of 256 for a DiT
       of width 1,152 and depth 28 on the latents with patch 2. How large is
       the attention part?
    1. Repeat the estimate for patch 16 on the pixels. How much of the
       step's cost does the autoencoder save the transformer, and how much
       does it save a U-Net, whose cost grows with the number of positions?
1. <a id="ex_latent-bottleneck" name="ex_latent-bottleneck"></a>[code] **Width and weight of the autoencoder.** The rate and the KL
   weight are the two settings of the autoencoder.
    1. Train autoencoders with 2, 4 and 8 latent channels, and report the
       reconstruction FD of each and the decoded FD of a latent U-Net
       trained on each. Which of the two numbers moves more, and does the
       gap between them close as the latent grows? What does this suggest
       about the four channels of Stable Diffusion's autoencoder, and the 16
       or more of later ones?
    1. Extend the perturbed-latent test of this section to
       $\beta \in \\{0, 10^{-2}\\}$, and print the latent standard deviation,
       the encoder's standard deviation and the excess kurtosis as well.
       With $\beta = 0$ nothing ties the scale of the latents to one. Why
       does the scale factor $c$ still make them usable?
    1. Train latent U-Nets on both new autoencoders. Does the ordering of
       the text, a smaller KL weight giving better samples, continue to
       $\beta = 0$?
1. <a id="ex_latent-zero-gate" name="ex_latent-zero-gate"></a>[code] **Why start at zero.** Replace the zero initialization of the
   `ada` layers in `d2l.DiTBlock` and `d2l.DiT` by the framework's default
   initialization.
    1. Print the size of the output of the untrained network for both
       initializations.
    1. Train both DiT-M models for 2,000 updates and plot their losses.
       Explain the difference through the identity at initialization.
1. <a id="ex_latent-cross-attention" name="ex_latent-cross-attention"></a>**Cross-attention as a lookup.** Image tokens
   $\mathbf{Y} \in \mathbb{R}^{m \times d}$ query caption tokens
   $\mathbf{X} \in \mathbb{R}^{n \times d}$: the queries are
   $\mathbf{Q} = \mathbf{Y}\mathbf{W}\_q$, the keys
   $\mathbf{K} = \mathbf{X}\mathbf{W}\_k$ and the values
   $\mathbf{V} = \mathbf{X}\mathbf{W}\_v$, and the layer outputs
   $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\\,\mathbf{V}$.
    1. Show that each image position receives a convex combination of the
       caption's value vectors. With an empty caption of one token, show that
       every position receives the same vector, so that the unconditional
       prediction of guidance sees cross-attention as a learned constant
       shift.
    1. Suppose that the values were computed from the image instead,
       $\mathbf{V} = \mathbf{Y}\mathbf{W}\_v$. What goes wrong with the shapes
       when $m \neq n$, and what would such a layer compute when $m = n$?
    1. In cross-attention the caption's keys and values do not depend on
       $\mathbf{x}\_t$; in a multimodal DiT the caption tokens are updated by
       the image tokens in every block. For a caption of 77 tokens, 1,024
       image tokens and 50 steps with guidance, which caption-side
       computations can a cross-attention model do once per sample, and
       what fraction of a multimodal DiT's token computations belongs to the
       caption?

    *Part (b) is adapted from CMU 10-423/623,
    [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/),
    Homework 4, Question 2.3 (Spring 2026).*
1. <a id="ex_latent-large-patches" name="ex_latent-large-patches"></a>[code] **Large patches and the clean-image target.** ● Train `DiT` on
   pixels with `patch_size=7`, so that each of its 16 tokens carries 49
   pixel values, at width 32 with one head and at width 256, for 10,000
   updates each. Give each width two output parameterizations under the
   same velocity loss: the network outputs the velocity, or it outputs
   $\hat{\mathbf{x}}\_0$ and the velocity is formed as
   $(\mathbf{x}\_t - \hat{\mathbf{x}}\_0)/t$, with $t$ clamped below at
   $0.05$.
    1. Report the FD of the four models in a $2 \times 2$ table.
    1. Does the clean-image output help at width 32, where a token carries
       more values than the network has channels, and does the gap close at
       width 256?
    1. Explain the result with the argument of
       [Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space): an image lies near a set of
       much lower dimension than its pixel count, while the noise fills
       every dimension. Compare with the finding of Li & He (2026).

[Discussions](https://d2l.discourse.group/t/36892)

## Few-Step Generation <a id="sec_diffusion-few-step" name="sec_diffusion-few-step"></a>

A diffusion model draws a sample by calling its network again and again.
The samplers of [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers) brought the thousand calls
of the ancestral chain down to about fifty, and the latent models of
[Section 17.7](#sec_diffusion-latent) made each call cheaper, but fifty is still
fifty, and the generator of a GAN ([Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans)) needed one. Why not
take a single long step? It fails, and not for lack of a good network: even
with the exact velocity field, one Euler step of the probability-flow ODE
sends every start to the mean of the data
([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)). For a mixture of three blobs that
point lies between the blobs, where no data are.

A velocity tells the sampler which way to move; one step needs to know
where it will end up. So we let the network learn the solution of the ODE
instead of its right-hand side, a map from a point at one time to where its
trajectory is at an earlier time. Song et al. (2023)
learned the jump to the data by distilling a trained diffusion model, the
*teacher*, into a new network, the *student*, and called the student a
*consistency model*. Geng et al. (2025) learned jumps over any
interval from data alone and called the method *MeanFlow*. Training remains
a regression with one network, and the same noise always gives the same
sample, so a student can be compared with its teacher image by image.
[Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond) trained one-step generators against a critic
instead; we return to that route at the end. First we see what one and a
few Euler steps get wrong, then derive one loss for both methods and train
students on the running example and on Fashion-MNIST.

<a id="few-step-few-step-generation" name="few-step-few-step-generation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="few-step-few-step-generation-2" name="few-step-few-step-generation-2"></a>

```python
import copy
```

<a id="few-step-few-step-generation-1" name="few-step-few-step-generation-1"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Long Euler Steps <a id="long-euler-steps" name="long-euler-steps"></a>

On an exact field a long Euler step makes one error: it follows the
tangent while the trajectory bends. At $t = 1$ this error is as large as it
can be: from every start the velocity points at the data mean, and a step
of length one lands there ([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)). Later steps start from points that have begun to commit to a mode
and aim better, but each still cuts across the curve.

#### Euler Steps on the Exact Field <a id="euler-steps-on-the-exact-field" name="euler-steps-on-the-exact-field"></a>

[Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) showed one, ten and a hundred steps;
what do two and four leave? `mix.velocity` evaluates the exact field of the
mixture, `d2l.make_pred` turns it into the predictor that `d2l.ode_sample`
integrates, and we run Euler's method with 1, 2, 4 and 10 steps from the
same 20,000 Gaussian starts. The rows for two and four steps are the
baseline that the students of this section must beat.

<a id="few-step-the-average-where-the-data-are-not" name="few-step-the-average-where-the-data-are-not"></a>

```python
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
torch.manual_seed(0)
z = torch.randn(20_000, 2, device=device)
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler], data=mix.sample(2000),
                   size=2.4);
```

One step puts every sample on the mean $(-0.5, -0.7)$, which `summary`
counts as stray and assigns to the nearest mode, the heaviest: hence the
weights 1/0/0. Two steps reach the modes but leave about a quarter of the
samples between them, with weights of about 0.64/0.22/0.14 instead of
0.5/0.3/0.2. The first half-step still aims at the mean, which lies
nearest to the heaviest mode, and that mode gains. Four steps still leave
about 6.5% of the samples stray, and ten about 2%, against about 1% for
the data themselves. With an exact field, the excess is the error of the
step.

#### Reflow <a id="reflow" name="reflow"></a>

Why do the trajectories bend at all? Each training example joins a data
point to an independently drawn noise vector by a straight segment, but
the segments of different examples cross. Where they cross, the field
averages their directions, and the trajectories, which cannot cross, bend
around each other ([Rectified Flow](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#sec_mdl-rectified-flow)). The curvature comes
from the pairing of noise with data, not from the loss.

*Reflow* (Liu et al., 2022) changes the pairing. It pairs each noise
vector with the sample that a trained model reaches from it and trains the
network again on these pairs. Each new segment is the chord of one
trajectory of the old model, and since those trajectories never cross,
their chords rarely do. [Reflow](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#subsec_mdl-reflow) proves that reflow
with the exact field keeps the data distribution and never increases the
transport cost, and on two-moons data one Euler step of the reflowed model
scores as well as many steps of the original.

A trained field weakens the guarantee. The new pairs end at the model's
samples, not at the data, so the reflowed model inherits the original's
errors: on two moons it reproduces the original's samples, their flaws
included ([Reflow](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#subsec_mdl-reflow)), and an image model passes on
every defect of its samples in the same way. Each round also costs a
training run, and the best one-step results of Liu et al. (2022)
still came from distilling the reflowed model. The rest of this section
changes what the network outputs instead of how the data are paired.

### Flow Maps <a id="flow-maps" name="flow-maps"></a>

A velocity model says which way a trajectory points; a flow map says where
it arrives.

#### The Integral of the Velocity <a id="the-integral-of-the-velocity" name="the-integral-of-the-velocity"></a>

Run the probability-flow ODE $d\mathbf{x}\_\tau / d\tau =
\mathbf{u}\_\tau(\mathbf{x}\_\tau)$ from a point $\mathbf{x}$ at time $t$
back to an earlier time $s \leq t$. The point where it arrives is the
*flow map* $\Phi\_{t \to s}(\mathbf{x})$. For a field that is Lipschitz in
$\mathbf{x}$ the exact flow map is a bijection
([Vector Fields and Flows](35_chapter_mdl-dynamics-01-notation.md#sec_mdl-vector-fields-trajectories)), and the sampler we want is
$\Phi\_{1 \to 0}$.

Integrating the ODE along the trajectory $\mathbf{x}\_\tau$ through
$\mathbf{x}\_t$ writes the flow map as a displacement,

$$\Phi\_{t \to s}(\mathbf{x}\_t) = \mathbf{x}\_t - \int\_s^t \mathbf{u}\_\tau(\mathbf{x}\_\tau)\\, d\tau = \mathbf{x}\_t - (t - s)\\, \bar{\mathbf{u}}(\mathbf{x}\_t, s, t),$$

<p align="right">(17.8.1)</p>

<a id="eq_diffusion-flow-map" name="eq_diffusion-flow-map"></a>

where $\bar{\mathbf{u}}(\mathbf{x}\_t, s, t)$ is the *average velocity* along
the trajectory between the two times. Euler's method replaces it by the
velocity at the start, $\mathbf{u}\_t(\mathbf{x}\_t)$, with an error that
grows with the step ([Section 38.2](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-euler-runge-kutta)). Over an interval
of length zero the two agree, $\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}\_t(\mathbf{x})$, so a network for $\bar{\mathbf{u}}$ is a velocity
model with one more input, the end time.

The smallest case shows what the average velocity knows that the velocity
does not. Let the data be one-dimensional and Gaussian with mean $m$ and
standard deviation $\varsigma$. Then $x\_t$ is Gaussian with mean $(1 - t)\\,
m$ and standard deviation $k\_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. In
one dimension trajectories cannot pass each other, so the flow keeps each
point's quantile, and for a Gaussian the quantile is fixed by the
standardized position $(x - (1 - t) m) / k\_t$. The flow map is therefore
affine:

$$\Phi\_{t \to s}(x) = (1 - s)\\, m + \frac{k\_s}{k\_t} \big(x - (1 - t)\\, m\big).$$

With $m = 2$ and $\varsigma = 0.5$ the full jump $\Phi\_{1 \to 0}(x) = 2 +
0.5\\, x$ sends standard Gaussian noise to the data $\mathcal{N}(2, 0.5^2)$,
with average velocity $\bar{u}(x, 0, 1) = 0.5\\, x - 2$. The velocity at the
start is $u\_1(x) = x - 2$, and its Euler step returns 2 for every $x$. The
average velocity removes only half of the noise, because half of the
noise's spread must survive as the spread of the data.

How can a network learn $\Phi$ when nobody can tell it the values? Through
an identity that only the true flow map satisfies, turned into a loss.
There is one identity for each way of moving the two times along a
trajectory (Figure: The flow map). Let $\mathbf{x}\_\tau$ be the
trajectory through $\mathbf{x}$ at time $t$, and $s \leq r \leq t$.

The *compositional* identity says that two jumps make one,
$\Phi\_{r \to s}(\Phi\_{t \to r}(\mathbf{x})) = \Phi\_{t \to s}(\mathbf{x})$.
A loss built on it needs no derivative, only the model at an intermediate
time, and its target is as accurate as the shorter jumps it is built from.
Progressive distillation (Salimans & Ho, 2022) and shortcut models
(Frans et al., 2025) use it.

The *Lagrangian* identity fixes the start and moves the end. The mapped
point then moves with the field, like a particle,
$\partial\_s \Phi\_{t \to s}(\mathbf{x}) = \mathbf{u}\_s(\Phi\_{t \to s}(\mathbf{x}))$.
A loss built on it needs the velocity at the point where the jump lands. A
training example gives its conditional velocity only at its own
$\mathbf{x}\_t$, so a teacher must supply the velocity there, or the flow
map itself (Exercise [The Lagrangian loss](#ex_few-step-lagrangian)).

The *Eulerian* identity fixes the end and slides the start along the
trajectory: every point of one trajectory maps to the same place,

$$\frac{d}{dt} \Phi\_{t \to s}(\mathbf{x}\_t) = \partial\_t \Phi\_{t \to s}(\mathbf{x}\_t) + \nabla\_{\mathbf{x}} \Phi\_{t \to s}(\mathbf{x}\_t)\\, \mathbf{u}\_t(\mathbf{x}\_t) = \mathbf{0}.$$

<p align="right">(17.8.2)</p>

<a id="eq_diffusion-eulerian" name="eq_diffusion-eulerian"></a>

A loss built on it needs one Jacobian-vector product and the velocity at
the start, where the training example has one, and its target involves a
single pair of times, with no intermediate time and no step size.

In the Gaussian example all three can be checked by hand: the ratios
$k\_s / k\_t$ compose; the point $\Phi\_{t \to s}(x)$, followed as $s$ varies,
keeps its standardized position and so moves as a point of the flow does;
and the standardized position is constant along a trajectory.

![The flow map. Left: trajectories of the probability-flow ODE for a one-dimensional mixture of two Gaussians, from the noise at $t = 1$ (top) to the data at $t = 0$ (bottom); the chord from $(\mathbf{x}\_t, t)$ to $(\mathbf{x}\_s, s)$ is one jump of the flow map. Right, on one trajectory: two jumps through $r$ make one (compositional); the start fixed at $t$ and the end moving (Lagrangian); the end fixed at $s$ and the start moving (Eulerian).](img/mdl-diffusion-flow-map.svg)

<a id="fig_diffusion-flow-map" name="fig_diffusion-flow-map"></a>

Together with the condition at $s = t$, where the map is the identity and
its slope in $s$ is the velocity, each identity determines the flow map.
They differ only in what a loss must compute. Composition is the simplest;
the Eulerian identity is the only one that needs neither an intermediate
time nor a velocity where the jump lands; it needs one Jacobian-vector
product instead. Consistency models and MeanFlow both use the
Eulerian identity; Boffi et al. (2025) sort the
few-step methods by the identity they enforce.

#### Consistency Models <a id="consistency-models" name="consistency-models"></a>

The first flow-map method kept only the jump to the data. A *consistency
model* (Song et al., 2023) is a network $f(\mathbf{x}, t)$
trained to output $\Phi\_{t \to 0}(\mathbf{x})$ at every time. Its training
condition is that the output does not change as the input moves along a
trajectory, $\frac{d}{dt} f(\mathbf{x}\_t, t) = \mathbf{0}$ with
$f(\mathbf{x}, 0) = \mathbf{x}$, the Eulerian identity
[Eq. 17.8.2](#eq_diffusion-eulerian) at $s = 0$.

In *consistency distillation*, Song et al. let the teacher take one ODE
step between neighboring times of a grid, and require the student's outputs at the two points to agree. The output at
the earlier point serves as the target; it is held fixed and computed with
a moving average of the student's weights. As the grid is refined the
difference, divided by the step, becomes the derivative above, which
Lu & Song (2025) use directly. *Consistency training* needs no
teacher: it replaces the teacher's velocity by the velocity
$\boldsymbol\epsilon - \mathbf{x}\_0$ of each training example's straight
segment, the conditional velocity of flow matching.

One evaluation of a consistency model gives a sample. A second cannot jump
from $t = 1$ to $t = 0.5$, because the model knows only where trajectories
end. It *re-noises* instead: the sample is moved back to $t = 0.5$ with
fresh noise, $\mathbf{x}\_{0.5} = 0.5\\, \mathbf{x}\_0 + 0.5\\,
\boldsymbol\epsilon'$, and mapped to the data again, from a point where
trajectories bend less. A flow map with both times needs no re-noising:
two evaluations are two jumps along one trajectory, and the sample still
depends on the starting noise alone.

#### Average Velocity and the MeanFlow Identity <a id="average-velocity-and-the-meanflow-identity" name="average-velocity-and-the-meanflow-identity"></a>

Writing the flow map through the average velocity
[Eq. 17.8.1](#eq_diffusion-flow-map) turns the Eulerian identity into a
regression target. Multiply the average velocity by the length of its
interval, which gives the integral of the velocity, and differentiate in
$t$ along the trajectory with $s$ held fixed:

$$\frac{d}{dt} \Big[(t - s)\\, \bar{\mathbf{u}}(\mathbf{x}\_t, s, t)\Big] = \frac{d}{dt} \int\_s^t \mathbf{u}\_\tau(\mathbf{x}\_\tau)\\, d\tau = \mathbf{u}\_t(\mathbf{x}\_t).$$

The product rule on the left gives the *MeanFlow identity* of
Geng et al. (2025),

$$\bar{\mathbf{u}}(\mathbf{x}\_t, s, t) = \mathbf{u}\_t(\mathbf{x}\_t) - (t - s)\\, \frac{d}{dt} \bar{\mathbf{u}}(\mathbf{x}\_t, s, t).$$

<p align="right">(17.8.3)</p>

<a id="eq_diffusion-meanflow" name="eq_diffusion-meanflow"></a>

The average velocity is the velocity at the start, corrected by how fast
the average changes as the start slides along the trajectory. Substituting
[Eq. 17.8.1](#eq_diffusion-flow-map) into [Eq. 17.8.2](#eq_diffusion-eulerian) shows
that the two identities are the same. The total derivative is
$\partial\_t \bar{\mathbf{u}} + (\nabla\_{\mathbf{x}} \bar{\mathbf{u}})\\,
\mathbf{u}\_t$, the Jacobian-vector product of the network $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ with the tangent
$(\mathbf{u}\_t, 1)$, which forward-mode differentiation computes together
with the output at about the cost of a backward pass. A training step
thus costs about one backward pass more than a step of a velocity model,
plus one evaluation of the teacher when there is a teacher.

The identity becomes a loss by regressing the network onto its right-hand
side, computed from the network itself and held fixed. The marginal
velocity $\mathbf{u}\_t$ is not available, but two substitutes are. A
teacher provides its estimate $\hat{\mathbf{u}}$ of
$\mathbf{u}\_t(\mathbf{x}\_t)$. Without one, the conditional velocity
$\boldsymbol\epsilon - \mathbf{x}\_0$ of the training example serves, for
the reason that made flow matching work. The target is affine in the
velocity, directly and through the tangent of the Jacobian-vector product.
Averaged over the examples that could have produced $\mathbf{x}\_t$, it is
therefore the target with $\mathbf{u}\_t(\mathbf{x}\_t)$ in place of the
conditional velocity, and squared error is minimized by that average.
Writing $\mathbf{u}\_{\textrm{ref}}$ for the velocity we use, the *reference
velocity*, the loss at a training point is

$$
\begin{aligned}
\Big\\| \bar{\mathbf{u}}\_{\boldsymbol\theta}(\mathbf{x}\_t, s, t) - \mathrm{sg}\Big[\mathbf{u}\_{\textrm{ref}} - (t - s)\\, \frac{d}{dt} \bar{\mathbf{u}}\_{\boldsymbol\theta}(\mathbf{x}\_t, s, t)\Big] \Big\\|^2,
\end{aligned}
$$

<p align="right">(17.8.4)</p>

<a id="eq_diffusion-flow-map-loss" name="eq_diffusion-flow-map-loss"></a>

where $\mathrm{sg}$, the *stop-gradient*, marks a quantity treated as a
constant when the loss is differentiated. It is required by the averaging
argument just made, which holds only if the network enters the loss
through the prediction alone. Differentiated through the target, the
network could lower the loss by reshaping the Jacobian inside the target,
which changes how much the target varies between examples, instead of by
satisfying the identity (Exercise [The stop-gradient and the weighting](#ex_few-step-stop-gradient)). Of
all the steps of the derivation this is the one a reimplementation most
easily gets wrong, since the code with and without it differs by a single
stop-gradient call.

The call is `.detach()`.

The loss leaves two choices: where $\mathbf{u}\_{\textrm{ref}}$ comes from,
and whether the end time $s$ is free or fixed at zero. The main methods
fall into the four combinations, although some enforce the identity by
other means than this loss, and each adds details of its own that
[Further Reading](#sec_diffusion-further-reading) describes.

| velocity $\mathbf{u}\_{\textrm{ref}}$ | one time, $s = 0$ | two times, $s \leq t$ |
|---|---|---|
| a teacher's $\hat{\mathbf{u}}$ | consistency distillation | flow-map distillation (Kim et al., 2024) |
| the example's $\boldsymbol\epsilon - \mathbf{x}\_0$ | consistency training | MeanFlow |

<a id="tab_diffusion-flow-map-methods" name="tab_diffusion-flow-map-methods"></a>

At $s = 0$, [Eq. 17.8.1](#eq_diffusion-flow-map) reads $f(\mathbf{x}, t) =
\mathbf{x} - t\\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, so the top-left cell
is consistency distillation in the continuous-time form of
Lu & Song (2025). `flow_map_error` implements
[Eq. 17.8.4](#eq_diffusion-flow-map-loss) per example on the linear path for all
four: the network `u` computes $\bar{\mathbf{u}}$, `teacher=None` selects
the conditional velocity, and the caller chooses the times and averages.

<a id="few-step-average-velocity-and-the-meanflow-identity" name="few-step-average-velocity-and-the-meanflow-identity"></a>

```python
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    if teacher is None:
        v = eps - x0
    else:
        with torch.no_grad():
            v = teacher(x_t, t)
    u_t, du_dt = torch.func.jvp(lambda x, r: u(x, s, r), (x_t, t),
                                (v, torch.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.dim() - 1))
    target = (v - gap * du_dt).detach()
    return ((u_t - target) ** 2).flatten(1).sum(1)
```

The derivative in $t$ passes through the network's time features, which
is why the flow maps use slower ones than the rest of the chapter. A
feature $\sin(\omega t)$ has the derivative $\omega \cos(\omega t)$, so
each feature enters the target multiplied by its frequency. The other
networks see $t$ at frequencies up to 64 ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising));
the flow maps pass `time_freqs=slow`, frequencies from $10^{-4}$ to one,
which the code below defines as `slow`. Large frequencies put large factors
into the derivative (code that embeds $1000\\, t$ multiplies it by up to a
thousand), a source of instability that Lu & Song (2025) report for
consistency models.

A flow map takes $\mathbf{x}\_t$ to $\mathbf{x}\_s$ in one jump,
$\mathbf{x}\_s = \mathbf{x}\_t - (t - s)\\, \bar{\mathbf{u}}(\mathbf{x}\_t, s,
t)$, so a few-step sampler cuts $[0, 1]$ into equal intervals and jumps
across each.

<a id="few-step-average-velocity-and-the-meanflow-identity-1" name="few-step-average-velocity-and-the-meanflow-identity-1"></a>

```python
@torch.inference_mode()
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = torch.linspace(t_start, 0, steps + 1, device=x.device)
    for t, s in zip(ts[:-1], ts[1:]):
        x = x - (t - s) * u(x, s.expand(len(x)), t.expand(len(x)))
    return x
```

With the velocity $\mathbf{u}\_t$ in place of $\bar{\mathbf{u}}$, the same
function is Euler's method, so one sampler serves the teacher and the
student. The jumps go one way only: every loss of this section draws
$s \leq t$, so inverting a sample, as [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)
inverted the ODE, would need the map trained in the other direction too.

For the image experiment at the end of the next section, the student
starts as a copy of the teacher's U-Net. The gap $t - s$ enters through
its own time embedding and a linear map initialized at zero, added to the
U-Net's embedding, so that at the start $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$, the teacher's velocity.

<a id="few-step-average-velocity-and-the-meanflow-identity-2" name="few-step-average-velocity-and-the-meanflow-identity-2"></a>

```python
class UNetFlowMap(nn.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet):
        super().__init__()
        # the teacher is an EMA copy with gradients off; the student trains
        self.unet = unet.requires_grad_(True)
        self.gap = nn.Linear(unet.emb_dim, unet.emb_dim)
        nn.init.zeros_(self.gap.weight), nn.init.zeros_(self.gap.bias)

    def forward(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

### Training Flow Maps <a id="training-flow-maps" name="training-flow-maps"></a>

#### The Three-Mode Mixture <a id="the-three-mode-mixture" name="the-three-mode-mixture"></a>

Does the loss work, and does it matter where the reference velocity comes
from? The mixture can answer both, because its exact field tells us what a
perfect sampler prints. The teacher is a velocity model trained as in
[Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths): a `TimeMLP`, which passes the point
and sine features of $t$ through layers of width 256, here trained for
20,000 steps.

<a id="few-step-on-the-running-example" name="few-step-on-the-running-example"></a>

```python
torch.manual_seed(1)
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(lin, 'velocity'),
    lambda: mix.sample(512), 20_000, cosine=True)
```

Three students fill three cells of [Table](#tab_diffusion-flow-map-methods).
All are `TimeMLP`s that see the start $t$ and the interval $t - s$,
trained like the teacher, six times each (seeds 2 to 7), so that we can
tell a property of a method from an accident of one run. The consistency
student draws $t$ uniformly, fixes $s = 0$ and uses the teacher's
velocity. The flow-map distillation student draws two uniform times, takes
the smaller as $s$, and uses the teacher's velocity too; the MeanFlow
student draws its times the same way and uses no teacher. The fourth cell,
consistency training, needs no student of its own: its two choices, one
time and the example's velocity, are each tested by another student.

What losses should we expect? A distilled student's target is a function
of the point and the times, so its loss can approach zero. MeanFlow's
target contains each example's own velocity twice, once as
$\mathbf{u}\_{\textrm{ref}}$ and once as the direction of the tangent, and
its loss cannot fall below the variation of that target between examples
at the same point and times.

<a id="few-step-on-the-running-example-1" name="few-step-on-the-running-example-1"></a>

```python
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def forward(self, x, s, t):
        return super().forward(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0):  # s = 0, the teacher's velocity
    t = torch.rand(len(x0), device=device)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0),
                              torch.zeros_like(t), t).mean()

def distillation_loss(u, x0):  # s < t, the teacher's velocity
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

def meanflow_loss(u, x0):  # s < t, no teacher
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, torch.randn_like(x0), s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        torch.manual_seed(seed)
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow).to(device),
            loss, lambda: mix.sample(512), 20_000, cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

The distilled students end near zero, about 0.03 for the two-time student
and 0.06 to 0.08 for the consistency student. MeanFlow ends at 76 to 85
over its six runs, about a thousand times the consistency student's loss.
Most of that may be the floor, the disagreement between examples that no
network can remove; the cell does not measure the floor, so the number
says little about the student. MeanFlow runs are judged by their samples, not by their
losses.

All models now start from the 20,000 points of the Euler experiment: the
teacher with fifty Euler steps, the consistency student with one jump or
two with re-noising at $t = 0.5$, the two-time students with one, two or
four jumps. A fresh draw from the mixture shows what a perfect sampler
would print. A row of the table gives the largest error in the three
weights for each run, six for a student in the order of its seeds and one
for the data and the teacher. It then gives, as a range over the runs, the
strays, the samples farther than three standard deviations from every mode
center, and the spread, the mean squared distance of the samples that do
not stray to the center of their mode ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)).

<a id="few-step-on-the-running-example-2" name="few-step-on-the-running-example-2"></a>

```python
def renoised_sample(u, z):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = torch.full((len(z),), 0.5, device=device)
    return d2l.flow_map_sample(u, lin.sample(x, half, torch.randn_like(x)), 1,
                               t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

torch.manual_seed(4)
samples = {'data': [mix.sample(len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(2000), size=2.4);
```

After one evaluation every run of every student puts its samples on the
three modes with weights within 0.007 of 0.5/0.3/0.2. A fresh draw of
20,000 points misses by 0.004 to 0.005, so one jump gets the weights right
to within about the noise of sampling, and the distilled two-time student
keeps them that close at two and four jumps. The fresh draw strays about 1%
of the time, the tail of each Gaussian beyond three standard deviations,
and the teacher with fifty steps about 1.5%. Both distilled students stray
about 2% after one evaluation and keep the data's spread, 0.45 to 0.46
against 0.47. A second evaluation brings their strays to the teacher's
level or below, whether it re-noises (1.2% to 1.5%) or jumps again (1.0% to
1.1%). On the mixture re-noising costs nothing these numbers can see; what
the second jump keeps is the pairing of each sample with its noise.
MeanFlow strays about 4% after one jump, and its panel shows a second
defect: the modes are too tight, with a spread of 0.31 to 0.34 after one
jump and 0.35 to 0.40 after two and four. That is also why its four jumps
stray no more often than the data themselves.

The six runs also show where a single run would mislead. The distilled
student's weights stay within 0.006 at two and four jumps in every run.
MeanFlow's do not: after four jumps one or two runs in six end 0.013 to
0.023 off, two to six times the miss of a fresh draw, while the others stay
within 0.010. MeanFlow's weights after several jumps thus depend on the
training run, and one run is no guide to them; the distilled student's do
not.

In this tab the drifting run is the one with seed 6, the fifth column of
the table: 0.023 off after four jumps.

The comparison locates the defect. The two-time students share the
network, the time pairs and the updates and differ only in the velocity
inside the target. Their spreads never overlap: every distilled run lies
more than 0.1 above every MeanFlow run after one jump and at least 0.06
above after two and four, while the six runs of one student span at most
0.013 (distilled) and about 0.04 (MeanFlow). In this experiment, then, the
contraction comes from training on the examples' velocities. Why a noisy
target ends in a map that is too tight rather than a noisy one, the runs do
not say. A student that has learned only part of the correction term of
[Eq. 17.8.3](#eq_diffusion-meanflow) is partly an Euler step, and Euler strides
contract the modes in just this way ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)), but
that is a plausible reading, not a result. On the mixture a teacher is
worth having: training from data alone saves the teacher's run but leaves
the student a far noisier target to average.

#### Fashion-MNIST <a id="fashion-mnist" name="fashion-mnist"></a>

The image teacher is an unconditional velocity U-Net, `UNet(ch=64)` with
about 1.2 million parameters, trained for 10,000 updates with the slow
time features, since the student starts as a copy of it.
`train_regression` returns a moving average of the weights along with the
trained network, and that averaged network is the teacher.

<a id="few-step-on-images" name="few-step-on-images"></a>

```python
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=X.device)]

torch.manual_seed(0)
_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow).to(X.device),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000)
```

We score 1,000 samples by the Fréchet distance (FD) of
[Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) against 1,000 test images: the distance
between Gaussians fitted to the features that a Fashion-MNIST classifier
extracts from the two sets. It is read against the floor of two disjoint
sets of 1,000 test images.

<a id="few-step-on-images-1" name="few-step-on-images-1"></a>

```python
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

The student is `UNetFlowMap`, defined above, on a copy of the teacher,
trained with the teacher's velocity and both times free. Half of the pairs
have $s = t$, where the target is the teacher's velocity itself: the
student starts as the teacher, and these pairs are meant to keep it from
forgetting the velocity while it learns to jump. The other half draw
$s \lt  t$ as on the mixture. Starting from trained weights, the student
learns at a rate of $2 \cdot 10^{-4}$ for 5,000 updates of 128 images,
half the teacher's 10,000. We train two students from the same teacher,
with seeds 2 and 3, to see how much of the result belongs to the run.

<a id="few-step-on-images-2" name="few-step-on-images-2"></a>

```python
def student_loss(u, x0):
    a, b = torch.rand(2, len(x0), device=x0.device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = torch.where(torch.rand(len(x0), device=x0.device) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

image_students = {}
for seed in (2, 3):
    torch.manual_seed(seed)
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(copy.deepcopy(teacher)).to(X.device), student_loss,
        batch_fn, 5_000, lr=2e-4, ema_half_life=500,
        compiled=False)  # jvp through GroupNorm won't compile
```

From the same 1,000 noise images, the teacher takes 1 to 50 Euler steps
and each student 1, 2 or 4 jumps, and we plot FD against the number of
network evaluations. The teacher's single step should land on the mean
image, the pixel version of the mixture's failure, so its FD there should
dwarf every other point.

<a id="few-step-on-images-3" name="few-step-on-images-3"></a>

```python
torch.manual_seed(3)
noise = torch.randn(1000, 1, 28, 28, device=X.device)
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

The teacher's FD falls from about 145 to 170 at one Euler step and about
80 at two, to about 7 at ten and about 2.6 at fifty, against a floor of
about 0.8. The students lie far below this curve at small budgets: one jump
scores 11 to 12, between four and five times the teacher's fifty-step FD,
two jumps nearly twice it, and four 1.4 to 1.5 times, close to what the
teacher reaches in twenty steps. Read across the plot, two jumps of a
student land between the teacher's ten and twenty Euler steps, and one jump
between its four and ten. The two students agree to within a tenth of
their FD at every budget, so these readings hold for either of them.

A distilled student can at best reproduce its teacher's ODE, so its target
is the FD of the teacher's exact ODE, which fifty Euler steps approach from
above, not the floor. How much of the remaining gap is a matter of
training, our runs do not tell. Each student saw 640,000 images; published
students are trained on far more and come much closer to their teachers in
one step (Song et al., 2023; Lu & Song, 2025).

The rows below are drawn from the same eight noise images: the teacher
with fifty and with two Euler steps, and the student with seed 2 with one
and with two jumps.

<a id="few-step-on-images-4" name="few-step-on-images-4"></a>

```python
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(torch.cat([images[r][:8].clamp(-1, 1) for r in rows]), 4, 8);
```

The rows match column by column. Two Euler steps of the teacher draw gray
averages of garments, the mixture's failure in pixels, and in some columns
not even the kind of garment that fifty steps draw. The student, from the
same noise, draws the teacher's garment in almost every column after a
single evaluation. What one jump loses is detail: prints and stripes
smudge, an outline turns ragged here and there, and a few blotches appear.
A second jump brings most columns close to the teacher's fifty steps.

### Distribution Matching <a id="distribution-matching" name="distribution-matching"></a>

A flow map is bounded by the trajectories it learns from: a distilled
student by its teacher's ODE, and a student trained from data alone by how
well it learns the exact field, which on the mixture fell short in the
spread.

The other route trains a one-step generator
$g\_{\boldsymbol\theta}(\mathbf{z})$ to match a distribution instead of a
trajectory. Fitted by squared error to a teacher's samples, such a
generator draws averages: a network that cannot reproduce the teacher's
long computation in one pass sees several noise vectors as alike, and
squared error rewards the mean of their images ([Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond)).
That section also gave two remedies: a critic against real images
(Sauer et al., 2023), and distribution matching
distillation (Yin et al., 2024), which needs no critic. The
latter noises the generator's samples, $\mathbf{x}\_t = (1 - t)\\,
g\_{\boldsymbol\theta}(\mathbf{z}) + t\\, \boldsymbol\epsilon$, and lowers
the Kullback-Leibler divergence of their law $q\_{\boldsymbol\theta, t}$
from the noised data $p\_t$. Its gradient is

$$
\begin{aligned}
&\nabla\_{\boldsymbol\theta} D\_{\textrm{KL}}(q\_{\boldsymbol\theta, t} \\,\\|\\, p\_t) \\
&\qquad = \mathbb{E}\Big[\big(\nabla \log q\_{\boldsymbol\theta, t}(\mathbf{x}\_t) - \nabla \log p\_t(\mathbf{x}\_t)\big)^\top \frac{\partial \mathbf{x}\_t}{\partial \boldsymbol\theta}\Big].
\end{aligned}
$$

<p align="right">(17.8.5)</p>

<a id="eq_diffusion-dmd-gradient" name="eq_diffusion-dmd-gradient"></a>

The gradient is the student's score minus the teacher's, so a descent step
moves each noised sample toward where the data have more mass than the
student puts there. The teacher supplies $\nabla \log p\_t$, since on the
linear path the score is an affine function of the velocity
([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)), and a second diffusion model,
trained alongside on the student's own samples, supplies
$\nabla \log q\_{\boldsymbol\theta, t}$
(Figure: Distribution matching distillation). Such a student is bounded by
its teacher's distribution rather than its trajectories; only a loss with
real images in it, a critic as in adversarial distillation or added to
distribution matching (Yin et al., 2024), lets a student
surpass its teacher ([Further Reading](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan-further-reading)). Neither variant
is trained along trajectories of the ODE, so the generator's sample for a
given noise vector need not be the teacher's, and inversion and editing
through the ODE no longer apply.

![Distribution matching distillation. The student maps noise $\mathbf{z}$ to a sample in one step, and the sample is noised to a time $t$. The frozen teacher supplies the score $\nabla \log p\_t$ of the noised data at $\mathbf{x}\_t$. A second diffusion model, trained alongside on the student's samples (orange), supplies the score $\nabla \log q\_{\boldsymbol\theta, t}$ of the noised samples. The difference of the two scores is the gradient that reaches the student (red).](img/mdl-diffusion-dmd.svg)

<a id="fig_diffusion-dmd" name="fig_diffusion-dmd"></a>

What to pick follows from the budget. At fifty evaluations a teacher with
a good solver needs no second training run. When latency matters, distill
a two-time flow map from the teacher: on Fashion-MNIST two of its jumps
landed between the teacher's ten and twenty Euler steps. Without a teacher,
MeanFlow trains a flow map from data alone, but on the mixture, with the
plain squared error we used, it drew modes that are too tight; the
published recipe reweights the loss
(Exercise [The stop-gradient and the weighting](#ex_few-step-stop-gradient)). Distribution matching, with or without a critic,
also reaches one step, but gives up the map from noise to sample that
inversion and editing need.

Both routes start from the same object: a continuous path along which a
velocity or a score is defined. Neither exists when $\mathbf{x}$ is a
sequence of tokens, the subject of [Section 17.9](#sec_diffusion-discrete).

### Summary <a id="summary-8" name="summary-8"></a>

A single Euler step of the probability-flow ODE from $t = 1$ to $t = 0$ collapses every starting point onto the data mean $\mathbb{E}[\mathbf{x}\_0]$ because it follows the initial tangent of a curved trajectory. A flow map $\Phi\_{t \to s}(\mathbf{x}\_t) = \mathbf{x}\_t - (t - s)\\, \bar{\mathbf{u}}(\mathbf{x}\_t, s, t)$ instead predicts the integrated displacement along the ODE trajectory via the average velocity $\bar{\mathbf{u}}$, and differentiating in $t$ yields the Eulerian or MeanFlow identity $\bar{\mathbf{u}} = \mathbf{u}\_t - (t - s)\\, \frac{d}{dt}\bar{\mathbf{u}}$, which can be trained with a single forward-mode Jacobian-vector product and a stop-gradient target. Pairing the choice of reference velocity $\mathbf{u}\_{\textrm{ref}}$ (a pretrained teacher $\hat{\mathbf{u}}$ versus the conditional velocity $\boldsymbol\epsilon - \mathbf{x}\_0$) with the time domain ($s = 0$ versus $s \le t$) unifies consistency distillation, consistency training, flow-map distillation, and MeanFlow. On the three-mode mixture and Fashion-MNIST, flow-map distillation from a teacher preserves within-mode spread and matches 10–20 teacher Euler steps in 2–4 student jumps, whereas teacher-free MeanFlow trained with plain squared error on noisy per-example velocities contracts the modes of the mixture.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_few-step-one-step-mean" name="ex_few-step-one-step-mean"></a>**One and two Euler steps.**
    1. A single step of the deterministic sampler from pure noise to $t = 0$
       returns $\mathbb{E}[\mathbf{x}\_0]$ from every start, whatever the
       path ([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)). Does the same hold for
       one Euler step in $t$, $\mathbf{x} - \mathbf{u}\_1(\mathbf{x})$, on the
       cosine path $\alpha\_t = \cos\frac{\pi t}{2}$,
       $\sigma\_t = \sin\frac{\pi t}{2}$? What does that step return, and
       why does an Euler step in $t$ depend on the path when a step in
       $\bar\sigma$ does not?
    1. Let the data be the two points $\pm a$ in one dimension, with equal
       probability, on the linear path. Show that
       $\mathbb{E}[x\_0 \mid x\_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$
       and that two Euler steps of length $\tfrac12$ map a start $x$ to
       $a \tanh(a x)$. [Example: Two Points in One Dimension](35_chapter_mdl-dynamics-07-score-matching-and-diffusion-models.md#subsec_mdl-fm-two-point) has the exact flow
       of this example.
    1. For $a = 2$, what fraction of the two-step samples lies within $0.1$
       of a data point? Where does the exact flow map $\Phi\_{1 \to 0}$ send
       $x$?
1. <a id="ex_few-step-reflow" name="ex_few-step-reflow"></a>[code] **Reflow on the mixture.** ● Reflow (Liu et al., 2022)
   retrains a velocity model on pairs of a noise vector and the sample that
   the current model produces from it.
    1. Draw 20,000 noise vectors, integrate the teacher of this section with
       fifty Euler steps, and train a new `TimeMLP` on the pairs with the
       velocity loss and the teacher's settings.
    1. Report the weights and strays of the new model at 1, 2, 4 and 10
       Euler steps, and the mean distance of its fifty-step trajectories
       from their chords, next to the same quantities for the teacher.
    1. Which of the teacher's errors does reflow remove, which does it
       inherit, and which does it add? What would a second round do to each?
1. <a id="ex_few-step-lagrangian" name="ex_few-step-lagrangian"></a>**The Lagrangian loss.** ● Boffi et al. (2025)
   train flow maps with the Lagrangian identity.
    1. Substitute [Eq. 17.8.1](#eq_diffusion-flow-map) into $\partial\_s
       \Phi\_{t \to s}(\mathbf{x}) = \mathbf{u}\_s(\Phi\_{t \to s}(\mathbf{x}))$
       and derive an identity for $\bar{\mathbf{u}}$ that involves the
       velocity at the output of the jump.
    1. Why can the conditional velocity $\boldsymbol\epsilon - \mathbf{x}\_0$
       not serve in this identity, so that a velocity model is needed? Show
       that the flow map's own velocity $\bar{\mathbf{u}}(\cdot, s, s)$ can
       serve, so that one network trains itself.
    1. [code] Train such a student on the mixture and compare it with the
       MeanFlow student in strays and in training cost per step.
1. <a id="ex_few-step-stop-gradient" name="ex_few-step-stop-gradient"></a>[code] **The stop-gradient and the weighting.** Two details of
   [Eq. 17.8.4](#eq_diffusion-flow-map-loss) decide what its minimizer is.
    1. Copy `flow_map_error` into a cell and remove the stop-gradient on
       the target. Train the MeanFlow student on the mixture with this loss
       and report its one-step weights, strays and spread. Write out the
       gradient of the loss with the target differentiated, and identify
       the term that the stop-gradient removes. What can the network change
       to lower this loss without satisfying [Eq. 17.8.3](#eq_diffusion-meanflow)?
    1. Song et al. compute the target with a moving average of the
       student's weights instead. Implement this with `d2l.EMA` and compare.
    1. MeanFlow's ImageNet recipe (Geng et al., 2025) divides
       each example's squared error $e$ by $e + c$, held fixed, with a small
       $c$, so that the gradient is that of $\log(e + c)$. Squared error is
       minimized by the conditional mean of the target; near which value
       does the weighted loss put its minimizer? Without a teacher the
       targets at a noisy point of the mixture spread over the three modes:
       predict the mode weights of one-jump samples, then train the MeanFlow
       student with this weight and $c = 10^{-3}$ and check.
    1. On a $28 \times 28$ image, $e$ sums 784 squared errors. Argue that
       it then varies far less between examples at the same $(s, t)$ than
       in two dimensions, so that the weight acts mostly as a weighting
       across times. What does the experiment on the mixture tell you about
       the recipe on images, and what does it not?
1. <a id="ex_few-step-guided-student" name="ex_few-step-guided-student"></a>[code] **A guided student.** ● Classifier-free guidance, as in
   [Classifier-Free Guidance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-images-guided), evaluates the network twice
   per step. Meng et al. (2023) distill the guided velocity
   into one network, which halves the cost of every step before the number
   of steps is reduced. Train the class-conditional U-Net of
   [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images) with `time_freqs=slow`, as this section's
   image teacher was trained, and distill it into a two-time student whose reference
   velocity $\mathbf{u}\_{\textrm{ref}}$ is the guided velocity
   $\tilde{\mathbf{u}}$, `d2l.cfg(teacher, c, 2.0)`, for random labels $c$,
   with the label as an input of the student.
    1. Compare the FD and the agreement of the predicted class with the
       requested one for the teacher with fifty guided Euler steps and the
       student with one, two and four jumps.
    1. How many network evaluations does each sample cost in each case?
    1. Meng et al. also give the student the guidance strength as an input.
       How would you draw the strengths during training, and what does the
       student then offer that a student distilled at $\gamma = 2$ does not?
1. <a id="ex_few-step-matching-noised" name="ex_few-step-matching-noised"></a>**Matching noised distributions.** ● Distribution matching distillation
   (Yin et al., 2024) trains a one-step generator
   $\mathbf{x} = g\_{\boldsymbol\theta}(\mathbf{z})$ along the gradient
   [Eq. 17.8.5](#eq_diffusion-dmd-gradient), where $q\_{\boldsymbol\theta, t}$ is
   the law of the noised samples $\mathbf{x}\_t$.
    1. Derive [Eq. 17.8.5](#eq_diffusion-dmd-gradient). Why does the term from
       the dependence of $q\_{\boldsymbol\theta, t}$ itself on
       $\boldsymbol\theta$ vanish?
    1. In one dimension, let the generator be $m + b z$ with $b \gt  0$ and
       the data $\mathcal{N}(\mu, v)$. Write
       $D\_{\textrm{KL}}(q\_t \\,\\|\\, p\_t)$ on the linear path in closed form,
       and show that $m = \mu$, $b^2 = v$ is its only minimizer at every
       $t \lt  1$.
    1. Let the data be $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$.
       Evaluate $D\_{\textrm{KL}}(q\_t \\,\\|\\, p\_t)$ by quadrature on a grid of
       $(m, b)$ at $t \in \\{0.1, 0.3, 0.5, 0.9\\}$, and locate the minimizer
       at each $t$. Why is the minimum near $\log 2$ at small $t$? Relate the
       result to mode dropping in GANs ([Mode Dropping](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_mode_dropping))
       and to the merging of modes under noise (Exercise
       [Mode merging](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#ex_mdl-fokker-planck-probability-flow-mode-merging) of [Section 38.5](35_chapter_mdl-dynamics-05-the-fokker-planck-equation-and-probability-flow.md#sec_mdl-fokker-planck-probability-flow)).
       What does a weighting of the levels toward large $t$ gain for a
       Gaussian generator, and what can no weighting gain for it?

[Discussions](https://d2l.discourse.group/t/36893)

## Discrete Diffusion <a id="sec_diffusion-discrete" name="sec_diffusion-discrete"></a>

Every model in the preceding sections relied on adding Gaussian noise to continuous vectors: points in $\mathbb{R}^2$, pixel intensities, or autoencoder latents. Discrete sequences such as text tokens, source code, or quantized image tokens cannot be perturbed by small additive real numbers. While autoregressive models ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)) generate $L$ tokens in $L$ sequential forward passes from left to right, discrete diffusion models generate multiple tokens in parallel per network evaluation with bidirectional context.

To define diffusion on a finite vocabulary, Hoogeboom et al. (2021) and Austin et al. (2021) replaced Gaussian perturbation with a discrete-state Markov chain governed by transition matrices $\mathbf{Q}\_t$. On text and discrete codes, the most effective corruption process is the *absorbing (masking) kernel*, which independently replaces tokens with a mask symbol $[\textrm{M}]$ until the sequence is completely erased. Under this absorbing chain, the variational lower bound of [Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space) simplifies to a weighted masked cross-entropy objective (Sahoo et al., 2024; Shi et al., 2024). In this section we derive the absorbing Markov chain and its variational bound, analyze the independence error incurred when unmasking multiple tokens in parallel on a quantized two-token version of the three-mode mixture and on binary Fashion-MNIST images, and connect masked diffusion to autoregressive and masked language models ([Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) and [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)).

<a id="discrete-diffusion" name="discrete-diffusion"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="discrete-diffusion-1" name="discrete-diffusion-1"></a>

```python
from scipy.special import ndtr, xlogy
```

<a id="discrete-diffusion-2" name="discrete-diffusion-2"></a>

```python
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

### Corrupting Tokens <a id="corrupting-tokens" name="corrupting-tokens"></a>

We ask of a forward process for tokens what the Gaussian chain of
[Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths) provided: marginals and posteriors
in closed form, and an end state that carries no information about the
data.

#### Transition Matrices <a id="transition-matrices" name="transition-matrices"></a>

First a change of notation. To match the papers on discrete diffusion,
$t = 1, \ldots, T$ is now an integer that counts steps, the role $k$
played for the Gaussian chain. The network still receives $t/T$, the time
on the chapter's clock.

Let a token take one of $K$ values, written as a one-hot row vector
$\mathbf{x} \in \\{0, 1\\}^K$. Noise for a token is a random change of its
value, given by *transition matrices* $\mathbf{Q}\_t \in [0, 1]^{K \times K}$
whose rows sum to one: $[\mathbf{Q}\_t]\_{ij}$ is the probability of moving
from value $i$ to value $j$ at step $t$. These are
the row-stochastic matrices of Markov chain Monte Carlo
([Markov Chain Monte Carlo](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayes-mcmc)): a distribution is a row vector, multiplied
by $\mathbf{Q}\_t$ from the right. Hence

$$
q(\mathbf{x}\_t \mid \mathbf{x}\_{t-1}) = \mathrm{Cat}(\mathbf{x}\_t;\ \mathbf{x}\_{t-1} \mathbf{Q}\_t),
$$

<p align="right">(17.9.1)</p>

<a id="eq_diffusion-discrete-forward" name="eq_diffusion-discrete-forward"></a>

where $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ is the categorical
distribution with probability vector $\mathbf{p}$, here the row of
$\mathbf{Q}\_t$ selected by the current value. A sequence of $L$ tokens is
corrupted by running the chain at every position independently. Composing
two transitions multiplies their matrices, so by induction on $t$ the
marginal after $t$ steps is

$$
q(\mathbf{x}\_t \mid \mathbf{x}\_0) = \mathrm{Cat}(\mathbf{x}\_t;\ \mathbf{x}\_0 \bar{\mathbf{Q}}\_t),
\qquad \bar{\mathbf{Q}}\_t = \mathbf{Q}\_1 \mathbf{Q}\_2 \cdots \mathbf{Q}\_t.
$$

<p align="right">(17.9.2)</p>

<a id="eq_diffusion-discrete-marginal" name="eq_diffusion-discrete-marginal"></a>

The posterior of one step given both of its ends follows from Bayes' rule
and the Markov property,

$$
\begin{aligned}
q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t, \mathbf{x}\_0)
&= \frac{q(\mathbf{x}\_t \mid \mathbf{x}\_{t-1})\\, q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_0)}{q(\mathbf{x}\_t \mid \mathbf{x}\_0)} \\
&= \mathrm{Cat}\\!\left(\mathbf{x}\_{t-1};\ \frac{\mathbf{x}\_t \mathbf{Q}\_t^\top \odot \mathbf{x}\_0 \bar{\mathbf{Q}}\_{t-1}}{\mathbf{x}\_0 \bar{\mathbf{Q}}\_t \mathbf{x}\_t^\top}\right),
\end{aligned}
$$

<p align="right">(17.9.3)</p>

<a id="eq_diffusion-discrete-posterior" name="eq_diffusion-discrete-posterior"></a>

where $\odot$ is the elementwise product: each possible predecessor is
weighted by its probability given the start and by its probability of
leading to the observed $\mathbf{x}\_t$.

A binary token that flips with probability $0.1$ at every step shows the
posterior at work. Here
$\mathbf{Q}\_1 = \mathbf{Q}\_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\\\ 0.1 & 0.9 \end{smallmatrix}\right)$.
Start from the first value, $\mathbf{x}\_0 = (1, 0)$, and suppose that
after two steps the token shows the second value, $\mathbf{x}\_2 = (0, 1)$.
This happens with probability $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, the
denominator. For the middle state,
$\mathbf{x}\_2 \mathbf{Q}\_2^\top = (0.1, 0.9)$ and
$\mathbf{x}\_0 \bar{\mathbf{Q}}\_1 = (0.9, 0.1)$. Their elementwise product
is $(0.09, 0.09)$, and dividing by $0.18$ gives $(1/2, 1/2)$. The token
flipped once, and given both ends the flip is equally likely to have
happened at the first step or at the second.

#### The Absorbing Kernel <a id="the-absorbing-kernel" name="the-absorbing-kernel"></a>

The bound needs a closed form for $\bar{\mathbf{Q}}\_t$, and the sampler a
known starting state. The *absorbing kernel* of
Austin et al. (2021) provides both. It enlarges the vocabulary by
one value, the *mask* $[\textrm{M}]$, and moves each token there with
probability $\beta\_t$ at step $t$; a masked token stays masked:

$$
\mathbf{Q}\_t = (1 - \beta\_t)\\, \mathbf{I} + \beta\_t\\, \mathbf{1} \mathbf{e}\_{\textrm{M}}^\top,
$$

<p align="right">(17.9.4)</p>

<a id="eq_diffusion-absorbing-kernel" name="eq_diffusion-absorbing-kernel"></a>

with $\mathbf{1}$ the all-ones column vector and $\mathbf{e}\_{\textrm{M}}$
the one-hot column vector of the mask, so that every row of
$\mathbf{1} \mathbf{e}\_{\textrm{M}}^\top$ puts all its mass on the mask.

Products of such matrices collapse. Write
$\mathbf{P} = \mathbf{1} \mathbf{e}\_{\textrm{M}}^\top$. Since
$\mathbf{e}\_{\textrm{M}}^\top \mathbf{1} = 1$, we have
$\mathbf{P}^2 = \mathbf{P}$, and therefore
$(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\\, \mathbf{I} + (ad + bc + bd)\\, \mathbf{P}$.
When $a + b = c + d = 1$ the second coefficient equals $1 - ac$, so the
coefficient of $\mathbf{I}$ multiplies along the chain. Let
$\bar{\alpha}\_t = \prod\_{s \leq t} (1 - \beta\_s)$, the same product as for
the Gaussian chain of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths). There it was
the squared weight of the clean point; here it has a more direct meaning,
the probability that a token survives $t$ steps without being masked. Then

$$
\bar{\mathbf{Q}}\_t = \bar{\alpha}\_t\\, \mathbf{I} + (1 - \bar{\alpha}\_t)\\, \mathbf{1}\mathbf{e}\_{\textrm{M}}^\top.
$$

<p align="right">(17.9.5)</p>

<a id="eq_diffusion-discrete-qbar" name="eq_diffusion-discrete-qbar"></a>

The chain never confuses one token with another; it only erases. A
schedule with $\bar{\alpha}\_T = 0$ ends at the fully masked sequence
(Figure: The absorbing chain on nine tokens), which carries no information about the
data, as the Gaussian chain ends at pure noise. The other common choice, the
*uniform kernel*, resamples a token uniformly from the vocabulary
(Hoogeboom et al., 2021) (Exercise
[The uniform kernel](#ex_discrete-diffusion-uniform-kernel)).

![The absorbing chain on nine tokens. Forward, each token is independently replaced by the mask (drawn as ?) with probability $\beta\_t$ per step and stays masked; after $T$ steps every token is masked. Reverse, the model predicts masked tokens from the partially masked sequence, and a revealed token is never changed.](img/mdl-diffusion-masking.svg)

<a id="fig_diffusion-masking" name="fig_diffusion-masking"></a>

We use the absorbing kernel from now on. It gave the best likelihoods on
text in the comparisons of Austin et al., and its posterior is as simple
as a posterior can be. It also gives something up. In reverse the chain
only reveals, so the sampler commits to every token it writes, just as a
left-to-right model does. Chains that resample tokens, such as the uniform
kernel, and samplers that mask revealed tokens again, such as ReMDM
(Wang et al., 2025), can revise an early mistake
([Further Reading](#sec_diffusion-further-reading)).

### The Masked Bound <a id="the-masked-bound" name="the-masked-bound"></a>

To train a reverse chain we need a loss, and the variational bound of
[Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space) offers one.

#### The Same Bound, a Different Target <a id="the-same-bound-a-different-target" name="the-same-bound-a-different-target"></a>

The reverse model is a Markov chain
$p\_{\boldsymbol{\theta}}(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)$, started from
the all-mask sequence. [Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space) bounded the
negative log-likelihood of such a chain by

$$
\begin{aligned}
-\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0) \leq L\_{\textrm{VLB}}
&= D\_{\textrm{KL}}\big(q(\mathbf{x}\_T \mid \mathbf{x}\_0)\\, \\|\\, p(\mathbf{x}\_T)\big) \\
&\quad + \sum\_{t=2}^{T} \mathbb{E}\_q\Big[D\_{\textrm{KL}}\big(q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t, \mathbf{x}\_0)\\, \\|\\, p\_{\boldsymbol{\theta}}(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)\big)\Big] \\
&\quad + \mathbb{E}\_q\big[-\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0 \mid \mathbf{x}\_1)\big].
\end{aligned}
$$

This is the negative of the evidence lower bound of
[Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo), with the forward chain as the
variational distribution. Its derivation used only the Markov property and Bayes' rule, so it holds for tokens as it stands.

What changes is the target. For Gaussian noise the network predicted the
noise, the velocity or the clean point, each an affine function of one
posterior mean $\mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$
([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)). For a one-hot token that posterior
mean is the vector of probabilities of the values the clean token might
have, so predicting that distribution is the discrete form of the
denoiser the chapter started from. Following
Austin et al. (2021), the network outputs, for each position
$i$, a distribution
$p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_t)$ over the clean
values given the whole corrupted sequence, and the reverse transition
averages the true posterior over this prediction,

$$
p\_{\boldsymbol{\theta}}(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)
= \sum\_{\hat{\mathbf{x}}\_0} q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t, \hat{\mathbf{x}}\_0)\\, p\_{\boldsymbol{\theta}}(\hat{\mathbf{x}}\_0 \mid \mathbf{x}\_t),
$$

<p align="right">(17.9.6)</p>

<a id="eq_diffusion-x0-parameterization" name="eq_diffusion-x0-parameterization"></a>

position by position, with the prediction at an unmasked position taken
to be the observed token. For a single token, a perfect prediction makes
this the true reverse transition (Exercise
[Two reverse parameterizations](#ex_discrete-diffusion-two-forms)a). For a sequence it falls short
in one respect: positions that revert in the same step are drawn
independently of one another, whereas the true reverse transition draws
them jointly. Much of this section is about what that shortfall costs.

#### The Posterior of the Absorbing Chain <a id="the-posterior-of-the-absorbing-chain" name="the-posterior-of-the-absorbing-chain"></a>

**Proposition (posterior of the absorbing chain).** *Under the absorbing
kernel with $\beta\_1 \gt  0$, so that $\bar{\alpha}\_t \lt  1$ for every
$t \geq 1$, consider one position with clean value $\mathbf{x}\_0 \neq [\textrm{M}]$.
If $\mathbf{x}\_t = \mathbf{x}\_0$, then $\mathbf{x}\_{t-1} = \mathbf{x}\_0$
with probability one. If $\mathbf{x}\_t = [\textrm{M}]$, then*

$$
\begin{aligned}
q(\mathbf{x}\_{t-1} = \mathbf{x}\_0 \mid \mathbf{x}\_t = [\textrm{M}], \mathbf{x}\_0) &= \frac{\bar{\alpha}\_{t-1} - \bar{\alpha}\_t}{1 - \bar{\alpha}\_t}, \\
q(\mathbf{x}\_{t-1} = [\textrm{M}] \mid \mathbf{x}\_t = [\textrm{M}], \mathbf{x}\_0) &= \frac{1 - \bar{\alpha}\_{t-1}}{1 - \bar{\alpha}\_t},
\end{aligned}
$$

<p align="right">(17.9.7)</p>

<a id="eq_diffusion-masked-posterior" name="eq_diffusion-masked-posterior"></a>

*and no other value has positive probability.*

**Proof.** Evaluate [Eq. 17.9.3](#eq_diffusion-discrete-posterior) with
[Eq. 17.9.4](#eq_diffusion-absorbing-kernel) and
[Eq. 17.9.5](#eq_diffusion-discrete-qbar). The vector
$\mathbf{x}\_0 \bar{\mathbf{Q}}\_{t-1}$ puts mass $\bar{\alpha}\_{t-1}$ on
$\mathbf{x}\_0$ and $1 - \bar{\alpha}\_{t-1}$ on the mask, so only these two
predecessors are possible. If $\mathbf{x}\_t = \mathbf{x}\_0$, the vector
$\mathbf{x}\_t \mathbf{Q}\_t^\top$ has the entry $1 - \beta\_t$ at
$\mathbf{x}\_0$ and the entry $0$ at the mask, because a mask never returns
to a token, and the posterior is a point mass. If
$\mathbf{x}\_t = [\textrm{M}]$, the entries are $\beta\_t$ at
$\mathbf{x}\_0$ and $1$ at the mask, so the unnormalized posterior is
$\bar{\alpha}\_{t-1}\beta\_t$ on $\mathbf{x}\_0$ and $1 - \bar{\alpha}\_{t-1}$
on the mask. Their sum, $1 - \bar{\alpha}\_{t-1}(1 - \beta\_t) = 1 - \bar{\alpha}\_t$,
is the denominator $q(\mathbf{x}\_t = [\textrm{M}] \mid \mathbf{x}\_0)$, and
$\bar{\alpha}\_{t-1}\beta\_t = \bar{\alpha}\_{t-1} - \bar{\alpha}\_t$.
$\blacksquare$

One step back, a masked token either stays masked or reverts to its clean
value. The reverse model [Eq. 17.9.6](#eq_diffusion-x0-parameterization)
therefore copies the unmasked positions of $\mathbf{x}\_t$ and replaces each
masked one, independently, by a draw from
$p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_t)$ with the
probability of reverting.

#### A Weighted Cross-Entropy <a id="subsec_diffusion-masked-ce" name="subsec_diffusion-masked-ce"></a>

The reverse model copies what is visible and fills only masks, so only the
masked positions can cost anything in the bound. The next result, found in
this form by Sahoo et al. (2024) and
Shi et al. (2024), is the central one of the section: what
they cost is a cross-entropy.

**Proposition (masked diffusion bound).** *For the absorbing kernel with
$\bar{\alpha}\_0 = 1$, $\bar{\alpha}\_t \lt  1$ for $t \geq 1$, and
$\bar{\alpha}\_T = 0$, and the reverse model just described,*

$$
\begin{aligned}
L\_{\textrm{VLB}}
&= \sum\_{t=1}^{T} \frac{\bar{\alpha}\_{t-1} - \bar{\alpha}\_t}{1 - \bar{\alpha}\_t}\\;
\mathbb{E}\_{q(\mathbf{x}\_t \mid \mathbf{x}\_0)}\Big[ \sum\_{i \\,:\\, \mathbf{x}\_t^i = [\textrm{M}]} -\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_t) \Big].
\end{aligned}
$$

<p align="right">(17.9.8)</p>

<a id="eq_diffusion-masked-loss" name="eq_diffusion-masked-loss"></a>

**Proof.** The prior term vanishes: $\bar{\alpha}\_T = 0$ makes
$q(\mathbf{x}\_T \mid \mathbf{x}\_0)$ the point mass on the all-mask
sequence, which is also $p(\mathbf{x}\_T)$. Both
$q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t, \mathbf{x}\_0)$ and
$p\_{\boldsymbol{\theta}}(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)$ factorize
over positions, so each divergence is a sum of per-position divergences.
At an unmasked position both distributions are the same point mass and
the divergence is zero. At a masked position write
$w\_t = (\bar{\alpha}\_{t-1} - \bar{\alpha}\_t) / (1 - \bar{\alpha}\_t)$. The
true posterior puts $1 - w\_t$ on the mask and $w\_t$ on $\mathbf{x}\_0^i$;
the model puts $1 - w\_t$ on the mask and
$w\_t\\, p\_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}\_t)$ on the tokens;
hence

$$
\begin{aligned}
D\_{\textrm{KL}}
&= (1 - w\_t) \log \frac{1 - w\_t}{1 - w\_t}
+ w\_t \log \frac{w\_t}{w\_t\\, p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_t)} \\
&= -w\_t \log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_t).
\end{aligned}
$$

This accounts for $t = 2, \ldots, T$. The reconstruction term is
$\mathbb{E}[-\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0 \mid \mathbf{x}\_1)]$.
Since $w\_1 = (1 - \bar{\alpha}\_1)/(1 - \bar{\alpha}\_1) = 1$, the model
replaces every position masked at step $1$ by a draw from
$p\_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}\_1)$ and copies the rest, so
this term equals the sum of
$-\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_1)$ over the
masked positions, which is the $t = 1$ term of the sum. $\blacksquare$

This is the loss of a masked language model with two changes: the
masking rate ranges over all levels from nothing to everything instead of
staying at one value, and each level carries its own weight. Divided by
$\log 2$ and the number of tokens, the bound is a code length in bits per
token ([Section 37.2](34_chapter_mdl-information-theory-02-codes-compression-and-perplexity.md#sec_mdl-coding-compression)), the unit in which we will
read it on images.

Under the *linear schedule* $\bar{\alpha}\_t = 1 - t/T$, a fraction $t/T$
of the tokens is masked at step $t$, and $w\_t = (1/T)/(t/T) = 1/t$. An
error on a heavily masked sequence counts less than the same error on a
lightly masked one. Since the number of masked positions grows in
proportion to $t$, every step carries the same expected weighted count of
masked positions, $L/T$ for $L$ tokens; the steps differ only in how hard
their masked tokens are to predict.

The sum is also a Riemann sum. Write
$\ell(\mathbf{x}\_0, \mathbf{x})$ for the cross-entropy on the masked
positions of $\mathbf{x}$, the inner sum of
[Eq. 17.9.8](#eq_diffusion-masked-loss), and let $T \to \infty$ with
$\bar{\alpha}\_t = \bar{\alpha}(t/T)$ for a decreasing function on the
chapter's clock, data at time $0$ and the all-mask sequence at time $1$.
Since $t$ now counts steps, we write $\tau = t/T$ for the time. Then
$w\_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Its factor
$1/T$ is the width $d\tau$ of one step, so the bound tends to

$$
\int\_0^1 \frac{-\bar{\alpha}'(\tau)}{1 - \bar{\alpha}(\tau)}\\, \mathbb{E}\big[\ell(\mathbf{x}\_0, \mathbf{x}\_\tau)\big]\\, d\tau .
$$

Now substitute the masking probability $u = 1 - \bar{\alpha}(\tau)$ (in
this section $u$ is a probability, not a velocity). Since
$du = -\bar{\alpha}'(\tau)\\, d\tau$, the integral becomes

$$
\int\_0^1 \frac{1}{u}\\, \mathbb{E}\_u\big[\ell(\mathbf{x}\_0, \mathbf{x})\big]\\, du,
$$

where $\mathbb{E}\_u$ masks each token independently with probability $u$.
For a network told the masking probability rather than the time, the
limit does not depend on the schedule, the discrete counterpart of the
schedule invariance of the Gaussian bound
([Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space))
(Kingma et al., 2021).

In fact the best network needs neither. Which positions are masked is
decided by coin flips that never look at the tokens. Once the input shows
which positions are masked and what the others hold, the time adds nothing
about the hidden tokens. The best prediction at a masked position, the
conditional of its token given the visible ones, therefore does not depend
on the time at all (Ou et al., 2025) (Exercise
[Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)).

Readers of recent papers will meet this limit in another form: a
*continuous-time Markov chain* that masks each surviving token at the rate
$-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$
(Campbell et al., 2022), reversed with the help of ratios
of probabilities between sequences that differ in one token
(Lou et al., 2024). For the absorbing kernel such a ratio is a
known function of time times the clean conditional our network predicts
(Ou et al., 2025), so both views train the same object.

The function `masked_loss` estimates the bound with one step $t$ per
sequence, given the schedule `alpha_bar` (the values
$\bar{\alpha}\_0, \ldots, \bar{\alpha}\_T$) and the index `mask_id` of the mask; the
factor $T$ makes a uniformly drawn step unbiased for the sum over steps.
The sum runs over every axis after the first, so pairs of tokens and
images share the function. Our networks still receive $t/T$, to keep the
chapter's interfaces; Exercise [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)
measures how little the trained pair model uses it.

<a id="discrete-diffusion-a-weighted-cross-entropy" name="discrete-diffusion-a-weighted-cross-entropy"></a>

```python
def masked_loss(model, x0, t, alpha_bar, mask_id):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.dim() - 1)      # broadcast over positions
    masked = (torch.rand(x0.shape, device=x0.device)
              < (1 - alpha_bar[t]).view(shape))  # with prob. 1 - abar_t
    logits = model(torch.where(masked, mask_id, x0), t / T)
    nll = -torch.log_softmax(logits, -1).gather(-1, x0[..., None])[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.view(shape) * nll * masked).flatten(1).sum(1)
```

### Sampling by Unmasking <a id="sampling-by-unmasking" name="sampling-by-unmasking"></a>

A trained network gives a distribution at every masked position.
Generation must decide which positions to fill, and when.

#### Parallel Reveals and the Independence Error <a id="parallel-reveals-and-the-independence-error" name="parallel-reveals-and-the-independence-error"></a>

Generation starts from the all-mask sequence. At step $t$, one forward
pass yields $p\_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}\_t)$ at every
masked position; each masked position draws a candidate token and accepts
it with probability $w\_t$. As with the Gaussian samplers of
[Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers), we would rather not spend $T$ network
evaluations, so we choose levels $T = t\_0 \gt  t\_1 \gt  \cdots \gt  t\_S = 0$ and
jump between them. Skipping levels composes kernels, and by the collapse
shown above a product of absorbing kernels is again absorbing. The coarser
chain therefore has the marginals [Eq. 17.9.5](#eq_diffusion-discrete-qbar) at
its levels, and the proposition applies to it unchanged: the function
`unmask` jumps from $t\_k$ to $t\_{k+1}$ by revealing each masked token
with probability
$(\bar{\alpha}\_{t\_{k+1}} - \bar{\alpha}\_{t\_k}) / (1 - \bar{\alpha}\_{t\_k})$.

The reveal decisions never look at the network, so we can say in advance
when each token appears. The probabilities of staying masked,
$(1 - \bar{\alpha}\_{t\_{k+1}})/(1 - \bar{\alpha}\_{t\_k})$, multiply along
the jumps and telescope: a token is still masked at level $t\_k$ with
probability $1 - \bar{\alpha}\_{t\_k}$, as under the forward chain. It is
therefore revealed in jump $k$, for $k = 0, \ldots, S - 1$, with
probability
$\Delta\_k = \bar{\alpha}\_{t\_{k+1}} - \bar{\alpha}\_{t\_k}$, independently of
the other positions.

<a id="discrete-diffusion-parallel-reveals-and-the-independence-error" name="discrete-diffusion-parallel-reveals-and-the-independence-error"></a>

```python
@torch.inference_mode()
def unmask(model, shape, steps, alpha_bar, mask_id):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = torch.linspace(T, 0, steps + 1).round().long().tolist()
    z = torch.full(shape, mask_id, device=alpha_bar.device)
    for t, s in zip(levels[:-1], levels[1:]):
        logits = model(z, torch.full(shape[:1], t / T, device=z.device))
        draw = torch.distributions.Categorical(logits=logits).sample()
        p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
        reveal = (z == mask_id) & (torch.rand(shape, device=z.device) < p)
        z = torch.where(reveal, draw, z)
    return z
```

The network's prediction is a product over positions. Tokens revealed in
the same jump are therefore drawn independently of one another, each from
its own predicted distribution, while tokens revealed in different jumps
are drawn one after another, each conditioned on those already revealed.
What does this independence cost? Let us start with the smallest case in
which it can cost anything: two tokens.

The chapter's running example supplies them. It is the mixture of three
Gaussians in the plane with means $(-2.5, -1.5)$, $(2.5, -1.5)$ and
$(0, 2.5)$, weights $0.5$, $0.3$ and $0.2$, and standard deviation $0.5$
([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)). Quantizing the plane onto a
$32 \times 32$ grid over $[-5, 5]^2$ turns each sample into a pair of
tokens, the indices of its cell along the two axes. The table $p$ of the
pairs has three blobs, one per mode. Its marginals $p^1$ and $p^2$ have
three bumps along the first axis but only two along the second, since two
modes share a height. The product of the marginals, $p^1 \otimes p^2$,
draws the two tokens independently and puts a blob at every crossing of a
bump of one with a bump of the other: six blobs, three of them where no
data lie.

Now take an *exact* network, whose prediction at each masked position is
the true conditional of that token given the unmasked ones. With $S$
equal jumps under the linear schedule, $\Delta\_k = 1/S$ for every jump,
so both tokens are revealed in the same jump with probability
$S \cdot (1/S)^2 = 1/S$, and in that event the pair comes from
$p^1 \otimes p^2$. Otherwise one token is drawn from its marginal and the
other later from its conditional, and the pair comes from $p$. The
sampler draws from the mixture

$$
\left(1 - \tfrac{1}{S}\right) p + \tfrac{1}{S}\\, p^1 \otimes p^2 .
$$

In total variation, half the summed absolute difference of two
probability tables, this mixture lies $\mathrm{TV}(p^1 \otimes p^2, p)/S$
from $p$. The error falls as one over the number of steps and grows with
the dependence between the tokens.

We can predict the one-step error before computing anything. The three
phantom blobs of the product receive
$0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ of the mass, and if
no blobs overlapped this would be the total variation. Cell probabilities
factorize into one-dimensional Gaussian integrals, so the cell below
computes $p$ exactly, with its entropy, the mutual information of the two
tokens, and the error of an exact network's sampler for four step counts.

<a id="discrete-diffusion-parallel-reveals-and-the-independence-error-2" name="discrete-diffusion-parallel-reveals-and-the-independence-error-2"></a>

```python
mix = d2l.GaussianMixture.three_modes()
means, weights = np.float64(mix.means), np.float64(mix.weights)
K, T = 32, 32                 # vocabulary of each token; number of steps
edges = np.linspace(-5, 5, K + 1)
cdf = ndtr((edges - means[:, :, None]) / mix.std)  # (modes, axes, K + 1)
cdf[:, :, 0], cdf[:, :, -1] = 0, 1      # edge cells extend to infinity
cell = np.diff(cdf, axis=2)             # mass of each cell, per mode, axis
table = np.einsum('m,mi,mj->ij', weights, cell[:, 0], cell[:, 1])
p1, p2 = table.sum(1), table.sum(0)     # marginals of the two tokens
product = np.outer(p1, p2)
H = lambda p: -xlogy(p, p).sum()        # entropy in nats
tv = lambda p, q: np.abs(p - q).sum() / 2
mutual = H(p1) + H(p2) - H(table)
print(f'entropy {H(table):.3f} nats, mutual information {mutual:.3f} nats')
for S in (1, 2, 8, 32):
    print(f'{S:>2} steps, exact network: TV {tv(product, table) / S:.3f}')
```

The one-step sampler misplaces $0.314$ of the mass, a little less than
the predicted $0.32$ because neighboring blobs overlap slightly, and
thirty-two steps bring the error down to $0.010$.

#### Confidence-Ordered Reveals <a id="confidence-ordered-reveals" name="confidence-ordered-reveals"></a>

Many practical samplers do not reveal at random. MaskGIT
(Chang et al., 2022) and the diffusion language model LLaDA
(Nie et al., 2025) draw a candidate at every masked position,
keep the candidates that are most probable under their own predicted
distributions, and mask the others again. This *confidence remasking*
chooses which tokens to reveal from the values it has drawn. Is that
better than a random order? The two-token table answers without any
training. For two tokens, confidence remasking draws both from their
marginals, $A \sim p^1$ and $B \sim p^2$, keeps the draw that is more
probable under its own marginal, and redraws the other from its
conditional given the kept one. Its output table is

$$
\begin{aligned}
q(a, b) &= p^1(a)\\, P\big(p^2(B) \leq p^1(a)\big)\\, p(b \mid a) \\
&\quad + p^2(b)\\, P\big(p^1(A) \lt  p^2(b)\big)\\, p(a \mid b),
\end{aligned}
$$

where the first term keeps the draw $a$ of the first token and the second
keeps the draw $b$ of the second. The cell compares this table with those
of one step, two random jumps, and a fixed order (first token from its
marginal, second from its conditional).

<a id="discrete-diffusion-diffusion-language-models-in-practice" name="discrete-diffusion-diffusion-language-models-in-practice"></a>

```python
c2 = table / p1[:, None]                # p(x2 | x1); each row sums to one
c1 = table / p2[None, :]                # p(x1 | x2); each column sums to one
keep1 = p1[:, None] >= p2[None, :]      # the draw of x1 is the likelier one
confidence = ((product * keep1).sum(1)[:, None] * c2
              + (product * ~keep1).sum(0)[None, :] * c1)
centers = (edges[:-1] + edges[1:]) / 2
grid = np.stack(np.meshgrid(centers, centers, indexing='ij'), -1)
mode = ((grid[:, :, None] - means) ** 2).sum(-1).argmin(-1)  # nearest mode
orders = {'one step': product, 'two random jumps': (product + table) / 2,
          'fixed order': p1[:, None] * c2, 'confidence': confidence}
print(f'{"order":>16} {"TV":>6} {"entropy":>8}  mass near the modes')
for name, q in orders.items():
    masses = ' '.join(f'{q[mode == k].sum():.3f}' for k in range(3))
    print(f'{name:>16} {tv(q, table):6.3f} {H(q):8.3f}  {masses}')
```

With exact conditionals, an order fixed before the tokens are drawn, left
to right or random, is exact when it reveals one token per step, as the
fixed order shows. Two random jumps reveal both tokens together half of
the time and halve the one-step error. Surprisingly, confidence
remasking, which also reveals one token per step but chooses its order
from the values it draws, lands farther from $p$ than two random jumps,
at $0.179$ against $0.157$. The formula shows why. A draw from a small
mode has a small marginal probability, so it tends to lose the comparison
and is the one redrawn, from a conditional given the winner that rarely
leads back to the small mode. The sampler seeks modes: the smallest mode
falls from $0.2$ to about $0.07$, and the entropy drops from $4.84$ to
$4.41$ nats. On text, lower entropy often reads as fluency, and with an
imperfect network it can help to reveal the easy positions first. But the
bound does not describe this sampler and cannot detect its bias. It
scores predictions under random masks, which is to say it describes the
random-order sampler.

### Trained Denoisers <a id="trained-denoisers" name="trained-denoisers"></a>

So far every number came from an exact table. We now train networks,
first on the pair, where every error can be attributed, then on images.

#### The Quantized Mixture <a id="the-quantized-mixture" name="the-quantized-mixture"></a>

The network for the pair takes the one-hot encoding of both tokens, with
the mask as a thirty-third value at index $K$, together with the time
$t/T$, and outputs logits over the $32$ clean values at each position. The
schedule is linear with $T = 32$ steps.

<a id="discrete-diffusion-the-quantized-mixture" name="discrete-diffusion-the-quantized-mixture"></a>

```python
class MaskedMLP(nn.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256):
        super().__init__()
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nn.SiLU())

    def forward(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = F.one_hot(z, self.K + 1).float().flatten(1)
        return self.net(torch.cat([h, t[:, None]], 1)).view(-1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return ((x + 5) / 10 * K).floor().long().clamp(0, K - 1)

alpha_bar = 1 - torch.arange(T + 1) / T     # the linear schedule
```

We train it with `d2l.train_regression`
([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)) on fresh draws from the mixture,
512 pairs per batch, each with a uniformly drawn step, with a learning rate
that decays along a cosine over 6,000 updates.

<a id="discrete-diffusion-the-quantized-mixture-2" name="discrete-diffusion-the-quantized-mixture-2"></a>

```python
torch.manual_seed(0)
batch_fn = lambda: (quantize(mix.sample(512)), torch.randint(1, T + 1, (512,)))
loss_fn = lambda model, batch: masked_loss(model, *batch, alpha_bar,
                                           mask_id=K).mean()
_, pair_model, _ = d2l.train_regression(MaskedMLP(K), loss_fn, batch_fn,
                                        6000, cosine=True)
```

With two positions, the expectation in the bound can be computed exactly.
At each step there are three mask patterns with at least one mask. A
pattern with $m$ masks has probability $u^m (1 - u)^{2 - m}$, where
$u = 1 - \bar{\alpha}\_t$, and the 1,024 pairs are weighted by the table.
This average cannot fall below the entropy of the table, the smallest
average negative log-likelihood any model attains
([Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory)). How close can a network come?

Let us work it out for an exact network, writing $X^1$ and $X^2$ for the
two tokens of a pair drawn from the table. The bound scores each token at
the step in which the reverse chain reveals it: the weight $w\_t$ times the
probability $1 - \bar{\alpha}\_t$ that the token is masked at step $t$ is
$\bar{\alpha}\_{t-1} - \bar{\alpha}\_t$, the probability that the reverse
chain reveals it at step $t$. When the tokens are revealed in different
steps, the first is predicted from its marginal and
the second from its conditional given the first; together they cost
$H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, nothing more. Two tokens
revealed in the same step are predicted independently from their
marginals and cost
$H(X^1) + H(X^2)$ instead of $H(X^1, X^2)$, an excess of the mutual
information $I(X^1; X^2)$ ([Section 37.6](34_chapter_mdl-information-theory-05-mutual-information.md#sec_mdl-mutual-information)). Under
the linear schedule each token is revealed at a given step with
probability $1/T$, so both are revealed in the same step with probability
$T \cdot (1/T)^2 = 1/T$, and an exact network attains

$$
H(X^1, X^2) + \frac{I(X^1; X^2)}{T}
$$

(Exercise [Floor of an exact network](#ex_discrete-diffusion-revealed-together) turns this
argument into a proof for every schedule). No network that predicts the
positions independently can go below this floor,
$4.840 + 0.479/32 \approx 4.855$ nats. As $T \to \infty$ no two tokens
are revealed in the same step, and the floor falls to the entropy.

<a id="discrete-diffusion-the-quantized-mixture-3" name="discrete-diffusion-the-quantized-mixture-3"></a>

```python
@torch.inference_mode()
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = torch.cartesian_prod(torch.arange(K), torch.arange(K))
    p, total = torch.tensor(table.flatten(), dtype=torch.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool):
            z, m = torch.where(masked, mask_id, pairs), masked.sum()
            logp = torch.log_softmax(model(z, torch.full((K * K,), t / T)), -1)
            nll = -(logp.gather(-1, pairs[..., None])[..., 0] * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

The bound lies less than two hundredths of a nat above the entropy: the
model has learned the marginal of each token and its conditional given the
other. Almost all of the gap is the floor; the network's own excess over
the floor is of the order of a thousandth of a nat. The floor is not just
looseness of the bound: the thirty-two-step sampler of an exact network
models $(1 - 1/32)\\, p + (1/32)\\, p^1 \otimes p^2$ rather than $p$. The
bound and the sampler agree about what is lost.

Does the trained sampler lose the same? With two tokens its output table
can be summed instead of sampled. Each token is revealed in jump $k$ with
probability $\Delta\_k$ (`pi` in the code), independently of the other.
Tokens revealed together are drawn from the network's two marginals at
that level, and a token revealed later from its
conditional given the first. `conditionals` reads these predictions from a
pair model, and `sampler_table` sums over the jumps; fed the true
marginals and conditionals, it must reproduce the exact network's errors
printed earlier.

<a id="discrete-diffusion-the-quantized-mixture-4" name="discrete-diffusion-the-quantized-mixture-4"></a>

```python
@torch.inference_mode()
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = torch.arange(K), torch.full((K,), K)
    z = torch.cat([torch.tensor([[K, K]]),        # both masked
                   torch.stack([a, m], 1),        # x1 = a revealed
                   torch.stack([m, a], 1)])       # x2 = a revealed
    q = torch.softmax(model(z, torch.full((2 * K + 1,), tau)), -1)
    q = q.double().numpy()                        # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

Given a function `cond` with the signature of `conditionals`, `sampler_table`
sums over all jump combinations to form the exact output distribution of the
$S$-step unmasking sampler, which we compare against the true joint `table` for
both `pair_model` and `exact` across $S \in \\{32, 8, 2, 1\\}$:

<a id="discrete-diffusion-the-quantized-mixture-1" name="discrete-diffusion-the-quantized-mixture-1"></a>

```python
def sampler_table(cond, steps, alpha_bar):
    """Exact output table of `unmask` on a pair; cond(t / T) returns the
    predictions at level t in the order of `conditionals`."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    pi = np.float64([float(alpha_bar[s] - alpha_bar[t])  # P(revealed in jump)
                     for t, s in zip(levels[:-1], levels[1:])])[:, None]
    q1, q2, c2, c1 = map(np.stack, zip(*[cond(t / T) for t in levels[:-1]]))
    before1 = np.cumsum(pi * q1, 0) - pi * q1     # revealed in earlier jumps
    before2 = np.cumsum(pi * q2, 0) - pi * q2
    return (np.einsum('j,ja,jb->ab', pi[:, 0] ** 2, q1, q2)   # same jump
            + np.einsum('ja,jab->ab', pi * before1, c2)       # x1 first
            + np.einsum('jb,jab->ab', pi * before2, c1))      # x2 first

exact = lambda tau: (p1, p2, c2, c1)  # the true marginals and conditionals
print('TV to the table: trained and exact network; TV between the two')
for S in (32, 8, 2, 1):
    q = sampler_table(lambda tau: conditionals(pair_model, tau), S, alpha_bar)
    q_exact = sampler_table(exact, S, alpha_bar)
    print(f'{S:>2} steps: trained {tv(q, table):.3f}, exact '
          f'{tv(q_exact, table):.3f}, between {tv(q, q_exact):.3f}')
```

The exact column reproduces $0.314/S$, and the trained sampler follows
it at every step count. The network's own error, the distance between the
trained and the exact table, is about $0.01$ for every $S$. This error
doubles the distance at thirty-two steps, $0.020$ against $0.010$, and
hardly matters at one or two. More steps cannot remove it; only a better
network can.

The panels below show 2,000 data pairs and 2,000 pairs from each sampler,
drawn with `unmask`, each placed at random inside its cell. The one-step
sampler fills the three phantom blobs, where the column of one mode
crosses the row of another.

<a id="discrete-diffusion-the-quantized-mixture-5" name="discrete-diffusion-the-quantized-mixture-5"></a>

```python
torch.manual_seed(1)
pairs = [quantize(mix.sample(2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K) for S in (32, 1)]
decode = lambda z: (z + torch.rand(len(z), 2)) / K * 10 - 5  # inside cell
d2l.scatter_panels([decode(z) for z in pairs], ['data', '32 steps', '1 step']);
```

#### Images as Binary Tokens <a id="subsec_diffusion-binary-images" name="subsec_diffusion-binary-images"></a>

Two tokens show the mechanism; an image shows it at scale. Masked
diffusion for images works on the discrete codes of a learned tokenizer
(Chang et al., 2022). Binary pixels stand in for such codes
here because they need no tokenizer. Thresholding Fashion-MNIST at half
intensity makes every pixel a token with two values, and a masked pixel
has a third. An image is then a sequence of 784 tokens on a grid, so the
network can be the chapter's U-Net ([Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images)); it
takes the one-hot encoding as three input channels and returns the logits
of the clean pixel as two output channels.
The loss and the sampler are those of the pair, with a linear schedule of
$T = 100$ steps and the mask at index 2.

<a id="discrete-diffusion-images-as-binary-tokens" name="discrete-diffusion-images-as-binary-tokens"></a>

```python
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - torch.arange(T_img + 1, device=X.device) / T_img

class MaskedUNet(nn.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self):
        super().__init__()
        self.unet = d2l.UNet(in_channels=3, out_channels=2)

    def forward(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        x = F.one_hot(z, 3).float().permute(0, 3, 1, 2)
        return self.unet(x, t).permute(0, 2, 3, 1)  # (n, 28, 28, 2)
```

Training takes 6,000 updates on batches of 128 images, with a constant
learning rate and a moving average of the weights with a half-life of
1,000 updates.

<a id="discrete-diffusion-images-as-binary-tokens-2" name="discrete-diffusion-images-as-binary-tokens-2"></a>

```python
torch.manual_seed(2)
def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    return X[i], torch.randint(1, T_img + 1, (128,), device=X.device)

loss_fn = lambda model, batch: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet().to(X.device), loss_fn,
                                  batch_fn, 6000)
```

We estimate the bound on 1,000 held-out images, with one random mask per
image and level, and compare it with the cross-entropy of a model that
treats pixels as independent, using the frequency of white at each
position in the training set.

<a id="discrete-diffusion-images-as-binary-tokens-3" name="discrete-diffusion-images-as-binary-tokens-3"></a>

```python
X_eval = X_test[:1000]
with torch.inference_mode():
    bound = sum(masked_loss(unet, X_eval, torch.full_like(X_eval[:, 0, 0], t),
                            alpha_bar_img, mask_id=2).mean()
                for t in range(1, T_img + 1)) / T_img
white = X.float().mean(0).clamp(1e-6, 1 - 1e-6)  # frequency of white
indep = -torch.where(X_eval == 1, white.log(), (1 - white).log()).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

The bound is about 0.17 bits per pixel, against about 0.70 for
independent pixels: read as code lengths, about 135 bits for a held-out
garment instead of about 550. Independent pixels are a weak yardstick,
admittedly, since almost any model that looks at a pixel's neighbors beats
them by a wide margin. What the run does establish is the size of the
gap: a model of the dependence between pixels saves at least three
quarters of the code length of independent pixels, and the network has
learned enough of that dependence to do so. The fair rival would be a
model of the same size that reveals the pixels one at a time in raster
order. We do not train one here;
[Diffusion and Autoregression](#subsec_diffusion-autoregression) reports how masked diffusion
and left-to-right models compare on text.

The sampler draws 1,000 images in a hundred steps; the grid shows the
first 48.

<a id="discrete-diffusion-images-as-binary-tokens-4" name="discrete-diffusion-images-as-binary-tokens-4"></a>

```python
torch.manual_seed(3)
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2)
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

Most samples are recognizable binary garments, rougher than the
gray-level samples of the earlier sections; about one in five is a
fragment or nearly empty. Six thousand updates leave the U-Net
undertrained, which is acceptable here: the experiment is about the bound
and the number of steps, not about the best garment. Each of the hundred
jumps reveals about eight pixels, drawn from predictions that see every
pixel revealed in earlier jumps. The next grid uses four jumps of about
200 pixels each.

<a id="discrete-diffusion-images-as-binary-tokens-6" name="discrete-diffusion-images-as-binary-tokens-6"></a>

```python
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2)
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

No garment survives. The first jump draws its pixels independently from
predictions for an all-mask image, which know only where garments tend to
be, and every later jump conditions on this noise. What remains is a
garment's outline, more often an average garment's than any particular
one's, filled with texture.

To measure what four steps lose, we count *speckles*, pixels that differ
from all four of their neighbors, in 1,000 images of each kind, and print
each fraction with its standard error over the 1,000 images. A third
batch takes 784 jumps, one pixel per jump on average, to show what a
hundred steps still lose. The chain's hundred levels cannot carry that
many jumps: `unmask` rounds its levels to the chain's, and a jump between
two equal levels reveals nothing. These jumps therefore run on a linear
schedule of 784 levels of their own. Most of their times $k/784$ fall
between the hundred times the network was trained at (the last seven lie
below the smallest), and the number of masked pixels tells it the time in
any case.

<a id="discrete-diffusion-images-as-binary-tokens-7" name="discrete-diffusion-images-as-binary-tokens-7"></a>

```python
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.float().mean((1, 2))

alpha_bar_784 = 1 - torch.arange(785, device=X.device) / 784  # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2)
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std() / len(z) ** 0.5:.5f}')
```

The data have about four speckles per thousand interior pixels, and the
four-step samples about nine times as many: the image counterpart of the
phantom blobs of the one-step pair. The hundred-step samples have about
twice the data's count, and there two causes mix: about eight pixels
still appear per jump, and the network is imperfect after 6,000 updates.
The 784-step row pulls them apart. More jumps shrink the independence
error and leave the network's own error where it was, as on the pair, and
one pixel per jump removes two thirds to three quarters of the
hundred-step excess. Could the draw of the images alone produce that
drop? Both rows come from the same network, so the 1,000 images of each
are the only chance in the comparison. Each count is a mean over
independent images, with a standard error of 0.00016 to 0.0002, and the
difference of two such means has one of about 0.00026; the drop is about
ten times that. Most of what a hundred steps lose is therefore the
independence error, not the network. The rest, which leaves the 784-step
samples with about 1.3 times the data's speckles, still about four
standard errors of a difference above the data, is the network's own
error plus what little independence remains when a pixel seldom shares
its jump with a neighbor; Exercise
[Pairs revealed together](#ex_discrete-diffusion-pairs-revealed)e separates the two.

### Neighbors and Retrospect <a id="neighbors-and-retrospect" name="neighbors-and-retrospect"></a>

This section has treated masked diffusion on its own terms. Its
neighbors in the book are the language models of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) and
[Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer), and its ancestors are the earlier sections of
this chapter.

#### Diffusion and Autoregression <a id="subsec_diffusion-autoregression" name="subsec_diffusion-autoregression"></a>

A reader who has trained the language model of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) will
want to know how it relates to this one. The two-token tables answer, once
we sort samplers by the number of tokens they reveal per step.

Reveal one token per step in a fixed order, left to right, and the
sampler has the form of the language model of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt). Its
conditionals are the network's predictions at inputs with an unmasked
prefix and a masked rest.
On the pair this is the fixed-order row of the table of four orders, at
distance $0.000$ from $p$: with exact conditionals, a chain of one-token
reveals is exact, and its loss is the entropy.

Reveal one token per step in a uniformly random order, and the sampler is
an *order-agnostic autoregressive model* (Uria et al., 2014),
whose loss averages the negative log-likelihoods of all orders.
Hoogeboom et al. (2022) showed that this loss is the
continuous-time bound of [A Weighted Cross-Entropy](#subsec_diffusion-masked-ce) for a network
that ignores the time (Exercise [The order-agnostic bound](#ex_discrete-diffusion-order-agnostic)
derives it with a Beta integral), and Ou et al. (2025) that
ignoring the time loses nothing, since the best prediction for a masked
token depends only on the tokens already revealed. A masked diffusion model is thus trained as a
language model over all orders at once. For an exact network every order
gives the same joint likelihood, the entropy of the data, so its
continuous-time bound is tight. This is the floor of the pair seen from
the orders: as $T \to \infty$ no two tokens are revealed together, and
the excess $I/T$ vanishes.

Reveal several tokens per step, and the sampler incurs the independence
error: on the pair, $S$ jumps draw $1/S$ of the mass from the product of
the marginals, and a $T$-step bound rises by $I/T$. In exchange, $S$ network
evaluations generate $L$ tokens, where a left-to-right model needs $L$.

The two kinds of evaluation are not the same size, though. A left-to-right
model that caches its keys and values ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)) processes
one new token per step. The denoiser has no causal mask, so a revealed
token changes the activations at every position, nothing can be cached,
and each evaluation is a full pass over all $L$ positions. Counted in
token passes the costs are about $L$ against $S L$. Parallel decoding
therefore saves sequential steps, and with them latency, while its total
arithmetic is typically higher. Fast-dLLM (Wu et al., 2026)
recovers part of it by reusing approximate caches across steps, and block
diffusion (Arriola et al., 2025) by decoding block after
block with an exact cache over the finished blocks.

At the far end stands BERT (Devlin et al., 2018), which hides
15% of the tokens of a text and predicts them from both sides; the masked
language model of [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) does the same, masking each
byte with probability 15%. Restricted to this single masking level, the
loss [Eq. 17.9.8](#eq_diffusion-masked-loss) becomes their masked-token
objective, the summed negative log-likelihood of the hidden tokens, up to
BERT's replacement of some masks by random or unchanged tokens. A masked
language model is thus a discrete diffusion model with one step
(Austin et al., 2021), though one that has seen a single
masking level; a sampler starting from the all-mask sequence would show
it inputs far from anything it was trained on.

Between these extremes sit today's diffusion language models, whose
denoiser is a transformer without the causal mask, with an extra
vocabulary entry for $[\textrm{M}]$ and no time input
(Nie et al., 2025). What do they gain? Not likelihood where data are plentiful: with fresh
data throughout, masked diffusion needs a constant factor more compute
than an autoregressive model to reach the same loss
(Nie et al., 2025). When data are scarce and repeated many times,
it can come out ahead (Prabhudesai et al., 2025), which the
authors attribute to the random masks acting as data augmentation. The
case for these models rests on parallel decoding, which writes many tokens
per network evaluation and so needs fewer sequential steps, and on infilling, which conditions on text on
both sides of a gap.

#### Diffusion Models in Retrospect <a id="subsec_diffusion-retrospect" name="subsec_diffusion-retrospect"></a>

Apart from its further reading, the chapter ends here, and with it the
Advanced part, so let us look back once. One idea carried every section:
a network that predicts the clean point from a noisy one, at every noise
level, is a generator, and a sampler turns its predictions into data by
integrating them. For tokens the noisy point became a partly erased
sequence, the prediction a distribution over the erased values and the
integration a sequence of reveals; the bound carried over unchanged.

Each part of that answer has a drawback, and a practitioner meets all of
them. The density arrives as a bound, and the weighting that gives the
best bound is not the one that gives the best samples
([Section 17.6](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-design-space)). A regression replaces the
adversarial game of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans), but sampling calls the network
many times: a thousand for the original DDPM chain, a few tens with a
good solver ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)), and a handful only after
a second training run that distills a student
([Section 17.8](#sec_diffusion-few-step)). A latent space makes large images
affordable but adds a second model, the autoencoder, trained first and
then frozen ([Section 17.7](#sec_diffusion-latent)). And for text, many tokens
per evaluation bring the independence error, and the sampler cannot take
back what it wrote.

Several questions remain open. Few-step students trained along their
teacher's trajectories still trail it. The students that match or pass
their teachers add a critic to distribution matching, and give up the map
from noise to sample ([Section 17.8](#sec_diffusion-few-step)). No single weighting is known to give both the best likelihood
and the best samples. Whether the compute gap between masked diffusion
and autoregression on text persists at the largest scales is being
decided by experiments far larger than any in this book.

### Summary <a id="summary-9" name="summary-9"></a>

Discrete diffusion corrupts categorical tokens via row-stochastic transition matrices $\mathbf{Q}\_t$; under the absorbing kernel, each token survives $t$ steps with probability $\bar\alpha\_t = \prod\_{s \le t}(1 - \beta\_s)$ and is otherwise replaced by $[\textrm{M}]$. Its variational bound on the negative log-likelihood simplifies to a weighted sum of masked-token cross-entropies with weight $w\_t = (\bar\alpha\_{t-1} - \bar\alpha\_t)/(1 - \bar\alpha\_t)$ ($1/t$ under a linear schedule) and continuous-time limit $\int\_0^1 \frac{1}{u}\\, \mathbb{E}\_u[\ell]\\, du$, where independent masking renders the optimal clean-token distribution at a masked position time-agnostic. Because the reverse model factorizes across positions within each step, unmasking multiple tokens simultaneously incurs an independence error: on a two-token distribution $p$, $S$ equal linear jumps sample from $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ with total variation error proportional to $1/S$, and the $T$-step bound floor exceeds the entropy $H(X^1, X^2)$ by $I(X^1; X^2)/T$. Viewed across unmasking schedules, masked diffusion connects classical sequence models: revealing one token per step left to right recovers autoregressive modeling ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)), revealing one token per step in a random order recovers order-agnostic autoregression, and training at a single masking rate $u = 0.15$ recovers BERT ([Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer)).

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_discrete-diffusion-uniform-kernel" name="ex_discrete-diffusion-uniform-kernel"></a>**The uniform kernel.** Let the forward chain use the uniform kernel
   $\mathbf{Q}\_t = (1 - \beta\_t)\\, \mathbf{I} + \beta\_t\\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
   with $\beta\_t \gt  0$ at every step.
    1. Show that
       $\bar{\mathbf{Q}}\_t = \bar{\alpha}\_t\\, \mathbf{I} + (1 - \bar{\alpha}\_t)\\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
       and that $\mathbf{x}\_t = \mathbf{x}\_0$ with probability
       $\bar{\alpha}\_t + (1 - \bar{\alpha}\_t)/K$. A token that shows a
       value at step $t$ may therefore have been resampled. Which question
       about every position does a network have to answer under this
       kernel but not under the absorbing kernel?
    1. Derive the posterior
       $q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t, \mathbf{x}\_0)$ from
       [Eq. 17.9.3](#eq_diffusion-discrete-posterior), treating the cases
       $\mathbf{x}\_t = \mathbf{x}\_0$ and $\mathbf{x}\_t \neq \mathbf{x}\_0$
       separately. Show that for $t \geq 2$ every one of the $K$ values
       has positive probability, unlike under the two-point
       posterior [Eq. 17.9.7](#eq_diffusion-masked-posterior).
    1. The divergence terms of the bound compare this posterior with the
       reverse model at every position. Why are they more expensive to
       evaluate than the summand of [Eq. 17.9.8](#eq_diffusion-masked-loss)?

1. <a id="ex_discrete-diffusion-pairs-revealed" name="ex_discrete-diffusion-pairs-revealed"></a>[code] **Pairs revealed together.** Let the sampler use the levels
   $T = t\_0 \gt  t\_1 \gt  \cdots \gt  t\_S = 0$ under a schedule with
   $\bar{\alpha}\_0 = 1$ and $\bar{\alpha}\_T = 0$, and write
   $\Delta\_k = \bar{\alpha}\_{t\_{k+1}} - \bar{\alpha}\_{t\_k}$ for the
   increase of $\bar{\alpha}$ in jump $k$, where $k = 0, \ldots, S - 1$.
    1. In the coarser chain on the levels $t\_k$, a token is
       revealed in jump $k$ with probability $\Delta\_k$, independently of
       the other positions. Show that two tokens are revealed in the same
       jump with probability $\rho = \sum\_k \Delta\_k^2$, and that, among
       all $S$ increments that sum to one, equal increments
       $\Delta\_k = 1/S$ minimize $\rho$.
    1. Show that with an exact network the sampler draws the two tokens
       of the quantized mixture from
       $(1 - \rho)\\, p + \rho\\, p^1 \otimes p^2$.
    1. For a sequence of $L$ tokens and equal increments, compute the
       expected number of pairs of tokens revealed in the same jump. How
       many steps keep it below one for $L = 1024$? Why does this count
       overstate the error of the sampler on text?
    1. A jump that reveals no token leaves the input of the next jump
       unchanged. A sampler whose network ignores the time, as the exact
       network does by Exercise [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)a,
       can therefore draw the reveal decisions first and evaluate the
       network only in the jumps that reveal at least one token. Show that
       with $S$ equal jumps under the linear schedule the expected number
       of evaluations is $S\\, (1 - (1 - 1/S)^L)$ for $L$ tokens. Evaluate
       it for the pair with $S = 32$, for the binary images with $S = 100$
       and $S = 784$, and for $L = S = 1024$.
    1. The 784-step samples of [Images as Binary Tokens](#subsec_diffusion-binary-images)
       keep a quarter to a third of the hundred-step excess of speckles.
       Show that with $S$ equal jumps an interior pixel shares its jump
       with at least one of its four neighbors with probability
       $1 - (1 - 1/S)^4$, and evaluate it for $S = 4$, $100$ and $784$.
       Then train `unet` for twice as many updates and count the speckles
       at 100 and at 784 jumps again. Which count falls, and what does that
       say about the share of the remaining excess that is the network's?

1. <a id="ex_discrete-diffusion-two-forms" name="ex_discrete-diffusion-two-forms"></a>**Two reverse parameterizations.** ● The reverse model
   [Eq. 17.9.6](#eq_diffusion-x0-parameterization) averages the posterior over
   the network's prediction. Austin et al. (2021) instead
   set

   $$p\_{\boldsymbol{\theta}}(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t) \propto \sum\_{\hat{\mathbf{x}}\_0} q(\mathbf{x}\_{t-1}, \mathbf{x}\_t \mid \hat{\mathbf{x}}\_0)\\, \tilde{p}\_{\boldsymbol{\theta}}(\hat{\mathbf{x}}\_0 \mid \mathbf{x}\_t)$$

   for a network output $\tilde{p}\_{\boldsymbol{\theta}}$, which
   reweights each candidate by $q(\mathbf{x}\_t \mid \hat{\mathbf{x}}\_0)$.
   For most kernels the two forms differ.
   Let $q(\mathbf{x}\_0 \mid \mathbf{x}\_t)$ and
   $q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)$ denote the conditionals of the
   forward process started from the data.
    1. Take a single token. Show that if the prediction in
       [Eq. 17.9.6](#eq_diffusion-x0-parameterization) equals
       $q(\mathbf{x}\_0 \mid \mathbf{x}\_t)$, the reverse model is the true
       reverse transition $q(\mathbf{x}\_{t-1} \mid \mathbf{x}\_t)$, for
       every kernel.
    1. Show that under the absorbing kernel the weight
       $q(\mathbf{x}\_t \mid \hat{\mathbf{x}}\_0)$ is the same for every
       candidate at a masked position, so that the two forms agree.

1. <a id="ex_discrete-diffusion-time-agnostic" name="ex_discrete-diffusion-time-agnostic"></a>[code] **Time-agnostic predictions.** ● This section argued that under
   the absorbing kernel the best prediction at a masked position does not
   depend on $t$ (Ou et al., 2025).
    1. Write the argument as a short proof. Which property of the
       absorbing forward process does it use? Does the same hold for the
       uniform kernel?
    1. The masked language model of [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) masks each
       token independently with probability 15%. By (a), its exact
       predictions are those that the sampler needs at mask patterns of
       that density. For sequences of $L = 512$ tokens, find the range of
       masked fractions that such a model sees in training, say within
       three standard deviations of 15%. What fraction of the steps of a run from the all-mask sequence,
       with $S = 512$ equally spaced levels under the linear schedule, shows
       the network a masked fraction in this range?
    1. `MaskedMLP` receives the time as an input. Fix the pattern in which
       the first token is masked and the second is observed, and compute
       the predictions of `pair_model` for all 32 values of the second
       token at $t \in \\{1, 16, 31\\}$, that is, at time inputs $t/32$. Then
       compute two kinds of Kullback–Leibler divergence, each averaged over
       the marginal of the second token: that of the predictions at
       $t = 16$ and at $t = 31$ from those at $t = 1$, and that of the
       predictions at each $t$ from the exact conditionals of `table`
       (clamp probabilities at $10^{-12}$). What do the sizes of the two
       kinds say about the use that the trained network makes of its time
       input?

1. <a id="ex_discrete-diffusion-revealed-together" name="ex_discrete-diffusion-revealed-together"></a>[code] **Floor of an exact network.** ● Let a schedule with
   $\bar{\alpha}\_0 = 1$ and $\bar{\alpha}\_T = 0$ have the increments
   $\Delta\_t = \bar{\alpha}\_{t-1} - \bar{\alpha}\_t$, and consider the two
   tokens of the quantized mixture.
    1. Show that the bound [Eq. 17.9.8](#eq_diffusion-masked-loss) of an exact
       network, averaged over the true table, is

       $$H(X^1, X^2) + I(X^1; X^2) \sum\_{t=1}^{T} \Delta\_t^2.$$

       Write the term of step $t$ with the three mask patterns and their
       probabilities; a telescoping sum of $(1 - \bar{\alpha}\_t)^2$
       evaluates the sum over $t$. Check that the linear schedule gives
       $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Evaluate the sum for the schedule $\bar{\alpha}\_t = 1 - (t/T)^2$ in
       closed form and at $T = 32$, and compare the floor with that of the
       linear schedule. Why does the choice of schedule cease to matter as
       $T \to \infty$?
    1. Write a function with the call signature of `MaskedMLP` that
       returns the logarithms of the exact conditionals computed from
       `table`, and of the marginals where both tokens are masked (clamp
       probabilities at $10^{-12}$). Pass it to `exact_bound` with each of
       the two schedules as `alpha_bar`.
    1. Train `MaskedMLP` with `masked_loss` under the schedule of (b),
       with the settings used for `pair_model`, and compare its exact bound
       with its floor and with the exact bound of `pair_model`.

1. <a id="ex_discrete-diffusion-order-agnostic" name="ex_discrete-diffusion-order-agnostic"></a>**The order-agnostic bound.** ● Let a network ignore the time, as the
   exact network does by Exercise
   [Time-agnostic predictions](#ex_discrete-diffusion-time-agnostic)a, and write
   $\ell(i, U) = -\log p\_{\boldsymbol{\theta}}(\mathbf{x}\_0^i \mid \mathbf{x}\_0^U)$
   for its loss at position $i$ when exactly the positions in the set $U$
   are unmasked. The continuous-time limit of the bound in
   [A Weighted Cross-Entropy](#subsec_diffusion-masked-ce), written as an integral over the
   masking probability $u$, is then a weighted sum of the losses
   $\ell(i, U)$ over $i \notin U$.
   Hoogeboom et al. (2022) and
   Ou et al. (2025) show that it equals the expected negative log-likelihood of an order-agnostic
   autoregressive model (Uria et al., 2014),

   $$\mathbb{E}\_{\sigma} \Big[ \sum\_{k=1}^{L} -\log p\_{\boldsymbol{\theta}}\big(\mathbf{x}\_0^{\sigma(k)} \mid \mathbf{x}\_0^{\sigma(1)}, \ldots, \mathbf{x}\_0^{\sigma(k-1)}\big) \Big],$$

   where $\sigma$ is a uniformly random permutation of the $L$ positions.
    1. Find the weight of $\ell(i, U)$ in the integral when
       $|U| = L - m$. The Beta integral
       $\int\_0^1 u^{m-1} (1 - u)^{L-m}\\, du = (m-1)!\\, (L-m)! / L!$
       evaluates it.
    1. Find the probability that a random order reveals the positions of
       $U$ first and position $i$ next, and conclude that the two
       expressions agree.
    1. Every order gives the same value for an exact network. Which value
       is it? Compare with Exercise
       [Floor of an exact network](#ex_discrete-diffusion-revealed-together)a as
       $T \to \infty$.
    1. Use Jensen's inequality to show that the expression also bounds the
       negative log-likelihood of the model that draws an order uniformly
       at random and then samples the tokens in that order.

1. <a id="ex_discrete-diffusion-language-model" name="ex_discrete-diffusion-language-model"></a>[extended] **A masked diffusion language model.** ●●
   Prabhudesai et al. (2025) report that masked diffusion
   models make better use of repeated data than autoregressive models.
   This problem repeats the data on purpose. Use the character-level
   windows `d2l.TimeMachine(batch_size=64, num_steps=128,
   tokenization='char', num_train=100000, num_val=3000)` of
   [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence), whose 100,000 training windows start at
   the first 100,000 positions of *The Time Machine*; 2,000 updates on
   minibatches of 64 windows of 128 characters then pass over these
   positions about 160 times.
    1. Train the `GPT` of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) on these windows for 2,000
       updates with its recipe, `LMOptimizer`, and record its training and
       validation losses every 200 updates. At which update does the
       validation loss reach its minimum, and what do the two losses do
       after it?
    1. Build the denoiser as a subclass of `d2l.GPT` with `vocab_size + 1`
       tokens, the last one the mask, and a forward pass that accepts the
       time and ignores it, as this section's argument allows. (Hint: to
       drop the causal mask, override the nested class `CausalAttention`
       and call the framework's fused attention without the mask.) Train
       it with `masked_loss` and the linear `alpha_bar` of $T = 128$ steps
       for 2,000 updates.
    1. Every 200 updates, estimate its bound in bits per character on the
       validation windows, with several masks per window. Plot it next to
       the validation loss of `GPT` in bits per character. Compare the
       best value of each curve and the update at which it is reached.
       Expect the denoiser's bound to stay well above the loss of `GPT`
       at every update before `GPT` begins to overfit: the gap is the
       cost that the scaling studies measure, not a bug.
    1. Continue training the denoiser to 8,000 updates if its bound still
       falls at update 2,000. Which model begins to overfit later? How
       does training on randomly masked windows change what the denoiser
       can memorize from a window it has seen many times?
    1. Sample windows with $S \in \\{128, 32, 8\\}$ steps and compare them
       with samples of `GPT`. Where do the few-step samples fail? Relate
       the failures to Exercise
       [Pairs revealed together](#ex_discrete-diffusion-pairs-revealed)c.

[Discussions](https://d2l.discourse.group/t/36825)

## Further Reading <a id="sec_diffusion-further-reading" name="sec_diffusion-further-reading"></a>

This section collects monographs, tutorials, reference implementations, and primary literature extending the methods developed in this chapter.

### Monographs, Courses and Code <a id="monographs-courses-and-code" name="monographs-courses-and-code"></a>

- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) (Lai et al., 2025) derives diffusion models along the variational, score-based, and flow-based routes and shows where they meet.
- The [notes, lectures, and labs](https://diffusion.csail.mit.edu/) of MIT's course 6.S184 (Holderrieth & Erives, 2025) cover flow matching, latent diffusion transformers, and discrete diffusion.
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) (Gao et al., 2024) illustrates with interactive figures that DDIM and the Euler flow-matching sampler are equivalent under a schedule rescaling.
- The [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) (Lipman et al., 2024) and its [library](https://github.com/facebookresearch/flow_matching) provide full proofs and reference code for [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths).
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) (Nakkiran et al., 2025) derives deterministic and stochastic samplers ([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration) and [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)) from elementary probability without stochastic calculus.
- Sander Dieleman's [blog](https://sander.ai/) examines frequency-space denoising (Dieleman, 2024), latent representations (Dieleman, 2025), flow maps (Dieleman, 2026), and continuous versus discrete diffusion for language (Dieleman, 2026b).
- Reference implementations include the [official DDPM repository](https://github.com/hojonathanho/diffusion) (Ho, 2020), the [Score SDE repository](https://github.com/yang-song/score_sde_pytorch) (Song, 2021), and the [MDLM repository](https://github.com/kuleshov-group/mdlm) (Sahoo et al., 2024).
- The [*Deep Generative Models* course](https://kuleshov-group.github.io/dgm-website/) (Kuleshov, 2023), Yang Song's [score-based tutorial](https://yang-song.net/blog/2021/score/) (Song, 2021), Lilian Weng's [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) (Weng, 2021), and Luo (2022) provide accessible reviews of score matching and variational diffusion.

Five primary papers are particularly foundational: Karras et al. (2022) (EDM) disentangle the sampler, preconditioning, and noise schedule; Esser et al. (2024) (Stable Diffusion 3) combine rectified flow with multimodal diffusion transformers; Lu et al. (2025) (DPM-Solver++) analyze high-order solvers under guidance; Lu & Song (2025) (sCM) stabilize continuous-time consistency models at scale; and Sahoo et al. (2024) (MDLM) give a clean formulation of masked discrete diffusion. Neighboring topics appear in [Further Reading](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan-further-reading) (adversarial and distribution-matching distillation, FID evaluation) and [Further Reading](35_chapter_mdl-dynamics-08-further-reading.md#sec_mdl-dynamics-further-reading) (exponential integrators, score-error bounds, and Schrödinger bridges).

### Energy-Based Models and Score Matching <a id="energy-based-models-and-score-matching" name="energy-based-models-and-score-matching"></a>

**Training energy-based models.** Song & Kingma (2021) survey maximum-likelihood training for unnormalized densities. Contrastive divergence initializes short MCMC chains at the data (Hinton, 2002), which prevents mixing across separated modes ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)), whereas persistent contrastive divergence maintains chain states across parameter updates (Tieleman, 2008; Du & Mordatch, 2019).

**Noise-contrastive estimation.** Rather than eliminating the normalizer by differentiation, Gutmann & Hyvarinen (2012) treat it as a learnable parameter and train the model via logistic regression against a known noise distribution.

**Limits of score matching.** The blindness of the Fisher divergence to mode weights across low-density valleys ([Section 17.1](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-denoising)) is analyzed by Wenliang & Kanagawa (2020), and Koehler et al. (2022) bound the statistical efficiency of score matching via isoperimetric constants.

**Noise-ladder heuristics.** Song & Ermon (2020) gave four practical rules for geometric noise ladders ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)): setting the maximum noise scale to the maximum pairwise training distance, choosing adjacent levels close enough that high-probability shells overlap (Exercise [Ladder spacing in high dimensions](23_chapter_diffusion-models-01-denoising-and-the-score.md#ex_gaussian-paths-ladder-spacing) of [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)), tuning the Langevin step size, and applying an exponential moving average to the weights.

**Empirical Bayes.** Tweedie's formula originated in empirical Bayes estimation (Robbins, 1956), and Efron (2011) popularized its use for correcting selection bias in high-dimensional estimation.

### Image Networks and Guidance <a id="image-networks-and-guidance" name="image-networks-and-guidance"></a>

**U-Net architectures at scale.** Dhariwal & Nichol (2021) (ADM) augmented the DDPM U-Net with multi-resolution attention, residual resampling, and adaptive group normalization. Karras et al. (2024) (EDM2) redesigned the U-Net to preserve activation and weight magnitudes and introduced post-hoc EMA reconstruction from periodic checkpoints.

**Guidance without saturation.** Large guidance scales can saturate pixel intensities (Exercise [Thresholding the predicted image](23_chapter_diffusion-models-02-sampling-by-integration.md#ex_image-diffusion-thresholding) of [Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images)). Sadat et al. (2025) decompose the guidance update into components parallel and orthogonal to the conditional prediction, damping the parallel component to prevent saturation.

**Spatial conditioning.** ControlNet (Zhang et al., 2023) conditions a pretrained text-to-image model on spatial maps (edges, depth, pose) using a trainable copy of the encoder connected via zero-initialized layers.

### Evaluation, Memorization and Generalization <a id="evaluation-memorization-and-generalization" name="evaluation-memorization-and-generalization"></a>

**Prompt alignment.** Because Fréchet distance measures distributional similarity rather than prompt adherence, CLIPScore (Hessel et al., 2021) measures image-caption similarity in a joint embedding, while GenEval (Ghosh et al., 2023) verifies object counts, positions, and attributes with an object detector.

**Memorization.** Carlini et al. (2023) extract near-duplicates of training images from large text-to-image models, and Biroli et al. (2024) identify distinct dynamical regimes in the reverse process corresponding to class commitment (speciation) and training-point memorization (collapse).

**Generalization of denoisers.** Although the exact empirical minimizer of the denoising objective memorizes a finite training set, Bertrand et al. (2025) show that target noise alone does not explain generalization. Denoisers trained on disjoint subsets learn nearly identical score fields (Kadkhodaie et al., 2024), largely governed by convolutional locality and equivariance (Kamb & Ganguli, 2025); see Massias & Bertrand (2026) for a survey.

### Samplers, Editing and Inverse Problems <a id="samplers-editing-and-inverse-problems" name="samplers-editing-and-inverse-problems"></a>

**Solvers for guided sampling.** Large guidance scales destabilize high-order noise-prediction solvers (Exercise [A second-order sampler in log-SNR](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#ex_samplers-dpm-solver) of [Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)). DPM-Solver++ (Lu et al., 2025) instead parameterizes multistep updates in terms of the clean-image estimate, and UniPC (Zhao et al., 2023) adds a zero-overhead corrector step.

**Stochasticity in ODE solvers.** Karras et al. (2022) inject a small amount of noise before each Heun step, while Restart sampling (Xu et al., 2023) alternates deterministic ODE integration with larger forward-noise jumps to contract accumulated discretization error.

**Exact inversion.** Because DDIM inversion ([Section 17.5](23_chapter_diffusion-models-03-samplers-inversion-and-editing.md#sec_diffusion-samplers)) accumulates discretization error under classifier-free guidance, null-text inversion (Mokady et al., 2023) optimizes the unconditional embedding around an unguided trajectory, while EDICT (Wallace et al., 2023) uses coupled affine transformations for exact invertibility.

**Inverse problems without retraining.** For linear inverse problems such as deblurring or super-resolution, Diffusion Posterior Sampling (DPS) (Chung et al., 2023) approximates the measurement likelihood gradient at the posterior mean $\hat{\mathbf{x}}\_0(\mathbf{x}\_t)$, and DDRM (Kawar et al., 2022) operates in the spectral domain of the measurement operator.

### Schedules, Weighting and Likelihood <a id="schedules-weighting-and-likelihood" name="schedules-weighting-and-likelihood"></a>

**Learned reverse variances.** Alongside the cosine schedule ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths)), Nichol & Dhariwal (2021) parameterize the reverse variance as a learned interpolation between $\tilde\beta\_k$ and $\beta\_k$ trained on the variational bound.

**Min-SNR weighting.** Hang et al. (2023) weight the clean-image squared error by $\min(\mathrm{SNR}\_t, \gamma)$ (equivalently weighting the noise error by $\min(1, \gamma e^{-\lambda})$), preventing low-noise steps from dominating gradient updates.

**Likelihood optimization.** Variational diffusion models (VDM) (Kingma et al., 2021) optimize the noise schedule to minimize the variance of the ELBO estimator; Song et al. (2021) derive the likelihood-weighting schedule for continuous-time score matching; and Zheng et al. (2023) improve exact likelihood training and evaluation for the probability-flow ODE.

### Latents, Text and Video <a id="latents-text-and-video" name="latents-text-and-video"></a>

**Text conditioning.** Large text-to-image models condition on frozen CLIP (Radford, 2021) or T5 (Raffel, 2020) text encoders via cross-attention ([Section 17.7](#sec_diffusion-latent)) or joint image-text self-attention (Esser et al., 2024); Saharia (2022) showed that scaling the text encoder improves prompt alignment more than scaling the U-Net.

**Representation alignment and autoencoders.** REPA (Yu et al., 2025) accelerates latent DiT training by aligning intermediate hidden states with a pretrained vision encoder. Deep Compression Autoencoders (DC-AE) (Chen et al., 2025) increase spatial downsampling beyond $8\times$, while representation autoencoders (Zheng et al., 2026) pair a frozen semantic encoder (such as DINO) with a learned decoder.

**Video generation.** Video diffusion models apply 3D spatiotemporal autoencoders and factorized or joint attention over space and time (Ho et al., 2022; Blattmann et al., 2023; Polyak et al., 2024).

### Few-Step Generation <a id="few-step-generation" name="few-step-generation"></a>

**Progressive and guidance distillation.** Progressive distillation (Salimans & Ho, 2022) iteratively halves the step count of a teacher and introduced $\mathbf{v}$-prediction for numerical stability at low SNR. Meng et al. (2023) distill classifier-free guidance into a single pass conditioned on the guidance scale $\gamma$.

**Consistency and flow maps at scale.** Improved consistency training (iCT) (Song & Dhariwal, 2024) removes the teacher in discrete time, while sCM (Lu & Song, 2025) stabilizes continuous-time consistency training at ImageNet scale using trigonometric paths and tangent normalization. Improved MeanFlow (Geng et al., 2026) regresses directly onto instantaneous velocities, and Boffi et al. (2025) analyze self-distillation across Eulerian, Lagrangian, and compositional flow-map identities.

### Discrete Diffusion <a id="discrete-diffusion-3" name="discrete-diffusion-3"></a>

**Alternative kernels and remasking.** Discrete flow matching (Gat et al., 2024) formulates discrete generation via probability paths on the simplex. Uniform corruption kernels allow tokens to be revised at any step, and Sahoo et al. (2025) connect uniform discrete diffusion to thresholded Gaussian diffusion. ReMDM (Wang et al., 2025) introduces remasking into absorbing diffusion, and Kim et al. (2025) demonstrate the strong effect of confidence-ordered unmasking on reasoning tasks such as Sudoku.

**Diffusion language models.** LLaDA (Nie et al., 2025) trains an 8B masked diffusion language model from scratch, while Dream (Ye et al., 2025) initializes from an autoregressive checkpoint. Block diffusion (Arriola et al., 2025) combines autoregressive generation across blocks with parallel diffusion within blocks, and Fast-dLLM (Wu et al., 2026) adds KV-cache reuse ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)). Zheng et al. (2025) caution that 32-bit Gumbel-max sampling artificially lowers the sampling temperature, which makes reported generative perplexity look better than it is, at the cost of sample entropy.

### Post-Training and Applications Beyond Vision and Text <a id="post-training-and-applications-beyond-vision-and-text" name="post-training-and-applications-beyond-vision-and-text"></a>

**Reinforcement learning and preference optimization.** DDPO (Black et al., 2024) and Flow-GRPO (Liu et al., 2025) apply policy-gradient updates ([Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences)) to the stochastic reverse transitions of diffusion and flow models. Diffusion-DPO (Wallace et al., 2024) adapts direct preference optimization by substituting the diffusion ELBO for the intractable model log-likelihood.

**Audio, robotics and proteins.** DiffWave (Kong et al., 2021) applies diffusion to raw audio waveforms. Diffusion policies (Chi et al., 2023) model multimodal robot action trajectories conditioned on visual observations, avoiding the mode-averaging failure of direct MSE policy regression. Multimodal protein models (Campbell et al., 2024) jointly diffuse continuous 3D atomic coordinates and discrete amino-acid sequences.

[Discussions](https://d2l.discourse.group/t/36894)
