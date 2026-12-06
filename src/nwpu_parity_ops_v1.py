
import math
import torch
import torch.nn.functional as F


SCALE = 4
KERNEL_SIZE = 21
KERNEL_RADIUS = 10


# ==================================================================================================
# GAUSSIAN KERNELS
# ==================================================================================================

def covariance_isotropic(
    sigma,
    dtype=torch.float32,
    device="cpu",
):
    """
    sigma = HR Gaussian standard deviation.
    covariance = sigma^2 I
    """

    s = torch.as_tensor(
        sigma,
        dtype=dtype,
        device=device,
    )

    if s.ndim == 0:
        s = s[None]

    cov = torch.zeros(
        s.shape[0],
        2,
        2,
        dtype=dtype,
        device=device,
    )

    v = s.square()

    cov[:, 0, 0] = v
    cov[:, 1, 1] = v

    return cov


def covariance_anisotropic(
    lambda1,
    lambda2,
    theta,
    dtype=torch.float32,
    device="cpu",
):
    """
    lambda1/lambda2 = covariance eigenvalues, NOT standard deviations.
    theta in radians.
    """

    l1 = torch.as_tensor(
        lambda1,
        dtype=dtype,
        device=device,
    )

    l2 = torch.as_tensor(
        lambda2,
        dtype=dtype,
        device=device,
    )

    th = torch.as_tensor(
        theta,
        dtype=dtype,
        device=device,
    )

    if l1.ndim == 0:
        l1 = l1[None]

    if l2.ndim == 0:
        l2 = l2[None]

    if th.ndim == 0:
        th = th[None]

    c = torch.cos(th)
    s = torch.sin(th)

    cov = torch.empty(
        l1.shape[0],
        2,
        2,
        dtype=dtype,
        device=device,
    )

    cov[:, 0, 0] = l1 * c.square() + l2 * s.square()
    cov[:, 1, 1] = l1 * s.square() + l2 * c.square()

    off = (l1 - l2) * c * s

    cov[:, 0, 1] = off
    cov[:, 1, 0] = off

    return cov


def gaussian_kernel21(
    covariance
):
    """
    covariance: [B,2,2] or [2,2]
    return    : [B,1,21,21]
    """

    cov = covariance

    if cov.ndim == 2:
        cov = cov.unsqueeze(0)

    if (
        cov.ndim != 3
        or
        tuple(cov.shape[-2:]) != (2,2)
    ):
        raise ValueError(
            f"Expected [B,2,2], got {tuple(cov.shape)}"
        )

    eig = torch.linalg.eigvalsh(
        cov
    )

    if torch.any(eig <= 0):
        raise ValueError(
            "Covariance must be positive definite."
        )

    coords = torch.arange(
        -KERNEL_RADIUS,
        KERNEL_RADIUS + 1,
        dtype=cov.dtype,
        device=cov.device,
    )

    yy, xx = torch.meshgrid(
        coords,
        coords,
        indexing="ij",
    )

    p = torch.stack(
        [
            xx.reshape(-1),
            yy.reshape(-1),
        ],
        dim=1,
    )

    inv = torch.linalg.inv(
        cov
    )

    q = torch.einsum(
        "ni,bij,nj->bn",
        p,
        inv,
        p,
    )

    k = torch.exp(
        -0.5 * q
    )

    k = k / k.sum(
        dim=1,
        keepdim=True,
    )

    return k.reshape(
        cov.shape[0],
        1,
        KERNEL_SIZE,
        KERNEL_SIZE,
    )


def blur_rgb(
    x,
    kernels,
    padding_mode,
):
    """
    x       : [B,3,H,W]
    kernels : [B,1,21,21]

    padding_mode:
      replicate
      reflect
    """

    if padding_mode not in {
        "replicate",
        "reflect",
    }:
        raise ValueError(
            padding_mode
        )

    if (
        x.ndim != 4
        or
        x.shape[1] != 3
    ):
        raise ValueError(
            f"Expected RGB BCHW, got {tuple(x.shape)}"
        )

    b, c, h, w = x.shape

    if kernels.shape != (
        b,
        1,
        KERNEL_SIZE,
        KERNEL_SIZE,
    ):
        raise ValueError(
            f"Unexpected kernel shape {tuple(kernels.shape)}"
        )

    padded = F.pad(
        x,
        (
            KERNEL_RADIUS,
            KERNEL_RADIUS,
            KERNEL_RADIUS,
            KERNEL_RADIUS,
        ),
        mode=padding_mode,
    )

    flat = padded.reshape(
        1,
        b * c,
        h + 2 * KERNEL_RADIUS,
        w + 2 * KERNEL_RADIUS,
    )

    weights = kernels.repeat_interleave(
        c,
        dim=0,
    )

    out = F.conv2d(
        flat,
        weights,
        groups=b * c,
    )

    return out.reshape(
        b,
        c,
        h,
        w,
    )


# ==================================================================================================
# MATLAB-LIKE BICUBIC RESIZE
#
# Cubic kernel a=-0.5 with antialiasing for downsampling.
# Symmetric boundary extension including edge samples.
#
# This is an explicit independent-reproduction implementation.
# ==================================================================================================

def _cubic(x):

    absx = torch.abs(x)
    absx2 = absx.square()
    absx3 = absx2 * absx

    f1 = (
        1.5 * absx3
        -
        2.5 * absx2
        +
        1.0
    ) * (
        absx <= 1
    )

    f2 = (
        -0.5 * absx3
        +
        2.5 * absx2
        -
        4.0 * absx
        +
        2.0
    ) * (
        (absx > 1)
        &
        (absx <= 2)
    )

    return f1 + f2


def _symmetric_map_indices(
    idx0,
    n,
):
    """
    Symmetric extension with duplicated boundary samples:
      ... 2 1 0 | 0 1 2 ... N-1 | N-1 N-2 ...
    """

    period = 2 * int(n)

    m = torch.remainder(
        idx0,
        period,
    )

    return torch.where(
        m < n,
        m,
        period - 1 - m,
    ).long()


def _weights_indices(
    in_length,
    out_length,
    scale,
    dtype,
    device,
):
    kernel_width = 4.0

    if scale < 1.0:
        kernel_width = (
            kernel_width
            /
            scale
        )

    x = torch.arange(
        1,
        out_length + 1,
        dtype=dtype,
        device=device,
    )

    u = (
        x / scale
        +
        0.5 * (
            1.0
            -
            1.0 / scale
        )
    )

    left = torch.floor(
        u - kernel_width / 2.0
    )

    p = int(
        math.ceil(
            kernel_width
        )
    ) + 2

    indices_1based = (
        left[:, None]
        +
        torch.arange(
            p,
            dtype=dtype,
            device=device,
        )[None, :]
    )

    distance = (
        u[:, None]
        -
        indices_1based
    )

    if scale < 1.0:

        weights = (
            scale
            *
            _cubic(
                distance * scale
            )
        )

    else:

        weights = _cubic(
            distance
        )

    weights = weights / weights.sum(
        dim=1,
        keepdim=True,
    )

    # Remove all-zero boundary columns exactly as common MATLAB-like SR resize implementations do.
    nonzero_cols = (
        weights.abs().sum(
            dim=0
        )
        >
        1e-14
    )

    weights = weights[
        :,
        nonzero_cols
    ]

    indices_1based = indices_1based[
        :,
        nonzero_cols
    ]

    idx0 = (
        indices_1based.long()
        -
        1
    )

    mapped = _symmetric_map_indices(
        idx0,
        in_length,
    )

    return (
        weights,
        mapped,
    )


def resize_bicubic_matlab(
    x,
    scale,
):
    """
    NCHW tensor.
    """

    if x.ndim != 4:
        raise ValueError(
            "Expected NCHW tensor."
        )

    b, c, h, w = x.shape

    out_h = int(
        math.ceil(
            h * scale
        )
    )

    out_w = int(
        math.ceil(
            w * scale
        )
    )

    wh, ih = _weights_indices(
        h,
        out_h,
        scale,
        x.dtype,
        x.device,
    )

    ww, iw = _weights_indices(
        w,
        out_w,
        scale,
        x.dtype,
        x.device,
    )

    # Height gather:
    # [B,C,H,W] -> [B,C,outH,P,W]
    selected_h = x[
        :,
        :,
        ih,
        :
    ]

    tmp = (
        selected_h
        *
        wh[
            None,
            None,
            :,
            :,
            None
        ]
    ).sum(
        dim=3
    )

    # Width gather:
    # [B,C,outH,W] -> [B,C,outH,outW,P]
    selected_w = tmp[
        :,
        :,
        :,
        iw
    ]

    out = (
        selected_w
        *
        ww[
            None,
            None,
            None,
            :,
            :
        ]
    ).sum(
        dim=-1
    )

    return out


def resize_bicubic_torch_aa(
    x,
    scale,
):
    return F.interpolate(
        x,
        scale_factor=scale,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )


def resize_by_name(
    x,
    scale,
    downsampler,
):

    if downsampler == "matlab_like":

        return resize_bicubic_matlab(
            x,
            scale,
        )

    if downsampler == "torch_aa":

        return resize_bicubic_torch_aa(
            x,
            scale,
        )

    raise ValueError(
        downsampler
    )


# ==================================================================================================
# DEGRADATION
# ==================================================================================================

def degrade_noise_free_iso(
    hr,
    sigma,
    padding_mode,
    downsampler,
):

    cov = covariance_isotropic(
        sigma,
        dtype=hr.dtype,
        device=hr.device,
    )

    if cov.shape[0] == 1 and hr.shape[0] > 1:
        cov = cov.expand(
            hr.shape[0],
            -1,
            -1,
        )

    kernels = gaussian_kernel21(
        cov
    )

    blurred = blur_rgb(
        hr,
        kernels,
        padding_mode,
    )

    lr = resize_by_name(
        blurred,
        1.0 / SCALE,
        downsampler,
    )

    return lr


def add_awgn_raw8(
    x,
    sigma_raw,
    z,
):

    sigma = torch.as_tensor(
        sigma_raw,
        dtype=x.dtype,
        device=x.device,
    )

    if sigma.ndim == 0:
        sigma = sigma[None]

    if sigma.shape[0] == 1 and x.shape[0] > 1:
        sigma = sigma.expand(
            x.shape[0]
        )

    if tuple(z.shape) != tuple(x.shape):
        raise ValueError(
            "Noise shape mismatch."
        )

    y = (
        x
        +
        (
            sigma / 255.0
        )[:, None, None, None]
        *
        z
    )

    return y.clamp(
        0.0,
        1.0,
    )


# ==================================================================================================
# Y / PSNR / SSIM
# ==================================================================================================

def rgb_to_y_matlab(
    rgb
):
    """
    Input RGB [0,1].
    MATLAB-style limited-range Y, output [0,1].

    Y_255 = 16 + 65.481 R + 128.553 G + 24.966 B
    where R/G/B here are normalized [0,1].
    """

    if (
        rgb.ndim != 4
        or
        rgb.shape[1] != 3
    ):
        raise ValueError(
            "Expected BCHW RGB."
        )

    r = rgb[:, 0:1]
    g = rgb[:, 1:2]
    b = rgb[:, 2:3]

    return (
        16.0
        +
        65.481 * r
        +
        128.553 * g
        +
        24.966 * b
    ) / 255.0


def shave(
    x,
    border=SCALE,
):

    if border <= 0:
        return x

    return x[
        :,
        :,
        border:-border,
        border:-border,
    ]


def psnr_y(
    sr_rgb,
    hr_rgb,
    border=SCALE,
):

    sr = shave(
        rgb_to_y_matlab(
            sr_rgb
        ),
        border,
    )

    hr = shave(
        rgb_to_y_matlab(
            hr_rgb
        ),
        border,
    )

    mse = (
        sr
        -
        hr
    ).square().mean(
        dim=(
            1,
            2,
            3
        )
    )

    inf = torch.full_like(
        mse,
        float("inf"),
    )

    return torch.where(
        mse == 0,
        inf,
        10.0
        *
        torch.log10(
            1.0 / mse
        ),
    )


def _gaussian_11(
    dtype,
    device,
):

    coords = torch.arange(
        11,
        dtype=dtype,
        device=device,
    ) - 5.0

    g = torch.exp(
        -coords.square()
        /
        (
            2.0
            *
            1.5
            *
            1.5
        )
    )

    g = g / g.sum()

    k = (
        g[:, None]
        *
        g[None, :]
    )

    return k[
        None,
        None,
        :,
        :
    ]


def ssim_y(
    sr_rgb,
    hr_rgb,
    border=SCALE,
):

    x = shave(
        rgb_to_y_matlab(
            sr_rgb
        ),
        border,
    )

    y = shave(
        rgb_to_y_matlab(
            hr_rgb
        ),
        border,
    )

    if (
        x.shape[-2] < 11
        or
        x.shape[-1] < 11
    ):
        raise ValueError(
            "Image too small for SSIM."
        )

    k = _gaussian_11(
        x.dtype,
        x.device,
    )

    mu_x = F.conv2d(
        x,
        k
    )

    mu_y = F.conv2d(
        y,
        k
    )

    mu_x2 = mu_x.square()
    mu_y2 = mu_y.square()
    mu_xy = mu_x * mu_y

    sigma_x2 = (
        F.conv2d(
            x.square(),
            k
        )
        -
        mu_x2
    )

    sigma_y2 = (
        F.conv2d(
            y.square(),
            k
        )
        -
        mu_y2
    )

    sigma_xy = (
        F.conv2d(
            x * y,
            k
        )
        -
        mu_xy
    )

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = (
        (
            2.0 * mu_xy
            +
            c1
        )
        *
        (
            2.0 * sigma_xy
            +
            c2
        )
    ) / (
        (
            mu_x2
            +
            mu_y2
            +
            c1
        )
        *
        (
            sigma_x2
            +
            sigma_y2
            +
            c2
        )
    )

    return ssim_map.mean(
        dim=(
            1,
            2,
            3
        )
    )


# ==================================================================================================
# BICUBIC BASELINE UPSAMPLING FOR CALIBRATION
# ==================================================================================================

def bicubic_baseline(
    lr,
    downsampler,
):

    if downsampler == "matlab_like":

        return resize_bicubic_matlab(
            lr,
            float(SCALE),
        ).clamp(
            0.0,
            1.0,
        )

    if downsampler == "torch_aa":

        # Antialias has no practical role for upsampling but keep one explicit implementation.
        return F.interpolate(
            lr,
            scale_factor=float(SCALE),
            mode="bicubic",
            align_corners=False,
            antialias=False,
        ).clamp(
            0.0,
            1.0,
        )

    raise ValueError(
        downsampler
    )
