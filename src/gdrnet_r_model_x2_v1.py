
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================================================================
# FIXED PAPER / REIMPLEMENTATION CONSTANTS
# ==================================================================================================

LAMBDA_MSCNG = 9.6
MSCN_C = 1.0

FEATURE_CHANNELS = 64
DER_DIM = 64
SCALE = 2
DCSM_COUNT = 4

SPP_BINS = (1, 2, 4)


# ==================================================================================================
# UTILITIES
# ==================================================================================================

def gaussian_kernel_2d(
    size=7,
    sigma=7.0/6.0,
    dtype=torch.float32,
):
    coords = torch.arange(
        size,
        dtype=dtype,
    ) - (size - 1) / 2.0

    g = torch.exp(
        -(coords ** 2)
        /
        (2.0 * sigma * sigma)
    )

    g = g / g.sum()

    k = g[:, None] * g[None, :]

    return k


def gather_channels(
    x,
    order,
):
    """
    x     : [B,C,H,W]
    order : [B,C]
    """
    b, c, h, w = x.shape

    index = order[
        :,
        :,
        None,
        None,
    ].expand(
        b,
        c,
        h,
        w,
    )

    return torch.gather(
        x,
        dim=1,
        index=index,
    )


# ==================================================================================================
# MSCN_G + GLOBAL PRIOR
# ==================================================================================================

class MSCNGGlobalPrior(nn.Module):

    def __init__(self):
        super().__init__()

        # Paper gives C=1 and lambda=9.6.
        self.lambda_mscng = float(
            LAMBDA_MSCNG
        )

        self.C = float(
            MSCN_C
        )

        # Reimplementation assumption: 7x7 Gaussian, sigma=7/6.
        local_kernel = gaussian_kernel_2d(
            size=7,
            sigma=7.0/6.0,
        )

        self.register_buffer(
            "local_kernel",
            local_kernel[
                None,
                None,
                :,
                :
            ],
            persistent=True,
        )

        sobel_x = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-2.0, 0.0, 2.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        sobel_y = sobel_x.t().contiguous()

        self.register_buffer(
            "sobel_x",
            sobel_x[
                None,
                None,
                :,
                :
            ],
            persistent=True,
        )

        self.register_buffer(
            "sobel_y",
            sobel_y[
                None,
                None,
                :,
                :
            ],
            persistent=True,
        )

        # Three encoding layers prior to SPP.
        self.conv1 = nn.Conv2d(
            5,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.conv2 = nn.Conv2d(
            32,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.conv3 = nn.Conv2d(
            64,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )

        # 64 * (1^2 + 2^2 + 4^2) = 1344
        spp_dim = 64 * (
            1
            +
            4
            +
            16
        )

        self.prior_fc1 = nn.Linear(
            spp_dim,
            256,
        )

        self.prior_fc2 = nn.Linear(
            256,
            128,
        )

        self.prior_fc3 = nn.Linear(
            128,
            64,
        )


    def rgb_to_y255(
        self,
        rgb,
    ):
        """
        Reimplementation assumption:
        full-range BT.601 grayscale, then *255.
        Input RGB is [0,1].
        """

        r = rgb[
            :,
            0:1,
        ]

        g = rgb[
            :,
            1:2,
        ]

        b = rgb[
            :,
            2:3,
        ]

        y01 = (
            0.299 * r
            +
            0.587 * g
            +
            0.114 * b
        )

        return (
            255.0
            *
            y01
        )


    def local_statistics(
        self,
        y255,
    ):
        k = self.local_kernel.to(
            dtype=y255.dtype,
            device=y255.device,
        )

        padded = F.pad(
            y255,
            (
                3,
                3,
                3,
                3,
            ),
            mode="reflect",
        )

        mu = F.conv2d(
            padded,
            k,
        )

        padded_sq = F.pad(
            y255.square(),
            (
                3,
                3,
                3,
                3,
            ),
            mode="reflect",
        )

        ex2 = F.conv2d(
            padded_sq,
            k,
        )

        var = torch.clamp(
            ex2
            -
            mu.square(),
            min=0.0,
        )

        sigma = torch.sqrt(
            var
            +
            1e-12
        )

        return (
            mu,
            sigma,
        )


    def gradient_magnitude(
        self,
        y255,
    ):
        """
        Reimplementation assumption:
        dimensionless Sobel magnitude = magnitude / 255.
        """

        sx = self.sobel_x.to(
            dtype=y255.dtype,
            device=y255.device,
        )

        sy = self.sobel_y.to(
            dtype=y255.dtype,
            device=y255.device,
        )

        padded = F.pad(
            y255,
            (
                1,
                1,
                1,
                1,
            ),
            mode="reflect",
        )

        gx = F.conv2d(
            padded,
            sx,
        )

        gy = F.conv2d(
            padded,
            sy,
        )

        magnitude = torch.sqrt(
            gx.square()
            +
            gy.square()
            +
            1e-12
        )

        return (
            magnitude
            /
            255.0
        )


    def directional_products(
        self,
        m,
    ):
        """
        Paper:
          H(i,j)  = m(i,j) m(i,j+1)
          V(i,j)  = m(i,j) m(i+1,j)
          D1(i,j) = m(i,j) m(i+1,j+1)
          D2(i,j) = m(i,j) m(i+1,j-1)

        Boundary assumption:
          undefined positions are zero.
        """

        h = torch.zeros_like(
            m
        )

        v = torch.zeros_like(
            m
        )

        d1 = torch.zeros_like(
            m
        )

        d2 = torch.zeros_like(
            m
        )

        h[
            :,
            :,
            :,
            :-1
        ] = (
            m[
                :,
                :,
                :,
                :-1
            ]
            *
            m[
                :,
                :,
                :,
                1:
            ]
        )

        v[
            :,
            :,
            :-1,
            :
        ] = (
            m[
                :,
                :,
                :-1,
                :
            ]
            *
            m[
                :,
                :,
                1:,
                :
            ]
        )

        d1[
            :,
            :,
            :-1,
            :-1
        ] = (
            m[
                :,
                :,
                :-1,
                :-1
            ]
            *
            m[
                :,
                :,
                1:,
                1:
            ]
        )

        d2[
            :,
            :,
            :-1,
            1:
        ] = (
            m[
                :,
                :,
                :-1,
                1:
            ]
            *
            m[
                :,
                :,
                1:,
                :-1
            ]
        )

        return (
            h,
            v,
            d1,
            d2,
        )


    def forward(
        self,
        rgb,
    ):
        y255 = self.rgb_to_y255(
            rgb
        )

        mu, sigma = self.local_statistics(
            y255
        )

        grad = self.gradient_magnitude(
            y255
        )

        denominator = (
            sigma
            *
            (
                1.0
                +
                self.lambda_mscng
                *
                torch.tanh(
                    grad
                )
            )
            +
            self.C
        )

        mscng = (
            y255
            -
            mu
        ) / denominator

        h, v, d1, d2 = self.directional_products(
            mscng
        )

        fused = torch.cat(
            [
                mscng,
                h,
                v,
                d1,
                d2,
            ],
            dim=1,
        )

        x = self.act(
            self.conv1(
                fused
            )
        )

        x = self.act(
            self.conv2(
                x
            )
        )

        x = self.act(
            self.conv3(
                x
            )
        )

        pooled = []

        for bins in SPP_BINS:

            p = F.adaptive_avg_pool2d(
                x,
                output_size=(
                    bins,
                    bins,
                ),
            )

            pooled.append(
                p.flatten(
                    1
                )
            )

        spp = torch.cat(
            pooled,
            dim=1,
        )

        g = self.act(
            self.prior_fc1(
                spp
            )
        )

        g = self.act(
            self.prior_fc2(
                g
            )
        )

        g = self.prior_fc3(
            g
        )

        return {
            "g":
                g,

            "mscn_g":
                mscng,

            "fused_prior_maps":
                fused,
        }


# ==================================================================================================
# DISTORTION ENCODER / CONTRASTIVE PROJECTION
# ==================================================================================================

class DeREncoder(nn.Module):

    def __init__(self):
        super().__init__()

        dims = [
            64,
            128,
            128,
            128,
            128,
            64,
        ]

        layers = []

        for i in range(
            5
        ):
            layers.append(
                nn.Linear(
                    dims[
                        i
                    ],
                    dims[
                        i + 1
                    ],
                )
            )

            if i < 4:
                layers.append(
                    nn.LeakyReLU(
                        0.1,
                        inplace=False,
                    )
                )

        self.net = nn.Sequential(
            *layers
        )


    def forward(
        self,
        g,
    ):
        return self.net(
            g
        )


class ProjectionHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(
            64,
            128,
        )

        self.fc2 = nn.Linear(
            128,
            64,
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )


    def forward(
        self,
        der,
    ):
        z = self.fc2(
            self.act(
                self.fc1(
                    der
                )
            )
        )

        return F.normalize(
            z,
            dim=1,
        )


# ==================================================================================================
# D-DECODER
# ==================================================================================================

class DistortionDecoder(nn.Module):
    """
    Two-branch paper-faithful reconstruction.

    Branch 1:
        De-R -> FC -> FC -> sigmoid
        scales incoming feature channels.

    Branch 2:
        De-R -> sample-specific 3x3 depthwise kernels
        -> depthwise dynamic convolution
        -> learned 1x1 convolution.

    Additionally, a De-R->64 score controls/ranks the following CSL output.
    """

    def __init__(
        self,
        in_channels,
    ):
        super().__init__()

        self.in_channels = int(
            in_channels
        )

        hidden = int(
            in_channels
        )

        self.gate_fc1 = nn.Linear(
            DER_DIM,
            hidden,
        )

        self.gate_fc2 = nn.Linear(
            hidden,
            in_channels,
        )

        self.kernel_fc = nn.Linear(
            DER_DIM,
            in_channels * 9,
        )

        self.dynamic_pointwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.rank_fc = nn.Linear(
            DER_DIM,
            64,
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )


    def dynamic_depthwise(
        self,
        x,
        der,
    ):
        b, c, h, w = x.shape

        kernels = self.kernel_fc(
            der
        ).reshape(
            b * c,
            1,
            3,
            3,
        )

        padded = F.pad(
            x,
            (
                1,
                1,
                1,
                1,
            ),
            mode="reflect",
        )

        flat = padded.reshape(
            1,
            b * c,
            h + 2,
            w + 2,
        )

        y = F.conv2d(
            flat,
            kernels,
            groups=b * c,
        )

        y = y.reshape(
            b,
            c,
            h,
            w,
        )

        return self.dynamic_pointwise(
            y
        )


    def forward(
        self,
        x,
        der,
    ):
        gate = torch.sigmoid(
            self.gate_fc2(
                self.act(
                    self.gate_fc1(
                        der
                    )
                )
            )
        )

        branch1 = (
            x
            *
            gate[
                :,
                :,
                None,
                None,
            ]
        )

        branch2 = self.dynamic_depthwise(
            x,
            der,
        )

        fused = (
            branch1
            +
            branch2
        )

        rank_score = torch.sigmoid(
            self.rank_fc(
                der
            )
        )

        return (
            fused,
            rank_score,
        )


# ==================================================================================================
# ONE DCSM
# ==================================================================================================

class DCSM(nn.Module):

    def __init__(self):
        super().__init__()

        # Stage 1: Table 1 -> 64 -> 64
        self.dec1 = DistortionDecoder(
            64
        )

        self.csl1 = nn.Conv2d(
            64,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # Stage 2: Table 1 -> 48 -> 64
        self.dec2 = DistortionDecoder(
            48
        )

        self.csl2 = nn.Conv2d(
            48,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # Stage 3: Table 1 -> 48 -> 64
        self.dec3 = DistortionDecoder(
            48
        )

        self.csl3 = nn.Conv2d(
            48,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # Stage 4: Table 1 -> 48 -> 16
        self.csl4 = nn.Conv2d(
            48,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )


    def ranked_split(
        self,
        x64,
        rank_score,
    ):
        """
        Multiply by degradation relevance scores,
        then rank channels per sample.

        First 16 = distortion-matched retained channels.
        Remaining 48 = rough channels forwarded to next CS stage.
        """

        assert x64.shape[
            1
        ] == 64

        weighted = (
            x64
            *
            rank_score[
                :,
                :,
                None,
                None,
            ]
        )

        order = torch.argsort(
            rank_score,
            dim=1,
            descending=True,
        )

        ordered = gather_channels(
            weighted,
            order,
        )

        matched = ordered[
            :,
            :16,
        ]

        rough = ordered[
            :,
            16:,
        ]

        assert matched.shape[
            1
        ] == 16

        assert rough.shape[
            1
        ] == 48

        return (
            matched,
            rough,
        )


    def forward(
        self,
        x,
        der,
    ):
        residual = x

        # ------------------------------------------------------------------------------------------
        # CS1
        # ------------------------------------------------------------------------------------------

        x1, rank1 = self.dec1(
            x,
            der,
        )

        x1 = self.act(
            self.csl1(
                x1
            )
        )

        dm1, rough1 = self.ranked_split(
            x1,
            rank1,
        )

        # ------------------------------------------------------------------------------------------
        # CS2
        # ------------------------------------------------------------------------------------------

        x2, rank2 = self.dec2(
            rough1,
            der,
        )

        x2 = self.act(
            self.csl2(
                x2
            )
        )

        dm2, rough2 = self.ranked_split(
            x2,
            rank2,
        )

        # ------------------------------------------------------------------------------------------
        # CS3
        # ------------------------------------------------------------------------------------------

        x3, rank3 = self.dec3(
            rough2,
            der,
        )

        x3 = self.act(
            self.csl3(
                x3
            )
        )

        dm3, rough3 = self.ranked_split(
            x3,
            rank3,
        )

        # ------------------------------------------------------------------------------------------
        # CS4
        # ------------------------------------------------------------------------------------------

        dm4 = self.act(
            self.csl4(
                rough3
            )
        )

        assert dm4.shape[
            1
        ] == 16

        merged = torch.cat(
            [
                dm1,
                dm2,
                dm3,
                dm4,
            ],
            dim=1,
        )

        assert merged.shape[
            1
        ] == 64

        return (
            residual
            +
            merged
        )


# ==================================================================================================
# COMPLETE GDRNet-R
# ==================================================================================================

class GDRNetR(nn.Module):

    def __init__(
        self,
        scale=2,
    ):
        super().__init__()

        if scale != 2:
            raise ValueError(
                "Independent GDRNet-R x2 fork supports scale=2 only."
            )

        self.scale = int(
            scale
        )

        self.global_prior = MSCNGGlobalPrior()

        self.der_encoder = DeREncoder()

        self.projection_head = ProjectionHead()

        self.head = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.body = nn.ModuleList(
            [
                DCSM()
                for _ in range(
                    DCSM_COUNT
                )
            ]
        )

        self.tail = nn.Conv2d(
            64,
            3 * scale * scale,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.pixel_shuffle = nn.PixelShuffle(
            scale
        )


    def forward(
        self,
        lr,
        return_aux=False,
    ):
        if (
            lr.ndim != 4
            or
            lr.shape[
                1
            ] != 3
        ):
            raise ValueError(
                f"Expected BCHW RGB input, got {tuple(lr.shape)}"
            )

        prior = self.global_prior(
            lr
        )

        g = prior[
            "g"
        ]

        der = self.der_encoder(
            g
        )

        feature = self.head(
            lr
        )

        for block in self.body:

            feature = block(
                feature,
                der,
            )

        sr = self.pixel_shuffle(
            self.tail(
                feature
            )
        )

        if return_aux:

            z = self.projection_head(
                der
            )

            return {
                "sr":
                    sr,

                "g":
                    g,

                "der":
                    der,

                "projection":
                    z,

                "mscn_g":
                    prior[
                        "mscn_g"
                    ],

                "fused_prior_maps":
                    prior[
                        "fused_prior_maps"
                    ],
            }

        return sr


def count_parameters(
    module,
):
    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


# SCALE-SPECIFIC CONTROLLED FORK x2
# Parent x4 SHA256: 421d5f7e78e6ea2d66d55dede1283df31a9faf8636535b31980c08350abba62a
# Independent training required.
