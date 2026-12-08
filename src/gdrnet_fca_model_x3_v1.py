
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdrnet_r_model_x3_v1 import GDRNetR


SCALE = 3
BANK_KERNEL_SIZE = 21
BANK_RADIUS = 10
BANK_SIZE = 8

RGB_TO_Y = (
    0.299,
    0.587,
    0.114,
)


def _kernel_from_covariance(
    covariance,
    dtype=torch.float32,
):
    coords = torch.arange(
        -BANK_RADIUS,
        BANK_RADIUS + 1,
        dtype=dtype,
    )

    yy, xx = torch.meshgrid(
        coords,
        coords,
        indexing="ij",
    )

    points = torch.stack(
        [
            xx.reshape(-1),
            yy.reshape(-1),
        ],
        dim=1,
    )

    inv = torch.linalg.inv(
        covariance.to(
            dtype=dtype
        )
    )

    q = torch.einsum(
        "ni,ij,nj->n",
        points,
        inv,
        points,
    )

    kernel = torch.exp(
        -0.5 * q
    )

    kernel = kernel / kernel.sum()

    return kernel.reshape(
        1,
        1,
        BANK_KERNEL_SIZE,
        BANK_KERNEL_SIZE,
    )


def _isotropic_kernel(
    sigma,
):
    cov = torch.eye(
        2,
        dtype=torch.float32,
    ) * (
        float(
            sigma
        ) ** 2
    )

    return _kernel_from_covariance(
        cov
    )


def _anisotropic_kernel(
    lambda1,
    lambda2,
    theta_deg,
):
    theta = math.radians(
        float(
            theta_deg
        )
    )

    c = math.cos(
        theta
    )

    s = math.sin(
        theta
    )

    rotation = torch.tensor(
        [
            [c, -s],
            [s,  c],
        ],
        dtype=torch.float32,
    )

    eig = torch.diag(
        torch.tensor(
            [
                float(
                    lambda1
                ),
                float(
                    lambda2
                ),
            ],
            dtype=torch.float32,
        )
    )

    covariance = (
        rotation
        @
        eig
        @
        rotation.t()
    )

    return _kernel_from_covariance(
        covariance
    )


def build_fixed_bank():
    kernels = []

    # ----------------------------------------------------------------------------------------------
    # Four isotropic blur hypotheses.
    # ----------------------------------------------------------------------------------------------

    for sigma in [
        0.6,
        1.2,
        2.4,
        3.6,
    ]:
        kernels.append(
            _isotropic_kernel(
                sigma
            )
        )

    # ----------------------------------------------------------------------------------------------
    # Four anisotropic orientation hypotheses.
    #
    # lambda1/lambda2 are covariance eigenvalues.
    # ----------------------------------------------------------------------------------------------

    for theta_deg in [
        0.0,
        45.0,
        90.0,
        135.0,
    ]:
        kernels.append(
            _anisotropic_kernel(
                lambda1=0.4,
                lambda2=3.2,
                theta_deg=theta_deg,
            )
        )

    bank = torch.cat(
        kernels,
        dim=0,
    )

    assert bank.shape == (
        BANK_SIZE,
        1,
        BANK_KERNEL_SIZE,
        BANK_KERNEL_SIZE,
    )

    return bank


class FixedLumaForwardBank(nn.Module):
    """
    Fixed, non-trainable forward-hypothesis bank.

    Input:
        HR RGB prediction [B,3,4H,4W]

    Output:
        projected LR luminance hypotheses [B,8,H,W]

    Important:
        This is an evidence generator, not a degradation estimator.
    """

    def __init__(self):
        super().__init__()

        self.register_buffer(
            "kernels",
            build_fixed_bank(),
            persistent=True,
        )


    @staticmethod
    def rgb_to_luma(
        rgb,
    ):
        return (
            RGB_TO_Y[0]
            *
            rgb[
                :,
                0:1
            ]
            +
            RGB_TO_Y[1]
            *
            rgb[
                :,
                1:2
            ]
            +
            RGB_TO_Y[2]
            *
            rgb[
                :,
                2:3
            ]
        )


    def forward(
        self,
        hr_rgb,
    ):
        if (
            hr_rgb.shape[-2] % SCALE != 0
            or
            hr_rgb.shape[-1] % SCALE != 0
        ):
            raise ValueError(
                "HR dimensions must be divisible by 4."
            )

        y = self.rgb_to_luma(
            hr_rgb
        )

        outputs = []

        for j in range(
            BANK_SIZE
        ):

            kernel = self.kernels[
                j:
                j + 1
            ].to(
                dtype=y.dtype,
                device=y.device,
            )

            padded = F.pad(
                y,
                (
                    BANK_RADIUS,
                    BANK_RADIUS,
                    BANK_RADIUS,
                    BANK_RADIUS,
                ),
                mode="reflect",
            )

            blurred = F.conv2d(
                padded,
                kernel,
            )

            lr_y = F.interpolate(
                blurred,
                scale_factor=1.0 / SCALE,
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )

            outputs.append(
                lr_y
            )

        # [B,8,1,H,W] -> [B,8,H,W]
        stacked = torch.stack(
            outputs,
            dim=1,
        ).squeeze(
            2
        )

        return stacked


class AdapterResidualBlock(nn.Module):

    def __init__(
        self,
        channels=32,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )


    def forward(
        self,
        x,
    ):
        return (
            x
            +
            self.conv2(
                self.act(
                    self.conv1(
                        x
                    )
                )
            )
        )


class ForwardConsistencyAdapter(nn.Module):

    def __init__(self):
        super().__init__()

        self.bank = FixedLumaForwardBank()

        # ------------------------------------------------------------------------------------------
        # De-R -> soft operator-hypothesis weights.
        # ------------------------------------------------------------------------------------------

        self.gate_fc1 = nn.Linear(
            64,
            32,
        )

        self.gate_fc2 = nn.Linear(
            32,
            BANK_SIZE,
        )

        self.gate_act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )

        # ------------------------------------------------------------------------------------------
        # Evidence:
        #
        #   LR RGB                         3
        #   PixelUnshuffle(base SR)       27
        #   weighted residual             1
        #   weighted disagreement         1
        #   8 residual maps               8
        #                               ----
        #                                40
        # ------------------------------------------------------------------------------------------

        self.stem = nn.Conv2d(
            40,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # De-R conditioned FiLM.
        self.film = nn.Linear(
            64,
            64,
        )

        self.blocks = nn.Sequential(
            AdapterResidualBlock(
                32
            ),
            AdapterResidualBlock(
                32
            ),
        )

        self.act = nn.LeakyReLU(
            0.1,
            inplace=False,
        )

        # 27 channels -> PixelShuffle(3) -> RGB correction.
        self.tail = nn.Conv2d(
            32,
            27,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # ------------------------------------------------------------------------------------------
        # ZERO-INITIALIZED EXACT-CONTAINMENT TAIL.
        # ------------------------------------------------------------------------------------------

        nn.init.zeros_(
            self.tail.weight
        )

        if self.tail.bias is not None:
            nn.init.zeros_(
                self.tail.bias
            )

        self.shuffle = nn.PixelShuffle(
            SCALE
        )


    @staticmethod
    def lr_luma(
        lr,
    ):
        return (
            RGB_TO_Y[0]
            *
            lr[
                :,
                0:1
            ]
            +
            RGB_TO_Y[1]
            *
            lr[
                :,
                1:2
            ]
            +
            RGB_TO_Y[2]
            *
            lr[
                :,
                2:3
            ]
        )


    def forward(
        self,
        lr,
        base_sr,
        der,
        return_aux=False,
    ):
        # ------------------------------------------------------------------------------------------
        # Stop-gradient ONLY inside evidence generation.
        #
        # Final output still contains the ordinary differentiable base_sr path:
        #
        #       final = base_sr + delta
        #
        # so the GDRNet-R backbone remains trainable through reconstruction loss.
        # ------------------------------------------------------------------------------------------

        base_evidence = base_sr.detach()

        projected_bank = self.bank(
            base_evidence
        )

        lr_y = self.lr_luma(
            lr
        )

        residual_bank = (
            lr_y
            -
            projected_bank
        )

        # ------------------------------------------------------------------------------------------
        # De-R conditioned soft bank selection.
        # ------------------------------------------------------------------------------------------

        logits = self.gate_fc2(
            self.gate_act(
                self.gate_fc1(
                    der
                )
            )
        )

        weights = torch.softmax(
            logits,
            dim=1,
        )

        w = weights[
            :,
            :,
            None,
            None,
        ]

        weighted_residual = (
            w
            *
            residual_bank
        ).sum(
            dim=1,
            keepdim=True,
        )

        disagreement = (
            w
            *
            (
                residual_bank
                -
                weighted_residual
            ).abs()
        ).sum(
            dim=1,
            keepdim=True,
        )

        # Base SR contains RGB at x3 resolution.
        # PixelUnshuffle gives 3*3*3 = 27 LR-grid channels.
        base_unshuffled = F.pixel_unshuffle(
            base_evidence,
            SCALE,
        )

        assert base_unshuffled.shape[
            1
        ] == 27

        evidence = torch.cat(
            [
                lr,
                base_unshuffled,
                weighted_residual,
                disagreement,
                residual_bank,
            ],
            dim=1,
        )

        assert evidence.shape[
            1
        ] == 40

        feature = self.act(
            self.stem(
                evidence
            )
        )

        film = self.film(
            der
        )

        gamma, beta = torch.chunk(
            film,
            chunks=2,
            dim=1,
        )

        # Bounded modulation for static stability.
        gamma = (
            0.1
            *
            torch.tanh(
                gamma
            )
        )

        beta = (
            0.1
            *
            torch.tanh(
                beta
            )
        )

        feature = (
            feature
            *
            (
                1.0
                +
                gamma[
                    :,
                    :,
                    None,
                    None,
                ]
            )
            +
            beta[
                :,
                :,
                None,
                None,
            ]
        )

        feature = self.blocks(
            feature
        )

        delta = self.shuffle(
            self.tail(
                feature
            )
        )

        final_sr = (
            base_sr
            +
            delta
        )

        if return_aux:

            return {
                "sr":
                    final_sr,

                "delta":
                    delta,

                "bank_weights":
                    weights,

                "weighted_residual":
                    weighted_residual,

                "bank_disagreement":
                    disagreement,

                "residual_bank":
                    residual_bank,
            }

        return final_sr


class ReFINE(nn.Module):
    """
    Proposed model:

        GDRNet-R
        +
        De-R-conditioned Forward-Consistency Adapter
    """

    def __init__(
        self,
        scale=3,
    ):
        super().__init__()

        if scale != 3:
            raise ValueError(
                "Independent GDRNet-FCA x3 fork supports x3 only."
            )

        self.base = GDRNetR(
            scale=scale
        )

        self.adapter = ForwardConsistencyAdapter()


    def forward(
        self,
        lr,
        return_aux=False,
    ):
        base = self.base(
            lr,
            return_aux=True,
        )

        adapted = self.adapter(
            lr=lr,
            base_sr=base[
                "sr"
            ],
            der=base[
                "der"
            ],
            return_aux=True,
        )

        if return_aux:

            return {
                "sr":
                    adapted[
                        "sr"
                    ],

                "base_sr":
                    base[
                        "sr"
                    ],

                "delta":
                    adapted[
                        "delta"
                    ],

                "g":
                    base[
                        "g"
                    ],

                "der":
                    base[
                        "der"
                    ],

                "projection":
                    base[
                        "projection"
                    ],

                "bank_weights":
                    adapted[
                        "bank_weights"
                    ],

                "weighted_residual":
                    adapted[
                        "weighted_residual"
                    ],

                "bank_disagreement":
                    adapted[
                        "bank_disagreement"
                    ],

                "residual_bank":
                    adapted[
                        "residual_bank"
                    ],
            }

        return adapted[
            "sr"
        ]


def trainable_parameter_count(
    module,
):
    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


# SCALE-SPECIFIC CONTROLLED FORK x3
# Parent FCA x4 SHA256: dbc1d6a91383c676a89c512cb290860c1b711080592c27805901a754c69d443e
# Evidence channels: 40
# Correction channels: 27
# Independent training required.


# Compatibility alias for archived imports.
GDRNetFCA = ReFINE
