# Adapted from lime-j/DeepFSPIS, commit f59d9d8baca876544abb157524db9fa5b628abd3.
# Copyright (c) 2022 Mingjia Li. MIT; see licenses/DeepFSPIS-MIT.txt.
# The raw-mask forward path used by upstream batch_inference.py is retained.
# Training helpers, debug printing and unused component-drop inference are omitted.
import torch.nn as nn
import torch

class GuiderResidualBlock(nn.Module):
    def __init__(self, in_features, dilation):
        super(GuiderResidualBlock, self).__init__()

        conv_block = [#PALayer(in_features),
                      #CALayer(in_features),
                      nn.Conv2d(in_features, in_features, 3, padding=dilation, dilation=dilation),
                      nn.InstanceNorm2d(in_features),
                      nn.PReLU(),
                      nn.Conv2d(in_features, in_features, 1, padding=0),
                      nn.InstanceNorm2d(in_features),
                      nn.PReLU(),
                      ]
        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)


class BasicBlock(nn.Module):
    def __init__(self, type, inplane, outplane, stride, leaky=True):
        super(BasicBlock, self).__init__()
        conv_block = []
        if type == "Conv":
            conv_block += [nn.Conv2d(inplane, outplane, kernel_size=3, stride=stride, padding=1)]
        elif type == "Deconv":
            conv_block += [nn.ConvTranspose2d(inplane, outplane, kernel_size=4, stride=stride, padding=1)]

        if leaky:
            conv_block += [nn.InstanceNorm2d(outplane), nn.PReLU()]
        else :
            conv_block += [nn.InstanceNorm2d(outplane),
                           nn.ReLU(True)]

        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        out = self.conv_block(x)
        return out


class ConvBlock(nn.Sequential):
    def __init__(self, in_channel, out_channel, ker_size, padd, stride):
        super(ConvBlock,self).__init__()
        self.add_module('conv',nn.Conv2d(in_channel ,out_channel,kernel_size=ker_size,stride=stride,padding=padd)),
        self.add_module('norm', nn.InstanceNorm2d(out_channel)),
        self.add_module('leakyReLU', nn.PReLU())

class Adjuster(nn.Module):
    def __init__(self, in_channels=3, nfc=32, fuse_option="concat", out_channels=3):
        super(Adjuster, self).__init__()
        self.nfc = nfc
        self.num_layer = 6
        N = self.nfc

        self.to_feature = nn.Sequential(*([ConvBlock(in_channels, N, 3, 1, 1)] + [
            GuiderResidualBlock(32, 1) for _ in range(self.num_layer - 2)
        ]))

        self.body = nn.Sequential(*[GuiderResidualBlock(32, 2 ** (i // 2)) for i in range(8)
                                    ] + [GuiderResidualBlock(32, 1)])

        self.siamese_body = nn.Sequential(*[GuiderResidualBlock(32, 1)]) #[GuiderResidualBlock(32, 2 ** (i // 2)) for i in range(8)] +
        self.fuser = nn.Sequential(
            nn.Conv2d(32 + 32, 32, 1, 1, 0, bias=True),
            nn.InstanceNorm2d(16),
            # nn.LeakyReLU(0.2),
            nn.PReLU()
        )

        self.to_edge = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(16),
            #nn.LeakyReLU(0.2),
            nn.PReLU(),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
            )

    def forward(self, x, lam):
        x2 = self.to_feature(x)
        state, siamese_state = self.body(x2), self.siamese_body(x2)
        actual_lam = torch.clamp(lam, min=0.2, max=1.0)
        tmp = self.fuser(torch.cat([state, actual_lam * siamese_state], dim=-3))
        return self.to_edge(tmp)
